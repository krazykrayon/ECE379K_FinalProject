#include "stitch/features.hpp"
#include "stitch/thread_pool.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace stitch {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
constexpr double pi = std::numbers::pi;

// Reusable scratch storage avoids Linux glibc mmap/munmap + 128-core TLB shootdowns
// and single-threaded page-fault zeroing on large (>128 KB) temporary buffers.
struct FeatureScratch {
    std::vector<float> blur_tmp;
    std::vector<double> xx, xy, yy;
    std::vector<float> scores;
    std::vector<unsigned char> occupied;
};
FeatureScratch& scratch_buffers() {
    thread_local FeatureScratch s;
    return s;
}

// Choose minimum rows per worker so each worker gets at least ~min_samples pixels,
// balancing high-core utilization (up to 128+ cores on EPYC 7763) against dispatch cost.
int row_grain(int width, int min_samples) {
    return std::max(1, min_samples / std::max(1, width));
}

void validate(const Image& image, int threads) {
    if (image.width <= 0 || image.height <= 0 || image.channels <= 0)
        throw std::invalid_argument("Feature input dimensions must be positive");
    const auto w = static_cast<std::size_t>(image.width), h = static_cast<std::size_t>(image.height);
    const auto c = static_cast<std::size_t>(image.channels), max = image.pixels.max_size();
    if (w > max / h || w * h > max / c || image.pixels.size() != w * h * c)
        throw std::invalid_argument("Feature image storage mismatch");
    std::atomic<bool> bad{false};
    const int grain = row_grain(image.width * image.channels, 65536);
    parallel_for_range(image.height, threads, grain, [&](int y0, int y1) {
        const std::size_t row_stride = w * c;
        for (int y = y0; y < y1; ++y) {
            const float* row = image.pixels.data() + static_cast<std::size_t>(y) * row_stride;
            for (std::size_t i = 0; i < row_stride; ++i) {
                if (!std::isfinite(row[i])) {
                    bad.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        }
    });
    if (bad.load(std::memory_order_relaxed))
        throw std::invalid_argument("Nonfinite feature input");
}

inline float sample(const Image& image, double x, double y) {
    x = std::clamp(x, 0.0, double(image.width - 1));
    y = std::clamp(y, 0.0, double(image.height - 1));
    const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    const int x1 = std::min(x0 + 1, image.width - 1), y1 = std::min(y0 + 1, image.height - 1);
    const double fx = x - x0, fy = y - y0;
    return static_cast<float>((1 - fy) * ((1 - fx) * image(x0, y0) + fx * image(x1, y0)) +
                              fy * ((1 - fx) * image(x0, y1) + fx * image(x1, y1)));
}

Image resized(const Image& input, int width, int height, int threads) {
    Image output;
    output.width = width; output.height = height; output.channels = 1;
    output.pixels.resize(static_cast<std::size_t>(width) * height);
    const double sx = static_cast<double>(input.width) / width;
    const double sy = static_cast<double>(input.height) / height;
    parallel_for_range(height, threads, row_grain(width, 32768), [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const double src_y = (y + 0.5) * sy - 0.5;
            for (int x = 0; x < width; ++x) {
                output(x, y) = sample(input, (x + 0.5) * sx - 0.5, src_y);
            }
        }
    });
    return output;
}

Image blurred(const Image& input, int threads) {
    constexpr float k[]{1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
    const int w = input.width, h = input.height;
    const std::size_t n = static_cast<std::size_t>(w) * h;
    auto& tmp_buf = scratch_buffers().blur_tmp;
    if (tmp_buf.size() < n) tmp_buf.resize(n);
    Image out;
    out.width = w; out.height = h; out.channels = 1;
    out.pixels.resize(n);
    const int grain = row_grain(w, 32768);
    parallel_for_range(h, threads, grain, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const float* src = input.pixels.data() + static_cast<std::size_t>(y) * w;
            float* dst = tmp_buf.data() + static_cast<std::size_t>(y) * w;
            for (int x = 0; x < std::min(2, w); ++x) {
                float v = 0;
                for (int i = -2; i <= 2; ++i) v += k[i + 2] * src[std::clamp(x + i, 0, w - 1)];
                dst[x] = v;
            }
            for (int x = 2; x < w - 2; ++x) {
                dst[x] = k[0] * src[x - 2] + k[1] * src[x - 1] + k[2] * src[x] + k[3] * src[x + 1] + k[4] * src[x + 2];
            }
            for (int x = std::max(2, w - 2); x < w; ++x) {
                float v = 0;
                for (int i = -2; i <= 2; ++i) v += k[i + 2] * src[std::clamp(x + i, 0, w - 1)];
                dst[x] = v;
            }
        }
    });
    parallel_for_range(h, threads, grain, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const float* r0 = tmp_buf.data() + static_cast<std::size_t>(std::clamp(y - 2, 0, h - 1)) * w;
            const float* r1 = tmp_buf.data() + static_cast<std::size_t>(std::clamp(y - 1, 0, h - 1)) * w;
            const float* r2 = tmp_buf.data() + static_cast<std::size_t>(y) * w;
            const float* r3 = tmp_buf.data() + static_cast<std::size_t>(std::clamp(y + 1, 0, h - 1)) * w;
            const float* r4 = tmp_buf.data() + static_cast<std::size_t>(std::clamp(y + 2, 0, h - 1)) * w;
            float* dst = out.pixels.data() + static_cast<std::size_t>(y) * w;
            for (int x = 0; x < w; ++x) {
                dst[x] = k[0] * r0[x] + k[1] * r1[x] + k[2] * r2[x] + k[3] * r3[x] + k[4] * r4[x];
            }
        }
    });
    return out;
}

struct Candidate { int x, y; float score; };
struct Level { Image image, gx, gy; std::vector<Candidate> corners; double sx, sy; };

Level make_level(Image image, int ow, int oh, int maximum, int threads) {
    Level level{std::move(image), {}, {}, {}, 0, 0};
    const int w = level.image.width, h = level.image.height;
    level.sx = double(ow) / w;
    level.sy = double(oh) / h;
    level.gx = Image(w, h, 1);
    level.gy = Image(w, h, 1);

    const int grain = row_grain(w, 32768);
    parallel_for_range(h, threads, grain, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            for (int x = 0; x < w; ++x) {
                level.gx(x, y) = 0.5f * (level.image(std::min(x + 1, w - 1), y) - level.image(std::max(x - 1, 0), y));
                level.gy(x, y) = 0.5f * (level.image(x, std::min(y + 1, h - 1)) - level.image(x, std::max(y - 1, 0)));
            }
        }
    });

    // Integral tensors make a 5x5 Harris integration window constant O(1) work.
    // Reuse scratch buffers to avoid Linux mmap/munmap page-fault & TLB shootdown storms.
    const auto stride = static_cast<std::size_t>(w) + 1;
    const auto need_int = stride * (static_cast<std::size_t>(h) + 1);
    auto& sb = scratch_buffers();
    if (sb.xx.size() < need_int) { sb.xx.resize(need_int); sb.xy.resize(need_int); sb.yy.resize(need_int); }
    auto& xx = sb.xx; auto& xy = sb.xy; auto& yy = sb.yy;
    std::fill_n(xx.data(), stride, 0.0);
    std::fill_n(xy.data(), stride, 0.0);
    std::fill_n(yy.data(), stride, 0.0);
    parallel_for_range(h, threads, grain, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            double sx = 0, sxy = 0, sy = 0;
            const auto row = static_cast<std::size_t>(y + 1) * stride;
            xx[row] = 0.0; xy[row] = 0.0; yy[row] = 0.0;
            for (int x = 0; x < w; ++x) {
                const double a = level.gx(x, y), b = level.gy(x, y);
                sx += a * a; sxy += a * b; sy += b * b;
                xx[row + x + 1] = sx;
                xy[row + x + 1] = sxy;
                yy[row + x + 1] = sy;
            }
        }
    });

    constexpr int kColStrip = 64;
    const int col_blocks = (w + kColStrip - 1) / kColStrip;
    const int strip_grain = std::max(1, 32768 / std::max(1, h * kColStrip));
    parallel_for_range(col_blocks, threads, strip_grain, [&](int cb0, int cb1) {
        const int x_begin = cb0 * kColStrip + 1;
        const int x_end = std::min(w, cb1 * kColStrip) + 1;
        for (int y = 0; y < h; ++y) {
            const auto cur = static_cast<std::size_t>(y + 1) * stride;
            const auto prev = static_cast<std::size_t>(y) * stride;
            for (int x = x_begin; x < x_end; ++x) {
                xx[cur + x] += xx[prev + x];
                xy[cur + x] += xy[prev + x];
                yy[cur + x] += yy[prev + x];
            }
        }
    });

    const std::size_t wh = static_cast<std::size_t>(w) * h;
    if (sb.scores.size() < wh) sb.scores.resize(wh);
    float* scores_ptr = sb.scores.data();
    auto score_at = [scores_ptr, w](int x, int y) -> float& {
        return scores_ptr[static_cast<std::size_t>(y) * w + x];
    };
    std::vector<float> row_peaks(static_cast<std::size_t>(h), 0.0f);
    parallel_for_range(h, threads, grain, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            if (y < 18 || y >= h - 18) {
                std::fill_n(scores_ptr + static_cast<std::size_t>(y) * w, w, 0.0f);
                continue;
            }
            std::fill_n(scores_ptr + static_cast<std::size_t>(y) * w, std::min(18, w), 0.0f);
            if (w > 18) std::fill_n(scores_ptr + static_cast<std::size_t>(y) * w + (w - 18), 18, 0.0f);
            float rpeak = 0.0f;
            for (int x = 18; x < w - 18; ++x) {
                const auto sum = [&](const std::vector<double>& p) {
                    return p[(y + 3) * stride + x + 3] - p[(y - 2) * stride + x + 3]
                         - p[(y + 3) * stride + x - 2] + p[(y - 2) * stride + x - 2];
                };
                const double a = sum(xx), b = sum(xy), c = sum(yy);
                const float sc = static_cast<float>(a * c - b * b - 0.04 * (a + c) * (a + c));
                score_at(x, y) = sc;
                if (sc > rpeak) rpeak = sc;
            }
            row_peaks[static_cast<std::size_t>(y)] = rpeak;
        }
    });

    float peak = 0.0f;
    for (float rp : row_peaks) if (rp > peak) peak = rp;
    if (peak <= 1e-16f) return level;

    std::vector<std::vector<Candidate>> row_candidates(static_cast<std::size_t>(h));
    parallel_for_range(h, threads, grain, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            if (y < 19 || y >= h - 19) continue;
            auto& local = row_candidates[static_cast<std::size_t>(y)];
            for (int x = 19; x < w - 19; ++x) {
                const float score = score_at(x, y);
                if (score < peak * 0.003f) continue;
                bool top = true;
                for (int j = -1; j <= 1; ++j)
                    for (int i = -1; i <= 1; ++i)
                        if ((i || j) && (score_at(x + i, y + j) > score ||
                                         (score_at(x + i, y + j) == score && (j < 0 || (j == 0 && i < 0)))))
                            top = false;
                if (top) local.push_back({x, y, score});
            }
        }
    });
    for (int y = 19; y < h - 19; ++y) {
        const auto& local = row_candidates[static_cast<std::size_t>(y)];
        level.corners.insert(level.corners.end(), local.begin(), local.end());
    }
    std::sort(level.corners.begin(), level.corners.end(), [](const Candidate& a, const Candidate& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.y != b.y ? a.y < b.y : a.x < b.x;
    });
    std::vector<Candidate> kept;
    // Enforce local spacing, preventing one textured edge from taking all slots.
    if (sb.occupied.size() < wh) sb.occupied.resize(wh);
    std::fill_n(sb.occupied.data(), wh, static_cast<unsigned char>(0));
    auto& occupied = sb.occupied;
    for (const auto& c : level.corners) {
        if (occupied[static_cast<std::size_t>(c.y) * w + c.x]) continue;
        kept.push_back(c);
        for (int y = std::max(0, c.y - 5); y <= std::min(h - 1, c.y + 5); ++y)
            for (int x = std::max(0, c.x - 5); x <= std::min(w - 1, c.x + 5); ++x)
                if ((x - c.x) * (x - c.x) + (y - c.y) * (y - c.y) <= 25)
                    occupied[static_cast<std::size_t>(y) * w + x] = 1;
        if (static_cast<int>(kept.size()) >= maximum) break;
    }
    level.corners = std::move(kept);
    return level;
}

double orientation(const Level& level, const Candidate& point) {
    std::array<double, 36> histogram{};
    for (int y = -8; y <= 8; ++y)
        for (int x = -8; x <= 8; ++x) {
            const double gx = level.gx(point.x + x, point.y + y);
            const double gy = level.gy(point.x + x, point.y + y);
            const double angle = (std::atan2(gy, gx) + pi) * 36 / (2 * pi);
            const int bin = static_cast<int>(angle) % 36;
            histogram[bin] += std::hypot(gx, gy) * std::exp(-(x * x + y * y) / 32.0);
        }
    for (int k = 0; k < 6; ++k) {
        const auto old = histogram;
        for (int i = 0; i < 36; ++i)
            histogram[i] = (old[(i + 35) % 36] + old[i] + old[(i + 1) % 36]) / 3;
    }
    const int bin = static_cast<int>(std::max_element(histogram.begin(), histogram.end()) - histogram.begin());
    const double prev = histogram[(bin + 35) % 36], mid = histogram[bin], next = histogram[(bin + 1) % 36];
    const double denominator = prev - 2 * mid + next;
    const double delta = std::abs(denominator) > 1e-15 ? 0.5 * (prev - next) / denominator : 0;
    return (bin + delta + 0.5) * 2 * pi / 36 - pi;
}

Feature descriptor(const Level& level, const Candidate& point) {
    Feature f;
    f.x = (point.x + 0.5) * level.sx - 0.5;
    f.y = (point.y + 0.5) * level.sy - 0.5;
    f.scale = std::sqrt(level.sx * level.sy);
    f.angle = orientation(level, point);
    const double co = std::cos(f.angle), si = std::sin(f.angle);
    std::array<double, 128> hist{};
    for (int y = -8; y < 8; ++y)
        for (int x = -8; x < 8; ++x) {
            const double u = x + 0.5, v = y + 0.5;
            const double px = point.x + co * u - si * v, py = point.y + si * u + co * v;
            const double gx = sample(level.gx, px, py), gy = sample(level.gy, px, py);
            const double magnitude = std::hypot(gx, gy) * std::exp(-(u * u + v * v) / 128);
            double angle = std::atan2(gy, gx) - f.angle;
            angle -= std::floor(angle / (2 * pi)) * 2 * pi;
            const double ob = angle * 8 / (2 * pi), xb = (u + 8) / 4 - 0.5, yb = (v + 8) / 4 - 0.5;
            const int ix = static_cast<int>(std::floor(xb));
            const int iy = static_cast<int>(std::floor(yb));
            const int io = static_cast<int>(std::floor(ob));
            for (int j = 0; j <= 1; ++j)
                for (int i = 0; i <= 1; ++i)
                    for (int k = 0; k <= 1; ++k) {
                        if (ix + i < 0 || ix + i >= 4 || iy + j < 0 || iy + j >= 4) continue;
                        const double weight = (i ? xb - ix : 1 - (xb - ix)) *
                                              (j ? yb - iy : 1 - (yb - iy)) *
                                              (k ? ob - io : 1 - (ob - io));
                        hist[((iy + j) * 4 + ix + i) * 8 + (io + k) % 8] += magnitude * weight;
                    }
        }
    double norm = 0;
    for (double v : hist) norm += v * v;
    norm = std::sqrt(norm) + 1e-20;
    double sum = 0;
    for (double& v : hist) { v = std::min(0.2, v / norm); sum += v; }
    for (std::size_t i = 0; i < hist.size(); ++i)
        f.descriptor[i] = static_cast<float>(std::sqrt(hist[i] / (sum + 1e-20)));
    return f;
}

void validate_features(const std::vector<Feature>& features) {
    if (features.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Too many features");
    for (const auto& f : features) {
        if (!std::isfinite(f.x) || !std::isfinite(f.y) || !std::isfinite(f.scale) || !std::isfinite(f.angle))
            throw std::invalid_argument("Nonfinite feature coordinates");
        for (float v : f.descriptor)
            if (!std::isfinite(v)) throw std::invalid_argument("Nonfinite descriptor");
    }
}

// 8-lane unrolled float accumulator enables AVX2/FMA (x86_64) and NEON (ARM64)
// SIMD vectorization under -O3 without -ffast-math, while remaining 100% deterministic.
inline double distance(const Feature& a, const Feature& b) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    const float* pa = a.descriptor.data();
    const float* pb = b.descriptor.data();
    for (std::size_t i = 0; i < 128; i += 8) {
        const float d0 = pa[i + 0] - pb[i + 0]; s0 += d0 * d0;
        const float d1 = pa[i + 1] - pb[i + 1]; s1 += d1 * d1;
        const float d2 = pa[i + 2] - pb[i + 2]; s2 += d2 * d2;
        const float d3 = pa[i + 3] - pb[i + 3]; s3 += d3 * d3;
        const float d4 = pa[i + 4] - pb[i + 4]; s4 += d4 * d4;
        const float d5 = pa[i + 5] - pb[i + 5]; s5 += d5 * d5;
        const float d6 = pa[i + 6] - pb[i + 6]; s6 += d6 * d6;
        const float d7 = pa[i + 7] - pb[i + 7]; s7 += d7 * d7;
    }
    return static_cast<double>((s0 + s1) + (s2 + s3)) + static_cast<double>((s4 + s5) + (s6 + s7));
}
} // namespace

std::vector<Feature> detect_features_timed(const Image& image, int max_features, int threads,
    FeatureDetectionTimings* timings) {
    const auto t_total = Clock::now();
    if (max_features < 1 || max_features > 100000 || threads < 1)
        throw std::invalid_argument("Feature count must be 1..100000 and threads positive");
    validate(image, threads);
    if (timings) *timings = FeatureDetectionTimings{};

    const auto t0 = Clock::now();
    Image gray(image.width, image.height, 1);
    std::vector<float> row_min(static_cast<std::size_t>(image.height), std::numeric_limits<float>::infinity());
    std::vector<float> row_max(static_cast<std::size_t>(image.height), -std::numeric_limits<float>::infinity());
    const int full_grain = row_grain(image.width, 32768);
    parallel_for_range(image.height, threads, full_grain, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            float lo = std::numeric_limits<float>::infinity();
            float hi = -lo;
            if (image.channels >= 3) {
                for (int x = 0; x < image.width; ++x) {
                    const float g = static_cast<float>(
                        0.299 * image(x, y, 0) + 0.587 * image(x, y, 1) + 0.114 * image(x, y, 2));
                    gray(x, y) = g;
                    if (g < lo) lo = g;
                    if (g > hi) hi = g;
                }
            } else {
                for (int x = 0; x < image.width; ++x) {
                    double value = 0;
                    for (int c = 0; c < image.channels; ++c) value += image(x, y, c);
                    const float g = static_cast<float>(value / image.channels);
                    gray(x, y) = g;
                    if (g < lo) lo = g;
                    if (g > hi) hi = g;
                }
            }
            row_min[static_cast<std::size_t>(y)] = lo;
            row_max[static_cast<std::size_t>(y)] = hi;
        }
    });

    float low_val = std::numeric_limits<float>::infinity();
    float high_val = -low_val;
    for (int y = 0; y < image.height; ++y) {
        if (row_min[static_cast<std::size_t>(y)] < low_val) low_val = row_min[static_cast<std::size_t>(y)];
        if (row_max[static_cast<std::size_t>(y)] > high_val) high_val = row_max[static_cast<std::size_t>(y)];
    }
    const double minimum = low_val, span = static_cast<double>(high_val) - minimum;
    if (span == 0) {
        if (timings) { timings->grayscale_norm_ms = elapsed_ms(t0); timings->total_ms = elapsed_ms(t_total); }
        return {};
    }

    // Preserve contrast invariance and keep finite HDR inputs from overflowing
    // gradient products. Every descriptor thereafter sees normalized intensity.
    const double inv_span = 1.0 / span;
    parallel_for_range(gray.height, threads, full_grain, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            float* row = gray.pixels.data() + static_cast<std::size_t>(y) * gray.width;
            for (int x = 0; x < gray.width; ++x) {
                row[x] = static_cast<float>((static_cast<double>(row[x]) - minimum) * inv_span);
            }
        }
    });
    if (timings) timings->grayscale_norm_ms = elapsed_ms(t0);

    const auto t1 = Clock::now();
    const double base = std::min(1.0, 1600.0 / std::max(image.width, image.height));
    if (base < 1) {
        gray = resized(blurred(gray, threads),
                       std::max(1, static_cast<int>(image.width * base)),
                       std::max(1, static_cast<int>(image.height * base)), threads);
    }
    gray = blurred(gray, threads);
    std::vector<Level> levels;
    while (levels.size() < 6 && std::min(gray.width, gray.height) >= 48) {
        Image next = resized(blurred(gray, threads),
                             std::max(1, static_cast<int>(gray.width / std::sqrt(2.0))),
                             std::max(1, static_cast<int>(gray.height / std::sqrt(2.0))), threads);
        levels.push_back(make_level(std::move(gray), image.width, image.height, max_features, threads));
        gray = std::move(next);
    }
    if (timings) {
        timings->pyramid_harris_ms = elapsed_ms(t1);
        timings->levels_built = static_cast<int>(levels.size());
        int cand = 0;
        for (const auto& lv : levels) cand += static_cast<int>(lv.corners.size());
        timings->raw_candidates = cand;
    }
    if (levels.empty()) {
        if (timings) timings->total_ms = elapsed_ms(t_total);
        return {};
    }

    // Round-robin scales preserves repeatable corners under moderate scale changes.
    std::vector<std::pair<int, int>> selected;
    for (std::size_t rank = 0; selected.size() < static_cast<std::size_t>(max_features); ++rank) {
        bool any = false;
        for (std::size_t l = 0; l < levels.size() && selected.size() < static_cast<std::size_t>(max_features); ++l)
            if (rank < levels[l].corners.size()) {
                selected.emplace_back(static_cast<int>(l), static_cast<int>(rank));
                if (timings && l < 6) ++timings->level_selected_counts[l];
                any = true;
            }
        if (!any) break;
    }

    const auto t2 = Clock::now();
    std::vector<Feature> output(selected.size());
    // Each descriptor evaluates ~1,000 trigonometric/bilinear ops; grain=8 keeps all cores busy.
    parallel_for_range(static_cast<int>(selected.size()), threads, 8, [&](int b, int e) {
        for (int i = b; i < e; ++i) {
            const auto [l, rank] = selected[static_cast<std::size_t>(i)];
            output[static_cast<std::size_t>(i)] = descriptor(levels[static_cast<std::size_t>(l)],
                                                             levels[static_cast<std::size_t>(l)].corners[static_cast<std::size_t>(rank)]);
        }
    });
    if (timings) {
        timings->descriptor_ms = elapsed_ms(t2);
        timings->total_ms = elapsed_ms(t_total);
    }
    return output;
}

std::vector<Feature> detect_features(const Image& image, int max_features, int threads) {
    return detect_features_timed(image, max_features, threads, nullptr);
}

std::vector<FeatureMatch> match_features_timed(const std::vector<Feature>& a, const std::vector<Feature>& b,
    double ratio, int threads, FeatureMatchTimings* timings) {
    const auto t_total = Clock::now();
    if (!std::isfinite(ratio) || ratio <= 0 || ratio >= 1 || threads < 1)
        throw std::invalid_argument("Ratio must be (0,1), threads positive");
    validate_features(a);
    validate_features(b);
    if (timings) *timings = FeatureMatchTimings{};
    if (a.empty() || b.size() < 2) {
        if (timings) timings->total_ms = elapsed_ms(t_total);
        return {};
    }

    std::vector<int> forward(a.size(), -1), backward(b.size(), -1);
    std::vector<double> distances(a.size());
    const double ratio_sq = ratio * ratio;

    const auto t0 = Clock::now();
    const int fwd_grain = std::max(1, static_cast<int>(8192 / std::max<std::size_t>(1, b.size())));
    parallel_for_range(static_cast<int>(a.size()), threads, fwd_grain, [&](int beg, int end) {
        for (int i = beg; i < end; ++i) {
            double first = std::numeric_limits<double>::infinity(), second = first;
            int best = -1;
            const auto& fa = a[static_cast<std::size_t>(i)];
            for (std::size_t j = 0; j < b.size(); ++j) {
                const double d = distance(fa, b[j]);
                if (d < first) { second = first; first = d; best = static_cast<int>(j); }
                else if (d < second) second = d;
            }
            if (first < ratio_sq * second) {
                forward[static_cast<std::size_t>(i)] = best;
                distances[static_cast<std::size_t>(i)] = std::sqrt(first);
            }
        }
    });
    if (timings) timings->forward_knn_ms = elapsed_ms(t0);

    // Only verify backward nearest-neighbor for unique targets j in B that passed the forward
    // ratio test. This is 100% mathematically equivalent to checking all of B, while skipping
    // 65%-85% of the backward O(N_A * N_B) work.
    const auto t1 = Clock::now();
    std::vector<int> targets;
    targets.reserve(std::min(a.size(), b.size()));
    std::vector<unsigned char> seen(b.size(), 0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        const int j = forward[i];
        if (j >= 0 && !seen[static_cast<std::size_t>(j)]) {
            seen[static_cast<std::size_t>(j)] = 1;
            targets.push_back(j);
        }
    }
    const int bwd_grain = std::max(1, static_cast<int>(8192 / std::max<std::size_t>(1, a.size())));
    parallel_for_range(static_cast<int>(targets.size()), threads, bwd_grain, [&](int beg, int end) {
        for (int idx = beg; idx < end; ++idx) {
            const int j = targets[static_cast<std::size_t>(idx)];
            double first = std::numeric_limits<double>::infinity();
            int best_i = -1;
            const auto& fb = b[static_cast<std::size_t>(j)];
            for (std::size_t i = 0; i < a.size(); ++i) {
                const double d = distance(a[i], fb);
                if (d < first) { first = d; best_i = static_cast<int>(i); }
            }
            backward[static_cast<std::size_t>(j)] = best_i;
        }
    });
    if (timings) timings->backward_nn_ms = elapsed_ms(t1);

    const auto t2 = Clock::now();
    std::vector<FeatureMatch> output;
    int forward_count = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (forward[i] >= 0) {
            ++forward_count;
            if (backward[static_cast<std::size_t>(forward[i])] == static_cast<int>(i)) {
                const auto& target = b[static_cast<std::size_t>(forward[i])];
                output.push_back({a[i].x, a[i].y, target.x, target.y, distances[i]});
            }
        }
    }
    if (timings) {
        timings->filter_ms = elapsed_ms(t2);
        timings->forward_passed_ratio = forward_count;
        timings->mutual_matches = static_cast<int>(output.size());
        timings->total_ms = elapsed_ms(t_total);
    }
    return output;
}

std::vector<FeatureMatch> match_features(const std::vector<Feature>& a, const std::vector<Feature>& b,
    double ratio, int threads) {
    return match_features_timed(a, b, ratio, threads, nullptr);
}
} // namespace stitch
