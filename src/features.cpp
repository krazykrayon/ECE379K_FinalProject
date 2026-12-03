#include "stitch/features.hpp"
#include "stitch/parallel.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>

namespace stitch {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
constexpr double pi = std::numbers::pi;
// Static chunks avoid one shared atomic operation per row or descriptor.
template <class F> void parallel_for(int count, int threads, const F &work) {
    parallel_ranges(std::size_t(count), threads, [&](std::size_t first, std::size_t last) {
        for (auto i = first; i < last; ++i)
            work(static_cast<int>(i));
    });
}
template <class F> void image_rows(int height, int width, int threads, const F &work) {
    parallel_image_rows(height, std::size_t(width), threads, [&](int first, int last) {
        for (int y = first; y < last; ++y)
            work(y);
    });
}
void validate_image(const Image &image, int threads) {
    if (image.width <= 0 || image.height <= 0 || image.channels <= 0)
        throw std::invalid_argument("Feature input dimensions must be positive");
    const auto w = static_cast<std::size_t>(image.width),
               h = static_cast<std::size_t>(image.height);
    const auto c = static_cast<std::size_t>(image.channels), max = image.pixels.max_size();
    if (w > max / h || w * h > max / c || image.pixels.size() != w * h * c)
        throw std::invalid_argument("Feature image storage mismatch");
    validate_finite_samples(image.pixels, threads);
}
float sample_bilinear(const Image &image, double x, double y) {
    x = std::clamp(x, 0.0, double(image.width - 1));
    y = std::clamp(y, 0.0, double(image.height - 1));
    const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    const int x1 = std::min(x0 + 1, image.width - 1), y1 = std::min(y0 + 1, image.height - 1);
    const double fx = x - x0, fy = y - y0;
    return static_cast<float>((1 - fy) * ((1 - fx) * image(x0, y0) + fx * image(x1, y0)) +
                              fy * ((1 - fx) * image(x0, y1) + fx * image(x1, y1)));
}
Image resize_grayscale(const Image &input, int width, int height, int threads) {
    Image output(width, height, 1);
    image_rows(height, width, threads, [&](int y) {
        for (int x = 0; x < width; ++x)
            output(x, y) = sample_bilinear(input, (x + .5) * input.width / width - .5,
                                           (y + .5) * input.height / height - .5);
    });
    return output;
}
Image gaussian_blur(const Image &input, int threads) {
    constexpr float k[]{1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
    const int w = input.width, h = input.height;
    Image tmp(w, h, 1), out(w, h, 1);
    image_rows(h, w, threads, [&](int y) {
        const float *src = input.pixels.data() + static_cast<std::size_t>(y) * w;
        float *dst = tmp.pixels.data() + static_cast<std::size_t>(y) * w;
        const int left_end = std::min(2, w);
        for (int x = 0; x < left_end; ++x) {
            float v = 0;
            for (int i = -2; i <= 2; ++i)
                v += k[i + 2] * src[std::clamp(x + i, 0, w - 1)];
            dst[x] = v;
        }
        for (int x = 2; x < w - 2; ++x) {
            float v = 0;
            v += k[0] * src[x - 2];
            v += k[1] * src[x - 1];
            v += k[2] * src[x];
            v += k[3] * src[x + 1];
            v += k[4] * src[x + 2];
            dst[x] = v;
        }
        for (int x = std::max(left_end, w - 2); x < w; ++x) {
            float v = 0;
            for (int i = -2; i <= 2; ++i)
                v += k[i + 2] * src[std::clamp(x + i, 0, w - 1)];
            dst[x] = v;
        }
    });
    image_rows(h, w, threads, [&](int y) {
        const float *r0 =
            tmp.pixels.data() + static_cast<std::size_t>(std::clamp(y - 2, 0, h - 1)) * w;
        const float *r1 =
            tmp.pixels.data() + static_cast<std::size_t>(std::clamp(y - 1, 0, h - 1)) * w;
        const float *r2 = tmp.pixels.data() + static_cast<std::size_t>(y) * w;
        const float *r3 =
            tmp.pixels.data() + static_cast<std::size_t>(std::clamp(y + 1, 0, h - 1)) * w;
        const float *r4 =
            tmp.pixels.data() + static_cast<std::size_t>(std::clamp(y + 2, 0, h - 1)) * w;
        float *dst = out.pixels.data() + static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            float v = 0;
            v += k[0] * r0[x];
            v += k[1] * r1[x];
            v += k[2] * r2[x];
            v += k[3] * r3[x];
            v += k[4] * r4[x];
            dst[x] = v;
        }
    });
    return out;
}
struct Candidate {
    int x, y;
    float score;
};
struct Level {
    Image image, gx, gy;
    std::vector<Candidate> corners;
    double sx, sy;
};
Level build_feature_level(Image image, int ow, int oh, int maximum, int threads) {
    Level level{std::move(image), {}, {}, {}, 0, 0};
    const int w = level.image.width, h = level.image.height;
    level.sx = double(ow) / w;
    level.sy = double(oh) / h;
    level.gx = Image(w, h, 1);
    level.gy = Image(w, h, 1);
    image_rows(h, w, threads, [&](int y) {
        const float *row = level.image.pixels.data() + static_cast<std::size_t>(y) * w;
        const float *row_p =
            level.image.pixels.data() + static_cast<std::size_t>(std::min(y + 1, h - 1)) * w;
        const float *row_m =
            level.image.pixels.data() + static_cast<std::size_t>(std::max(y - 1, 0)) * w;
        float *gx_row = level.gx.pixels.data() + static_cast<std::size_t>(y) * w;
        float *gy_row = level.gy.pixels.data() + static_cast<std::size_t>(y) * w;
        gx_row[0] = .5f * (row[std::min(1, w - 1)] - row[0]);
        gy_row[0] = .5f * (row_p[0] - row_m[0]);
        for (int x = 1; x < w - 1; ++x) {
            gx_row[x] = .5f * (row[x + 1] - row[x - 1]);
            gy_row[x] = .5f * (row_p[x] - row_m[x]);
        }
        if (w > 1) {
            gx_row[w - 1] = .5f * (row[w - 1] - row[w - 2]);
            gy_row[w - 1] = .5f * (row_p[w - 1] - row_m[w - 1]);
        }
    });
    // Integral tensors make a 5x5 Harris integration window constant work.
    // Uninitialized storage avoids serial zero-fill and enables parallel NUMA first-touch;
    // row 0 and col 0 are explicitly zeroed before horizontal and vertical prefix passes.
    const auto stride = static_cast<std::size_t>(w) + 1;
    const auto integral_size = stride * (static_cast<std::size_t>(h) + 1);
    std::unique_ptr<double[]> xx(new double[integral_size]);
    std::unique_ptr<double[]> xy(new double[integral_size]);
    std::unique_ptr<double[]> yy(new double[integral_size]);
    std::fill_n(xx.get(), stride, 0.0);
    std::fill_n(xy.get(), stride, 0.0);
    std::fill_n(yy.get(), stride, 0.0);
    image_rows(h, w, threads, [&](int y) {
        double sx = 0, sxy = 0, sy = 0;
        const auto row = static_cast<std::size_t>(y + 1) * stride;
        xx[row] = 0;
        xy[row] = 0;
        yy[row] = 0;
        const float *gx_row = level.gx.pixels.data() + static_cast<std::size_t>(y) * w;
        const float *gy_row = level.gy.pixels.data() + static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const double a = gx_row[x], b = gy_row[x];
            sx += a * a;
            sxy += a * b;
            sy += b * b;
            xx[row + x + 1] = sx;
            xy[row + x + 1] = sxy;
            yy[row + x + 1] = sy;
        }
    });
    parallel_for((w + 31) / 32, threads, [&](int stripe) {
        const int begin = 1 + stripe * 32, end = std::min(w + 1, begin + 32);
        for (int y = 0; y < h; ++y) {
            const auto cur = static_cast<std::size_t>(y + 1) * stride,
                       prev = static_cast<std::size_t>(y) * stride;
            for (int x = begin; x < end; ++x) {
                xx[cur + x] += xx[prev + x];
                xy[cur + x] += xy[prev + x];
                yy[cur + x] += yy[prev + x];
            }
        }
    });
    Image scores(w, h, 1);
    std::vector<float> row_peaks(h);
    image_rows(h, w, threads, [&](int y) {
        if (y < 18 || y >= h - 18)
            return;
        float local_peak = 0.0f;
        const auto r_hi = static_cast<std::size_t>(y + 3) * stride;
        const auto r_lo = static_cast<std::size_t>(y - 2) * stride;
        float *score_row = scores.pixels.data() + static_cast<std::size_t>(y) * w;
        for (int x = 18; x < w - 18; ++x) {
            const auto sum = [&](const double *p) {
                return p[r_hi + x + 3] - p[r_lo + x + 3] - p[r_hi + x - 2] + p[r_lo + x - 2];
            };
            const double a = sum(xx.get()), b = sum(xy.get()), c = sum(yy.get());
            const float s = static_cast<float>(a * c - b * b - .04 * (a + c) * (a + c));
            score_row[x] = s;
            local_peak = std::max(local_peak, s);
        }
        row_peaks[y] = local_peak;
    });
    const float peak = *std::max_element(row_peaks.begin(), row_peaks.end());
    if (peak <= 1e-16f)
        return level;
    std::vector<std::vector<Candidate>> row_candidates(static_cast<std::size_t>(h));
    image_rows(h, w, threads, [&](int y) {
        if (y < 19 || y >= h - 19)
            return;
        auto &local = row_candidates[static_cast<std::size_t>(y)];
        for (int x = 19; x < w - 19; ++x) {
            const float score = scores(x, y);
            if (score < peak * .003f)
                continue;
            bool top = true;
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i)
                    if ((i || j) &&
                        (scores(x + i, y + j) > score ||
                         (scores(x + i, y + j) == score && (j < 0 || (j == 0 && i < 0)))))
                        top = false;
            if (top)
                local.push_back({x, y, score});
        }
    });
    for (int y = 19; y < h - 19; ++y) {
        const auto &local = row_candidates[static_cast<std::size_t>(y)];
        level.corners.insert(level.corners.end(), local.begin(), local.end());
    }
    std::sort(level.corners.begin(), level.corners.end(),
              [](const Candidate &a, const Candidate &b) {
                  if (a.score != b.score)
                      return a.score > b.score;
                  return a.y != b.y ? a.y < b.y : a.x < b.x;
              });
    std::vector<Candidate> kept;
    // Enforce local spacing, preventing one textured edge from taking all slots.
    std::vector<unsigned char> occupied(static_cast<std::size_t>(w) * h);
    for (const auto &c : level.corners) {
        if (occupied[static_cast<std::size_t>(c.y) * w + c.x])
            continue;
        kept.push_back(c);
        for (int y = std::max(0, c.y - 5); y <= std::min(h - 1, c.y + 5); ++y)
            for (int x = std::max(0, c.x - 5); x <= std::min(w - 1, c.x + 5); ++x)
                if ((x - c.x) * (x - c.x) + (y - c.y) * (y - c.y) <= 25)
                    occupied[static_cast<std::size_t>(y) * w + x] = 1;
        if (static_cast<int>(kept.size()) >= maximum)
            break;
    }
    level.corners = std::move(kept);
    return level;
}
double dominant_orientation(const Level &level, const Candidate &point) {
    static const auto weights = [] {
        std::array<double, 17 * 17> table{};
        for (int y = -8; y <= 8; ++y)
            for (int x = -8; x <= 8; ++x)
                table[static_cast<std::size_t>((y + 8) * 17 + (x + 8))] =
                    std::exp(-(x * x + y * y) / 32.0);
        return table;
    }();
    std::array<double, 36> histogram{};
    for (int y = -8; y <= 8; ++y)
        for (int x = -8; x <= 8; ++x) {
            const double gx = level.gx(point.x + x, point.y + y),
                         gy = level.gy(point.x + x, point.y + y);
            const double angle = (std::atan2(gy, gx) + pi) * 36 / (2 * pi);
            const int bin = static_cast<int>(angle) % 36;
            histogram[bin] +=
                std::hypot(gx, gy) * weights[static_cast<std::size_t>((y + 8) * 17 + (x + 8))];
        }
    for (int k = 0; k < 6; ++k) {
        const auto old = histogram;
        for (int i = 0; i < 36; ++i)
            histogram[i] = (old[(i + 35) % 36] + old[i] + old[(i + 1) % 36]) / 3;
    }
    const int bin =
        static_cast<int>(std::max_element(histogram.begin(), histogram.end()) - histogram.begin());
    const double prev = histogram[(bin + 35) % 36], mid = histogram[bin],
                 next = histogram[(bin + 1) % 36];
    const double denominator = prev - 2 * mid + next;
    const double delta = std::abs(denominator) > 1e-15 ? .5 * (prev - next) / denominator : 0;
    return (bin + delta + .5) * 2 * pi / 36 - pi;
}
Feature describe_corner(const Level &level, const Candidate &point) {
    static const auto weights = [] {
        std::array<double, 16 * 16> table{};
        for (int y = -8; y < 8; ++y)
            for (int x = -8; x < 8; ++x) {
                const double u = x + .5, v = y + .5;
                table[static_cast<std::size_t>((y + 8) * 16 + (x + 8))] =
                    std::exp(-(u * u + v * v) / 128);
            }
        return table;
    }();
    Feature f;
    f.x = (point.x + .5) * level.sx - .5;
    f.y = (point.y + .5) * level.sy - .5;
    f.scale = std::sqrt(level.sx * level.sy);
    f.angle = dominant_orientation(level, point);
    const double co = std::cos(f.angle), si = std::sin(f.angle);
    std::array<double, 128> hist{};
    for (int y = -8; y < 8; ++y)
        for (int x = -8; x < 8; ++x) {
            const double u = x + .5, v = y + .5;
            const double px = point.x + co * u - si * v, py = point.y + si * u + co * v;
            const double gx = sample_bilinear(level.gx, px, py),
                         gy = sample_bilinear(level.gy, px, py);
            const double magnitude =
                std::hypot(gx, gy) * weights[static_cast<std::size_t>((y + 8) * 16 + (x + 8))];
            double angle = std::atan2(gy, gx) - f.angle;
            angle -= std::floor(angle / (2 * pi)) * 2 * pi;
            const double ob = angle * 8 / (2 * pi), xb = (u + 8) / 4 - .5, yb = (v + 8) / 4 - .5;
            const int ix = static_cast<int>(std::floor(xb)), iy = static_cast<int>(std::floor(yb)),
                      io = static_cast<int>(std::floor(ob));
            for (int j = 0; j <= 1; ++j)
                for (int i = 0; i <= 1; ++i)
                    for (int k = 0; k <= 1; ++k) {
                        if (ix + i < 0 || ix + i >= 4 || iy + j < 0 || iy + j >= 4)
                            continue;
                        const double weight = (i ? xb - ix : 1 - (xb - ix)) *
                                              (j ? yb - iy : 1 - (yb - iy)) *
                                              (k ? ob - io : 1 - (ob - io));
                        hist[((iy + j) * 4 + ix + i) * 8 + (io + k) % 8] += magnitude * weight;
                    }
        }
    double norm = 0;
    for (double v : hist)
        norm += v * v;
    norm = std::sqrt(norm) + 1e-20;
    double sum = 0;
    for (double &v : hist) {
        v = std::min(.2, v / norm);
        sum += v;
    }
    for (std::size_t i = 0; i < hist.size(); ++i)
        f.descriptor[i] = static_cast<float>(std::sqrt(hist[i] / (sum + 1e-20)));
    return f;
}
void validate_features(const std::vector<Feature> &features) {
    if (features.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Too many features");
    for (const auto &f : features) {
        if (!std::isfinite(f.x) || !std::isfinite(f.y) || !std::isfinite(f.scale) ||
            !std::isfinite(f.angle))
            throw std::invalid_argument("Nonfinite feature coordinates");
        for (float v : f.descriptor)
            if (!std::isfinite(v))
                throw std::invalid_argument("Nonfinite descriptor");
    }
}
double descriptor_distance(const Feature &a, const Feature &b) {
    double lanes[8]{};
    for (std::size_t i = 0; i < 128; i += 8) {
        for (std::size_t lane = 0; lane < 8; ++lane) {
            const double delta = a.descriptor[i + lane] - b.descriptor[i + lane];
            lanes[lane] += delta * delta;
        }
    }
    double result = 0;
    for (double value : lanes)
        result += value;
    return result;
}
} // namespace

namespace {

Image convert_to_grayscale(const Image &image, int threads,
                           std::vector<std::pair<float, float>> &extrema) {
    Image grayscale(image.width, image.height, 1);
    extrema.resize(image.height);
    image_rows(image.height, image.width, threads, [&](int y) {
        float low = std::numeric_limits<float>::infinity(), high = -low;
        for (int x = 0; x < image.width; ++x) {
            double intensity = 0;
            if (image.channels >= 3) {
                intensity = .299 * image(x, y, 0) + .587 * image(x, y, 1) + .114 * image(x, y, 2);
            } else {
                for (int channel = 0; channel < image.channels; ++channel) {
                    intensity += image(x, y, channel);
                }
                intensity /= image.channels;
            }
            grayscale(x, y) = static_cast<float>(intensity);
            low = std::min(low, grayscale(x, y));
            high = std::max(high, grayscale(x, y));
        }
        extrema[y] = {low, high};
    });
    return grayscale;
}

bool normalize_contrast(Image &grayscale, int threads,
                        const std::vector<std::pair<float, float>> &extrema) {
    float lowest = extrema.front().first, highest = extrema.front().second;
    for (const auto &[low, high] : extrema) {
        lowest = std::min(lowest, low);
        highest = std::max(highest, high);
    }
    const double minimum = lowest;
    const double range = static_cast<double>(highest) - minimum;
    if (range == 0) {
        return false;
    }
    // The shared range makes descriptors insensitive to affine exposure changes.
    image_rows(grayscale.height, grayscale.width, threads, [&](int y) {
        for (int x = 0; x < grayscale.width; ++x) {
            grayscale(x, y) =
                static_cast<float>((static_cast<double>(grayscale(x, y)) - minimum) / range);
        }
    });
    return true;
}

std::vector<Level> build_feature_pyramid(Image grayscale, int source_width, int source_height,
                                         int max_features, int threads) {
    const double resize_factor = std::min(1.0, 1600.0 / std::max(source_width, source_height));
    if (resize_factor < 1) {
        const int width = std::max(1, static_cast<int>(source_width * resize_factor));
        const int height = std::max(1, static_cast<int>(source_height * resize_factor));
        grayscale = resize_grayscale(gaussian_blur(grayscale, threads), width, height, threads);
    }
    grayscale = gaussian_blur(grayscale, threads);
    std::vector<Level> levels;
    while (levels.size() < 6 && std::min(grayscale.width, grayscale.height) >= 48) {
        const int next_width = std::max(1, static_cast<int>(grayscale.width / std::sqrt(2.0)));
        const int next_height = std::max(1, static_cast<int>(grayscale.height / std::sqrt(2.0)));
        Image next =
            resize_grayscale(gaussian_blur(grayscale, threads), next_width, next_height, threads);
        levels.push_back(build_feature_level(std::move(grayscale), source_width, source_height,
                                             max_features, threads));
        grayscale = std::move(next);
    }
    return levels;
}

std::vector<std::pair<int, int>> select_corners_across_scales(const std::vector<Level> &levels,
                                                              int max_features,
                                                              FeatureDetectionTimings *timings) {
    std::vector<std::pair<int, int>> selected;
    // Round-robin selection gives each scale an opportunity to contribute.
    for (std::size_t rank = 0; selected.size() < static_cast<std::size_t>(max_features); ++rank) {
        bool found_candidate = false;
        for (std::size_t level = 0;
             level < levels.size() && selected.size() < static_cast<std::size_t>(max_features);
             ++level) {
            if (rank < levels[level].corners.size()) {
                selected.emplace_back(static_cast<int>(level), static_cast<int>(rank));
                if (timings) {
                    ++timings->level_selected_counts[level];
                }
                found_candidate = true;
            }
        }
        if (!found_candidate) {
            break;
        }
    }
    return selected;
}

std::vector<Feature> describe_selected_corners(const std::vector<Level> &levels,
                                               const std::vector<std::pair<int, int>> &selected,
                                               int threads) {
    std::vector<Feature> descriptors(selected.size());
    parallel_for(static_cast<int>(selected.size()), threads, [&](int index) {
        const auto [level, rank] = selected[index];
        descriptors[index] = describe_corner(levels[level], levels[level].corners[rank]);
    });
    return descriptors;
}

} // namespace

std::vector<Feature> detect_features_timed(const Image &image, int max_features, int threads,
                                           FeatureDetectionTimings *timings) {
    const auto total_start = Clock::now();
    validate_image(image, threads);
    if (max_features < 1 || max_features > 100000 || threads < 1) {
        throw std::invalid_argument("Feature count must be 1..100000 and threads positive");
    }
    if (timings) {
        *timings = {};
    }

    // CPU feature pipeline: grayscale -> normalized contrast -> multiscale
    // Harris corners -> balanced scale selection -> oriented descriptors.
    const auto grayscale_start = Clock::now();
    std::vector<std::pair<float, float>> extrema;
    Image grayscale = convert_to_grayscale(image, threads, extrema);
    const bool has_contrast = normalize_contrast(grayscale, threads, extrema);
    if (timings) {
        timings->grayscale_norm_ms = elapsed_ms(grayscale_start);
    }
    if (!has_contrast) {
        if (timings) {
            timings->total_ms = elapsed_ms(total_start);
        }
        return {};
    }

    const auto pyramid_start = Clock::now();
    const auto levels = build_feature_pyramid(std::move(grayscale), image.width, image.height,
                                              max_features, threads);
    if (timings) {
        timings->pyramid_harris_ms = elapsed_ms(pyramid_start);
        timings->levels_built = static_cast<int>(levels.size());
        for (const auto &level : levels) {
            timings->raw_candidates += static_cast<int>(level.corners.size());
        }
    }
    const auto selected = select_corners_across_scales(levels, max_features, timings);
    const auto descriptor_start = Clock::now();
    auto features = describe_selected_corners(levels, selected, threads);
    if (timings) {
        timings->descriptor_ms = elapsed_ms(descriptor_start);
        timings->total_ms = elapsed_ms(total_start);
    }
    return features;
}

std::vector<Feature> detect_features(const Image &image, int max_features, int threads) {
    return detect_features_timed(image, max_features, threads, nullptr);
}

std::vector<FeatureMatch> match_features_timed(const std::vector<Feature> &a,
                                               const std::vector<Feature> &b, double ratio,
                                               int threads, FeatureMatchTimings *timings) {
    const auto t_total = Clock::now();
    if (!std::isfinite(ratio) || ratio <= 0 || ratio >= 1 || threads < 1)
        throw std::invalid_argument("Ratio must be (0,1), threads positive");
    validate_features(a);
    validate_features(b);
    if (timings)
        *timings = FeatureMatchTimings{};
    if (a.empty() || b.size() < 2) {
        if (timings)
            timings->total_ms = elapsed_ms(t_total);
        return {};
    }
    std::vector<int> forward(a.size(), -1), backward(b.size(), -1);
    std::vector<double> distances(a.size());
    const auto t0 = Clock::now();
    parallel_for(static_cast<int>(a.size()), threads, [&](int i) {
        double first = std::numeric_limits<double>::infinity(), second = first;
        int best = -1;
        for (std::size_t j = 0; j < b.size(); ++j) {
            const double d = descriptor_distance(a[i], b[j]);
            if (d < first) {
                second = first;
                first = d;
                best = static_cast<int>(j);
            } else if (d < second)
                second = d;
        }
        if (first < ratio * ratio * second) {
            forward[i] = best;
            distances[i] = std::sqrt(first);
        }
    });
    if (timings)
        timings->forward_knn_ms = elapsed_ms(t0);

    const auto t1 = Clock::now();
    // Only ratio-passing targets can survive the mutual-nearest test.
    // Preserve the same nearest-neighbor search and ascending-index tie rule.
    std::vector<unsigned char> needed(b.size());
    for (int target : forward)
        if (target >= 0)
            needed[target] = 1;
    std::vector<int> targets;
    for (std::size_t j = 0; j < needed.size(); ++j)
        if (needed[j])
            targets.push_back(static_cast<int>(j));
    parallel_for(static_cast<int>(targets.size()), threads, [&](int index) {
        const int j = targets[index];
        double first = std::numeric_limits<double>::infinity();
        int best = -1;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double d = descriptor_distance(a[i], b[j]);
            if (d < first) {
                first = d;
                best = static_cast<int>(i);
            }
        }
        backward[j] = best;
    });
    if (timings)
        timings->backward_nn_ms = elapsed_ms(t1);

    const auto t2 = Clock::now();
    std::vector<FeatureMatch> output;
    int forward_count = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (forward[i] >= 0) {
            ++forward_count;
            if (backward[forward[i]] == static_cast<int>(i)) {
                const auto &target = b[forward[i]];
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

std::vector<FeatureMatch> match_features(const std::vector<Feature> &a,
                                         const std::vector<Feature> &b, double ratio, int threads) {
    return match_features_timed(a, b, ratio, threads, nullptr);
}
} // namespace stitch
