#include "stitch/blend.hpp"
#include "stitch/thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <vector>

namespace stitch {
namespace {

void validate(const Image& image, int threads = 1) {
    if (image.width <= 0 || image.height <= 0 || image.channels <= 0 ||
        static_cast<std::size_t>(image.width) > image.pixels.max_size() / static_cast<std::size_t>(image.height) ||
        static_cast<std::size_t>(image.width) * image.height > image.pixels.max_size() / static_cast<std::size_t>(image.channels) ||
        image.pixels.size() != static_cast<std::size_t>(image.width) * image.height * image.channels)
        throw std::invalid_argument("Malformed or empty image");
    const std::size_t row_elems = static_cast<std::size_t>(image.width) * image.channels;
    const int min_rows = std::max(1, static_cast<int>(65536 / std::max<std::size_t>(1, row_elems)));
    std::atomic<bool> bad{false};
    parallel_for_range(image.height, threads, min_rows, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const float* row = image.pixels.data() + static_cast<std::size_t>(y) * row_elems;
            for (std::size_t i = 0; i < row_elems; ++i) {
                if (!std::isfinite(row[i])) { bad.store(true, std::memory_order_relaxed); return; }
            }
        }
    });
    if (bad.load(std::memory_order_relaxed))
        throw std::invalid_argument("Image contains non-finite samples");
}

void validate_threads(int threads) {
    if (threads < 1) throw std::invalid_argument("threads must be positive");
}

template<class Function>
void parallel_rows(int rows, int threads, std::size_t samples_per_row, const Function& function) {
    // Reuse persistent worker pool and enforce >= 128K samples (512 KB = 1 EPYC L2 cache)
    // per worker so coarse pyramid levels never wake excess threads across NUMA sockets.
    const int min_rows = std::max(1, static_cast<int>(131072 / std::max<std::size_t>(1, samples_per_row)));
    parallel_for_range(rows, threads, min_rows, function);
}

Image downsample(const Image& input, int threads) {
    constexpr float weights[] = {1.0f / 16, 4.0f / 16, 6.0f / 16, 4.0f / 16, 1.0f / 16};
    const int width = input.width / 2 + input.width % 2;
    const int height = input.height / 2 + input.height % 2;
    // Horizontal filtering decimates immediately to avoid a full-size temporary.
    Image horizontal(width, input.height, input.channels);
    parallel_rows(input.height, threads, static_cast<std::size_t>(width) * input.channels, [&](int begin, int end) {
        for (int y = begin; y < end; ++y)
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < input.channels; ++c) {
                    float value = 0;
                    for (int k = -2; k <= 2; ++k)
                        value += weights[k + 2] * input(static_cast<int>(std::clamp(2LL * x + k, 0LL, static_cast<long long>(input.width - 1))), y, c);
                    horizontal(x, y, c) = value;
                }
    });
    Image output(width, height, input.channels);
    parallel_rows(height, threads, static_cast<std::size_t>(width) * input.channels, [&](int begin, int end) {
        for (int y = begin; y < end; ++y)
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < input.channels; ++c) {
                    float value = 0;
                    for (int k = -2; k <= 2; ++k)
                        value += weights[k + 2] * horizontal(x, static_cast<int>(std::clamp(2LL * y + k, 0LL, static_cast<long long>(input.height - 1))), c);
                    output(x, y, c) = value;
                }
    });
    return output;
}

Image expand(const Image& input, int width, int height, int threads) {
    Image output(width, height, input.channels);
    parallel_rows(height, threads, static_cast<std::size_t>(width) * input.channels, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const int y0 = std::min(y / 2, input.height - 1);
            const int y1 = std::min(y0 + 1, input.height - 1);
            const float fy = (y % 2) * 0.5f;
            for (int x = 0; x < width; ++x) {
                const int x0 = std::min(x / 2, input.width - 1);
                const int x1 = std::min(x0 + 1, input.width - 1);
                const float fx = (x % 2) * 0.5f;
                for (int c = 0; c < input.channels; ++c) {
                    const float top = input(x0, y0, c) * (1 - fx) + input(x1, y0, c) * fx;
                    const float bottom = input(x0, y1, c) * (1 - fx) + input(x1, y1, c) * fx;
                    output(x, y, c) = top * (1 - fy) + bottom * fy;
                }
            }
        }
    });
    return output;
}

Image band_blend(const Image& a, const Image& b, const Image& mask,
                 const Image* expanded_a, const Image* expanded_b, int threads) {
    Image output(a.width, a.height, a.channels);
    parallel_rows(a.height, threads, static_cast<std::size_t>(a.width) * a.channels, [&](int begin, int end) {
        for (int y = begin; y < end; ++y)
            for (int x = 0; x < a.width; ++x) {
                const float weight = mask(x, y);
                for (int c = 0; c < a.channels; ++c) {
                    const float av = a(x, y, c) - (expanded_a ? (*expanded_a)(x, y, c) : 0.0f);
                    const float bv = b(x, y, c) - (expanded_b ? (*expanded_b)(x, y, c) : 0.0f);
                    output(x, y, c) = av * weight + bv * (1.0f - weight);
                }
            }
    });
    return output;
}

// Fuse three expansions and the Laplacian-band blend into reconstruction.
// This avoids three full-resolution RGB temporaries (about 285 MiB at 4K).
Image reconstruct(const Image& a, const Image& b, const Image& mask,
                  const Image& coarse_a, const Image& coarse_b,
                  const Image& coarse_output, int threads) {
    Image result(a.width, a.height, a.channels);
    parallel_rows(a.height, threads, static_cast<std::size_t>(a.width) * a.channels, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const int y0 = std::min(y / 2, coarse_a.height - 1);
            const int y1 = std::min(y0 + 1, coarse_a.height - 1);
            const float fy = (y % 2) * 0.5f;
            for (int x = 0; x < a.width; ++x) {
                const int x0 = std::min(x / 2, coarse_a.width - 1);
                const int x1 = std::min(x0 + 1, coarse_a.width - 1);
                const float fx = (x % 2) * 0.5f;
                const float weight = mask(x, y);
                for (int c = 0; c < a.channels; ++c) {
                    const auto expanded = [&](const Image& image) {
                        const float top = image(x0, y0, c) * (1 - fx) + image(x1, y0, c) * fx;
                        const float bottom = image(x0, y1, c) * (1 - fx) + image(x1, y1, c) * fx;
                        return top * (1 - fy) + bottom * fy;
                    };
                    const float av = a(x, y, c) - expanded(coarse_a);
                    const float bv = b(x, y, c) - expanded(coarse_b);
                    const float band = av * weight + bv * (1.0f - weight);
                    result(x, y, c) = expanded(coarse_output) + band;
                }
            }
        }
    });
    return result;
}

} // namespace

Image gaussian_downsample(const Image& input, int threads) {
    validate_threads(threads);
    validate(input, threads);
    return downsample(input, threads);
}

Image upsample_bilinear(const Image& input, int width, int height, int threads) {
    validate_threads(threads);
    validate(input, threads);
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("Expansion dimensions must be positive");
    return expand(input, width, height, threads);
}

Image blend_pair(const Image& a, const Image& b, const Image& mask, int levels, int threads) {
    validate_threads(threads);
    validate(a, threads); validate(b, threads); validate(mask, threads);
    if (a.width != b.width || a.height != b.height || a.channels != b.channels ||
        mask.width != a.width || mask.height != a.height || mask.channels != 1)
        throw std::invalid_argument("Blend requires matching images and a matching single-channel mask");
    if (levels < 1) throw std::invalid_argument("levels must be positive");
    std::atomic<bool> bad_mask{false};
    const int mask_grain = std::max(1, 65536 / std::max(1, mask.width));
    parallel_for_range(mask.height, threads, mask_grain, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const float* row = mask.pixels.data() + static_cast<std::size_t>(y) * mask.width;
            for (int x = 0; x < mask.width; ++x) {
                if (!(row[x] >= 0.0f && row[x] <= 1.0f)) { bad_mask.store(true, std::memory_order_relaxed); return; }
            }
        }
    });
    if (bad_mask.load(std::memory_order_relaxed))
        throw std::invalid_argument("Mask values must lie in [0,1]");

    // Borrow the finest level instead of duplicating caller-owned image buffers.
    std::vector<Image> ap, bp, mp;
    for (int level = 1; level < levels; ++level) {
        const auto& previous_a = ap.empty() ? a : ap.back();
        if (previous_a.width == 1 && previous_a.height == 1) break;
        ap.push_back(downsample(previous_a, threads));
        bp.push_back(downsample(bp.empty() ? b : bp.back(), threads));
        mp.push_back(downsample(mp.empty() ? mask : mp.back(), threads));
    }
    const auto at = [](const std::vector<Image>& pyramid, const Image& finest, std::size_t level) -> const Image& {
        return level == 0 ? finest : pyramid[level - 1];
    };
    const auto top = ap.size();
    Image output = band_blend(at(ap, a, top), at(bp, b, top), at(mp, mask, top), nullptr, nullptr, threads);
    for (std::size_t level = top; level > 0; --level) {
        output = reconstruct(at(ap, a, level - 1), at(bp, b, level - 1), at(mp, mask, level - 1),
                             at(ap, a, level), at(bp, b, level), output, threads);
    }
    return output;
}

} // namespace stitch
