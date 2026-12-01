#include "stitch/detail/validation.hpp"
#include "stitch/parallel.hpp"
#include "stitch/pyramid.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace stitch {
namespace {

using Clock = std::chrono::steady_clock;

double milliseconds_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void validate_image(const Image &image, int threads) {
    if (image.width <= 0 || image.height <= 0 || image.channels <= 0)
        throw std::invalid_argument("Image dimensions and channels must be positive");

    const auto width = static_cast<std::size_t>(image.width);
    const auto height = static_cast<std::size_t>(image.height);
    const auto channels = static_cast<std::size_t>(image.channels);
    const auto maximum = image.pixels.max_size();
    if (width > maximum / height || width * height > maximum / channels ||
        image.pixels.size() != width * height * channels)
        throw std::invalid_argument("Image storage does not match its dimensions");

    validate_finite_samples(image.pixels, threads);
}

void validate_options(int levels, int threads) {
    if (levels < 1)
        throw std::invalid_argument("Pyramid levels must be positive");
    if (threads < 1 || threads > 256)
        throw std::invalid_argument("CPU thread count must be between 1 and 256");
}

// Reflect without repeating the edge: [..., c, b | a, b, c | b, a, ...].
int reflect101(long long index, int length) {
    if (index >= 0 && index < length)
        return static_cast<int>(index);
    if (length == 1)
        return 0;

    const long long period = 2LL * (length - 1);
    index %= period;
    if (index < 0)
        index += period;
    return static_cast<int>(index < length ? index : period - index);
}

Image reduce_level(const Image &input, int threads) {
    constexpr float weights[] = {1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
    const int width = input.width / 2 + input.width % 2;
    const int height = input.height / 2 + input.height % 2;
    Image horizontal(width, input.height, input.channels);
    Image output(width, height, input.channels);

    // First filter across each row and retain source columns 0, 2, 4, ... .
    parallel_image_rows(
        input.height, std::size_t(input.width * input.channels), threads, [&](int first, int last) {
            for (int y = first; y < last; ++y) {
                for (int x = 0; x < width; ++x) {
                    for (int channel = 0; channel < input.channels; ++channel) {
                        float value = 0;
                        for (int tap = -2; tap <= 2; ++tap) {
                            const int source_x = reflect101(2LL * x + tap, input.width);
                            value += weights[tap + 2] * input(source_x, y, channel);
                        }
                        horizontal(x, y, channel) = value;
                    }
                }
            }
        });

    // Then filter down each column and retain source rows 0, 2, 4, ... .
    parallel_image_rows(
        height, std::size_t(width * input.channels), threads, [&](int first, int last) {
            for (int y = first; y < last; ++y) {
                for (int x = 0; x < width; ++x) {
                    for (int channel = 0; channel < input.channels; ++channel) {
                        float value = 0;
                        for (int tap = -2; tap <= 2; ++tap) {
                            const int source_y = reflect101(2LL * y + tap, input.height);
                            value += weights[tap + 2] * horizontal(x, source_y, channel);
                        }
                        output(x, y, channel) = value;
                    }
                }
            }
        });
    return output;
}

struct ExpansionTaps {
    int first;
    int count;
    float weights[3];
};

ExpansionTaps expansion_taps(int destination) {
    const int center = destination / 2;
    if (destination % 2 == 0)
        return {center - 1, 3, {0.125f, 0.75f, 0.125f}};
    return {center, 2, {0.5f, 0.5f, 0.0f}};
}

Image expand_level(const Image &input, int width, int height, int threads) {
    Image output(width, height, input.channels);
    parallel_image_rows(
        height, std::size_t(width * input.channels), threads, [&](int first, int last) {
            for (int y = first; y < last; ++y) {
                const auto vertical = expansion_taps(y);
                for (int x = 0; x < width; ++x) {
                    const auto horizontal = expansion_taps(x);
                    for (int channel = 0; channel < input.channels; ++channel) {
                        float value = 0;
                        for (int row = 0; row < vertical.count; ++row) {
                            const int source_y = reflect101(vertical.first + row, input.height);
                            float row_value = 0;
                            for (int column = 0; column < horizontal.count; ++column) {
                                const int source_x =
                                    reflect101(horizontal.first + column, input.width);
                                row_value +=
                                    horizontal.weights[column] * input(source_x, source_y, channel);
                            }
                            value += vertical.weights[row] * row_value;
                        }
                        output(x, y, channel) = value;
                    }
                }
            }
        });
    return output;
}

std::vector<Image> build_gaussian(const Image &image, int levels, int threads) {
    std::vector<Image> pyramid;
    pyramid.push_back(image);
    while (pyramid.size() < static_cast<std::size_t>(levels)) {
        const auto &previous = pyramid.back();
        if (previous.width == 1 && previous.height == 1)
            break;
        pyramid.push_back(reduce_level(previous, threads));
    }
    return pyramid;
}

std::vector<Image> build_laplacian(const std::vector<Image> &gaussian, int threads) {
    std::vector<Image> laplacian;
    laplacian.reserve(gaussian.size());
    for (std::size_t level = 0; level + 1 < gaussian.size(); ++level) {
        const auto &fine = gaussian[level];
        Image detail = expand_level(gaussian[level + 1], fine.width, fine.height, threads);
        parallel_image_rows(
            fine.height, std::size_t(fine.width * fine.channels), threads,
            [&](int first, int last) {
                const auto begin = static_cast<std::size_t>(first) * fine.width * fine.channels;
                const auto end = static_cast<std::size_t>(last) * fine.width * fine.channels;
                for (auto sample = begin; sample < end; ++sample)
                    detail.pixels[sample] = fine.pixels[sample] - detail.pixels[sample];
            });
        laplacian.push_back(std::move(detail));
    }
    // The smallest Gaussian image is retained as the reconstruction base.
    laplacian.push_back(gaussian.back());
    return laplacian;
}

Image mix_level(const Image &a, const Image &b, const Image &mask, int threads) {
    Image output(a.width, a.height, a.channels);
    parallel_image_rows(a.height, std::size_t(a.width * a.channels), threads,
                        [&](int first, int last) {
                            for (int y = first; y < last; ++y) {
                                for (int x = 0; x < a.width; ++x) {
                                    const float weight = mask(x, y);
                                    for (int channel = 0; channel < a.channels; ++channel)
                                        output(x, y, channel) = weight * a(x, y, channel) +
                                                                (1.0f - weight) * b(x, y, channel);
                                }
                            }
                        });
    return output;
}

Image reconstruct(const std::vector<Image> &bands, int threads) {
    Image output = bands.back();
    for (std::size_t level = bands.size() - 1; level > 0; --level) {
        const auto &detail = bands[level - 1];
        Image expanded = expand_level(output, detail.width, detail.height, threads);
        parallel_image_rows(
            detail.height, std::size_t(detail.width * detail.channels), threads,
            [&](int first, int last) {
                const auto begin = static_cast<std::size_t>(first) * detail.width * detail.channels;
                const auto end = static_cast<std::size_t>(last) * detail.width * detail.channels;
                for (auto sample = begin; sample < end; ++sample)
                    expanded.pixels[sample] += detail.pixels[sample];
            });
        output = std::move(expanded);
    }
    return output;
}

void validate_blend_inputs(const Image &a, const Image &b, const Image &mask, int threads) {
    validate_image(a, threads);
    validate_image(b, threads);
    validate_image(mask, threads);
    if (a.width != b.width || a.height != b.height || a.channels != b.channels ||
        mask.width != a.width || mask.height != a.height || mask.channels != 1)
        throw std::invalid_argument(
            "Blending requires equal images and a matching single-channel mask");
    parallel_ranges(
        mask.pixels.size(), threads,
        [&](std::size_t first, std::size_t last) {
            for (auto i = first; i < last; ++i)
                if (mask.pixels[i] < 0 || mask.pixels[i] > 1)
                    throw std::invalid_argument("Mask weights must be between zero and one");
        },
        image_grain);
}

} // namespace

namespace detail {
void validate_blend_images(const Image &a, const Image &b, const Image &mask, int levels,
                           int threads) {
    validate_options(levels, threads);
    validate_blend_inputs(a, b, mask, threads);
}
} // namespace detail

Image reduce_gaussian_cpu(const Image &input, int threads) {
    validate_image(input, threads);
    validate_options(1, threads);
    return reduce_level(input, threads);
}

Image expand_gaussian_cpu(const Image &input, int width, int height, int threads) {
    validate_image(input, threads);
    validate_options(1, threads);
    if (width <= 0 || height <= 0 || width / 2 + width % 2 != input.width ||
        height / 2 + height % 2 != input.height)
        throw std::invalid_argument("Expansion size must match the previous pyramid level");
    return expand_level(input, width, height, threads);
}

Pyramid decompose_cpu(const Image &input, int levels, int threads) {
    validate_image(input, threads);
    validate_options(levels, threads);
    Pyramid pyramid;
    pyramid.gaussian = build_gaussian(input, levels, threads);
    pyramid.laplacian = build_laplacian(pyramid.gaussian, threads);
    return pyramid;
}

Image blend_cpu(const Image &a, const Image &b, const Image &mask, int levels, int threads,
                BlendTimings *timings) {
    const auto total_start = Clock::now();
    validate_options(levels, threads);
    validate_blend_inputs(a, b, mask, threads);
    BlendTimings measured;
    Image output;
    {
        auto stage_start = Clock::now();
        const auto gaussian_a = build_gaussian(a, levels, threads);
        const auto gaussian_b = build_gaussian(b, levels, threads);
        const auto gaussian_mask = build_gaussian(mask, levels, threads);
        measured.gaussian_ms = milliseconds_since(stage_start);

        stage_start = Clock::now();
        const auto laplacian_a = build_laplacian(gaussian_a, threads);
        const auto laplacian_b = build_laplacian(gaussian_b, threads);
        measured.laplacian_ms = milliseconds_since(stage_start);

        stage_start = Clock::now();
        std::vector<Image> blended;
        blended.reserve(laplacian_a.size());
        for (std::size_t level = 0; level < laplacian_a.size(); ++level)
            blended.push_back(
                mix_level(laplacian_a[level], laplacian_b[level], gaussian_mask[level], threads));
        measured.mix_ms = milliseconds_since(stage_start);

        stage_start = Clock::now();
        output = reconstruct(blended, threads);
        measured.reconstruct_ms = milliseconds_since(stage_start);
    }
    measured.total_ms = milliseconds_since(total_start);
    if (timings)
        *timings = measured;
    return output;
}

} // namespace stitch
