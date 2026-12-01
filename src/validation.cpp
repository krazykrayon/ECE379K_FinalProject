#include "stitch/detail/validation.hpp"
#include "stitch/parallel.hpp"
#include <stdexcept>

namespace stitch::detail {
namespace {
void validate_storage(const Image &image, int threads) {
    if (image.width <= 0 || image.height <= 0 || image.channels <= 0)
        throw std::invalid_argument("Image dimensions and channels must be positive");
    const auto w = std::size_t(image.width), h = std::size_t(image.height),
               c = std::size_t(image.channels);
    const auto limit = image.pixels.max_size();
    if (w > limit / h || w * h > limit / c || image.pixels.size() != w * h * c)
        throw std::invalid_argument("Image storage does not match its dimensions");
    validate_finite_samples(image.pixels, threads);
}
} // namespace

// Keep GPU host validation outside the numerical CPU blender translation unit.
void validate_blend_images(const Image &a, const Image &b, const Image &mask, int levels,
                           int threads) {
    if (levels < 1 || threads < 1 || threads > 256)
        throw std::invalid_argument("Positive levels and 1..256 host workers required");
    validate_storage(a, threads);
    validate_storage(b, threads);
    validate_storage(mask, threads);
    if (a.width != b.width || a.height != b.height || a.channels != b.channels ||
        mask.width != a.width || mask.height != a.height || mask.channels != 1)
        throw std::invalid_argument("Blend requires equal images and a one-channel mask");
    parallel_ranges(
        mask.pixels.size(), threads,
        [&](std::size_t first, std::size_t last) {
            for (auto i = first; i < last; ++i)
                if (mask.pixels[i] < 0 || mask.pixels[i] > 1)
                    throw std::invalid_argument("Mask weights must lie in [0,1]");
        },
        image_grain);
}
} // namespace stitch::detail
