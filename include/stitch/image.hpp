#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stitch {

// Row-major, interleaved, floating-point samples. RGB convention is [0,1].
// Accessors intentionally do not bounds-check in the processing hot path.
struct Image {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<float> pixels;

    Image() = default;
    Image(int w, int h, int c, float fill = 0.0f) : width(w), height(h), channels(c) {
        if (w <= 0 || h <= 0 || c <= 0)
            throw std::invalid_argument("Image dimensions and channels must be positive");
        const auto max = pixels.max_size();
        if (static_cast<std::size_t>(w) > max / static_cast<std::size_t>(h) ||
            static_cast<std::size_t>(w) * static_cast<std::size_t>(h) >
                max / static_cast<std::size_t>(c))
            throw std::length_error("Image dimensions overflow storage");
        pixels.assign(static_cast<std::size_t>(w) * h * c, fill);
    }

    bool empty() const noexcept {
        return pixels.empty();
    }
    float &operator()(int x, int y, int channel = 0) noexcept {
        return pixels[(static_cast<std::size_t>(y) * width + x) * channels + channel];
    }
    const float &operator()(int x, int y, int channel = 0) const noexcept {
        return pixels[(static_cast<std::size_t>(y) * width + x) * channels + channel];
    }
};

} // namespace stitch
