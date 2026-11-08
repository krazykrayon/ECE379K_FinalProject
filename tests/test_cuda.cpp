#include "stitch/blend.hpp"
#include "stitch/cuda_blend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void compare(const stitch::Image& expected, const stitch::Image& actual,
             const std::string& label) {
    require(expected.width == actual.width && expected.height == actual.height &&
            expected.channels == actual.channels, label + ": shape mismatch");
    float error = 0;
    for (std::size_t i = 0; i < expected.pixels.size(); ++i) {
        require(std::isfinite(actual.pixels[i]), label + ": nonfinite result");
        error = std::max(error, std::abs(expected.pixels[i] - actual.pixels[i]));
    }
    require(error <= 2e-5f, label + ": max absolute error " + std::to_string(error));
}
} // namespace

int main() {
    if (!stitch::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device/runtime\n";
        return 77;
    }
    try {
        std::mt19937 generator(379);
        std::uniform_real_distribution<float> random(0.f, 1.f);
        const std::pair<int, int> dimensions[] = {{1, 1}, {1, 13}, {17, 1},
            {2, 2}, {3, 5}, {17, 18}, {64, 32}, {127, 65}, {257, 193}};
        for (const auto& [width, height] : dimensions) {
            for (int channels : {1, 3, 4}) {
                stitch::Image a(width, height, channels), b(width, height, channels);
                stitch::Image mask(width, height, 1);
                for (float& value : a.pixels) value = random(generator);
                for (float& value : b.pixels) value = random(generator);
                for (int levels : {1, 2, 5, 30}) {
                    for (int mode = 0; mode < 4; ++mode) {
                        for (int y = 0; y < height; ++y)
                            for (int x = 0; x < width; ++x)
                                mask(x, y) = mode == 0 ? 0.f : mode == 1 ? 1.f :
                                    mode == 2 ? random(generator) : (x < width / 2 ? 1.f : 0.f);
                        stitch::CudaTimings timings;
                        const auto actual = stitch::blend_pair_cuda(a, b, mask, levels, &timings);
                        compare(stitch::blend_pair(a, b, mask, levels), actual, "CPU/CUDA parity");
                        if (mode == 0) compare(b, actual, "zero mask reconstruction");
                        if (mode == 1) compare(a, actual, "one mask reconstruction");
                        require(timings.upload_ms >= 0 && timings.compute_ms >= 0 &&
                            timings.download_ms >= 0 && timings.total_ms > 0, "invalid timings");
                    }
                }
            }
        }
        // A realistic frame size catches indexing errors hidden by tiny inputs.
        // The optional 4K case exceeds the capped grid size (65535*256 threads),
        // so each grid-stride kernel must process more than one sample per thread.
        auto frame_parity = [&](int width, int height) {
            stitch::Image a(width, height, 3), b(width, height, 3), mask(width, height, 1);
            for (float& value : a.pixels) value = random(generator);
            for (float& value : b.pixels) value = random(generator);
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x)
                    mask(x, y) = x < width / 2 ? 1.f : 0.f;
            compare(stitch::blend_pair(a, b, mask, 6),
                    stitch::blend_pair_cuda(a, b, mask, 6), "frame-sized CPU/CUDA parity");
        };
        frame_parity(1920, 1080);
        if (const char* large = std::getenv("STITCH_CUDA_TEST_4K"); large && std::string(large) == "1")
            frame_parity(3840, 2160);
        stitch::Image a(7, 9, 3, .7f), b(7, 9, 3, .2f), mask(7, 9, 1, .25f);
        compare(stitch::Image(7, 9, 3, .325f), stitch::blend_pair_cuda(a, b, mask), "constants");
        auto rejects = [&](auto operation) {
            try { operation(); } catch (const std::invalid_argument&) { return; }
            throw std::runtime_error("invalid input was accepted");
        };
        rejects([&] { stitch::blend_pair_cuda(a, b, mask, 0); });
        rejects([&] { stitch::blend_pair_cuda(a, b, stitch::Image(7, 9, 3)); });
        mask.pixels[0] = 1.01f;
        rejects([&] { stitch::blend_pair_cuda(a, b, mask); });
        mask.pixels[0] = std::numeric_limits<float>::quiet_NaN();
        rejects([&] { stitch::blend_pair_cuda(a, b, mask); });
        mask.pixels[0] = .5f;
        a.pixels.pop_back();
        rejects([&] { stitch::blend_pair_cuda(a, b, mask); });
        std::cout << "CUDA/CPU parity, reconstruction, boundaries, validation and timing checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CUDA test failed: " << error.what() << '\n';
        return 1;
    }
}
