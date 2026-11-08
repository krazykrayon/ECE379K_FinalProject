#include "stitch/blend.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void near(const stitch::Image& actual, const stitch::Image& expected, float tolerance,
          const std::string& message) {
    require(actual.width == expected.width && actual.height == expected.height &&
            actual.channels == expected.channels, message + ": shape mismatch");
    for (std::size_t i = 0; i < actual.pixels.size(); ++i)
        require(std::isfinite(actual.pixels[i]) && std::abs(actual.pixels[i] - expected.pixels[i]) <= tolerance,
                message + ": sample " + std::to_string(i));
}

template<class Function>
void invalid(const Function& function, const std::string& message) {
    bool caught = false;
    try { function(); } catch (const std::invalid_argument&) { caught = true; }
    require(caught, message);
}

stitch::Image random_image(int width, int height, int channels, std::mt19937& random) {
    stitch::Image result(width, height, channels);
    std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
    for (auto& value : result.pixels) value = distribution(random);
    return result;
}

void filter_geometry() {
    stitch::Image ramp(5, 1, 1);
    for (int x = 0; x < 5; ++x) ramp(x, 0) = static_cast<float>(x);
    auto down = stitch::gaussian_downsample(ramp, 3);
    require(down.width == 3 && down.height == 1, "odd decimation dimensions");
    require(down(0, 0) == 0.375f && down(1, 0) == 2.0f && down(2, 0) == 3.625f,
            "Gaussian binomial weights and clamp boundaries");
    stitch::Image grid(2, 2, 1);
    grid(0, 0) = 0; grid(1, 0) = 2; grid(0, 1) = 4; grid(1, 1) = 6;
    auto up = stitch::upsample_bilinear(grid, 4, 3, 2);
    require(up(1, 1) == 3 && up(3, 1) == 4 && up(3, 2) == 6,
            "half-coordinate bilinear expansion and clamp boundaries");
    stitch::Image constant(17, 11, 3, 0.625f);
    auto current = constant;
    while (current.width > 1 || current.height > 1) {
        current = stitch::gaussian_downsample(current, 4);
        for (const auto value : current.pixels) require(value == 0.625f, "Gaussian preserves constants");
    }
}

void blend_invariants() {
    std::mt19937 random(379);
    // The largest shape exceeds the worker threshold, exercising real threading.
    for (const auto& [width, height] : {std::pair{1, 1}, {1, 17}, {19, 1}, {3, 5}, {17, 12}, {64, 33}, {257, 193}})
        for (int channels : {1, 3, 4}) {
            auto a = random_image(width, height, channels, random);
            auto b = random_image(width, height, channels, random);
            auto mask = random_image(width, height, 1, random);
            for (const int levels : {1, 2, 5, 50}) {
                const auto result = stitch::blend_pair(a, b, mask, levels, 1);
                near(stitch::blend_pair(a, b, mask, levels, 4), result, 0,
                     "thread count must not change arithmetic");
                near(stitch::blend_pair(a, b, stitch::Image(width, height, 1, 1), levels, 3), a, 2e-6f,
                     "all-one mask reconstructs first image");
                near(stitch::blend_pair(a, b, stitch::Image(width, height, 1, 0), levels, 3), b, 2e-6f,
                     "all-zero mask reconstructs second image");
                near(stitch::blend_pair(a, a, mask, levels, 3), a, 2e-6f,
                     "equal inputs reconstruct independently of mask");
                auto complement = mask;
                for (auto& value : complement.pixels) value = 1 - value;
                near(stitch::blend_pair(b, a, complement, levels, 3), result, 2e-6f,
                     "image swap and mask complement symmetry");
                if (levels == 1) {
                    auto expected = a;
                    for (int y = 0; y < height; ++y)
                        for (int x = 0; x < width; ++x)
                            for (int c = 0; c < channels; ++c)
                                expected(x, y, c) = a(x, y, c) * mask(x, y) + b(x, y, c) * (1 - mask(x, y));
                    near(result, expected, 0, "single-level blend is direct weighted sum");
                }
            }
        }
    const stitch::Image a(13, 9, 3, 0.25f), b(13, 9, 3, 0.75f), mask(13, 9, 1, 0.25f);
    near(stitch::blend_pair(a, b, mask, 5, 2), stitch::Image(13, 9, 3, 0.625f), 0,
         "constant images and constant masks have analytic result");
}

void validation() {
    stitch::Image a(3, 3, 3), mask(3, 3, 1, 0.5f);
    invalid([] { stitch::Image bad(0, 2, 1); }, "reject zero image dimension");
    invalid([&] { stitch::blend_pair(a, a, mask, 0); }, "reject zero levels");
    invalid([&] { stitch::blend_pair(a, a, mask, 2, 0); }, "reject zero threads");
    invalid([&] { stitch::blend_pair(a, a, stitch::Image(3, 3, 3)); }, "reject multi-channel mask");
    invalid([&] { stitch::blend_pair(a, stitch::Image(4, 3, 3), mask); }, "reject size mismatch");
    invalid([&] { stitch::blend_pair(a, a, stitch::Image(3, 3, 1, 1.1f)); }, "reject mask out of range");
    invalid([&] { stitch::upsample_bilinear(a, 0, 1); }, "reject zero expansion dimension");
    invalid([] { stitch::gaussian_downsample(stitch::Image{}); }, "reject empty image");
    a.pixels.pop_back();
    invalid([&] { stitch::gaussian_downsample(a); }, "reject malformed storage");
    a = stitch::Image(3, 3, 3);
    a.pixels[0] = std::numeric_limits<float>::quiet_NaN();
    invalid([&] { stitch::blend_pair(a, a, mask); }, "reject NaN image");
    a.pixels[0] = std::numeric_limits<float>::infinity();
    invalid([&] { stitch::gaussian_downsample(a); }, "reject infinite image");
}
} // namespace

int main() {
    try {
        filter_geometry();
        blend_invariants();
        validation();
        std::cout << "CPU blending tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CPU blending test failure: " << error.what() << '\n';
        return 1;
    }
}
