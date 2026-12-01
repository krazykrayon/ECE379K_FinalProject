#include "stitch/detail/validation.hpp"
#include "stitch/pyramid.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}

void compare(const stitch::Image &actual, const stitch::Image &expected, float tolerance,
             const std::string &label) {
    require(actual.width == expected.width && actual.height == expected.height &&
                actual.channels == expected.channels &&
                actual.pixels.size() == expected.pixels.size(),
            label + ": image shape differs");
    for (std::size_t sample = 0; sample < actual.pixels.size(); ++sample) {
        require(std::isfinite(actual.pixels[sample]), label + ": nonfinite output");
        require(std::abs(actual.pixels[sample] - expected.pixels[sample]) <= tolerance,
                label + ": sample differs");
    }
}

template <class Operation> void rejects(Operation operation) {
    try {
        operation();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("Invalid input was accepted");
}

stitch::Image random_image(int width, int height, int channels, std::mt19937 &generator) {
    stitch::Image image(width, height, channels);
    std::uniform_real_distribution<float> random(0, 1);
    for (float &value : image.pixels)
        value = random(generator);
    return image;
}

stitch::Image reconstruct(const stitch::Pyramid &pyramid) {
    auto image = pyramid.laplacian.back();
    for (std::size_t level = pyramid.laplacian.size() - 1; level > 0; --level) {
        const auto &detail = pyramid.laplacian[level - 1];
        image = stitch::expand_gaussian_cpu(image, detail.width, detail.height);
        for (std::size_t sample = 0; sample < image.pixels.size(); ++sample)
            image.pixels[sample] += detail.pixels[sample];
    }
    return image;
}

void test_filter_values() {
    stitch::Image ramp(5, 1, 1);
    ramp.pixels = {0, 1, 2, 3, 4};
    stitch::Image expected(3, 1, 1);
    expected.pixels = {.75f, 2.0f, 3.25f};
    compare(stitch::reduce_gaussian_cpu(ramp), expected, 0, "Reflected Gaussian border");

    stitch::Image coarse(3, 1, 1);
    coarse.pixels = {0, 1, 0};
    stitch::Image expanded(5, 1, 1);
    expanded.pixels = {.25f, .5f, .75f, .5f, .25f};
    compare(stitch::expand_gaussian_cpu(coarse, 5, 1), expanded, 0, "Gaussian expansion taps");
}

void test_cpu_invariants() {
    std::mt19937 generator(379);
    const std::pair<int, int> shapes[] = {{1, 1}, {1, 13}, {17, 1}, {3, 5}, {32, 18}, {127, 65}};
    for (const auto &[width, height] : shapes) {
        for (int channels : {1, 3, 4}) {
            const auto a = random_image(width, height, channels, generator);
            const auto b = random_image(width, height, channels, generator);
            const auto mask = random_image(width, height, 1, generator);
            for (int levels : {1, 2, 5, 30}) {
                const auto pyramid = stitch::decompose_cpu(a, levels);
                require(pyramid.gaussian.size() == pyramid.laplacian.size(),
                        "Missing reconstruction base");
                compare(reconstruct(pyramid), a, 2e-6f, "Pyramid reconstruction");
                const auto serial = stitch::blend_cpu(a, b, mask, levels, 1);
                compare(stitch::blend_cpu(a, b, mask, levels, 4), serial, 0, "Thread determinism");
                compare(stitch::blend_cpu(a, b, stitch::Image(width, height, 1, 1), levels), a,
                        2e-6f, "All-one mask");
                compare(stitch::blend_cpu(a, b, stitch::Image(width, height, 1, 0), levels), b,
                        2e-6f, "All-zero mask");
                compare(stitch::blend_cpu(a, a, mask, levels), a, 2e-6f, "Equal image identity");
                if (levels == 1) {
                    auto direct = a;
                    for (std::size_t sample = 0; sample < a.pixels.size(); ++sample) {
                        const float weight = mask.pixels[sample / channels];
                        direct.pixels[sample] =
                            weight * a.pixels[sample] + (1 - weight) * b.pixels[sample];
                    }
                    compare(serial, direct, 0, "One-level weighted blend");
                }
            }
        }
    }
    stitch::BlendTimings timings;
    const stitch::Image a(17, 9, 3, .7f), b(17, 9, 3, .2f), mask(17, 9, 1, .25f);
    compare(stitch::blend_cpu(a, b, mask, 5, 3, &timings), stitch::Image(17, 9, 3, .325f), 2e-6f,
            "Constant blend");
    require(timings.total_ms > 0 && timings.gaussian_ms >= 0 && timings.reconstruct_ms >= 0,
            "Invalid CPU phase timings");
}

void test_invalid_inputs() {
    stitch::Image image(7, 5, 3), mask(7, 5, 1, .5f);
    rejects([] { (void)stitch::decompose_cpu(stitch::Image{}, 3); });
    rejects([&] { (void)stitch::decompose_cpu(image, 0); });
    rejects([&] { (void)stitch::reduce_gaussian_cpu(image, 0); });
    rejects([&] { (void)stitch::reduce_gaussian_cpu(image, 257); });
    rejects([&] { (void)stitch::expand_gaussian_cpu(image, 7, 5); });
    rejects([&] { (void)stitch::blend_cpu(image, image, image, 3); });
    rejects([&] { (void)stitch::blend_cpu(image, stitch::Image(8, 5, 3), mask, 3); });
    mask.pixels[0] = 1.1f;
    rejects([&] { (void)stitch::blend_cpu(image, image, mask, 3); });
    image.pixels[0] = std::numeric_limits<float>::infinity();
    rejects([&] { (void)stitch::reduce_gaussian_cpu(image); });
    stitch::Image validation_image(640, 480, 3, 0.2f), validation_mask(640, 480, 1, 0.5f);
    stitch::detail::validate_blend_images(validation_image, validation_image, validation_mask, 6,
                                          8);
    validation_image.pixels.back() = std::numeric_limits<float>::infinity();
    rejects([&] {
        stitch::detail::validate_blend_images(validation_image, validation_image, validation_mask,
                                              6, 8);
    });
    image.pixels.pop_back();
    rejects([&] { (void)stitch::decompose_cpu(image, 3); });
}

#ifdef STITCH_WITH_CUDA
void test_cuda_parity() {
    if (!stitch::cuda_available()) {
        std::cout << "CUDA parity skipped: no usable device\n";
        return;
    }
    std::mt19937 generator(830);
    const std::pair<int, int> shapes[] = {{1, 1}, {1, 13}, {17, 1}, {3, 5}, {33, 18}, {257, 193}};
    for (const auto &[width, height] : shapes) {
        for (int channels : {1, 3, 4}) {
            const auto a = random_image(width, height, channels, generator);
            const auto b = random_image(width, height, channels, generator);
            const auto mask = random_image(width, height, 1, generator);
            for (int levels : {1, 2, 5, 30}) {
                const auto cpu = stitch::decompose_cpu(a, levels);
                const auto gpu = stitch::decompose_cuda(a, levels);
                require(cpu.gaussian.size() == gpu.gaussian.size() &&
                            cpu.laplacian.size() == gpu.laplacian.size(),
                        "CUDA pyramid size differs");
                for (std::size_t level = 0; level < cpu.gaussian.size(); ++level) {
                    compare(gpu.gaussian[level], cpu.gaussian[level], 2e-5f,
                            "CUDA Gaussian parity");
                    compare(gpu.laplacian[level], cpu.laplacian[level], 2e-5f,
                            "CUDA Laplacian parity");
                }
                stitch::BlendTimings timings;
                compare(stitch::blend_cuda(a, b, mask, levels, &timings),
                        stitch::blend_cpu(a, b, mask, levels), 2e-5f, "CUDA blend parity");
                require(timings.total_ms > 0 && timings.upload_ms >= 0 && timings.wait_ms >= 0,
                        "Invalid CUDA phase timings");
            }
        }
    }
    rejects([] { (void)stitch::decompose_cuda(stitch::Image{}, 3); });
    const stitch::Image a(7, 5, 3), mask(7, 5, 1, 1.1f);
    rejects([&] { (void)stitch::blend_cuda(a, a, mask, 3); });
    const stitch::Image valid_mask(7, 5, 1, 0.5f);
    rejects([&] { (void)stitch::blend_cuda(a, a, valid_mask, 3, nullptr, 0); });
    rejects([&] { (void)stitch::blend_cuda(a, a, valid_mask, 3, nullptr, 257); });
    compare(stitch::blend_cuda(a, a, valid_mask, 3, nullptr, 8), a, 2e-5f,
            "threaded CUDA host validation changed output");
    std::cout << "CUDA Gaussian, Laplacian and blend parity passed\n";
}
#endif

} // namespace

int main() {
    try {
        test_filter_values();
        test_cpu_invariants();
        test_invalid_inputs();
#ifdef STITCH_WITH_CUDA
        test_cuda_parity();
#endif
        std::cout << "Pyramid tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
