#include "stitch/pipeline.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

stitch::Image make_scene() {
    stitch::Image image(720, 300, 3, 0.12f);
    std::mt19937 random(830);
    for (int circle = 0; circle < 1700; ++circle) {
        const int x = 10 + static_cast<int>(random() % 700);
        const int y = 10 + static_cast<int>(random() % 280);
        const int radius = 2 + static_cast<int>(random() % 7);
        const float color[3] = {0.2f + float(random() % 800) / 1000,
                                0.2f + float(random() % 800) / 1000,
                                0.2f + float(random() % 800) / 1000};
        for (int dy = -radius; dy <= radius; ++dy)
            for (int dx = -radius; dx <= radius; ++dx)
                if (dx * dx + dy * dy <= radius * radius)
                    for (int channel = 0; channel < 3; ++channel)
                        image(x + dx, y + dy, channel) = color[channel];
    }
    return image;
}

stitch::Image crop(const stitch::Image &source, int left, int top) {
    stitch::Image image(320, 240, 3);
    for (int y = 0; y < image.height; ++y)
        for (int x = 0; x < image.width; ++x)
            for (int channel = 0; channel < 3; ++channel)
                image(x, y, channel) = source(x + left, y + top, channel);
    return image;
}
} // namespace

int main() {
    try {
        const auto scene = make_scene();
        const std::vector<stitch::Image> images{crop(scene, 0, 20), crop(scene, 360, 13),
                                                crop(scene, 180, 31)};
        stitch::StitchOptions options;
        options.max_features = 700;
        options.threads = 1;
        const auto serial = stitch::stitch_images(images, options);
        stitch::CpuTimings registration_times;
        const auto registration_only =
            stitch::register_images(images, options, &registration_times);
        require(registration_only.image_to_anchor == serial.registration.image_to_anchor &&
                    registration_only.order == serial.registration.order,
                "registration-only API changed transforms");
        require(registration_times.warp_ms == 0 && registration_times.masks_ms == 0,
                "registration-only API executed downstream stages");
        require(serial.registration.order == std::vector<std::size_t>{0, 2, 1},
                "Incorrect overlap tree");
        const double dx[3] = {0, 360, 180};
        const double dy[3] = {0, -7, 11};
        for (int index = 0; index < 3; ++index) {
            const auto point =
                stitch::project_point(serial.registration.image_to_anchor[index], {200, 100});
            require(std::hypot(point.x - 200 - dx[index], point.y - 100 - dy[index]) < 1e-5,
                    "Native registration failed known translation");
        }
        require(serial.image.width == 680 && serial.image.height == 258,
                "Incorrect canvas geometry");
        options.threads = 4;
        const auto parallel = stitch::stitch_images(images, options);
        require(parallel.image.pixels == serial.image.pixels, "Thread count changed output");
        options.max_canvas_pixels = 10;
        bool rejected = false;
        try {
            (void)stitch::stitch_images(images, options);
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected, "Canvas limit ignored");
        options.max_canvas_pixels = 40000000;
        rejected = false;
        try {
            (void)stitch::stitch_images({images[0], stitch::Image(320, 240, 3, 0.5f)}, options);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected, "Disconnected photo accepted");
#ifdef STITCH_WITH_CUDA
        if (stitch::cuda_available()) {
            options.backend = stitch::Backend::cuda;
            options.cuda_resident = false;
            const auto staged = stitch::stitch_images(images, options);
            options.cuda_resident = true;
            const auto gpu = stitch::stitch_images(images, options);
            require(gpu.gpu_warp.download_ms == 0 && gpu.blending.upload_ms == 0,
                    "Resident pipeline unexpectedly transferred intermediate images");
            require(gpu.blending.download_ms > 0, "Resident final download missing");
            for (std::size_t sample = 0; sample < serial.image.pixels.size(); ++sample)
                require(std::abs(gpu.image.pixels[sample] - staged.image.pixels[sample]) < 2e-5f,
                        "Resident/staged CUDA output mismatch");
            require(gpu.gpu_warp.kernel_ms > 0, "CUDA pipeline did not record GPU warping");
            require(gpu.image.pixels.size() == serial.image.pixels.size(), "CUDA canvas mismatch");
            for (std::size_t sample = 0; sample < serial.image.pixels.size(); ++sample)
                require(std::isfinite(gpu.image.pixels[sample]) &&
                            std::abs(gpu.image.pixels[sample] - serial.image.pixels[sample]) <
                                2e-5f,
                        "Full CPU/CUDA pipeline mismatch");
        }
#endif
        std::cout << "CPU pipeline, overlap graph, homography and blend tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
