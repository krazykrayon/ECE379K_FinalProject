#include "stitch/warp.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <class F> void rejects(F operation) {
    try {
        operation();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("invalid warp input was accepted");
}
} // namespace

int main() {
    try {
        stitch::Image image(4, 3, 3);
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 4; ++x)
                for (int c = 0; c < 3; ++c)
                    image(x, y, c) = float(x + 10 * y + c);
        const auto identity = stitch::identity_homography();
        auto bounds = stitch::canvas_bounds({image}, {identity});
        require(bounds.width == 4 && bounds.height == 3 && bounds.origin_x == 0 &&
                    bounds.origin_y == 0,
                "identity canvas bounds");
        auto layer = stitch::warp_layer(image, identity, bounds, 4);
        require(layer.image.pixels == image.pixels, "identity warp must preserve all pixels");
        for (float value : layer.coverage.pixels)
            require(value == 1, "identity support");
        for (float value : layer.weight.pixels)
            require(value > 0, "supported pixels need positive weights");
        stitch::Matrix3 shift = {1, 0, -2, 0, 1, 1, 0, 0, 1};
        bounds = stitch::canvas_bounds({image, image}, {identity, shift});
        require(bounds.width == 6 && bounds.height == 4 && bounds.origin_x == -2 &&
                    bounds.origin_y == 0,
                "signed translation bounds");
        layer = stitch::warp_layer(image, shift, bounds, 2);
        require(layer.coverage(0, 1) == 1 && layer.coverage(4, 1) == 0, "translation coverage");
        require(layer.image(0, 1, 2) == image(0, 0, 2), "translated sampling");
        require(layer.image(5, 3, 0) == image(3, 2, 0), "replicated source-edge extension");
        const stitch::Matrix3 rotate = {0, -1, 3, 1, 0, 0, 0, 0, 1};
        bounds = stitch::canvas_bounds({image}, {rotate});
        require(bounds.width == 3 && bounds.height == 4 && bounds.origin_x == 1,
                "rotated pixel-center bounds");
        layer = stitch::warp_layer(image, rotate, bounds);
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 3; ++x) {
                require(layer.coverage(x, y) == 1, "90-degree rotation coverage");
                require(layer.image(x, y, 0) == image(y, 2 - x, 0), "90-degree rotation samples");
            }
        const stitch::Matrix3 half = {1, 0, 0.5, 0, 1, 0, 0, 0, 1};
        bounds = stitch::canvas_bounds({image}, {half});
        layer = stitch::warp_layer(image, half, bounds);
        require(layer.image(1, 1, 0) == 10.5f, "inverse bilinear interpolation");
        require(layer.coverage(0, 1) == 0 && layer.weight(0, 1) == 0, "fractional outside support");
        // A sufficiently large projective warp exercises actual parallel rows.
        stitch::Image large(257, 193, 3, 0.37f);
        const stitch::Matrix3 perspective = {1.01, 0.04, -12, 0.02, 0.98, 3, 0.0001, -0.00008, 1};
        bounds = stitch::canvas_bounds({large}, {perspective});
        auto serial = stitch::warp_layer(large, perspective, bounds, 1);
        auto parallel = stitch::warp_layer(large, perspective, bounds, 4);
        require(serial.image.pixels == parallel.image.pixels &&
                    serial.coverage.pixels == parallel.coverage.pixels &&
                    serial.weight.pixels == parallel.weight.pixels,
                "warp threading must be deterministic");
        for (float value : serial.image.pixels)
            require(std::abs(value - 0.37f) < 1e-6, "constant warp must not acquire black edges");
        stitch::Image fill(7, 5, 3), support(7, 5, 1);
        support(1, 2) = 1;
        support(5, 2) = 1;
        for (int c = 0; c < 3; ++c) {
            fill(1, 2, c) = 0.2f;
            fill(5, 2, c) = 0.8f;
        }
        stitch::extend_into_uncovered(fill, support);
        require(fill(1, 2, 0) == 0.2f && fill(5, 2, 0) == 0.8f,
                "nearest fill changed valid source pixels");
        require(fill(0, 0, 0) == 0.2f && fill(6, 4, 0) == 0.8f,
                "nearest fill did not use closest support");
        for (float value : fill.pixels)
            require(value == 0.2f || value == 0.8f, "nearest fill left holes");
        rejects([&] { stitch::canvas_bounds({image}, {identity}, 1); });
        rejects([&] { stitch::canvas_bounds({image}, {}); });
        rejects([&] { stitch::canvas_bounds({image}, {stitch::Matrix3{}}); });
        rejects(
            [&] { stitch::canvas_bounds({image}, {stitch::Matrix3{1, 0, 0, 0, 1, 0, -1, 0, 1}}); });
        rejects([&] { stitch::warp_layer(image, identity, bounds, 0); });
        rejects([&] { stitch::extend_into_uncovered(fill, stitch::Image(7, 5, 1)); });
        support(0, 0) = 0.5f;
        rejects([&] { stitch::extend_into_uncovered(fill, support); });
        std::cout << "projective warp tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
