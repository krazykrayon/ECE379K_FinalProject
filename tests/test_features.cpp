#include "stitch/features.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class F> void rejects(F work) {
    bool caught = false;
    try {
        work();
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    require(caught, "invalid feature input accepted");
}
stitch::Image scene(int width, int height) {
    stitch::Image image(width, height, 3, .15f);
    std::mt19937 rng(379);
    for (int n = 0; n < 450; ++n) {
        const int x = static_cast<int>(rng() % (width - 16)) + 8,
                  y = static_cast<int>(rng() % (height - 16)) + 8;
        const int r = 2 + static_cast<int>(rng() % 6);
        const float value = .2f + static_cast<float>(rng() % 800) / 1000;
        for (int j = -r; j <= r; ++j)
            for (int i = -r; i <= r; ++i)
                if (i * i + j * j <= r * r)
                    for (int c = 0; c < 3; ++c)
                        image(x + i, y + j, c) = value;
    }
    return image;
}
stitch::Image perspective(const stitch::Image &a) {
    stitch::Image b(a.width, a.height, 3, .15f);
    for (int y = 0; y < b.height; ++y)
        for (int x = 0; x < b.width; ++x) {
            const double den = .00006 * x - .00004 * y + 1;
            const double ax = (1.01 * x - .04 * y + 25) / den, ay = (.03 * x + .98 * y - 12) / den;
            if (ax < 0 || ay < 0 || ax >= a.width - 1 || ay >= a.height - 1)
                continue;
            const int ix = static_cast<int>(ax), iy = static_cast<int>(ay);
            const double fx = ax - ix, fy = ay - iy;
            for (int c = 0; c < 3; ++c)
                b(x, y, c) = static_cast<float>(
                    (1 - fy) * ((1 - fx) * a(ix, iy, c) + fx * a(ix + 1, iy, c)) +
                    fy * ((1 - fx) * a(ix, iy + 1, c) + fx * a(ix + 1, iy + 1, c)));
        }
    return b;
}
} // namespace
int main() {
    try {
        const auto a = scene(320, 240);
        auto b = a;
        const int dx = 31, dy = -13;
        for (int y = 0; y < b.height; ++y)
            for (int x = 0; x < b.width; ++x)
                for (int c = 0; c < 3; ++c)
                    b(x, y, c) = x + dx >= 0 && x + dx < a.width && y + dy >= 0 && y + dy < a.height
                                     ? .8f * a(x + dx, y + dy, c) + .05f
                                     : .1f;
        const auto fa = stitch::detect_features(a, 900, 1),
                   fa4 = stitch::detect_features(a, 900, 4),
                   fb = stitch::detect_features(b, 900, 4);
        require(fa.size() > 100 && fb.size() > 100, "rich scene yielded too few corners");
        require(fa.size() == fa4.size(), "thread-dependent corner count");
        for (std::size_t i = 0; i < fa.size(); ++i) {
            require(fa[i].x == fa4[i].x && fa[i].y == fa4[i].y && fa[i].angle == fa4[i].angle &&
                        fa[i].descriptor == fa4[i].descriptor,
                    "thread-dependent descriptor");
            double norm = 0;
            for (float v : fa[i].descriptor) {
                require(std::isfinite(v) && v >= 0, "invalid descriptor");
                norm += v * v;
            }
            require(std::abs(norm - 1) < 1e-5, "descriptor norm");
        }
        const auto matches = stitch::match_features(fa, fb, .8, 4),
                   serial = stitch::match_features(fa, fb, .8, 1);
        require(matches.size() == serial.size() && matches.size() > 35,
                "too few translated scene matches");
        int inliers = 0;
        for (std::size_t i = 0; i < matches.size(); ++i) {
            const auto &m = matches[i];
            require(m.ax == serial[i].ax && m.bx == serial[i].bx &&
                        m.distance == serial[i].distance,
                    "thread-dependent matches");
            if (std::hypot(m.ax - m.bx - dx, m.ay - m.by - dy) < 2)
                ++inliers;
        }
        require(inliers > 30 && inliers > .75 * matches.size(),
                "translated descriptors have too many false matches");
        const auto warped = perspective(a);
        const auto fp = stitch::detect_features(warped, 900, 3);
        const auto perspective_matches = stitch::match_features(fa, fp, .8, 3);
        int perspective_inliers = 0;
        for (const auto &m : perspective_matches) {
            const double den = .00006 * m.bx - .00004 * m.by + 1;
            const double ax = (1.01 * m.bx - .04 * m.by + 25) / den,
                         ay = (.03 * m.bx + .98 * m.by - 12) / den;
            if (std::hypot(m.ax - ax, m.ay - ay) < 3)
                ++perspective_inliers;
        }
        require(perspective_inliers > 30 && perspective_inliers > .7 * perspective_matches.size(),
                "insufficient perspective matches");
        require(stitch::detect_features(stitch::Image(64, 64, 3, .4f)).empty(),
                "flat image must have no features");
        require(stitch::detect_features(stitch::Image(10, 10, 1)).empty(),
                "tiny image must have no features");
        require(stitch::match_features({}, {}).empty(), "empty matcher");
        rejects([&] { stitch::detect_features(a, 0); });
        rejects([&] { stitch::detect_features(a, 10, 0); });
        rejects([&] { stitch::match_features(fa, fb, 1); });
        auto invalid = a;
        invalid.pixels[0] = std::numeric_limits<float>::quiet_NaN();
        rejects([&] { stitch::detect_features(invalid); });
        auto bad = fa;
        bad[0].descriptor[0] = std::numeric_limits<float>::infinity();
        rejects([&] { stitch::match_features(bad, fb); });
        std::cout << "Feature tests passed: " << fa.size() << "/" << fb.size() << " corners, "
                  << matches.size() << " matches, " << inliers
                  << " known-shift inliers; perspective " << perspective_inliers << "/"
                  << perspective_matches.size() << " inliers\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
