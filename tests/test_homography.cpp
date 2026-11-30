#include "stitch/homography.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "invalid geometry was accepted");
}
double distance(stitch::Point2 a, stitch::Point2 b) {
    return std::hypot(a.x - b.x, a.y - b.y);
}
} // namespace

int main() {
    try {
        const stitch::Matrix3 truth{1.04, 0.045, 137, -0.023, 0.98, -41, 0.00008, -0.00006, 1};
        const auto inverse = stitch::inverse_homography(truth);
        for (auto point : {stitch::Point2{0, 0}, {1000, 0}, {1000, 700}, {0, 700}, {411, 253}}) {
            auto transformed = stitch::project_point(truth, point);
            require(distance(stitch::project_point(inverse, transformed), point) < 1e-9,
                    "inverse projection mismatch");
            require(distance(
                        stitch::project_point(stitch::multiply_homographies(truth, inverse), point),
                        point) < 1e-9,
                    "matrix multiplication mismatch");
        }
        std::vector<stitch::Point2> source{{0, 0}, {1000, 0}, {1000, 700}, {0, 700}}, target;
        for (auto p : source)
            target.push_back(stitch::project_point(truth, p));
        const auto four = stitch::fit_homography(source, target);
        for (auto p : source)
            require(distance(stitch::project_point(four, p), stitch::project_point(truth, p)) <
                        1e-7,
                    "four-point normalized DLT mismatch");
        // Validate the teammate examples on additional points not used for fitting.
        for (const stitch::Matrix3 model : {stitch::Matrix3{1, 0, 40, 0, 1, 20, 0, 0, 1},
                                            stitch::Matrix3{1.5, 0, 10, 0, .5, 20, 0, 0, 1},
                                            stitch::Matrix3{1, 0, 40, 0, 1, 20, .001, 0, 1}}) {
            std::vector<stitch::Point2> corners{{0, 0}, {200, 0}, {200, 100}, {0, 100}}, mapped;
            for (auto p : corners)
                mapped.push_back(stitch::project_point(model, p));
            const auto fitted = stitch::fit_homography(corners, mapped);
            for (auto p : {stitch::Point2{31, 27}, {150, 75}, {220, 110}})
                require(distance(stitch::project_point(fitted, p),
                                 stitch::project_point(model, p)) < 1e-8,
                        "teammate four-point solver held-out prediction");
        }
        // The normalized h33=1 gauge cannot represent this valid point mapping.
        const stitch::Matrix3 zero_h33{1, 0, 1, 0, 1, 0, 1, 0, 0};
        std::vector<stitch::Point2> symmetric{{-2, -1}, {2, -1}, {2, 1}, {-2, 1}}, mapped;
        for (auto p : symmetric)
            mapped.push_back(stitch::project_point(zero_h33, p));
        const auto fallback = stitch::fit_homography(symmetric, mapped);
        require(distance(stitch::project_point(fallback, {1, .3}),
                         stitch::project_point(zero_h33, {1, .3})) < 1e-8,
                "homogeneous fallback for zero h33");
        // A large origin offset checks that normalization conditions the fit.
        source = {{1000000, 2000000}, {1001000, 2000000}, {1001000, 2000700}, {1000000, 2000700}};
        target.clear();
        const stitch::Matrix3 translated{1, 0, 37, 0, 1, -29, 0, 0, 1};
        for (auto p : source)
            target.push_back(stitch::project_point(translated, p));
        const auto large = stitch::fit_homography(source, target);
        for (auto p : source)
            require(distance(stitch::project_point(large, p),
                             stitch::project_point(translated, p)) < 1e-5,
                    "large-coordinate DLT mismatch");
        std::mt19937 rng(99);
        std::uniform_real_distribution<double> x(0, 1000), y(0, 700);
        std::normal_distribution<double> noise(0, .2);
        std::vector<stitch::FeatureMatch> matches;
        for (int i = 0; i < 120; ++i) {
            const stitch::Point2 b{x(rng), y(rng)};
            const auto a = stitch::project_point(truth, b);
            matches.push_back({a.x + noise(rng), a.y + noise(rng), b.x, b.y, 0});
        }
        for (int i = 0; i < 80; ++i)
            matches.push_back({x(rng), y(rng), x(rng), y(rng), 0});
        const auto estimated = stitch::estimate_homography(matches, 1.5, 3000, 379);
        const auto repeat = stitch::estimate_homography(matches, 1.5, 3000, 379);
        require(estimated.inliers.size() >= 118 && estimated.inliers.size() <= 122,
                "RANSAC inlier recovery");
        require(estimated.rmse < .4, "refitted RANSAC residual");
        require(estimated.matrix == repeat.matrix && estimated.inliers == repeat.inliers,
                "RANSAC reproducibility");
        for (auto p : {stitch::Point2{0, 0}, {1000, 0}, {1000, 700}, {0, 700}})
            require(distance(stitch::project_point(estimated.matrix, p),
                             stitch::project_point(truth, p)) < .4,
                    "robust perspective corner error");
        const auto perspective = stitch::stabilize_registration(matches, estimated, 1.5);
        require(perspective.matrix == estimated.matrix,
                "perspective motion incorrectly simplified to translation");
        std::vector<stitch::FeatureMatch> narrow;
        for (int i = 0; i < 80; ++i) {
            const double bx = 400 + x(rng) * .08, by = y(rng), ax = bx + 180 + noise(rng),
                         ay = by - 11 + noise(rng);
            narrow.push_back({ax, ay, bx, by, 0});
        }
        const auto flexible = stitch::estimate_homography(narrow, 1.5, 2000);
        const auto stabilized = stitch::stabilize_registration(narrow, flexible, 1.5);
        require(stabilized.matrix[6] == 0 && stabilized.matrix[7] == 0,
                "translation overlap did not simplify");
        require(std::abs(stabilized.matrix[2] - 180) < .1 &&
                    std::abs(stabilized.matrix[5] + 11) < .1,
                "robust translation displacement inaccurate");
        require(stabilized.inliers.size() == narrow.size(),
                "translation consensus changed unexpectedly");
        rejects([] { stitch::inverse_homography({}); });
        rejects(
            [] { stitch::project_point(stitch::Matrix3{1, 0, 0, 0, 1, 0, -.1, 0, 1}, {10, 3}); });
        rejects([] {
            stitch::fit_homography({{0, 0}, {1, 0}, {2, 0}, {3, 0}},
                                   {{0, 0}, {1, 1}, {2, 2}, {3, 3}});
        });
        rejects([] { stitch::estimate_homography({}); });
        rejects([&] { stitch::estimate_homography(matches, 0); });
        rejects([&] {
            auto bad = matches;
            bad[0].ax = std::numeric_limits<double>::quiet_NaN();
            stitch::estimate_homography(bad);
        });
        std::cout << "homography tests passed; noisy/outlier inliers=" << estimated.inliers.size()
                  << " rmse=" << estimated.rmse << " iterations=" << estimated.iterations << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
