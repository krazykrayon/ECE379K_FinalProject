// testbench_features.cpp -- Comprehensive Testbench for Multicore CPU Feature Detection & Matching
//
// Validates:
//   [1] Multiscale Harris Corner + 128-D RootSIFT Descriptor invariants (norm, bounds, contrast
//   invariance) [2] Synthetic ground-truth translation + affine illumination shift recovery [3]
//   Synthetic ground-truth projective homography warp correspondence accuracy [4] Multicore
//   thread-scaling determinism (1, 2, 4, 8, 16, 32, 64, 128, 256 threads bit-exact parity) [5]
//   Real-photo validation on data/boat{1,2,3}.jpg (3888x2592 each) [6] Boundary & adversarial input
//   rejection (NaN/Inf, flat images, invalid parameters)

#include "stitch/features.hpp"
#include "stitch/homography.hpp"
#include "stitch/image.hpp"
#include "stitch/image_io.hpp"

#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool cond, const std::string &msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

template <class Fn> void check_throws(Fn &&fn, const std::string &msg) {
    bool caught = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    check(caught, msg);
}

stitch::Image make_rich_test_scene(int width, int height, unsigned seed = 379) {
    stitch::Image image(width, height, 3, 0.15f);
    std::mt19937 rng(seed);
    for (int n = 0; n < 450; ++n) {
        const int x = static_cast<int>(rng() % (width - 16)) + 8;
        const int y = static_cast<int>(rng() % (height - 16)) + 8;
        const int r = 2 + static_cast<int>(rng() % 6);
        const float value = 0.2f + static_cast<float>(rng() % 800) / 1000.0f;
        for (int j = -r; j <= r; ++j)
            for (int i = -r; i <= r; ++i)
                if (i * i + j * j <= r * r)
                    for (int c = 0; c < 3; ++c)
                        image(x + i, y + j, c) = value;
    }
    return image;
}

stitch::Image warp_perspective_scene(const stitch::Image &a) {
    stitch::Image b(a.width, a.height, 3, 0.15f);
    for (int y = 0; y < b.height; ++y) {
        for (int x = 0; x < b.width; ++x) {
            const double den = 0.00006 * x - 0.00004 * y + 1.0;
            const double ax = (1.01 * x - 0.04 * y + 25.0) / den;
            const double ay = (0.03 * x + 0.98 * y - 12.0) / den;
            if (ax < 0 || ay < 0 || ax >= a.width - 1 || ay >= a.height - 1)
                continue;
            const int ix = static_cast<int>(ax), iy = static_cast<int>(ay);
            const double fx = ax - ix, fy = ay - iy;
            for (int c = 0; c < 3; ++c) {
                b(x, y, c) = static_cast<float>(
                    (1.0 - fy) * ((1.0 - fx) * a(ix, iy, c) + fx * a(ix + 1, iy, c)) +
                    fy * ((1.0 - fx) * a(ix, iy + 1, c) + fx * a(ix + 1, iy + 1, c)));
            }
        }
    }
    return b;
}

} // namespace

int main(int argc, char **argv) {
    try {
        std::string boat_dir = (argc > 1) ? argv[1] : "data";
        std::cout
            << "================================================================================\n";
        std::cout
            << " Multicore CPU Feature Detection & Matching Testbench (ECE379K - Dowon Lee)\n";
        std::cout
            << "================================================================================\n";

        // -------------------------------------------------------------------------
        // [Test 1] Descriptor Normalization & Affine Contrast Invariance
        // -------------------------------------------------------------------------
        const auto base_scene = make_rich_test_scene(360, 260);
        auto bright_scene = base_scene;
        for (float &v : bright_scene.pixels)
            v = 2.0f * v + 0.25f; // Affine illumination shift

        stitch::FeatureDetectionTimings t_det{};
        const auto feats_base = stitch::detect_features_timed(base_scene, 900, 4, &t_det);
        const auto feats_bright = stitch::detect_features(bright_scene, 900, 4);
        check(feats_base.size() > 120, "Rich synthetic scene produced too few features");
        check(feats_base.size() == feats_bright.size(),
              "Affine contrast change altered feature count");

        for (std::size_t i = 0; i < feats_base.size(); ++i) {
            double l2_sq = 0.0;
            for (float v : feats_base[i].descriptor) {
                check(std::isfinite(v) && v >= 0.0f,
                      "Descriptor entry must be finite and non-negative (RootSIFT)");
                l2_sq += static_cast<double>(v) * v;
            }
            check(std::abs(l2_sq - 1.0) < 1e-5, "RootSIFT descriptor must have unit L2 norm");
        }
        const auto contrast_matches = stitch::match_features(feats_base, feats_bright, 0.80, 4);
        int exact_contrast_matches = 0;
        for (const auto &m : contrast_matches) {
            if (std::hypot(m.ax - m.bx, m.ay - m.by) < 1.5)
                ++exact_contrast_matches;
        }
        check(exact_contrast_matches > static_cast<int>(0.90 * feats_base.size()),
              "Affine contrast change failed to preserve >90% keypoints");
        std::cout << "[PASS] Test 1: Descriptor RootSIFT invariants & contrast invariance ("
                  << exact_contrast_matches << "/" << feats_base.size()
                  << " matched keypoints across " << t_det.levels_built << " scales)\n";

        // -------------------------------------------------------------------------
        // [Test 2] Synthetic Translation + Exposure Shift Ground-Truth Testbench
        // -------------------------------------------------------------------------
        const int dx = 31, dy = -13;
        stitch::Image shifted(base_scene.width, base_scene.height, 3, 0.1f);
        for (int y = 0; y < shifted.height; ++y)
            for (int x = 0; x < shifted.width; ++x)
                for (int c = 0; c < 3; ++c)
                    if (x + dx >= 0 && x + dx < base_scene.width && y + dy >= 0 &&
                        y + dy < base_scene.height)
                        shifted(x, y, c) = 0.8f * base_scene(x + dx, y + dy, c) + 0.05f;

        const auto feats_shifted = stitch::detect_features(shifted, 900, 8);
        stitch::FeatureMatchTimings t_match{};
        const auto trans_matches =
            stitch::match_features_timed(feats_base, feats_shifted, 0.80, 8, &t_match);
        int trans_inliers = 0;
        for (const auto &m : trans_matches) {
            if (std::hypot(m.ax - m.bx - dx, m.ay - m.by - dy) < 2.0)
                ++trans_inliers;
        }
        const double trans_acc =
            100.0 * trans_inliers / std::max<std::size_t>(1, trans_matches.size());
        check(trans_inliers > 35 && trans_acc > 75.0, "Translation match accuracy below threshold");
        std::cout << "[PASS] Test 2: Synthetic translation + exposure shift (" << trans_inliers
                  << "/" << trans_matches.size() << " true inliers = " << std::fixed
                  << std::setprecision(1) << trans_acc << "%)\n";

        // -------------------------------------------------------------------------
        // [Test 3] Synthetic Perspective Homography Ground-Truth Testbench
        // -------------------------------------------------------------------------
        const auto persp_scene = warp_perspective_scene(base_scene);
        const auto feats_persp = stitch::detect_features(persp_scene, 900, 8);
        const auto persp_matches = stitch::match_features(feats_base, feats_persp, 0.80, 8);
        int persp_inliers = 0;
        for (const auto &m : persp_matches) {
            const double den = 0.00006 * m.bx - 0.00004 * m.by + 1.0;
            const double ax = (1.01 * m.bx - 0.04 * m.by + 25.0) / den;
            const double ay = (0.03 * m.bx + 0.98 * m.by - 12.0) / den;
            if (std::hypot(m.ax - ax, m.ay - ay) < 3.0)
                ++persp_inliers;
        }
        const double persp_acc =
            100.0 * persp_inliers / std::max<std::size_t>(1, persp_matches.size());
        check(persp_inliers > 35 && persp_acc > 70.0, "Perspective match accuracy below threshold");
        std::cout << "[PASS] Test 3: Synthetic perspective homography warp (" << persp_inliers
                  << "/" << persp_matches.size() << " true inliers = " << std::fixed
                  << std::setprecision(1) << persp_acc << "%)\n";

        // -------------------------------------------------------------------------
        // [Test 4] Multicore Thread-Scaling Determinism (1 up to 256 Threads)
        // -------------------------------------------------------------------------
        const auto ref_f_a = stitch::detect_features(base_scene, 900, 1);
        const auto ref_f_b = stitch::detect_features(persp_scene, 900, 1);
        const auto ref_m = stitch::match_features(ref_f_a, ref_f_b, 0.75, 1);

        const std::vector<int> thread_counts = {1, 2, 4, 8, 16, 32, 64, 128, 256};
        for (int tc : thread_counts) {
            const auto fa = stitch::detect_features(base_scene, 900, tc);
            const auto m = stitch::match_features(fa, ref_f_b, 0.75, tc);
            check(fa.size() == ref_f_a.size(),
                  "Thread count " + std::to_string(tc) + " changed feature count");
            for (std::size_t i = 0; i < fa.size(); ++i) {
                check(fa[i].x == ref_f_a[i].x && fa[i].y == ref_f_a[i].y &&
                          fa[i].scale == ref_f_a[i].scale && fa[i].angle == ref_f_a[i].angle &&
                          fa[i].descriptor == ref_f_a[i].descriptor,
                      "Thread count " + std::to_string(tc) + " produced non-identical descriptor");
            }
            check(m.size() == ref_m.size(),
                  "Thread count " + std::to_string(tc) + " changed match count");
            for (std::size_t i = 0; i < m.size(); ++i) {
                check(m[i].ax == ref_m[i].ax && m[i].ay == ref_m[i].ay && m[i].bx == ref_m[i].bx &&
                          m[i].by == ref_m[i].by && m[i].distance == ref_m[i].distance,
                      "Thread count " + std::to_string(tc) + " produced non-identical match");
            }
        }
        std::cout << "[PASS] Test 4: Bit-exact multicore determinism across "
                     "{1,2,4,8,16,32,64,128,256} threads\n";

        // -------------------------------------------------------------------------
        // [Test 5] Real-Photo Validation on data/boat{1,2,3}.jpg
        // -------------------------------------------------------------------------
        const std::filesystem::path b1 = std::filesystem::path(boat_dir) / "boat1.jpg";
        const std::filesystem::path b2 = std::filesystem::path(boat_dir) / "boat2.jpg";
        const std::filesystem::path b3 = std::filesystem::path(boat_dir) / "boat3.jpg";
        if (std::filesystem::exists(b1) && std::filesystem::exists(b2) &&
            std::filesystem::exists(b3)) {
            const auto img1 = stitch::load_image(b1);
            const auto img2 = stitch::load_image(b2);
            const auto img3 = stitch::load_image(b3);
            check(img1.width == 3888 && img1.height == 2592, "Unexpected boat1 dimensions");

            const auto f1 = stitch::detect_features(img1, 1200, 16);
            const auto f2 = stitch::detect_features(img2, 1200, 16);
            const auto f3 = stitch::detect_features(img3, 1200, 16);
            check(f1.size() == 1200 && f2.size() == 1200 && f3.size() == 1200,
                  "Expected 1200 multiscale features on each boat photo");

            const auto m12 = stitch::match_features(f1, f2, 0.75, 16);
            const auto m23 = stitch::match_features(f2, f3, 0.75, 16);
            const auto m13 = stitch::match_features(f1, f3, 0.75, 16);

            const auto h12 = stitch::estimate_homography(m12, 3.0, 2000, 379);
            const auto h23 = stitch::estimate_homography(m23, 3.0, 2000, 379);
            const auto h13 = stitch::estimate_homography(m13, 3.0, 2000, 379);

            check(h12.inliers.size() >= 150 && h12.rmse < 2.5,
                  "boat1-boat2 inliers/RMSE check failed");
            check(h23.inliers.size() >= 130 && h23.rmse < 2.5,
                  "boat2-boat3 inliers/RMSE check failed");
            check(h13.inliers.size() >= 50 && h13.rmse < 2.5,
                  "boat1-boat3 inliers/RMSE check failed");

            std::cout << "[PASS] Test 5: Real-photo opencv-boat (3888x2592) feature matching & "
                         "homography:\n"
                      << "       boat1<->boat2: " << m12.size() << " matches, "
                      << h12.inliers.size() << " inliers (RMSE=" << std::setprecision(2) << h12.rmse
                      << " px)\n"
                      << "       boat2<->boat3: " << m23.size() << " matches, "
                      << h23.inliers.size() << " inliers (RMSE=" << std::setprecision(2) << h23.rmse
                      << " px)\n"
                      << "       boat1<->boat3: " << m13.size() << " matches, "
                      << h13.inliers.size() << " inliers (RMSE=" << std::setprecision(2) << h13.rmse
                      << " px)\n";
        } else {
            std::cout << "[SKIP] Test 5: Real boat photos not found at " << boat_dir << "\n";
        }

        // -------------------------------------------------------------------------
        // [Test 6] Boundary & Adversarial Input Rejection
        // -------------------------------------------------------------------------
        check(stitch::detect_features(stitch::Image(64, 64, 3, 0.4f)).empty(),
              "Flat image should yield 0 features");
        check(stitch::detect_features(stitch::Image(10, 10, 1, 0.2f)).empty(),
              "Tiny image should yield 0 features");
        check(stitch::match_features({}, {}).empty(),
              "Empty feature vectors should yield 0 matches");
        check_throws([&] { stitch::detect_features(base_scene, 0, 1); },
                     "Zero max_features must throw");
        check_throws([&] { stitch::detect_features(base_scene, 100, 0); },
                     "Zero threads must throw");
        check_throws([&] { stitch::match_features(ref_f_a, ref_f_b, 1.0, 1); },
                     "Ratio >= 1.0 must throw");
        auto bad_img = base_scene;
        bad_img.pixels[0] = std::numeric_limits<float>::quiet_NaN();
        check_throws([&] { stitch::detect_features(bad_img, 100, 1); },
                     "NaN image pixel must throw");
        auto bad_feat = ref_f_a;
        bad_feat[0].descriptor[0] = std::numeric_limits<float>::infinity();
        check_throws([&] { stitch::match_features(bad_feat, ref_f_b, 0.75, 1); },
                     "Inf descriptor must throw");
        std::cout << "[PASS] Test 6: Boundary & adversarial input validation passed\n";

        std::cout
            << "================================================================================\n";
        std::cout << " ALL CPU FEATURE DETECTION & MATCHING TESTBENCH SUITES PASSED\n";
        std::cout
            << "================================================================================\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "[FAIL] Testbench error: " << e.what() << "\n";
        return 1;
    }
}
