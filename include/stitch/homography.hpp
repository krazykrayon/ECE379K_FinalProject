#pragma once

#include "stitch/features.hpp"
#include <array>
#include <cstddef>
#include <vector>

namespace stitch {

using Matrix3 = std::array<double, 9>; // Row-major; acts on column coordinates.
struct Point2 {
    double x = 0, y = 0;
};

Matrix3 identity_homography();
Matrix3 multiply_homographies(const Matrix3 &left, const Matrix3 &right);
Matrix3 inverse_homography(const Matrix3 &matrix);
// Rejects nonfinite coordinates and points on/too close to the projective horizon.
Point2 project_point(const Matrix3 &matrix, Point2 point);

// Hartley normalization; teammate four-pair elimination for minimal fits,
// homogeneous DLT/Jacobi for noisy refits and a zero-h33 fallback.
// At least four correspondences are required. Degenerate geometry is rejected.
Matrix3 fit_homography(const std::vector<Point2> &source, const std::vector<Point2> &target);

struct HomographyEstimate {
    Matrix3 matrix{}; // Maps B into A.
    std::vector<std::size_t> inliers;
    double rmse = 0; // Forward B->A reprojection RMSE in A pixels.
    int iterations = 0;
};

// Deterministic four-point RANSAC and repeated inlier refitting. threshold is a
// forward reprojection distance in A pixels. The caller must apply application-
// specific minimum inlier count/fraction checks; four consistent points alone
// do not establish that two photographs overlap.
HomographyEstimate estimate_homography(const std::vector<FeatureMatch> &matches,
                                       double threshold = 3.0, int max_iterations = 2000,
                                       unsigned seed = 379);

// Optional panorama model selection. Prefer a robust translation when it explains
// >=95% of the projective consensus and its consensus RMSE is within 10% of the
// homography (with a 0.5-pixel localization floor). This avoids extrapolating
// unnecessary projective terms from a narrow overlap in translation-only scenes.
// General projective callers should use estimate_homography directly.
HomographyEstimate stabilize_registration(const std::vector<FeatureMatch> &matches,
                                          const HomographyEstimate &estimate,
                                          double threshold = 3.0);

} // namespace stitch
