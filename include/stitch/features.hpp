#pragma once
#include "stitch/image.hpp"
#include <array>
#include <vector>

namespace stitch {
struct Feature {
    double x = 0, y = 0, scale = 1, angle = 0;
    std::array<float, 128> descriptor{};
};
struct FeatureMatch { double ax, ay, bx, by, distance; };
// Native multiscale Harris corners with oriented 4x4x8 gradient histograms.
// Coordinates are original image pixels; angle is radians. This is a SIFT-like
// descriptor, not a full SIFT detector. Processing is capped at 1600 pixels on
// the longest side, and up to six sqrt(2)-spaced levels. Blank images return no
// features. Descriptors use clipped normalization followed by RootSIFT mapping.
std::vector<Feature> detect_features(const Image& image, int max_features = 1500, int threads = 1);
// Euclidean descriptor ratio test followed by mutual nearest-neighbor checking.
// At least two target descriptors are needed. Output order follows A's order.
std::vector<FeatureMatch> match_features(const std::vector<Feature>& a,
    const std::vector<Feature>& b, double ratio = 0.75, int threads = 1);
}
