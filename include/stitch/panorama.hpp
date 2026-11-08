#pragma once
#include "stitch/homography.hpp"
#include "stitch/image.hpp"
#include <functional>
#include <string>
#include <vector>

namespace stitch {
struct PanoramaOptions {
    int threads = 1;
    int levels = 5;
    int max_features = 1200;
    int registration_max_dimension = 1200;
    int ransac_iterations = 2000;
    int min_inliers = 12;
    double ratio = 0.75;
    double reprojection_threshold = 3.0;
    double min_inlier_fraction = 0.2;
    std::size_t max_canvas_pixels = 40000000;
};
using BlendFunction = std::function<Image(const Image&, const Image&, const Image&, int, int)>;
struct PairRegistration {
    std::size_t a = 0, b = 0, matches = 0, inliers = 0;
    double rmse = 0;
    bool accepted = false;
    Matrix3 b_to_a = identity_homography();
    std::string rejection;
};
struct PanoramaResult {
    Image image, coverage;
    std::vector<Matrix3> transforms; // image-local coordinates -> image 0 frame
    std::vector<PairRegistration> pairs;
    std::vector<std::size_t> feature_counts, composition_order;
    double registration_ms = 0, composition_ms = 0;
    double origin_x = 0, origin_y = 0;
};
// Native feature detection, mutual ratio matching, RANSAC, maximum-spanning-tree
// registration, CPU inverse warping and sequential multiband composition.
// Inputs may be unordered but must form one connected overlap graph. No bundle
// adjustment or camera/parallax model. Rejects disconnected and unsafe geometry.
PanoramaResult stitch_panorama(const std::vector<Image>& images,
                              const PanoramaOptions& options = {},
                              BlendFunction blender = {});
// Independently usable composition with known image->anchor transforms.
PanoramaResult compose_registered(const std::vector<Image>& images,
                                 const std::vector<Matrix3>& transforms,
                                 const std::vector<std::size_t>& order,
                                 const PanoramaOptions& options = {},
                                 BlendFunction blender = {});
}
