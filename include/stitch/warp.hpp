#pragma once

#include "stitch/homography.hpp"
#include "stitch/image.hpp"
#include <cstddef>
#include <utility>
#include <vector>

namespace stitch {

// Pixel-center coordinates in the common anchor frame. Canvas pixel (x,y)
// samples anchor coordinate (x+origin_x,y+origin_y).
struct CanvasBounds {
    int width = 0, height = 0;
    double origin_x = 0, origin_y = 0;
};

// Bounds transformed source pixel-center corners, with inclusive last pixel.
// Rejects nonfinite/singular transforms, projective horizons through a source,
// unreasonable coordinate ranges, and canvases above the allocation limit.
CanvasBounds canvas_bounds(const std::vector<Image> &images,
                           const std::vector<Matrix3> &image_to_anchor,
                           std::size_t max_pixels = 80000000);
// Geometry-only overload avoids copying or rescanning source image storage.
CanvasBounds canvas_bounds(const std::vector<std::pair<int, int>> &dimensions,
                           const std::vector<Matrix3> &image_to_anchor,
                           std::size_t max_pixels = 80000000);

struct WarpedLayer {
    Image image;    // Bilinear inverse warp; source-edge extension outside support.
    Image coverage; // Binary 0/1 source support in canvas coordinates.
    Image weight;   // Positive source-edge distance within support; 0 outside.
};

// Shared host validation and matrix inversion for both warp backends.
Matrix3 prepare_inverse_warp(const Image &source, const Matrix3 &image_to_anchor,
                             const CanvasBounds &canvas, int threads = 1);

struct WarpTimings {
    double total_ms = 0; // Standalone: host wall; resident: upload + kernel device intervals.
    double upload_ms = 0;
    double kernel_ms = 0;
    double download_ms = 0;
};

WarpedLayer warp_layer_cuda(const Image &source, const Matrix3 &image_to_anchor,
                            const CanvasBounds &canvas, WarpTimings *timings = nullptr,
                            int host_threads = 1);

WarpedLayer warp_layer(const Image &source, const Matrix3 &image_to_anchor,
                       const CanvasBounds &canvas, int threads = 1);

// Deterministic nearest support fill using a Manhattan-distance breadth-first
// traversal. Leaves covered samples untouched, fills only uncovered samples.
// Useful before pyramid blending of an accumulated, irregular panorama support.
// Throws if no source support exists; requires binary matching coverage.
void extend_into_uncovered(Image &image, const Image &coverage, int threads = 1);

} // namespace stitch
