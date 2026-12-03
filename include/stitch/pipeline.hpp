#pragma once

#include "stitch/homography.hpp"
#include "stitch/pyramid.hpp"
#include "stitch/warp.hpp"
#include <vector>

namespace stitch {

enum class Backend { cpu, cuda };

struct StitchOptions {
    Backend backend = Backend::cpu;
    bool cuda_resident = true; // Keep warp, support, masks and blending on the device.
    int threads = 1;
    int levels = 6;
    int max_features = 1200;
    double match_ratio = 0.75;
    double ransac_threshold = 3.0;
    int min_inliers = 12;
    std::size_t max_canvas_pixels = 40000000;
};

struct PairAlignment {
    std::size_t a = 0;
    std::size_t b = 0;
    std::size_t matches = 0;
    HomographyEstimate fit;
    bool accepted = false;
};

struct Registration {
    std::vector<std::size_t> feature_counts;
    std::vector<PairAlignment> pairs;
    std::vector<Matrix3> image_to_anchor;
    std::vector<std::size_t> order;
};

struct CpuTimings {
    double features_ms = 0;
    double matching_ms = 0;
    double homography_ms = 0;
    double warp_ms = 0; // Selected backend wall time, including CUDA transfers when selected.
    double masks_ms = 0; // Selected backend: host wall time or resident GPU event time.
};

struct StitchResult {
    Image image;
    Registration registration;
    CpuTimings cpu;
    BlendTimings blending;
    WarpTimings gpu_warp;
    double total_ms = 0;     // Pipeline wall time, excluding cuda_init_ms.
    double cuda_init_ms = 0; // One-time CUDA context startup (CUDA backend only).
};

// CPU registration only: features -> matches -> robust homographies -> overlap graph.
// Does not warp images or construct blend pyramids. Backend selection is unused.
Registration register_images(const std::vector<Image> &images, const StitchOptions &options,
                             CpuTimings *timings = nullptr);

// GPU downstream pipeline. Registration remains on the CPU; only original
// images are uploaded and the final composite plus a status word downloaded.
Image warp_and_blend_cuda(const std::vector<Image> &images, const Registration &registration,
                          const StitchOptions &options, CpuTimings &cpu,
                          BlendTimings &blending, WarpTimings &warp);

// CPU stages use helper functions in cpu_pipeline.cpp. The calling thread
// launches and waits for the selected warp and blend backends.
StitchResult stitch_images(const std::vector<Image> &images, const StitchOptions &options);

} // namespace stitch
