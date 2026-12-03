#pragma once

#include "stitch/image.hpp"
#include <vector>

namespace stitch {

// Images use interleaved RGB on the host. GPU kernels use planar float storage.
// Both backends use [1,4,6,4,1]/16 filtering and reflect-101 borders.
// Reduce samples at (2*x,2*y), rounding dimensions up. Expand uses the
// teammate's Gaussian polyphase filter. The final Laplacian level is the base.
struct Pyramid {
    std::vector<Image> gaussian;
    std::vector<Image> laplacian;
};

struct BlendTimings {
    double total_ms = 0;
    double pack_ms = 0; // Host channel conversion; zero in the CUDA blend hot path.
    double allocation_ms = 0; // CUDA blend: host output plus device/stream resources.
    double upload_ms = 0; // CUDA blend includes device channel packing.
    double gaussian_ms = 0;
    double laplacian_ms = 0;
    double mix_ms = 0;
    double reconstruct_ms = 0;
    double download_ms = 0; // CUDA blend includes device channel unpacking.
    // Host wait overlaps queued device work. Do not add it to device event times.
    double wait_ms = 0;
};

Image reduce_gaussian_cpu(const Image &input, int threads = 1);
Image expand_gaussian_cpu(const Image &input, int width, int height, int threads = 1);
Pyramid decompose_cpu(const Image &input, int levels, int threads = 1);
Image blend_cpu(const Image &a, const Image &b, const Image &mask, int levels, int threads = 1,
                BlendTimings *timings = nullptr);

bool cuda_available() noexcept;
// Creates the CUDA primary context (one-time driver/context startup) and returns
// its wall time in ms. Later CUDA calls in the process no longer pay this cost.
double cuda_initialize();
Pyramid decompose_cuda(const Image &input, int levels);
Image blend_cuda(const Image &a, const Image &b, const Image &mask, int levels,
                 BlendTimings *timings = nullptr, int host_threads = 1);

} // namespace stitch
