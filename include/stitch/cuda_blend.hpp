#pragma once

#include "stitch/image.hpp"

namespace stitch {

// Event timings exclude allocation. total_ms is host wall time including setup,
// allocation and all transfers, suitable for end-to-end comparison with the CPU.
struct CudaTimings {
    float upload_ms = 0;
    float compute_ms = 0;
    float download_ms = 0;
    double total_ms = 0;
};

bool cuda_available() noexcept;

// Same mathematical and validation contract as blend_pair. Throws runtime_error
// on CUDA errors. Inputs and output remain host-resident; inputs are not modified.
Image blend_pair_cuda(const Image& a, const Image& b, const Image& mask,
                      int levels = 5, CudaTimings* timings = nullptr);

} // namespace stitch
