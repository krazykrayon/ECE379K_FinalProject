#include "internal.cuh"

namespace stitch::gpu {
namespace {

// Adapted from origin/laplacian:laplace/laplacian.cu (commit 1f47be5).
// Detail is exactly the current Gaussian level minus expanded coarse content.
__global__ void subtract_expanded(DeviceLevel fine, DeviceLevel coarse, DeviceLevel detail) {
    const auto plane = static_cast<std::size_t>(fine.width) * fine.height;
    for (std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         index < fine.samples(); index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int channel = static_cast<int>(index / plane);
        const auto pixel = index % plane;
        const int x = static_cast<int>(pixel % fine.width);
        const int y = static_cast<int>(pixel / fine.width);
        detail.pixels[index] = fine.pixels[index] - expanded_sample(coarse, x, y, channel);
    }
}

} // namespace

void build_laplacian(const DevicePyramid &gaussian, DevicePyramid &laplacian, cudaStream_t stream) {
    const auto last = gaussian.levels.size() - 1;
    for (std::size_t index = 0; index < last; ++index) {
        const auto fine = gaussian.levels[index];
        subtract_expanded<<<blocks(fine.samples()), 256, 0, stream>>>(
            fine, gaussian.levels[index + 1], laplacian.levels[index]);
        check(cudaGetLastError(), "launch Laplacian subtraction");
    }
    check(cudaMemcpyAsync(laplacian.levels[last].pixels, gaussian.levels[last].pixels,
                          gaussian.levels[last].samples() * sizeof(float), cudaMemcpyDeviceToDevice,
                          stream),
          "copy coarse Laplacian base");
}

} // namespace stitch::gpu
