#include "internal.cuh"

namespace stitch::gpu {
namespace {

__global__ void weighted_sum(DeviceLevel a, DeviceLevel b, DeviceLevel mask, DeviceLevel output) {
    const auto plane = static_cast<std::size_t>(a.width) * a.height;
    for (std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         index < a.samples(); index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const float weight = mask.pixels[index % plane];
        output.pixels[index] = weight * a.pixels[index] + (1 - weight) * b.pixels[index];
    }
}

__global__ void add_expanded(DeviceLevel coarse, DeviceLevel detail, DeviceLevel output) {
    const auto plane = static_cast<std::size_t>(output.width) * output.height;
    for (std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         index < output.samples(); index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int channel = static_cast<int>(index / plane);
        const auto pixel = index % plane;
        const int x = static_cast<int>(pixel % output.width);
        const int y = static_cast<int>(pixel / output.width);
        output.pixels[index] = detail.pixels[index] + expanded_sample(coarse, x, y, channel);
    }
}

} // namespace

void mix_bands(const DevicePyramid &a, const DevicePyramid &b, const DevicePyramid &mask,
               DevicePyramid &mixed, cudaStream_t stream) {
    for (std::size_t index = 0; index < a.levels.size(); ++index) {
        const auto output = mixed.levels[index];
        weighted_sum<<<blocks(output.samples()), 256, 0, stream>>>(a.levels[index], b.levels[index],
                                                                   mask.levels[index], output);
        check(cudaGetLastError(), "launch weighted Laplacian blend");
    }
}

void reconstruct(const DevicePyramid &mixed, DevicePyramid &output, cudaStream_t stream) {
    const auto last = mixed.levels.size() - 1;
    check(cudaMemcpyAsync(output.levels[last].pixels, mixed.levels[last].pixels,
                          mixed.levels[last].samples() * sizeof(float), cudaMemcpyDeviceToDevice,
                          stream),
          "copy reconstruction base");
    for (std::size_t index = last; index > 0; --index) {
        const auto fine = output.levels[index - 1];
        add_expanded<<<blocks(fine.samples()), 256, 0, stream>>>(output.levels[index],
                                                                 mixed.levels[index - 1], fine);
        check(cudaGetLastError(), "launch pyramid reconstruction");
    }
}

} // namespace stitch::gpu
