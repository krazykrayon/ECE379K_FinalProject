#include "internal.cuh"

namespace stitch::gpu {
namespace {
// One thread owns one float. This is a byte-preserving layout permutation;
// no filtering, weighting, or rounding is performed here.
__global__ void pack_channels(const float *interleaved, DeviceLevel planar) {
    const auto plane = std::size_t(planar.width) * planar.height;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < planar.samples();
         i += std::size_t(blockDim.x) * gridDim.x) {
        const auto channel = i / plane, pixel = i % plane;
        planar.pixels[i] = interleaved[pixel * planar.channels + channel];
    }
}
__global__ void unpack_channels(DeviceLevel planar, float *interleaved) {
    const auto plane = std::size_t(planar.width) * planar.height;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < planar.samples();
         i += std::size_t(blockDim.x) * gridDim.x) {
        const auto pixel = i / planar.channels, channel = i % planar.channels;
        interleaved[i] = planar.pixels[channel * plane + pixel];
    }
}
} // namespace

void pack_interleaved(const float *source, DeviceLevel planar, cudaStream_t stream) {
    pack_channels<<<blocks(planar.samples()), 256, 0, stream>>>(source, planar);
    check(cudaGetLastError(), "pack interleaved channels on GPU");
}
void unpack_interleaved(DeviceLevel planar, float *target, cudaStream_t stream) {
    unpack_channels<<<blocks(planar.samples()), 256, 0, stream>>>(planar, target);
    check(cudaGetLastError(), "unpack planar channels on GPU");
}
} // namespace stitch::gpu
