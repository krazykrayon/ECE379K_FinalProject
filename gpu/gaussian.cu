#include "internal.cuh"

namespace stitch::gpu {
namespace {

// Separable form of the teammate's five-by-five Gaussian filter. Each pass
// performs five taps and keeps the even source positions on its axis.
__global__ void horizontal_reduce(DeviceLevel source, DeviceLevel target) {
    const float weights[5] = {1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
    const auto target_plane = static_cast<std::size_t>(target.width) * target.height;
    const auto source_plane = static_cast<std::size_t>(source.width) * source.height;
    for (std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         index < target.samples(); index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int channel = static_cast<int>(index / target_plane);
        const auto pixel = index % target_plane;
        const int x = static_cast<int>(pixel % target.width);
        const int y = static_cast<int>(pixel / target.width);
        float sum = 0;
        for (int tap = -2; tap <= 2; ++tap) {
            const int source_x = reflect101(2LL * x + tap, source.width);
            sum += weights[tap + 2] *
                   source.pixels[channel * source_plane +
                                 static_cast<std::size_t>(y) * source.width + source_x];
        }
        target.pixels[index] = sum;
    }
}

__global__ void vertical_reduce(DeviceLevel source, DeviceLevel target) {
    const float weights[5] = {1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
    const auto target_plane = static_cast<std::size_t>(target.width) * target.height;
    const auto source_plane = static_cast<std::size_t>(source.width) * source.height;
    for (std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         index < target.samples(); index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int channel = static_cast<int>(index / target_plane);
        const auto pixel = index % target_plane;
        const int x = static_cast<int>(pixel % target.width);
        const int y = static_cast<int>(pixel / target.width);
        float sum = 0;
        for (int tap = -2; tap <= 2; ++tap) {
            const int source_y = reflect101(2LL * y + tap, source.height);
            sum += weights[tap + 2] *
                   source.pixels[channel * source_plane +
                                 static_cast<std::size_t>(source_y) * source.width + x];
        }
        target.pixels[index] = sum;
    }
}

} // namespace

void build_gaussian(DevicePyramid &pyramid, DeviceBuffer &scratch, cudaStream_t stream) {
    for (std::size_t index = 1; index < pyramid.levels.size(); ++index) {
        const auto source = pyramid.levels[index - 1];
        const auto target = pyramid.levels[index];
        const DeviceLevel horizontal{target.width, source.height, source.channels, scratch.data};
        horizontal_reduce<<<blocks(horizontal.samples()), 256, 0, stream>>>(source, horizontal);
        check(cudaGetLastError(), "launch horizontal Gaussian reduction");
        vertical_reduce<<<blocks(target.samples()), 256, 0, stream>>>(horizontal, target);
        check(cudaGetLastError(), "launch vertical Gaussian reduction");
    }
}

} // namespace stitch::gpu
