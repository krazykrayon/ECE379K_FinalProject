#include "internal.cuh"

namespace stitch::gpu {
namespace {
constexpr int infinity = 0x3fffffff;

// One thread owns a canvas pixel. Update support and prepare both blend inputs
// exactly as the CPU helper does, using planar channels throughout.
__global__ void mask_kernel(DeviceLevel a, DeviceLevel b, float *coverage, float *weight,
                            const float *other_coverage, const float *other_weight,
                            float *mask, int *status) {
    const auto count = static_cast<std::size_t>(a.width) * a.height;
    bool overlap = false;
    for (auto p = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         p < count; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const bool have_a = coverage[p] != 0, have_b = other_coverage[p] != 0;
        if (have_a && have_b) {
            mask[p] = weight[p] / (weight[p] + other_weight[p]);
            overlap = true;
        } else {
            mask[p] = have_a ? 1.0f : 0.0f;
            for (int c = 0; c < a.channels; ++c) {
                const auto sample = c * count + p;
                if (have_a) b.pixels[sample] = a.pixels[sample];
                if (have_b) a.pixels[sample] = b.pixels[sample];
            }
        }
        coverage[p] = have_a || have_b ? 1.0f : 0.0f;
        weight[p] += other_weight[p];
    }
    const bool block_overlap = __syncthreads_or(overlap);
    if (threadIdx.x == 0 && block_overlap) atomicExch(status + 1, 1);
}

__global__ void check_overlap(int *status) {
    if (!status[1]) atomicOr(status, 2);
}

__device__ bool better(int distance, int seed, int best_distance, int best_seed) {
    return seed >= 0 && (distance < best_distance ||
                        (distance == best_distance && (best_seed < 0 || seed < best_seed)));
}

// Exact Manhattan nearest-support transform, with row-major seed tie breaking.
// Two linear scans per row, then two per column: O(canvas pixels), independent
// of the width of uncovered regions. No iterative CPU-controlled flood fill.
__global__ void row_seeds(const float *coverage, int width, int height, int *distance, int *seed) {
    const int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= height) return;
    int best_distance = infinity, best_seed = -1;
    for (int x = 0; x < width; ++x) {
        const int p = y * width + x;
        if (coverage[p] != 0) { best_distance = 0; best_seed = p; }
        distance[p] = best_distance;
        seed[p] = best_seed;
        if (best_seed >= 0) ++best_distance;
    }
    best_distance = infinity;
    best_seed = -1;
    for (int x = width - 1; x >= 0; --x) {
        const int p = y * width + x;
        if (coverage[p] != 0) { best_distance = 0; best_seed = p; }
        if (better(best_distance, best_seed, distance[p], seed[p])) {
            distance[p] = best_distance;
            seed[p] = best_seed;
        }
        if (best_seed >= 0) ++best_distance;
    }
}

__global__ void column_seeds(int width, int height, int *distance, int *seed) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;
    int best_distance = infinity, best_seed = -1;
    for (int y = 0; y < height; ++y) {
        const int p = y * width + x;
        if (better(distance[p], seed[p], best_distance, best_seed)) {
            best_distance = distance[p]; best_seed = seed[p];
        }
        distance[p] = best_distance; seed[p] = best_seed;
        if (best_seed >= 0) ++best_distance;
    }
    best_distance = infinity; best_seed = -1;
    for (int y = height - 1; y >= 0; --y) {
        const int p = y * width + x;
        if (better(distance[p], seed[p], best_distance, best_seed)) {
            best_distance = distance[p]; best_seed = seed[p];
        }
        distance[p] = best_distance; seed[p] = best_seed;
        if (best_seed >= 0) ++best_distance;
    }
}

__global__ void fill_support(DeviceLevel image, const float *coverage, const int *seed, int *status) {
    const auto count = static_cast<std::size_t>(image.width) * image.height;
    for (auto p = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         p < count; p += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        if (seed[p] < 0) { atomicOr(status, 1); continue; }
        if (coverage[p] != 0) continue;
        // Seeds always point to covered pixels, which this kernel never writes.
        for (int c = 0; c < image.channels; ++c)
            image.pixels[c * count + p] = image.pixels[c * count + seed[p]];
    }
}

__global__ void clear_kernel(DeviceLevel image, const float *coverage) {
    const auto count = static_cast<std::size_t>(image.width) * image.height;
    for (auto p = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         p < count; p += static_cast<std::size_t>(blockDim.x) * gridDim.x)
        if (coverage[p] == 0)
            for (int c = 0; c < image.channels; ++c) image.pixels[c * count + p] = 0;
}
} // namespace

void prepare_mask(DeviceLevel composite, DeviceLevel layer, float *coverage, float *weight,
                  const float *layer_coverage, const float *layer_weight, float *mask,
                  int *status, cudaStream_t stream) {
    check(cudaMemsetAsync(status + 1, 0, sizeof(int), stream), "reset overlap flag");
    mask_kernel<<<blocks(static_cast<std::size_t>(composite.width) * composite.height), 256, 0, stream>>>(
        composite, layer, coverage, weight, layer_coverage, layer_weight, mask, status);
    check(cudaGetLastError(), "prepare device blend mask");
    check_overlap<<<1, 1, 0, stream>>>(status);
    check(cudaGetLastError(), "check device overlap");
}

void extend_support(DeviceLevel image, const float *coverage, int *distance, int *seed,
                    int *status, cudaStream_t stream) {
    row_seeds<<<(image.height + 127) / 128, 128, 0, stream>>>(coverage, image.width, image.height, distance, seed);
    check(cudaGetLastError(), "scan support rows");
    column_seeds<<<(image.width + 127) / 128, 128, 0, stream>>>(image.width, image.height, distance, seed);
    check(cudaGetLastError(), "scan support columns");
    fill_support<<<blocks(static_cast<std::size_t>(image.width) * image.height), 256, 0, stream>>>(
        image, coverage, seed, status);
    check(cudaGetLastError(), "extend device support");
}

void clear_uncovered(DeviceLevel image, const float *coverage, cudaStream_t stream) {
    clear_kernel<<<blocks(static_cast<std::size_t>(image.width) * image.height), 256, 0, stream>>>(image, coverage);
    check(cudaGetLastError(), "clear uncovered canvas");
}
} // namespace stitch::gpu
