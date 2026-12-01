#pragma once

#include "stitch/pyramid.hpp"
#include "stitch/warp.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace stitch::gpu {

inline void check(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

inline std::size_t checked_samples(int width, int height, int channels) {
    if (width <= 0 || height <= 0 || channels <= 0) {
        throw std::invalid_argument("Image dimensions and channel count must be positive");
    }
    const auto maximum = std::numeric_limits<std::size_t>::max() / sizeof(float);
    const auto row = static_cast<std::size_t>(width);
    if (row > maximum / static_cast<std::size_t>(height) ||
        row * height > maximum / static_cast<std::size_t>(channels)) {
        throw std::invalid_argument("Image dimensions overflow storage");
    }
    return row * height * channels;
}

inline void validate_image(const Image &image) {
    if (image.pixels.size() != checked_samples(image.width, image.height, image.channels)) {
        throw std::invalid_argument("Image storage does not match its dimensions");
    }
    for (float value : image.pixels) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Image contains a nonfinite value");
        }
    }
}

class Stream {
  public:
    cudaStream_t value = nullptr;

    Stream() {
        check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create stream");
    }
    ~Stream() {
        if (value)
            cudaStreamDestroy(value);
    }
    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
};

// Declare after host download buffers and before the first asynchronous copy.
// Its destructor drains queued work before those host buffers can be destroyed.
struct CompletionGuard {
    cudaStream_t stream;
    bool pending = true;
    ~CompletionGuard() {
        if (pending)
            cudaStreamSynchronize(stream);
    }
};

class Event {
  public:
    cudaEvent_t value = nullptr;

    Event() {
        check(cudaEventCreate(&value), "create timing event");
    }
    ~Event() {
        if (value)
            cudaEventDestroy(value);
    }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
    void record(cudaStream_t stream) {
        check(cudaEventRecord(value, stream), "record event");
    }
};

inline double milliseconds(const Event &first, const Event &last) {
    float duration = 0;
    check(cudaEventElapsedTime(&duration, first.value, last.value), "read event duration");
    return duration;
}

class DeviceBuffer {
  public:
    float *data = nullptr;

    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t count) {
        allocate(count);
    }
    ~DeviceBuffer() {
        if (data)
            cudaFree(data);
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    void allocate(std::size_t count) {
        if (data || count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::invalid_argument("Invalid device allocation");
        }
        check(cudaMalloc(reinterpret_cast<void **>(&data), count * sizeof(float)),
              "allocate device buffer");
    }
};

struct DeviceLevel {
    int width;
    int height;
    int channels;
    float *pixels;

    __host__ __device__ std::size_t samples() const {
        return static_cast<std::size_t>(width) * height * channels;
    }
};

// Adapted from origin/laplacian:laplace/pyramid.h (commit 1f47be5).
// Each level has planar channels, and all levels share one owned allocation.
class DevicePyramid {
  public:
    std::vector<DeviceLevel> levels;
    DeviceBuffer storage;

    DevicePyramid(int width, int height, int channels, int requested_levels) {
        if (requested_levels < 1) {
            throw std::invalid_argument("Pyramid level count must be positive");
        }
        std::size_t count = 0;
        for (int level = 0; level < requested_levels; ++level) {
            const auto samples = checked_samples(width, height, channels);
            const auto maximum = std::numeric_limits<std::size_t>::max() / sizeof(float);
            if (samples > maximum - count) {
                throw std::invalid_argument("Pyramid storage overflows");
            }
            levels.push_back({width, height, channels, nullptr});
            count += samples;
            if (width == 1 && height == 1)
                break;
            width = width / 2 + width % 2;
            height = height / 2 + height % 2;
        }
        storage.allocate(count);
        std::size_t offset = 0;
        for (auto &level : levels) {
            level.pixels = storage.data + offset;
            offset += level.samples();
        }
    }
};

inline unsigned blocks(std::size_t samples) {
    return static_cast<unsigned>(std::min<std::size_t>((samples + 255) / 256, 65535));
}

// reflect-101 mirrors around the edge pixel without duplicating it.
__device__ inline int reflect101(long long index, int length) {
    if (length == 1)
        return 0;
    while (index < 0 || index >= length) {
        if (index < 0)
            index = -index;
        else
            index = 2LL * length - 2 - index;
    }
    return static_cast<int>(index);
}

// Teammate's Gaussian polyphase expansion from laplace/laplacian.cu.
// Even fine coordinates use three coarse taps; odd coordinates use two.
__device__ inline float expanded_sample(const DeviceLevel &coarse, int x, int y, int channel) {
    const int center_x = x / 2;
    const int center_y = y / 2;
    const bool even_x = x % 2 == 0;
    const bool even_y = y % 2 == 0;
    const int first_x = even_x ? center_x - 1 : center_x;
    const int first_y = even_y ? center_y - 1 : center_y;
    const int columns = even_x ? 3 : 2;
    const int rows = even_y ? 3 : 2;
    const float even_weights[3] = {0.125f, 0.75f, 0.125f};
    const float odd_weights[2] = {0.5f, 0.5f};
    const auto plane = static_cast<std::size_t>(coarse.width) * coarse.height;
    const float *source = coarse.pixels + channel * plane;
    float sum = 0;
    for (int row = 0; row < rows; ++row) {
        const int source_y = reflect101(first_y + row, coarse.height);
        const float weight_y = even_y ? even_weights[row] : odd_weights[row];
        float horizontal = 0;
        for (int column = 0; column < columns; ++column) {
            const int source_x = reflect101(first_x + column, coarse.width);
            const float weight_x = even_x ? even_weights[column] : odd_weights[column];
            horizontal +=
                weight_x * source[static_cast<std::size_t>(source_y) * coarse.width + source_x];
        }
        sum += weight_y * horizontal;
    }
    return sum;
}

void launch_warp(const float *source, int width, int height, int channels,
                 float *output, float *coverage, float *weight, const CanvasBounds &canvas,
                 const Matrix3 &inverse, cudaStream_t stream);
void prepare_mask(DeviceLevel composite, DeviceLevel layer, float *coverage, float *weight,
                  const float *layer_coverage, const float *layer_weight, float *mask,
                  int *status, cudaStream_t stream);
void extend_support(DeviceLevel image, const float *coverage, int *distance, int *seed,
                    int *status, cudaStream_t stream);
void clear_uncovered(DeviceLevel image, const float *coverage, cudaStream_t stream);

void pack_interleaved(const float *source, DeviceLevel planar, cudaStream_t stream);
void unpack_interleaved(DeviceLevel planar, float *target, cudaStream_t stream);

void build_gaussian(DevicePyramid &pyramid, DeviceBuffer &scratch, cudaStream_t stream);
void build_laplacian(const DevicePyramid &gaussian, DevicePyramid &laplacian, cudaStream_t stream);
void mix_bands(const DevicePyramid &a, const DevicePyramid &b, const DevicePyramid &mask,
               DevicePyramid &mixed, cudaStream_t stream);
void reconstruct(const DevicePyramid &mixed, DevicePyramid &output, cudaStream_t stream);

} // namespace stitch::gpu
