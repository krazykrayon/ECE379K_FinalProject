#include "stitch/cuda_blend.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stitch {
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create stream"); }
    ~Stream() { if (value) cudaStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value), "create event"); }
    ~Event() { if (value) cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

// Declared after host output storage and before enqueueing work. During exception
// unwinding, finish queued copies before their host destination can be destroyed.
struct CompletionGuard {
    cudaStream_t stream;
    bool pending = true;
    ~CompletionGuard() { if (pending) cudaStreamSynchronize(stream); }
};

struct Buffer {
    float* data = nullptr;
    explicit Buffer(std::size_t count) {
        if (count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(float))
            throw std::invalid_argument("Device allocation size is invalid");
        check(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(float)), "allocate device image");
    }
    ~Buffer() { if (data) cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept : data(std::exchange(other.data, nullptr)) {}
};

struct Level {
    int width, height, channels;
    Buffer storage;
    Level(int w, int h, int c) : width(w), height(h), channels(c),
        storage(static_cast<std::size_t>(w) * h * c) {}
    std::size_t count() const { return static_cast<std::size_t>(width) * height * channels; }
};

__device__ int clamp_index(long long index, int limit) {
    return index < 0 ? 0 : (index >= limit ? limit - 1 : static_cast<int>(index));
}

__device__ float bilinear(const float* source, int width, int height,
                          int channels, int x, int y, int channel) {
    const int x0 = clamp_index(x / 2, width);
    const int y0 = clamp_index(y / 2, height);
    const int x1 = clamp_index(x0 + 1, width);
    const int y1 = clamp_index(y0 + 1, height);
    const float fx = (x & 1) ? 0.5f : 0.0f;
    const float fy = (y & 1) ? 0.5f : 0.0f;
    const float a = source[(static_cast<std::size_t>(y0) * width + x0) * channels + channel];
    const float b = source[(static_cast<std::size_t>(y0) * width + x1) * channels + channel];
    const float c = source[(static_cast<std::size_t>(y1) * width + x0) * channels + channel];
    const float d = source[(static_cast<std::size_t>(y1) * width + x1) * channels + channel];
    return (a * (1.0f - fx) + b * fx) * (1.0f - fy)
         + (c * (1.0f - fx) + d * fx) * fy;
}

// Horizontal blur and decimation, followed by vertical blur and decimation.
// Keeping source-height rows preserves exactly the CPU separable convention.
__global__ void horizontal(const float* source, float* target,
                            int sw, int sh, int channels, int tw) {
    const std::size_t count = static_cast<std::size_t>(tw) * sh * channels;
    const float weights[5] = {1.f/16, 4.f/16, 6.f/16, 4.f/16, 1.f/16};
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         i < count; i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int channel = static_cast<int>(i % channels);
        const int x = static_cast<int>((i / channels) % tw);
        const int y = static_cast<int>(i / channels / tw);
        float sum = 0;
        for (int k = -2; k <= 2; ++k)
            sum += weights[k + 2] * source[(static_cast<std::size_t>(y) * sw + clamp_index(2LL*x+k, sw)) * channels + channel];
        target[i] = sum;
    }
}

__global__ void vertical(const float* source, float* target,
                          int width, int sh, int channels, int th) {
    const std::size_t count = static_cast<std::size_t>(width) * th * channels;
    const float weights[5] = {1.f/16, 4.f/16, 6.f/16, 4.f/16, 1.f/16};
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         i < count; i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int channel = static_cast<int>(i % channels);
        const int x = static_cast<int>((i / channels) % width);
        const int y = static_cast<int>(i / channels / width);
        float sum = 0;
        for (int k = -2; k <= 2; ++k)
            sum += weights[k + 2] * source[(static_cast<std::size_t>(clamp_index(2LL*y+k, sh)) * width + x) * channels + channel];
        target[i] = sum;
    }
}

__global__ void blend_level(const float* a, const float* b, const float* mask,
                             const float* coarse_a, const float* coarse_b,
                             float* output, int width, int height, int channels,
                             int cw, int ch) {
    const std::size_t count = static_cast<std::size_t>(width) * height * channels;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         i < count; i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int channel = static_cast<int>(i % channels);
        const int x = static_cast<int>((i / channels) % width);
        const int y = static_cast<int>(i / channels / width);
        float av = a[i], bv = b[i];
        if (coarse_a) {
            av -= bilinear(coarse_a, cw, ch, channels, x, y, channel);
            bv -= bilinear(coarse_b, cw, ch, channels, x, y, channel);
        }
        const float weight = mask[i / channels];
        output[i] = weight * av + (1.f - weight) * bv;
    }
}

__global__ void reconstruct(const float* coarse, const float* residual, float* output,
                             int width, int height, int channels, int cw, int ch) {
    const std::size_t count = static_cast<std::size_t>(width) * height * channels;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
         i < count; i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int channel = static_cast<int>(i % channels);
        const int x = static_cast<int>((i / channels) % width);
        const int y = static_cast<int>(i / channels / width);
        output[i] = residual[i] + bilinear(coarse, cw, ch, channels, x, y, channel);
    }
}

unsigned blocks(std::size_t count) {
    return static_cast<unsigned>(std::min<std::size_t>((count + 255) / 256, 65535));
}

void validate_image(const Image& image) {
    if (image.width <= 0 || image.height <= 0 || image.channels <= 0)
        throw std::invalid_argument("Image dimensions must be positive");
    std::size_t count = static_cast<std::size_t>(image.width);
    if (count > std::numeric_limits<std::size_t>::max() / image.height)
        throw std::invalid_argument("Image dimensions overflow");
    count *= image.height;
    if (count > std::numeric_limits<std::size_t>::max() / image.channels)
        throw std::invalid_argument("Image dimensions overflow");
    count *= image.channels;
    if (count != image.pixels.size() || count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::invalid_argument("Image storage does not match dimensions");
    for (float value : image.pixels)
        if (!std::isfinite(value)) throw std::invalid_argument("Image values must be finite");
}

} // namespace

bool cuda_available() noexcept {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

Image blend_pair_cuda(const Image& a, const Image& b, const Image& mask,
                      int levels, CudaTimings* timings) {
    const auto begin = std::chrono::steady_clock::now();
    if (timings) *timings = {};
    validate_image(a); validate_image(b); validate_image(mask);
    if (a.width != b.width || a.height != b.height || a.channels != b.channels ||
        a.width != mask.width || a.height != mask.height || mask.channels != 1)
        throw std::invalid_argument("Blend inputs must have matching dimensions and a one-channel mask");
    if (levels < 1) throw std::invalid_argument("Pyramid levels must be positive");
    for (float value : mask.pixels)
        if (value < 0 || value > 1) throw std::invalid_argument("Mask values must be in [0,1]");

    Stream stream;
    Event upload_start, upload_end, compute_end, download_end;
    std::vector<Level> ap, bp, mp, residuals;
    int width = a.width, height = a.height;
    for (int level = 0; level < levels; ++level) {
        ap.emplace_back(width, height, a.channels);
        bp.emplace_back(width, height, a.channels);
        mp.emplace_back(width, height, 1);
        residuals.emplace_back(width, height, a.channels);
        if (width == 1 && height == 1) break;
        width = width / 2 + width % 2;
        height = height / 2 + height % 2;
    }
    Buffer scratch(static_cast<std::size_t>(a.width / 2 + a.width % 2) * a.height * a.channels);
    Image output(a.width, a.height, a.channels);
    CompletionGuard completion{stream.value};
    check(cudaEventRecord(upload_start.value, stream.value), "record upload start");
    auto upload = [&](const Image& host, Level& device) {
        check(cudaMemcpyAsync(device.storage.data, host.pixels.data(), host.pixels.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream.value), "upload image");
    };
    upload(a, ap[0]); upload(b, bp[0]); upload(mask, mp[0]);
    check(cudaEventRecord(upload_end.value, stream.value), "record upload end");
    auto downsample = [&](const Level& source, Level& target) {
        const std::size_t intermediate = static_cast<std::size_t>(target.width) * source.height * source.channels;
        horizontal<<<blocks(intermediate), 256, 0, stream.value>>>(source.storage.data, scratch.data,
            source.width, source.height, source.channels, target.width);
        check(cudaGetLastError(), "launch horizontal Gaussian");
        vertical<<<blocks(target.count()), 256, 0, stream.value>>>(scratch.data, target.storage.data,
            target.width, source.height, source.channels, target.height);
        check(cudaGetLastError(), "launch vertical Gaussian");
    };
    for (std::size_t i = 1; i < ap.size(); ++i) {
        downsample(ap[i-1], ap[i]); downsample(bp[i-1], bp[i]); downsample(mp[i-1], mp[i]);
    }
    for (std::size_t i = 0; i < ap.size(); ++i) {
        const bool coarse = i + 1 < ap.size();
        blend_level<<<blocks(ap[i].count()), 256, 0, stream.value>>>(
            ap[i].storage.data, bp[i].storage.data, mp[i].storage.data,
            coarse ? ap[i+1].storage.data : nullptr, coarse ? bp[i+1].storage.data : nullptr,
            residuals[i].storage.data, ap[i].width, ap[i].height, a.channels,
            coarse ? ap[i+1].width : 0, coarse ? ap[i+1].height : 0);
        check(cudaGetLastError(), "launch Laplacian blend");
    }
    // Reuse A's pyramid for reconstruction after all residuals have been formed.
    const std::size_t last = ap.size() - 1;
    check(cudaMemcpyAsync(ap[last].storage.data, residuals[last].storage.data,
        ap[last].count() * sizeof(float), cudaMemcpyDeviceToDevice, stream.value), "copy coarsest blend");
    for (std::size_t i = last; i-- > 0;) {
        reconstruct<<<blocks(ap[i].count()), 256, 0, stream.value>>>(ap[i+1].storage.data,
            residuals[i].storage.data, ap[i].storage.data, ap[i].width, ap[i].height,
            a.channels, ap[i+1].width, ap[i+1].height);
        check(cudaGetLastError(), "launch reconstruction");
    }
    check(cudaEventRecord(compute_end.value, stream.value), "record compute end");
    check(cudaMemcpyAsync(output.pixels.data(), ap[0].storage.data, output.pixels.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, stream.value), "download result");
    check(cudaEventRecord(download_end.value, stream.value), "record download end");
    check(cudaStreamSynchronize(stream.value), "synchronize blend");
    completion.pending = false;
    CudaTimings result;
    check(cudaEventElapsedTime(&result.upload_ms, upload_start.value, upload_end.value), "time upload");
    check(cudaEventElapsedTime(&result.compute_ms, upload_end.value, compute_end.value), "time computation");
    check(cudaEventElapsedTime(&result.download_ms, compute_end.value, download_end.value), "time download");
    // Explicitly release allocations before the host end timestamp.
    residuals.clear(); mp.clear(); bp.clear(); ap.clear();
    check(cudaFree(scratch.data), "release scratch");
    scratch.data = nullptr;
    result.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    if (timings) *timings = result;
    return output;
}

} // namespace stitch
