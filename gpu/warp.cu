#include "internal.cuh"
#include "stitch/warp.hpp"

namespace stitch {
namespace {
struct InverseMap {
    double h[9];
};

// One thread owns one canvas pixel, including its coverage and edge weight.
// Coordinates use double precision; image samples and interpolation use floats,
// matching the CPU reference. Source RGB stays interleaved for this stage.
__global__ void inverse_warp(const float *source, int width, int height, int channels, float *image,
                             float *coverage, float *weight, int canvas_width, std::size_t count,
                             double origin_x, double origin_y, InverseMap inverse) {
    for (std::size_t pixel = blockIdx.x * blockDim.x + threadIdx.x; pixel < count;
         pixel += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const double x = pixel % canvas_width + origin_x;
        const double y = pixel / canvas_width + origin_y;
        const double *h = inverse.h;
        const double denominator = h[6] * x + h[7] * y + h[8];
        double sx = 0, sy = 0;
        bool finite_coordinates = isfinite(denominator) && fabs(denominator) > 1e-14;
        if (finite_coordinates) {
            sx = (h[0] * x + h[1] * y + h[2]) / denominator;
            sy = (h[3] * x + h[4] * y + h[5]) / denominator;
            finite_coordinates = isfinite(sx) && isfinite(sy);
        }
        constexpr double tolerance = 1e-7;
        const bool valid = finite_coordinates && sx >= -tolerance && sy >= -tolerance &&
                           sx <= width - 1 + tolerance && sy <= height - 1 + tolerance;
        coverage[pixel] = valid ? 1.0f : 0.0f;
        if (!finite_coordinates)
            sx = sy = 0;
        sx = fmin(fmax(sx, 0.0), double(width - 1));
        sy = fmin(fmax(sy, 0.0), double(height - 1));
        weight[pixel] =
            valid ? float(fmin(fmin(sx + 1, sy + 1), fmin(width - sx, height - sy))) : 0.0f;
        const int left = int(floor(sx)), top = int(floor(sy));
        const int right = min(left + 1, width - 1), bottom = min(top + 1, height - 1);
        const float fx = float(sx - left), fy = float(sy - top);
        for (int c = 0; c < channels; ++c) {
            const float upper =
                source[(std::size_t(top) * width + left) * channels + c] * (1 - fx) +
                source[(std::size_t(top) * width + right) * channels + c] * fx;
            const float lower =
                source[(std::size_t(bottom) * width + left) * channels + c] * (1 - fx) +
                source[(std::size_t(bottom) * width + right) * channels + c] * fx;
            image[pixel * channels + c] = upper * (1 - fy) + lower * fy;
        }
    }
}
} // namespace

void gpu::launch_warp(const float *source, int width, int height, int channels,
                      float *output, float *coverage, float *weight,
                      const CanvasBounds &canvas, const Matrix3 &matrix, cudaStream_t stream) {
    InverseMap inverse{};
    std::copy(matrix.begin(), matrix.end(), inverse.h);
    const auto count = static_cast<std::size_t>(canvas.width) * canvas.height;
    inverse_warp<<<gpu::blocks(count), 256, 0, stream>>>(
        source, width, height, channels, output, coverage, weight, canvas.width, count,
        canvas.origin_x, canvas.origin_y, inverse);
    gpu::check(cudaGetLastError(), "launch inverse warp");
}

WarpedLayer warp_layer_cuda(const Image &source, const Matrix3 &transform,
                            const CanvasBounds &canvas, WarpTimings *timings, int host_threads) {
    const auto start = std::chrono::steady_clock::now();
    if (timings)
        *timings = {};
    const auto matrix = prepare_inverse_warp(source, transform, canvas, host_threads);
    WarpedLayer result{Image(canvas.width, canvas.height, source.channels),
                       Image(canvas.width, canvas.height, 1),
                       Image(canvas.width, canvas.height, 1)};
    WarpTimings measured;
    {
        gpu::Stream stream;
        gpu::DeviceBuffer input(source.pixels.size()), output(result.image.pixels.size()),
            coverage(result.coverage.pixels.size()), weight(result.weight.pixels.size());
        gpu::Event begin, uploaded, warped, downloaded;
        gpu::CompletionGuard completion{stream.value};

        // 1. Upload the original image and pass the inverse matrix by value.
        begin.record(stream.value);
        gpu::check(cudaMemcpyAsync(input.data, source.pixels.data(),
                                   source.pixels.size() * sizeof(float), cudaMemcpyHostToDevice,
                                   stream.value),
                   "upload warp source");
        uploaded.record(stream.value);
        // 2. Pull bilinear samples and calculate coverage/edge weights.
        const auto count = result.coverage.pixels.size();
        gpu::launch_warp(input.data, source.width, source.height, source.channels,
                         output.data, coverage.data, weight.data, canvas, matrix, stream.value);
        warped.record(stream.value);
        // 3. Return layers for the existing host mask/support preparation.
        gpu::check(cudaMemcpyAsync(result.image.pixels.data(), output.data,
                                   result.image.pixels.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream.value),
                   "download warped image");
        gpu::check(cudaMemcpyAsync(result.coverage.pixels.data(), coverage.data,
                                   count * sizeof(float), cudaMemcpyDeviceToHost, stream.value),
                   "download warp coverage");
        gpu::check(cudaMemcpyAsync(result.weight.pixels.data(), weight.data, count * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream.value),
                   "download warp weights");
        downloaded.record(stream.value);
        gpu::check(cudaStreamSynchronize(stream.value), "finish inverse warp");
        completion.pending = false;
        measured.upload_ms = gpu::milliseconds(begin, uploaded);
        measured.kernel_ms = gpu::milliseconds(uploaded, warped);
        measured.download_ms = gpu::milliseconds(warped, downloaded);
    }
    measured.total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (timings)
        *timings = measured;
    return result;
}
} // namespace stitch
