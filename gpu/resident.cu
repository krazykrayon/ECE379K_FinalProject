#include "internal.cuh"
#include "stitch/pipeline.hpp"
#include <climits>
#include <memory>

namespace stitch {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
struct StepEvents {
    gpu::Event begin, uploaded, warped, mask, gaussian, laplacian, mixed, reconstructed, extended;
};
} // namespace

Image warp_and_blend_cuda(const std::vector<Image> &images, const Registration &registration,
                          const StitchOptions &options, CpuTimings &cpu,
                          BlendTimings &blending, WarpTimings &warp) {
    std::vector<std::pair<int, int>> sizes;
    std::vector<Matrix3> inverse;
    std::size_t source_samples = 0;
    for (const auto &image : images) {
        sizes.emplace_back(image.width, image.height);
        source_samples = std::max(source_samples, image.pixels.size());
    }
    const auto canvas = canvas_bounds(sizes, registration.image_to_anchor, options.max_canvas_pixels);
    for (std::size_t i = 0; i < images.size(); ++i)
        inverse.push_back(prepare_inverse_warp(images[i], registration.image_to_anchor[i],
                                               canvas, options.threads));
    const auto count = static_cast<std::size_t>(canvas.width) * canvas.height;
    if (count > INT_MAX) throw std::invalid_argument("device support index range exceeded");
    Image result(canvas.width, canvas.height, 3);
    int host_status = 0;
    const auto allocation_start = Clock::now();
    gpu::Stream stream;
    gpu::DeviceBuffer source(source_samples), staging(count * 3);
    gpu::DeviceBuffer coverage(count), weight(count), layer_coverage(count), layer_weight(count);
    // cudaMalloc storage is untyped; these two buffers hold int32 scratch data.
    static_assert(sizeof(int) == sizeof(float));
    gpu::DeviceBuffer distance_storage(count), seed_storage(count), status_storage(2);
    auto *distance = reinterpret_cast<int *>(distance_storage.data);
    auto *seed = reinterpret_cast<int *>(seed_storage.data);
    auto *status = reinterpret_cast<int *>(status_storage.data);
    gpu::DevicePyramid a(canvas.width, canvas.height, 3, options.levels);
    gpu::DevicePyramid b(canvas.width, canvas.height, 3, options.levels);
    gpu::DevicePyramid mask(canvas.width, canvas.height, 1, options.levels);
    gpu::DevicePyramid lap_a(canvas.width, canvas.height, 3, options.levels);
    gpu::DevicePyramid lap_b(canvas.width, canvas.height, 3, options.levels);
    gpu::DevicePyramid mixed(canvas.width, canvas.height, 3, options.levels);
    gpu::DeviceBuffer scratch(gpu::checked_samples((canvas.width + 1) / 2, canvas.height, 3));
    std::vector<std::unique_ptr<StepEvents>> events;
    for (std::size_t i = 0; i < images.size(); ++i) events.emplace_back(new StepEvents);
    gpu::Event final_begin, final_done;
    blending.allocation_ms = elapsed(allocation_start);
    gpu::CompletionGuard completion{stream.value};
    gpu::check(cudaMemsetAsync(status, 0, 2 * sizeof(int), stream.value), "reset pipeline status");

    for (std::size_t step = 0; step < registration.order.size(); ++step) {
        auto &e = *events[step];
        const auto index = registration.order[step];
        const auto &image = images[index];
        e.begin.record(stream.value);
        gpu::check(cudaMemcpyAsync(source.data, image.pixels.data(), image.pixels.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream.value), "upload source image");
        e.uploaded.record(stream.value);
        gpu::launch_warp(source.data, image.width, image.height, 3, staging.data,
                         step == 0 ? coverage.data : layer_coverage.data,
                         step == 0 ? weight.data : layer_weight.data,
                         canvas, inverse[index], stream.value);
        gpu::pack_interleaved(staging.data, step == 0 ? a.levels.front() : b.levels.front(), stream.value);
        e.warped.record(stream.value);
        if (step != 0) {
            gpu::prepare_mask(a.levels.front(), b.levels.front(), coverage.data, weight.data,
                              layer_coverage.data, layer_weight.data, mask.levels.front().pixels,
                              status, stream.value);
            e.mask.record(stream.value);
            gpu::build_gaussian(a, scratch, stream.value);
            gpu::build_gaussian(b, scratch, stream.value);
            gpu::build_gaussian(mask, scratch, stream.value);
            e.gaussian.record(stream.value);
            gpu::build_laplacian(a, lap_a, stream.value);
            gpu::build_laplacian(b, lap_b, stream.value);
            e.laplacian.record(stream.value);
            gpu::mix_bands(lap_a, lap_b, mask, mixed, stream.value);
            e.mixed.record(stream.value);
            gpu::reconstruct(mixed, a, stream.value);
            e.reconstructed.record(stream.value);
        }
        gpu::extend_support(a.levels.front(), coverage.data, distance, seed, status, stream.value);
        e.extended.record(stream.value);
    }
    final_begin.record(stream.value);
    gpu::clear_uncovered(a.levels.front(), coverage.data, stream.value);
    gpu::unpack_interleaved(a.levels.front(), staging.data, stream.value);
    gpu::check(cudaMemcpyAsync(result.pixels.data(), staging.data, result.pixels.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream.value), "download final panorama");
    gpu::check(cudaMemcpyAsync(&host_status, status, sizeof(int), cudaMemcpyDeviceToHost, stream.value),
               "download final status");
    final_done.record(stream.value);
    const auto wait_start = Clock::now();
    gpu::check(cudaStreamSynchronize(stream.value), "finish resident panorama");
    blending.wait_ms = elapsed(wait_start);
    completion.pending = false;
    if (host_status & 1) throw std::invalid_argument("cannot extend an image with no source support");
    if (host_status & 2) throw std::runtime_error("Registered images have no overlapping support");

    // Event intervals partition device execution. A final download is charged
    // to blending; warp downloads and blend uploads are zero in this mode.
    for (std::size_t step = 0; step < events.size(); ++step) {
        const auto &e = *events[step];
        warp.upload_ms += gpu::milliseconds(e.begin, e.uploaded);
        warp.kernel_ms += gpu::milliseconds(e.uploaded, e.warped);
        if (step == 0) cpu.masks_ms += gpu::milliseconds(e.warped, e.extended);
        else {
            cpu.masks_ms += gpu::milliseconds(e.warped, e.mask) +
                            gpu::milliseconds(e.reconstructed, e.extended);
            blending.gaussian_ms += gpu::milliseconds(e.mask, e.gaussian);
            blending.laplacian_ms += gpu::milliseconds(e.gaussian, e.laplacian);
            blending.mix_ms += gpu::milliseconds(e.laplacian, e.mixed);
            blending.reconstruct_ms += gpu::milliseconds(e.mixed, e.reconstructed);
        }
    }
    warp.total_ms = warp.upload_ms + warp.kernel_ms;
    cpu.warp_ms = warp.total_ms;
    blending.download_ms = gpu::milliseconds(final_begin, final_done);
    blending.total_ms = blending.allocation_ms + blending.gaussian_ms + blending.laplacian_ms +
                        blending.mix_ms + blending.reconstruct_ms + blending.download_ms;
    return result;
}
} // namespace stitch
