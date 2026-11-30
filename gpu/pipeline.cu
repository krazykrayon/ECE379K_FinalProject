#include "internal.cuh"

namespace stitch {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::vector<float> pack_planar(const Image &image) {
    const auto plane = static_cast<std::size_t>(image.width) * image.height;
    std::vector<float> planar(image.pixels.size());
    for (std::size_t pixel = 0; pixel < plane; ++pixel) {
        for (int channel = 0; channel < image.channels; ++channel) {
            planar[channel * plane + pixel] = image.pixels[pixel * image.channels + channel];
        }
    }
    return planar;
}

Image unpack_planar(const std::vector<float> &planar, int width, int height, int channels) {
    Image image(width, height, channels);
    const auto plane = static_cast<std::size_t>(width) * height;
    for (std::size_t pixel = 0; pixel < plane; ++pixel) {
        for (int channel = 0; channel < channels; ++channel) {
            image.pixels[pixel * channels + channel] = planar[channel * plane + pixel];
        }
    }
    return image;
}

void upload(const std::vector<float> &host, const gpu::DeviceLevel &device, cudaStream_t stream) {
    gpu::check(cudaMemcpyAsync(device.pixels, host.data(), host.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream),
               "upload planar image");
}

void download(const gpu::DeviceLevel &device, std::vector<float> &host, cudaStream_t stream) {
    gpu::check(cudaMemcpyAsync(host.data(), device.pixels, host.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream),
               "download planar image");
}

std::size_t scratch_samples(const Image &image) {
    return gpu::checked_samples(image.width / 2 + image.width % 2, image.height, image.channels);
}

void validate_blend(const Image &a, const Image &b, const Image &mask, int levels) {
    gpu::validate_image(a);
    gpu::validate_image(b);
    gpu::validate_image(mask);
    if (levels < 1)
        throw std::invalid_argument("Pyramid level count must be positive");
    if (a.width != b.width || a.height != b.height || a.channels != b.channels ||
        mask.width != a.width || mask.height != a.height || mask.channels != 1) {
        throw std::invalid_argument("Blend requires matching images and a one-channel mask");
    }
    for (float value : mask.pixels) {
        if (value < 0 || value > 1)
            throw std::invalid_argument("Mask values must lie in [0,1]");
    }
}

} // namespace

bool cuda_available() noexcept {
    int devices = 0;
    return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
}

Pyramid decompose_cuda(const Image &input, int levels) {
    gpu::validate_image(input);
    if (levels < 1)
        throw std::invalid_argument("Pyramid level count must be positive");
    const auto host_input = pack_planar(input);
    gpu::Stream stream;
    gpu::DevicePyramid gaussian(input.width, input.height, input.channels, levels);
    gpu::DevicePyramid laplacian(input.width, input.height, input.channels, levels);
    gpu::DeviceBuffer scratch(scratch_samples(input));

    // All host destinations exist before the completion guard is installed.
    std::vector<std::vector<float>> gaussian_host;
    std::vector<std::vector<float>> laplacian_host;
    for (const auto &level : gaussian.levels) {
        gaussian_host.emplace_back(level.samples());
        laplacian_host.emplace_back(level.samples());
    }
    gpu::CompletionGuard completion{stream.value};

    upload(host_input, gaussian.levels.front(), stream.value);
    gpu::build_gaussian(gaussian, scratch, stream.value);
    gpu::build_laplacian(gaussian, laplacian, stream.value);
    for (std::size_t index = 0; index < gaussian.levels.size(); ++index) {
        download(gaussian.levels[index], gaussian_host[index], stream.value);
        download(laplacian.levels[index], laplacian_host[index], stream.value);
    }
    gpu::check(cudaStreamSynchronize(stream.value), "finish pyramid decomposition");
    completion.pending = false;

    Pyramid result;
    for (std::size_t index = 0; index < gaussian.levels.size(); ++index) {
        const auto &level = gaussian.levels[index];
        result.gaussian.push_back(
            unpack_planar(gaussian_host[index], level.width, level.height, level.channels));
        result.laplacian.push_back(
            unpack_planar(laplacian_host[index], level.width, level.height, level.channels));
    }
    return result;
}

Image blend_cuda(const Image &a, const Image &b, const Image &mask, int levels,
                 BlendTimings *timings) {
    const auto total_start = Clock::now();
    if (timings)
        *timings = {};
    validate_blend(a, b, mask, levels);
    BlendTimings measured;
    Image result;

    {
        auto phase_start = Clock::now();
        const auto host_a = pack_planar(a);
        const auto host_b = pack_planar(b);
        const auto host_mask = pack_planar(mask);
        std::vector<float> host_output(a.pixels.size());
        measured.pack_ms = elapsed_ms(phase_start);

        // Stream, events and allocations are owned by this call. Destruction occurs
        // before total_ms is recorded, so allocation release is included in wall time.
        {
            phase_start = Clock::now();
            gpu::Stream stream;
            gpu::Event start, uploaded, gaussian_done, laplacian_done, mixed, reconstructed,
                downloaded;
            gpu::DevicePyramid gaussian_a(a.width, a.height, a.channels, levels);
            gpu::DevicePyramid gaussian_b(b.width, b.height, b.channels, levels);
            gpu::DevicePyramid gaussian_mask(mask.width, mask.height, 1, levels);
            gpu::DevicePyramid laplacian_a(a.width, a.height, a.channels, levels);
            gpu::DevicePyramid laplacian_b(b.width, b.height, b.channels, levels);
            gpu::DevicePyramid blended(a.width, a.height, a.channels, levels);
            gpu::DeviceBuffer scratch(scratch_samples(a));
            measured.allocation_ms = elapsed_ms(phase_start);
            gpu::CompletionGuard completion{stream.value};

            // 1. Upload the aligned images and mask once.
            start.record(stream.value);
            upload(host_a, gaussian_a.levels.front(), stream.value);
            upload(host_b, gaussian_b.levels.front(), stream.value);
            upload(host_mask, gaussian_mask.levels.front(), stream.value);
            uploaded.record(stream.value);

            // 2. Build Gaussian pyramids for both images and the blend mask.
            gpu::build_gaussian(gaussian_a, scratch, stream.value);
            gpu::build_gaussian(gaussian_b, scratch, stream.value);
            gpu::build_gaussian(gaussian_mask, scratch, stream.value);
            gaussian_done.record(stream.value);

            // 3. Extract signed Laplacian detail using the teammate's expansion rule.
            gpu::build_laplacian(gaussian_a, laplacian_a, stream.value);
            gpu::build_laplacian(gaussian_b, laplacian_b, stream.value);
            laplacian_done.record(stream.value);

            // 4. Mix each pair of detail bands using its Gaussian mask level.
            gpu::mix_bands(laplacian_a, laplacian_b, gaussian_mask, blended, stream.value);
            mixed.record(stream.value);

            // 5. Reuse A's Gaussian allocation after extracting its details.
            gpu::reconstruct(blended, gaussian_a, stream.value);
            reconstructed.record(stream.value);

            // 6. Download only the reconstructed full-resolution result.
            download(gaussian_a.levels.front(), host_output, stream.value);
            downloaded.record(stream.value);
            phase_start = Clock::now();
            gpu::check(cudaStreamSynchronize(stream.value), "finish multiband blending");
            measured.wait_ms = elapsed_ms(phase_start);
            completion.pending = false;

            measured.upload_ms = gpu::milliseconds(start, uploaded);
            measured.gaussian_ms = gpu::milliseconds(uploaded, gaussian_done);
            measured.laplacian_ms = gpu::milliseconds(gaussian_done, laplacian_done);
            measured.mix_ms = gpu::milliseconds(laplacian_done, mixed);
            measured.reconstruct_ms = gpu::milliseconds(mixed, reconstructed);
            measured.download_ms = gpu::milliseconds(reconstructed, downloaded);
        }

        phase_start = Clock::now();
        result = unpack_planar(host_output, a.width, a.height, a.channels);
        measured.pack_ms += elapsed_ms(phase_start);
    } // Release temporary host packs before the total wall timestamp.
    measured.total_ms = elapsed_ms(total_start);
    if (timings)
        *timings = measured;
    return result;
}

} // namespace stitch
