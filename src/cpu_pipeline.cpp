#include "stitch/features.hpp"
#include "stitch/parallel.hpp"
#include "stitch/pipeline.hpp"
#include "stitch/warp.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace stitch {
namespace {
using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void validate_request(const std::vector<Image> &images, const StitchOptions &options) {
    if (images.size() < 2 || images.size() > 32)
        throw std::invalid_argument("Use between 2 and 32 overlapping images");
    if (options.threads < 1 || options.threads > 256 || options.levels < 1 || options.levels > 32 ||
        options.max_features < 16 || options.max_features > 5000 ||
        !(options.match_ratio > 0 && options.match_ratio < 1) || !(options.ransac_threshold > 0) ||
        !std::isfinite(options.ransac_threshold) || options.min_inliers < 4 ||
        options.max_canvas_pixels == 0)
        throw std::invalid_argument("Invalid stitching options");
    for (const auto &image : images) {
        if (image.width < 2 || image.height < 2 || image.channels != 3 ||
            static_cast<std::size_t>(image.width) > image.pixels.max_size() / image.height / 3 ||
            image.pixels.size() != static_cast<std::size_t>(image.width) * image.height * 3)
            throw std::invalid_argument("Stitching requires valid RGB images at least 2x2");
        validate_finite_samples(image.pixels, options.threads);
    }
}

std::vector<std::vector<Feature>> detect_all_features(const std::vector<Image> &images,
                                                      const StitchOptions &options) {
    const std::size_t count = images.size();
    std::vector<std::vector<Feature>> features(count);
    const std::size_t outer =
        std::min<std::size_t>(count, static_cast<std::size_t>(options.threads));
    if (outer <= 1) {
        for (std::size_t i = 0; i < count; ++i)
            features[i] = detect_features(images[i], options.max_features, options.threads);
        return features;
    }
    const int base_inner = options.threads / static_cast<int>(outer);
    const int extra_inner = options.threads % static_cast<int>(outer);
    std::atomic<std::size_t> next{0};
    std::vector<std::exception_ptr> failures(outer);
    auto run_worker = [&](std::size_t worker) {
        const int inner_threads = base_inner + (static_cast<int>(worker) < extra_inner ? 1 : 0);
        try {
            for (;;) {
                const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count)
                    break;
                features[i] = detect_features(images[i], options.max_features, inner_threads);
            }
        } catch (...) {
            failures[worker] = std::current_exception();
        }
    };
    {
        std::vector<std::jthread> workers;
        workers.reserve(outer - 1);
        for (std::size_t w = 1; w < outer; ++w)
            workers.emplace_back([&, w] { run_worker(w); });
        run_worker(0);
    }
    for (const auto &failure : failures)
        if (failure)
            std::rethrow_exception(failure);
    return features;
}

struct MatchedPair {
    std::size_t a;
    std::size_t b;
    std::vector<FeatureMatch> matches;
};

std::vector<MatchedPair> match_image_pairs(const std::vector<std::vector<Feature>> &features,
                                           const StitchOptions &options) {
    std::vector<std::pair<std::size_t, std::size_t>> work;
    for (std::size_t a = 0; a < features.size(); ++a)
        for (std::size_t b = a + 1; b < features.size(); ++b)
            work.emplace_back(a, b);
    std::vector<MatchedPair> pairs(work.size());
    const std::size_t outer =
        std::min<std::size_t>(work.size(), static_cast<std::size_t>(options.threads));
    if (outer <= 1) {
        for (std::size_t idx = 0; idx < work.size(); ++idx) {
            const auto [a, b] = work[idx];
            pairs[idx] = {
                a, b,
                match_features(features[a], features[b], options.match_ratio, options.threads)};
        }
        return pairs;
    }
    const int base_inner = options.threads / static_cast<int>(outer);
    const int extra_inner = options.threads % static_cast<int>(outer);
    std::atomic<std::size_t> next{0};
    std::vector<std::exception_ptr> failures(outer);
    auto run_worker = [&](std::size_t worker) {
        const int inner_threads = base_inner + (static_cast<int>(worker) < extra_inner ? 1 : 0);
        try {
            for (;;) {
                const std::size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= work.size())
                    break;
                const auto [a, b] = work[idx];
                pairs[idx] = {
                    a, b,
                    match_features(features[a], features[b], options.match_ratio, inner_threads)};
            }
        } catch (...) {
            failures[worker] = std::current_exception();
        }
    };
    {
        std::vector<std::jthread> workers;
        workers.reserve(outer - 1);
        for (std::size_t w = 1; w < outer; ++w)
            workers.emplace_back([&, w] { run_worker(w); });
        run_worker(0);
    }
    for (const auto &failure : failures)
        if (failure)
            std::rethrow_exception(failure);
    return pairs;
}

std::vector<PairAlignment> estimate_pair_homographies(const std::vector<Image> &images,
                                                      const std::vector<MatchedPair> &matches,
                                                      const StitchOptions &options) {
    std::vector<PairAlignment> alignments;
    for (const auto &pair : matches) {
        PairAlignment alignment;
        alignment.a = pair.a;
        alignment.b = pair.b;
        alignment.matches = pair.matches.size();
        if (pair.matches.size() >= static_cast<std::size_t>(options.min_inliers)) {
            try {
                const auto fit = estimate_homography(pair.matches, options.ransac_threshold);
                alignment.fit = stabilize_registration(pair.matches, fit, options.ransac_threshold);
                const double inlier_fraction =
                    double(alignment.fit.inliers.size()) / pair.matches.size();
                alignment.accepted =
                    alignment.fit.inliers.size() >= static_cast<std::size_t>(options.min_inliers) &&
                    inlier_fraction >= 0.2;
                const std::vector<std::pair<int, int>> sizes{
                    {images[pair.a].width, images[pair.a].height},
                    {images[pair.b].width, images[pair.b].height}};
                if (alignment.accepted)
                    canvas_bounds(sizes, {identity_homography(), alignment.fit.matrix},
                                  options.max_canvas_pixels);
            } catch (const std::invalid_argument &) {
                alignment.accepted = false;
            } catch (const std::runtime_error &) {
                alignment.accepted = false;
            }
        }
        alignments.push_back(std::move(alignment));
    }
    return alignments;
}

Registration connect_overlap_graph(const std::vector<std::vector<Feature>> &features,
                                   std::vector<PairAlignment> pairs) {
    Registration registration;
    registration.pairs = std::move(pairs);
    for (const auto &image_features : features)
        registration.feature_counts.push_back(image_features.size());
    registration.image_to_anchor.assign(features.size(), identity_homography());
    std::vector<bool> connected(features.size(), false);
    connected[0] = true;
    registration.order.push_back(0);

    // Prim's maximum spanning tree connects through the strongest accepted edge.
    while (registration.order.size() < features.size()) {
        const PairAlignment *best = nullptr;
        for (const auto &pair : registration.pairs) {
            if (!pair.accepted || connected[pair.a] == connected[pair.b])
                continue;
            if (!best || pair.fit.inliers.size() > best->fit.inliers.size() ||
                (pair.fit.inliers.size() == best->fit.inliers.size() &&
                 pair.fit.rmse < best->fit.rmse))
                best = &pair;
        }
        if (!best) {
            std::ostringstream message;
            message << "Disconnected overlap graph. Unregistered image indices";
            for (std::size_t i = 0; i < features.size(); ++i)
                if (!connected[i])
                    message << ' ' << i;
            throw std::runtime_error(message.str());
        }
        std::size_t next;
        if (connected[best->a]) {
            next = best->b;
            registration.image_to_anchor[next] =
                multiply_homographies(registration.image_to_anchor[best->a], best->fit.matrix);
        } else {
            next = best->a;
            registration.image_to_anchor[next] = multiply_homographies(
                registration.image_to_anchor[best->b], inverse_homography(best->fit.matrix));
        }
        connected[next] = true;
        registration.order.push_back(next);
    }
    return registration;
}

Image prepare_blend_mask(WarpedLayer &composite, WarpedLayer &layer, int threads) {
    Image mask(composite.image.width, composite.image.height, 1);
    std::vector<std::size_t> overlaps(mask.height);
    parallel_image_rows(
        mask.height, std::size_t(mask.width) * 3, threads, [&](int first, int last) {
            for (int y = first; y < last; ++y) {
                for (std::size_t pixel = std::size_t(y) * mask.width;
                     pixel < std::size_t(y + 1) * mask.width; ++pixel) {
                    const bool have_a = composite.coverage.pixels[pixel] != 0;
                    const bool have_b = layer.coverage.pixels[pixel] != 0;
                    if (have_a && have_b) {
                        ++overlaps[y];
                        mask.pixels[pixel] =
                            composite.weight.pixels[pixel] /
                            (composite.weight.pixels[pixel] + layer.weight.pixels[pixel]);
                    } else {
                        mask.pixels[pixel] = have_a ? 1.0f : 0.0f;
                        for (int channel = 0; channel < 3; ++channel) {
                            const auto sample = pixel * 3 + channel;
                            if (have_a)
                                layer.image.pixels[sample] = composite.image.pixels[sample];
                            if (have_b)
                                composite.image.pixels[sample] = layer.image.pixels[sample];
                        }
                    }
                    composite.coverage.pixels[pixel] = have_a || have_b ? 1.0f : 0.0f;
                    composite.weight.pixels[pixel] += layer.weight.pixels[pixel];
                }
            }
        });
    std::size_t overlap = 0;
    for (auto count : overlaps)
        overlap += count;
    if (overlap == 0)
        throw std::runtime_error("Registered images have no overlapping support");
    return mask;
}

void add_timings(BlendTimings &total, const BlendTimings &current) {
    total.total_ms += current.total_ms;
    total.pack_ms += current.pack_ms;
    total.allocation_ms += current.allocation_ms;
    total.upload_ms += current.upload_ms;
    total.gaussian_ms += current.gaussian_ms;
    total.laplacian_ms += current.laplacian_ms;
    total.mix_ms += current.mix_ms;
    total.reconstruct_ms += current.reconstruct_ms;
    total.download_ms += current.download_ms;
    total.wait_ms += current.wait_ms;
}

WarpedLayer warp_selected(const Image &image, const Matrix3 &transform, const CanvasBounds &bounds,
                          const StitchOptions &options, WarpTimings &total) {
    if (options.backend == Backend::cpu)
        return warp_layer(image, transform, bounds, options.threads);
    WarpTimings current;
    auto result = warp_layer_cuda(image, transform, bounds, &current, options.threads);
    total.total_ms += current.total_ms;
    total.upload_ms += current.upload_ms;
    total.kernel_ms += current.kernel_ms;
    total.download_ms += current.download_ms;
    return result;
}

Image warp_and_blend(const std::vector<Image> &images, const Registration &registration,
                     const StitchOptions &options, CpuTimings &cpu, BlendTimings &blending,
                     WarpTimings &gpu_warp) {
    if (options.backend == Backend::cuda && options.cuda_resident)
        return warp_and_blend_cuda(images, registration, options, cpu, blending, gpu_warp);
    std::vector<std::pair<int, int>> dimensions;
    for (const auto &image : images)
        dimensions.emplace_back(image.width, image.height);
    const auto bounds =
        canvas_bounds(dimensions, registration.image_to_anchor, options.max_canvas_pixels);
    const auto first = registration.order.front();
    auto start = Clock::now();
    auto composite = warp_selected(images[first], registration.image_to_anchor[first], bounds,
                                   options, gpu_warp);
    cpu.warp_ms += milliseconds(start);
    start = Clock::now();
    extend_into_uncovered(composite.image, composite.coverage, options.threads);
    cpu.masks_ms += milliseconds(start);

    for (std::size_t step = 1; step < registration.order.size(); ++step) {
        const auto index = registration.order[step];
        start = Clock::now();
        auto layer = warp_selected(images[index], registration.image_to_anchor[index], bounds,
                                   options, gpu_warp);
        cpu.warp_ms += milliseconds(start);
        start = Clock::now();
        const auto mask = prepare_blend_mask(composite, layer, options.threads);
        cpu.masks_ms += milliseconds(start);

        BlendTimings current;
        if (options.backend == Backend::cuda)
            composite.image = blend_cuda(composite.image, layer.image, mask, options.levels,
                                         &current, options.threads);
        else
            composite.image = blend_cpu(composite.image, layer.image, mask, options.levels,
                                        options.threads, &current);
        add_timings(blending, current);

        start = Clock::now();
        extend_into_uncovered(composite.image, composite.coverage, options.threads);
        cpu.masks_ms += milliseconds(start);
    }
    parallel_ranges(
        composite.coverage.pixels.size(), options.threads,
        [&](std::size_t first, std::size_t last) {
            for (auto pixel = first; pixel < last; ++pixel)
                if (composite.coverage.pixels[pixel] == 0)
                    for (int channel = 0; channel < 3; ++channel)
                        composite.image.pixels[pixel * 3 + channel] = 0;
        },
        image_grain);
    return std::move(composite.image);
}
} // namespace

Registration register_images(const std::vector<Image> &images, const StitchOptions &options,
                             CpuTimings *timings) {
    validate_request(images, options);
    CpuTimings measured;
    auto start = Clock::now();
    const auto features = detect_all_features(images, options);
    measured.features_ms = milliseconds(start);
    start = Clock::now();
    const auto matches = match_image_pairs(features, options);
    measured.matching_ms = milliseconds(start);
    start = Clock::now();
    const auto pairs = estimate_pair_homographies(images, matches, options);
    auto registration = connect_overlap_graph(features, pairs);
    measured.homography_ms = milliseconds(start);
    if (timings)
        *timings = measured;
    return registration;
}

StitchResult stitch_images(const std::vector<Image> &images, const StitchOptions &options) {
    if (options.backend == Backend::cuda && !cuda_available())
        throw std::runtime_error("CUDA backend is unavailable");
    StitchResult result;
    // Start CUDA before the pipeline timer so context creation is reported
    // separately instead of inflating the first timed GPU stage.
    if (options.backend == Backend::cuda)
        result.cuda_init_ms = cuda_initialize();
    const auto total_start = Clock::now();
    result.registration = register_images(images, options, &result.cpu);
    result.image = warp_and_blend(images, result.registration, options, result.cpu, result.blending,
                                  result.gpu_warp);
    result.total_ms = milliseconds(total_start);
    return result;
}

} // namespace stitch
