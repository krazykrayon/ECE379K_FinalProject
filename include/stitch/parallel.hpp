#pragma once

#include "stitch/thread_pool.hpp"
#include <cmath>
#include <vector>

namespace stitch {
inline constexpr std::size_t image_grain = 128 * 1024; // float samples, about 512 KiB

template <class F>
void parallel_ranges(std::size_t count, int threads, const F &work, std::size_t grain = 1) {
    detail::thread_pool().run(count, threads, work, grain);
}

template <class F> void parallel_rows(int rows, int threads, const F &work) {
    parallel_ranges(std::size_t(rows), threads, [&](std::size_t first, std::size_t last) {
        work(static_cast<int>(first), static_cast<int>(last));
    });
}

// Coarse pyramid levels stay serial; large image passes use contiguous row bands.
template <class F>
void parallel_image_rows(int rows, std::size_t samples_per_row, int threads, const F &work) {
    const auto grain =
        std::max<std::size_t>(1, (image_grain + samples_per_row - 1) / samples_per_row);
    parallel_ranges(
        std::size_t(rows), threads,
        [&](std::size_t first, std::size_t last) {
            work(static_cast<int>(first), static_cast<int>(last));
        },
        grain);
}

inline void validate_finite_samples(const std::vector<float> &samples, int threads) {
    parallel_ranges(
        samples.size(), threads,
        [&](std::size_t first, std::size_t last) {
            for (auto i = first; i < last; ++i)
                if (!std::isfinite(samples[i]))
                    throw std::invalid_argument("Image samples must be finite");
        },
        image_grain);
}
} // namespace stitch
