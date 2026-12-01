#include "stitch/warp.hpp"
#include "stitch/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace stitch {
namespace {

void validate_image(const Image &image, int threads = 1) {
    if (image.width <= 0 || image.height <= 0 || image.channels <= 0)
        throw std::invalid_argument("warp requires a nonempty image");
    const auto w = static_cast<std::size_t>(image.width),
               h = static_cast<std::size_t>(image.height);
    const auto c = static_cast<std::size_t>(image.channels), maximum = image.pixels.max_size();
    if (w > maximum / h || w * h > maximum / c || image.pixels.size() != w * h * c)
        throw std::invalid_argument("invalid warp image storage");
    validate_finite_samples(image.pixels, threads);
}

Matrix3 validate_transform(const Matrix3 &matrix, int width, int height) {
    double largest = 0;
    for (double value : matrix) {
        if (!std::isfinite(value))
            throw std::invalid_argument("nonfinite projective transform");
        largest = std::max(largest, std::abs(value));
    }
    if (largest == 0)
        throw std::invalid_argument("zero projective transform");
    // Validate invertibility through the shared homography implementation.
    (void)inverse_homography(matrix);
    Matrix3 normalized = matrix;
    for (double &value : normalized)
        value /= largest;
    double low = std::numeric_limits<double>::infinity(), high = -low;
    const Point2 corners[] = {{0, 0},
                              {double(width - 1), 0},
                              {double(width - 1), double(height - 1)},
                              {0, double(height - 1)}};
    for (const auto p : corners) {
        const double denominator = normalized[6] * p.x + normalized[7] * p.y + normalized[8];
        low = std::min(low, denominator);
        high = std::max(high, denominator);
    }
    // The homogeneous denominator is affine over the source rectangle, so its
    // extrema occur at corners. A sign crossing implies unbounded projection.
    if (low <= 1e-12 && high >= -1e-12)
        throw std::invalid_argument("projective horizon crosses or touches source support");
    return normalized;
}

} // namespace

CanvasBounds canvas_bounds(const std::vector<Image> &images, const std::vector<Matrix3> &transforms,
                           std::size_t max_pixels) {
    std::vector<std::pair<int, int>> dimensions;
    dimensions.reserve(images.size());
    for (const auto &image : images) {
        validate_image(image);
        dimensions.emplace_back(image.width, image.height);
    }
    return canvas_bounds(dimensions, transforms, max_pixels);
}

CanvasBounds canvas_bounds(const std::vector<std::pair<int, int>> &dimensions,
                           const std::vector<Matrix3> &transforms, std::size_t max_pixels) {
    if (dimensions.empty() || dimensions.size() != transforms.size() || max_pixels == 0)
        throw std::invalid_argument(
            "canvas bounds require matching nonempty image and transform lists");
    double min_x = std::numeric_limits<double>::infinity(), min_y = min_x;
    double max_x = -min_x, max_y = -min_x;
    for (std::size_t i = 0; i < dimensions.size(); ++i) {
        const auto [width, height] = dimensions[i];
        if (width <= 0 || height <= 0)
            throw std::invalid_argument("canvas source dimensions must be positive");
        const auto transform = validate_transform(transforms[i], width, height);
        const Point2 corners[] = {{0, 0},
                                  {double(width - 1), 0},
                                  {double(width - 1), double(height - 1)},
                                  {0, double(height - 1)}};
        for (const auto corner : corners) {
            const auto p = project_point(transform, corner);
            if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
                std::max(std::abs(p.x), std::abs(p.y)) > 1e9)
                throw std::invalid_argument("projected image coordinates exceed supported range");
            min_x = std::min(min_x, p.x);
            min_y = std::min(min_y, p.y);
            max_x = std::max(max_x, p.x);
            max_y = std::max(max_y, p.y);
        }
    }
    // Homographies fitted from exact integer translations can differ by a few
    // ulps. Avoid adding an otherwise empty row/column for that numerical noise.
    const auto snap = [](double value) {
        const double integer = std::round(value);
        return std::abs(value - integer) < 1e-7 ? integer : value;
    };
    const double origin_x = std::floor(snap(min_x)), origin_y = std::floor(snap(min_y));
    const double width = std::ceil(snap(max_x)) - origin_x + 1,
                 height = std::ceil(snap(max_y)) - origin_y + 1;
    if (width < 1 || height < 1 || width > std::numeric_limits<int>::max() ||
        height > std::numeric_limits<int>::max())
        throw std::invalid_argument("canvas dimensions overflow");
    const auto w = static_cast<std::size_t>(width), h = static_cast<std::size_t>(height);
    if (w > max_pixels / h)
        throw std::invalid_argument("canvas exceeds configured pixel limit");
    return {static_cast<int>(w), static_cast<int>(h), origin_x, origin_y};
}

Matrix3 prepare_inverse_warp(const Image &source, const Matrix3 &transform,
                             const CanvasBounds &canvas, int threads) {
    validate_image(source, threads);
    (void)validate_transform(transform, source.width, source.height);
    if (canvas.width <= 0 || canvas.height <= 0 || !std::isfinite(canvas.origin_x) ||
        !std::isfinite(canvas.origin_y))
        throw std::invalid_argument("invalid warp canvas");
    return inverse_homography(transform);
}

WarpedLayer warp_layer(const Image &source, const Matrix3 &transform, const CanvasBounds &canvas,
                       int threads) {
    const auto inverse = prepare_inverse_warp(source, transform, canvas, threads);
    if (threads < 1)
        throw std::invalid_argument("warp threads must be positive");
    // Every destination pixel pulls one interpolated sample from the source.
    // Workers own disjoint output rows and read immutable source/transform data.
    WarpedLayer layer{Image(canvas.width, canvas.height, source.channels),
                      Image(canvas.width, canvas.height, 1), Image(canvas.width, canvas.height, 1)};
    parallel_image_rows(
        canvas.height, std::size_t(canvas.width) * source.channels, threads,
        [&](int begin, int end) {
            for (int y = begin; y < end; ++y)
                for (int x = 0; x < canvas.width; ++x) {
                    const double world_x = x + canvas.origin_x, world_y = y + canvas.origin_y;
                    const double denominator =
                        inverse[6] * world_x + inverse[7] * world_y + inverse[8];
                    double source_x = 0, source_y = 0;
                    bool valid_coordinates =
                        std::isfinite(denominator) && std::abs(denominator) > 1e-14;
                    if (valid_coordinates) {
                        source_x = (inverse[0] * world_x + inverse[1] * world_y + inverse[2]) /
                                   denominator;
                        source_y = (inverse[3] * world_x + inverse[4] * world_y + inverse[5]) /
                                   denominator;
                        valid_coordinates = std::isfinite(source_x) && std::isfinite(source_y);
                    }
                    constexpr double tolerance = 1e-7;
                    const bool valid = valid_coordinates && source_x >= -tolerance &&
                                       source_y >= -tolerance &&
                                       source_x <= source.width - 1 + tolerance &&
                                       source_y <= source.height - 1 + tolerance;
                    layer.coverage(x, y) = valid ? 1.0f : 0.0f;
                    if (!valid_coordinates)
                        source_x = source_y = 0;
                    source_x = std::clamp(source_x, 0.0, double(source.width - 1));
                    source_y = std::clamp(source_y, 0.0, double(source.height - 1));
                    if (valid)
                        layer.weight(x, y) = static_cast<float>(
                            std::min({source_x + 1, source_y + 1, source.width - source_x,
                                      source.height - source_y}));
                    const int left = static_cast<int>(std::floor(source_x)),
                              top = static_cast<int>(std::floor(source_y));
                    const int right = std::min(left + 1, source.width - 1),
                              bottom = std::min(top + 1, source.height - 1);
                    const float fraction_x = static_cast<float>(source_x - left),
                                fraction_y = static_cast<float>(source_y - top);
                    for (int c = 0; c < source.channels; ++c) {
                        const float upper_value = source(left, top, c) * (1 - fraction_x) +
                                                  source(right, top, c) * fraction_x;
                        const float lower_value = source(left, bottom, c) * (1 - fraction_x) +
                                                  source(right, bottom, c) * fraction_x;
                        layer.image(x, y, c) =
                            upper_value * (1 - fraction_y) + lower_value * fraction_y;
                    }
                }
        });
    return layer;
}

void extend_into_uncovered(Image &image, const Image &coverage, int threads) {
    validate_image(image, threads);
    validate_image(coverage, threads);
    if (coverage.width != image.width || coverage.height != image.height || coverage.channels != 1)
        throw std::invalid_argument("extension coverage must match image dimensions");
    const std::size_t count = coverage.pixels.size();
    if (count > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("extension support exceeds queue index range");
    std::vector<std::size_t> row_counts(coverage.height);
    parallel_image_rows(
        coverage.height, std::size_t(coverage.width), threads, [&](int first, int last) {
            for (int y = first; y < last; ++y)
                for (int x = 0; x < coverage.width; ++x) {
                    const float value = coverage(x, y);
                    if (value != 0 && value != 1)
                        throw std::invalid_argument("extension coverage must be binary");
                    row_counts[y] += value == 1;
                }
        });
    std::size_t valid_count = 0;
    for (auto value : row_counts)
        valid_count += value;
    if (valid_count == 0)
        throw std::invalid_argument("cannot extend an image with no source support");
    if (valid_count == count)
        return;
    std::vector<std::uint8_t> visited(count);
    std::vector<std::uint32_t> queue;
    const auto collect_row = [&](int y, std::vector<std::uint32_t> &boundary) {
        for (int x = 0; x < image.width; ++x) {
            const auto index = std::size_t(y) * image.width + x;
            if (coverage.pixels[index] == 0)
                continue;
            visited[index] = 1;
            if ((x > 0 && coverage(x - 1, y) == 0) ||
                (x + 1 < image.width && coverage(x + 1, y) == 0) ||
                (y > 0 && coverage(x, y - 1) == 0) ||
                (y + 1 < image.height && coverage(x, y + 1) == 0))
                boundary.push_back(static_cast<std::uint32_t>(index));
        }
    };
    if (threads == 1) {
        // Avoid per-row queue allocations on the serial reference path.
        for (int y = 0; y < image.height; ++y)
            collect_row(y, queue);
        queue.reserve(queue.size() + count - valid_count);
    } else {
        // Preserve the original row-major seed order despite parallel collection.
        std::vector<std::vector<std::uint32_t>> boundary_rows(image.height);
        parallel_image_rows(image.height, std::size_t(image.width), threads,
                            [&](int first, int last) {
                                for (int y = first; y < last; ++y)
                                    collect_row(y, boundary_rows[y]);
                            });
        std::size_t boundary_count = 0;
        for (const auto &row : boundary_rows)
            boundary_count += row.size();
        // Every missing pixel is queued exactly once: reserve the final size now,
        // avoiding repeated growth and copies of a potentially huge BFS queue.
        queue.reserve(boundary_count + count - valid_count);
        for (const auto &row : boundary_rows)
            queue.insert(queue.end(), row.begin(), row.end());
    }
    for (std::size_t next = 0; next < queue.size(); ++next) {
        const auto index = queue[next];
        const int x = static_cast<int>(index % image.width),
                  y = static_cast<int>(index / image.width);
        const auto fill = [&](std::size_t target) {
            if (visited[target])
                return;
            visited[target] = 1;
            for (int c = 0; c < image.channels; ++c)
                image.pixels[target * image.channels + c] =
                    image.pixels[static_cast<std::size_t>(index) * image.channels + c];
            queue.push_back(static_cast<std::uint32_t>(target));
        };
        if (x > 0)
            fill(index - 1);
        if (x + 1 < image.width)
            fill(index + 1);
        if (y > 0)
            fill(index - image.width);
        if (y + 1 < image.height)
            fill(index + image.width);
    }
}

} // namespace stitch
