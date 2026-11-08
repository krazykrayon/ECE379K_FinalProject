#include "stitch/warp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace stitch {
namespace {

void validate_image(const Image& image) {
    if (image.width <= 0 || image.height <= 0 || image.channels <= 0)
        throw std::invalid_argument("warp requires a nonempty image");
    const auto w = static_cast<std::size_t>(image.width), h = static_cast<std::size_t>(image.height);
    const auto c = static_cast<std::size_t>(image.channels), maximum = image.pixels.max_size();
    if (w > maximum / h || w*h > maximum / c || image.pixels.size() != w*h*c)
        throw std::invalid_argument("invalid warp image storage");
    for (float value : image.pixels)
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite warp image sample");
}

Matrix3 validate_transform(const Matrix3& matrix, int width, int height) {
    double largest = 0;
    for (double value : matrix) {
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite projective transform");
        largest = std::max(largest, std::abs(value));
    }
    if (largest == 0) throw std::invalid_argument("zero projective transform");
    // Validate invertibility through the shared homography implementation.
    (void)inverse_homography(matrix);
    Matrix3 normalized = matrix;
    for (double& value : normalized) value /= largest;
    double low = std::numeric_limits<double>::infinity(), high = -low;
    const Point2 corners[] = {{0,0}, {double(width-1),0},
        {double(width-1),double(height-1)}, {0,double(height-1)}};
    for (const auto p : corners) {
        const double denominator = normalized[6]*p.x + normalized[7]*p.y + normalized[8];
        low = std::min(low, denominator); high = std::max(high, denominator);
    }
    // The homogeneous denominator is affine over the source rectangle, so its
    // extrema occur at corners. A sign crossing implies unbounded projection.
    if (low <= 1e-12 && high >= -1e-12)
        throw std::invalid_argument("projective horizon crosses or touches source support");
    return normalized;
}

template<class Function>
void parallel_rows(int rows, int width, int channels, int threads, const Function& function) {
    if (threads < 1) throw std::invalid_argument("warp threads must be positive");
    const auto count = static_cast<std::size_t>(rows) * width * channels;
    const auto useful = std::max<std::size_t>(1, count/32768);
    const int workers = static_cast<int>(std::min<std::size_t>(std::min(rows, threads), useful));
    if (workers == 1) { function(0, rows); return; }
    std::vector<std::jthread> pool;
    pool.reserve(workers-1);
    for (int worker=1; worker<workers; ++worker) {
        const int begin = static_cast<int>(static_cast<long long>(rows)*worker/workers);
        const int end = static_cast<int>(static_cast<long long>(rows)*(worker+1)/workers);
        pool.emplace_back([&,begin,end] { function(begin,end); });
    }
    function(0,rows/workers);
}

} // namespace

CanvasBounds canvas_bounds(const std::vector<Image>& images,
                           const std::vector<Matrix3>& transforms,
                           std::size_t max_pixels) {
    std::vector<std::pair<int,int>> dimensions;
    dimensions.reserve(images.size());
    for (const auto& image : images) {
        validate_image(image);
        dimensions.emplace_back(image.width,image.height);
    }
    return canvas_bounds(dimensions,transforms,max_pixels);
}

CanvasBounds canvas_bounds(const std::vector<std::pair<int,int>>& dimensions,
                           const std::vector<Matrix3>& transforms,
                           std::size_t max_pixels) {
    if (dimensions.empty() || dimensions.size() != transforms.size() || max_pixels == 0)
        throw std::invalid_argument("canvas bounds require matching nonempty image and transform lists");
    double min_x = std::numeric_limits<double>::infinity(), min_y = min_x;
    double max_x = -min_x, max_y = -min_x;
    for (std::size_t i=0; i<dimensions.size(); ++i) {
        const auto [width,height] = dimensions[i];
        if (width <= 0 || height <= 0) throw std::invalid_argument("canvas source dimensions must be positive");
        const auto transform = validate_transform(transforms[i], width, height);
        const Point2 corners[] = {{0,0}, {double(width-1),0},
            {double(width-1),double(height-1)}, {0,double(height-1)}};
        for (const auto corner : corners) {
            const auto p = project_point(transform, corner);
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || std::max(std::abs(p.x),std::abs(p.y)) > 1e9)
                throw std::invalid_argument("projected image coordinates exceed supported range");
            min_x = std::min(min_x,p.x); min_y = std::min(min_y,p.y);
            max_x = std::max(max_x,p.x); max_y = std::max(max_y,p.y);
        }
    }
    // Homographies fitted from exact integer translations can differ by a few
    // ulps. Avoid adding an otherwise empty row/column for that numerical noise.
    const auto snap = [](double value) {
        const double integer=std::round(value);
        return std::abs(value-integer)<1e-7?integer:value;
    };
    const double origin_x = std::floor(snap(min_x)), origin_y = std::floor(snap(min_y));
    const double width = std::ceil(snap(max_x))-origin_x+1, height = std::ceil(snap(max_y))-origin_y+1;
    if (width < 1 || height < 1 || width > std::numeric_limits<int>::max() || height > std::numeric_limits<int>::max())
        throw std::invalid_argument("canvas dimensions overflow");
    const auto w = static_cast<std::size_t>(width), h = static_cast<std::size_t>(height);
    if (w > max_pixels/h) throw std::invalid_argument("canvas exceeds configured pixel limit");
    return {static_cast<int>(w),static_cast<int>(h),origin_x,origin_y};
}

WarpedLayer warp_layer(const Image& source, const Matrix3& transform,
                       const CanvasBounds& canvas, int threads) {
    validate_image(source);
    (void)validate_transform(transform,source.width,source.height);
    if (canvas.width <= 0 || canvas.height <= 0 || !std::isfinite(canvas.origin_x) || !std::isfinite(canvas.origin_y))
        throw std::invalid_argument("invalid warp canvas");
    if (threads < 1) throw std::invalid_argument("warp threads must be positive");
    const auto inverse = inverse_homography(transform);
    WarpedLayer layer{Image(canvas.width,canvas.height,source.channels),
        Image(canvas.width,canvas.height,1), Image(canvas.width,canvas.height,1)};
    parallel_rows(canvas.height,canvas.width,source.channels,threads,[&](int begin,int end) {
        for (int y=begin; y<end; ++y) for (int x=0; x<canvas.width; ++x) {
            const double wx=x+canvas.origin_x, wy=y+canvas.origin_y;
            const double denominator=inverse[6]*wx+inverse[7]*wy+inverse[8];
            double u=0,v=0;
            bool finite = std::isfinite(denominator) && std::abs(denominator)>1e-14;
            if (finite) {
                u=(inverse[0]*wx+inverse[1]*wy+inverse[2])/denominator;
                v=(inverse[3]*wx+inverse[4]*wy+inverse[5])/denominator;
                finite=std::isfinite(u)&&std::isfinite(v);
            }
            constexpr double tolerance=1e-7;
            const bool valid=finite&&u>=-tolerance&&v>=-tolerance&&u<=source.width-1+tolerance&&v<=source.height-1+tolerance;
            layer.coverage(x,y)=valid?1.0f:0.0f;
            if (!finite) u=v=0;
            u=std::clamp(u,0.0,double(source.width-1));
            v=std::clamp(v,0.0,double(source.height-1));
            if (valid) layer.weight(x,y)=static_cast<float>(std::min({u+1,v+1,source.width-u,source.height-v}));
            const int x0=static_cast<int>(std::floor(u)), y0=static_cast<int>(std::floor(v));
            const int x1=std::min(x0+1,source.width-1), y1=std::min(y0+1,source.height-1);
            const float fx=static_cast<float>(u-x0), fy=static_cast<float>(v-y0);
            for (int c=0; c<source.channels; ++c) {
                const float top=source(x0,y0,c)*(1-fx)+source(x1,y0,c)*fx;
                const float bottom=source(x0,y1,c)*(1-fx)+source(x1,y1,c)*fx;
                layer.image(x,y,c)=top*(1-fy)+bottom*fy;
            }
        }
    });
    return layer;
}

void extend_into_uncovered(Image& image, const Image& coverage) {
    validate_image(image); validate_image(coverage);
    if (coverage.width!=image.width || coverage.height!=image.height || coverage.channels!=1)
        throw std::invalid_argument("extension coverage must match image dimensions");
    const std::size_t count=coverage.pixels.size();
    if (count>std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("extension support exceeds queue index range");
    std::size_t valid_count=0;
    for (float value : coverage.pixels) {
        if (value!=0 && value!=1) throw std::invalid_argument("extension coverage must be binary");
        valid_count+=value==1;
    }
    if (valid_count==0) throw std::invalid_argument("cannot extend an image with no source support");
    if (valid_count==count) return;
    std::vector<std::uint8_t> visited(count);
    std::vector<std::uint32_t> queue;
    // Initially only the valid pixels touching missing support are needed.
    for (int y=0; y<image.height; ++y) for (int x=0; x<image.width; ++x) {
        const auto index=static_cast<std::size_t>(y)*image.width+x;
        if (coverage.pixels[index]==0) continue;
        visited[index]=1;
        if ((x>0&&coverage(x-1,y)==0)||(x+1<image.width&&coverage(x+1,y)==0)||
            (y>0&&coverage(x,y-1)==0)||(y+1<image.height&&coverage(x,y+1)==0))
            queue.push_back(static_cast<std::uint32_t>(index));
    }
    for (std::size_t next=0; next<queue.size(); ++next) {
        const auto index=queue[next];
        const int x=static_cast<int>(index%image.width),y=static_cast<int>(index/image.width);
        const auto fill=[&](std::size_t target) {
            if (visited[target]) return;
            visited[target]=1;
            for (int c=0; c<image.channels; ++c)
                image.pixels[target*image.channels+c]=image.pixels[static_cast<std::size_t>(index)*image.channels+c];
            queue.push_back(static_cast<std::uint32_t>(target));
        };
        if (x>0) fill(index-1);
        if (x+1<image.width) fill(index+1);
        if (y>0) fill(index-image.width);
        if (y+1<image.height) fill(index+image.width);
    }
}

} // namespace stitch
