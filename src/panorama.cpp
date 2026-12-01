#include "stitch/panorama.hpp"
#include "stitch/alignment.hpp"
#include "stitch/blend.hpp"
#include "stitch/features.hpp"
#include "stitch/thread_pool.hpp"
#include "stitch/warp.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace stitch {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
void validate_options(const PanoramaOptions& o) {
    if (o.threads < 1 || o.threads > 256 || o.levels < 1 || o.levels > 32 || o.max_features < 16 ||
        o.registration_max_dimension < 32 || o.ransac_iterations < 1 || o.min_inliers < 4 ||
        !(o.ratio > 0 && o.ratio < 1) || !(o.reprojection_threshold > 0) ||
        !std::isfinite(o.reprojection_threshold) || !(o.min_inlier_fraction > 0 && o.min_inlier_fraction <= 1) ||
        o.max_canvas_pixels < 1) throw std::invalid_argument("Invalid panorama options");
}
void validate_images(const std::vector<Image>& images) {
    if (images.size() < 2 || images.size() > 32) throw std::invalid_argument("Panorama requires 2 to 32 images");
    for (const auto& im : images) {
        if (im.width < 2 || im.height < 2 || im.channels != 3 ||
            static_cast<std::size_t>(im.width) > im.pixels.max_size()/static_cast<std::size_t>(im.height) ||
            static_cast<std::size_t>(im.width)*im.height > im.pixels.max_size()/3 ||
            im.pixels.size() != static_cast<std::size_t>(im.width)*im.height*3)
            throw std::invalid_argument("Panorama requires valid RGB images at least 2x2");
        for (float value : im.pixels) if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite panorama input");
    }
}
std::vector<Feature> image_features(const Image& image, const PanoramaOptions& options) {
    const double scale = std::min(1.0, double(options.registration_max_dimension)/std::max(image.width,image.height));
    if (scale == 1) return detect_features(image, options.max_features, options.threads);
    const int w = std::max(2, static_cast<int>(std::lround(image.width*scale)));
    const int h = std::max(2, static_cast<int>(std::lround(image.height*scale)));
    const double sx = double(image.width)/w, sy = double(image.height)/h;
    Image small(w,h,3);
    // Area averaging prevents aliasing in the feature-only registration image.
    // Coordinates are pixel-center aligned and mapped back below.
    const int ds_grain = std::max(1, 16384 / std::max(1, w));
    parallel_for_range(h, options.threads, ds_grain, [&](int y_beg, int y_end) {
        for (int y=y_beg;y<y_end;++y) for (int x=0;x<w;++x) {
            const int x0=static_cast<int>(std::floor(x*sx)), x1=std::min(image.width,static_cast<int>(std::ceil((x+1)*sx)));
            const int y0=static_cast<int>(std::floor(y*sy)), y1=std::min(image.height,static_cast<int>(std::ceil((y+1)*sy)));
            for(int c=0;c<3;++c) {
                double sum=0, mass=0;
                for(int yy=y0;yy<y1;++yy) for(int xx=x0;xx<x1;++xx) {
                    const double weight=(std::min((x+1)*sx,double(xx+1))-std::max(x*sx,double(xx))) *
                                        (std::min((y+1)*sy,double(yy+1))-std::max(y*sy,double(yy)));
                    sum+=weight*image(xx,yy,c); mass+=weight;
                }
                small(x,y,c)=static_cast<float>(sum/mass);
            }
        }
    });
    auto features=detect_features(small, options.max_features, options.threads);
    for(auto& f:features) { f.x=(f.x+0.5)*sx-0.5; f.y=(f.y+0.5)*sy-0.5; f.scale*=std::sqrt(sx*sy); }
    return features;
}
}

PanoramaResult compose_registered(const std::vector<Image>& images, const std::vector<Matrix3>& transforms,
                                 const std::vector<std::size_t>& order, const PanoramaOptions& options,
                                 BlendFunction blender) {
    validate_options(options); validate_images(images);
    if(transforms.size()!=images.size() || order.size()!=images.size()) throw std::invalid_argument("Missing transforms/order");
    std::vector<bool> seen(images.size());
    for(auto index:order) {
        if(index>=images.size() || seen[index]) throw std::invalid_argument("Composition order must be a permutation");
        seen[index]=true;
    }
    if(!blender) blender=[](const Image&a,const Image&b,const Image&m,int levels,int threads) { return blend_pair(a,b,m,levels,threads); };
    const auto start=Clock::now();
    const auto bounds=canvas_bounds(images,transforms,options.max_canvas_pixels);
    auto first=warp_layer(images[order[0]],transforms[order[0]],bounds,options.threads);
    Image composite=std::move(first.image), coverage=std::move(first.coverage), weight=std::move(first.weight);
    extend_into_uncovered(composite,coverage);
    for(std::size_t step=1;step<order.size();++step) {
        const auto index=order[step];
        auto layer=warp_layer(images[index],transforms[index],bounds,options.threads);
        Image mask(bounds.width,bounds.height,1);
        std::atomic<std::size_t> overlap{0};
        const int merge_grain = std::max(1, 65536 / std::max(1, bounds.width));
        parallel_for_range(bounds.height, options.threads, merge_grain, [&](int y0, int y1) {
            std::size_t local_overlap = 0;
            for(int y=y0;y<y1;++y) {
                const std::size_t row_base = static_cast<std::size_t>(y) * bounds.width;
                for(int x=0;x<bounds.width;++x) {
                    const std::size_t p = row_base + x;
                    const bool a=coverage.pixels[p]>0, b=layer.coverage.pixels[p]>0;
                    if(a&&b) { ++local_overlap; mask.pixels[p]=weight.pixels[p]/(weight.pixels[p]+layer.weight.pixels[p]); }
                    else mask.pixels[p]=a?1.0f:0.0f;
                    if(a&&!b) for(int c=0;c<3;++c) layer.image.pixels[p*3+c]=composite.pixels[p*3+c];
                    if(b&&!a) for(int c=0;c<3;++c) composite.pixels[p*3+c]=layer.image.pixels[p*3+c];
                    coverage.pixels[p]=(a||b)?1.0f:0.0f;
                    weight.pixels[p]+=layer.weight.pixels[p];
                }
            }
            if(local_overlap) overlap.fetch_add(local_overlap, std::memory_order_relaxed);
        });
        if(overlap.load(std::memory_order_relaxed)==0) throw std::runtime_error("Registered images have no common canvas support");
        auto blended=blender(composite,layer.image,mask,options.levels,options.threads);
        if(blended.width!=bounds.width || blended.height!=bounds.height || blended.channels!=3 ||
           blended.pixels.size()!=static_cast<std::size_t>(bounds.width)*bounds.height*3)
            throw std::invalid_argument("Panorama blender must return a matching RGB image");
        composite=std::move(blended);
        extend_into_uncovered(composite,coverage);
    }
    apply_coverage(composite,coverage);
    PanoramaResult result;
    result.image=std::move(composite); result.coverage=std::move(coverage); result.transforms=transforms;
    result.composition_order=order; result.composition_ms=elapsed(start);
    result.origin_x=bounds.origin_x; result.origin_y=bounds.origin_y;
    return result;
}

PanoramaResult stitch_panorama(const std::vector<Image>& images, const PanoramaOptions& options, BlendFunction blender) {
    validate_options(options); validate_images(images);
    const auto start=Clock::now();
    std::vector<std::vector<Feature>> features;
    std::vector<std::size_t> feature_counts;
    for(const auto& image:images) {
        features.push_back(image_features(image,options)); feature_counts.push_back(features.back().size());
    }
    std::vector<PairRegistration> pairs;
    for(std::size_t a=0;a<images.size();++a) for(std::size_t b=a+1;b<images.size();++b) {
        PairRegistration pair; pair.a=a; pair.b=b;
        const auto matches=match_features(features[a],features[b],options.ratio,options.threads);
        pair.matches=matches.size();
        if(matches.size()<static_cast<std::size_t>(options.min_inliers)) pair.rejection="insufficient feature matches";
        else {
            try {
                const auto raw=estimate_homography(matches,options.reprojection_threshold,options.ransac_iterations,379);
                const auto estimate=stabilize_registration(matches,raw,options.reprojection_threshold);
                pair.inliers=estimate.inliers.size(); pair.rmse=estimate.rmse; pair.b_to_a=estimate.matrix;
                pair.accepted=pair.inliers>=static_cast<std::size_t>(options.min_inliers) &&
                              double(pair.inliers)/pair.matches>=options.min_inlier_fraction;
                if(!pair.accepted) pair.rejection="insufficient RANSAC inlier support";
                // Reject horizons, singularities and implausibly large pair canvases
                // before admitting an edge into the registration graph.
                if(pair.accepted) (void)canvas_bounds(std::vector<std::pair<int,int>>{{images[a].width,images[a].height},{images[b].width,images[b].height}},
                                                     {identity_homography(),pair.b_to_a}, options.max_canvas_pixels);
            } catch(const std::invalid_argument& e) { pair.accepted=false; pair.rejection=e.what(); }
              catch(const std::runtime_error& e) { pair.accepted=false; pair.rejection=e.what(); }
        }
        pairs.push_back(std::move(pair));
    }
    std::vector<Matrix3> transforms(images.size(),identity_homography());
    std::vector<std::size_t> order{0}; std::vector<bool> connected(images.size()); connected[0]=true;
    // Prim's maximum spanning tree favors well-supported registrations and
    // lets unordered inputs attach through any previously connected image.
    while(order.size()<images.size()) {
        const PairRegistration* best=nullptr;
        for(const auto& pair:pairs) if(pair.accepted && connected[pair.a]!=connected[pair.b]) {
            if(!best || pair.inliers>best->inliers || (pair.inliers==best->inliers && pair.rmse<best->rmse)) best=&pair;
        }
        if(!best) {
            std::ostringstream message; message<<"Disconnected image overlap graph; unregistered input indices:";
            for(std::size_t i=0;i<images.size();++i) if(!connected[i]) message<<' '<<i;
            message<<". Pair match/inlier counts:";
            for(const auto& p:pairs) message<<' '<<p.a<<'-'<<p.b<<'='<<p.matches<<'/'<<p.inliers;
            throw std::runtime_error(message.str());
        }
        const bool a_connected=connected[best->a];
        const auto next=a_connected?best->b:best->a;
        transforms[next]=a_connected?multiply_homographies(transforms[best->a],best->b_to_a):
                                    multiply_homographies(transforms[best->b],inverse_homography(best->b_to_a));
        connected[next]=true; order.push_back(next);
    }
    const double registration_ms=elapsed(start);
    auto result=compose_registered(images,transforms,order,options,std::move(blender));
    result.registration_ms=registration_ms; result.pairs=std::move(pairs); result.feature_counts=std::move(feature_counts);
    return result;
}
}
