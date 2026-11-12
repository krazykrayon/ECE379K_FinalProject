#include "stitch/features.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <thread>

namespace stitch {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
constexpr double pi = std::numbers::pi;
// Support up to 256 hardware threads (e.g. dual-socket AMD EPYC 7763: 2x64 cores, 256 threads).
template<class F> void parallel(int count, int threads, const F& work) {
    const int workers = std::min({count, threads, 256});
    if (workers <= 1) { for (int i = 0; i < count; ++i) work(i); return; }
    std::atomic<int> next{0};
    const auto run = [&] { for (int i = next.fetch_add(1, std::memory_order_relaxed); i < count; i = next.fetch_add(1, std::memory_order_relaxed)) work(i); };
    std::vector<std::jthread> pool;
    pool.reserve(static_cast<std::size_t>(workers - 1));
    for (int i = 1; i < workers; ++i) pool.emplace_back(run);
    run();
}
void validate(const Image& image) {
    if (image.width <= 0 || image.height <= 0 || image.channels <= 0)
        throw std::invalid_argument("Feature input dimensions must be positive");
    const auto w = static_cast<std::size_t>(image.width), h = static_cast<std::size_t>(image.height);
    const auto c = static_cast<std::size_t>(image.channels), max = image.pixels.max_size();
    if (w > max/h || w*h > max/c || image.pixels.size() != w*h*c)
        throw std::invalid_argument("Feature image storage mismatch");
    for (float value : image.pixels) if (!std::isfinite(value))
        throw std::invalid_argument("Nonfinite feature input");
}
float sample(const Image& image, double x, double y) {
    x = std::clamp(x, 0.0, double(image.width-1)); y = std::clamp(y, 0.0, double(image.height-1));
    const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    const int x1 = std::min(x0+1, image.width-1), y1 = std::min(y0+1, image.height-1);
    const double fx = x-x0, fy = y-y0;
    return static_cast<float>((1-fy)*((1-fx)*image(x0,y0)+fx*image(x1,y0))+
        fy*((1-fx)*image(x0,y1)+fx*image(x1,y1)));
}
Image resized(const Image& input, int width, int height, int threads) {
    Image output(width,height,1);
    parallel(height,threads,[&](int y) {
        for (int x=0;x<width;++x) output(x,y)=sample(input,(x+.5)*input.width/width-.5,(y+.5)*input.height/height-.5);
    });
    return output;
}
Image blurred(const Image& input, int threads) {
    constexpr float k[]{1.f/16,4.f/16,6.f/16,4.f/16,1.f/16};
    Image tmp(input.width,input.height,1), out(input.width,input.height,1);
    parallel(input.height,threads,[&](int y) {
        for(int x=0;x<input.width;++x) { float v=0; for(int i=-2;i<=2;++i)v+=k[i+2]*input(std::clamp(x+i,0,input.width-1),y);tmp(x,y)=v; }
    });
    parallel(input.height,threads,[&](int y) {
        for(int x=0;x<input.width;++x) { float v=0; for(int i=-2;i<=2;++i)v+=k[i+2]*tmp(x,std::clamp(y+i,0,input.height-1));out(x,y)=v; }
    });
    return out;
}
struct Candidate { int x,y; float score; };
struct Level { Image image,gx,gy; std::vector<Candidate> corners; double sx,sy; };
Level make_level(Image image, int ow, int oh, int maximum, int threads) {
    Level level{std::move(image), {}, {}, {}, 0,0};
    const int w=level.image.width,h=level.image.height;
    level.sx=double(ow)/w;level.sy=double(oh)/h;
    level.gx=Image(w,h,1);level.gy=Image(w,h,1);
    parallel(h,threads,[&](int y) {
        for(int x=0;x<w;++x) {
            level.gx(x,y)=.5f*(level.image(std::min(x+1,w-1),y)-level.image(std::max(x-1,0),y));
            level.gy(x,y)=.5f*(level.image(x,std::min(y+1,h-1))-level.image(x,std::max(y-1,0)));
        }
    });
    // Integral tensors make a 5x5 Harris integration window constant work.
    // Row-wise horizontal prefix sums are computed in parallel across cores,
    // followed by vertical prefix accumulation for bit-exact determinism.
    const auto stride=static_cast<std::size_t>(w)+1;
    std::vector<double> xx(stride*(h+1)),xy(xx.size()),yy(xx.size());
    parallel(h,threads,[&](int y) {
        double sx=0,sxy=0,sy=0;
        const auto row=static_cast<std::size_t>(y+1)*stride;
        for(int x=0;x<w;++x) {
            const double a=level.gx(x,y),b=level.gy(x,y);
            sx+=a*a;sxy+=a*b;sy+=b*b;
            xx[row+x+1]=sx;xy[row+x+1]=sxy;yy[row+x+1]=sy;
        }
    });
    for(int y=0;y<h;++y) {
        const auto cur=static_cast<std::size_t>(y+1)*stride, prev=static_cast<std::size_t>(y)*stride;
        for(int x=1;x<=w;++x) {
            xx[cur+x]+=xx[prev+x];xy[cur+x]+=xy[prev+x];yy[cur+x]+=yy[prev+x];
        }
    }
    Image scores(w,h,1);
    parallel(h,threads,[&](int y) {
        if(y<18||y>=h-18)return;
        for(int x=18;x<w-18;++x) {
            const auto sum=[&](const std::vector<double>& p) {
                return p[(y+3)*stride+x+3]-p[(y-2)*stride+x+3]-p[(y+3)*stride+x-2]+p[(y-2)*stride+x-2];
            };
            const double a=sum(xx),b=sum(xy),c=sum(yy);
            scores(x,y)=static_cast<float>(a*c-b*b-.04*(a+c)*(a+c));
        }
    });
    const float peak=*std::max_element(scores.pixels.begin(),scores.pixels.end());
    if(peak<=1e-16f)return level;
    std::vector<std::vector<Candidate>> row_candidates(static_cast<std::size_t>(h));
    parallel(h,threads,[&](int y) {
        if(y<19||y>=h-19)return;
        auto& local=row_candidates[static_cast<std::size_t>(y)];
        for(int x=19;x<w-19;++x) {
            const float score=scores(x,y);
            if(score<peak*.003f)continue;
            bool top=true;
            for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i)
                if((i||j)&&(scores(x+i,y+j)>score || (scores(x+i,y+j)==score&&(j<0||(j==0&&i<0)))))top=false;
            if(top)local.push_back({x,y,score});
        }
    });
    for(int y=19;y<h-19;++y) {
        const auto& local=row_candidates[static_cast<std::size_t>(y)];
        level.corners.insert(level.corners.end(),local.begin(),local.end());
    }
    std::sort(level.corners.begin(),level.corners.end(),[](const Candidate&a,const Candidate&b) {
        if(a.score!=b.score)return a.score>b.score;
        return a.y!=b.y?a.y<b.y:a.x<b.x;
    });
    std::vector<Candidate> kept;
    // Enforce local spacing, preventing one textured edge from taking all slots.
    std::vector<unsigned char> occupied(static_cast<std::size_t>(w)*h);
    for(const auto& c:level.corners) {
        if(occupied[static_cast<std::size_t>(c.y)*w+c.x])continue;
        kept.push_back(c);
        for(int y=std::max(0,c.y-5);y<=std::min(h-1,c.y+5);++y)
            for(int x=std::max(0,c.x-5);x<=std::min(w-1,c.x+5);++x)
                if((x-c.x)*(x-c.x)+(y-c.y)*(y-c.y)<=25)occupied[static_cast<std::size_t>(y)*w+x]=1;
        if(static_cast<int>(kept.size())>=maximum)break;
    }
    level.corners=std::move(kept);
    return level;
}
double orientation(const Level& level, const Candidate& point) {
    std::array<double,36> histogram{};
    for(int y=-8;y<=8;++y)for(int x=-8;x<=8;++x) {
        const double gx=level.gx(point.x+x,point.y+y),gy=level.gy(point.x+x,point.y+y);
        const double angle=(std::atan2(gy,gx)+pi)*36/(2*pi);
        const int bin=static_cast<int>(angle)%36;
        histogram[bin]+=std::hypot(gx,gy)*std::exp(-(x*x+y*y)/32.0);
    }
    for(int k=0;k<6;++k) {
        const auto old=histogram;
        for(int i=0;i<36;++i)histogram[i]=(old[(i+35)%36]+old[i]+old[(i+1)%36])/3;
    }
    const int bin=static_cast<int>(std::max_element(histogram.begin(),histogram.end())-histogram.begin());
    const double prev=histogram[(bin+35)%36],mid=histogram[bin],next=histogram[(bin+1)%36];
    const double denominator=prev-2*mid+next;
    const double delta=std::abs(denominator)>1e-15?.5*(prev-next)/denominator:0;
    return (bin+delta+.5)*2*pi/36-pi;
}
Feature descriptor(const Level& level,const Candidate& point) {
    Feature f;
    f.x=(point.x+.5)*level.sx-.5;f.y=(point.y+.5)*level.sy-.5;
    f.scale=std::sqrt(level.sx*level.sy);f.angle=orientation(level,point);
    const double co=std::cos(f.angle),si=std::sin(f.angle);
    std::array<double,128> hist{};
    for(int y=-8;y<8;++y)for(int x=-8;x<8;++x) {
        const double u=x+.5,v=y+.5;
        const double px=point.x+co*u-si*v,py=point.y+si*u+co*v;
        const double gx=sample(level.gx,px,py),gy=sample(level.gy,px,py);
        const double magnitude=std::hypot(gx,gy)*std::exp(-(u*u+v*v)/128);
        double angle=std::atan2(gy,gx)-f.angle;
        angle-=std::floor(angle/(2*pi))*2*pi;
        const double ob=angle*8/(2*pi),xb=(u+8)/4-.5,yb=(v+8)/4-.5;
        const int ix=static_cast<int>(std::floor(xb)),iy=static_cast<int>(std::floor(yb)),io=static_cast<int>(std::floor(ob));
        for(int j=0;j<=1;++j)for(int i=0;i<=1;++i)for(int k=0;k<=1;++k) {
            if(ix+i<0||ix+i>=4||iy+j<0||iy+j>=4)continue;
            const double weight=(i?xb-ix:1-(xb-ix))*(j?yb-iy:1-(yb-iy))*(k?ob-io:1-(ob-io));
            hist[((iy+j)*4+ix+i)*8+(io+k)%8]+=magnitude*weight;
        }
    }
    double norm=0;for(double v:hist)norm+=v*v;norm=std::sqrt(norm)+1e-20;
    double sum=0;for(double&v:hist){v=std::min(.2,v/norm);sum+=v;}
    for(std::size_t i=0;i<hist.size();++i)f.descriptor[i]=static_cast<float>(std::sqrt(hist[i]/(sum+1e-20)));
    return f;
}
void validate_features(const std::vector<Feature>& features) {
    if(features.size()>static_cast<std::size_t>(std::numeric_limits<int>::max()))throw std::invalid_argument("Too many features");
    for(const auto& f:features) {
        if(!std::isfinite(f.x)||!std::isfinite(f.y)||!std::isfinite(f.scale)||!std::isfinite(f.angle))throw std::invalid_argument("Nonfinite feature coordinates");
        for(float v:f.descriptor)if(!std::isfinite(v))throw std::invalid_argument("Nonfinite descriptor");
    }
}
double distance(const Feature&a,const Feature&b) {
    double result=0;for(std::size_t i=0;i<128;++i){const double delta=a.descriptor[i]-b.descriptor[i];result+=delta*delta;}return result;
}
}
std::vector<Feature> detect_features_timed(const Image& image, int max_features, int threads,
    FeatureDetectionTimings* timings) {
    const auto t_total = Clock::now();
    validate(image);
    if(max_features<1||max_features>100000||threads<1)throw std::invalid_argument("Feature count must be 1..100000 and threads positive");
    if(timings)*timings=FeatureDetectionTimings{};
    const auto t0 = Clock::now();
    Image gray(image.width,image.height,1);
    parallel(image.height,threads,[&](int y) {
        for(int x=0;x<image.width;++x) {
            double value=0;
            if(image.channels>=3)value=.299*image(x,y,0)+.587*image(x,y,1)+.114*image(x,y,2);
            else {for(int c=0;c<image.channels;++c)value+=image(x,y,c);value/=image.channels;}
            gray(x,y)=static_cast<float>(value);
        }
    });
    const auto [low,high]=std::minmax_element(gray.pixels.begin(),gray.pixels.end());
    const double minimum=*low,span=static_cast<double>(*high)-minimum;
    if(span==0) {
        if(timings){timings->grayscale_norm_ms=elapsed_ms(t0);timings->total_ms=elapsed_ms(t_total);}
        return {};
    }
    // Preserve contrast invariance and keep finite HDR inputs from overflowing
    // gradient products. Every descriptor thereafter sees normalized intensity.
    parallel(gray.height,threads,[&](int y) {
        for(int x=0;x<gray.width;++x) {
            gray(x,y)=static_cast<float>((static_cast<double>(gray(x,y))-minimum)/span);
        }
    });
    if(timings)timings->grayscale_norm_ms=elapsed_ms(t0);

    const auto t1 = Clock::now();
    const double base=std::min(1.0,1600.0/std::max(image.width,image.height));
    if(base<1)gray=resized(blurred(gray,threads),std::max(1,static_cast<int>(image.width*base)),std::max(1,static_cast<int>(image.height*base)),threads);
    gray=blurred(gray,threads);
    std::vector<Level> levels;
    while(levels.size()<6&&std::min(gray.width,gray.height)>=48) {
        Image next=resized(blurred(gray,threads),std::max(1,static_cast<int>(gray.width/std::sqrt(2.0))),std::max(1,static_cast<int>(gray.height/std::sqrt(2.0))),threads);
        levels.push_back(make_level(std::move(gray),image.width,image.height,max_features,threads));
        gray=std::move(next);
    }
    if(timings) {
        timings->pyramid_harris_ms=elapsed_ms(t1);
        timings->levels_built=static_cast<int>(levels.size());
        int cand=0;
        for(const auto& lv:levels)cand+=static_cast<int>(lv.corners.size());
        timings->raw_candidates=cand;
    }
    if(levels.empty()) {
        if(timings)timings->total_ms=elapsed_ms(t_total);
        return {};
    }
    // Round-robin scales preserves repeatable corners under moderate scale changes.
    std::vector<std::pair<int,int>> selected;
    for(std::size_t rank=0;selected.size()<static_cast<std::size_t>(max_features);++rank) {
        bool any=false;
        for(std::size_t l=0;l<levels.size()&&selected.size()<static_cast<std::size_t>(max_features);++l)
            if(rank<levels[l].corners.size()){
                selected.emplace_back(static_cast<int>(l),static_cast<int>(rank));
                if(timings&&l<6)++timings->level_selected_counts[l];
                any=true;
            }
        if(!any)break;
    }
    const auto t2 = Clock::now();
    std::vector<Feature> output(selected.size());
    parallel(static_cast<int>(selected.size()),threads,[&](int i) {
        const auto [l,rank]=selected[i];output[i]=descriptor(levels[l],levels[l].corners[rank]);
    });
    if(timings) {
        timings->descriptor_ms=elapsed_ms(t2);
        timings->total_ms=elapsed_ms(t_total);
    }
    return output;
}

std::vector<Feature> detect_features(const Image& image,int max_features,int threads) {
    return detect_features_timed(image,max_features,threads,nullptr);
}

std::vector<FeatureMatch> match_features_timed(const std::vector<Feature>&a,const std::vector<Feature>&b,double ratio,int threads,
    FeatureMatchTimings* timings) {
    const auto t_total = Clock::now();
    if(!std::isfinite(ratio)||ratio<=0||ratio>=1||threads<1)throw std::invalid_argument("Ratio must be (0,1), threads positive");
    validate_features(a);validate_features(b);
    if(timings)*timings=FeatureMatchTimings{};
    if(a.empty()||b.size()<2) {
        if(timings)timings->total_ms=elapsed_ms(t_total);
        return {};
    }
    std::vector<int> forward(a.size(),-1),backward(b.size(),-1);
    std::vector<double> distances(a.size());
    const auto t0 = Clock::now();
    parallel(static_cast<int>(a.size()),threads,[&](int i) {
        double first=std::numeric_limits<double>::infinity(),second=first;int best=-1;
        for(std::size_t j=0;j<b.size();++j) {
            const double d=distance(a[i],b[j]);
            if(d<first){second=first;first=d;best=static_cast<int>(j);}else if(d<second)second=d;
        }
        if(first<ratio*ratio*second){forward[i]=best;distances[i]=std::sqrt(first);}
    });
    if(timings)timings->forward_knn_ms=elapsed_ms(t0);

    const auto t1 = Clock::now();
    parallel(static_cast<int>(b.size()),threads,[&](int j) {
        double first=std::numeric_limits<double>::infinity();
        for(std::size_t i=0;i<a.size();++i){const double d=distance(a[i],b[j]);if(d<first){first=d;backward[j]=static_cast<int>(i);}}
    });
    if(timings)timings->backward_nn_ms=elapsed_ms(t1);

    const auto t2 = Clock::now();
    std::vector<FeatureMatch> output;
    int forward_count=0;
    for(std::size_t i=0;i<a.size();++i) {
        if(forward[i]>=0) {
            ++forward_count;
            if(backward[forward[i]]==static_cast<int>(i)) {
                const auto& target=b[forward[i]];output.push_back({a[i].x,a[i].y,target.x,target.y,distances[i]});
            }
        }
    }
    if(timings) {
        timings->filter_ms=elapsed_ms(t2);
        timings->forward_passed_ratio=forward_count;
        timings->mutual_matches=static_cast<int>(output.size());
        timings->total_ms=elapsed_ms(t_total);
    }
    return output;
}

std::vector<FeatureMatch> match_features(const std::vector<Feature>&a,const std::vector<Feature>&b,double ratio,int threads) {
    return match_features_timed(a,b,ratio,threads,nullptr);
}
}
