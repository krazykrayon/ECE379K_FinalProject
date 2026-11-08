#include "stitch/alignment.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace stitch {
namespace {
void validate(const Image& im) {
    if (im.width <= 0 || im.height <= 0 || im.channels <= 0)
        throw std::invalid_argument("invalid image dimensions");
    const auto w=static_cast<std::size_t>(im.width),h=static_cast<std::size_t>(im.height),
               c=static_cast<std::size_t>(im.channels),max=im.pixels.max_size();
    if(w>max/h || w*h>max/c || im.pixels.size()!=w*h*c)
        throw std::invalid_argument("invalid image storage");
    for (float v : im.pixels) if (!std::isfinite(v))
        throw std::invalid_argument("image contains nonfinite values");
}
Image gray(const Image& in) {
    Image out(in.width, in.height, 1);
    for (int y=0;y<in.height;++y) for(int x=0;x<in.width;++x) {
        double value=0;
        for(int c=0;c<in.channels;++c) value+=in(x,y,c);
        out(x,y)=static_cast<float>(value/in.channels);
    }
    return out;
}
Image reduce(const Image& in) {
    Image out((in.width+1)/2,(in.height+1)/2,1);
    for(int y=0;y<out.height;++y) for(int x=0;x<out.width;++x) {
        double sum=0; int count=0;
        for(int j=0;j<2;++j) for(int i=0;i<2;++i)
            if(2*x+i<in.width && 2*y+j<in.height) {sum+=in(2*x+i,2*y+j);++count;}
        out(x,y)=static_cast<float>(sum/count);
    }
    return out;
}
double correlation(const Image&a,const Image&b,int dx,int dy) {
    const int x0=std::max(0,dx),y0=std::max(0,dy);
    const int x1=std::min(a.width,dx+b.width),y1=std::min(a.height,dy+b.height);
    if(x1<=x0 || y1<=y0 ||
       static_cast<double>(x1-x0)*(y1-y0)<0.25*std::min(
           static_cast<double>(a.width)*a.height,static_cast<double>(b.width)*b.height))
        return -2;
    const int step=std::max(1,std::max(x1-x0,y1-y0)/160);
    double sa=0,sb=0,saa=0,sbb=0,sab=0; int n=0;
    for(int y=y0;y<y1;y+=step) for(int x=x0;x<x1;x+=step) {
        const double va=a(x,y),vb=b(x-dx,y-dy);
        sa+=va;sb+=vb;saa+=va*va;sbb+=vb*vb;sab+=va*vb;++n;
    }
    const double va=saa-sa*sa/n,vb=sbb-sb*sb/n;
    if(n<4 || va<=1e-14*n || vb<=1e-14*n) return -2;
    return std::clamp((sab-sa*sb/n)/std::sqrt(va*vb),-1.0,1.0);
}
Translation search(const Image&a,const Image&b,int lo_x,int hi_x,int lo_y,int hi_y,int threads) {
    const int nx=hi_x-lo_x+1,ny=hi_y-lo_y+1;
    const std::size_t count=static_cast<std::size_t>(nx)*ny;
    std::vector<double> scores(count);
    std::atomic<std::size_t> next{0};
    auto work=[&] {
        for(std::size_t i=next.fetch_add(1);i<count;i=next.fetch_add(1))
            scores[i]=correlation(a,b,lo_x+static_cast<int>(i%nx),lo_y+static_cast<int>(i/nx));
    };
    const int workers=std::min({threads,32,static_cast<int>(std::min<std::size_t>(count,32))});
    std::vector<std::thread> pool;
    try { for(int i=1;i<workers;++i) pool.emplace_back(work); work(); }
    catch(...) { for(auto& t:pool)t.join();throw; }
    for(auto&t:pool)t.join();
    // Fixed candidate order ensures deterministic ties across thread counts.
    const auto best=std::max_element(scores.begin(),scores.end());
    if(*best < -1) throw std::runtime_error("alignment requires textured inputs with at least 25% overlap");
    const auto i=static_cast<std::size_t>(best-scores.begin());
    return {lo_x+static_cast<int>(i%nx),lo_y+static_cast<int>(i/nx),*best};
}
std::uint32_t hash(std::uint32_t x) { x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16); }
double lattice(int x,int y,unsigned seed) {
    return static_cast<double>(hash(static_cast<std::uint32_t>(x)*73856093u^
                                    static_cast<std::uint32_t>(y)*19349663u^seed*83492791u)&65535)/65535.0;
}
double smooth_noise(int x,int y,int spacing,unsigned seed) {
    const double px=static_cast<double>(x)/spacing,py=static_cast<double>(y)/spacing;
    const int ix=static_cast<int>(std::floor(px)),iy=static_cast<int>(std::floor(py));
    double fx=px-ix,fy=py-iy;
    fx=fx*fx*(3-2*fx);fy=fy*fy*(3-2*fy);
    return (1-fy)*((1-fx)*lattice(ix,iy,seed)+fx*lattice(ix+1,iy,seed))+
           fy*((1-fx)*lattice(ix,iy+1,seed)+fx*lattice(ix+1,iy+1,seed));
}
float scene(int x,int y,int c,unsigned seed) {
    const double noise=lattice(x,y,seed);
    // Nonperiodic features at several scales survive coarse registration;
    // a purely sinusoidal chart is ambiguous after downsampling.
    const double structure=0.30*(smooth_noise(x,y,17,seed+1)-0.5)+
        0.30*(smooth_noise(x,y,47,seed+2)-0.5)+
        0.20*(smooth_noise(x,y,113,seed+3)-0.5)+
        0.15*(smooth_noise(x,y,293,seed+4)-0.5);
    const double waves=0.08*std::sin(x*0.071+c*1.1)+0.07*std::cos(y*0.093+c*0.7);
    return static_cast<float>(std::clamp(0.5+structure+waves+0.1*(noise-0.5),0.0,1.0));
}
}
SyntheticPair make_synthetic_pair(int width,int height,int dx,int dy,unsigned seed) {
    if(std::abs(static_cast<long long>(dx))>std::numeric_limits<int>::max()-static_cast<long long>(width) ||
       std::abs(static_cast<long long>(dy))>std::numeric_limits<int>::max()-static_cast<long long>(height))
        throw std::invalid_argument("synthetic scene coordinate overflow");
    SyntheticPair out{Image(width,height,3),Image(width,height,3),{dx,dy,1}};
    for(int y=0;y<height;++y) for(int x=0;x<width;++x) for(int c=0;c<3;++c) {
        out.a(x,y,c)=scene(x,y,c,seed);out.b(x,y,c)=scene(x+dx,y+dy,c,seed);
    }
    return out;
}
Translation estimate_translation(const Image&a,const Image&b,int max_shift,int threads) {
    validate(a);validate(b);
    if(max_shift<0 || threads<1) throw std::invalid_argument("max_shift must be nonnegative and threads positive");
    std::vector<Image> pa{gray(a)},pb{gray(b)};
    // Even thin images must shrink along the long axis: otherwise an oversized
    // max_shift would produce a quadratic coarse search. A one-pixel axis is
    // retained by reduce(), so it is safe to continue reducing it.
    while(std::max({pa.back().width,pa.back().height,pb.back().width,pb.back().height})>96) {
        pa.push_back(reduce(pa.back()));pb.push_back(reduce(pb.back()));
    }
    const int level=static_cast<int>(pa.size())-1;
    const int scale=1<<level;
    const int limit=static_cast<int>((static_cast<long long>(max_shift)+scale-1)/scale);
    Translation t=search(pa.back(),pb.back(),std::max(-limit,1-pb.back().width),
                         std::min(limit,pa.back().width-1),std::max(-limit,1-pb.back().height),
                         std::min(limit,pa.back().height-1),threads);
    for(int l=level-1;l>=0;--l) {
        const int bound=static_cast<int>((static_cast<long long>(max_shift)+(1<<l)-1)/(1<<l));
        const int dx=t.dx*2,dy=t.dy*2;
        t=search(pa[l],pb[l],std::max({-bound,dx-2,1-pb[l].width}),std::min({bound,dx+2,pa[l].width-1}),
                 std::max({-bound,dy-2,1-pb[l].height}),std::min({bound,dy+2,pa[l].height-1}),threads);
    }
    return t;
}
AlignedPair prepare_canvas(const Image&a,const Image&b,Translation shift) {
    validate(a);validate(b);
    if(a.channels!=b.channels) throw std::invalid_argument("canvas source channels must match");
    const long long x0=std::min(0,shift.dx),y0=std::min(0,shift.dy);
    const long long x1=std::max<long long>(a.width,static_cast<long long>(shift.dx)+b.width);
    const long long y1=std::max<long long>(a.height,static_cast<long long>(shift.dy)+b.height);
    if(x1-x0>std::numeric_limits<int>::max() || y1-y0>std::numeric_limits<int>::max())
        throw std::invalid_argument("canvas dimensions overflow");
    const int w=static_cast<int>(x1-x0),h=static_cast<int>(y1-y0);
    AlignedPair out{Image(w,h,a.channels),Image(w,h,a.channels),Image(w,h,1),Image(w,h,1),
                    static_cast<int>(x0),static_cast<int>(y0)};
    for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
        const long long ax=x+x0,ay=y+y0,bx=ax-shift.dx,by=ay-shift.dy;
        const bool va=ax>=0&&ay>=0&&ax<a.width&&ay<a.height;
        const bool vb=bx>=0&&by>=0&&bx<b.width&&by<b.height;
        out.coverage(x,y)=(va||vb)?1.0f:0.0f;
        if(va&&vb) {
            const auto da=std::min({ax+1,ay+1,a.width-ax,a.height-ay});
            const auto db=std::min({bx+1,by+1,b.width-bx,b.height-by});
            out.mask(x,y)=static_cast<float>(static_cast<double>(da)/(da+db));
        } else out.mask(x,y)=va?1.0f:0.0f;
        for(int c=0;c<a.channels;++c) {
            float av=a(static_cast<int>(std::clamp<long long>(ax,0,a.width-1)),
                       static_cast<int>(std::clamp<long long>(ay,0,a.height-1)),c);
            float bv=b(static_cast<int>(std::clamp<long long>(bx,0,b.width-1)),
                       static_cast<int>(std::clamp<long long>(by,0,b.height-1)),c);
            // Extend the available image into both pyramid inputs, preventing
            // zero padding from introducing dark seams at support boundaries.
            if(va&&!vb) bv=av;
            if(vb&&!va) av=bv;
            out.a(x,y,c)=av;out.b(x,y,c)=bv;
        }
    }
    return out;
}
void apply_coverage(Image& image,const Image& coverage) {
    validate(image);validate(coverage);
    if(coverage.channels!=1 || coverage.width!=image.width || coverage.height!=image.height)
        throw std::invalid_argument("coverage shape must match image");
    for(int y=0;y<image.height;++y) for(int x=0;x<image.width;++x)
        for(int c=0;c<image.channels;++c) image(x,y,c)*=coverage(x,y);
}
}
