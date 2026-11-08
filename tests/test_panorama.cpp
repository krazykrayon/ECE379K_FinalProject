#include "stitch/panorama.hpp"
#include "stitch/warp.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
void require(bool value,const char* message) { if(!value) throw std::runtime_error(message); }
stitch::Image scene() {
    stitch::Image out(720,300,3,.12f); std::mt19937 rng(830);
    for(int n=0;n<1700;++n) {
        const int x=10+static_cast<int>(rng()%700),y=10+static_cast<int>(rng()%280),r=2+static_cast<int>(rng()%7);
        const float color[3]={.2f+float(rng()%800)/1000,.2f+float(rng()%800)/1000,.2f+float(rng()%800)/1000};
        for(int j=-r;j<=r;++j) for(int i=-r;i<=r;++i) if(i*i+j*j<=r*r)
            for(int c=0;c<3;++c) out(x+i,y+j,c)=color[c];
    }
    return out;
}
stitch::Image crop(const stitch::Image& image,int x0,int y0) {
    stitch::Image out(320,240,3);
    for(int y=0;y<out.height;++y) for(int x=0;x<out.width;++x) for(int c=0;c<3;++c) out(x,y,c)=image(x+x0,y+y0,c);
    return out;
}
}
int main() {
    try {
        stitch::PanoramaOptions o; o.threads=4; o.max_features=700;
        const auto source=scene();
        // Unordered input: endpoints do not overlap, so input2 must bridge them.
        const std::vector<stitch::Image> images{crop(source,0,20),crop(source,360,13),crop(source,180,31)};
        const auto panorama=stitch::stitch_panorama(images,o);
        require(panorama.composition_order==std::vector<std::size_t>({0,2,1}),"overlap graph did not find bridge");
        const double dx[3]={0,360,180},dy[3]={0,-7,11};
        double max_error=0;
        for(int i=0;i<3;++i) for(const auto point:{stitch::Point2{30,30},stitch::Point2{280,210}}) {
            const auto projected=stitch::project_point(panorama.transforms[i],point);
            max_error=std::max(max_error,std::hypot(projected.x-point.x-dx[i],projected.y-point.y-dy[i]));
        }
        std::cout<<"Native chain maximum error="<<max_error<<" px; edges:";
        for(const auto& p:panorama.pairs) std::cout<<' '<<p.a<<'-'<<p.b<<'='<<p.matches<<'/'<<p.inliers<<" rmse="<<p.rmse;
        std::cout<<'\n';
        require(max_error<3,"native multi-image registration inaccurate");
        require(panorama.image.width>=678&&panorama.image.width<=684,"unexpected panorama width");
        std::size_t accepted=0;
        for(const auto& pair:panorama.pairs) accepted+=pair.accepted;
        require(accepted==2,"nonoverlapping endpoint pair must be rejected");
        auto serial_options=o; serial_options.threads=1;
        const auto serial=stitch::stitch_panorama(images,serial_options);
        require(serial.transforms==panorama.transforms && serial.image.pixels==panorama.image.pixels,"thread-dependent full panorama");
        for(std::size_t p=0;p<panorama.coverage.pixels.size();++p) for(int c=0;c<3;++c) {
            require(std::isfinite(panorama.image.pixels[p*3+c]),"nonfinite panorama");
            if(panorama.coverage.pixels[p]==0) require(panorama.image.pixels[p*3+c]==0,"uncovered panorama corner not cleared");
        }
        // A genuine perspective pair must preserve its projective transform.
        const stitch::Matrix3 truth{1.01,-.04,25,.03,.98,-12,.00006,-.00004,1};
        const auto perspective=stitch::warp_layer(images[0],stitch::inverse_homography(truth),{320,240,0,0},2);
        const auto projective=stitch::stitch_panorama({images[0],perspective.image},o);
        double perspective_error=0;
        for(const auto p:{stitch::Point2{40,40},stitch::Point2{270,200},stitch::Point2{270,40},stitch::Point2{40,200}}) {
            const auto expected=stitch::project_point(truth,p), actual=stitch::project_point(projective.transforms[1],p);
            perspective_error=std::max(perspective_error,std::hypot(expected.x-actual.x,expected.y-actual.y));
        }
        require(perspective_error<2,"native perspective pipeline inaccurate");
        bool bad_callback=false;
        try {
            (void)stitch::compose_registered({images[0],images[0],images[0]},
                {stitch::identity_homography(),stitch::identity_homography(),stitch::identity_homography()}, {0,1,2},o,
                [](const stitch::Image&a,const stitch::Image&,const stitch::Image&,int,int) { return stitch::Image(a.width,a.height,1); });
        } catch(const std::invalid_argument&) { bad_callback=true; }
        require(bad_callback,"invalid custom blender shape accepted");
        // Composition checked independently from detector/estimator.
        const std::vector<stitch::Image> constants{stitch::Image(32,25,3,.6f),stitch::Image(32,25,3,.6f)};
        auto moved=stitch::identity_homography(); moved[2]=15; moved[5]=4;
        const auto composed=stitch::compose_registered(constants,{stitch::identity_homography(),moved},{0,1},o);
        for(std::size_t p=0;p<composed.coverage.pixels.size();++p) for(int c=0;c<3;++c)
            require(std::abs(composed.image.pixels[p*3+c]-(composed.coverage.pixels[p]>0?.6f:0))<1e-5,"constant composition dark seam");
        bool rejected=false;
        try { (void)stitch::stitch_panorama({images[0],stitch::Image(320,240,3,.4f)},o); }
        catch(const std::runtime_error&) { rejected=true; }
        require(rejected,"disconnected inputs accepted");
        o.max_canvas_pixels=100;
        rejected=false; try { (void)stitch::compose_registered(constants,{stitch::identity_homography(),moved},{0,1},o); }
        catch(const std::invalid_argument&) { rejected=true; }
        require(rejected,"canvas allocation cap ignored");
        std::cout<<"Panorama tests passed: unordered three-image graph, maximum transform error "<<max_error
                 <<" px; perspective error "<<perspective_error<<" px\n";
    } catch(const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
