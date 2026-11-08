#include "stitch/alignment.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
template<class F> void throws(F f) {
    bool caught=false;try { f(); } catch(const std::exception&) { caught=true; }
    require(caught,"expected invalid alignment input to throw");
}
}
int main() {
    try {
        for(const auto expected : {stitch::Translation{23,7},stitch::Translation{-31,13},
                                    stitch::Translation{0,0},stitch::Translation{41,-19}}) {
            auto pair=stitch::make_synthetic_pair(193,129,expected.dx,expected.dy,9);
            const auto one=stitch::estimate_translation(pair.a,pair.b,50,1);
            const auto four=stitch::estimate_translation(pair.a,pair.b,50,4);
            require(one.dx==expected.dx&&one.dy==expected.dy,"incorrect recovered translation");
            require(one.dx==four.dx&&one.dy==four.dy&&one.score==four.score,"thread-dependent alignment");
            require(one.score>0.99999,"exact synthetic overlap should correlate perfectly");
            auto canvas=stitch::prepare_canvas(pair.a,pair.b,one);
            require(canvas.a.width==193+std::abs(expected.dx),"canvas width");
            require(canvas.a.height==129+std::abs(expected.dy),"canvas height");
            for(std::size_t i=0;i<canvas.mask.pixels.size();++i)
                require(canvas.mask.pixels[i]>=0&&canvas.mask.pixels[i]<=1,"mask outside unit interval");
            // Corresponding crops are exactly equal wherever either has support.
            for(int y=0;y<canvas.a.height;++y) for(int x=0;x<canvas.a.width;++x)
                if(canvas.coverage(x,y)>0) for(int c=0;c<3;++c)
                    require(canvas.a(x,y,c)==canvas.b(x,y,c),"canvas introduced a seam");
            stitch::apply_coverage(canvas.a,canvas.coverage);
            for(int y=0;y<canvas.a.height;++y) for(int x=0;x<canvas.a.width;++x)
                if(canvas.coverage(x,y)==0) require(canvas.a(x,y,0)==0,"uncovered corner not cleared");
        }
        auto p=stitch::make_synthetic_pair(127,93,29,-11,4);
        for(float& v:p.b.pixels) v=v*0.7f+0.12f;
        const auto exposure=stitch::estimate_translation(p.a,p.b,40,2);
        require(exposure.dx==29&&exposure.dy==-11,"alignment should tolerate affine exposure changes");
        // Large signed shifts, odd dimensions, several unrelated scenes, and
        // a max_shift much larger than the images exercise coarse search caps.
        for(int k=0;k<12;++k) {
            const int dx=(k*173)%741-370,dy=(k*53)%181-90;
            auto random=stitch::make_synthetic_pair(640+k%2,360+k%3,dx,dy,k+11);
            const auto t=stitch::estimate_translation(random.a,random.b,100000,4);
            require(t.dx==dx&&t.dy==dy,"large shifted randomized crop mismatch");
        }
        auto thin=stitch::make_synthetic_pair(16384,1,421,0,12);
        const auto thin_t=stitch::estimate_translation(thin.a,thin.b,std::numeric_limits<int>::max(),2);
        require(thin_t.dx==421&&thin_t.dy==0,"thin image or oversized search failed");
        stitch::Image flat(32,32,3,0.4f);
        throws([&]{stitch::estimate_translation(flat,flat,8);});
        throws([&]{stitch::estimate_translation(p.a,p.b,-1);});
        throws([&]{stitch::estimate_translation(p.a,p.b,40,0);});
        throws([&]{stitch::apply_coverage(p.a,flat);});
        p.a.pixels[0]=std::numeric_limits<float>::quiet_NaN();
        throws([&]{stitch::estimate_translation(p.a,p.b,40);});
        std::cout << "alignment tests passed\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
