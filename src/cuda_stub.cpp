#include "stitch/pyramid.hpp"
#include "stitch/pipeline.hpp"
#include "stitch/warp.hpp"
#include <stdexcept>

namespace stitch {
bool cuda_available() noexcept {
    return false;
}
double cuda_initialize() {
    throw std::runtime_error("Rebuild with -DSTITCH_CUDA=ON to enable CUDA");
}
Pyramid decompose_cuda(const Image &, int) {
    throw std::runtime_error("Rebuild with -DSTITCH_CUDA=ON to enable CUDA");
}
Image blend_cuda(const Image &, const Image &, const Image &, int, BlendTimings *, int) {
    throw std::runtime_error("Rebuild with -DSTITCH_CUDA=ON to enable CUDA");
}
WarpedLayer warp_layer_cuda(const Image &, const Matrix3 &, const CanvasBounds &, WarpTimings *,
                            int) {
    throw std::runtime_error("Rebuild with -DSTITCH_CUDA=ON to enable CUDA");
}
Image warp_and_blend_cuda(const std::vector<Image> &, const Registration &,
                          const StitchOptions &, CpuTimings &, BlendTimings &, WarpTimings &) {
    throw std::runtime_error("Rebuild with -DSTITCH_CUDA=ON to enable CUDA");
}
} // namespace stitch
