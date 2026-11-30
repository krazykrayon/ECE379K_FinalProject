#include "stitch/pyramid.hpp"
#include "stitch/warp.hpp"
#include <stdexcept>

namespace stitch {
bool cuda_available() noexcept {
    return false;
}
Pyramid decompose_cuda(const Image &, int) {
    throw std::runtime_error("Rebuild with -DSTITCH_CUDA=ON to enable CUDA");
}
Image blend_cuda(const Image &, const Image &, const Image &, int, BlendTimings *) {
    throw std::runtime_error("Rebuild with -DSTITCH_CUDA=ON to enable CUDA");
}
WarpedLayer warp_layer_cuda(const Image &, const Matrix3 &, const CanvasBounds &, WarpTimings *) {
    throw std::runtime_error("Rebuild with -DSTITCH_CUDA=ON to enable CUDA");
}
} // namespace stitch
