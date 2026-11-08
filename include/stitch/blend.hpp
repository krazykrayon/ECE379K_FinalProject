#pragma once

#include "stitch/image.hpp"

namespace stitch {

// Binomial Gaussian [1,4,6,4,1]/16 in each dimension, clamp-to-edge borders.
// Decimation samples (2*x,2*y), giving ceil(width/2) by ceil(height/2).
Image gaussian_downsample(const Image& input, int threads = 1);

// Pyramid expansion samples input at (x/2,y/2), clamped at the right/bottom.
// Explicit target dimensions preserve odd-sized pyramid levels exactly.
Image upsample_bilinear(const Image& input, int width, int height, int threads = 1);

// Build Gaussian and Laplacian pyramids, blend each band with a Gaussian mask,
// and reconstruct. mask=1 selects a; mask=0 selects b. Mask is one channel in
// [0,1], with a/b dimensions. All samples must be finite. `levels` counts the
// finest level and is truncated when both dimensions reach one. threads >=1.
// Output remains floating point without clipping (Laplacian overshoot is valid).
Image blend_pair(const Image& a, const Image& b, const Image& mask,
                 int levels = 5, int threads = 1);

} // namespace stitch
