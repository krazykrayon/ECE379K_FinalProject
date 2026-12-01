#pragma once
#include "stitch/image.hpp"

namespace stitch::detail {
// Implemented in the C++20 CPU library, callable from CUDA's C++17 host code.
void validate_blend_images(const Image &a, const Image &b, const Image &mask, int levels,
                           int threads);
} // namespace stitch::detail
