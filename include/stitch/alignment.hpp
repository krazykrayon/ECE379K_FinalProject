#pragma once
#include "stitch/image.hpp"

namespace stitch {
// B's local coordinate (x,y) appears at world coordinate (x+dx,y+dy).
struct Translation { int dx = 0, dy = 0; double score = 0; };
struct SyntheticPair { Image a, b; Translation truth; };
// Deterministic procedural RGB crops of one scene. No downloaded data required.
SyntheticPair make_synthetic_pair(int width, int height, int dx, int dy, unsigned seed = 1);
// Coarse-to-fine zero-mean normalized correlation. Translation only; no rotation,
// perspective, parallax, or subpixel correction. Requires >=25% overlap.
// Throws on textureless input. score is correlation [-1,1], not confidence.
Translation estimate_translation(const Image& a, const Image& b, int max_shift, int threads = 1);
struct AlignedPair {
    Image a, b, mask, coverage;
    int origin_x = 0, origin_y = 0;
};
// Edge-extended float canvases; mask is the weight of A. coverage is binary
// union of source rectangles. Apply it after blending to clear empty corners.
AlignedPair prepare_canvas(const Image& a, const Image& b, Translation shift);
void apply_coverage(Image& image, const Image& coverage);
}
