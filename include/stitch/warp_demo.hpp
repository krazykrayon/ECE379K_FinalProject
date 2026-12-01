#pragma once
#include "stitch/pipeline.hpp"
#include <filesystem>

namespace stitch {
// Writes inputs, support-masked warps, binary coverage and a last-covered-wins
// overlay. No image blending or support fill. CUDA output is checked against CPU.
void run_warp_demo(const std::filesystem::path &directory,
                   const std::vector<std::filesystem::path> &paths, const StitchOptions &options,
                   int max_side = 1600);
} // namespace stitch
