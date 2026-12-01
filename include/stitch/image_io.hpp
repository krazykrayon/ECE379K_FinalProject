#pragma once

#include "stitch/image.hpp"
#include "stitch/pyramid.hpp"
#include <filesystem>

namespace stitch {
Image load_image(const std::filesystem::path &path);
void save_png(const std::filesystem::path &path, const Image &image);
void save_warp_overview(const std::filesystem::path &path, const std::vector<Image> &inputs,
                        const std::vector<Image> &warp_previews, const Image &overlay);
void save_pyramid(const std::filesystem::path &directory, const Pyramid &pyramid);
} // namespace stitch
