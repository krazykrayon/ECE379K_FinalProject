#pragma once
#include "stitch/image.hpp"
#include <filesystem>

namespace stitch {
// Binary PPM (P6), RGB, 8-bit or 16-bit big-endian samples, normalized to [0,1].
Image read_ppm(const std::filesystem::path& path);
// Binary PGM (P5), single-channel normalized masks, 8-bit or 16-bit samples.
Image read_pgm(const std::filesystem::path& path);
// Clamps and rounds linear float values to 8-bit PPM. No gamma conversion.
void write_ppm(const std::filesystem::path& path, const Image& image);
// Dependency-free 8-bit RGB PNG writer (standard IHDR + zlib stored IDAT + IEND).
void write_png(const std::filesystem::path& path, const Image& image);
// Reads .ppm, .pgm, or .jpg/.png (using sibling .ppm cache or system image decoder).
Image read_image_auto(const std::filesystem::path& path);
// Writes .ppm, .png, or .jpg based on file extension.
void write_image_auto(const std::filesystem::path& path, const Image& image);
}
