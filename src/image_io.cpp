#include "stitch/image_io.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace stitch {
namespace {
using Pixel = std::array<unsigned char, 3>;
using Bitmap = std::vector<Pixel>;

void validate_rgb(const Image &image) {
    if (image.width < 1 || image.height < 1 || image.channels != 3 ||
        static_cast<std::size_t>(image.width) > image.pixels.max_size() / image.height / 3 ||
        image.pixels.size() != static_cast<std::size_t>(image.width) * image.height * 3)
        throw std::invalid_argument("Image I/O requires a valid RGB image");
    for (float sample : image.pixels)
        if (!std::isfinite(sample))
            throw std::invalid_argument("Nonfinite image sample");
}

Bitmap rgb_bytes(const Image &image) {
    validate_rgb(image);
    Bitmap bytes(static_cast<std::size_t>(image.width) * image.height);
    for (std::size_t pixel = 0; pixel < bytes.size(); ++pixel)
        for (int channel = 0; channel < 3; ++channel)
            bytes[pixel][channel] = static_cast<unsigned char>(
                std::lround(255 * std::clamp(image.pixels[pixel * 3 + channel], 0.0f, 1.0f)));
    return bytes;
}

void write_bitmap(const std::filesystem::path &path, const Bitmap &bytes, int width, int height) {
    static_assert(sizeof(Pixel) == 3);
    if (path.has_parent_path())
        std::filesystem::create_directories(path.parent_path());
    if (!stbi_write_png(path.string().c_str(), width, height, 3, bytes.data(), width * 3))
        throw std::runtime_error("Cannot write PNG: " + path.string());
}

void save_float_image(const std::filesystem::path &path, const Image &image) {
    validate_rgb(image);
    std::ofstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot write PFM: " + path.string());
    file << "PF\n"
         << image.width << ' ' << image.height << '\n'
         << (std::endian::native == std::endian::little ? "-1.0\n" : "1.0\n");
    const auto samples_per_row = static_cast<std::size_t>(image.width) * 3;
    for (int row = image.height - 1; row >= 0; --row)
        file.write(reinterpret_cast<const char *>(image.pixels.data() + row * samples_per_row),
                   static_cast<std::streamsize>(samples_per_row * sizeof(float)));
    file.close();
    if (!file)
        throw std::runtime_error("Failed writing PFM: " + path.string());
}

// Small 5x7 glyphs keep the overview self-contained, with no font/Python dependency.
std::array<unsigned char, 7> glyph(char letter) {
    switch (letter) {
    case '0':
        return {14, 17, 19, 21, 25, 17, 14};
    case '1':
        return {4, 12, 4, 4, 4, 4, 14};
    case '2':
        return {14, 17, 1, 2, 4, 8, 31};
    case '3':
        return {30, 1, 1, 14, 1, 1, 30};
    case '4':
        return {2, 6, 10, 18, 31, 2, 2};
    case '5':
        return {31, 16, 16, 30, 1, 1, 30};
    case '6':
        return {14, 16, 16, 30, 17, 17, 14};
    case '7':
        return {31, 1, 2, 4, 8, 8, 8};
    case '8':
        return {14, 17, 17, 14, 17, 17, 14};
    case '9':
        return {14, 17, 17, 15, 1, 1, 14};
    case 'A':
        return {14, 17, 17, 31, 17, 17, 17};
    case 'C':
        return {14, 17, 16, 16, 16, 17, 14};
    case 'G':
        return {14, 17, 16, 23, 17, 17, 15};
    case 'I':
        return {14, 4, 4, 4, 4, 4, 14};
    case 'L':
        return {16, 16, 16, 16, 16, 16, 31};
    case 'N':
        return {17, 25, 25, 21, 19, 19, 17};
    case 'P':
        return {30, 17, 17, 30, 16, 16, 16};
    case 'S':
        return {15, 16, 16, 14, 1, 1, 30};
    case 'U':
        return {17, 17, 17, 17, 17, 17, 14};
    case 'X':
        return {17, 17, 10, 4, 10, 17, 17};
    case 'T':
        return {31, 4, 4, 4, 4, 4, 4};
    case 'W':
        return {17, 17, 17, 21, 21, 21, 10};
    case 'R':
        return {30, 17, 17, 30, 20, 18, 17};
    case 'O':
        return {14, 17, 17, 17, 17, 17, 14};
    case 'V':
        return {17, 17, 17, 17, 17, 10, 4};
    case 'E':
        return {31, 16, 16, 30, 16, 16, 31};
    case 'Y':
        return {17, 17, 10, 4, 4, 4, 4};
    default:
        return {};
    }
}

void draw_text(Bitmap &bitmap, int width, int x, int y, const std::string &text, int scale) {
    for (char letter : text) {
        const auto pixels = glyph(letter);
        for (int row = 0; row < 7; ++row)
            for (int column = 0; column < 5; ++column)
                if (pixels[row] & (1 << (4 - column)))
                    for (int dy = 0; dy < scale; ++dy)
                        for (int dx = 0; dx < scale; ++dx)
                            bitmap[(y + row * scale + dy) * width + x + column * scale + dx] = {
                                25, 25, 25};
        x += 6 * scale;
    }
}

void draw_tile(Bitmap &bitmap, int width, int x, int y, const Image &image, int tile_width = 256,
               int tile_height = 172) {
    const double factor =
        std::min(double(tile_width) / image.width, double(tile_height) / image.height);
    const int draw_width = std::max(1, static_cast<int>(std::lround(image.width * factor)));
    const int draw_height = std::max(1, static_cast<int>(std::lround(image.height * factor)));
    const auto bytes = rgb_bytes(image);
    const int left = x + (tile_width - draw_width) / 2;
    const int top = y + (tile_height - draw_height) / 2;
    for (int row = 0; row < draw_height; ++row) {
        const int source_y = std::min(image.height - 1, static_cast<int>((row + 0.5) / factor));
        for (int column = 0; column < draw_width; ++column) {
            const int source_x =
                std::min(image.width - 1, static_cast<int>((column + 0.5) / factor));
            bitmap[(top + row) * width + left + column] = bytes[source_y * image.width + source_x];
        }
    }
}

void save_overview(const std::filesystem::path &path, const Pyramid &pyramid) {
    constexpr int columns = 4;
    constexpr int cell_width = 276;
    constexpr int cell_height = 200;
    const int rows = (static_cast<int>(pyramid.gaussian.size()) + columns - 1) / columns;
    const int width = columns * cell_width + 20;
    const int section_height = rows * cell_height + 50;
    const int height = section_height * 2;
    Bitmap bitmap(static_cast<std::size_t>(width) * height, {255, 255, 255});
    for (int section = 0; section < 2; ++section) {
        const auto &images = section == 0 ? pyramid.gaussian : pyramid.laplacian;
        const int start_y = section * section_height;
        draw_text(bitmap, width, 20, start_y + 12, section == 0 ? "GAUSSIAN" : "LAPLACIAN", 3);
        for (std::size_t index = 0; index < images.size(); ++index) {
            const int x = 20 + static_cast<int>(index % columns) * cell_width;
            const int y = start_y + 50 + static_cast<int>(index / columns) * cell_height;
            Image preview = images[index];
            if (section == 1 && index + 1 < images.size())
                for (float &sample : preview.pixels)
                    sample = 0.5f + 2.0f * sample;
            draw_tile(bitmap, width, x, y, preview);
            const std::string label = std::to_string(index) + " " + std::to_string(preview.width) +
                                      "X" + std::to_string(preview.height);
            draw_text(bitmap, width, x, y + 178, label, 2);
        }
    }
    write_bitmap(path, bitmap, width, height);
}
} // namespace

Image load_image(const std::filesystem::path &path) {
    const auto name = path.string();
    int width = 0, height = 0, channels = 0;
    if (stbi_is_16_bit(name.c_str())) {
        std::unique_ptr<stbi_us, decltype(&stbi_image_free)> pixels(
            stbi_load_16(name.c_str(), &width, &height, &channels, 3), &stbi_image_free);
        if (!pixels)
            throw std::runtime_error("Cannot decode image: " + name);
        Image result(width, height, 3);
        for (std::size_t i = 0; i < result.pixels.size(); ++i)
            result.pixels[i] = pixels.get()[i] / 65535.0f;
        return result;
    }
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load(name.c_str(), &width, &height, &channels, 3), &stbi_image_free);
    if (!pixels)
        throw std::runtime_error("Cannot decode image: " + name);
    Image result(width, height, 3);
    for (std::size_t i = 0; i < result.pixels.size(); ++i)
        result.pixels[i] = pixels.get()[i] / 255.0f;
    return result;
}

void save_png(const std::filesystem::path &path, const Image &image) {
    write_bitmap(path, rgb_bytes(image), image.width, image.height);
}

void save_warp_overview(const std::filesystem::path &path, const std::vector<Image> &inputs,
                        const std::vector<Image> &warps, const Image &overlay) {
    if (inputs.empty() || inputs.size() != warps.size() || inputs.size() > 32)
        throw std::invalid_argument("Warp overview requires matching input/warp lists");
    const int columns = std::min<int>(3, inputs.size());
    const int rows = (static_cast<int>(inputs.size()) + columns - 1) / columns;
    const int width = columns * 400 + 40, section = rows * 340 + 50;
    const int height = section * 2 + 620;
    Bitmap bitmap(std::size_t(width) * height, Pixel{255, 255, 255});
    for (int band = 0; band < 2; ++band) {
        draw_text(bitmap, width, 20, band * section + 12, band ? "WARP" : "INPUT", 4);
        for (std::size_t index = 0; index < inputs.size(); ++index) {
            const auto &image = band ? warps[index] : inputs[index];
            const int x = 20 + static_cast<int>(index % columns) * 400;
            const int y = band * section + 60 + static_cast<int>(index / columns) * 340;
            draw_tile(bitmap, width, x, y, image, 380, 285);
            const auto resolution =
                band ? std::to_string(overlay.width) + "X" + std::to_string(overlay.height)
                     : std::to_string(image.width) + "X" + std::to_string(image.height);
            draw_text(bitmap, width, x + 8, y + 295, std::to_string(index + 1) + " " + resolution,
                      3);
        }
    }
    draw_text(bitmap, width, 20, section * 2 + 15, "OVERLAY", 4);
    draw_tile(bitmap, width, 20, section * 2 + 60, overlay, width - 40, 520);
    write_bitmap(path, bitmap, width, height);
}

void save_pyramid(const std::filesystem::path &directory, const Pyramid &pyramid) {
    if (pyramid.gaussian.empty() || pyramid.gaussian.size() != pyramid.laplacian.size())
        throw std::invalid_argument(
            "A pyramid must contain matching nonempty Gaussian and Laplacian levels");
    std::filesystem::create_directories(directory);
    // Remove obsolete level files when a demo is rerun with fewer levels.
    for (std::size_t index = pyramid.gaussian.size(); index < 32; ++index) {
        const auto number = std::to_string(index);
        for (const auto &name : {"gaussian_" + number + ".png", "gaussian_" + number + ".pfm",
                                 "laplacian_" + number + ".png", "laplacian_" + number + ".pfm"})
            std::filesystem::remove(directory / name);
    }
    for (std::size_t index = 0; index < pyramid.gaussian.size(); ++index) {
        const auto number = std::to_string(index);
        save_png(directory / ("gaussian_" + number + ".png"), pyramid.gaussian[index]);
        save_float_image(directory / ("gaussian_" + number + ".pfm"), pyramid.gaussian[index]);
        save_float_image(directory / ("laplacian_" + number + ".pfm"), pyramid.laplacian[index]);
        Image preview = pyramid.laplacian[index];
        if (index + 1 < pyramid.laplacian.size())
            for (float &sample : preview.pixels)
                sample = 0.5f + 2.0f * sample;
        save_png(directory / ("laplacian_" + number + ".png"), preview);
    }
    save_overview(directory / "overview.png", pyramid);
}

} // namespace stitch
