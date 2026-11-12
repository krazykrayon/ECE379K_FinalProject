// demo_features.cpp -- Multicore CPU Feature Detection & Matching Demo on Real Photos
//
// Assigned Task (Dowon / Aiden Lee):
//   "Builds and tests the multicore CPU feature detection and matching pipeline (Oct 22).
//    Orchestrates benchmarking suite (Nov 10)."
//
// Loads real overlapping photographs (default: data/external/opencv-boat/boat1..3.jpg),
// executes the native C++20 multicore multiscale Harris + 128-D RootSIFT feature
// detection and mutual nearest-neighbor ratio matching pipeline, validates bit-exact
// serial vs. multicore parity, evaluates geometric inliers, and writes visual PNG/JPG
// demonstrations:
//   - boat1_keypoints.{png,jpg}       Multiscale Harris keypoints + orientations on boat1
//   - boat2_keypoints.{png,jpg}       Multiscale Harris keypoints + orientations on boat2
//   - boat3_keypoints.{png,jpg}       Multiscale Harris keypoints + orientations on boat3
//   - matches_boat1_boat2.{png,jpg}   Side-by-side feature correspondences (boat1 <-> boat2)
//   - matches_boat2_boat3.{png,jpg}   Side-by-side feature correspondences (boat2 <-> boat3)
//   - matches_boat1_boat3.{png,jpg}   Side-by-side feature correspondences (boat1 <-> boat3)
//   - features_overview.{png,jpg}     Stacked multi-row overview figure for presentation
//   - feature_demo_report.json        Full quantitative diagnostics and stage timings

#include "stitch/features.hpp"
#include "stitch/homography.hpp"
#include "stitch/image.hpp"
#include "stitch/io.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Color {
    float r, g, b;
};

// Distinct palette for the 6 sqrt(2)-spaced pyramid scale levels (L0..L5)
constexpr std::array<Color, 6> kScalePalette = {{
    {0.00f, 0.90f, 1.00f}, // L0 (finest): Cyan
    {0.15f, 0.95f, 0.25f}, // L1: Lime Green
    {1.00f, 0.92f, 0.10f}, // L2: Yellow
    {1.00f, 0.55f, 0.05f}, // L3: Orange
    {0.95f, 0.20f, 0.85f}, // L4: Magenta
    {1.00f, 0.15f, 0.20f}  // L5 (coarsest): Red
}};

int scale_to_level_index(double scale, int width, int height) {
    const double base = std::min(1.0, 1600.0 / std::max(width, height));
    const double base_sx = 1.0 / base;
    const double ratio = std::max(1.0, scale / base_sx);
    const int idx = static_cast<int>(std::lround(std::log(ratio) / std::log(std::sqrt(2.0))));
    return std::clamp(idx, 0, 5);
}

void put_pixel(stitch::Image& img, int x, int y, Color c, float alpha = 1.0f) {
    if (x < 0 || y < 0 || x >= img.width || y >= img.height) return;
    img(x, y, 0) = (1.0f - alpha) * img(x, y, 0) + alpha * c.r;
    img(x, y, 1) = (1.0f - alpha) * img(x, y, 1) + alpha * c.g;
    img(x, y, 2) = (1.0f - alpha) * img(x, y, 2) + alpha * c.b;
}

void fill_rect(stitch::Image& img, int x0, int y0, int w, int h, Color c, float alpha = 1.0f) {
    const int x1 = std::min(img.width, x0 + w);
    const int y1 = std::min(img.height, y0 + h);
    x0 = std::max(0, x0);
    y0 = std::max(0, y0);
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            put_pixel(img, x, y, c, alpha);
        }
    }
}

void draw_line(stitch::Image& img, double x0, double y0, double x1, double y1,
               Color c, int thickness = 1, float alpha = 0.85f) {
    const double dx = x1 - x0;
    const double dy = y1 - y0;
    const int steps = std::max(1, static_cast<int>(std::ceil(std::hypot(dx, dy))));
    for (int s = 0; s <= steps; ++s) {
        const double t = static_cast<double>(s) / steps;
        const int px = static_cast<int>(std::lround(x0 + t * dx));
        const int py = static_cast<int>(std::lround(y0 + t * dy));
        for (int oy = -thickness / 2; oy <= thickness / 2; ++oy) {
            for (int ox = -thickness / 2; ox <= thickness / 2; ++ox) {
                put_pixel(img, px + ox, py + oy, c, alpha);
            }
        }
    }
}

void draw_circle(stitch::Image& img, double cx, double cy, double radius,
                 Color c, int thickness = 2) {
    const int r_in = std::max(1, static_cast<int>(std::lround(radius)));
    const int r_out = r_in + std::max(1, thickness - 1);
    const int ix = static_cast<int>(std::lround(cx));
    const int iy = static_cast<int>(std::lround(cy));
    for (int dy = -r_out; dy <= r_out; ++dy) {
        for (int dx = -r_out; dx <= r_out; ++dx) {
            const int d2 = dx * dx + dy * dy;
            if (d2 >= (r_in - 1) * (r_in - 1) && d2 <= r_out * r_out) {
                put_pixel(img, ix + dx, iy + dy, c, 0.95f);
            }
        }
    }
}

// Compact 5x7 ASCII bitmap font for clean, dependency-free labels on output images
const std::uint8_t* glyph_5x7(char ch) {
    static const std::uint8_t space[7] = {0,0,0,0,0,0,0};
    if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    switch (ch) {
        case 'A': { static const std::uint8_t g[7]={0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}; return g; }
        case 'B': { static const std::uint8_t g[7]={0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}; return g; }
        case 'C': { static const std::uint8_t g[7]={0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}; return g; }
        case 'D': { static const std::uint8_t g[7]={0x1E,0x11,0x11,0x11,0x11,0x11,0x1E}; return g; }
        case 'E': { static const std::uint8_t g[7]={0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}; return g; }
        case 'F': { static const std::uint8_t g[7]={0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}; return g; }
        case 'G': { static const std::uint8_t g[7]={0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}; return g; }
        case 'H': { static const std::uint8_t g[7]={0x11,0x11,0x11,0x1F,0x11,0x11,0x11}; return g; }
        case 'I': { static const std::uint8_t g[7]={0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}; return g; }
        case 'J': { static const std::uint8_t g[7]={0x07,0x02,0x02,0x02,0x02,0x12,0x0C}; return g; }
        case 'K': { static const std::uint8_t g[7]={0x11,0x12,0x14,0x18,0x14,0x12,0x11}; return g; }
        case 'L': { static const std::uint8_t g[7]={0x10,0x10,0x10,0x10,0x10,0x10,0x1F}; return g; }
        case 'M': { static const std::uint8_t g[7]={0x11,0x1B,0x15,0x15,0x11,0x11,0x11}; return g; }
        case 'N': { static const std::uint8_t g[7]={0x11,0x19,0x15,0x13,0x11,0x11,0x11}; return g; }
        case 'O': { static const std::uint8_t g[7]={0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}; return g; }
        case 'P': { static const std::uint8_t g[7]={0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}; return g; }
        case 'Q': { static const std::uint8_t g[7]={0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}; return g; }
        case 'R': { static const std::uint8_t g[7]={0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}; return g; }
        case 'S': { static const std::uint8_t g[7]={0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}; return g; }
        case 'T': { static const std::uint8_t g[7]={0x1F,0x04,0x04,0x04,0x04,0x04,0x04}; return g; }
        case 'U': { static const std::uint8_t g[7]={0x11,0x11,0x11,0x11,0x11,0x11,0x0E}; return g; }
        case 'V': { static const std::uint8_t g[7]={0x11,0x11,0x11,0x11,0x11,0x0A,0x04}; return g; }
        case 'W': { static const std::uint8_t g[7]={0x11,0x11,0x11,0x15,0x15,0x1B,0x11}; return g; }
        case 'X': { static const std::uint8_t g[7]={0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}; return g; }
        case 'Y': { static const std::uint8_t g[7]={0x11,0x11,0x0A,0x04,0x04,0x04,0x04}; return g; }
        case 'Z': { static const std::uint8_t g[7]={0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}; return g; }
        case '0': { static const std::uint8_t g[7]={0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}; return g; }
        case '1': { static const std::uint8_t g[7]={0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}; return g; }
        case '2': { static const std::uint8_t g[7]={0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}; return g; }
        case '3': { static const std::uint8_t g[7]={0x1F,0x02,0x04,0x06,0x01,0x11,0x0E}; return g; }
        case '4': { static const std::uint8_t g[7]={0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}; return g; }
        case '5': { static const std::uint8_t g[7]={0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}; return g; }
        case '6': { static const std::uint8_t g[7]={0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}; return g; }
        case '7': { static const std::uint8_t g[7]={0x1F,0x01,0x02,0x04,0x08,0x08,0x08}; return g; }
        case '8': { static const std::uint8_t g[7]={0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}; return g; }
        case '9': { static const std::uint8_t g[7]={0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}; return g; }
        case ':': { static const std::uint8_t g[7]={0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00}; return g; }
        case '.': { static const std::uint8_t g[7]={0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}; return g; }
        case ',': { static const std::uint8_t g[7]={0x00,0x00,0x00,0x00,0x04,0x04,0x08}; return g; }
        case '-': { static const std::uint8_t g[7]={0x00,0x00,0x00,0x1F,0x00,0x00,0x00}; return g; }
        case '+': { static const std::uint8_t g[7]={0x00,0x04,0x04,0x1F,0x04,0x04,0x00}; return g; }
        case '/': { static const std::uint8_t g[7]={0x01,0x02,0x02,0x04,0x08,0x08,0x10}; return g; }
        case '%': { static const std::uint8_t g[7]={0x19,0x19,0x02,0x04,0x08,0x13,0x13}; return g; }
        case '(': { static const std::uint8_t g[7]={0x02,0x04,0x08,0x08,0x08,0x04,0x02}; return g; }
        case ')': { static const std::uint8_t g[7]={0x08,0x04,0x02,0x02,0x02,0x04,0x08}; return g; }
        case '=': { static const std::uint8_t g[7]={0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}; return g; }
        case '<': { static const std::uint8_t g[7]={0x02,0x04,0x08,0x10,0x08,0x04,0x02}; return g; }
        case '>': { static const std::uint8_t g[7]={0x08,0x04,0x02,0x01,0x02,0x04,0x08}; return g; }
        default: return space;
    }
}

void draw_text(stitch::Image& img, int x, int y, const std::string& text,
               Color fg, int scale = 2) {
    int cx = x;
    for (char ch : text) {
        const std::uint8_t* g = glyph_5x7(ch);
        for (int row = 0; row < 7; ++row) {
            for (int col = 0; col < 5; ++col) {
                if ((g[row] >> (4 - col)) & 1) {
                    fill_rect(img, cx + col * scale, y + row * scale, scale, scale, fg, 1.0f);
                }
            }
        }
        cx += 6 * scale;
    }
}

stitch::Image resize_bilinear(const stitch::Image& src, int dst_w, int dst_h) {
    stitch::Image dst(dst_w, dst_h, 3);
    for (int y = 0; y < dst_h; ++y) {
        const double sy = std::clamp((y + 0.5) * src.height / dst_h - 0.5, 0.0, double(src.height - 1));
        const int y0 = static_cast<int>(sy), y1 = std::min(y0 + 1, src.height - 1);
        const double fy = sy - y0;
        for (int x = 0; x < dst_w; ++x) {
            const double sx = std::clamp((x + 0.5) * src.width / dst_w - 0.5, 0.0, double(src.width - 1));
            const int x0 = static_cast<int>(sx), x1 = std::min(x0 + 1, src.width - 1);
            const double fx = sx - x0;
            for (int c = 0; c < 3; ++c) {
                dst(x, y, c) = static_cast<float>(
                    (1.0 - fy) * ((1.0 - fx) * src(x0, y0, c) + fx * src(x1, y0, c)) +
                    fy * ((1.0 - fx) * src(x0, y1, c) + fx * src(x1, y1, c)));
            }
        }
    }
    return dst;
}

stitch::Image render_keypoints_image(const stitch::Image& src,
                                     const std::vector<stitch::Feature>& features,
                                     const std::string& title,
                                     int target_width = 1296) {
    const double s = static_cast<double>(target_width) / src.width;
    const int target_height = std::max(1, static_cast<int>(std::lround(src.height * s)));
    const int banner_h = 44;
    stitch::Image scaled = resize_bilinear(src, target_width, target_height);
    stitch::Image canvas(target_width, target_height + banner_h, 3, 0.10f);

    for (int y = 0; y < target_height; ++y) {
        for (int x = 0; x < target_width; ++x) {
            for (int c = 0; c < 3; ++c) canvas(x, y + banner_h, c) = scaled(x, y, c);
        }
    }

    for (const auto& f : features) {
        const int lvl = scale_to_level_index(f.scale, src.width, src.height);
        const Color col = kScalePalette[static_cast<std::size_t>(lvl)];
        const double cx = f.x * s;
        const double cy = f.y * s + banner_h;
        const double rad = std::clamp(3.0 * std::pow(1.3, lvl), 3.0, 14.0);
        draw_circle(canvas, cx, cy, rad, col, 2);
        const double ex = cx + rad * std::cos(f.angle);
        const double ey = cy + rad * std::sin(f.angle);
        draw_line(canvas, cx, cy, ex, ey, col, 1, 0.90f);
    }

    fill_rect(canvas, 0, 0, target_width, banner_h, {0.08f, 0.09f, 0.12f}, 1.0f);
    draw_text(canvas, 14, 14, title, {1.0f, 1.0f, 1.0f}, 2);

    // Draw scale legend on the right of the banner (only if wide enough, or compact if narrow)
    if (target_width >= 960) {
        int lx = target_width - 350;
        for (int l = 0; l < 6; ++l) {
            fill_rect(canvas, lx, 14, 14, 14, kScalePalette[static_cast<std::size_t>(l)], 1.0f);
            draw_text(canvas, lx + 18, 14, "L" + std::to_string(l), {0.9f, 0.9f, 0.9f}, 2);
            lx += 56;
        }
    } else {
        int lx = target_width - 176;
        for (int l = 0; l < 6; ++l) {
            fill_rect(canvas, lx, 16, 10, 10, kScalePalette[static_cast<std::size_t>(l)], 1.0f);
            draw_text(canvas, lx + 12, 17, "L" + std::to_string(l), {0.9f, 0.9f, 0.9f}, 1);
            lx += 28;
        }
    }
    return canvas;
}

stitch::Image render_matches_image(const stitch::Image& img_a,
                                   const stitch::Image& img_b,
                                   const std::vector<stitch::FeatureMatch>& matches,
                                   const std::set<std::size_t>& inlier_indices,
                                   const std::string& header_text,
                                   int panel_width = 960) {
    const double sa = static_cast<double>(panel_width) / img_a.width;
    const int ha = std::max(1, static_cast<int>(std::lround(img_a.height * sa)));
    const double sb = static_cast<double>(panel_width) / img_b.width;
    const int hb = std::max(1, static_cast<int>(std::lround(img_b.height * sb)));
    const int gap = 12;
    const int banner_h = 46;
    const int total_w = panel_width * 2 + gap;
    const int total_h = std::max(ha, hb) + banner_h;

    stitch::Image small_a = resize_bilinear(img_a, panel_width, ha);
    stitch::Image small_b = resize_bilinear(img_b, panel_width, hb);
    stitch::Image canvas(total_w, total_h, 3, 0.12f);

    for (int y = 0; y < ha; ++y)
        for (int x = 0; x < panel_width; ++x)
            for (int c = 0; c < 3; ++c) canvas(x, y + banner_h, c) = small_a(x, y, c);

    for (int y = 0; y < hb; ++y)
        for (int x = 0; x < panel_width; ++x)
            for (int c = 0; c < 3; ++c) canvas(x + panel_width + gap, y + banner_h, c) = small_b(x, y, c);

    // Draw outliers first (red), then inliers on top (green)
    for (std::size_t i = 0; i < matches.size(); ++i) {
        if (inlier_indices.count(i)) continue;
        const auto& m = matches[i];
        const double x0 = m.ax * sa, y0 = m.ay * sa + banner_h;
        const double x1 = m.bx * sb + panel_width + gap, y1 = m.by * sb + banner_h;
        draw_line(canvas, x0, y0, x1, y1, {1.0f, 0.22f, 0.22f}, 1, 0.45f);
        draw_circle(canvas, x0, y0, 3.0, {1.0f, 0.22f, 0.22f}, 1);
        draw_circle(canvas, x1, y1, 3.0, {1.0f, 0.22f, 0.22f}, 1);
    }
    for (std::size_t i = 0; i < matches.size(); ++i) {
        if (!inlier_indices.count(i)) continue;
        const auto& m = matches[i];
        const double x0 = m.ax * sa, y0 = m.ay * sa + banner_h;
        const double x1 = m.bx * sb + panel_width + gap, y1 = m.by * sb + banner_h;
        draw_line(canvas, x0, y0, x1, y1, {0.15f, 0.95f, 0.35f}, 2, 0.72f);
        draw_circle(canvas, x0, y0, 3.5, {0.10f, 1.0f, 0.85f}, 2);
        draw_circle(canvas, x1, y1, 3.5, {0.10f, 1.0f, 0.85f}, 2);
    }

    fill_rect(canvas, 0, 0, total_w, banner_h, {0.08f, 0.09f, 0.12f}, 1.0f);
    draw_text(canvas, 14, 15, header_text, {1.0f, 1.0f, 1.0f}, 2);

    // Legend on right side of banner
    const int lx = std::max(14, total_w - 340);
    fill_rect(canvas, lx, 15, 14, 14, {0.15f, 0.95f, 0.35f}, 1.0f);
    draw_text(canvas, lx + 20, 15, "INLIER", {0.9f, 0.95f, 0.9f}, 2);
    fill_rect(canvas, lx + 130, 15, 14, 14, {1.0f, 0.22f, 0.22f}, 1.0f);
    draw_text(canvas, lx + 150, 15, "OUTLIER", {0.95f, 0.9f, 0.9f}, 2);

    return canvas;
}

stitch::Image hconcat_images(const std::vector<stitch::Image>& imgs, int gap = 8) {
    int total_w = gap * (static_cast<int>(imgs.size()) - 1);
    int max_h = 0;
    for (const auto& m : imgs) {
        total_w += m.width;
        max_h = std::max(max_h, m.height);
    }
    stitch::Image out(total_w, max_h, 3, 0.12f);
    int x_off = 0;
    for (const auto& m : imgs) {
        for (int y = 0; y < m.height; ++y)
            for (int x = 0; x < m.width; ++x)
                for (int c = 0; c < 3; ++c) out(x_off + x, y, c) = m(x, y, c);
        x_off += m.width + gap;
    }
    return out;
}

stitch::Image vconcat_images(const std::vector<stitch::Image>& imgs, int gap = 10) {
    int max_w = 0;
    int total_h = gap * (static_cast<int>(imgs.size()) - 1);
    for (const auto& m : imgs) {
        max_w = std::max(max_w, m.width);
        total_h += m.height;
    }
    stitch::Image out(max_w, total_h, 3, 0.12f);
    int y_off = 0;
    for (const auto& m : imgs) {
        for (int y = 0; y < m.height; ++y)
            for (int x = 0; x < m.width; ++x)
                for (int c = 0; c < 3; ++c) out(x, y_off + y, c) = m(x, y, c);
        y_off += m.height + gap;
    }
    return out;
}

void save_both_png_and_jpg(const std::filesystem::path& out_dir,
                           const std::string& stem,
                           const stitch::Image& img) {
    std::filesystem::create_directories(out_dir);
    const auto png_path = out_dir / (stem + ".png");
    const auto jpg_path = out_dir / (stem + ".jpg");
    stitch::write_png(png_path, img);
    stitch::write_image_auto(jpg_path, img);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::vector<std::string> paths;
        std::filesystem::path out_dir = "out/cpu_features";
        int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        int max_features = 1500;
        double ratio = 0.75;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--out" && i + 1 < argc) out_dir = argv[++i];
            else if (arg == "--threads" && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
            else if (arg == "--max-features" && i + 1 < argc) max_features = std::max(16, std::atoi(argv[++i]));
            else if (arg == "--ratio" && i + 1 < argc) ratio = std::atof(argv[++i]);
            else if (arg == "--help" || arg == "-h") {
                std::cout << "Usage: " << argv[0]
                          << " [img1 img2 ...] [--out DIR] [--threads N] [--max-features 1500] [--ratio 0.75]\n";
                return 0;
            } else {
                paths.push_back(arg);
            }
        }

        if (paths.empty()) {
            paths = {
                "data/external/opencv-boat/boat1.jpg",
                "data/external/opencv-boat/boat2.jpg",
                "data/external/opencv-boat/boat3.jpg"
            };
        }
        if (paths.size() < 2) {
            std::cerr << "Please supply at least 2 overlapping images.\n";
            return 1;
        }

        std::cout << "================================================================================\n";
        std::cout << " Multicore CPU Feature Detection & Matching Demo (ECE379K - Dowon Lee)\n";
        std::cout << "================================================================================\n";
        std::cout << "Logical CPUs detected : " << std::thread::hardware_concurrency() << "\n";
        std::cout << "Active worker threads : " << threads << " (vs 1-thread serial baseline)\n";
        std::cout << "Max features / image  : " << max_features << ", Lowe ratio threshold: " << ratio << "\n\n";

        std::vector<stitch::Image> images;
        for (const auto& p : paths) {
            images.push_back(stitch::read_image_auto(p));
            std::cout << "Loaded " << p << " (" << images.back().width << "x" << images.back().height
                      << ", " << std::fixed << std::setprecision(2)
                      << (images.back().width * images.back().height / 1e6) << " MP)\n";
        }
        std::cout << "\n";

        // 1. Run 1-thread baseline & N-thread parallel feature detection and verify bit-exact parity
        std::vector<std::vector<stitch::Feature>> features_mt(images.size());
        std::vector<stitch::FeatureDetectionTimings> detect_mt_times(images.size());
        std::vector<stitch::FeatureDetectionTimings> detect_1t_times(images.size());

        std::cout << "--- Stage 1: Multiscale Harris + 128-D RootSIFT Feature Detection ---\n";
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto feat_1t = stitch::detect_features_timed(images[i], max_features, 1, &detect_1t_times[i]);
            features_mt[i] = stitch::detect_features_timed(images[i], max_features, threads, &detect_mt_times[i]);

            // Verify bit-exact parity between 1-thread and N-thread execution
            if (feat_1t.size() != features_mt[i].size()) {
                throw std::runtime_error("Thread parity failure: feature count mismatch");
            }
            for (std::size_t k = 0; k < feat_1t.size(); ++k) {
                if (feat_1t[k].x != features_mt[i][k].x ||
                    feat_1t[k].y != features_mt[i][k].y ||
                    feat_1t[k].angle != features_mt[i][k].angle ||
                    feat_1t[k].descriptor != features_mt[i][k].descriptor) {
                    throw std::runtime_error("Thread parity failure: descriptor mismatch at feature " + std::to_string(k));
                }
            }

            const auto& tm = detect_mt_times[i];
            const double speedup = detect_1t_times[i].total_ms / std::max(1e-6, tm.total_ms);
            std::cout << "  Image " << i << " (" << std::filesystem::path(paths[i]).filename().string() << "): "
                      << features_mt[i].size() << " features across " << tm.levels_built << " scales "
                      << "[L0..L5: ";
            for (int l = 0; l < tm.levels_built; ++l) {
                if (l) std::cout << "/";
                std::cout << tm.level_selected_counts[static_cast<std::size_t>(l)];
            }
            std::cout << "]\n    1-thread: " << std::fixed << std::setprecision(2) << detect_1t_times[i].total_ms
                      << " ms | " << threads << "-thread: " << tm.total_ms << " ms (" << speedup << "x speedup)"
                      << " [gray=" << tm.grayscale_norm_ms << "ms, harris=" << tm.pyramid_harris_ms
                      << "ms, desc=" << tm.descriptor_ms << "ms] | Parity: BIT-EXACT\n";
        }
        std::cout << "\n";

        // 2. Pairwise Feature Matching & Geometric Inlier Verification
        struct PairDemoResult {
            std::size_t a, b;
            std::vector<stitch::FeatureMatch> matches;
            stitch::FeatureMatchTimings match_1t;
            stitch::FeatureMatchTimings match_mt;
            stitch::HomographyEstimate homography;
            std::set<std::size_t> inlier_set;
        };
        std::vector<PairDemoResult> pair_results;

        std::cout << "--- Stage 2: Mutual Nearest-Neighbor + Lowe Ratio Matching & Inlier Check ---\n";
        for (std::size_t a = 0; a < images.size(); ++a) {
            for (std::size_t b = a + 1; b < images.size(); ++b) {
                PairDemoResult pr;
                pr.a = a;
                pr.b = b;
                const auto m_1t = stitch::match_features_timed(features_mt[a], features_mt[b], ratio, 1, &pr.match_1t);
                pr.matches = stitch::match_features_timed(features_mt[a], features_mt[b], ratio, threads, &pr.match_mt);

                if (m_1t.size() != pr.matches.size()) {
                    throw std::runtime_error("Thread parity failure: match count mismatch");
                }
                for (std::size_t k = 0; k < m_1t.size(); ++k) {
                    if (m_1t[k].ax != pr.matches[k].ax || m_1t[k].bx != pr.matches[k].bx ||
                        m_1t[k].distance != pr.matches[k].distance) {
                        throw std::runtime_error("Thread parity failure: match entry mismatch");
                    }
                }

                if (pr.matches.size() >= 4) {
                    pr.homography = stitch::estimate_homography(pr.matches, 3.0, 2000, 379);
                    pr.homography = stitch::stabilize_registration(pr.matches, pr.homography, 3.0);
                    for (std::size_t idx : pr.homography.inliers) pr.inlier_set.insert(idx);
                }

                const double speedup = pr.match_1t.total_ms / std::max(1e-6, pr.match_mt.total_ms);
                const double inlier_pct = pr.matches.empty() ? 0.0 : (100.0 * pr.homography.inliers.size() / pr.matches.size());
                std::cout << "  Pair (" << a << "," << b << ") "
                          << std::filesystem::path(paths[a]).stem().string() << " <-> "
                          << std::filesystem::path(paths[b]).stem().string() << ": "
                          << pr.matches.size() << " mutual matches (from " << pr.match_mt.forward_passed_ratio
                          << " forward ratio matches), " << pr.homography.inliers.size() << " RANSAC inliers ("
                          << std::fixed << std::setprecision(1) << inlier_pct << "%), RMSE="
                          << std::setprecision(2) << pr.homography.rmse << " px\n"
                          << "    1-thread: " << pr.match_1t.total_ms << " ms | " << threads << "-thread: "
                          << pr.match_mt.total_ms << " ms (" << speedup << "x speedup) | Parity: BIT-EXACT\n";
                pair_results.push_back(std::move(pr));
            }
        }
        std::cout << "\n";

        // 3. Render & Save Visual PNG/JPG Outputs
        std::cout << "--- Stage 3: Rendering Keypoint & Match Visualizations (.png & .jpg) ---\n";
        std::vector<stitch::Image> kp_panels;
        for (std::size_t i = 0; i < images.size(); ++i) {
            const std::string stem = std::filesystem::path(paths[i]).stem().string();
            std::ostringstream title;
            title << stem << " : " << features_mt[i].size() << " HARRIS+ROOTSIFT KEYPOINTS ("
                  << std::fixed << std::setprecision(1) << detect_mt_times[i].total_ms << " MS)";
            auto vis = render_keypoints_image(images[i], features_mt[i], title.str(), 1296);
            save_both_png_and_jpg(out_dir, stem + "_keypoints", vis);
            std::cout << "  Wrote " << (out_dir / (stem + "_keypoints.png")).string() << " (+ .jpg)\n";
            std::ostringstream short_title;
            short_title << stem << ": " << features_mt[i].size() << " KEYPOINTS ("
                        << std::fixed << std::setprecision(1) << detect_mt_times[i].total_ms << " MS)";
            kp_panels.push_back(render_keypoints_image(images[i], features_mt[i], short_title.str(), 640));
        }

        std::vector<stitch::Image> match_panels;
        for (const auto& pr : pair_results) {
            const std::string sa = std::filesystem::path(paths[pr.a]).stem().string();
            const std::string sb = std::filesystem::path(paths[pr.b]).stem().string();
            const double pct = pr.matches.empty() ? 0.0 : (100.0 * pr.homography.inliers.size() / pr.matches.size());
            std::ostringstream hdr;
            hdr << sa << " <-> " << sb << " : " << pr.matches.size() << " MATCHES, "
                << pr.homography.inliers.size() << " INLIERS (" << std::fixed << std::setprecision(1) << pct
                << "%), RMSE=" << std::setprecision(2) << pr.homography.rmse << " PX";
            auto mvis = render_matches_image(images[pr.a], images[pr.b], pr.matches, pr.inlier_set, hdr.str(), 960);
            const std::string name = "matches_" + sa + "_" + sb;
            save_both_png_and_jpg(out_dir, name, mvis);
            std::cout << "  Wrote " << (out_dir / (name + ".png")).string() << " (+ .jpg)\n";
            match_panels.push_back(std::move(mvis));
        }

        // Build stacked overview montage (paralleling pyramids_overview.png in laplacian branch)
        std::vector<stitch::Image> overview_rows;
        overview_rows.push_back(hconcat_images(kp_panels, 8));
        if (!match_panels.empty()) overview_rows.push_back(match_panels.front());
        if (match_panels.size() >= 3) overview_rows.push_back(match_panels.back());
        else if (match_panels.size() == 2) overview_rows.push_back(match_panels[1]);
        auto overview = vconcat_images(overview_rows, 10);
        save_both_png_and_jpg(out_dir, "features_overview", overview);
        std::cout << "  Wrote " << (out_dir / "features_overview.png").string() << " (+ .jpg)\n";

        // Write JSON report
        const auto json_path = out_dir / "feature_demo_report.json";
        std::ofstream jf(json_path);
        jf << std::fixed << std::setprecision(4);
        jf << "{\n  \"logical_cpus\": " << std::thread::hardware_concurrency()
           << ",\n  \"threads_used\": " << threads
           << ",\n  \"max_features\": " << max_features
           << ",\n  \"ratio_threshold\": " << ratio
           << ",\n  \"bit_exact_thread_parity\": true,\n  \"images\": [\n";
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto& tm = detect_mt_times[i];
            jf << "    {\"path\": \"" << paths[i] << "\", \"width\": " << images[i].width
               << ", \"height\": " << images[i].height << ", \"features\": " << features_mt[i].size()
               << ", \"levels\": " << tm.levels_built
               << ", \"serial_ms\": " << detect_1t_times[i].total_ms
               << ", \"parallel_ms\": " << tm.total_ms
               << ", \"speedup\": " << (detect_1t_times[i].total_ms / std::max(1e-6, tm.total_ms))
               << ", \"grayscale_norm_ms\": " << tm.grayscale_norm_ms
               << ", \"pyramid_harris_ms\": " << tm.pyramid_harris_ms
               << ", \"descriptor_ms\": " << tm.descriptor_ms << "}"
               << (i + 1 < images.size() ? "," : "") << "\n";
        }
        jf << "  ],\n  \"pairs\": [\n";
        for (std::size_t i = 0; i < pair_results.size(); ++i) {
            const auto& pr = pair_results[i];
            jf << "    {\"a\": " << pr.a << ", \"b\": " << pr.b
               << ", \"forward_ratio_matches\": " << pr.match_mt.forward_passed_ratio
               << ", \"mutual_matches\": " << pr.matches.size()
               << ", \"ransac_inliers\": " << pr.homography.inliers.size()
               << ", \"inlier_rmse_px\": " << pr.homography.rmse
               << ", \"serial_match_ms\": " << pr.match_1t.total_ms
               << ", \"parallel_match_ms\": " << pr.match_mt.total_ms
               << ", \"speedup\": " << (pr.match_1t.total_ms / std::max(1e-6, pr.match_mt.total_ms)) << "}"
               << (i + 1 < pair_results.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
        std::cout << "  Wrote " << json_path.string() << "\n";
        std::cout << "================================================================================\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error in demo_features: " << e.what() << "\n";
        return 1;
    }
}
