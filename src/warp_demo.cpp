#include "stitch/warp_demo.hpp"
#include "stitch/image_io.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace stitch {
namespace {
Image resize_preview(const Image &source, int maximum) {
    const double scale = std::min(1.0, double(maximum) / std::max(source.width, source.height));
    if (scale == 1)
        return source;
    const int width = std::max(1, int(std::lround(source.width * scale)));
    const int height = std::max(1, int(std::lround(source.height * scale)));
    Image result(width, height, 3);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            const double sx =
                std::clamp((x + .5) * source.width / width - .5, 0.0, double(source.width - 1));
            const double sy =
                std::clamp((y + .5) * source.height / height - .5, 0.0, double(source.height - 1));
            const int left = int(sx), top = int(sy), right = std::min(left + 1, source.width - 1),
                      bottom = std::min(top + 1, source.height - 1);
            const double fx = sx - left, fy = sy - top;
            for (int c = 0; c < 3; ++c)
                result(x, y, c) = float(
                    (1 - fy) * ((1 - fx) * source(left, top, c) + fx * source(right, top, c)) +
                    fy * ((1 - fx) * source(left, bottom, c) + fx * source(right, bottom, c)));
        }
    return result;
}

void protect_output(const std::filesystem::path &output,
                    const std::vector<std::filesystem::path> &inputs) {
    if (std::filesystem::is_symlink(output))
        throw std::invalid_argument("Demo output must not be a symbolic link");
    for (const auto &input : inputs) {
        if (std::filesystem::weakly_canonical(output) == std::filesystem::weakly_canonical(input) ||
            (std::filesystem::exists(output) && std::filesystem::equivalent(output, input)))
            throw std::invalid_argument("Demo output aliases an input image");
    }
}

std::string json_string(const std::string &value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\')
            out << '\\' << c;
        else if (c < 32)
            out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c)
                << std::dec;
        else
            out << c;
    }
    out << '"';
    return out.str();
}
} // namespace

void run_warp_demo(const std::filesystem::path &directory,
                   const std::vector<std::filesystem::path> &paths, const StitchOptions &options,
                   int max_side) {
    if (paths.size() < 2 || paths.size() > 32 || max_side < 64 || max_side > 8192)
        throw std::invalid_argument("Warp demo needs 2..32 images and max-side 64..8192");
    if (options.backend == Backend::cuda && !cuda_available())
        throw std::runtime_error("CUDA backend is unavailable");
    // Check every reserved name before writing anything, including hard-link aliases.
    for (const auto &name : {"overview.png", "overlay.png", "warp.json"})
        protect_output(directory / name, paths);
    for (int index = 0; index < 32; ++index)
        for (const auto &prefix : {"input_", "warped_", "coverage_"})
            protect_output(directory / (prefix + std::to_string(index) + ".png"), paths);
    std::vector<Image> inputs;
    std::vector<std::pair<int, int>> original_sizes, dimensions;
    for (const auto &path : paths) {
        const auto original = load_image(path);
        original_sizes.emplace_back(original.width, original.height);
        inputs.push_back(resize_preview(original, max_side));
        dimensions.emplace_back(inputs.back().width, inputs.back().height);
    }
    const auto registration = register_images(inputs, options);
    const auto canvas =
        canvas_bounds(dimensions, registration.image_to_anchor, options.max_canvas_pixels);
    Image overlay(canvas.width, canvas.height, 3);
    std::vector<Image> previews;
    double max_error = 0, weight_error = 0;
    std::size_t coverage_errors = 0;
    std::filesystem::create_directories(directory);
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        const auto &matrix = registration.image_to_anchor[index];
        auto layer = options.backend == Backend::cuda
                         ? warp_layer_cuda(inputs[index], matrix, canvas, nullptr, options.threads)
                         : warp_layer(inputs[index], matrix, canvas, options.threads);
        if (options.backend == Backend::cuda) {
            const auto reference = warp_layer(inputs[index], matrix, canvas, options.threads);
            for (std::size_t p = 0; p < layer.image.pixels.size(); ++p)
                max_error = std::max(
                    max_error, std::abs(double(layer.image.pixels[p]) - reference.image.pixels[p]));
            for (std::size_t p = 0; p < layer.coverage.pixels.size(); ++p) {
                coverage_errors += layer.coverage.pixels[p] != reference.coverage.pixels[p];
                const double delta =
                    std::abs(double(layer.weight.pixels[p]) - reference.weight.pixels[p]);
                weight_error = std::max(weight_error,
                                        delta / std::max(1.0, double(reference.weight.pixels[p])));
            }
            if (max_error > 2e-5 || weight_error > 2e-5 || coverage_errors)
                throw std::runtime_error("Warp demo CPU/GPU verification failed");
        }
        Image coverage(canvas.width, canvas.height, 3);
        for (std::size_t p = 0; p < layer.coverage.pixels.size(); ++p) {
            const bool valid = layer.coverage.pixels[p] != 0;
            for (int c = 0; c < 3; ++c) {
                coverage.pixels[p * 3 + c] = valid ? 1.0f : 0.0f;
                if (valid)
                    overlay.pixels[p * 3 + c] = layer.image.pixels[p * 3 + c];
                else
                    layer.image.pixels[p * 3 + c] = 0;
            }
        }
        const auto number = std::to_string(index);
        save_png(directory / ("input_" + number + ".png"), inputs[index]);
        save_png(directory / ("warped_" + number + ".png"), layer.image);
        save_png(directory / ("coverage_" + number + ".png"), coverage);
        previews.push_back(resize_preview(layer.image, 380));
    }
    save_png(directory / "overlay.png", overlay);
    save_warp_overview(directory / "overview.png", inputs, previews, overlay);
    std::ofstream report(directory / "warp.json");
    report << std::setprecision(12) << "{\n  \"kind\": \"warp_only\", \"blending\": false,\n"
           << "  \"backend\": \"" << (options.backend == Backend::cuda ? "cuda" : "cpu") << "\",\n"
           << "  \"width\": " << canvas.width << ", \"height\": " << canvas.height
           << ", \"origin_x\": " << canvas.origin_x << ", \"origin_y\": " << canvas.origin_y
           << ",\n"
           << "  \"max_side\": " << max_side << ", \"overlay\": \"last_covered_image_wins\",\n"
           << "  \"cpu_reference_checked\": "
           << (options.backend == Backend::cuda ? "true" : "false") << ",\n"
           << "  \"max_image_error\": " << max_error
           << ", \"max_relative_weight_error\": " << weight_error
           << ", \"coverage_mismatches\": " << coverage_errors << ",\n  \"images\": [\n";
    for (std::size_t i = 0; i < paths.size(); ++i) {
        report << "    {\"index\": " << i
               << ", \"source\": " << json_string(paths[i].generic_string())
               << ", \"original_width\": " << original_sizes[i].first
               << ", \"original_height\": " << original_sizes[i].second
               << ", \"width\": " << inputs[i].width << ", \"height\": " << inputs[i].height
               << ", \"to_anchor\": [";
        for (int k = 0; k < 9; ++k)
            report << (k ? "," : "") << registration.image_to_anchor[i][k];
        report << "]}" << (i + 1 == paths.size() ? "\n" : ",\n");
    }
    report << "  ]\n}\n";
    report.close();
    if (!report)
        throw std::runtime_error("Failed writing warp report");
    std::cout << "Saved warp-only demo " << directory << " (" << canvas.width << 'x'
              << canvas.height << ")\n"
              << "CPU/GPU max image error " << max_error << ", coverage mismatches "
              << coverage_errors << '\n';
}
} // namespace stitch
