#include "stitch/image_io.hpp"
#include "stitch/pipeline.hpp"
#include "stitch/warp_demo.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using Clock = std::chrono::steady_clock;

struct Arguments {
    std::vector<std::string> files;
    std::map<std::string, std::string> values;

    Arguments(int argc, char **argv, const std::vector<std::string> &allowed) {
        for (int index = 2; index < argc; ++index) {
            const std::string argument = argv[index];
            if (argument.rfind("--", 0) != 0) {
                files.push_back(argument);
                continue;
            }
            if (std::find(allowed.begin(), allowed.end(), argument) == allowed.end())
                throw std::invalid_argument("Unknown option " + argument);
            if (index + 1 == argc || std::string(argv[index + 1]).rfind("--", 0) == 0)
                throw std::invalid_argument("Missing value for " + argument);
            if (!values.emplace(argument, argv[++index]).second)
                throw std::invalid_argument("Repeated option " + argument);
        }
    }

    std::string text(const std::string &option, const std::string &fallback) const {
        const auto found = values.find(option);
        return found == values.end() ? fallback : found->second;
    }

    int integer(const std::string &option, int fallback, int minimum, int maximum) const {
        const auto value = text(option, std::to_string(fallback));
        std::size_t used = 0;
        const int result = std::stoi(value, &used);
        if (used != value.size() || result < minimum || result > maximum)
            throw std::invalid_argument("Invalid value for " + option);
        return result;
    }
};

int default_threads() {
    return static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 8u));
}

stitch::Backend backend(const Arguments &args) {
    const auto name = args.text("--backend", "cpu");
    if (name == "cpu")
        return stitch::Backend::cpu;
    if (name == "cuda" && stitch::cuda_available())
        return stitch::Backend::cuda;
    if (name == "cuda")
        throw std::runtime_error("CUDA backend is unavailable");
    throw std::invalid_argument("Backend must be cpu or cuda");
}

void ensure_output_is_not_input(const std::filesystem::path &output, const std::string &input) {
    if (std::filesystem::is_symlink(output))
        throw std::invalid_argument("Output paths must not be symbolic links");
    const std::filesystem::path source(input);
    const bool same_name = std::filesystem::absolute(output).lexically_normal() ==
                           std::filesystem::absolute(source).lexically_normal();
    const bool same_file = std::filesystem::exists(output) && std::filesystem::exists(source) &&
                           std::filesystem::equivalent(output, source);
    if (same_name || same_file)
        throw std::invalid_argument("Choose an output path different from the input");
}

void write_report(const std::filesystem::path &path, const stitch::StitchResult &result,
                  double io_ms, const stitch::StitchOptions &options) {
    if (path.has_parent_path())
        std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path);
    if (!file)
        throw std::runtime_error("Cannot open report " + path.string());
    file << std::setprecision(10);
    file << "{\n  \"backend\": \"" << (options.backend == stitch::Backend::cuda ? "cuda" : "cpu")
         << "\", \"threads\": " << options.threads << ", \"levels\": " << options.levels
         << ", \"gpu_resident\": " << (options.backend == stitch::Backend::cuda && options.cuda_resident ? "true" : "false")
         << ", \"downstream_timing\": \""
         << (options.backend == stitch::Backend::cuda && options.cuda_resident ? "device_events" : "host_wall")
         << "\""
         << ",\n  \"width\": " << result.image.width << ", \"height\": " << result.image.height
         << ",\n  \"timings_ms\": {\n    \"file_io\": " << io_ms
         << ", \"pipeline\": " << result.total_ms
         << ", \"cuda_init\": " << result.cuda_init_ms
         << ",\n    \"features\": " << result.cpu.features_ms
         << ", \"matching\": " << result.cpu.matching_ms
         << ", \"homography\": " << result.cpu.homography_ms
         << ",\n    \"warp\": " << result.cpu.warp_ms
         << ", \"mask_preparation\": " << result.cpu.masks_ms
         << ", \"warp_upload\": " << result.gpu_warp.upload_ms
         << ", \"warp_kernel\": " << result.gpu_warp.kernel_ms
         << ", \"warp_download\": " << result.gpu_warp.download_ms
         << ",\n    \"blend_total\": " << result.blending.total_ms
         << ", \"pack\": " << result.blending.pack_ms
         << ", \"allocation\": " << result.blending.allocation_ms
         << ",\n    \"upload\": " << result.blending.upload_ms
         << ", \"gaussian\": " << result.blending.gaussian_ms
         << ", \"laplacian\": " << result.blending.laplacian_ms
         << ",\n    \"mix\": " << result.blending.mix_ms
         << ", \"reconstruct\": " << result.blending.reconstruct_ms
         << ", \"download\": " << result.blending.download_ms
         << ", \"host_wait\": " << result.blending.wait_ms << "\n  },\n  \"images\": [\n";
    for (std::size_t index = 0; index < result.registration.image_to_anchor.size(); ++index) {
        file << "    {\"index\": " << index
             << ", \"features\": " << result.registration.feature_counts[index]
             << ", \"to_anchor\": [";
        const auto &matrix = result.registration.image_to_anchor[index];
        for (std::size_t value = 0; value < matrix.size(); ++value) {
            if (value != 0)
                file << ',';
            file << matrix[value];
        }
        file << "]}" << (index + 1 < result.registration.image_to_anchor.size() ? "," : "") << '\n';
    }
    file << "  ],\n  \"pairs\": [\n";
    for (std::size_t index = 0; index < result.registration.pairs.size(); ++index) {
        const auto &pair = result.registration.pairs[index];
        file << "    {\"a\": " << pair.a << ", \"b\": " << pair.b
             << ", \"matches\": " << pair.matches << ", \"inliers\": " << pair.fit.inliers.size()
             << ", \"rmse_px\": " << pair.fit.rmse
             << ", \"accepted\": " << (pair.accepted ? "true" : "false") << "}"
             << (index + 1 < result.registration.pairs.size() ? "," : "") << '\n';
    }
    file << "  ]\n}\n";
    file.close();
    if (!file)
        throw std::runtime_error("Failed writing report " + path.string());
}

void stitch_command(const Arguments &args) {
    if (args.files.size() < 3 || args.files.size() > 33)
        throw std::invalid_argument("stitch requires output.png and 2 to 32 input photos");
    stitch::StitchOptions options;
    options.backend = backend(args);
    options.cuda_resident = args.integer("--gpu-resident", 1, 0, 1) != 0;
    options.threads = args.integer("--threads", default_threads(), 1, 256);
    options.levels = args.integer("--levels", 6, 1, 32);
    options.max_features = args.integer("--features", 1200, 16, 5000);
    options.max_canvas_pixels =
        static_cast<std::size_t>(args.integer("--max-mp", 40, 1, 200)) * 1000000;
    const std::filesystem::path output(args.files[0]);
    const auto report = args.text("--report", "");
    if (!report.empty())
        ensure_output_is_not_input(report, output.string());
    for (std::size_t index = 1; index < args.files.size(); ++index) {
        ensure_output_is_not_input(output, args.files[index]);
        if (!report.empty())
            ensure_output_is_not_input(report, args.files[index]);
    }

    auto start = Clock::now();
    std::vector<stitch::Image> images;
    for (std::size_t index = 1; index < args.files.size(); ++index)
        images.push_back(stitch::load_image(args.files[index]));
    double io_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    const auto result = stitch::stitch_images(images, options);
    start = Clock::now();
    stitch::save_png(output, result.image);
    io_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (!report.empty())
        write_report(report, result, io_ms, options);
    std::cout << "Saved " << output << " (" << result.image.width << 'x' << result.image.height
              << ")\n"
              << "Pipeline " << result.total_ms << " ms, image I/O " << io_ms << " ms";
    if (options.backend == stitch::Backend::cuda)
        std::cout << ", CUDA init " << result.cuda_init_ms << " ms";
    std::cout << '\n';
}

void pyramid_command(const Arguments &args) {
    if (args.files.size() != 2)
        throw std::invalid_argument("pyramid requires input image and output directory");
    const auto selected = backend(args);
    const int levels = args.integer("--levels", 8, 1, 32);
    const int threads = args.integer("--threads", default_threads(), 1, 256);
    const auto image = stitch::load_image(args.files[0]);
    const std::filesystem::path directory(args.files[1]);
    ensure_output_is_not_input(directory / "overview.png", args.files[0]);
    for (int index = 0; index < 32; ++index) {
        const auto number = std::to_string(index);
        for (const auto &name : {"gaussian_" + number + ".png", "gaussian_" + number + ".pfm",
                                 "laplacian_" + number + ".png", "laplacian_" + number + ".pfm"})
            ensure_output_is_not_input(directory / name, args.files[0]);
    }
    const auto result = selected == stitch::Backend::cuda
                            ? stitch::decompose_cuda(image, levels)
                            : stitch::decompose_cpu(image, levels, threads);
    stitch::save_pyramid(args.files[1], result);
    for (std::size_t level = 0; level < result.gaussian.size(); ++level)
        std::cout << level << "  " << result.gaussian[level].width << 'x'
                  << result.gaussian[level].height << '\n';
    std::cout << "Saved " << (std::filesystem::path(args.files[1]) / "overview.png") << '\n';
}

struct Error {
    double maximum = 0;
    double rmse = 0;
};

Error compare(const stitch::Image &expected, const stitch::Image &actual) {
    if (expected.width != actual.width || expected.height != actual.height ||
        expected.channels != actual.channels || expected.pixels.size() != actual.pixels.size())
        throw std::runtime_error("Backend output shape mismatch");
    Error error;
    for (std::size_t index = 0; index < expected.pixels.size(); ++index) {
        if (!std::isfinite(actual.pixels[index]))
            throw std::runtime_error("Nonfinite backend output");
        const double delta = double(expected.pixels[index]) - actual.pixels[index];
        error.maximum = std::max(error.maximum, std::abs(delta));
        error.rmse += delta * delta;
    }
    error.rmse = std::sqrt(error.rmse / expected.pixels.size());
    if (error.maximum > 2e-5)
        throw std::runtime_error("Backend reference comparison failed");
    return error;
}

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const auto middle = samples.size() / 2;
    return samples.size() % 2 == 1 ? samples[middle] : (samples[middle - 1] + samples[middle]) / 2;
}

void benchmark_command(const Arguments &args) {
    if (!args.files.empty())
        throw std::invalid_argument("benchmark takes named options");
    const auto size = args.text("--size", "1920x1080");
    std::istringstream dimensions(size);
    int width = 0, height = 0;
    char separator = 0;
    if (!(dimensions >> width >> separator >> height) || separator != 'x' || !dimensions.eof() ||
        width < 2 || height < 2 || width > 8192 || height > 8192)
        throw std::invalid_argument("Use --size WIDTHxHEIGHT with dimensions 2 through 8192");
    const int threads = args.integer("--threads", default_threads(), 1, 256);
    const int levels = args.integer("--levels", 6, 1, 32);
    const int runs = args.integer("--runs", 7, 1, 1000);
    const auto selected = args.text("--backend", "cpu");
    if (selected != "cpu" && selected != "cuda" && selected != "all")
        throw std::invalid_argument("Backend must be cpu, cuda, or all");
    if (selected != "cpu" && !stitch::cuda_available())
        throw std::runtime_error("CUDA backend unavailable");

    stitch::Image a(width, height, 3), b(width, height, 3), mask(width, height, 1);
    std::mt19937 random(379);
    for (std::size_t pixel = 0; pixel < mask.pixels.size(); ++pixel) {
        mask.pixels[pixel] = float(pixel % width) / (width - 1);
        for (int channel = 0; channel < 3; ++channel) {
            const float sample = float(random() % 65536) / 65535;
            a.pixels[pixel * 3 + channel] = sample;
            b.pixels[pixel * 3 + channel] = 0.8f * sample + 0.05f;
        }
    }
    const auto reference = stitch::blend_cpu(a, b, mask, levels, 1);
    std::vector<std::pair<std::string, int>> cases{{"cpu", 1}};
    if (threads != 1)
        cases.emplace_back("cpu", threads);
    if (selected != "cpu")
        cases.emplace_back("cuda", 1);
    std::cout
        << "backend,threads,width,height,levels,runs,median_ms,max_error,rmse,pack_ms,allocation_"
           "ms,upload_ms,gaussian_ms,laplacian_ms,mix_ms,reconstruct_ms,download_ms,host_wait_ms\n";
    for (const auto &[name, worker_count] : cases) {
        const auto run = [&](stitch::BlendTimings *timing) {
            if (name == "cuda")
                return stitch::blend_cuda(a, b, mask, levels, timing);
            return stitch::blend_cpu(a, b, mask, levels, worker_count, timing);
        };
        (void)run(nullptr);
        std::vector<double> wall, pack, allocation, upload, gaussian, laplacian, mix, reconstruct,
            download, wait;
        Error error;
        for (int iteration = 0; iteration < runs; ++iteration) {
            stitch::BlendTimings timing;
            const auto start = Clock::now();
            const auto output = run(&timing);
            wall.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            const auto current_error = compare(reference, output);
            error.maximum = std::max(error.maximum, current_error.maximum);
            error.rmse = std::max(error.rmse, current_error.rmse);
            pack.push_back(timing.pack_ms);
            allocation.push_back(timing.allocation_ms);
            upload.push_back(timing.upload_ms);
            gaussian.push_back(timing.gaussian_ms);
            laplacian.push_back(timing.laplacian_ms);
            mix.push_back(timing.mix_ms);
            reconstruct.push_back(timing.reconstruct_ms);
            download.push_back(timing.download_ms);
            wait.push_back(timing.wait_ms);
        }
        std::cout << std::setprecision(9) << name << ',' << worker_count << ',' << width << ','
                  << height << ',' << levels << ',' << runs << ',' << median(wall) << ','
                  << error.maximum << ',' << error.rmse << ',' << median(pack) << ','
                  << median(allocation) << ',' << median(upload) << ',' << median(gaussian) << ','
                  << median(laplacian) << ',' << median(mix) << ',' << median(reconstruct) << ','
                  << median(download) << ',' << median(wait) << '\n';
    }
}

void warp_command(const Arguments &args) {
    if (args.files.size() < 3 || args.files.size() > 33)
        throw std::invalid_argument("warp requires output directory and 2..32 input images");
    stitch::StitchOptions options;
    options.backend = backend(args);
    options.cuda_resident = args.integer("--gpu-resident", 1, 0, 1) != 0;
    options.threads = args.integer("--threads", 12, 1, 256);
    options.max_features = args.integer("--features", 1800, 16, 5000);
    options.max_canvas_pixels = std::size_t(args.integer("--max-mp", 40, 1, 200)) * 1000000;
    std::vector<std::filesystem::path> paths;
    for (std::size_t i = 1; i < args.files.size(); ++i)
        paths.emplace_back(args.files[i]);
    stitch::run_warp_demo(args.files[0], paths, options,
                          args.integer("--max-side", 1600, 64, 8192));
}

void help() {
    std::cout << "stitcher stitch OUTPUT.png A.jpg B.jpg [C.jpg ...] [--report results.json]\n"
              << "stitcher warp OUTPUT_DIR A.jpg B.jpg [--max-side 1600]\n"
              << "stitcher pyramid INPUT.jpg OUTPUT_DIR [--levels 8]\n"
              << "stitcher benchmark [--size 1920x1080 --runs 7 --backend cpu|cuda|all]\n"
              << "Common options: --threads N --levels N --backend cpu|cuda\n"
              << "Stitch options: --features 1200 --max-mp 40 --gpu-resident 1|0\n";
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help") {
            help();
            return 0;
        }
        const std::string command = argv[1];
        if (command == "stitch")
            stitch_command(Arguments(
                argc, argv,
                {"--backend", "--threads", "--levels", "--features", "--max-mp", "--report", "--gpu-resident"}));
        else if (command == "warp")
            warp_command(Arguments(
                argc, argv, {"--backend", "--threads", "--features", "--max-side", "--max-mp"}));
        else if (command == "pyramid")
            pyramid_command(Arguments(argc, argv, {"--backend", "--threads", "--levels"}));
        else if (command == "benchmark")
            benchmark_command(
                Arguments(argc, argv, {"--backend", "--threads", "--levels", "--size", "--runs"}));
        else
            throw std::invalid_argument("Unknown command " + command);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
