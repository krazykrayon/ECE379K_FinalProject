#include "stitch/alignment.hpp"
#include "stitch/blend.hpp"
#include "stitch/io.hpp"
#include "stitch/panorama.hpp"
#ifdef STITCH_HAS_CUDA
#include "stitch/cuda_blend.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
struct Args {
    std::vector<std::string> positional;
    std::map<std::string, std::string> options;
    Args(int argc, char** argv, const std::vector<std::string>& allowed) {
        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg.rfind("--", 0) != 0) { positional.push_back(arg); continue; }
            if (std::find(allowed.begin(), allowed.end(), arg) == allowed.end())
                throw std::invalid_argument("Unknown option: " + arg);
            if (i + 1 == argc || std::string(argv[i + 1]).rfind("--", 0) == 0)
                throw std::invalid_argument("Missing value for " + arg);
            if (!options.emplace(arg, argv[++i]).second) throw std::invalid_argument("Repeated option: " + arg);
        }
    }
    std::string get(const std::string& key, std::string fallback) const {
        const auto it = options.find(key); return it == options.end() ? fallback : it->second;
    }
    int integer(const std::string& key, int fallback, int low, int high) const {
        const auto value = get(key, std::to_string(fallback));
        size_t n = 0; const int result = std::stoi(value, &n);
        if (n != value.size() || result < low || result > high)
            throw std::invalid_argument(key + " must be an integer in [" + std::to_string(low) + "," + std::to_string(high) + "]");
        return result;
    }
    double real(const std::string& key, double fallback, double low, double high) const {
        const auto value=get(key,std::to_string(fallback));
        size_t used=0; const double result=std::stod(value,&used);
        if(used!=value.size() || !std::isfinite(result) || result<low || result>high)
            throw std::invalid_argument("Invalid numeric value for "+key);
        return result;
    }
};
int default_threads() { return static_cast<int>(std::max(1u, std::min(8u, std::thread::hardware_concurrency()))); }
struct Error { double maximum = 0, rmse = 0; };
Error compare(const stitch::Image& a, const stitch::Image& b) {
    if (a.width != b.width || a.height != b.height || a.channels != b.channels || a.pixels.size() != b.pixels.size())
        throw std::runtime_error("Backend output shape mismatch");
    Error result;
    for (size_t i = 0; i < a.pixels.size(); ++i) {
        if (!std::isfinite(b.pixels[i])) throw std::runtime_error("Backend produced nonfinite pixels");
        const double delta = double(a.pixels[i]) - b.pixels[i];
        result.maximum = std::max(result.maximum, std::abs(delta)); result.rmse += delta * delta;
    }
    result.rmse = std::sqrt(result.rmse / a.pixels.size()); return result;
}
struct DeviceTimes { double upload = 0, compute = 0, download = 0; };
stitch::Image blend(const stitch::AlignedPair& canvas, int levels, int threads, const std::string& backend, DeviceTimes* times = nullptr) {
    if (backend == "cpu") return stitch::blend_pair(canvas.a, canvas.b, canvas.mask, levels, threads);
    if (backend != "cuda") throw std::invalid_argument("Backend must be cpu or cuda");
#ifdef STITCH_HAS_CUDA
    stitch::CudaTimings timing;
    auto result = stitch::blend_pair_cuda(canvas.a, canvas.b, canvas.mask, levels, &timing);
    if (times) *times = {timing.upload_ms, timing.compute_ms, timing.download_ms};
    return result;
#else
    (void)times;
    throw std::runtime_error("This build has no CUDA backend; rebuild with -DSTITCH_ENABLE_CUDA=ON");
#endif
}
void generate(const Args& args) {
    if (args.positional.size() != 1) throw std::invalid_argument("generate requires an output directory");
    const int width = args.integer("--width", 640, 2, 16384), height = args.integer("--height", 360, 2, 16384);
    const int dx = args.integer("--dx", width / 3, 1 - width, width - 1);
    const int dy = args.integer("--dy", 0, 1 - height, height - 1);
    const int seed = args.integer("--seed", 1, 0, 2147483647);
    const auto pair = stitch::make_synthetic_pair(width, height, dx, dy, static_cast<unsigned>(seed));
    const std::filesystem::path dir(args.positional[0]);
    std::filesystem::create_directories(dir);
    // Refuse accidental replacement of user data; choose a new output directory.
    for (const auto* name : {"a.ppm", "b.ppm", "truth.json"})
        if (std::filesystem::exists(dir / name)) throw std::runtime_error("Output already exists: " + (dir / name).string());
    stitch::write_ppm(dir / "a.ppm", pair.a); stitch::write_ppm(dir / "b.ppm", pair.b);
    std::ofstream manifest(dir / "truth.json");
    manifest << "{\n  \"width\": " << width << ", \"height\": " << height
             << ",\n  \"dx\": " << dx << ", \"dy\": " << dy << ", \"seed\": " << seed
             << ",\n  \"convention\": \"b(x,y) maps to world(x+dx,y+dy)\",\n"
             << "  \"source\": \"deterministic synthetic texture, no external assets\"\n}\n";
    if (!manifest) throw std::runtime_error("Cannot write truth.json");
    std::cout << "Generated " << width << 'x' << height << " pair; dx=" << dx << " dy=" << dy << '\n';
}
void stitch_images(const Args& args) {
    if (args.positional.size() != 3) throw std::invalid_argument("stitch requires input-a.ppm input-b.ppm output.ppm");
    const auto output = std::filesystem::absolute(args.positional[2]).lexically_normal();
    if (std::filesystem::exists(output)) throw std::runtime_error("Output already exists: " + output.string());
    const auto a = stitch::read_ppm(args.positional[0]), b = stitch::read_ppm(args.positional[1]);
    const int threads = args.integer("--threads", default_threads(), 1, 256);
    const int levels = args.integer("--levels", 5, 1, 32);
    stitch::Translation shift;
    if (args.options.count("--dx") || args.options.count("--dy")) {
        shift.dx = args.integer("--dx", 0, -32768, 32768); shift.dy = args.integer("--dy", 0, -32768, 32768);
    } else {
        shift = stitch::estimate_translation(a, b, args.integer("--max-shift", 256, 0, 16384), threads);
    }
    const auto start = Clock::now();
    const auto canvas = stitch::prepare_canvas(a, b, shift);
    auto result = blend(canvas, levels, threads, args.get("--backend", "cpu"));
    stitch::apply_coverage(result, canvas.coverage);
    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    stitch::write_ppm(output, result);
    std::cout << "dx=" << shift.dx << " dy=" << shift.dy << " canvas=" << result.width << 'x' << result.height
              << " prepare_and_blend_ms=" << elapsed << '\n';
}
void blend_images(const Args& args) {
    if (args.positional.size() != 4) throw std::invalid_argument("blend requires a.ppm b.ppm mask.pgm output.ppm");
    const std::filesystem::path output(args.positional[3]);
    if (std::filesystem::exists(output)) throw std::runtime_error("Output already exists: " + output.string());
    stitch::AlignedPair canvas;
    canvas.a = stitch::read_ppm(args.positional[0]); canvas.b = stitch::read_ppm(args.positional[1]);
    canvas.mask = stitch::read_pgm(args.positional[2]);
    if (args.options.count("--coverage")) canvas.coverage = stitch::read_pgm(args.get("--coverage", ""));
    const auto start = Clock::now();
    auto result = blend(canvas, args.integer("--levels", 5, 1, 32), args.integer("--threads", default_threads(), 1, 256), args.get("--backend", "cpu"));
    if (!canvas.coverage.empty()) stitch::apply_coverage(result, canvas.coverage);
    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    stitch::write_ppm(output, result);
    std::cout << "canvas=" << result.width << 'x' << result.height << " blend_ms=" << elapsed << '\n';
}
std::string json_string(const std::string& value) {
    std::ostringstream out; out<<'"';
    for(unsigned char c:value) {
        if(c=='"' || c=='\\') out<<'\\'<<static_cast<char>(c);
        else if(c<32) out<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<static_cast<int>(c)<<std::dec;
        else out<<static_cast<char>(c);
    }
    return out.str()+'"';
}
void panorama_images(const Args& args) {
    if(args.positional.size()<3 || args.positional.size()>33) throw std::invalid_argument("panorama requires output.ppm and 2 to 32 input PPMs");
    const std::filesystem::path output(args.positional[0]);
    if(std::filesystem::exists(output) || std::filesystem::is_symlink(output)) throw std::runtime_error("Output already exists: "+output.string());
    if(args.options.count("--diagnostics")) {
        const auto path=std::filesystem::path(args.get("--diagnostics",""));
        if(std::filesystem::exists(path) || std::filesystem::is_symlink(path)) throw std::runtime_error("Diagnostics already exist: "+path.string());
        if(std::filesystem::absolute(path).lexically_normal()==std::filesystem::absolute(output).lexically_normal())
            throw std::invalid_argument("Diagnostics and image output paths must differ");
    }
    stitch::PanoramaOptions options;
    options.threads=args.integer("--threads",default_threads(),1,256);
    options.levels=args.integer("--levels",5,1,32);
    options.max_features=args.integer("--features",1200,16,5000);
    options.registration_max_dimension=args.integer("--max-dimension",1200,32,4096);
    options.min_inliers=args.integer("--min-inliers",12,4,5000);
    options.ransac_iterations=args.integer("--ransac-iterations",2000,1,20000);
    options.ratio=args.real("--match-ratio",0.75,0.1,0.99);
    options.reprojection_threshold=args.real("--ransac-threshold",3.0,0.1,50);
    options.max_canvas_pixels=static_cast<std::size_t>(args.integer("--max-canvas-mp",40,1,200))*1000000;
    const std::string backend=args.get("--backend","cpu");
    if(backend!="cpu" && backend!="cuda") throw std::invalid_argument("Backend must be cpu or cuda");
#ifndef STITCH_HAS_CUDA
    if(backend=="cuda") throw std::runtime_error("This build has no CUDA backend");
#endif
    const auto start=Clock::now();
    std::vector<stitch::Image> images;
    for(std::size_t i=1;i<args.positional.size();++i) images.push_back(stitch::read_ppm(args.positional[i]));
    stitch::BlendFunction blender;
#ifdef STITCH_HAS_CUDA
    if(backend=="cuda") blender=[](const stitch::Image&a,const stitch::Image&b,const stitch::Image&m,int levels,int) {
        return stitch::blend_pair_cuda(a,b,m,levels);
    };
#endif
    const auto result=stitch::stitch_panorama(images,options,blender);
    stitch::write_ppm(output,result.image);
    const double total=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    if(args.options.count("--diagnostics")) {
        std::ofstream file(args.get("--diagnostics",""));
        if(!file) throw std::runtime_error("Cannot open diagnostics output");
        file<<std::setprecision(12)<<"{\n  \"backend\": "<<json_string(backend)<<",\n  \"width\": "<<result.image.width
            <<", \"height\": "<<result.image.height<<",\n  \"origin\": ["<<result.origin_x<<','<<result.origin_y
            <<"],\n  \"registration_ms\": "<<result.registration_ms<<", \"composition_ms\": "<<result.composition_ms
            <<", \"total_with_io_ms\": "<<total<<",\n  \"images\": [\n";
        for(std::size_t i=0;i<images.size();++i) {
            file<<"    {\"path\": "<<json_string(args.positional[i+1])<<", \"features\": "<<result.feature_counts[i]<<", \"to_anchor\": [";
            for(int k=0;k<9;++k) { if(k) file<<','; file<<result.transforms[i][k]; }
            file<<"]}"<<(i+1<images.size()?",":"")<<'\n';
        }
        file<<"  ],\n  \"composition_order\": [";
        for(std::size_t i=0;i<result.composition_order.size();++i) { if(i) file<<','; file<<result.composition_order[i]; }
        file<<"],\n  \"pairs\": [\n";
        for(std::size_t i=0;i<result.pairs.size();++i) {
            const auto& p=result.pairs[i];
            file<<"    {\"a\": "<<p.a<<", \"b\": "<<p.b<<", \"matches\": "<<p.matches<<", \"inliers\": "<<p.inliers
                <<", \"rmse_px\": "<<p.rmse<<", \"accepted\": "<<(p.accepted?"true":"false")<<", \"rejection\": "<<json_string(p.rejection)
                <<"}"<<(i+1<result.pairs.size()?",":"")<<'\n';
        }
        file<<"  ]\n}\n";
        if(!file) throw std::runtime_error("Failed writing diagnostics");
    }
    std::cout<<"images="<<images.size()<<" canvas="<<result.image.width<<'x'<<result.image.height
             <<" registration_ms="<<result.registration_ms<<" composition_ms="<<result.composition_ms<<" total_with_io_ms="<<total<<'\n';
}
void benchmark(const Args& args) {
    if (!args.positional.empty()) throw std::invalid_argument("benchmark takes only named options");
    const int width = args.integer("--width", 1024, 2, 16384), height = args.integer("--height", 576, 2, 16384);
    const int levels = args.integer("--levels", 5, 1, 32), threads = args.integer("--threads", default_threads(), 1, 256);
    const int iterations = args.integer("--iterations", 3, 1, 1000);
    const std::string backend = args.get("--backend", "cpu");
    if (backend != "cpu" && backend != "cuda" && backend != "all") throw std::invalid_argument("Backend must be cpu, cuda, or all");
#ifndef STITCH_HAS_CUDA
    if (backend != "cpu") throw std::runtime_error("This build has no CUDA backend");
#endif
    // Exact requested canvas dimensions: synthetic full-frame textures, zero shift.
    auto pair = stitch::make_synthetic_pair(width, height, 0, 0, 42);
    // Introduce an exposure mismatch for a nontrivial blend workload.
    for (auto& value : pair.b.pixels) value = value * 0.8f + 0.05f;
    auto canvas = stitch::prepare_canvas(pair.a, pair.b, {});
    for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x)
        canvas.mask(x, y) = 1.0f - static_cast<float>(x) / (width - 1);
    const auto reference = stitch::blend_pair(canvas.a, canvas.b, canvas.mask, levels, 1);
    std::ofstream csv;
    if (args.options.count("--csv")) {
        const auto path = args.get("--csv", "");
        if (std::filesystem::exists(path)) throw std::runtime_error("CSV already exists: " + path);
        csv.open(path); if (!csv) throw std::runtime_error("Cannot open CSV: " + path);
    }
    const std::string header = "backend,width,height,levels,threads,iterations,median_ms,p95_ms,speedup,max_abs_error,rmse,upload_median_ms,compute_median_ms,download_median_ms";
    std::cout << header << '\n'; if (csv) csv << header << '\n';
    std::vector<std::pair<std::string, int>> cases{{"cpu", 1}};
    if (threads != 1 && backend != "cuda") cases.emplace_back("cpu", threads);
    if (backend != "cpu") cases.emplace_back("cuda", 1);
    double baseline = 0;
    for (const auto& [name, count] : cases) {
        (void)blend(canvas, levels, count, name); // Warmup (CUDA context creation excluded).
        std::vector<double> times;
        std::vector<double> uploads, computations, downloads;
        Error error;
        for (int i = 0; i < iterations; ++i) {
            DeviceTimes device;
            const auto start = Clock::now();
            auto result = blend(canvas, levels, count, name, &device);
            times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            uploads.push_back(device.upload); computations.push_back(device.compute); downloads.push_back(device.download);
            error = compare(reference, result);
            if (error.maximum > 2e-4) throw std::runtime_error("Correctness validation failed for " + name);
        }
        const auto median_of = [](std::vector<double>& values) {
            std::sort(values.begin(), values.end());
            return values.size() % 2 ? values[values.size()/2] : (values[values.size()/2-1] + values[values.size()/2])/2;
        };
        const double median = median_of(times);
        const double p95 = times[static_cast<size_t>(std::ceil(0.95 * times.size())) - 1];
        if (baseline == 0) baseline = median;
        auto row = [&](std::ostream& out) {
            out << std::setprecision(9) << name << ',' << width << ',' << height << ',' << levels << ',' << count << ','
                << iterations << ',' << median << ',' << p95 << ',' << baseline/median << ',' << error.maximum << ',' << error.rmse
                << ',' << median_of(uploads) << ',' << median_of(computations) << ',' << median_of(downloads) << '\n';
        };
        row(std::cout); if (csv) row(csv);
    }
    if (csv.is_open() && !csv) throw std::runtime_error("Failed writing benchmark CSV");
}
void help() {
    std::cout << "Multiresolution image stitcher (P6 PPM, native feature/homography registration)\n"
        "  stitcher generate DIR [--width 640 --height 360 --dx 213 --dy 0 --seed 1]\n"
        "  stitcher stitch A.ppm B.ppm OUT.ppm [--dx X --dy Y | --max-shift 256]\n"
        "      [--levels 5 --threads N --backend cpu|cuda]\n"
        "  stitcher blend A.ppm B.ppm MASK.pgm OUT.ppm [--coverage COVERAGE.pgm]\n"
        "      [--levels 5 --threads N --backend cpu|cuda]\n"
        "  stitcher benchmark [--width 1024 --height 576 --levels 5 --threads N]\n"
        "      [--iterations 3 --backend cpu|cuda|all --csv results.csv]\n"
        "  stitcher panorama OUT.ppm A.ppm B.ppm [C.ppm ...] [--diagnostics report.json]\n"
        "      [--threads N --backend cpu|cuda --levels 5 --features 1200 --max-dimension 1200]\n"
        "      [--match-ratio .75 --min-inliers 12 --ransac-threshold 3 --ransac-iterations 2000 --max-canvas-mp 40]\n"
        "Benchmark times include allocations and backend transfers, exclude I/O and alignment.\n";
}
}
int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "help") { help(); return 0; }
        const std::string command = argv[1];
        if (command == "generate") generate(Args(argc, argv, {"--width","--height","--dx","--dy","--seed"}));
        else if (command == "stitch") stitch_images(Args(argc, argv, {"--dx","--dy","--max-shift","--levels","--threads","--backend"}));
        else if (command == "blend") blend_images(Args(argc, argv, {"--coverage","--levels","--threads","--backend"}));
        else if (command == "panorama") panorama_images(Args(argc, argv, {"--diagnostics","--threads","--backend","--levels","--features","--max-dimension","--match-ratio","--min-inliers","--ransac-threshold","--ransac-iterations","--max-canvas-mp"}));
        else if (command == "benchmark") benchmark(Args(argc, argv, {"--width","--height","--levels","--threads","--iterations","--backend","--csv"}));
        else throw std::invalid_argument("Unknown command: " + command + "; use --help");
        return 0;
    } catch (const std::exception& error) { std::cerr << "Error: " << error.what() << '\n'; return 1; }
}
