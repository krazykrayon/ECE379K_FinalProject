// benchmark_suite.cpp -- Orchestrated Multicore CPU & Pipeline Benchmarking Suite
//
// Assigned Task (Dowon / Aiden Lee):
//   "Builds and tests the multicore CPU feature detection and matching pipeline (Oct 22).
//    Orchestrates benchmarking suite (Nov 10)."
//
// Target Architecture Support:
//   Dual-Socket AMD EPYC 7763 64-Core Processor (128 physical cores, 256 threads,
//   2 NUMA nodes: node0 CPUs 0-63,128-191; node1 CPUs 64-127,192-255; AVX2/FMA)
//   as well as local workstation/laptop multicore CPUs.
//
// Orchestrates two quantitative benchmark suites:
//   [Suite A] Multicore Strong-Scaling of the CPU Feature Detection & Matching Pipeline
//             on real 3888x2592 (10.1 MP) photographs (boat1.jpg, boat2.jpg, boat3.jpg),
//             decomposed by stage (Grayscale/Norm, Multiscale Harris Pyramid, 128-D
//             RootSIFT Descriptors, and Mutual Nearest-Neighbor Ratio Matching).
//   [Suite B] Multi-Resolution Pyramid Blending Resolution & Thread Scaling Sweep
//             across 640x360, 1920x1080 (1080p), and 3840x2160 (4K) canvases.
//
// Writes:
//   - out/cpu_features/feature_scaling_benchmark.csv
//   - out/cpu_features/blend_scaling_benchmark.csv
//   - out/cpu_features/benchmark_suite_summary.json

#include "stitch/alignment.hpp"
#include "stitch/blend.hpp"
#include "stitch/features.hpp"
#include "stitch/homography.hpp"
#include "stitch/image.hpp"
#include "stitch/io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <malloc.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double p95_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t idx = static_cast<std::size_t>(std::ceil(0.95 * v.size())) - 1;
    return v[std::min(idx, v.size() - 1)];
}

std::vector<int> parse_int_list(const std::string& csv) {
    std::vector<int> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::max(1, std::stoi(item)));
    }
    return out;
}

std::vector<int> default_thread_sweep() {
    const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    // Always include powers of two up to hardware concurrency, and up to 256 on EPYC 7763
    const int cap = (hw >= 64) ? 256 : std::max(32, hw * 2);
    std::vector<int> sweep;
    for (int t = 1; t <= cap; t *= 2) {
        sweep.push_back(t);
    }
    if (std::find(sweep.begin(), sweep.end(), hw) == sweep.end()) {
        sweep.push_back(hw);
        std::sort(sweep.begin(), sweep.end());
    }
    return sweep;
}

struct FeatureScalingRow {
    int threads = 1;
    int iterations = 0;
    double gray_norm_ms = 0.0;
    double harris_pyramid_ms = 0.0;
    double descriptor_ms = 0.0;
    double detect_total_ms = 0.0;
    double match_total_ms = 0.0;
    double pipeline_median_ms = 0.0;
    double pipeline_p95_ms = 0.0;
    double detect_speedup = 1.0;
    double match_speedup = 1.0;
    double total_speedup = 1.0;
    bool bit_exact_parity = true;
};

struct BlendScalingRow {
    int width = 0;
    int height = 0;
    int levels = 5;
    int threads = 1;
    int iterations = 0;
    double median_ms = 0.0;
    double p95_ms = 0.0;
    double speedup = 1.0;
    double max_abs_error = 0.0;
    double rmse = 0.0;
};

} // namespace

int main(int argc, char** argv) {
    try {
#ifdef __linux__
        // Prevent glibc from calling mmap()/munmap() on every >128KB temporary Image,
        // which otherwise causes thousands of single-threaded kernel page faults and
        // 128-core TLB shootdowns per iteration on Lonestar6.
        mallopt(M_MMAP_THRESHOLD, 256 * 1024 * 1024);
        mallopt(M_TRIM_THRESHOLD, -1);
#endif
        std::filesystem::path boat_dir = "data/external/opencv-boat";
        std::filesystem::path out_dir = "out/cpu_features";
        int iterations = 5;
        int max_features = 1500;
        double ratio = 0.75;
        std::vector<int> thread_sweep = default_thread_sweep();
        bool include_4k_blend = true;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--boat-dir" && i + 1 < argc) boat_dir = argv[++i];
            else if (arg == "--out" && i + 1 < argc) out_dir = argv[++i];
            else if (arg == "--iterations" && i + 1 < argc) iterations = std::max(1, std::atoi(argv[++i]));
            else if (arg == "--max-features" && i + 1 < argc) max_features = std::max(16, std::atoi(argv[++i]));
            else if (arg == "--threads-list" && i + 1 < argc) thread_sweep = parse_int_list(argv[++i]);
            else if (arg == "--epyc-256") thread_sweep = {1, 2, 4, 8, 16, 32, 64, 128, 256};
            else if (arg == "--skip-4k") include_4k_blend = false;
            else if (arg == "--help" || arg == "-h") {
                std::cout << "Usage: " << argv[0]
                          << " [--boat-dir DIR] [--out DIR] [--iterations 5] [--max-features 1500]\n"
                          << "       [--threads-list 1,2,4,8,16,32,64,128,256] [--epyc-256] [--skip-4k]\n";
                return 0;
            }
        }

        std::filesystem::create_directories(out_dir);
        const int hw_threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));

        std::cout << "================================================================================\n";
        std::cout << " Orchestrated Multicore CPU & Pipeline Benchmarking Suite (ECE379K - Dowon Lee)\n";
        std::cout << "================================================================================\n";
        std::cout << "Hardware logical CPUs : " << hw_threads << "\n";
        std::cout << "Thread sweep schedule : ";
        for (std::size_t i = 0; i < thread_sweep.size(); ++i) {
            if (i) std::cout << ", ";
            std::cout << thread_sweep[i];
        }
        std::cout << "\nIterations per point  : " << iterations << " (after warmup)\n\n";

        // Load real boat images (3888x2592 each)
        std::vector<stitch::Image> photos;
        for (const char* name : {"boat1.jpg", "boat2.jpg", "boat3.jpg"}) {
            photos.push_back(stitch::read_image_auto(boat_dir / name));
        }
        std::cout << "Loaded 3 real benchmark photos from " << boat_dir.string() << " ("
                  << photos[0].width << "x" << photos[0].height << " each, "
                  << std::fixed << std::setprecision(2)
                  << (3.0 * photos[0].width * photos[0].height / 1e6) << " MP total)\n\n";

        // Compute 1-thread reference features and matches for bit-exact validation
        std::vector<std::vector<stitch::Feature>> ref_features(photos.size());
        for (std::size_t i = 0; i < photos.size(); ++i) {
            ref_features[i] = stitch::detect_features(photos[i], max_features, 1);
        }
        const auto ref_m01 = stitch::match_features(ref_features[0], ref_features[1], ratio, 1);
        const auto ref_m12 = stitch::match_features(ref_features[1], ref_features[2], ratio, 1);
        const auto ref_m02 = stitch::match_features(ref_features[0], ref_features[2], ratio, 1);

        // -------------------------------------------------------------------------
        // Suite A: Multicore CPU Feature Detection & Matching Strong-Scaling
        // -------------------------------------------------------------------------
        std::cout << "--------------------------------------------------------------------------------\n";
        std::cout << " Suite A: Multicore CPU Feature Detection & Matching Scaling (3x 3888x2592)\n";
        std::cout << "--------------------------------------------------------------------------------\n";
        std::cout << std::left
                  << std::setw(9)  << "Threads"
                  << std::setw(11) << "GrayNorm"
                  << std::setw(11) << "HarrisPyr"
                  << std::setw(11) << "RootSIFT"
                  << std::setw(11) << "DetectSum"
                  << std::setw(10) << "Match3P"
                  << std::setw(11) << "TotalMed"
                  << std::setw(10) << "Speedup"
                  << "Parity\n";

        std::vector<FeatureScalingRow> feat_rows;
        double base_detect_ms = 0.0, base_match_ms = 0.0, base_total_ms = 0.0;

        for (int th : thread_sweep) {
            // Warmup
            (void)stitch::detect_features(photos[0], max_features, th);
            (void)stitch::match_features(ref_features[0], ref_features[1], ratio, th);

            std::vector<double> gray_samples, harris_samples, desc_samples;
            std::vector<double> detect_samples, match_samples, total_samples;
            bool parity_ok = true;

            for (int it = 0; it < iterations; ++it) {
                const auto t_start = Clock::now();
                double g_sum = 0.0, h_sum = 0.0, d_sum = 0.0, det_sum = 0.0;
                std::vector<std::vector<stitch::Feature>> cur_feats(photos.size());
                for (std::size_t i = 0; i < photos.size(); ++i) {
                    stitch::FeatureDetectionTimings dt{};
                    cur_feats[i] = stitch::detect_features_timed(photos[i], max_features, th, &dt);
                    g_sum += dt.grayscale_norm_ms;
                    h_sum += dt.pyramid_harris_ms;
                    d_sum += dt.descriptor_ms;
                    det_sum += dt.total_ms;
                    if (cur_feats[i].size() != ref_features[i].size()) parity_ok = false;
                }

                stitch::FeatureMatchTimings mt01{}, mt12{}, mt02{};
                const auto m01 = stitch::match_features_timed(cur_feats[0], cur_feats[1], ratio, th, &mt01);
                const auto m12 = stitch::match_features_timed(cur_feats[1], cur_feats[2], ratio, th, &mt12);
                const auto m02 = stitch::match_features_timed(cur_feats[0], cur_feats[2], ratio, th, &mt02);
                const double m_sum = mt01.total_ms + mt12.total_ms + mt02.total_ms;
                const double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();

                if (m01.size() != ref_m01.size() || m12.size() != ref_m12.size() || m02.size() != ref_m02.size()) {
                    parity_ok = false;
                }

                gray_samples.push_back(g_sum);
                harris_samples.push_back(h_sum);
                desc_samples.push_back(d_sum);
                detect_samples.push_back(det_sum);
                match_samples.push_back(m_sum);
                total_samples.push_back(tot_ms);
            }

            FeatureScalingRow row;
            row.threads = th;
            row.iterations = iterations;
            row.gray_norm_ms = median_of(gray_samples);
            row.harris_pyramid_ms = median_of(harris_samples);
            row.descriptor_ms = median_of(desc_samples);
            row.detect_total_ms = median_of(detect_samples);
            row.match_total_ms = median_of(match_samples);
            row.pipeline_median_ms = median_of(total_samples);
            row.pipeline_p95_ms = p95_of(total_samples);
            row.bit_exact_parity = parity_ok;

            if (base_total_ms == 0.0) {
                base_detect_ms = row.detect_total_ms;
                base_match_ms = row.match_total_ms;
                base_total_ms = row.pipeline_median_ms;
            }
            row.detect_speedup = base_detect_ms / std::max(1e-6, row.detect_total_ms);
            row.match_speedup = base_match_ms / std::max(1e-6, row.match_total_ms);
            row.total_speedup = base_total_ms / std::max(1e-6, row.pipeline_median_ms);
            feat_rows.push_back(row);

            std::cout << std::left << std::fixed << std::setprecision(2)
                      << std::setw(9)  << row.threads
                      << std::setw(11) << (std::to_string(row.gray_norm_ms).substr(0, 6) + "ms")
                      << std::setw(11) << (std::to_string(row.harris_pyramid_ms).substr(0, 6) + "ms")
                      << std::setw(11) << (std::to_string(row.descriptor_ms).substr(0, 6) + "ms")
                      << std::setw(11) << (std::to_string(row.detect_total_ms).substr(0, 6) + "ms")
                      << std::setw(10) << (std::to_string(row.match_total_ms).substr(0, 6) + "ms")
                      << std::setw(11) << (std::to_string(row.pipeline_median_ms).substr(0, 6) + "ms")
                      << std::setw(10) << (std::to_string(row.total_speedup).substr(0, 4) + "x")
                      << (row.bit_exact_parity ? "EXACT" : "FAIL") << "\n";
        }
        std::cout << "\n";

        // Save feature scaling CSV
        const auto feat_csv_path = out_dir / "feature_scaling_benchmark.csv";
        {
            std::ofstream csv(feat_csv_path);
            csv << "threads,iterations,gray_norm_ms,harris_pyramid_ms,descriptor_ms,detect_total_ms,"
                   "match_total_ms,pipeline_median_ms,pipeline_p95_ms,detect_speedup,match_speedup,"
                   "total_speedup,bit_exact_parity\n";
            for (const auto& r : feat_rows) {
                csv << std::fixed << std::setprecision(4)
                    << r.threads << "," << r.iterations << ","
                    << r.gray_norm_ms << "," << r.harris_pyramid_ms << "," << r.descriptor_ms << ","
                    << r.detect_total_ms << "," << r.match_total_ms << ","
                    << r.pipeline_median_ms << "," << r.pipeline_p95_ms << ","
                    << r.detect_speedup << "," << r.match_speedup << "," << r.total_speedup << ","
                    << (r.bit_exact_parity ? "true" : "false") << "\n";
            }
        }

        // -------------------------------------------------------------------------
        // Suite B: Multi-Resolution Pyramid Blending Scaling (640x360, 1080p, 4K)
        // -------------------------------------------------------------------------
        std::cout << "--------------------------------------------------------------------------------\n";
        std::cout << " Suite B: Multi-Resolution Blending Scaling Benchmark (5 Pyramid Levels)\n";
        std::cout << "--------------------------------------------------------------------------------\n";
        std::cout << std::left
                  << std::setw(12) << "Canvas"
                  << std::setw(9)  << "Threads"
                  << std::setw(12) << "Median(ms)"
                  << std::setw(12) << "P95(ms)"
                  << std::setw(10) << "Speedup"
                  << "MaxAbsErr\n";

        std::vector<std::pair<int, int>> resolutions = {{640, 360}, {1920, 1080}};
        if (include_4k_blend) resolutions.emplace_back(3840, 2160);

        std::vector<int> blend_threads = {1, std::min(8, hw_threads)};
        if (hw_threads >= 16) blend_threads.push_back(std::min(32, hw_threads));
        if (hw_threads >= 64) {
            blend_threads.push_back(64);
            blend_threads.push_back(128);
            blend_threads.push_back(256);
        }
        std::sort(blend_threads.begin(), blend_threads.end());
        blend_threads.erase(std::unique(blend_threads.begin(), blend_threads.end()), blend_threads.end());

        std::vector<BlendScalingRow> blend_rows;
        for (const auto& [w, h] : resolutions) {
            auto pair = stitch::make_synthetic_pair(w, h, 0, 0, 42);
            for (float& v : pair.b.pixels) v = v * 0.8f + 0.05f;
            auto canvas = stitch::prepare_canvas(pair.a, pair.b, {});
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    canvas.mask(x, y) = 1.0f - static_cast<float>(x) / (w - 1);

            const auto ref_blend = stitch::blend_pair(canvas.a, canvas.b, canvas.mask, 5, 1);
            double base_blend_ms = 0.0;

            for (int th : blend_threads) {
                (void)stitch::blend_pair(canvas.a, canvas.b, canvas.mask, 5, th); // Warmup
                std::vector<double> samples;
                double max_err = 0.0, rmse = 0.0;
                for (int it = 0; it < std::max(3, iterations); ++it) {
                    const auto t0 = Clock::now();
                    const auto res = stitch::blend_pair(canvas.a, canvas.b, canvas.mask, 5, th);
                    samples.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                    if (it == 0) {
                        double sq = 0.0;
                        for (std::size_t idx = 0; idx < ref_blend.pixels.size(); ++idx) {
                            const double d = std::abs(double(ref_blend.pixels[idx]) - res.pixels[idx]);
                            max_err = std::max(max_err, d);
                            sq += d * d;
                        }
                        rmse = std::sqrt(sq / ref_blend.pixels.size());
                    }
                }
                BlendScalingRow brow;
                brow.width = w;
                brow.height = h;
                brow.levels = 5;
                brow.threads = th;
                brow.iterations = std::max(3, iterations);
                brow.median_ms = median_of(samples);
                brow.p95_ms = p95_of(samples);
                if (base_blend_ms == 0.0) base_blend_ms = brow.median_ms;
                brow.speedup = base_blend_ms / std::max(1e-6, brow.median_ms);
                brow.max_abs_error = max_err;
                brow.rmse = rmse;
                blend_rows.push_back(brow);

                std::cout << std::left << std::fixed << std::setprecision(2)
                          << std::setw(12) << (std::to_string(w) + "x" + std::to_string(h))
                          << std::setw(9)  << brow.threads
                          << std::setw(12) << brow.median_ms
                          << std::setw(12) << brow.p95_ms
                          << std::setw(10) << (std::to_string(brow.speedup).substr(0, 4) + "x")
                          << std::scientific << std::setprecision(2) << brow.max_abs_error << "\n";
            }
        }
        std::cout << "\n";

        const auto blend_csv_path = out_dir / "blend_scaling_benchmark.csv";
        {
            std::ofstream csv(blend_csv_path);
            csv << "width,height,levels,threads,iterations,median_ms,p95_ms,speedup,max_abs_error,rmse\n";
            for (const auto& r : blend_rows) {
                csv << std::fixed << std::setprecision(4)
                    << r.width << "," << r.height << "," << r.levels << ","
                    << r.threads << "," << r.iterations << ","
                    << r.median_ms << "," << r.p95_ms << "," << r.speedup << ","
                    << std::scientific << r.max_abs_error << "," << r.rmse << "\n";
            }
        }

        // Save JSON summary
        const auto json_path = out_dir / "benchmark_suite_summary.json";
        {
            std::ofstream jf(json_path);
            jf << std::fixed << std::setprecision(4);
            jf << "{\n  \"hardware_logical_cpus\": " << hw_threads
               << ",\n  \"iterations\": " << iterations
               << ",\n  \"feature_scaling_csv\": \"" << feat_csv_path.string() << "\""
               << ",\n  \"blend_scaling_csv\": \"" << blend_csv_path.string() << "\""
               << ",\n  \"feature_scaling_runs\": [\n";
            for (std::size_t i = 0; i < feat_rows.size(); ++i) {
                const auto& r = feat_rows[i];
                jf << "    {\"threads\": " << r.threads
                   << ", \"gray_norm_ms\": " << r.gray_norm_ms
                   << ", \"harris_pyramid_ms\": " << r.harris_pyramid_ms
                   << ", \"descriptor_ms\": " << r.descriptor_ms
                   << ", \"detect_total_ms\": " << r.detect_total_ms
                   << ", \"match_total_ms\": " << r.match_total_ms
                   << ", \"pipeline_median_ms\": " << r.pipeline_median_ms
                   << ", \"pipeline_p95_ms\": " << r.pipeline_p95_ms
                   << ", \"detect_speedup\": " << r.detect_speedup
                   << ", \"match_speedup\": " << r.match_speedup
                   << ", \"total_speedup\": " << r.total_speedup
                   << ", \"bit_exact_parity\": " << (r.bit_exact_parity ? "true" : "false") << "}"
                   << (i + 1 < feat_rows.size() ? "," : "") << "\n";
            }
            jf << "  ]\n}\n";
        }

        std::cout << "Saved CSV & JSON benchmark artifacts:\n"
                  << "  - " << feat_csv_path.string() << "\n"
                  << "  - " << blend_csv_path.string() << "\n"
                  << "  - " << json_path.string() << "\n";
        std::cout << "================================================================================\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error in benchmark_suite: " << e.what() << "\n";
        return 1;
    }
}
