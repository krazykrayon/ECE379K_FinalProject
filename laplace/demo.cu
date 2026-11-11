// demo.cu -- Gaussian + Laplacian pyramid demo on a real image (diagram 1 only)
//
// Loads an image, builds a Gaussian pyramid (placeholder kernel) and a
// Laplacian pyramid on the GPU, checks them against OpenCV, times the build,
// and writes three PNGs:
//   gaussian_pyramid.png   levels G0..GN laid out left to right
//   laplacian_pyramid.png  levels L0..LN (band-pass detail, contrast boosted)
//   pyramids_overview.png  the two stacked, for showing someone
//
// Build:
//   nvcc -O3 -std=c++17 demo.cu laplacian.cu -o demo \
//        $(pkg-config --cflags --libs opencv4)
// Run:
//   ./demo [image] [outDir] [numLevels]
//   defaults: data/external/opencv-boat/boat1.jpg  out  6

#include "pyramid.h"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

// How much to amplify Laplacian levels for display. They are mostly near zero,
// so without a gain the image looks flat gray.
static const float kLapGain = 4.0f;

// ---------------------------------------------------------------------------
// Host <-> planar helpers
// ---------------------------------------------------------------------------
static std::vector<float> matToPlanar(const cv::Mat& m) {   // CV_32FC3 -> planar
    std::vector<cv::Mat> planes;
    cv::split(m, planes);
    size_t plane = (size_t)m.rows * m.cols;
    std::vector<float> out(plane * planes.size());
    for (size_t c = 0; c < planes.size(); ++c) {
        cv::Mat dst(m.rows, m.cols, CV_32F, out.data() + c * plane);
        planes[c].copyTo(dst);
    }
    return out;
}

static cv::Mat planarToMat(const std::vector<float>& host, int w, int h, int ch) {
    std::vector<cv::Mat> planes;
    for (int c = 0; c < ch; ++c) {
        cv::Mat p(h, w, CV_32F, const_cast<float*>(host.data()) + (size_t)c * w * h);
        planes.push_back(p.clone());
    }
    cv::Mat out;
    cv::merge(planes, out);
    return out;
}

static cv::Mat downloadLevel(const DevicePyramid& P, int k) {
    std::vector<float> host(levelElems(P, k));
    CUDA_CHECK(cudaMemcpy(host.data(), P.level[k], host.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return planarToMat(host, P.w[k], P.h[k], P.channels);
}

// ---------------------------------------------------------------------------
// Visualization
// ---------------------------------------------------------------------------
// Lay the levels out left to right, top aligned, with a small gap and a label.
static cv::Mat makeMontage(const std::vector<cv::Mat>& lv, int height, const std::string& prefix) {
    const int gap = 8;
    int totalW = gap * ((int)lv.size() - 1);
    for (const auto& m : lv) totalW += m.cols;

    cv::Mat canvas(height, totalW, CV_8UC3, cv::Scalar(32, 32, 32));
    int x = 0;
    for (size_t k = 0; k < lv.size(); ++k) {
        lv[k].copyTo(canvas(cv::Rect(x, 0, lv[k].cols, lv[k].rows)));
        std::string label = prefix + std::to_string(k);
        cv::Point org(x + 6, 22);
        cv::putText(canvas, label, org, cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
        cv::putText(canvas, label, org, cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        x += lv[k].cols + gap;
    }
    return canvas;
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    std::string path = argc > 1 ? argv[1] : "data/external/opencv-boat/boat1.jpg";
    std::string outDir = argc > 2 ? argv[2] : "out";
    int reqLevels = argc > 3 ? std::atoi(argv[3]) : 6;

    cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        fprintf(stderr, "Could not read image: %s\n", path.c_str());
        return 1;
    }
    const int W = bgr.cols, H = bgr.rows;

    // Stop adding levels once the next one would be smaller than 8 px.
    int levels = 1;
    for (int w = W, h = H; levels < reqLevels;) {
        int nw = (w + 1) / 2, nh = (h + 1) / 2;
        if (std::min(nw, nh) < 8) break;
        w = nw; h = nh; ++levels;
    }
    if (levels < 2) {
        fprintf(stderr, "Image too small for a pyramid.\n");
        return 1;
    }
    printf("image %dx%d, %d levels\n", W, H, levels);

    // Host image -> planar float in [0,1] (channel order stays BGR).
    cv::Mat f32;
    bgr.convertTo(f32, CV_32FC3, 1.0 / 255.0);
    std::vector<float> host = matToPlanar(f32);

    // Device pyramids.
    DevicePyramid G, L;
    allocPyramid(G, W, H, levels, 3);
    allocPyramid(L, W, H, levels, 3);
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));
    CUDA_CHECK(cudaMemcpy(G.level[0], host.data(), host.size() * sizeof(float),
                          cudaMemcpyHostToDevice));

    auto run = [&]() {
        buildGaussianPlaceholder(G, s);   // swap for the real Gaussian library later
        buildLaplacian(G, L, s);
    };

    // Warm up, then time the build.
    run();
    CUDA_CHECK(cudaStreamSynchronize(s));
    const int iters = 20;
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0, s));
    for (int i = 0; i < iters; ++i) run();
    CUDA_CHECK(cudaEventRecord(t1, s));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    printf("build Gaussian + Laplacian: %.3f ms per run (avg of %d)\n", ms / iters, iters);

    // Download every level.
    std::vector<cv::Mat> gl(levels), ll(levels);
    for (int k = 0; k < levels; ++k) {
        gl[k] = downloadLevel(G, k);
        ll[k] = downloadLevel(L, k);
    }

    // Check against OpenCV. The 5-tap filter and reflect-101 borders match
    // pyrDown. pyrUp handles the last pixel or two at the border differently,
    // so compare L0 on the interior only.
    cv::Mat g1ref;
    cv::pyrDown(gl[0], g1ref);
    double eDown = cv::norm(gl[1], g1ref, cv::NORM_INF);
    cv::Mat up;
    cv::pyrUp(gl[1], up, gl[0].size());
    cv::Mat l0ref = gl[0] - up;
    cv::Rect interior(4, 4, W - 8, H - 8);
    double eLap = cv::norm(ll[0](interior), l0ref(interior), cv::NORM_INF);
    printf("check G1 vs cv::pyrDown        max err: %g\n", eDown);
    printf("check L0 vs G0 - cv::pyrUp(G1) max err (interior): %g\n", eLap);

    // Convert for display.
    std::vector<cv::Mat> gShow(levels), lShow(levels);
    for (int k = 0; k < levels; ++k) {
        gl[k].convertTo(gShow[k], CV_8UC3, 255.0);
        if (k < levels - 1) {
            // Signed detail: center on mid-gray, amplify.
            ll[k].convertTo(lShow[k], CV_8UC3, 255.0 * kLapGain, 127.5);
        } else {
            ll[k].convertTo(lShow[k], CV_8UC3, 255.0);   // L_N = G_N, a plain image
        }
    }

    cv::Mat gMontage = makeMontage(gShow, H, "G");
    cv::Mat lMontage = makeMontage(lShow, H, "L");
    cv::Mat overview;
    cv::vconcat(gMontage, lMontage, overview);

    std::filesystem::create_directories(outDir);
    cv::imwrite(outDir + "/gaussian_pyramid.png", gMontage);
    cv::imwrite(outDir + "/laplacian_pyramid.png", lMontage);
    cv::imwrite(outDir + "/pyramids_overview.png", overview);
    printf("wrote %s/{gaussian_pyramid,laplacian_pyramid,pyramids_overview}.png\n",
           outDir.c_str());

    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaStreamDestroy(s));
    freePyramid(G);
    freePyramid(L);
    return 0;
}
