// demo.cu -- Gaussian + Laplacian pyramid demo on a real image (diagram 1 only)
//
// No OpenCV. Image I/O uses the single-header stb libraries:
//   stb_image.h        (load JPG/PNG)
//   stb_image_write.h  (write PNG)
// Put both headers next to this file.
//
// Builds a Gaussian pyramid (placeholder kernel) and a Laplacian pyramid on
// the GPU, checks them against an independent CPU implementation, times the
// build, and writes three PNGs:
//   gaussian_pyramid.png   levels G0..GN laid out left to right
//   laplacian_pyramid.png  levels L0..LN (band-pass detail, contrast boosted)
//   pyramids_overview.png  the two stacked, for showing someone
//
// Build (from the folder containing these files):
//   nvcc -O3 -std=c++17 demo.cu laplacian.cu -o demo
// Run (from the repo root):
//   ./laplace/demo [image] [outDir] [numLevels]
//   defaults: data/external/opencv-boat/boat1.jpg  out  6

#include "pyramid.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

// Amplification for displaying Laplacian levels. They are mostly near zero,
// so without a gain the image looks flat gray.
static const float kLapGain = 4.0f;

// ---------------------------------------------------------------------------
// Small RGB8 image type + montage helpers
// ---------------------------------------------------------------------------
struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;   // interleaved, w * h * 3
    Image() = default;
    Image(int w_, int h_, uint8_t fill) : w(w_), h(h_), rgb((size_t)w_ * h_ * 3, fill) {}
};

static uint8_t toU8(float v) {
    v = v * 255.0f + 0.5f;
    return (uint8_t)std::min(255.0f, std::max(0.0f, v));
}

// planar float (3 planes) -> interleaved RGB8. For signed Laplacian data,
// center on mid-gray and amplify.
static Image levelToImage(const std::vector<float>& planar, int w, int h, bool signedData) {
    Image im(w, h, 0);
    size_t plane = (size_t)w * h;
    for (size_t i = 0; i < plane; ++i) {
        for (int c = 0; c < 3; ++c) {
            float v = planar[c * plane + i];
            if (signedData) v = 0.5f + kLapGain * v;
            im.rgb[i * 3 + c] = toU8(v);
        }
    }
    return im;
}

static void blit(Image& dst, const Image& src, int x0, int y0) {
    for (int y = 0; y < src.h; ++y) {
        std::copy(src.rgb.begin() + (size_t)y * src.w * 3,
                  src.rgb.begin() + (size_t)(y + 1) * src.w * 3,
                  dst.rgb.begin() + ((size_t)(y0 + y) * dst.w + x0) * 3);
    }
}

// Levels left to right, top aligned, with a small gap between them.
static Image makeMontage(const std::vector<Image>& lv, int height) {
    const int gap = 8;
    int totalW = gap * ((int)lv.size() - 1);
    for (const auto& m : lv) totalW += m.w;
    Image canvas(totalW, height, 32);
    int x = 0;
    for (const auto& m : lv) {
        blit(canvas, m, x, 0);
        x += m.w + gap;
    }
    return canvas;
}

static Image stackVertical(const Image& a, const Image& b) {
    const int gap = 8;
    Image out(a.w, a.h + gap + b.h, 32);
    blit(out, a, 0, 0);
    blit(out, b, 0, a.h + gap);
    return out;
}

static bool writePng(const std::string& path, const Image& im) {
    return stbi_write_png(path.c_str(), im.w, im.h, 3, im.rgb.data(), im.w * 3) != 0;
}

// ---------------------------------------------------------------------------
// Independent CPU reference (one plane), used only for checking.
//   down:   blur with [1 4 6 4 1]/16 (separable), keep even pixels
//   expand: zero-insert (x4), then blur with the same filter
// The zero-insert form is mathematically the same as the polyphase taps the
// GPU uses, but written differently, so agreement is a real check.
// ---------------------------------------------------------------------------
static int refl(int i, int n) {
    if (n == 1) return 0;
    if (i < 0) i = -i;
    if (i >= n) i = 2 * n - 2 - i;
    return i;
}

static std::vector<float> blur5(const std::vector<float>& in, int w, int h) {
    const float k[5] = {1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
    std::vector<float> tmp((size_t)w * h), out((size_t)w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float a = 0.f;
            for (int d = -2; d <= 2; ++d) a += k[d + 2] * in[(size_t)y * w + refl(x + d, w)];
            tmp[(size_t)y * w + x] = a;
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float a = 0.f;
            for (int d = -2; d <= 2; ++d) a += k[d + 2] * tmp[(size_t)refl(y + d, h) * w + x];
            out[(size_t)y * w + x] = a;
        }
    return out;
}

static std::vector<float> cpuDown(const std::vector<float>& in, int w, int h, int& ow, int& oh) {
    std::vector<float> b = blur5(in, w, h);
    ow = (w + 1) / 2;
    oh = (h + 1) / 2;
    std::vector<float> out((size_t)ow * oh);
    for (int y = 0; y < oh; ++y)
        for (int x = 0; x < ow; ++x) out[(size_t)y * ow + x] = b[(size_t)(2 * y) * w + 2 * x];
    return out;
}

static std::vector<float> cpuExpand(const std::vector<float>& coarse, int cw, int ch, int W, int H) {
    std::vector<float> fine((size_t)W * H, 0.0f);
    for (int j = 0; j < ch; ++j)
        for (int i = 0; i < cw; ++i)
            if (2 * i < W && 2 * j < H) fine[(size_t)(2 * j) * W + 2 * i] = 4.0f * coarse[(size_t)j * cw + i];
    return blur5(fine, W, H);
}

// ---------------------------------------------------------------------------
static std::vector<float> downloadLevel(const DevicePyramid& P, int k) {
    std::vector<float> host(levelElems(P, k));
    CUDA_CHECK(cudaMemcpy(host.data(), P.level[k], host.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return host;
}

int main(int argc, char** argv) {
    std::string path = argc > 1 ? argv[1] : "data/external/opencv-boat/boat1.jpg";
    std::string outDir = argc > 2 ? argv[2] : "out";
    int reqLevels = argc > 3 ? std::atoi(argv[3]) : 6;

    int W = 0, H = 0, n = 0;
    uint8_t* pixels = stbi_load(path.c_str(), &W, &H, &n, 3);   // force RGB
    if (!pixels) {
        fprintf(stderr, "Could not read image: %s (%s)\n", path.c_str(), stbi_failure_reason());
        return 1;
    }

    // Stop adding levels once the next one would be smaller than 8 px.
    int levels = 1;
    for (int w = W, h = H; levels < reqLevels;) {
        int nw = (w + 1) / 2, nh = (h + 1) / 2;
        if (std::min(nw, nh) < 8) break;
        w = nw; h = nh; ++levels;
    }
    if (levels < 2) {
        fprintf(stderr, "Image too small for a pyramid.\n");
        stbi_image_free(pixels);
        return 1;
    }
    printf("image %dx%d, %d levels\n", W, H, levels);

    // Interleaved RGB8 -> planar float in [0,1].
    const size_t plane = (size_t)W * H;
    std::vector<float> host(plane * 3);
    for (size_t i = 0; i < plane; ++i)
        for (int c = 0; c < 3; ++c) host[c * plane + i] = pixels[i * 3 + c] / 255.0f;
    stbi_image_free(pixels);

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
    std::vector<std::vector<float>> gl(levels), ll(levels);
    for (int k = 0; k < levels; ++k) {
        gl[k] = downloadLevel(G, k);
        ll[k] = downloadLevel(L, k);
    }

    // Check channel 0 against the CPU reference.
    //  - G1 should match a blur-then-subsample exactly (same borders).
    //  - L0 = G0 - expand(G1) is compared on the interior only: the
    //    zero-insert form treats the last pixel or two at the border
    //    differently from the polyphase taps.
    {
        std::vector<float> g0(gl[0].begin(), gl[0].begin() + plane);
        int cw = 0, ch = 0;
        std::vector<float> g1ref = cpuDown(g0, W, H, cw, ch);
        const float* g1gpu = gl[1].data();
        double eDown = 0.0;
        for (size_t i = 0; i < g1ref.size(); ++i)
            eDown = std::max(eDown, (double)std::fabs(g1gpu[i] - g1ref[i]));

        std::vector<float> up = cpuExpand(g1ref, cw, ch, W, H);
        double eLap = 0.0;
        const int m = 4;
        for (int y = m; y < H - m; ++y)
            for (int x = m; x < W - m; ++x) {
                size_t i = (size_t)y * W + x;
                float ref = g0[i] - up[i];
                eLap = std::max(eLap, (double)std::fabs(ll[0][i] - ref));
            }
        printf("check G1 vs CPU blur+subsample    max err: %g\n", eDown);
        printf("check L0 vs CPU G0 - expand(G1)   max err (interior): %g\n", eLap);
    }

    // Convert levels for display and write the PNGs.
    std::vector<Image> gShow(levels), lShow(levels);
    for (int k = 0; k < levels; ++k) {
        gShow[k] = levelToImage(gl[k], G.w[k], G.h[k], false);
        // The coarsest Laplacian level is L_N = G_N, a plain image, not signed detail.
        lShow[k] = levelToImage(ll[k], L.w[k], L.h[k], k < levels - 1);
    }
    Image gMontage = makeMontage(gShow, H);
    Image lMontage = makeMontage(lShow, H);
    Image overview = stackVertical(gMontage, lMontage);

    std::filesystem::create_directories(outDir);
    bool ok = writePng(outDir + "/gaussian_pyramid.png", gMontage) &&
              writePng(outDir + "/laplacian_pyramid.png", lMontage) &&
              writePng(outDir + "/pyramids_overview.png", overview);
    if (!ok) {
        fprintf(stderr, "Failed to write PNGs to %s\n", outDir.c_str());
        return 1;
    }
    printf("wrote %s/{gaussian_pyramid,laplacian_pyramid,pyramids_overview}.png\n",
           outDir.c_str());
    printf("level sizes:");
    for (int k = 0; k < levels; ++k) printf(" %dx%d", G.w[k], G.h[k]);
    printf("\n");

    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaStreamDestroy(s));
    freePyramid(G);
    freePyramid(L);
    return 0;
}
