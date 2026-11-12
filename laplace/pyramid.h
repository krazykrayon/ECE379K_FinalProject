// pyramid.h -- shared pyramid container + API declarations
//
// Layout: planar float32. A level with `channels` planes stores plane c at
// offset c * w * h inside that level.
// Level sizes: next = ((w + 1) / 2, (h + 1) / 2)  (matches OpenCV pyrDown).
// Borders: reflect-101 (OpenCV default).
 
#ifndef PYRAMID_H
#define PYRAMID_H
 
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
 
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                    cudaGetErrorString(err__), __FILE__, __LINE__);           \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// ---- Pyramid Container ---- //
struct DevicePyramid {
    int numLevels = 0;
    int channels = 0;
    std::vector<int> w, h;      // per level dimensions
    std::vector<float*> level;  // per-level device pointers
    float* base = nullptr;
};

// returns number of floats stored at level k of a pyramid
// channels * width * height
static size_t levelElems(const DevicePyramid& p, int k) {
    return (size_t)p.channels * p.w[k] * p.h[k];
}

inline void freePyramid(DevicePyramid& p) {
    if (p.base) CUDA_CHECK(cudaFree(p.base));
    p = DevicePyramid{};
}

// sets up a DevicePyramid for a given image size & reserves block of GPU memory all levels share
inline void allocPyramid(DevicePyramid& p, int width, int height, int numLevels, int channels) {
    // avoid leak on re-alloc    
    if (p.base) freePyramid(p);
    
    // record shape
    p.numLevels = numLevels;
    p.channels  = channels;
    p.w.resize(numLevels);
    p.h.resize(numLevels);
    p.level.resize(numLevels);

    // compute each level's dimensions
    // level 0 is full size, each next level is half previous
    p.w[0] = width;
    p.h[0] = height;
    for (int k = 1; k < numLevels; ++k) {
        p.w[k] = (p.w[k-1] + 1) / 2;
        p.h[k] = (p.h[k-1] + 1) / 2;
    }

    // allocate once
    auto alignUp = [](size_t n) { return (n + 63) & ~(size_t)63; };
    size_t total = 0;
    for (int k = 0; k < numLevels; ++k) {
        total += alignUp(levelElems(p, k));
    }
    CUDA_CHECK(cudaMalloc(&p.base, total * sizeof(float)));

    // each p.level[k] is a pointer into that block
    size_t offset = 0;
    for (int k = 0; k < numLevels; ++k) {
        p.level[k] = p.base + offset;
        offset += alignUp(levelElems(p, k));
    }
}

// ---- Implemented in laplacian.cu ------------------------------------------
 
// PLACEHOLDER Gaussian pyramid. Level 0 must already hold the source image on the device. 
// Replace with the real Gaussian library at integration.
void buildGaussianPlaceholder(DevicePyramid& G, cudaStream_t s);
 
// L_k = G_k - expand(G_{k+1}) for k < N, and L_N = G_N.
// G and L must have identical geometry (same dims, levels, channels).
void buildLaplacian(const DevicePyramid& G, DevicePyramid& L, cudaStream_t s);
 
#endif  // PYRAMID_H