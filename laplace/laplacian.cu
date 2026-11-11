#include "pyramid.h"

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                    cudaGetErrorString(err__), __FILE__, __LINE__);           \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// ---- Device helpers ---- //
// border policy
// when filter reaches past edge of image, this function gives which real pixel to use
__device__ __forceinline__ int reflect101(int i, int n) {
    if (n == 1) return 0;
    if (i < 0) i = -i;
    if (i >= n) i = 2 * n - 2 - i;
    return i;
}

// given fine level pixel (p), return which coarse pixels contribute to it & with what weights
//   even p = 2i   -> coarse i-1, i, i+1 with weights 1/8, 6/8, 1/8
//   odd  p = 2i+1 -> coarse i, i+1      with weights 4/8, 4/8
__device__ __forceinline__ void upTaps(int p, int& start, int& n, float wt[3]) {
    int i = p >> 1;
    if ((p & 1) == 0) {
        start = i - 1; n = 3;
        wt[0] = 0.125f; wt[1] = 0.75f; wt[2] = 0.125f;
    } 
    else {
        start = i; n = 2;
        wt[0] = 0.5f; wt[1] = 0.5f; wt[2] = 0.0f;
    }
}

// returns value the upsampled coarse image would have at fine pixel (x, y)
// expand(src)(x, y) for one plane. src is (sw x sh), (x, y) in fine coords.
__device__ __forceinline__ float expandAt(const float* __restrict__ src,
                                          int sw, int sh, int x, int y) {
    int xs, nx, ys, ny;
    float wx[3], wy[3];
    // call upTaps to get contributing coarse columns & rows and their weights
    upTaps(x, xs, nx, wx);
    upTaps(y, ys, ny, wy);

    // loop over rows & columns, reflecting each index with reflect101 against the coarse size
    // accumulate wy[j] * wx[i] * src[yy * sw + xx]
    float acc = 0.0f;
    for (int j = 0; j < ny; ++j) {
        int yy = reflect101(ys + j, sh);
        float row = 0.0f;
        for (int i = 0; i < nx; ++i) {
            int xx = reflect101(xs + i, sw);
            row += wx[i] * src[yy * sw + xx];
        }
        acc += wy[j] * row;
    }
    return acc;
}

// host-side kernel launcher helpers
// kBlock is 256 threads per block
// gridFor rounds up to get enough blocks to cover image
static dim3 gridFor(int w, int h, int channels) {
    return dim3((w + 15) / 16, (h + 15) / 16, channels);
}

static const dim3 kBlock(16, 16, 1);

// ---- Placeholder Gaussian down-sample ---- //
// ----------------------------------------------------------- //
// ----------------------------------------------------------- //
// ----------------------------------------------------------- //
__global__ void gaussianDownKernel(const float* __restrict__ in, float* __restrict__ out,
                                   int w, int h, int ow, int oh) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= ow || y >= oh) return;
    const float* inC = in + (size_t)blockIdx.z * w * h;
    float* outC = out + (size_t)blockIdx.z * ow * oh;
    const float k[5] = {1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
    float acc = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        int yy = reflect101(2 * y + dy, h);
        for (int dx = -2; dx <= 2; ++dx) {
            int xx = reflect101(2 * x + dx, w);
            acc += k[dy + 2] * k[dx + 2] * inC[yy * w + xx];
        }
    }
    outC[y * ow + x] = acc;
}

// Level 0 must already hold the source image on the device.
void buildGaussianPlaceholder(DevicePyramid& G, cudaStream_t s) {
    for (int k = 0; k + 1 < G.numLevels; ++k) {
        gaussianDownKernel<<<gridFor(G.w[k + 1], G.h[k + 1], G.channels), kBlock, 0, s>>>(
            G.level[k], G.level[k + 1], G.w[k], G.h[k], G.w[k + 1], G.h[k + 1]);
    }
    CUDA_CHECK(cudaGetLastError());
}
// ----------------------------------------------------------- //
// ----------------------------------------------------------- //
// ----------------------------------------------------------- //

// Laplacian level k = Gaussian level k - expand(Gaussian level k + 1)
__global__ void laplacianLevelKernel(const float* __restrict__ G,
                                     const float* __restrict__ Gn,
                                     float* __restrict__ L,
                                     int w, int h, int nw, int nh) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return; // non existent pixel
    size_t c = blockIdx.z;
    const float* Gc  = G + c * w * h;
    const float* Gnc = Gn + c * nw * nh;
    float* Lc = L + c * w * h;
    Lc[y * w + x] = Gc[y * w + x] - expandAt(Gnc, nw, nh, x, y);
}

// G and L must have identical geometry.
void buildLaplacian(const DevicePyramid& G, DevicePyramid& L, cudaStream_t s) {
    int N = G.numLevels - 1;
    for (int k = 0; k < N; ++k) {
        laplacianLevelKernel<<<gridFor(G.w[k], G.h[k], G.channels), kBlock, 0, s>>>(
            G.level[k], G.level[k + 1], L.level[k],
            G.w[k], G.h[k], G.w[k + 1], G.h[k + 1]);
    }
    CUDA_CHECK(cudaMemcpyAsync(L.level[N], G.level[N], levelElems(G, N) * sizeof(float),
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaGetLastError());
}