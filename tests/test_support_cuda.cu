#include "../gpu/internal.cuh"
#include <iostream>
#include <random>

using namespace stitch;
namespace {
void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

void check_fill(int width, int height, int pattern, std::mt19937 &random) {
    Image input(width, height, 3), coverage(width, height, 1);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            const bool valid = pattern == 0 ? true : pattern == 1 ? false :
                pattern == 2 ? (x == width / 2 && y == height / 2) :
                pattern == 3 ? ((x / 7 + y / 5) % 5 != 0) : random() % 11 == 0;
            coverage(x, y) = valid ? 1.0f : 0.0f;
            for (int c = 0; c < 3; ++c)
                input(x, y, c) = float((y * width + x) * 3 + c);
        }
    // Keep random fixtures nonempty, including single-row/column shapes.
    if (pattern >= 2) coverage(0, 0) = 1;
    auto expected = input;
    if (pattern != 1) extend_into_uncovered(expected, coverage);
    Image actual(width, height, 3);
    const auto count = coverage.pixels.size();
    int host_status = 0;
    gpu::Stream stream;
    gpu::DeviceBuffer staging(input.pixels.size()), support(count), distance(count), seed(count), flags(2);
    gpu::DevicePyramid planar(width, height, 3, 1);
    gpu::CompletionGuard completion{stream.value};
    gpu::check(cudaMemsetAsync(flags.data, 0, 2 * sizeof(int), stream.value), "reset test flags");
    gpu::check(cudaMemcpyAsync(staging.data, input.pixels.data(), input.pixels.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream.value), "upload test image");
    gpu::check(cudaMemcpyAsync(support.data, coverage.pixels.data(), count * sizeof(float),
                               cudaMemcpyHostToDevice, stream.value), "upload test support");
    gpu::pack_interleaved(staging.data, planar.levels.front(), stream.value);
    gpu::extend_support(planar.levels.front(), support.data, reinterpret_cast<int *>(distance.data),
                         reinterpret_cast<int *>(seed.data), reinterpret_cast<int *>(flags.data), stream.value);
    gpu::unpack_interleaved(planar.levels.front(), staging.data, stream.value);
    gpu::check(cudaMemcpyAsync(actual.pixels.data(), staging.data, actual.pixels.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream.value), "download test image");
    gpu::check(cudaMemcpyAsync(&host_status, flags.data, sizeof(int), cudaMemcpyDeviceToHost, stream.value),
               "download test flags");
    gpu::check(cudaStreamSynchronize(stream.value), "finish support test");
    completion.pending = false;
    if (pattern == 1) require(host_status == 1, "Empty support not rejected");
    else {
        require(host_status == 0, "Valid support rejected");
        require(actual.pixels == expected.pixels, "GPU support fill differs from CPU BFS, including ties");
    }
}
} // namespace

int main() {
    if (!cuda_available()) return 77;
    try {
        std::mt19937 random(379);
        for (auto shape : std::vector<std::pair<int, int>>{{1, 1}, {1, 53}, {67, 1}, {7, 5}, {37, 29}, {641, 513}})
            for (int pattern = 0; pattern < 9; ++pattern)
                check_fill(shape.first, shape.second, pattern, random);
        std::cout << "54 exact CPU BFS/GPU support comparisons passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
