#include "stitch/io.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("stitch_io_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(dir);
    try {
        auto require = [](bool condition) { if (!condition) throw std::runtime_error("IO assertion failed"); };
        stitch::Image input(7, 3, 3);
        for (size_t i=0;i<input.pixels.size();++i) input.pixels[i] = static_cast<float>(i) / input.pixels.size();
        stitch::write_ppm(dir / "roundtrip.ppm", input);
        auto output = stitch::read_ppm(dir / "roundtrip.ppm");
        require(output.width == 7 && output.height == 3 && output.channels == 3);
        for (size_t i=0;i<input.pixels.size();++i) require(std::abs(input.pixels[i]-output.pixels[i]) <= 0.5f/255 + 1e-6f);
        { std::ofstream f(dir / "wide.ppm",std::ios::binary); f << "P6\n# comment\n1 1\n65535\n"; for (unsigned char c : {0,0,128,0,255,255}) f.put(static_cast<char>(c)); }
        auto wide = stitch::read_ppm(dir / "wide.ppm");
        require(wide.pixels[0] == 0 && wide.pixels[2] == 1 && std::abs(wide.pixels[1]-32768.0f/65535) < 1e-6f);
        // A whitespace byte is valid raster data; the reader must not skip it.
        { std::ofstream f(dir / "space.ppm",std::ios::binary); f << "P6\r\n1 1\r\n255\r\n"; f.put(' '); f.put('\n'); f.put('#'); }
        auto space = stitch::read_ppm(dir / "space.ppm"); require(space.pixels[0] == 32.0f/255 && space.pixels[1] == 10.0f/255);
        { std::ofstream f(dir / "mask.pgm",std::ios::binary); f << "P5\n2 1\n255\n"; f.put('\0'); f.put(static_cast<char>(255)); }
        auto mask = stitch::read_pgm(dir / "mask.pgm");
        require(mask.width == 2 && mask.channels == 1 && mask.pixels[0] == 0 && mask.pixels[1] == 1);
        for (const auto* header : {"P6\n999999 999999\n255\n", "P6\n0 3\n255\n", "P3\n1 1\n255\n", "P6\n1 1\n256\nX", "P6\n1 1\n1\nXYZ"}) {
            { std::ofstream f(dir / "bad.ppm",std::ios::binary); f << header; }
            bool rejected = false; try { (void)stitch::read_ppm(dir / "bad.ppm"); } catch (const std::exception&) { rejected = true; }
            require(rejected);
        }
        std::filesystem::remove_all(dir);
        std::cout << "IO tests passed\n";
    } catch (const std::exception& e) { std::filesystem::remove_all(dir); std::cerr << e.what() << '\n'; return 1; }
}
