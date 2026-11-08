#include "stitch/io.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace stitch {
namespace {
std::string token(std::istream& stream) {
    std::string value;
    for (;;) {
        const int c = stream.peek();
        if (c == '#') { stream.ignore(std::numeric_limits<std::streamsize>::max(), '\n'); continue; }
        if (c != EOF && std::isspace(static_cast<unsigned char>(c))) { stream.get(); continue; }
        break;
    }
    while (stream.peek() != EOF && stream.peek() != '#' &&
           !std::isspace(static_cast<unsigned char>(stream.peek()))) value += char(stream.get());
    if (value.empty()) throw std::runtime_error("Incomplete PPM header");
    return value;
}
int number(std::istream& stream) {
    const auto value = token(stream);
    if (!std::all_of(value.begin(), value.end(), [](unsigned char c) { return std::isdigit(c); }))
        throw std::runtime_error("Invalid PPM integer");
    size_t used = 0;
    const int result = std::stoi(value, &used);
    if (used != value.size() || result <= 0) throw std::runtime_error("Invalid PPM dimension or range");
    return result;
}
Image read_netpbm(const std::filesystem::path& path, const char* magic, int channels) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("Cannot open input: " + path.string());
    if (token(stream) != magic) throw std::runtime_error("Expected binary Netpbm " + std::string(magic) + ": " + path.string());
    const int width = number(stream), height = number(stream), maxval = number(stream);
    if (maxval > 65535) throw std::runtime_error("PPM maxval exceeds 65535");
    const int separator = stream.get();
    if (separator == EOF || !std::isspace(static_cast<unsigned char>(separator)))
        throw std::runtime_error("Missing PPM raster separator");
    // Accept the common Windows CRLF header, without consuming raster whitespace.
    if (separator == '\r' && stream.peek() == '\n') stream.get();
    const auto samples = static_cast<unsigned long long>(width) * height * channels;
    const int bytes_per_sample = maxval > 255 ? 2 : 1;
    const auto offset = stream.tellg();
    stream.seekg(0, std::ios::end);
    const auto end = stream.tellg();
    if (samples > std::numeric_limits<unsigned long long>::max()/bytes_per_sample ||
        offset < 0 || end < offset || static_cast<unsigned long long>(end - offset) < samples * bytes_per_sample)
        throw std::runtime_error("Truncated PPM raster");
    stream.seekg(offset);
    Image result(width, height, channels);
    std::array<unsigned char,65536> buffer{};
    for (std::size_t start=0;start<result.pixels.size();) {
        const auto count=std::min(result.pixels.size()-start,buffer.size()/bytes_per_sample);
        stream.read(reinterpret_cast<char*>(buffer.data()),static_cast<std::streamsize>(count*bytes_per_sample));
        if(!stream) throw std::runtime_error("Failed reading PPM raster");
        for(std::size_t i=0;i<count;++i) {
            unsigned value=buffer[i*bytes_per_sample];
            if(bytes_per_sample==2) value=value*256+buffer[i*2+1];
            if(value>static_cast<unsigned>(maxval)) throw std::runtime_error("PPM sample exceeds maxval");
            result.pixels[start+i]=static_cast<float>(value)/maxval;
        }
        start+=count;
    }
    return result;
}
}
Image read_ppm(const std::filesystem::path& path) { return read_netpbm(path, "P6", 3); }
Image read_pgm(const std::filesystem::path& path) { return read_netpbm(path, "P5", 1); }
void write_ppm(const std::filesystem::path& path, const Image& image) {
    if (image.width <= 0 || image.height <= 0 || image.channels != 3 ||
        image.pixels.size() != static_cast<size_t>(image.width) * image.height * 3)
        throw std::invalid_argument("PPM output requires a valid RGB image");
    for (float value : image.pixels)
        if (!std::isfinite(value)) throw std::invalid_argument("Cannot write nonfinite image");
    std::ofstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("Cannot open output: " + path.string());
    stream << "P6\n" << image.width << ' ' << image.height << "\n255\n";
    std::array<unsigned char,65536> buffer{};
    for(std::size_t start=0;start<image.pixels.size();) {
        const auto count=std::min(image.pixels.size()-start,buffer.size());
        for(std::size_t i=0;i<count;++i) buffer[i]=static_cast<unsigned char>(std::lround(std::clamp(image.pixels[start+i],0.0f,1.0f)*255));
        stream.write(reinterpret_cast<const char*>(buffer.data()),static_cast<std::streamsize>(count));
        start+=count;
    }
    if (!stream) throw std::runtime_error("Failed writing output: " + path.string());
}
}
