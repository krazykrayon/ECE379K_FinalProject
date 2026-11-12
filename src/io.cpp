#include "stitch/io.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace stitch {
namespace {
std::string lowercase_ext(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}
void put_be32(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    buf.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>(v & 0xFFu));
}
std::uint32_t crc32_bytes(const std::uint8_t* data, std::size_t len) {
    std::uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}
void write_png_chunk(std::ofstream& out, const char type[4], const std::vector<std::uint8_t>& payload) {
    std::vector<std::uint8_t> chunk;
    chunk.reserve(12 + payload.size());
    put_be32(chunk, static_cast<std::uint32_t>(payload.size()));
    for (int i = 0; i < 4; ++i) chunk.push_back(static_cast<std::uint8_t>(type[i]));
    chunk.insert(chunk.end(), payload.begin(), payload.end());
    const std::uint32_t crc = crc32_bytes(chunk.data() + 4, 4 + payload.size());
    put_be32(chunk, crc);
    out.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
}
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

void write_png(const std::filesystem::path& path, const Image& image) {
    if (image.width <= 0 || image.height <= 0 || (image.channels != 3 && image.channels != 1) ||
        image.pixels.size() != static_cast<std::size_t>(image.width) * image.height * image.channels)
        throw std::invalid_argument("PNG output requires a valid 1- or 3-channel image");
    for (float value : image.pixels)
        if (!std::isfinite(value)) throw std::invalid_argument("Cannot write nonfinite image to PNG");

    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open PNG output: " + path.string());

    constexpr std::uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    out.write(reinterpret_cast<const char*>(sig), 8);

    std::vector<std::uint8_t> ihdr;
    put_be32(ihdr, static_cast<std::uint32_t>(image.width));
    put_be32(ihdr, static_cast<std::uint32_t>(image.height));
    ihdr.push_back(8); // bit depth
    ihdr.push_back(image.channels == 3 ? 2 : 0); // color type: 2=RGB, 0=Grayscale
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    write_png_chunk(out, "IHDR", ihdr);

    const std::size_t row_bytes = 1 + static_cast<std::size_t>(image.width) * image.channels;
    std::vector<std::uint8_t> raw(row_bytes * image.height);
    for (int y = 0; y < image.height; ++y) {
        std::uint8_t* row = raw.data() + static_cast<std::size_t>(y) * row_bytes;
        row[0] = 0; // filter type 0 (None)
        for (int x = 0; x < image.width; ++x) {
            for (int c = 0; c < image.channels; ++c) {
                const float v = std::clamp(image(x, y, c), 0.0f, 1.0f);
                row[1 + x * image.channels + c] = static_cast<std::uint8_t>(std::lround(v * 255.0f));
            }
        }
    }

    // Wrap raw scanlines in RFC 1950 zlib + RFC 1951 uncompressed DEFLATE blocks
    std::vector<std::uint8_t> idat;
    idat.reserve(raw.size() + (raw.size() / 65535 + 1) * 5 + 6);
    idat.push_back(0x78);
    idat.push_back(0x01);

    std::uint32_t s1 = 1, s2 = 0;
    std::size_t offset = 0;
    while (offset < raw.size()) {
        const std::uint16_t block_len = static_cast<std::uint16_t>(
            std::min<std::size_t>(65535, raw.size() - offset));
        const bool is_final = (offset + block_len >= raw.size());
        idat.push_back(is_final ? 0x01 : 0x00);
        idat.push_back(static_cast<std::uint8_t>(block_len & 0xFFu));
        idat.push_back(static_cast<std::uint8_t>((block_len >> 8) & 0xFFu));
        const std::uint16_t nlen = static_cast<std::uint16_t>(~block_len);
        idat.push_back(static_cast<std::uint8_t>(nlen & 0xFFu));
        idat.push_back(static_cast<std::uint8_t>((nlen >> 8) & 0xFFu));
        for (std::size_t i = 0; i < block_len; ++i) {
            const std::uint8_t b = raw[offset + i];
            idat.push_back(b);
            s1 = (s1 + b) % 65521u;
            s2 = (s2 + s1) % 65521u;
        }
        offset += block_len;
    }
    const std::uint32_t adler = (s2 << 16) | s1;
    put_be32(idat, adler);
    write_png_chunk(out, "IDAT", idat);
    write_png_chunk(out, "IEND", {});
    if (!out) throw std::runtime_error("Failed writing PNG output: " + path.string());
}

Image read_image_auto(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path))
        throw std::runtime_error("Cannot open input: " + path.string());
    const std::string ext = lowercase_ext(path);
    if (ext == ".ppm") return read_ppm(path);
    if (ext == ".pgm") return read_pgm(path);
    // Check if a sibling .ppm file already exists (e.g. data/external/opencv-boat/boat1.ppm)
    std::filesystem::path sibling_ppm = path;
    sibling_ppm.replace_extension(".ppm");
    if (std::filesystem::exists(sibling_ppm)) {
        return read_ppm(sibling_ppm);
    }
    // Otherwise convert via python3 (Pillow/OpenCV) or ImageMagick/ffmpeg into a temporary PPM
    const auto tmp_ppm = std::filesystem::temp_directory_path() /
                         ("stitch_tmp_" + path.stem().string() + ".ppm");
    const std::string py_cmd =
        "python3 -c \"import sys; p,o=sys.argv[1],sys.argv[2]; "
        "from PIL import Image; im=Image.open(p).convert('RGB'); im.save(o, 'PPM')\" \"" +
        path.string() + "\" \"" + tmp_ppm.string() + "\" 2>/dev/null || "
        "python3 -c \"import sys,cv2; p,o=sys.argv[1],sys.argv[2]; "
        "im=cv2.imread(p,cv2.IMREAD_COLOR); assert im is not None; cv2.imwrite(o,im)\" \"" +
        path.string() + "\" \"" + tmp_ppm.string() + "\" 2>/dev/null || "
        "convert \"" + path.string() + "\" \"" + tmp_ppm.string() + "\" 2>/dev/null";
    if (std::system(py_cmd.c_str()) == 0 && std::filesystem::exists(tmp_ppm)) {
        auto img = read_ppm(tmp_ppm);
        std::filesystem::remove(tmp_ppm);
        return img;
    }
    throw std::runtime_error("Unsupported image format or missing sibling .ppm for: " + path.string());
}

void write_image_auto(const std::filesystem::path& path, const Image& image) {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    const std::string ext = lowercase_ext(path);
    if (ext == ".ppm") {
        write_ppm(path, image);
        return;
    }
    if (ext == ".png") {
        write_png(path, image);
        return;
    }
    if (ext == ".jpg" || ext == ".jpeg") {
        // Write PNG first, then convert to JPG if sips/python3/convert is available; otherwise keep PNG+PPM
        std::filesystem::path png_path = path;
        png_path.replace_extension(".png");
        write_png(png_path, image);
        const std::string cmd =
            "sips -s format jpeg \"" + png_path.string() + "\" --out \"" + path.string() + "\" >/dev/null 2>&1 || "
            "python3 -c \"import sys; from PIL import Image; Image.open(sys.argv[1]).convert('RGB').save(sys.argv[2], quality=92)\" \"" +
            png_path.string() + "\" \"" + path.string() + "\" >/dev/null 2>&1 || "
            "python3 -c \"import sys,cv2; cv2.imwrite(sys.argv[2], cv2.imread(sys.argv[1]))\" \"" +
            png_path.string() + "\" \"" + path.string() + "\" >/dev/null 2>&1 || "
            "convert \"" + png_path.string() + "\" \"" + path.string() + "\" >/dev/null 2>&1";
        (void)std::system(cmd.c_str());
        return;
    }
    write_png(path, image);
}
}
