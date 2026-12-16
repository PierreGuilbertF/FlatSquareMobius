#include "image_png.h"

#include <zlib.h>

#include <cstdio>
#include <memory>
#include <stdexcept>

namespace {

void PutBigEndian(std::vector<uint8_t> &out, uint32_t value) {
  for (int shift = 24; shift >= 0; shift -= 8)
    out.push_back(static_cast<uint8_t>(value >> shift));
}

void WriteChunk(std::FILE *file, const char type[4], const std::vector<uint8_t> &data) {
  std::vector<uint8_t> chunk;
  PutBigEndian(chunk, static_cast<uint32_t>(data.size()));
  chunk.insert(chunk.end(), type, type + 4);
  chunk.insert(chunk.end(), data.begin(), data.end());
  // CRC covers the type and the data.
  const uLong crc = crc32(crc32(0L, Z_NULL, 0), chunk.data() + 4, chunk.size() - 4);
  PutBigEndian(chunk, static_cast<uint32_t>(crc));
  if (std::fwrite(chunk.data(), 1, chunk.size(), file) != chunk.size())
    throw std::runtime_error("Cannot write PNG data");
}

} // namespace

void WritePng(const std::string &path, int width, int height,
              const std::vector<uint8_t> &rgba) {
  if (width <= 0 || height <= 0 || rgba.size() != size_t(width) * height * 4)
    throw std::invalid_argument("Invalid image buffer");

  // Sub filter on every row compresses smooth shading well.
  const size_t stride = size_t(width) * 4;
  std::vector<uint8_t> raw(height * (stride + 1));
  for (int y = 0; y < height; ++y) {
    uint8_t *line = raw.data() + size_t(y) * (stride + 1);
    const uint8_t *source = rgba.data() + size_t(y) * stride;
    line[0] = 1;
    for (size_t i = 0; i < stride; ++i)
      line[1 + i] = static_cast<uint8_t>(source[i] - (i >= 4 ? source[i - 4] : 0));
  }
  uLongf compressed_size = compressBound(static_cast<uLong>(raw.size()));
  std::vector<uint8_t> compressed(compressed_size);
  if (compress2(compressed.data(), &compressed_size, raw.data(),
                static_cast<uLong>(raw.size()), 9) != Z_OK)
    throw std::runtime_error("PNG compression failed");
  compressed.resize(compressed_size);

  std::unique_ptr<std::FILE, int (*)(std::FILE *)> file(std::fopen(path.c_str(), "wb"),
                                                         std::fclose);
  if (!file)
    throw std::runtime_error("Cannot open " + path + " for writing");
  static const uint8_t signature[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  std::fwrite(signature, 1, sizeof(signature), file.get());

  std::vector<uint8_t> header;
  PutBigEndian(header, static_cast<uint32_t>(width));
  PutBigEndian(header, static_cast<uint32_t>(height));
  header.insert(header.end(), {8, 6, 0, 0, 0}); // 8 bit, RGBA, deflate, adaptive, no interlace
  WriteChunk(file.get(), "IHDR", header);
  WriteChunk(file.get(), "sRGB", {0}); // perceptual rendering intent
  WriteChunk(file.get(), "IDAT", compressed);
  WriteChunk(file.get(), "IEND", {});
}
