#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Writes an 8-bit RGBA PNG (straight alpha, tagged sRGB) using zlib.
// `rgba` holds width * height * 4 bytes, top row first.
void WritePng(const std::string &path, int width, int height,
              const std::vector<uint8_t> &rgba);
