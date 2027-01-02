#pragma once

#include <cstdint>
#include <span>
#include <vector>

struct AVFormatContext;

namespace sisu360::test {
void check_ffmpeg(int status, const char* label);
std::vector<int16_t> read_pcm(const char* audio, int channels);
void write_mp4(AVFormatContext* input, std::span<const int16_t> pcm, const char* filename, int channels,
               int fps_num, int fps_den);
}
