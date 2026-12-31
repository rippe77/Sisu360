#pragma once

struct AVFormatContext;
struct AVStream;

namespace sisu360 {
// Reads through the first GPMF packet. Rewind the demuxer before decoding.
void validate_max(AVFormatContext&, const AVStream& upper, const AVStream& lower);
}
