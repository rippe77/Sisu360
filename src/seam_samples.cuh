// Plane reads used by the CPU and optional CUDA overlap gather.
#pragma once
#include "seam.hpp"
#include <cstddef>

namespace sisu360 {
// Read the decoded value without interpolating across a face or a lens edge.
S360_HD inline int level10(const Surface& s, int plane, int row, int col) {
    const auto* p = s.planes[plane] + std::ptrdiff_t(row) * s.pitch[plane];
    if (s.depth == 8)
        return p[col] * 4;
    return reinterpret_cast<const std::uint16_t*>(p)[col] >> (s.packed ? 6 : 0);
}

S360_HD constexpr int limited10(int value, bool full, bool chroma) {
    if (!full)
        return value;
    // FFmpeg 9.1 scale=out_range=tv,format=p010le, no resize. A direct
    // 876/1023 or 896/1023 rounding differs at some codes. These integer
    // slopes and rounding offsets reproduce the measured 8/10-bit ramps.
    return 64 + (chroma ? (value * 7175 + 4228) : (value * 7015 + 4064)) / 8192;
}

namespace seam {
S360_HD inline Levels nearest(const Surface& s, int x, int y) {
    const int col = s.packed ? (x / 2) * 2 : x / 2;
    const int luma = level10(s, 0, y, x);
    const int cb = level10(s, 1, y / 2, col);
    const int cr = level10(s, s.packed ? 1 : 2, y / 2, col + int(s.packed));
    return {static_cast<std::uint16_t>(limited10(luma, s.full, false) * 64),
            static_cast<std::uint16_t>(limited10(cb, s.full, true) * 64),
            static_cast<std::uint16_t>(limited10(cr, s.full, true) * 64)};
}

S360_HD inline Pair gather(const Surface& front, const Surface& back, const Spot& spot) {
    return {nearest(front, spot.x[0], spot.y[0]), nearest(back, spot.x[1], spot.y[1])};
}
} // namespace seam
} // namespace sisu360
