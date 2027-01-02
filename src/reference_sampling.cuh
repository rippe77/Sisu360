// Sampling and colour conversion ported from reframe360 stitch.blood and max_eac.blood.
#pragma once
#include "seam_samples.cuh"
#include <array>

namespace sisu360::reference {
// Keep the fork's operation order. A mathematically equivalent cubic can
// change the last RGB48 code, especially after weighting two lenses.
struct Taps {
    float a, b, c, d;
};

S360_HD inline Taps catmull_rom(float t) {
    return {((1 - .5f * t) * t - .5f) * t, (1.5f * t - 2.5f) * t * t + 1,
            ((2 - 1.5f * t) * t + .5f) * t, (.5f * t - .5f) * t * t};
}

// A projected sample reads 16 luma and eight chroma codes. Expand the
// 256 possible input values once for planar 8-bit software decoding.
struct PlaneLevels {
    std::array<float, 256> luma{}, chroma{};

    constexpr explicit PlaneLevels(bool full) {
        for (int i = 0; i < 256; ++i) {
            luma[i] = float(limited10(i * 4, full, false) * 64);
            chroma[i] = float(limited10(i * 4, full, true) * 64);
        }
    }
};

// Read logical P010 values in place. The origin is a luma column in the
// decoded picture, including packed proxies and the split outer MAX faces.
struct Region {
    const Surface& s;
    int offset;

    S360_HD float level(int channel, int x, int y) const {
        const bool chroma = channel != 0;
        const bool paired = chroma && s.packed;
        int column = x + (chroma ? offset / 2 : offset);
        if (paired)
            column = 2 * column + channel - 1;
        const int value = level10(s, paired ? 1 : channel, y, column);
        return float(limited10(value, s.full, chroma) * 64);
    }

    // The caller guarantees a complete 4 x 4 footprint inside the region.
    template <class Read>
    S360_HD static Vec filter(float x, float y, Read read) {
        const int i = int(x), j = int(y);
        const auto across = catmull_rom(x - i);
        const auto down = catmull_rom(y - j);
        auto column = [&](int k) {
            return read(0, k, j - 1) * down.a + read(0, k, j) * down.b +
                   read(0, k, j + 1) * down.c + read(0, k, j + 2) * down.d;
        };
        const float luma = column(i - 1) * across.a + column(i) * across.b +
                           column(i + 1) * across.c + column(i + 2) * across.d;
        const float u = x * .5f, v = y * .5f - .25f;
        const int ix = int(u), iy = int(v);
        auto chroma = [&](int channel) {
            auto vertical = [&](int k) {
                const float a = read(channel, k, iy);
                return a + (read(channel, k, iy + 1) - a) * (v - iy);
            };
            const float left = vertical(ix);
            return left + (vertical(ix + 1) - left) * (u - ix);
        };
        return {luma, chroma(1), chroma(2)};
    }

    S360_HD Vec interior(float x, float y) const {
#ifndef __CUDA_ARCH__
        if (s.depth == 8 && !s.packed) {
            static constexpr PlaneLevels full(true), limited(false);
            const auto& levels = s.full ? full : limited;
            return filter(x, y, [&](int channel, int i, int j) {
                const auto* row = s.planes[channel] + std::ptrdiff_t(j) * s.pitch[channel];
                const int col = i + (channel ? offset / 2 : offset);
                return (channel ? levels.chroma : levels.luma)[row[col]];
            });
        }
#endif
        return filter(x, y, [&](int channel, int i, int j) { return level(channel, i, j); });
    }

    // The MAX boundary path interpolates horizontally first, within one face.
    S360_HD Vec edge(float x, float y, int width) const {
        x = bounded(x, 0.f, float(width - 1));
        y = bounded(y, 0.f, float(s.height - 1));
        auto bilinear = [&](int channel, int w, int h, float u, float v) {
            const int i = int(u) < w - 1 ? int(u) : w - 2;
            const int j = int(v) < h - 1 ? int(v) : h - 2;
            const float across = u - i;
            auto row = [&](int k) {
                return level(channel, i, k) * (1 - across) + level(channel, i + 1, k) * across;
            };
            const float upper = row(j);
            return upper + (row(j + 1) - upper) * (v - j);
        };
        const int w = width / 2, h = s.height / 2;
        const float u = bounded(x * .5f, 0.f, float(w - 1));
        const float v = bounded(y * .5f - .25f, 0.f, float(h - 1));
        return {bilinear(0, width, s.height, x, y), bilinear(1, w, h, u, v),
                bilinear(2, w, h, u, v)};
    }
};

// Blend recorded values before applying the limited-range BT.709 matrix.
S360_HD inline Vec to_bgr(Vec recorded) {
    const float y = (recorded.x - 4096) / 56064;
    const float cb = (recorded.y - 32768) / 57344;
    const float cr = (recorded.z - 32768) / 57344;
    return {y + 1.8556f * cb, y - .187324f * cb - .468124f * cr, y + 1.5748f * cr};
}
} // namespace sisu360::reference
