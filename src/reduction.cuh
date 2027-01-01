// Match the joined software-decoder area reduction used for X4 shots.
#pragma once
#include "seam_samples.cuh"

namespace sisu360::reference {
// Logical Y, Cb and Cr planes span both lenses, even on dual-track input.
// A left-sited chroma footprint can straddle the join between them.
struct Reduction {
    Surface input[2];
    int divisor;

    S360_HD int sample(int channel, int x, int y) const {
        const int half = input[0].width / (channel ? 2 : 1);
        const bool right = x >= half;
        const Surface& s = input[int(right)];
        const int col = right ? x - half : x;
        if (channel && s.packed)
            return level10(s, 1, y, 2 * col + channel - 1);
        return level10(s, channel, y, col);
    }

    // Horizontal sums use 5 fractional bits. Reproduce the first column
    // of FFmpeg's left-sited Q14 filter, including its rounded cumulative
    // coefficients. The rest has a uniform interior and two fractional taps.
    S360_HD int horizontal(int channel, int x, int row) const {
        const int r = divisor;
        const int shift = channel && input[0].chroma_x == 0 ? r - 1 : 0;
        const int base = x * r - shift / 4;
        int line = 0;
        if (shift && x == 0) {
            const int total = r * 4 - shift % 4;
            int previous = 0;
            for (int i = 0; i < r; ++i) {
                const int next = i + 1 == r ? 16384 : ((i + 1) * 65536 + total / 2) / total;
                line += (next - previous) * sample(channel, base + i < 0 ? 0 : base + i, row);
                previous = next;
            }
            return line >> 9;
        }
        for (int i = 0; i < r; ++i)
            line += sample(channel, base + i, row);
        line *= 4;
        if (shift)
            line +=
                (shift % 4) * (sample(channel, base - 1, row) - sample(channel, base + r - 1, row));
        return line * 8 / r;
    }

    S360_HD int area(int channel, int x, int y) const {
        const int r = divisor;
        const bool narrow = input[0].full && input[0].depth == 8;
        const int rows = input[0].height / (channel ? 2 : 1) / r;
        // The extra range conversion keeps an 8-bit intermediate only for
        // full-range 8-bit material. In the x86 software reference FFmpeg
        // rounds the last two luma rows and last chroma row separately.
        const bool vector_row = narrow && y < rows - (channel ? 1 : 2);
        int sum = 0;
        for (int i = 0; i < r; ++i) {
            const int line = horizontal(channel, x, y * r + i);
            sum += vector_row ? line / (16 * r) : line;
        }
        int value;
        if (vector_row)
            value = 4 * ((sum + 3 + r / 2) / 8);
        else if (narrow)
            value = 4 * ((sum + 64 * r) / (128 * r));
        else
            value = (sum + 16 * r) / (32 * r);
        return limited10(value, input[0].full, channel != 0);
    }
};

struct ReducedPicture {
    std::uint8_t* plane[2];
    int pitch[2], width, height, start;

    S360_HD void write(const Reduction& source, int x, int y) const {
        auto* luma = reinterpret_cast<std::uint16_t*>(plane[0] + std::ptrdiff_t(y) * pitch[0]);
        luma[x] = std::uint16_t(source.area(0, x + start, y) * 64);
        if (y < height / 2) {
            auto* uv = reinterpret_cast<std::uint16_t*>(plane[1] + std::ptrdiff_t(y) * pitch[1]);
            uv[x] = std::uint16_t(source.area(1 + x % 2, (x + start) / 2, y) * 64);
        }
    }
};
} // namespace sisu360::reference

#ifdef SISU360_CUDA
#include <cuda.h>
namespace sisu360 {
void reduce_cuda(const reference::Reduction&, const reference::ReducedPicture&, CUcontext,
                 CUstream);
}
#endif
