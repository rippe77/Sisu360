// Private reframe360 matching port. See THIRD_PARTY_NOTICES.md.
#pragma once
#include "math.hpp"
#include <array>
#include <cstdint>
#include <span>

namespace sisu360::seam {
inline constexpr int steps = seam_steps, columns = 4, rows = 71, choices = 40;
inline constexpr int count = steps * columns * rows;
inline constexpr double row_height = .0024;

// Left-aligned P010 levels, sampled at the nearest luma pixel and its UV pair.
struct Levels {
    std::uint16_t y, cb, cr;
};
struct Pair {
    Levels front, back;
};
struct Spot {
    std::uint16_t x[2], y[2];
};
// One private device buffer per CUDA source. The calibrated locations are
// immutable. Only the source reader writes to the sample area.
struct DeviceSamples {
    Spot spots[count];
    Pair pairs[count];
};
struct Bin {
    double apart; // radians, back minus front
    Vec colour;   // Y, Cb, Cr, front minus back
    int choice;   // discrete match before refinement and temporal filtering
};
using Result = std::array<Bin, steps>;
using Costs = std::array<std::array<float, choices>, steps>;
using Path = std::array<int, steps>;

float mismatch(std::span<const Pair> strip, int step, int choice);
Path smoothest(const Costs& costs);
double refined(const std::array<float, choices>& curve, int choice);
Result compare(std::span<const Pair> strip, const Result* previous, double settle_frames);
} // namespace sisu360::seam
