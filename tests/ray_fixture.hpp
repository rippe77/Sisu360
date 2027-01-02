#pragma once
#include "reference_camera.hpp"
#include <array>
#include <bit>
#include <cstdint>
#include <stdexcept>

namespace test {
// The fork generator folds each double as two words, high word first.
// Comparing before the float cast catches drifts that only affect rare cells.
inline uint64_t mix_bits(uint64_t sum, double value) {
    constexpr uint64_t prime = 4294967291;
    const auto bits = std::bit_cast<uint64_t>(value);
    sum = (sum * 65537 + (bits >> 32)) % prime;
    return (sum * 65537 + (bits & 0xffffffff)) % prime;
}

inline constexpr const char* projection_names[] = {"rectilinear", "stereographic", "panini",
                                                   "fisheye"};

inline constexpr int ray_count = 257;
using Rays = std::array<sisu360::Vec64, ray_count>;

S360_HD inline int ray_vertex(int i, int step, int extent) {
    return 8 * ((i * step) % ((extent + 7) / 8 + 1));
}

template <class Draw> void check_rays(Draw draw) {
    struct RaySet {
        int width, height, projection;
        double fov;
        uint32_t checksum;
    };
    constexpr RaySet sets[] = {
#include "reference/ray_vectors.inc"
    };
    for (const auto& c : sets) {
        const sisu360::View view{
            c.width,  c.height, 0,        0, 0, c.fov, projection_names[c.projection],
            "camera", 16,       "reframe"};
        Rays rays{};
        draw(view, c.projection, rays);
        uint64_t sum = 0;
        for (auto ray : rays)
            for (double v : {ray.x, ray.y, ray.z})
                sum = mix_bits(sum, v);
        if (sum != c.checksum)
            throw std::runtime_error("reference camera ray mismatch for " + view.projection);
    }
}
} // namespace test
