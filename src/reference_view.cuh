// Camera projection ported from reframe360 view.blood. See THIRD_PARTY_NOTICES.md.
#pragma once
#include "reference_trig.cuh"

namespace sisu360::reference {
// Keep the fork's evaluation order. At a cube boundary even the order
// of normalization and rotation can change which face supplies a sample.
S360_HD inline Vec64 view_ray(int projection, double focal, double right, double down) {
    if (projection == 0)
        return Vec64{right, down, focal}.unit();
    if (projection == 2) {
        const auto turn = camera_sincos(2 * camera_atan2(right, 2 * focal));
        const auto lower = camera_sincos(camera_atan2(down * (1 + turn.cos), 2 * focal));
        return {turn.sin * lower.cos, lower.sin, turn.cos * lower.cos};
    }
    // Integer grid vertices and half-pixel centres keep both squares
    // and their sum exact within the supported raster sizes.
    const double radius = std::sqrt(right * right + down * down);
    if (radius < 1.e-9)
        return {0, 0, 1};
    const double angle =
        projection == 3 ? std::fmin(pi64, radius / focal) : 2 * camera_atan2(radius, 2 * focal);
    const auto turn = camera_sincos(angle);
    const double sideways = turn.sin / radius;
    return {right * sideways, down * sideways, turn.cos};
}

S360_HD inline Vec64 direction(const Job& j, int x, int y) {
    return j.precise_view *
           view_ray(j.projection, j.focal, x - (j.width - 1) * .5, y - (j.height - 1) * .5);
}
} // namespace sisu360::reference
