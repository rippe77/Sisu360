// Cell projection adapted from reframe360 stitch.blood and max_eac.blood.
#pragma once
#include "project.cuh"
#include <cfloat>

namespace sisu360::grid {
inline constexpr int size = 8;

S360_HD inline Vec64 direction(const Job& j, int x, int y) {
    return j.precise_view * ray(j, (2 * x + 1 - j.width) * j.precise_scale,
                                (2 * y + 1 - j.height) * j.precise_scale);
}

struct Corner {
    LensPoint lens[2];
    float weight[2];
    Vec colour;
    bool extended[2];
};

// The reference mixes the two row matrices before applying the ray.
// Both the vertical coordinate and the row fraction stay in double.
S360_HD inline LensPoint lens_corner(const Job& j, Vec64 ray, int k, double apart, bool refine,
                                     bool* extended = nullptr) {
    const auto& lens = j.optics->lens[k];
    const auto& rows = j.optics->pose[k];
    auto project_row = [&](const Mat64& pose) {
        const Vec64 shifted = pose * ray + Vec64{0, 0, apart};
        const Vec64 p = (lens.transform * shifted).unit();
        return project_aligned(lens, p.x, p.y, p.z, extended);
    };
    auto point = project_row(rows[8]);
    if (j.rolling && refine) {
        for (int pass = 0; pass < 2; ++pass) {
            if (!point.visible || !finite_coordinate(point.v))
                return {};
            const double row = bounded(point.v / j.surface[k].height, 0., 1.) * 16;
            const int i = row < 16 ? int(row) : 15;
            const auto& a = rows[i];
            const auto& b = rows[i + 1];
            const double t = row - i;
            point = project_row(
                {a.a * (1 - t) + b.a * t, a.b * (1 - t) + b.b * t, a.c * (1 - t) + b.c * t});
        }
    }
    if (!(point.visible && std::abs(point.u) <= FLT_MAX && std::abs(point.v) <= FLT_MAX))
        return {};
    return {float(point.u), float(point.v), true};
}

S360_HD inline void locate(const Job& j, int x, int y, Corner& result) {
    const Vec64 p = direction(j, x, y);
    const auto b = correction(j, j.optics->pose[0][8] * p);
    result.extended[0] = result.extended[1] = false;
    result.lens[0] =
        lens_corner(j, p, 0, b.apart, b.front > 0 || b.beside_band, &result.extended[0]);
    result.lens[1] =
        lens_corner(j, p, 1, -b.apart, b.front < 1 || b.beside_band, &result.extended[1]);
    result.weight[0] = float(b.front);
    result.weight[1] = float(1 - b.front);
    result.colour = b.colour;
}

S360_HD inline void locate(const Job& j, int x, int y, FacePoint& result) {
    result = reference_eac(j, x, y);
}

// Order is top left, top right, bottom left, bottom right. The final row
// and column of cells still span eight pixels even for a partial tile.
template <class Point>
S360_HD inline void corner(const Job& j, int left, int top, int i, Point* points) {
    locate(j, left + (i % 2) * size, top + (i / 2) * size, points[i]);
}

template <class T> S360_HD inline T mix(T a, T b, float t) {
    return a + (b - a) * t;
}

// The fork increments each attribute in single precision along a scanline.
// Direct lerp can land on the other side of a high-contrast feature.
template <class T> S360_HD inline T step(T a, T b, T c, T d, int x, float down) {
    T value = mix(a, c, down);
    const T advance = (mix(b, d, down) - value) * (1.f / size);
    for (int i = 0; i < x; ++i)
        value = value + advance;
    return value;
}

// A cell can blend the edge of one sensor past its last pixel. Only
// allow that filter extension if the requested ray actually has coverage.
S360_HD inline bool covered(const Job& j, int x, int y) {
    const Vec64 p = direction(j, x, y);
    const auto apart = correction(j, j.optics->pose[0][8] * p).apart;
    for (int k = 0; k < 2; ++k) {
        const auto point = lens_corner(j, p, k, k ? -apart : apart, true);
        if (point.visible && inside_lens(point.u, point.v, j.surface[k].height))
            return true;
    }
    return false;
}

S360_HD inline bool draw(const Job& j, const Corner* points, int x, int y, uint8_t* out) {
    const auto& a = points[0];
    const auto& b = points[1];
    const auto& c = points[2];
    const auto& d = points[3];
    const int dx = x % size;
    const float down = float(y % size) / size;
    const Vec shift = step(a.colour, b.colour, c.colour, d.colour, dx, down);
    Vec recorded{};
    for (int k = 0; k < 2; ++k) {
        const float weight = step(a.weight[k], b.weight[k], c.weight[k], d.weight[k], dx, down);
        if (weight <= 0)
            continue;
        const auto& p = a.lens[k];
        const auto& q = b.lens[k];
        const auto& r = c.lens[k];
        const auto& t = d.lens[k];
        // A singular or non-finite corner cannot provide an interpolation position.
        if (!(p.visible && q.visible && r.visible && t.visible))
            return write_pixel<false>(j, x, y, out);
        const auto& s = j.surface[k];
        const float col = step(p.u, q.u, r.u, t.u, dx, down);
        const float row = step(p.v, q.v, r.v, t.v, dx, down);
        if (!finite_coordinate(col) || !finite_coordinate(row))
            return write_pixel<false>(j, x, y, out);
        const bool extended = a.extended[k] || b.extended[k] || c.extended[k] || d.extended[k];
        if ((extended || !inside_lens(col, row, s.height)) && !covered(j, x, y))
            return false;
        const float edge = float(s.height - 8);
        const float u = bounded(col, 2.f, edge);
        const float v = bounded(row, 2.f, edge);
        const int offset = s.width == s.height ? 0 : k * s.height;
        const Vec sample = reference::Region{s, offset}.interior(u, v);
        recorded = recorded + (sample + (k ? shift * -1.f : shift)) * weight;
    }
    store_color(j, reference::to_bgr(recorded), out);
    return true;
}

S360_HD inline bool draw(const Job& j, const FacePoint* points, int x, int y, uint8_t* out) {
    FacePoint p = points[0];
    for (int i = 1; i < 4; ++i) {
        if (points[i].track != p.track || points[i].offset != p.offset)
            return write_pixel<false>(j, x, y, out);
    }
    const float down = float(y % size) / size;
    const float across = float(x % size) / size;
    p.u = mix(mix(p.u, points[2].u, down), mix(points[1].u, points[3].u, down), across);
    p.v = mix(mix(p.v, points[2].v, down), mix(points[1].v, points[3].v, down), across);
    store_color(j, sample_eac(j, p), out);
    return true;
}
} // namespace sisu360::grid
