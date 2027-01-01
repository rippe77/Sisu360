// Cell projection adapted from reframe360 stitch.blood and max_eac.blood.
#pragma once
#include "project.cuh"

namespace sisu360::grid {
inline constexpr int size = 8;

S360_HD inline Vec direction(const Job& j, int x, int y) {
    return j.view * ray(j, float(2 * x + 1 - j.width) * j.scale,
                        float(2 * y + 1 - j.height) * j.scale);
}

struct Corner {
    LensPoint lens[2];
    float front;
    Vec colour;
};

S360_HD inline void locate(const Job& j, int x, int y, Corner& result) {
    const Vec p = direction(j, x, y);
    const Blend b = correction(j, p);
    result = {{lens_point(j, p, 0, b.shift.apart, b.front > 0 || b.beside_band),
               lens_point(j, p, 1, -b.shift.apart, b.front < 1 || b.beside_band)},
              b.front, b.shift.colour};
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

template <class T>
S360_HD inline T mix(T a, T b, float t) {
    return a + (b - a) * t;
}

// The fork increments each attribute in single precision along a scanline.
// Direct lerp can land on the other side of a high-contrast feature.
template <class T>
S360_HD inline T step(T a, T b, T c, T d, int x, float down) {
    T value = mix(a, c, down);
    const T advance = (mix(b, d, down) - value) * (1.f / size);
    for (int i = 0; i < x; ++i)
        value = value + advance;
    return value;
}

// A cell can blend the edge of one sensor past its last pixel. Only
// allow that filter extension if the requested ray actually has coverage.
S360_HD inline bool covered(const Job& j, int x, int y) {
    const Vec p = direction(j, x, y);
    const float apart = correction(j, p).shift.apart;
    for (int k = 0; k < 2; ++k) {
        const auto point = lens_point(j, p, k, k ? -apart : apart);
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
    const float front = step(a.front, b.front, c.front, d.front, dx, down);
    const Vec shift = step(a.colour, b.colour, c.colour, d.colour, dx, down);
    Vec color{};
    for (int k = 0; k < 2; ++k) {
        const float weight = k == 0 ? front : 1 - front;
        if (weight <= 0)
            continue;
        const auto& p = a.lens[k];
        const auto& q = b.lens[k];
        const auto& r = c.lens[k];
        const auto& t = d.lens[k];
        // A folded or undefined ray cannot provide a position for interpolation.
        if (!(p.visible && q.visible && r.visible && t.visible))
            return write_pixel<false>(j, x, y, out);
        const auto& s = j.surface[k];
        const float col = step(p.u, q.u, r.u, t.u, dx, down);
        const float row = step(p.v, q.v, r.v, t.v, dx, down);
        if (!inside_lens(col, row, s.height) && !covered(j, x, y))
            return false;
        const float edge = float(s.height - 8);
        const float u = bounded(col, 2.f, edge);
        const float v = bounded(row, 2.f, edge);
        const int offset = s.width == s.height ? 0 : k * s.height;
        color = color + pixel(s, u, v, offset, s.height, false, k ? shift * -1.f : shift) * weight;
    }
    store_color(j, color, out);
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
