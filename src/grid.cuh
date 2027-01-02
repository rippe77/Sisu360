// Cell projection adapted from reframe360 stitch.blood and max_eac.blood.
#pragma once
#include "project.cuh"
#include "reference_grade.cuh"
#include <cfloat>

namespace sisu360::grid {
inline constexpr int size = 8;
inline constexpr int max_samples = 64;

struct Corner {
    LensPoint lens[2];
    float weight[2];
    Vec colour;
    bool extended[2];
};

inline constexpr int vertex_count(int extent) {
    return (extent + size - 1) / size + 1;
}

inline int strip_rows(const Job& job, int count) {
    // Two rows form one cell row even at the largest supported width.
    constexpr int vertices = (16 * 1024 * 1024) / int(sizeof(Corner));
    static_assert(2 * vertex_count(16384) * max_samples <= vertices);
    const int limit = vertices / (vertex_count(job.width) * count);
    return bounded(vertex_count(job.height), 2, limit);
}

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
    const Vec64 p = reference::direction(j, x, y);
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
    // x is the column within a cell. A fixed bound lets the compiler
    // predicate adjacent lanes while retaining every rounded addition.
    for (int i = 0; i < size - 1; ++i)
        if (i < x)
            value = value + advance;
    return value;
}

// A cell can blend the edge of one sensor past its last pixel. Only
// allow that filter extension if the requested ray actually has coverage.
S360_HD inline bool covered(const Job& j, int x, int y) {
    const Vec64 p = reference::direction(j, x, y);
    const auto apart = correction(j, j.optics->pose[0][8] * p).apart;
    for (int k = 0; k < 2; ++k) {
        const auto point = lens_corner(j, p, k, k ? -apart : apart, true);
        if (point.visible && inside_lens(point.u, point.v, j.surface[k].height))
            return true;
    }
    return false;
}

S360_HD inline bool sample_lenses(const Job& j, const Corner* points, int x, int y, Vec& color,
                                  int stride) {
    const auto& a = points[0];
    const auto& b = points[1];
    const auto& c = points[stride];
    const auto& d = points[stride + 1];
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
            return single_pixel(j, x, y, color);
        const auto& s = j.surface[k];
        const float col = step(p.u, q.u, r.u, t.u, dx, down);
        const float row = step(p.v, q.v, r.v, t.v, dx, down);
        if (!finite_coordinate(col) || !finite_coordinate(row))
            return single_pixel(j, x, y, color);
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
    color = reference::to_bgr(recorded);
    return true;
}

S360_HD inline bool sample(const Job& j, const Corner* points, int x, int y, Vec& color,
                           int stride = 2) {
    if (!sample_lenses(j, points, x, y, color, stride))
        return false;
    color = reference::grade_bgr(j.grade, color);
    return true;
}

S360_HD inline bool sample(const Job& j, const FacePoint* points, int x, int y, Vec& color) {
    if (j.small)
        return single_pixel(j, x, y, color);
    FacePoint p = points[0];
    for (int i = 1; i < 4; ++i) {
        if (points[i].track != p.track || points[i].offset != p.offset)
            return single_pixel(j, x, y, color);
    }
    const float down = float(y % size) / size;
    const float across = float(x % size) / size;
    p.u = mix(mix(p.u, points[2].u, down), mix(points[1].u, points[3].u, down), across);
    p.v = mix(mix(p.v, points[2].v, down), mix(points[1].v, points[3].v, down), across);
    color = sample_eac(j, p);
    return true;
}

template <class Point>
S360_HD inline bool draw(const Job& j, const Point* points, int x, int y, uint8_t* out) {
    Vec color;
    if (!sample(j, points, x, y, color))
        return false;
    store_color(j, color, out);
    return true;
}

// reframe360 stitch.blood clips each sample after the seam and colour
// transform. Retain the ordered sum even when a new source frame is needed.
struct Light {
    Vec levels{};

    S360_HD void add(Vec color) {
        const float b = bounded(color.x, 0.f, 1.f);
        const float g = bounded(color.y, 0.f, 1.f);
        const float r = bounded(color.z, 0.f, 1.f);
        levels = levels + Vec{b * b, g * g, r * r};
    }

    S360_HD Vec develop(float share) const {
        const Vec mean = levels * share;
        return {std::sqrt(mean.x), std::sqrt(mean.y), std::sqrt(mean.z)};
    }
};

// The last group writes to the final target. Earlier groups keep their
// sum unscaled, including when a source picture contributes just one view.
struct Pass {
    Vec* levels;
    float share;
    bool resume;

    S360_HD Light start(size_t index) const {
        return resume ? Light{levels[index]} : Light{};
    }

    S360_HD void finish(const Job& j, int x, int y, const Light& light, uint8_t* output,
                        size_t pitch) const {
        if (share != 0)
            store_color(j, light.develop(share), output + y * pitch + x * 3 * (j.bits / 8));
        else
            levels[y * j.width + x] = light.levels;
    }
};
} // namespace sisu360::grid
