// Projection conventions adapted from reframe360.
#pragma once
#include "math.hpp"
#include "reference_sampling.cuh"
#include "reference_view.cuh"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#ifdef SISU360_CUDA
#include <cuda.h>
#include "sisu360/cuda.hpp"
#endif

namespace sisu360 {
#ifdef SISU360_CUDA
void project_cuda(const Job&, CUcontext, CUstream, const DeviceTarget&);
struct GpuProfile;
void launch_cells(Job, const CellOptics*, uint8_t*, size_t, unsigned*, CUstream);
void project_cuda_to_host(const Job&, CUcontext, CUstream, void*, size_t, GpuProfile* = nullptr);
void gather_cuda(const Surface&, const Surface&, seam::DeviceSamples*, seam::Pair*, CUcontext,
                 CUstream);
#endif

// The CPU and GPU kernels evaluate the same output pixel from the original planes.
template <typename T>
S360_HD inline Vector3<T> ray(const Job& j, T u, T v) {
    const T r2 = u * u + v * v;
    switch (j.projection) {
    case 0:
        return Vector3<T>{u, v, 1}.unit();
    case 1:
        return Vector3<T>{2 * u, 2 * v, 1 - r2} * (1 / (1 + r2));
    case 2:
        return Vector3<T>{2 * u, 2 * v, 1 - u * u}.unit();
    default: {
        const T r = std::sqrt(r2);
        if (r == 0)
            return {0, 0, 1};
        const T angle = std::fmin(T(pi64), r);
        return {u * std::sin(angle) / r, v * std::sin(angle) / r, std::cos(angle)};
    }
    }
}
// Uniform Catmull-Rom between b and c. Preserve intermediate overshoot until
// the final BGR clamp, including when a second interpolation follows.
S360_HD inline float cubic(float a, float b, float c, float d, float t) {
    const float left = .5f * (c - a), right = .5f * (d - b);
    const float delta = c - b;
    return b + t * (left + t * ((3 * delta - 2 * left - right) +
                                t * (left + right - 2 * delta)));
}

S360_HD inline float sample(const Surface& s, int ch, float u, float v, int offset, int width,
                            bool wrap) {
    int div = ch ? 2 : 1, plane = ch && s.packed ? 1 : ch;
    width /= div;
    float x = ch ? (u - s.chroma_x) * .5f : u;
    float y = bounded(ch ? (v - s.chroma_y) * .5f : v, 0.f, float(s.height / div - 1));
    if (!wrap)
        x = bounded(x, 0.f, float(width - 1));
    int ix = int(floorf(x)), iy = int(y);
    float fx = x - ix, fy = y - iy;
    int a = ix < 0 ? width - 1 : ix, b = ix + 1 == width ? (wrap ? 0 : ix) : ix + 1;
    const bool cubic_luma = s.cubic && ch == 0;
    auto row = [&](int r) {
        auto at = [&](int col) -> float {
            int k = col + offset / div;
            if (s.packed && ch)
                k = 2 * k + ch - 1;
            const int code = level10(s, plane, r, k);
            return (s.reference_levels ? limited10(code, s.full, ch != 0) : code) * .25f;
        };
        if (cubic_luma) {
            // a and b already wrap or clamp inside this lens or face.
            const int prev = a > 0 ? a - 1 : (wrap ? width - 1 : a);
            const int next = b + 1 < width ? b + 1 : (wrap ? 0 : b);
            return cubic(at(prev), at(a), at(b), at(next), fx);
        }
        return at(a) * (1 - fx) + at(b) * fx;
    };
    const int below = iy + 1 < s.height / div ? iy + 1 : iy;
    if (cubic_luma)
        return cubic(row(iy ? iy - 1 : iy), row(iy), row(below),
                     row(below + 1 < s.height ? below + 1 : below), fy);
    return row(iy) * (1 - fy) + row(below) * fy;
}
template <class T> S360_HD inline bool finite_coordinate(T value) {
#ifdef __CUDA_ARCH__
    return isfinite(value);
#else
    return std::isfinite(value);
#endif
}

S360_HD inline Vec pixel(const Surface& s, float u, float v, int offset, int w, bool wrap = false,
                         Vec shift = {}) {
    if (!finite_coordinate(u) || !finite_coordinate(v))
        return {};
    float y = sample(s, 0, u, v, offset, w, wrap);
    float cb = sample(s, 1, u, v, offset, w, wrap) - 128;
    float cr = sample(s, 2, u, v, offset, w, wrap) - 128;
    if (s.reference_levels) {
        y += shift.x / 256;
        cb += shift.y / 256;
        cr += shift.z / 256;
    }
    const bool full = s.full && !s.reference_levels;
    float chroma = full ? (s.depth == 10 ? 255.75f : 255.f) : 224.f;
    y = full ? y / chroma : (y - 16) / 219;
    float b = y + 2 * (1 - s.kb) * cb / chroma, r = y + 2 * (1 - s.kr) * cr / chroma;
    return {b, (y - s.kb * b - s.kr * r) / (1 - s.kr - s.kb), r};
}
template <typename T> struct ProjectedPoint {
    T u, v;
    bool visible;
};
using LensPoint = ProjectedPoint<float>;
template <typename T, typename Rotation>
S360_HD inline ProjectedPoint<T> project_aligned(const LensModel<T, Rotation>& l, T px, T py,
                                                 T pz, bool* extended = nullptr) {
    // On the unit sphere the unified camera model needs a positive denominator
    // and increasing radius. Beyond the tangent, a rear ray folds back in.
    if (!(pz + l.mirror > 0 && 1 + l.mirror * pz > 0)) {
        // A cell may need this finite control point even at zero weight.
        // It cannot establish physical coverage of the requested pixel.
        if (!extended || pz + l.mirror == 0)
            return {};
        *extended = true;
    }
    T x, y;
    if constexpr (std::is_same_v<T, double>) {
        const T inv = 1 / (pz + l.mirror);
        x = px * inv;
        y = py * inv;
    } else {
        x = px / (pz + l.mirror);
        y = py / (pz + l.mirror);
    }
    const T r = x * x + y * y;
    auto d = l.d;
    T radial = 1 + r * (d[0] + r * (d[1] + r * (d[2] + r * (d[3] + r * d[4]))));
    T tx = d[5] + d[7] * r, ty = d[6] + d[8] * r;
    T u = x * radial + (r + 2 * x * x) * tx + 2 * x * y * ty + r * (d[9] + r * d[11]);
    T v = y * radial + (r + 2 * y * y) * ty + 2 * x * y * tx + r * (d[10] + r * d[12]);
    return {l.cx + l.fx * u, l.cy + l.fy * v, true};
}
S360_HD inline LensPoint project_lens(const Lens& l, Vec direction) {
    const Vec p = l.transform * direction;
    return project_aligned(l, p.x, p.y, p.z);
}
S360_HD inline LensPoint lens_point(const Job& j, Vec direction, int k, float apart) {
    const auto& s = j.surface[k];
    const auto& lens = j.lens[k];
    const auto& poses = j.pose[k];
    auto shifted = [&](Vec p) {
        p.z += apart;
        return p.unit();
    };
    const Vec middle = j.rolling ? poses[8] * direction : direction;
    auto point = project_lens(lens, apart ? shifted(middle) : middle);
    if (j.rolling) {
        // The sensor row determines the exposure time, which in turn moves that row.
        // Start from the middle and refine twice, independently for each lens.
        for (int pass = 0; pass < 2; ++pass) {
            if (!point.visible || !finite_coordinate(point.v))
                return {};
            const float row = bounded(point.v / s.height, 0.f, 1.f) * 16;
            const int a = row < 16 ? int(row) : 15;
            const Vec first = poses[a] * direction;
            const Vec second = poses[a + 1] * direction;
            point = project_lens(lens, shifted(first + (second - first) * (row - a)));
        }
    }
    // A projectable cell corner can fall beyond the image. Keep the finite
    // coordinates until the sample position is known.
    point.visible = point.visible && finite_coordinate(point.u) && finite_coordinate(point.v);
    return point;
}
S360_HD inline bool inside_lens(float u, float v, int side) {
    return u >= 0 && u < side && v >= 0 && v < side;
}
S360_HD inline bool lens_pixel(const Job& j, Vec direction, int k, Vec& color,
                              SeamShift shift = {}) {
    const auto& s = j.surface[k];
    const auto point = lens_point(j, direction, k, shift.apart);
    if (!point.visible || !inside_lens(point.u, point.v, s.height))
        return false;
    color = pixel(s, point.u, point.v, s.width == s.height ? 0 : k * s.height, s.height, false,
                  shift.colour);
    return true;
}

template <class T> S360_HD inline T smooth_step(T value) {
    const T t = bounded(value, T(0), T(1));
    return t * t * (3 - 2 * t);
}

template <class T> struct Blend {
    T front, apart;
    Vec colour;
    bool beside_band;
};

// reframe360 LensPair.corner and Seam.at. Geometry keeps the precision
// of the projected ray, but the colour lanes are always single precision.
template <class T> S360_HD inline Blend<T> correction(const Job& j, Vector3<T> middle) {
    const T angle = std::asin(bounded(middle.z, T(-1), T(1)));
    constexpr T half_width = T(.0349), fade = T(.4363);
    const T front = smooth_step((angle + half_width) / (2 * half_width));
    const T scale = T(.5) * (1 - smooth_step(std::abs(angle) / fade));
    Blend<T> blend{front, 0, {}, std::abs(angle) < 2 * half_width};
    if (scale > 0) {
        const T turn = std::atan2(middle.y, middle.x) / (2 * T(pi64));
        const T index = (turn < 0 ? 1 + turn : turn) * seam_steps;
        const int i = int(index);
        const T t = index - i;
        const int first = i % seam_steps, next = (i + 1) % seam_steps;
        const auto& a = j.shifts[first];
        const auto& b = j.shifts[next];
        if constexpr (std::is_same_v<T, double>) {
            const auto* apart = j.optics->apart;
            blend.apart = (apart[first] + (apart[next] - apart[first]) * t) * -scale;
        } else {
            blend.apart = (a.apart + (b.apart - a.apart) * t) * -scale;
        }
        blend.colour = (a.colour + (b.colour - a.colour) * float(t)) * -float(scale);
    }
    return blend;
}

S360_HD inline bool corrected_pixel(const Job& j, Vec p, Vec& color) {
    const auto blend = correction(j, j.rolling ? j.pose[0][8] * p : p);
    const float front = blend.front;
    const int primary = front < .5f;
    SeamShift shift{blend.apart, blend.colour};
    if (primary)
        shift = {-shift.apart, shift.colour * -1.f};
    const bool valid = lens_pixel(j, p, primary, color, shift);
    if (valid && (front == 0 || front == 1))
        return true;
    Vec other;
    if (!lens_pixel(j, p, !primary, other, {-shift.apart, shift.colour * -1.f}))
        return valid;
    if (!valid)
        color = other;
    else
        color = primary ? other * front + color * (1 - front) : color * front + other * (1 - front);
    return true;
}
struct FacePoint {
    int track, offset;
    float u, v;
};
template <typename T>
S360_HD inline FacePoint eac_point(Vector3<T> p) {
    T ax = std::abs(p.x), ay = std::abs(p.y), az = std::abs(p.z), a, b;
    int offset, track;
    if (ax >= ay && ax >= az) {
        track = 0;
        offset = p.x < 0 ? 0 : 2720;
        a = p.x < 0 ? p.z : -p.z;
        b = p.y;
    } else if (ay >= az) {
        track = 1;
        offset = p.y > 0 ? 0 : 2720;
        a = p.y > 0 ? -p.z : p.z;
        b = -p.x;
    } else {
        track = p.z < 0;
        offset = 1376;
        a = track ? -p.y : p.x;
        b = track ? -p.x : p.y;
    }
    const T d = std::fmax(ax, std::fmax(ay, az));
    const T u = (.5f + 2 / T(pi64) * std::atan2(a, d)) * (offset == 1376 ? 1344 : 1312) - .5f;
    const T v = (.5f + 2 / T(pi64) * std::atan2(b, d)) * 1344 - .5f;
    return {track, offset, float(u), float(v)};
}

S360_HD inline FacePoint reference_eac(const Job& j, int x, int y) {
    // Keep both the face decision and the inverse EAC projection in double
    // precision. Even an interior/boundary filter decision can change here.
    return eac_point(j.image_from_world * reference::direction(j, x, y));
}
S360_HD inline Vec sample_eac(const Job& j, FacePoint p) {
    const auto& s = j.surface[p.track];
    const float u = p.u, v = p.v;
    const int offset = p.offset;
    if (!finite_coordinate(u) || !finite_coordinate(v))
        return {};
    auto region = [&](float x, int start, int width) {
        if (!j.cells)
            return pixel(s, x, v, start, width);
        const reference::Region face{s, start};
        return x >= 1 && x <= width - 8 && v >= 1 && v < s.height - 2 ? face.interior(x, v)
                                                                      : face.edge(x, v, width);
    };
    Vec result;
    if (offset == 1376)
        result = region(u, offset, 1344);
    else if (u <= 624)
        result = region(u, offset, 688);
    else if (u >= 687)
        result = region(u - 624, offset + 688, 688);
    else {
        const float t = (u - 624) / 63;
        const Vec a = region(u, offset, 688), b = region(u - 624, offset + 688, 688);
        result = j.cells ? a + (b - a) * t : a * (1 - t) + b * t;
    }
    return j.cells ? reference::to_bgr(result) : result;
}
S360_HD inline bool project(const Job& j, Vec p, Vec& color) {
    if (j.layout == 2) {
        color = sample_eac(j, eac_point(p));
        return true;
    }
    if (j.layout == 0) {
        auto& s = j.surface[0];
        color =
            pixel(s, (.5f + atan2f(p.x, p.z) / (2 * pi)) * s.width - .5f,
                  (.5f + asinf(bounded(p.y, -1.f, 1.f)) / pi) * s.height - .5f, 0, s.width, true);
        return true;
    }
    if (j.adaptive)
        return corrected_pixel(j, p, color);
    constexpr float seam = .025f;
    const float z = j.rolling ? (j.pose[0][8] * p).z : p.z;
    const bool rear = z < 0;
    const bool valid = lens_pixel(j, p, rear, color);
    if (valid && fabsf(z) >= seam)
        return true;
    // A single valid lens always has unit weight, even outside the blend band.
    Vec other;
    if (!lens_pixel(j, p, !rear, other))
        return valid;
    if (!valid) {
        color = other;
        return true;
    }
    const float t = .5f + .5f * z / seam;
    color = rear ? other * t + color * (1 - t) : color * t + other * (1 - t);
    return true;
}

S360_HD inline void store_color(const Job& j, Vec color, uint8_t* out) {
    float channels[] = {color.x, color.y, color.z};
    for (float c : channels) {
        c = bounded(c, 0.f, 1.f);
        if (j.bits == 8 && j.cells) {
            // The fork delivers RGB48. Round that code to the nearest byte.
            const auto code = uint32_t(c * 65535 + .5f);
            *out++ = uint8_t((code + 128) / 257);
        } else if (j.bits == 8)
            *out++ = uint8_t(c * 255 + .5f);
        else {
            uint16_t value = uint16_t(c * 65535 + .5f);
            // Host and device targets permit odd row strides.
            memcpy(out, &value, 2);
            out += 2;
        }
    }
}

// Evaluate the colour before quantization so multiple shutter samples
// can contribute to one exposure without a BGR round trip.
S360_HD inline bool single_pixel(const Job& j, int x, int y, Vec& color) {
    if (j.cells && j.layout == 2) {
        color = sample_eac(j, reference_eac(j, x, y));
        return true;
    }
    const float u = float(2 * x + 1 - j.width), v = float(2 * y + 1 - j.height);
    return project(j, j.view * ray(j, u * j.scale, v * j.scale), color);
}

template <bool Supersample>
S360_HD inline bool write_pixel(const Job& j, int x, int y, uint8_t* out) {
    Vec color{};
    if constexpr (Supersample) {
        const float u = float(2 * x + 1 - j.width), v = float(2 * y + 1 - j.height);
        // The centers of the four pixels in a double-resolution render.
        // Each ray has its own sensor row, lens coverage and seam weights.
        for (int k = 0; k < 4; ++k) {
            const float dx = (k & 1) ? .5f : -.5f, dy = (k & 2) ? .5f : -.5f;
            Vec sample;
            const Vec p = ray(j, (u + dx) * j.scale, (v + dy) * j.scale);
            if (!project(j, j.view * p, sample))
                return false;
            // Match a box reduction of the displayable BGR values, rounding once.
            color = color + Vec{bounded(sample.x, 0.f, 1.f), bounded(sample.y, 0.f, 1.f),
                                bounded(sample.z, 0.f, 1.f)};
        }
        color = color * .25f;
    } else if (!single_pixel(j, x, y, color)) {
        return false;
    }
    store_color(j, color, out);
    return true;
}
} // namespace sisu360
