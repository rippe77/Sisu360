// Adapted from Blood 0.0.24 std/math/{trig,atan}.blood. See THIRD_PARTY_NOTICES.md.
#pragma once
#include "math.hpp"
#include <bit>
#include <cstdint>

namespace sisu360::reference {
// Camera rays can land exactly on a cube edge. Even a one-bit difference
// between host and device math libraries can select different faces there.
// Keep compensated operations separate in the reference kernels.
struct SinCos {
    double sin, cos;
};

struct Sum {
    double hi, lo;
};

S360_HD inline Sum two_sum(double a, double b) {
    const double hi = a + b;
    const double v = hi - a;
    return {hi, (a - (hi - v)) + (b - v)};
}

S360_HD inline Sum reduce_angle(double angle, double turns) {
    const auto a = two_sum(angle - turns * 1.570796325802803, -turns * 9.920935739593517e-10);
    if (std::abs(a.hi) >= 0x1p-15) {
        const double tail = (a.lo - turns * 5.721188709663575e-18) - turns * 1.6446256936324258e-26;
        const double hi = a.hi + tail;
        return {hi, tail - (hi - a.hi)};
    }
    const auto b = two_sum(a.hi, -turns * 5.721188709663575e-18);
    const auto c = two_sum(b.hi, -turns * 0x1.45c06ep-86);
    const auto d = two_sum(c.hi, -turns * 0x1.cd129024e088ap-115);
    return two_sum(d.hi, ((a.lo + b.lo) + c.lo) + d.lo);
}

S360_HD inline SinCos camera_sincos(double angle) {
    if (angle == 0)
        return {angle, 1};
    // Rays are bounded by pi. Only a deliberately unwrapped user angle
    // can exceed the compensated reduction's domain.
    if (!(std::abs(angle) < 0x1p26))
        return {std::sin(angle), std::cos(angle)};
    int turns = 0;
    Sum r{angle, 0};
    if (std::abs(angle) >= .7853981633974482) {
        turns = int(angle * .6366197723675814 + (angle < 0 ? -.5 : .5));
        r = reduce_angle(angle, turns);
    }
    const double x = r.hi, z = x * x, w = z * z;
    const double p = (-.1666666666666663 + z * .008333333333322118) +
                     w * ((-.0001984126982958954 + z * 2.7557313621385676e-6) +
                          w * (-2.5050747762850355e-8 + z * 1.5896230157221844e-10));
    const double q = (.041666666666666595 - z * .0013888888888873056) +
                     w * ((2.4801587288851704e-5 - z * 2.755731417929674e-7) +
                          w * (2.087570084197473e-9 - z * 1.1358536521387682e-11));
    const double s = x + ((x * z) * p + (r.lo - (.5 * z) * r.lo));
    const double a = 1 - .5 * z;
    const double c = a + (((1 - a) - .5 * z + w * q) - r.lo * x);
    switch (unsigned(turns) & 3u) {
    case 1:
        return {c, -s};
    case 2:
        return {-s, -c};
    case 3:
        return {-c, s};
    default:
        return {s, c};
    }
}

// The only inputs are half a rectilinear FOV or a quarter of a
// stereographic FOV, from 1.25 through 85 degrees. The host computes
// this once per view, before either CPU or CUDA projects the grid.
inline double camera_tangent(double angle) {
    const bool reciprocal = angle * .6366197723675814 + .5 >= 1.;
    auto [x, y] = reciprocal ? reduce_angle(angle, 1) : Sum{angle, 0};
    const bool fold = std::abs(x) >= .67434;
    if (fold) {
        const auto d = two_sum(pi64 / 4, -std::abs(x));
        const double tail = d.lo + (3.061616997868383e-17 - (reciprocal ? -y : y));
        x = d.hi + tail;
        y = tail - (x - d.hi);
    }
    const double z = x * x, w = z * z;
    const double r = .13333333333320124 +
                     w * (.021869488294859542 +
                          w * (.0035920791075913124 +
                               w * (.0005880412408202641 +
                                    w * (.00007817944429395571 - w * .000018558637485527546))));
    const double v = z * (.05396825397622605 +
                          w * (.0088632398235993 +
                               w * (.0014562094543252903 +
                                    w * (.0002464631348184699 + w * (.00007140724913826082 +
                                                                     w * .00002590730518636337)))));
    const double s = z * x;
    const double tail = y + z * (s * (r + v) + y) + s * .3333333333333341;
    const double t = x + tail;
    if (fold) {
        // Recover tan(pi/4 - x) with a compensated division, reversing
        // numerator and denominator for the second half of the domain.
        const double delta = reciprocal ? t : -t;
        const double error = tail - (t - x);
        const auto a = two_sum(1., delta), b = two_sum(1., -delta);
        const double q = a.hi / b.hi;
        const double lo = reciprocal ? error : -error;
        const double residual = std::fma(-q, b.hi, a.hi) + (a.lo + lo) - q * (b.lo - lo);
        return q + residual / b.hi;
    }
    if (!reciprocal)
        return t;
    const auto high = [](double d) {
        return std::bit_cast<double>(std::bit_cast<std::uint64_t>(d) & 0xffffffff00000000ull);
    };
    const double a = high(t), b = -1 / t, c = high(b);
    return c + b * ((1 + c * a) + c * ((x - a) + tail));
}

S360_HD inline double atan_polynomial(double z, double hi, double lo) {
    const double w = z * z, u = w * w;
    const double a =
        w *
        (.3333333333333293 +
         u * (.14285714272503466 +
              u * (.09090887133436507 + u * (.06661073137387531 + u * (.049768779946159324 +
                                                                       u * .016285820115365782)))));
    const double b =
        u * (-.19999999999876483 +
             u * (-.11111110405462356 + u * (-.0769187620504483 + u * (-.058335701337905735 +
                                                                       u * -.036531572744216916))));
    return hi - ((z * (a + b) - lo) - z);
}

// atan2 for finite image coordinates and a strictly positive focal distance.
// The frame and FOV limits keep both arguments far from overflow.
S360_HD inline double camera_atan2(double y, double x) {
    const double v = std::abs(y);
    double z, hi, lo;
    if (v < x * .4375) {
        if (v < x * 0x1p-28)
            return y / x;
        const double inverse = 1 / x;
        z = v * inverse;
        const double product = z * x;
        // The FMA returns the residual of the rounded product exactly.
        const double error = std::fma(z, x, -product);
        hi = 0;
        lo = ((v - product) - error) * inverse * (1 - z * z);
    } else if (v < x * .6875) {
        z = (2 * v - x) / (2 * x + v);
        hi = .4636476090008061;
        lo = 2.2698777452961687e-17;
    } else if (v < x * 1.1875) {
        z = (v - x) / (x + v);
        hi = pi64 / 4;
        lo = 3.061616997868383e-17;
    } else if (v < x * 2.4375) {
        z = ((v - x) - .5 * x) / (x + 1.5 * v);
        hi = .982793723247329;
        lo = 1.3903311031230998e-17;
    } else {
        z = -x / v;
        hi = pi64 / 2;
        lo = 6.123233995736766e-17;
    }
    return std::copysign(atan_polynomial(z, hi, lo), y);
}

// atan on [0, 1] for the rear half-plane, where the fork rounds the ratio
// before applying the polynomial and restores the quadrant with split pi.
inline double atan_unit_ratio(double ratio) {
    if (ratio < 0x1p-28)
        return ratio;
    if (ratio < .4375)
        return atan_polynomial(ratio, 0, 0);
    if (ratio < .6875)
        return atan_polynomial((2 * ratio - 1) / (2 + ratio), .4636476090008061,
                               2.2698777452961687e-17);
    return atan_polynomial((ratio - 1) / (ratio + 1), pi64 / 4, 3.061616997868383e-17);
}

// The inputs are the horizontal components of a unit direction. Matching
// the reference heading matters when the row pose crosses a sampling tie.
inline double heading_atan2(double y, double x) {
    if (y == 0)
        return std::copysign(std::signbit(x) ? pi64 : 0., y);
    if (x == 0)
        return std::copysign(pi64 / 2, y);
    if (x > 0) {
        if (x < 0x1p-511)
            return camera_atan2(y * 0x1p600, x * 0x1p600);
        return camera_atan2(y, x);
    }
    const double v = std::abs(y), u = -x;
    constexpr double half_pi_tail = 6.123233995736766e-17;
    const double angle = v > u ? pi64 / 2 + (atan_unit_ratio(u / v) + half_pi_tail)
                               : pi64 - (atan_unit_ratio(v / u) - 2 * half_pi_tail);
    return std::copysign(angle, y);
}
} // namespace sisu360::reference
