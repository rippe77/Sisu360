// I-Log display transform ported from reframe360 grade.blood (see THIRD_PARTY_NOTICES.md).
#pragma once
#include "math.hpp"
#include <cstddef>
#include <memory>

namespace sisu360::reference {
inline constexpr int grade_side = 65;
inline constexpr int grade_count = grade_side * grade_side * grade_side;

// Blue-major table with red advancing fastest. Keep values in renderer channel order.
struct alignas(16) GradePoint {
    Vec bgr;
    float padding;
};
using Grade = std::shared_ptr<const GradePoint[]>;
Grade ilog_table();

struct GradeAxis {
    int index;
    float share;

    S360_HD explicit GradeAxis(float code) {
        // At white the fork still interpolates the last cell with weight one.
        const float u = (code > 0 ? (code < 1 ? code : 1.f) : 0.f) * (grade_side - 1);
        index = u < grade_side - 2 ? int(u) : grade_side - 2;
        share = u - float(index);
    }
};

S360_HD inline Vec mix_grade(Vec a, Vec b, float t) {
    return a + (b - a) * t;
}

S360_HD inline Vec grade_plane(const GradePoint* p, float r, float g) {
    const auto a = mix_grade(p[0].bgr, p[1].bgr, r);
    const auto b = mix_grade(p[grade_side].bgr, p[grade_side + 1].bgr, r);
    return mix_grade(a, b, g);
}

S360_HD inline Vec grade_bgr(const GradePoint* table, Vec bgr) {
    if (!table)
        return bgr;
    const GradeAxis r(bgr.z), g(bgr.y), b(bgr.x);
    constexpr std::ptrdiff_t row = grade_side;
    const auto* p = table + (b.index * row + g.index) * row + r.index;
    const auto near_plane = grade_plane(p, r.share, g.share);
    const auto far_plane = grade_plane(p + row * row, r.share, g.share);
    return mix_grade(near_plane, far_plane, b.share);
}
} // namespace sisu360::reference
