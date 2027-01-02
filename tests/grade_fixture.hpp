#pragma once
#include "grid_fixture.hpp"
#include "reference_grade.cuh"
#include <bit>

namespace test {
inline void check_grade_sum(int index, std::uint64_t sum) {
    struct Result {
        int index;
        std::uint64_t sum;
    };
    constexpr Result expected[] = {
#include "reference/ilog_vectors.inc"
    };
    static_assert(std::size(expected) == 73);
    if (expected[index].index != index || expected[index].sum != sum)
        throw std::runtime_error("fork I-Log mismatch at check " + std::to_string(index) +
                                 ", checksum " + std::to_string(sum));
}

inline void check_grade_table() {
    using namespace sisu360;
    const auto table = reference::ilog_table();
    require(table == reference::ilog_table(), "expected one shared host table");
    auto add = [&](std::uint64_t sum, Vec rgb) {
        const auto color = reference::grade_bgr(table.get(), {rgb.z, rgb.y, rgb.x});
        for (const float channel : {color.z, color.y, color.x})
            sum = grid_checksum(sum, std::bit_cast<std::uint32_t>(channel));
        return sum;
    };
    for (int b = 0; b < 65; ++b) {
        std::uint64_t sum = 0;
        for (int g = 0; g < 65; ++g)
            for (int r = 0; r < 65; ++r)
                sum = add(sum, {float(r) / 64, float(g) / 64, float(b) / 64});
        check_grade_sum(b, sum);
    }
    for (int kind = 0; kind < 5; ++kind) {
        std::uint64_t sum = 0;
        for (int i = -1; i <= 1025; ++i) {
            const float x = float(i) / 1024;
            const Vec ramps[]{{x, x, x}, {x, 0, 1}, {1, x, 0}, {0, 1, x}, {x, 1 - x, .3721f}};
            sum = add(sum, ramps[kind]);
        }
        check_grade_sum(65 + kind, sum);
    }
}

inline void check_grade_images(const sisu360::Frame& frame) {
    using namespace sisu360;
    const View views[]{{37, 19, -90, 3, 5, 50, "rectilinear", "camera", 16, "reframe"},
                       {37, 19, 90, 3, 5, 50, "rectilinear", "camera", 16, "reframe"}};
    const auto check = [](int index, const Image& image) {
        std::uint64_t sum = 0;
        for (int row = 0; row < image.height; ++row)
            sum = rgb_row(image, row, sum);
        check_grade_sum(index, sum);
    };
    check(70, frame.render(views[0]));
    check(71, frame.render_exposure(views));
    check(72, frame.render_still(views));
}
} // namespace test
