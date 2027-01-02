#pragma once
#include "exposure_fixture.hpp"
#include <cstring>
#include <string>

namespace test {
// Same bounded rolling checksum as grid_golden.blood. Each group covers
// one seam step or a single RGB48 scanline, in reference order.
inline std::uint64_t grid_checksum(std::uint64_t sum, std::uint64_t value) {
    return (sum * 65537 + value) % 4294967291u;
}

inline sisu360::Picture grid_texture() {
    auto texture = sisu360::picture();
    texture->format = AV_PIX_FMT_NV12;
    texture->width = 256;
    texture->height = 128;
    texture->color_range = AVCOL_RANGE_MPEG;
    texture->colorspace = AVCOL_SPC_BT709;
    sisu360::check(av_frame_get_buffer(texture.get(), 32), "allocate grid texture");
    for (int y = 0; y < 128; ++y)
        for (int x = 0; x < 256; ++x)
            texture->data[0][y * texture->linesize[0] + x] =
                uint8_t(40 + (13 * x + 17 * y + x * y % 41) % 176);
    for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 256; ++x)
            texture->data[1][y * texture->linesize[1] + x] = x % 2 == 0 ? 109 : 145;
    return texture;
}

inline void check_fork_grid(const sisu360::Frame& frame) {
    using namespace sisu360;
    struct Row {
        double yaw;
        int index;
        std::uint64_t sum;
    };
    constexpr Row rows[] = {
#include "reference/grid_vectors.inc"
    };
    for (double yaw : {-90., 90.}) {
        const View view{37, 19, yaw, 3, 5, 50, "rectilinear", "camera", 16, "reframe"};
        const auto image = frame.render(view);
        const View repeated[]{view, view};
        require(frame.render_exposure(repeated).pixels == image.pixels,
                "multi-sample grid changed the reference image");
        for (const auto& row : rows) {
            if (row.yaw != yaw)
                continue;
            require(row.index >= 0 && row.index < image.height, "invalid reference row");
            const auto* line = image.pixels.data() + row.index * image.stride;
            std::uint64_t sum = 0;
            for (int x = 0; x < image.width; ++x) {
                for (int k : {2, 1, 0}) {
                    uint16_t code;
                    std::memcpy(&code, line + 6 * x + 2 * k, sizeof code);
                    sum = grid_checksum(sum, code);
                }
            }
            if (sum != row.sum)
                throw std::runtime_error("fork grid at yaw " + std::to_string(yaw) +
                                         ", row " + std::to_string(row.index));
        }
    }
}
} // namespace test
