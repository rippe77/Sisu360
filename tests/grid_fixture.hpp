#pragma once
#include "exposure_fixture.hpp"
#include <cstring>
#include <string>

namespace test {
// Same bounded rolling checksum as grid_golden.blood, in reference order.
inline std::uint64_t grid_checksum(std::uint64_t sum, std::uint64_t value) {
    return (sum * 65537 + value) % 4294967291u;
}

inline std::uint64_t rgb_row(const sisu360::Image& image, int row, std::uint64_t sum = 0) {
    sisu360::require(row >= 0 && row < image.height, "invalid reference row");
    const auto* line = image.pixels.data() + row * image.stride;
    for (int x = 0; x < image.width; ++x) {
        for (int k : {2, 1, 0}) {
            uint16_t code;
            std::memcpy(&code, line + 6 * x + 2 * k, sizeof code);
            sum = grid_checksum(sum, code);
        }
    }
    return sum;
}

inline sisu360::Picture grid_texture(int width = 256, int height = 128, int top = 0) {
    auto texture = sisu360::picture();
    texture->format = AV_PIX_FMT_NV12;
    texture->width = width;
    texture->height = height;
    texture->color_range = AVCOL_RANGE_MPEG;
    texture->colorspace = AVCOL_SPC_BT709;
    sisu360::check(av_frame_get_buffer(texture.get(), 32), "allocate grid texture");
    for (int y = top; y < top + height; ++y)
        for (int x = 0; x < width; ++x)
            texture->data[0][(y - top) * texture->linesize[0] + x] =
                uint8_t(40 + (13 * x + 17 * y + x * y % 41) % 176);
    for (int y = 0; y < height / 2; ++y)
        for (int x = 0; x < width; ++x)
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
            if (rgb_row(image, row.index) != row.sum)
                throw std::runtime_error("fork grid at yaw " + std::to_string(yaw) +
                                         ", row " + std::to_string(row.index));
        }
    }
    struct Axis {
        double yaw, fov;
        std::uint64_t sum;
    };
    constexpr Axis axes[] = {
#include "reference/axis_vectors.inc"
    };
    for (const auto& axis : axes) {
        const View view{17, 17, axis.yaw, 0, 0, axis.fov, "stereographic", "camera", 16, "reframe"};
        const auto image = frame.render(view);
        std::uint64_t sum = 0;
        for (int row = 0; row < image.height; ++row)
            sum = rgb_row(image, row, sum);
        if (sum != axis.sum)
            throw std::runtime_error("fork lens axis at yaw " + std::to_string(axis.yaw) +
                                     ", FOV " + std::to_string(axis.fov));
    }
}

inline std::shared_ptr<sisu360::FrameData> cube_texture() {
    auto meta = std::make_shared<sisu360::Metadata>();
    meta->info.layout = "max_eac";
    meta->info.tracks = 2;
    meta->info.width = 4096;
    meta->info.height = 1344;
    auto data = std::make_shared<sisu360::FrameData>();
    data->meta = meta;
    for (int k = 0; k < 2; ++k)
        data->pic[k] = grid_texture(4096, 1344, k * 1344);
    return data;
}

inline void check_fork_cube(const sisu360::Frame& frame) {
    struct Cube {
        double yaw, pitch, fov;
        std::uint64_t sum;
    };
    constexpr Cube views[] = {
#include "reference/cube_vectors.inc"
    };
    for (const auto& v : views) {
        const auto image = frame.render({28, 8, v.yaw, v.pitch, 0, v.fov, "rectilinear", "camera", 16, "reframe"});
        std::uint64_t sum = 0;
        for (int row = 0; row < image.height; ++row)
            sum = rgb_row(image, row, sum);
        if (sum != v.sum)
            throw std::runtime_error("fork MAX cell at yaw " + std::to_string(v.yaw) +
                                     ", pitch " + std::to_string(v.pitch) + ", FOV " + std::to_string(v.fov));
    }
}
} // namespace test
