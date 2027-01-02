#include "grade_fixture.hpp"
#include "grid.cuh"
#include <algorithm>
#include <cstring>
#include <iostream>

namespace {
using namespace sisu360;

Picture plane(uint8_t luma) {
    auto f = picture();
    f->format = AV_PIX_FMT_YUV420P;
    f->width = 256;
    f->height = 128;
    f->color_range = AVCOL_RANGE_MPEG;
    f->colorspace = AVCOL_SPC_BT709;
    check(av_frame_get_buffer(f.get(), 32), "allocate synthetic plane");
    for (int i = 0; i < 3; ++i)
        std::memset(f->data[i], i ? 128 : luma, size_t(f->linesize[i]) * (i ? 64 : 128));
    return f;
}

template <class F> void reject(F attempt) {
    try {
        attempt();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid exposure accepted");
}

void check_picture_count() {
    FrameData data{};
    auto meta = std::make_shared<Metadata>();
    meta->info.tracks = 1;
    data.meta = meta;
    reject([&] { data.picture_count(); });
    data.pic[0] = plane(16);
    require(data.picture_count() == 1, "missing packed picture");
    meta->info.tracks = 2;
    reject([&] { data.picture_count(); });
    data.pic[1] = plane(80);
    require(data.picture_count() == 2, "missing second picture");
    for (int tracks : {0, 1, 3}) {
        meta->info.tracks = tracks;
        reject([&] { data.picture_count(); });
    }
    meta->info.tracks = 2;
    data.pic[0].reset();
    reject([&] { data.picture_count(); });
}

void check_planar_levels() {
    uint8_t y[8 * 19], u[4 * 11], v[4 * 13];
    Surface surface{{y, u, v}, {19, 11, 13}, 16, 8};
    // Sample the second region with independent chroma pitches and offsets.
    const reference::Region region{surface, 8};
    for (bool full : {false, true}) {
        surface.full = full;
        for (int code = 0; code < 256; ++code) {
            for (size_t i = 0; i < sizeof y; ++i)
                y[i] = uint8_t(code + i);
            for (size_t i = 0; i < sizeof u; ++i)
                u[i] = uint8_t(code + 3 * i);
            for (size_t i = 0; i < sizeof v; ++i)
                v[i] = uint8_t(code - 5 * i);
            constexpr float x = 3.25f, row = 4.75f;
            const auto expected = reference::Region::filter(x, row, [&](int c, int a, int b) {
                return region.level(c, a, b);
            });
            const auto actual = region.interior(x, row);
            require(actual.x == expected.x && actual.y == expected.y && actual.z == expected.z,
                    "planar lookup changed the reference filter");
        }
    }
}

void check_fork_spots() {
    const auto source = test::dual_metadata(128);
    const auto spots = seam_spots(*source);
    struct Strip {
        int step;
        std::uint64_t sum;
    };
    constexpr Strip strips[] = {
#include "reference/spot_vectors.inc"
    };
    constexpr int stride = seam::columns * seam::rows;
    for (const auto& strip : strips) {
        std::uint64_t sum = 0;
        for (int i = 0; i < stride; ++i) {
            const auto& spot = spots.at(strip.step * stride + i);
            for (int k = 0; k < 2; ++k)
                sum = test::grid_checksum(sum, 256 * spot.y[k] + spot.x[k]);
        }
        if (sum != strip.sum)
            throw std::runtime_error("fork seam placement at step " + std::to_string(strip.step));
    }
}

void exercise(int bits) {
    const auto source = test::dual_metadata(128);
    const auto a = test::dual_picture(source, plane(65));
    const auto b = test::dual_picture(source, plane(197));
    const auto other = test::dual_picture(test::dual_metadata(128), plane(197));
    const View v{11, 5, 0, 0, 0, 60, "rectilinear", "camera", bits, "reframe"};
    const View pair[]{v, v};
    const View single[]{v};
    const auto image = a.render_exposure(pair);
    require(image.pixels == a.render(v).pixels, "sample replication changed the picture");
    const auto stride = image.stride + 3;
    const auto bytes = stride * v.height - 3;
    std::vector<uint8_t> data(bytes + 3, 0x7d);
    reject([&] { a.render_exposure_into(pair, data.data(), stride, bytes - 1); });
    reject([&] { a.render_exposure({}); });
    reference::Exposure result(v, 3, data.data(), stride, bytes);
    result.add(a, pair);
    require(std::all_of(data.begin(), data.end(), [](auto c) { return c == 0x7d; }),
            "partial exposure reached output");
    reject([&] { result.add(other, single); });
    result.add(b, single);
    reject([&] { result.add(a, single); });
    const float x = 49.f / 219, y = 181.f / 219;
    const auto code = uint16_t(std::sqrt((x * x + x * x + y * y) * (1.f / 3)) * 65535 + .5f);
    const auto expected = bits == 16 ? code : (code + 128) / 257;
    for (int row = 0; row < v.height; ++row) {
        const auto* line = data.data() + row * stride;
        for (size_t offset = 0; offset < image.stride; offset += bits / 8) {
            uint16_t value = 0;
            std::memcpy(&value, line + offset, bits / 8);
            require(value == expected, "incorrect multi-picture exposure");
        }
        for (size_t offset = image.stride; offset < stride; ++offset)
            require(line[offset] == 0x7d, "overwrote exposure padding");
    }
}
} // namespace

int main() try {
    // At 1024 a half-ULP advance rounds back to the same even float
    // at every column. Multiplying by the column would change the result.
    constexpr float left = 1024.f, right = left + 0x1p-11f;
    for (int x = 0; x < grid::size; ++x) {
        require(grid::step(left, right, left, right, x, .5f) == left,
                "grid step lost intermediate rounding");
        require(grid::step(0.f, 8.f, 2.f, 10.f, x, .5f) == float(x + 1),
                "grid step selected the wrong column");
    }
    check_picture_count();
    check_planar_levels();
    check_fork_spots();
    test::check_grade_table();
    const auto graded = test::dual_metadata(128);
    graded->grade = reference::ilog_table();
    test::check_grade_images(test::dual_picture(graded, test::grid_texture()));
    test::check_fork_grid(test::dual_picture(test::dual_metadata(128), test::grid_texture()));
    test::check_fork_cube(Frame(test::cube_texture()));
    exercise(8);
    exercise(16);
    std::cout << "synthetic exposure passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
