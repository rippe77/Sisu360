#include <sisu360/sisu360.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
void write_sphere(const std::filesystem::path& path) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << "YUV4MPEG2 W360 H180 F25:1 Ip A1:1 C420jpeg\n";
    for (int i = 0; i < 5; ++i) {
        out << "FRAME\n";
        for (int y = 0; y < 180; ++y) {
            for (int x = 0; x < 360; ++x) {
                const int band = 45 * (1 + ((x + 225) / 90) % 4);
                out.put(static_cast<char>((y < 15 ? 220 : y >= 165 ? 25 : band) + i));
            }
        }
        out << std::string(360 * 180 / 2, static_cast<char>(128));
    }
}

void check_padding(const sisu360::Frame& frame, int bits) {
    sisu360::View view{13, 7};
    view.bits = bits;
    auto image = frame.render(view);
    const auto stride = image.stride + 9;
    std::vector<uint8_t> dst(stride * view.height, 123);
    const auto required = stride * (view.height - 1) + image.stride;
    frame.render_into(view, dst.data(), stride, required);
    for (int y = 0; y < view.height; ++y) {
        auto src = image.data() + y * image.stride;
        auto row = dst.data() + y * stride;
        if (!std::equal(src, src + image.stride, row) ||
            !std::all_of(row + image.stride, row + stride, [](uint8_t v) { return v == 123; }))
            throw std::runtime_error("row contents or padding changed");
    }
    try {
        frame.render_into(view, dst.data(), stride, required - 1);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("short buffer accepted");
}

template<class Function>
void expect_invalid(Function action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid handle accepted");
}

void check_lifetime(sisu360::Frame frame) {
    auto keep = std::move(frame);
    expect_invalid([&] { (void)frame.pts(); });
    expect_invalid([&] { (void)frame.info(); });
    expect_invalid([&] { (void)frame.seconds(); });
    expect_invalid([&] { (void)frame.render({1, 1}); });
    if (keep.pts() != 0 || keep.seconds() != 0) throw std::runtime_error("lost retained frame");
    frame = keep;
    check_padding(frame, 8);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 1;
    sisu360::View shot[] = {{640, 360}, {640, 360}};
    shot[0].fov = 130;
    if (sisu360::reframe_divisor(3840, shot) != 2)
        return 1;
    shot[1].fov = 50;
    if (sisu360::reframe_divisor(3840, shot) != 1)
        return 1;
    expect_invalid([] { (void)sisu360::reframe_divisor(3840, {}); });
    try {
        sisu360::open("missing-file-for-test.insv");
        return 1;
    } catch (const std::runtime_error&) {
    }
    expect_invalid([] { (void)sisu360::Frame(nullptr); });
    write_sphere(argv[1]);
    sisu360::Options options;
    options.layout = "equirect";
    const auto info = sisu360::inspect(argv[1], options);
    if (info.imu || info.motion_frames || info.motion_step_pts || !info.backend.empty()) return 1;
    options.motion = true;
    expect_invalid([&] { (void)sisu360::inspect(argv[1], options); });
    options.motion = false;
    auto source = sisu360::open(argv[1], options);
    if (!source.demux_bytes()) return 1;
    auto frame = source.next();
    if (!frame || frame->pts() != 0 || source.decoded() != 1) return 1;
    const auto bytes = source.demux_bytes();
    check_padding(*frame, 8);
    if (source.decoded() != 1 || source.demux_bytes() != bytes) return 1;
    auto moved = std::move(source);
    expect_invalid([&] { (void)source.next(); });
    expect_invalid([&] { (void)source.demux_bytes(); });
    if (moved.demux_bytes() != bytes) return 1;
    moved.close();
    moved.close();
    expect_invalid([&] { (void)moved.info(); });
    expect_invalid([&] { (void)moved.seek_pts(0); });
    check_lifetime(*frame);
    check_padding(*frame, 16);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
