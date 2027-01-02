#include "motion.hpp"
#include "detail.hpp"
#include <cstring>
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace sisu360;

template <typename F> void reject(F attempt, std::string_view reason = {}) {
    try {
        attempt();
    } catch (const std::invalid_argument& error) {
        if (!reason.empty() && reason != error.what())
            throw;
        return;
    }
    throw std::runtime_error("invalid motion was accepted");
}

void close(double actual, double expected, double tolerance = 1e-6) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << "Expected " << expected << ", got " << actual << '\n';
        throw std::runtime_error("wrong exposure or orientation");
    }
}

template <class T> void append(std::string& data, T value) {
    auto bytes = std::bit_cast<std::array<char, sizeof(T)>>(value);
    if constexpr (std::endian::native == std::endian::big)
        std::reverse(bytes.begin(), bytes.end());
    data.append(bytes.data(), bytes.size());
}

constexpr std::uint64_t origin = std::numeric_limits<std::uint64_t>::max() - 3'000'000;
constexpr std::uint64_t first = origin + 100'000;
constexpr int count = 30;
constexpr double turn = 125 * rad;

struct TestFile {
    Info info;
    MotionInput config;
    std::string bytes = "synthetic";
    TestFile() {
        info.model = "Insta360 X4";
        info.mode = "standard";
        info.lens = "bare";
        info.num = 1;
        info.den = 30'000;
        info.fps = 30'000. / 1001;
        info.start_pts = -400'000;
        config.rate = {30'000, 1001};
        config.first_us = first;
        config.raw = 1;
        config.g = 32;
        config.dps = 2000;
        config.delay_ms = 2;
        config.readout_ms = 16;
        config.lag_s = .0005;
        config.begin = bytes.size();
        config.imu.offset = config.begin;
        // Gyro +125 deg/s around the camera's down axis, upright 1g.
        for (std::uint64_t n = 0; n <= 1300; ++n) {
            append(bytes, origin + n * 1000);
            for (auto v : {31744, 32768, 32768, 34816, 32768, 32768})
                append(bytes, static_cast<std::uint16_t>(v));
        }
        config.imu.bytes = 1301 * 20;
        for (int k = 0; k < 2; ++k) {
            auto& lens = config.exposures[k];
            lens.offset = bytes.size();
            for (int n = -2; n < count; ++n) {
                append(bytes, first + n * 100100 / 3 + k * 100);
                append(bytes, .01 + .002 * k + (n % 2 ? .004 : 0));
            }
            lens.bytes = (count + 2) * 16;
        }
        config.end = bytes.size();
    }
    template <class T> void replace(std::streamoff offset, T value) {
        std::string part;
        append(part, value);
        bytes.replace(static_cast<size_t>(offset), sizeof(T), part);
    }
    X4Motion read() const {
        std::istringstream input(bytes);
        return X4Motion::read(input, config, info, count);
    }
};

void timed_rows() {
    TestFile data;
    const auto motion = data.read();
    if (motion.shared_shutter())
        throw std::runtime_error("ignored back exposure clock");
    Mat rows[2][17];
    for (int n : {count - 1, 0, 5, 6, 5, 15, 0}) {
        const auto pts = data.info.start_pts + 1001 * n;
        motion.pose_rows(pts, rows);
        for (int side = 0; side < 2; ++side) {
            const double center =
                .0965 + (n * 100100 / 3) * 1e-6 - side * .0009 - (n % 2 ? .002 : 0);
            close(motion.center(pts, side), center, 1e-12);
            for (int r = 0; r <= 16; ++r) {
                const double time = center - .0965 + (r - 8) * .001;
                close(rows[side][r].c.x, -std::sin(time * turn));
                close(rows[side][r].c.z, std::cos(time * turn));
            }
        }
    }
    reject([&] { motion.pose_rows(data.info.start_pts - 1001, rows); });
    reject([&] { motion.pose_rows(data.info.start_pts + 1, rows); });
    reject([&] { motion.pose_rows(data.info.start_pts + count * 1001, rows); });
    reject([&] { motion.pose_rows(std::numeric_limits<std::int64_t>::max(), rows); });
    reject([&] { motion.center(data.info.start_pts, 2); });
    // A double-precision renderer must preserve the native float trajectory.
    Mat64 wide[2][17];
    for (auto hold : {Hold::world, Hold::camera_heading, Hold::fpv}) {
        motion.pose_rows(data.info.start_pts, rows, hold);
        motion.pose_rows(data.info.start_pts, wide, hold);
        for (int side : {0, 1})
            for (int row = 0; row <= 16; ++row) {
                close(wide[side][row].c.x, rows[side][row].c.x, 0);
                close(wide[side][row].c.z, rows[side][row].c.z, 0);
            }
    }
    data.info.start_pts = std::numeric_limits<std::int64_t>::max() - count * 3003;
    data.info.den = 90'000;
    close(data.read().center(data.info.start_pts + 3003, 0), .0965 + .033366 - .002);
}

void reference_rows() {
    // Keep this turn under nine tenths of a second so the fork has no
    // motionless second. Check the packed gyro scale before any float cast.
    for (int code : {-32768, 32767}) {
        TestFile data;
        data.info.orientation = "reframe";
        data.config.readout_ms = 30.761;
        data.config.imu.bytes = 861 * 20;
        for (int i = 0; i <= 860; ++i)
            data.replace(data.config.imu.offset + 20 * i + 14, std::uint16_t(32768 + code));
        std::istringstream input(data.bytes);
        const auto track = X4Motion::read(input, data.config, data.info, 12);
        Mat64 rows[2][17];
        reject([&] { track.pose_rows(data.info.start_pts + 1, rows); });
        reject([&] { track.pose_rows(data.info.start_pts + 12 * 1001, rows); });
        const double half = code * (2000 * std::numbers::pi / 180 / 32768) / 2000;
        // Exact normalized interpolation of two yaw samples in a 1 ms interval.
        const auto yaw = [half](double t) {
            const double n = std::floor(t * 1000), u = t * 1000 - n;
            return 2 * (n * half + std::atan2(u * std::sin(half), 1 - u + u * std::cos(half)));
        };
        const double anchor = yaw(.0965);
        for (int n : {0, 3, 5, 11}) {
            const auto pts = data.info.start_pts + 1001 * n;
            track.pose_rows(pts, rows);
            for (int side : {0, 1}) {
                const double stamp = (100000 + n * 100100 / 3 + side * 100) / 1e6;
                const double duration = .01 + .002 * side + (n % 2 ? .004 : 0);
                const double center = stamp + 2. / 1000 - .0005 - .5 * duration;
                for (int row = 0; row <= 16; ++row) {
                    const double time = center + (row / 16. - .5) * (30.761 / 1000);
                    const double expected = anchor - yaw(time);
                    close(rows[side][row].c.x, std::sin(expected), 2e-13);
                    close(rows[side][row].c.z, std::cos(expected), 2e-13);
                }
                close(track.center(pts, side), center, 0);
            }
        }
    }
}

void clock_24() {
    TestFile data;
    data.config.rate = {24, 1};
    data.info.fps = 24;
    data.info.den = 24'000;
    // The movie clock changes independently of the exposure clock.
    reject([&] { data.read(); });
    data.config.first_us -= 30'000;
    for (const auto& lens : data.config.exposures)
        for (int n = -2; n < count; ++n)
            data.replace(lens.offset + (n + 2) * 16, data.config.first_us + n * 1'000'000 / 24);
    // Allow a 40 ms shutter at 24 fps. Exercise the longer period without
    // extrapolating past the last IMU sample.
    for (const auto& lens : data.config.exposures)
        data.replace(lens.offset + 40, .04);
    data.config.readout_ms = 40;
    data.config.delay_ms = 35;
    data.config.lag_s = .04;
    const auto motion = data.read();
    Mat rows[2][17];
    for (int n : {29, 0, 1, 23, 24, 5}) {
        const auto pts = data.info.start_pts + 1000 * n;
        motion.pose_rows(pts, rows);
        const double center = .065 + (n * 1'000'000 / 24) * 1e-6 -
                              (n == 0 ? .02 : .005 + (n % 2 ? .002 : 0));
        close(motion.center(pts, 0), center, 1e-12);
        close(rows[0][0].c.x, -std::sin((center - .045 - .020) * turn));
        close(rows[0][16].c.x, -std::sin((center - .045 + .020) * turn));
    }
    reject([&] { motion.center(data.info.start_pts + 1001, 0); });
    for (double fps : {24'000. / 1001, 24.000000001, 25., 30., 30'000. / 1001}) {
        data.info.fps = fps;
        reject([&] { data.read(); });
    }
    data.info.fps = 24;
    data.info.den = 1000;
    reject([&] { data.read(); });
    data.info.den = 24'000;
    data.config.readout_ms = 42;
    reject([&] { data.read(); });
    data.config.readout_ms = 40;
    data.replace(data.config.exposures[0].offset + 40, .042);
    reject([&] { data.read(); });
}

void shared_exposure() {
    TestFile data;
    auto& m = data.config;
    m.exposures[1] = {};
    m.readout_ms = 30.761;
    m.delay_ms = 1.6;
    data.bytes.resize(static_cast<size_t>(m.exposures[0].offset));
    for (int n = -5; n < count + 3; ++n) {
        append(data.bytes, first + n * 100100 / 3);
        append(data.bytes, .012);
    }
    m.exposures[0].bytes = (count + 8) * 16;
    m.end = data.bytes.size();
    const auto motion = data.read();
    if (!motion.shared_shutter())
        throw std::runtime_error("missing shared exposure diagnostic");
    Mat rows[2][17];
    for (int n = 0; n < count; ++n) {
        const auto pts = data.info.start_pts + 1001 * n;
        motion.pose_rows(pts, rows);
        const double t = (n * 100100 / 3) * 1e-6;
        close(motion.center(pts, 0), .0951 + t, 1e-12);
        close(motion.center(pts, 1), .0951 + t, 1e-12);
        for (int r = 0; r <= 16; ++r) {
            const double yaw = turn * (t + (r / 16. - .5) * .030761);
            close(rows[0][r].c.x, -std::sin(yaw));
            close(rows[1][r].c.x, rows[0][r].c.x, 0);
        }
    }
}

template <typename F> void corrupt(F edit) {
    TestFile data;
    edit(data);
    reject([&] { data.read(); });
}

void reference_coverage() {
    // The reference solver shares the strict input checks with the native one.
    // Check that each fixture fails at the intended validation step.
    const auto rejected = [](std::string_view reason, auto edit) {
        TestFile data;
        data.info.orientation = "reframe";
        edit(data);
        reject([&] { data.read(); }, reason);
    };
    rejected("invalid IMU timestamp", [](auto& d) { d.replace(d.config.imu.offset + 20, origin); });
    const auto gap = [](TestFile& d, std::uint64_t interval) {
        // Shift the whole suffix to isolate a single long interval.
        for (int n = 600; n <= 1300; ++n)
            d.replace(d.config.imu.offset + n * 20, origin + (n - 1) * 1000 + interval);
    };
    TestFile valid;
    valid.info.orientation = "reframe";
    gap(valid, 49'999);
    valid.read();
    rejected("invalid IMU timestamp", [&](auto& d) { gap(d, 50'000); });
    rejected("excessive IMU duration", [](auto& d) {
        // Each individual interval is legal. Start near zero to avoid timestamp wrap.
        for (int n = 0; n <= 1300; ++n)
            d.replace(d.config.imu.offset + n * 20, std::uint64_t(n) * 48'000);
    });
    // Exposure centres are covered, but the first or last sensor row is not.
    rejected("incomplete IMU coverage", [](auto& d) {
        d.config.imu.offset += 90 * 20;
        d.config.imu.bytes -= 90 * 20;
    });
    rejected("incomplete IMU coverage", [](auto& d) { d.config.imu.bytes = 1066 * 20; });
    rejected("invalid exposure record length", [](auto& d) { d.config.exposures[0].bytes -= 48; });
    // Pre-roll counts towards the table length but cannot fill a missing video instant.
    rejected("incomplete exposure coverage", [](auto& d) { d.config.exposures[1].bytes -= 16; });
}

void shutter_drift() {
    // Both lenses can move together while each adjacent interval is within
    // 1 ms. Include a clock that recovers before the last picture.
    for (int direction : {-1, 1}) {
        for (bool recover : {false, true}) {
            TestFile data;
            for (const auto& lens : data.config.exposures)
                for (int i = 0; i < count; ++i) {
                    const int steps = recover ? std::min(i, count - 1 - i) : i;
                    const auto stamp = first + i * 100100 / 3 + direction * 900 * steps;
                    data.replace(lens.offset + (i + 2) * 16, stamp);
                }
            reject([&] { data.read(); });
        }
        // Every stamp stays within 800 us of the initial clock. A short
        // excursion between two interior stamps still spans 1.6 ms.
        TestFile interior;
        interior.config.exposures[1] = {};
        const auto offset = interior.config.exposures[0].offset;
        interior.replace(offset + 12 * 16, first + 10 * 100100 / 3 + direction * 800);
        interior.replace(offset + 14 * 16, first + 12 * 100100 / 3 - direction * 800);
        reject([&] { interior.read(); });
    }

    // A small steady rate error plus bounded timestamp jitter is legitimate.
    // Form intervals before converting high absolute stamps to floating point.
    TestFile data;
    for (const auto& lens : data.config.exposures)
        for (int i = 0; i < count; ++i)
            data.replace(lens.offset + (i + 2) * 16,
                         first + i * 100100 / 3 + 2 * i + (i >= 20 ? 980 : 0));
    const auto motion = data.read();
    const double elapsed = ((count - 1) * 100100 / 3 + 2 * (count - 1) + 980) * 1e-6;
    const double center = .1 + elapsed + .002 - .0005 - .014 * .5;
    close(motion.center(data.info.start_pts + (count - 1) * 1001, 0), center, 1e-12);
}

void invalid_motion() {
    corrupt([](auto& d) { d.info.model = "Insta360 X5"; });
    corrupt([](auto& d) { d.info.mode = "timelapse"; });
    corrupt([](auto& d) { d.info.fps = 30; });
    corrupt([](auto& d) { d.config.rate = {30, 1}; });
    corrupt([](auto& d) { d.config.rate = {24'000, 1001}; });
    corrupt([](auto& d) { d.config.rate = {0, 0}; });
    corrupt([](auto& d) { d.config.rate = {-30'000, -1001}; });
    corrupt([](auto& d) { d.info.num = 0; });
    corrupt([](auto& d) { d.info.den = 1000; });
    corrupt([](auto& d) { d.config.raw = 0; });
    corrupt([](auto& d) { d.config.g = 0; });
    corrupt([](auto& d) { d.config.g = 16; });
    corrupt([](auto& d) { d.config.dps = 1234; });
    corrupt([](auto& d) { d.config.readout_ms = NAN; });
    corrupt([](auto& d) { d.config.delay_ms = 100; });
    corrupt([](auto& d) { d.config.lag_s = -.001; });
    corrupt([](auto& d) { d.config.first_us -= 5000; });
    corrupt([](auto& d) { d.config.imu.bytes = 20; });
    corrupt([](auto& d) { d.config.imu.bytes = 0xffffffffu; });
    corrupt([](auto& d) { d.config.imu.offset = -1; });
    corrupt([](auto& d) { --d.config.imu.bytes; });
    corrupt([](auto& d) { d.config.imu.offset = std::numeric_limits<std::streamoff>::max(); });
    corrupt([](auto& d) { d.config.exposures[1].bytes = 0; });
    corrupt([](auto& d) { d.config.exposures[1].offset = d.config.exposures[0].offset; });
    corrupt([](auto& d) { d.config.exposures[0].bytes -= 16; });
    corrupt([](auto& d) { --d.config.exposures[0].bytes; });
    corrupt([](auto& d) { d.bytes.pop_back(); });
    corrupt([](auto& d) { d.replace(d.config.imu.offset + 20, origin); });
    corrupt([](auto& d) { d.replace(d.config.imu.offset + 20, origin - 1); });
    corrupt([](auto& d) { d.config.imu.bytes = 1069 * 20; });
    corrupt([](auto& d) { d.replace(d.config.exposures[0].offset + 3 * 16, first); });
    corrupt([](auto& d) { d.replace(d.config.exposures[0].offset + 3 * 16, first + 12'000); });
    corrupt([](auto& d) { d.replace(d.config.exposures[1].offset + 3 * 16, first + 35'000); });
    for (double bad : {0., -.01, .04, std::numeric_limits<double>::quiet_NaN()})
        corrupt([bad](auto& d) { d.replace(d.config.exposures[1].offset + 40, bad); });
}
Picture ramp(bool reverse) {
    auto f = picture();
    f->format = AV_PIX_FMT_YUV420P;
    f->width = f->height = 180;
    f->color_range = AVCOL_RANGE_JPEG;
    check(av_frame_get_buffer(f.get(), 32), "allocate synthetic frame");
    for (int k = 0; k < 3; ++k)
        for (int y = 0; y < (k ? 90 : 180); ++y)
            std::memset(f->data[k] + f->linesize[k] * y,
                        k         ? 128
                        : reverse ? 255 - y
                                  : y,
                        k ? 90 : 180);
    return f;
}

double render(const Frame& frame, const char* hold, double yaw) {
    View v;
    v.yaw = yaw;
    v.width = v.height = 1;
    v.bits = 16;
    v.stabilization = hold;
    const auto image = frame.render(v);
    std::uint16_t luma;
    std::memcpy(&luma, image.pixels.data(), sizeof(luma));
    return luma / 257.;
}

Frame held(int frame_number, const std::shared_ptr<const Metadata>& meta) {
    auto data = std::make_shared<FrameData>();
    data->meta = meta;
    data->pts = meta->info.start_pts + 1001 * frame_number;
    data->pic[0] = ramp(false);
    data->pic[1] = ramp(true);
    return Frame(data);
}

void projection() {
    const TestFile data;
    auto m = std::make_shared<Metadata>();
    auto& info = m->info;
    info.width = info.height = 180;
    info.tracks = 2;
    info.layout = "insta";
    info.start_pts = data.info.start_pts;
    for (int k = 0; k < 2; ++k) {
        auto& lens = m->lens[k];
        lens.cx = lens.cy = lens.fx = lens.fy = 90;
        lens.mirror = 1;
        lens.transform = rz(pi / 2) * ry(k * pi);
    }
    try {
        render(held(0, m), "world", 0);
        throw std::runtime_error("world view accepted without motion");
    } catch (const std::invalid_argument&) {
    }
    m->motion = std::make_shared<const X4Motion>(data.read());
    info.imu = true;
    double worst = 0;
    for (int n : {0, 5, 15, 29}) {
        const auto frame = held(n, m);
        require(std::abs(render(frame, "camera", 0) - 90) < .003, "camera coordinates changed");
        for (auto hold : {"fpv", "camera_heading"}) {
            const auto view = render(frame, hold, 0);
            require(render(frame, hold, 0) == view, "unstable held view");
            require(view != render(frame, "world", 0), "hold had no effect");
        }
        for (int side : {0, 1}) {
            const double dt = (n * 100100 / 3) * 1e-6 - side * .0009 - (n % 2 ? .002 : 0);
            for (int angle = -85; angle <= 85; ++angle) {
                // Analytic sensor row for a distortion-free stereographic lens,
                // solved to convergence independently of the 17-sample interpolation.
                double row = 90;
                for (int i = 0; i < 20; ++i) {
                    const double relative = angle - 125 * .016 * (row / 180 - .5);
                    row = 90 + 90 * std::tan(relative * std::numbers::pi / 360);
                }
                const double expected = side ? 255 - row : row;
                const double actual = render(frame, "world", angle + side * 180 + dt * 125);
                worst = std::max(worst, std::abs(actual - expected));
            }
        }
    }
    std::cout << "worst rolling reprojection: " << worst << " px\n";
    require(worst < .005, "wrong row pose");

    // With no rear coverage, a ray just off the sensor at mid-exposure
    // can still land on a valid row after readout compensation.
    m->lens[1].cy = -500;
    reject([&] { render(held(0, m), "camera", 90.2); });
    double row = 90;
    for (int i = 0; i < 20; ++i)
        row = 90 + 90 * std::tan((90.2 - 2 * (row / 180 - .5)) * std::numbers::pi / 360);
    close(render(held(0, m), "world", 90.2), row, .005);

    // Reverse the sensor readout direction. A previously valid center
    // projection can move beyond the top edge on the final iteration.
    m->lens[0].transform = rz(-pi / 2);
    close(render(held(0, m), "camera", 89.75),
          90 - 90 * std::tan(89.75 * std::numbers::pi / 360), .005);
    reject([&] { render(held(0, m), "world", 89.75); });
}

} // namespace

int main() try {
    timed_rows();
    reference_rows();
    projection();
    shared_exposure();
    invalid_motion();
    reference_coverage();
    shutter_drift();
    clock_24();
    std::cout << "synthetic X4 motion records passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
