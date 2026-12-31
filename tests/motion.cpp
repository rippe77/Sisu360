#include "motion.hpp"
#include "sisu360/sisu360.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {
using namespace sisu360;

template <typename F> void reject(F attempt) {
    try {
        attempt();
    } catch (const std::invalid_argument&) {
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
    data.info.start_pts = std::numeric_limits<std::int64_t>::max() - count * 3003;
    data.info.den = 90'000;
    close(data.read().center(data.info.start_pts + 3003, 0), .0965 + .033366 - .002);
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

void invalid_motion() {
    corrupt([](auto& d) { d.info.model = "Insta360 X5"; });
    corrupt([](auto& d) { d.info.mode = "timelapse"; });
    corrupt([](auto& d) { d.info.fps = 30; });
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
} // namespace

int main() try {
    timed_rows();
    shared_exposure();
    invalid_motion();
    std::cout << "synthetic X4 motion records passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
