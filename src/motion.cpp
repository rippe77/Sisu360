// Raw sensor and shutter conventions adapted from reframe360.
#include "motion.hpp"
#include "sisu360/sisu360.hpp"
#include <algorithm>
#include <bit>
#include <cstring>
#include <istream>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace sisu360 {
namespace {
constexpr std::uint64_t tolerance_us = 1000;
// The measured X4 shutter and movie rates differed by up to 42 ppm.
// Allow 100 ppm of relative clock drift in addition to the timestamp tolerance.
constexpr double shutter_rate_tolerance = 100e-6;
constexpr std::uint32_t imu_stride = 20, shutter_stride = 16;
// Cap both the raw record sizes and their expanded trajectories before allocation.
constexpr std::int64_t max_frames = 300'000;
constexpr std::uint32_t max_samples = 4'000'000;

void check(bool valid, const char* message) {
    if (!valid)
        throw std::invalid_argument(message);
}

std::uint64_t distance_us(std::uint64_t a, std::uint64_t b) {
    return a < b ? b - a : a - b;
}

std::uint64_t ticks_per_frame(const Info& info, X4Rate rate) {
    check(info.model == "Insta360 X4" && info.mode == "standard" && info.lens == "bare" &&
              info.num > 0 && info.den > 0 && (rate.matches(24, 1) || rate.matches(30'000, 1001)) &&
              info.fps == double(rate.num) / rate.den,
          "unverified motion profile");
    const auto numerator = std::uint64_t(info.den) * rate.den;
    const auto denominator = std::uint64_t(info.num) * rate.num;
    check(numerator % denominator == 0, "nonintegral frame clock");
    return numerator / denominator;
}

void validate(const MotionInput& m, std::int64_t frames, double period) {
    check(frames > 0 && frames <= max_frames, "invalid motion frame count");
    check(m.raw == 1 && m.g == 32 && m.dps == 2000, "unverified motion encoding or units");
    check(m.first_us != 0 && std::abs(m.delay_ms) < 1000 * period && m.readout_ms > 0 &&
              m.readout_ms <= 1000 * period && m.lag_s >= 0 && m.lag_s < period,
          "invalid motion timing");
    check(m.begin >= 0 && m.end > m.begin, "invalid motion region");
    const auto& lenses = m.exposures;
    std::array records{m.imu, lenses[0], lenses[1]};
    std::sort(records.begin(), records.end(), [](auto a, auto b) { return a.offset < b.offset; });
    auto next = m.begin;
    for (auto r : records) {
        if (r.bytes == 0 && r.offset == 0)
            continue;
        check(r.offset >= next && r.offset <= m.end && r.bytes <= m.end - r.offset,
              "invalid motion record bounds");
        next = r.offset + r.bytes;
    }
    check(m.imu.bytes % imu_stride == 0 && m.imu.bytes / imu_stride >= 2 &&
              m.imu.bytes / imu_stride <= max_samples,
          "invalid IMU record length");
    for (int side = 0; side < (m.shared_shutter() ? 1 : 2); ++side) {
        const auto r = lenses[side];
        check(r.bytes % shutter_stride == 0 && r.bytes / shutter_stride >= frames &&
                  r.bytes / shutter_stride <= max_frames,
              "invalid exposure record length");
    }
}

template <class T> T little_endian(const char* src) {
    std::array<char, sizeof(T)> data;
    std::memcpy(data.data(), src, data.size());
    if constexpr (std::endian::native == std::endian::big)
        std::reverse(data.begin(), data.end());
    return std::bit_cast<T>(data);
}

// Keep a single bounded batch of packed bytes, including for large recordings.
template <std::size_t stride, class F>
void each_sample(std::istream& file, MotionRecord record, F consume) {
    file.seekg(record.offset);
    std::array<char, stride * 1024> buffer;
    std::size_t left = record.bytes;
    while (left) {
        const auto size = std::min(buffer.size(), left);
        check(bool(file.read(buffer.data(), std::streamsize(size))), "short motion record");
        for (std::size_t i = 0; i < size; i += stride)
            consume(buffer.data() + i);
        left -= size;
    }
}

template <typename T> Vector3<T> axes(const char* src, T unit) {
    // Signed 16-bit integers and the axis permutation are exact even in float.
    // Widen before applying the reference's non-binary gyro unit.
    const auto axis = [](const char* p) { return float(little_endian<std::uint16_t>(p)) - 32768; };
    return x4_camera_axes({axis(src), axis(src + 2), axis(src + 4)}).template as<T>() * unit;
}

double reference_center(std::uint64_t stamp, std::uint64_t origin, const MotionInput& m,
                        double duration) {
    const double us = stamp >= origin ? double(stamp - origin) : -double(origin - stamp);
    return us / 1e6 + m.delay_ms / 1000 - m.lag_s - duration * .5;
}
} // namespace

X4Motion X4Motion::read(std::istream& file, const MotionInput& m, const Info& info,
                        std::int64_t frames) {
    const auto ticks = ticks_per_frame(info, m.rate);
    const bool reference = info.orientation == "reframe";
    const double period = double(m.rate.den) / m.rate.num;
    validate(m, frames, period);
    const float gyro_unit = float(m.dps) * rad / 32768;
    const float force_unit = float(m.g) / 32768;
    const double gyro_unit64 = double(m.dps) * std::numbers::pi / 180 / 32768;
    const double force_unit64 = double(m.g) / 32768;
    const double readout = reference ? m.readout_ms / 1000 : m.readout_ms * .001;
    std::vector<MotionSample> samples;
    std::vector<ReferenceMotionSample> precise;
    if (reference)
        precise.reserve(m.imu.bytes / imu_stride);
    else
        samples.reserve(m.imu.bytes / imu_stride);
    std::uint64_t origin = 0, previous = 0;
    each_sample<imu_stride>(file, m.imu, [&](const char* p) {
        const auto stamp = little_endian<std::uint64_t>(p);
        if (samples.empty() && precise.empty())
            origin = stamp;
        else
            check(stamp > previous && stamp - previous < 50'000, "invalid IMU timestamp");
        previous = stamp;
        // A sample exactly on a 100 ms boundary must enter the same gravity
        // interval as in the selected solver's original reader.
        const double elapsed = double(stamp - origin);
        const double seconds = reference ? elapsed / 1e6 : elapsed * 1e-6;
        // Bound the solver's time-domain buffers independently of the IMU byte count.
        check(seconds <= double(frames) * period + 60, "excessive IMU duration");
        if (reference)
            precise.push_back({seconds, axes(p + 14, gyro_unit64), axes(p + 8, force_unit64)});
        else
            samples.push_back({seconds, axes(p + 14, gyro_unit), axes(p + 8, force_unit)});
    });
    const double last_sample = reference ? precise.back().seconds : samples.back().seconds;

    Times times(static_cast<std::size_t>(frames));
    std::vector<std::uint64_t> front(m.shared_shutter() ? 0 : times.size());
    for (int side = 0; side < 2; ++side) {
        if (side == 1 && m.shared_shutter()) {
            // Some X4 trailers have only type 4. Use the reference renderer's
            // common clock hypothesis only when type 12 is entirely absent.
            for (auto& pair : times)
                pair[1] = pair[0];
            break;
        }
        std::size_t n = 0;
        std::uint64_t first = 0, last = 0;
        double min_late = 0, max_early = 0;
        each_sample<shutter_stride>(file, m.exposures[side], [&](const char* p) {
            const auto stamp = little_endian<std::uint64_t>(p);
            if (!n && stamp < m.first_us && m.first_us - stamp > tolerance_us)
                return; // Sensor pre-roll before the first video frame.
            if (n == 0)
                check(distance_us(stamp, m.first_us) <= tolerance_us, "first exposure mismatch");
            else
                check(stamp > last && std::abs(double(stamp - last) - 1e6 * period) <= tolerance_us,
                      "irregular exposure cadence");
            last = stamp;
            if (n == times.size())
                return; // Sensor post-roll is outside the video timeline.
            if (n == 0)
                first = stamp;
            // Bound every interval, including excursions that cancel before EOF.
            // For a late clock, error - drift may grow by at most tolerance_us
            // from any prior minimum. Reverse the signs for an early clock.
            const double elapsed = double(n) * 1e6 * period;
            const double error = double(stamp - first) - elapsed;
            const double drift = elapsed * shutter_rate_tolerance;
            const double late = error - drift, early = error + drift;
            check(late - min_late <= tolerance_us && max_early - early <= tolerance_us,
                  "exposure clock drift");
            min_late = std::min(min_late, late);
            max_early = std::max(max_early, early);
            if (!front.empty()) {
                if (side == 0)
                    front[n] = stamp;
                else
                    check(distance_us(stamp, front[n]) <= tolerance_us, "lens exposure mismatch");
            }
            const double duration = little_endian<double>(p + 8);
            check(duration > 0 && duration <= period, "invalid shutter duration");
            const double mid = reference ? reference_center(stamp, origin, m, duration)
                                         : exposure_time(stamp, origin, m.delay_ms, m.lag_s, duration);
            check(mid >= .5 * readout && mid + .5 * readout <= last_sample,
                  "incomplete IMU coverage");
            times[n++][side] = {mid, duration};
        });
        check(n == times.size(), "incomplete exposure coverage");
    }
    const auto first = times.front()[0].center;
    auto track = reference
                     ? OrientationSolver(std::in_place_type<ReferenceOrientation>, precise, first)
                     : OrientationSolver(std::in_place_type<OrientationTrack>, samples, first);
    return X4Motion(info.start_pts, ticks, readout, m.shared_shutter(), std::move(times),
                    std::move(track));
}

X4Motion::X4Motion(std::int64_t start, std::uint64_t ticks, double readout, bool shared,
                   Times times, OrientationSolver track)
    : start_(start), ticks_(ticks), readout_(readout), shared_(shared),
      times_(std::move(times)), track_(std::move(track)) {}

std::size_t X4Motion::index(std::int64_t pts) const {
    const auto delta = std::uint64_t(pts) - std::uint64_t(start_);
    check(pts >= start_ && delta % ticks_ == 0 && delta / ticks_ < times_.size(),
          "frame outside exposure clock");
    return static_cast<std::size_t>(delta / ticks_);
}

double X4Motion::center(std::int64_t pts, int side) const {
    check(side == 0 || side == 1, "invalid lens index");
    return times_[index(pts)][side].center;
}

X4Motion::Timing X4Motion::timing(std::int64_t pts) const {
    const auto i = index(pts);
    const auto& [front, rear] = times_[i];
    return {i, {front.center, rear.center}, {front.duration, rear.duration}, readout_};
}

void X4Motion::pose_rows(std::int64_t pts, Mat (&rows)[2][17], Hold hold) const {
    std::visit([&](const auto& track) {
        for (int side = 0; side < 2; ++side) {
            const double mid = center(pts, side);
            for (int row = 0; row <= 16; ++row)
                rows[side][row] = track.pose_at(mid, row / 16., readout_, hold);
        }
    }, track_);
}

double X4Motion::heading_delta(std::int64_t pts, double offset_s) const {
    const auto& track = std::get<ReferenceOrientation>(track_);
    const double recorded = center(pts, 0);
    return track.held_heading(recorded + offset_s) - track.held_heading(recorded);
}

void X4Motion::pose_rows(std::int64_t pts, Mat64 (&rows)[2][17], Hold hold) const {
    if (const auto* port = std::get_if<ReferenceOrientation>(&track_)) {
        for (int side = 0; side < 2; ++side) {
            const double mid = center(pts, side);
            for (int row = 0; row <= 16; ++row)
                rows[side][row] = port->pose_at64(mid, row / 16., readout_, hold);
        }
        return;
    }
    Mat native[2][17];
    pose_rows(pts, native, hold);
    for (int side = 0; side < 2; ++side)
        for (int row = 0; row <= 16; ++row)
            rows[side][row] = native[side][row].as<double>();
}
} // namespace sisu360
