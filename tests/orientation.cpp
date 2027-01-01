#include "orientation.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace sisu360;

namespace {
constexpr Vec up{0, -1, 0}, forward{0, 0, 1};
constexpr double step = 0.005;

void close(double actual, double expected, double tolerance = 1e-6) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << "Expected " << expected << ", got " << actual << '\n';
        throw std::runtime_error("orientation mismatch");
    }
}

void close(Vec actual, Vec expected, double tolerance = 1e-5) {
    close(actual.x, expected.x, tolerance);
    close(actual.y, expected.y, tolerance);
    close(actual.z, expected.z, tolerance);
}

template <typename F> void reject(F attempt) {
    try {
        attempt();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid motion was accepted");
}

void timing() {
    close(x4_camera_axes({1, 2, 3}), {-3, 1, -2});
    const auto origin = std::numeric_limits<std::uint64_t>::max() - 10;
    close(exposure_time(origin - 1, origin, 2, .0005, .01), -.003501, 1e-12);
    close(exposure_time(45000, 1000, 2, .0005, .01, 0, .02), .0305, 1e-12);
    close(exposure_time(45000, 1000, 2, .0005, .01, 1, .02), .0505, 1e-12);
    reject([] { exposure_time(0, 0, 0, 0, -.01); });
    reject([] { exposure_time(0, 0, 0, 0, .01, 1.1); });
    reject([] { exposure_time(0, 0, 0, 0, .01, .5, -.01); });
    reject([] { exposure_time(0, 0, NAN, 0, .01); });
}

void gravity() {
    for (Vec force : {up, Vec{0, 1, 0}, Vec{.6f, -.8f, 0}, Vec{0, -.8f, .6f}}) {
        const MotionSample still[] = {{0, {}, force}, {step, {}, force}};
        const OrientationTrack track(still, 0);
        const auto pose = track.camera_to_world(step);
        close(pose * force, up);
        close(pose.c.x, 0);
        close(track.world_to_camera(step) * up, force);
    }

    // One second of lateral acceleration at the start cannot determine the horizon.
    std::vector<MotionSample> samples;
    for (int i = 0; i <= 6000; ++i)
        samples.push_back({i * step, {}, i < 200 ? Vec{.36f, -1, 0} : up});
    const OrientationTrack track(samples, 0);
    close(track.camera_to_world(0) * up, up, .025);

    // Check drift on an observable axis. Gravity cannot distinguish yaw bias from slow panning.
    for (auto& sample : samples) {
        sample.accel = up;
        sample.gyro = {.004f, 0, 0};
    }
    const OrientationTrack biased(samples, 0);
    close(biased.camera_to_world(30) * up, up, .01);
}

void rotations() {
    const MotionQuaternion q{.5, .5, .5, .5}, opposite{-.5, -.5, -.5, -.5};
    close(q.interpolate(opposite, .5).matrix() * forward, q.matrix() * forward);
    std::vector<MotionSample> samples;
    for (int i = 0; i <= 800; ++i)
        samples.push_back({i * step, {0, pi / 2, 0}, up});
    const OrientationTrack track(samples, .5);
    close(track.camera_to_world(.5) * forward, forward);
    close(track.camera_to_world(1.5) * forward, {1, 0, 0});
    close(track.world_to_camera(1.5) * forward, {-1, 0, 0});
    for (int i = 0; i <= 16; ++i) {
        const double row = i / 16.;
        const float delta = static_cast<float>((row - .5) * .02);
        close(track.pose_at(2.5, row, .02) * forward, ry(-pi - delta * pi / 2) * forward);
    }
    for (double t : {0., .1234, 1., 2.499, 2.501, 4.}) {
        const Mat pose = track.camera_to_world(t);
        close(pose.a.cross(pose.b), pose.c);
        close(track.world_to_camera(t) * (pose * forward), forward);
    }
    // A linear ramp integrates exactly using the interval's midpoint angular velocity.
    for (auto& sample : samples)
        sample.gyro = {0, static_cast<float>(sample.seconds * .25), 0};
    close(OrientationTrack(samples, 0).camera_to_world(4) * forward, ry(2) * forward);
}

void handheld() {
    // Differentiate Ry(yaw) Rx(pitch) Rz(roll) in body coordinates independently of
    // quaternion integration. Exercise multiple fit windows with a constant gyro offset.
    std::vector<MotionSample> samples;
    std::vector<Mat> truth;
    for (int i = 0; i <= 60000; ++i) {
        const float t = float(i * step);
        const float yaw = .8f * std::sin(.4f * t), pitch = .7f * std::sin(.9f * t);
        const float roll = .5f * std::sin(.8f * t);
        const Mat attitude = ry(yaw) * rx(pitch) * rz(roll);
        truth.push_back(attitude);
        const Vec yaw_rate{0, .32f * std::cos(.4f * t), 0};
        const Vec pitch_rate{.63f * std::cos(.9f * t), 0, 0};
        const Vec roll_rate{0, 0, .4f * std::cos(.8f * t)};
        const Vec gyro = rz(-roll) * (rx(-pitch) * yaw_rate + pitch_rate) + roll_rate;
        samples.push_back({i * step, gyro + Vec{.004f, -.004f, .004f}, attitude.inv() * up});
    }
    const OrientationTrack track(samples, 0);
    for (size_t i = 0; i < samples.size(); i += 100) {
        const auto actual = track.camera_to_world(samples[i].seconds);
        const auto delta = actual * truth[i].inv();
        const auto angle = [delta](Vec axis) {
            const Vec actual_axis = delta * axis;
            const Vec cross = actual_axis.cross(axis);
            return std::atan2(std::sqrt(cross.dot(cross)), axis.dot(actual_axis)) / rad;
        };
        close(angle(up), 0, 1);
        close(angle(forward), 0, 2);
    }
}

void correlated_acceleration(int seconds, bool in_world, float bias) {
    // Smooth pans with sustained non-gravitational force and a small constant
    // sensor bias. Compute body rates from the analytic yaw, pitch and roll.
    std::vector<MotionSample> samples;
    std::vector<Mat> truth;
    for (int i = 0; i <= seconds * 200; ++i) {
        const float t = float(i * step);
        const float yaw = 1.65f * std::sin(.1f * t), pitch = .2f * std::sin(.7f * t);
        const float roll = .2f * std::sin(.4f * t);
        const Mat attitude = ry(yaw) * rx(pitch) * rz(roll);
        truth.push_back(attitude);
        const Vec dy{0, .165f * std::cos(.1f * t), 0};
        const Vec dp{.14f * std::cos(.7f * t), 0, 0};
        const Vec dr{0, 0, .08f * std::cos(.4f * t)};
        const Vec rate = rz(-roll) * (rx(-pitch) * dy + dp) + dr;
        const Vec force{.05f * std::sin(.2f * t), .05f * std::sin(3 * t), .05f * std::sin(.6f * t)};
        const Vec acceleration = in_world ? attitude.inv() * force : force;
        samples.push_back({i * step, rate + Vec{bias, -bias, bias}, attitude.inv() * up + acceleration});
    }
    const OrientationTrack track(samples, 0);
    for (size_t i = 0; i < samples.size(); i += 100) {
        const auto rotation = track.camera_to_world(samples[i].seconds);
        const auto angle = [](Vec actual, Vec expected) {
            const Vec cross = actual.cross(expected);
            return std::atan2(std::sqrt(cross.dot(cross)), actual.dot(expected)) / rad;
        };
        close(angle(rotation.c, truth[i].c), 0, 3);
        close(angle(rotation * (truth[i].inv() * up), up), 0, 2);
    }
}

void invalid_motion() {
    reject([] { OrientationTrack({}, 0); });
    MotionSample samples[] = {{0, {}, up}, {.01, {}, up}};
    const OrientationTrack track(samples, 0);
    reject([&] { track.camera_to_world(-.01); });
    reject([&] { track.world_to_camera(.02); });
    reject([&] { track.pose_at(0, 0, .02); });
    reject([&] { track.camera_to_world(NAN); });
    reject([&] { OrientationTrack(samples, .02); });
    for (double t : {0., -.01, .08, std::numeric_limits<double>::quiet_NaN()}) {
        samples[1].seconds = t;
        reject([&] { OrientationTrack(samples, 0); });
    }
    samples[1].seconds = .01;
    samples[0].gyro.x = NAN;
    reject([&] { OrientationTrack(samples, 0); });
    samples[0].gyro.x = 400;
    reject([&] { OrientationTrack(samples, 0); });
    samples[0].gyro = {};
    samples[0].accel = samples[1].accel = {};
    reject([&] { OrientationTrack(samples, 0); });
    samples[0].accel = samples[1].accel = {0, -1.5f, 0};
    reject([&] { OrientationTrack(samples, 0); });
    samples[0].accel = samples[1].accel = {0, 0, 1};
    reject([&] { OrientationTrack(samples, 0); });
}
} // namespace

int main() try {
    timing();
    gravity();
    rotations();
    handheld();
    correlated_acceleration(76, false, .004f);
    // Exercise the long, weakly observable case in both bias directions.
    correlated_acceleration(300, true, -.004f);
    correlated_acceleration(300, true, .004f);
    correlated_acceleration(300, false, -.004f);
    correlated_acceleration(300, false, .004f);
    correlated_acceleration(300, false, 0);
    invalid_motion();
    std::cout << "synthetic orientation passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
