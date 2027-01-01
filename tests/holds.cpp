#include "orientation.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace sisu360;
constexpr double dt = .005;
constexpr double radians = std::numbers::pi / 180;
constexpr Vec up{0, -1, 0}, forward{0, 0, 1};

double angle(Vec a, Vec b) {
    const auto cross = a.cross(b);
    return std::atan2(std::sqrt(cross.dot(cross)), a.dot(b)) / radians;
}

void within(double error, double maximum) {
    if (!(error <= maximum)) {
        std::cerr << "hold error " << error << " exceeds " << maximum << " degrees\n";
        throw std::runtime_error("unexpected stabilized view");
    }
}

void stationary() {
    const Vec force = rz(-.5f) * up;
    const MotionSample pair[] = {{-1, {}, force}, {-1 + dt, {}, force}};
    const OrientationTrack track(pair, -1);
    const double t = -1 + dt * .5;
    within(angle(track.camera_to_world(t, Hold::camera_heading) * force, up), .001);
    within(angle(track.camera_to_world(t, Hold::fpv) * force, force), .001);
}

void vertical_heading(double pole) {
    std::vector<MotionSample> samples;
    const float speed = float(std::numbers::pi / 2 / pole);
    for (int i = 0; i <= 230; ++i) {
        const double time = i * dt;
        const auto gravity = rx(-speed * float(time)) * up;
        samples.push_back({time, {speed, 0, 0}, gravity});
    }
    const OrientationTrack track(samples, 0);
    within(angle(track.camera_to_world(pole) * forward, up), .001);
    // Keep a pure pitch sweep free of artificial yaw before and after the
    // singular point, even when it falls between 10 Hz bucket centers.
    for (double t : {.1, pole - .05, pole + .05})
        within(angle(track.camera_to_world(t, Hold::camera_heading).a, {1, 0, 0}), .01);
    try {
        track.camera_to_world(pole, Hold::camera_heading);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("vertical heading was accepted");
}

void follow() {
    std::vector<MotionSample> samples;
    constexpr double turn = 70 * radians;
    constexpr double frequency = 6 * 2 * std::numbers::pi;
    constexpr double shake = 8 * radians;
    for (int i = 0; i <= 3600; ++i) {
        const double t = i * dt;
        const float speed = float(turn + shake * frequency * std::cos(frequency * t));
        samples.push_back({t, {0, speed, 0}, up});
    }
    const OrientationTrack track(samples, .1);
    double heading_error = 0, fpv_error = 0;
    // Include repeated crossings of -180 and 180 degrees and non-IMU times.
    for (int i = 800; i < 2800; ++i) {
        const double t = (i + .5) * dt;
        const Mat moving = ry(float(turn * t + shake * std::sin(frequency * t)));
        const Vec ahead = ry(float(turn * t)) * forward;
        for (auto hold : {Hold::camera_heading, Hold::fpv}) {
            const auto pose = track.pose_at(t, .5, .012, hold);
            const double error = angle(moving * (pose * forward), ahead);
            auto& worst = hold == Hold::fpv ? fpv_error : heading_error;
            worst = std::max(worst, error);
            within(angle(track.camera_to_world(t, hold) * (pose * forward), forward), .001);
        }
    }
    std::cout << "maximum heading and FPV turn errors (degrees) " << heading_error << " "
              << fpv_error << '\n';
    within(heading_error, .15);
    within(fpv_error, .15);
}

// At least half a turn between heading buckets, well under half a turn
// between native poses. A smooth constant turn should have no residual yaw.
void fast_turn(double speed) {
    std::vector<MotionSample> samples;
    std::vector<MotionQuaternion> attitudes;
    std::vector<Vec> carried;
    constexpr double frame_s = .04;
    for (int i = 0; i <= 250; ++i) {
        const double half = speed * i * frame_s / 2;
        const double sign = i % 2 ? -1 : 1;
        attitudes.push_back({sign * std::cos(half), 0, sign * std::sin(half), 0});
        carried.push_back(up);
    }
    for (int i = 0; i <= 2000; ++i)
        samples.push_back({i * dt, {0, float(speed), 0}, up});
    const OrientationTrack frames(attitudes, carried, frame_s), imu(samples, 0);
    // Include times halfway between 10 Hz bucket centers, away from both ends.
    for (const auto* track : {&frames, &imu})
        for (int i = 400; i <= 600; ++i)
            within(angle(track->camera_to_world(i * .01, Hold::camera_heading).c, forward), .002);
}

void small_gravity_weights() {
    // A stationary prelude keeps the ordinary gyro weighting active. Far into
    // the turn, consistent gravity has a tiny but nonzero total weight.
    constexpr double frame_s = .04;
    const MotionQuaternion roll{std::cos(.16), 0, 0, std::sin(.16)};
    std::vector<MotionQuaternion> attitudes;
    std::vector<Vec> carried, rates;
    for (int i = 0; i <= 3000; ++i) {
        const double time = i * frame_s;
        const double half = 2.5 * std::max(0., time - 3);
        attitudes.push_back(roll * MotionQuaternion{std::cos(half), 0, std::sin(half), 0});
        carried.push_back(roll.matrix() * up);
        rates.push_back({0, time < 3 ? 0.f : 5.f, 0});
    }
    const OrientationTrack track(attitudes, carried, frame_s, rates);
    within(angle(track.camera_to_world(60) * up, up), .001);
    within(angle(track.camera_to_world(60).c, ry(5 * (60 - 3)) * forward), .001);

    // Tiny weights must still reject conflicting gravity observations.
    for (size_t i = carried.size() / 2; i < carried.size(); ++i)
        carried[i] = carried[i] * -1;
    try {
        OrientationTrack(attitudes, carried, frame_s, rates);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("inconsistent gravity was accepted");
}

void frame_turn(double pitch) {
    constexpr double frame_s = .04, turn = 45 * radians;
    constexpr Vec right{1, 0, 0};
    std::vector<MotionQuaternion> attitudes;
    std::vector<Vec> carried;
    const auto shake = [](double t) { return 7 * radians * std::sin(12 * std::numbers::pi * t); };
    for (int i = 0; i <= 500; ++i) {
        const double t = i * frame_s, yaw = turn * t + shake(t);
        const double a = std::cos(yaw / 2), b = std::sin(yaw / 2);
        const double s = i % 2 ? -1 : 1;
        const double c = s * std::cos(pitch / 2), d = s * std::sin(pitch / 2);
        // Alternating quaternion signs describe the same physical turns.
        attitudes.push_back({a * c, a * d, b * c, -b * d});
        carried.push_back(up);
    }
    const OrientationTrack track(attitudes, carried, frame_s);
    double worst = 0;
    for (int i = 100; i < 400; ++i) {
        const double t = i * frame_s;
        const Vec ahead = ry(float(turn * t)) * right;
        const Mat moving = ry(float(turn * t + shake(t))) * rx(float(pitch));
        within(angle(track.camera_to_world(t).a, moving.a), .001);
        for (auto hold : {Hold::camera_heading, Hold::fpv}) {
            const auto pose = track.world_to_camera(t, hold);
            worst = std::max(worst, angle(moving * (pose * right), ahead));
        }
    }
    std::cout << "maximum MAX turn error at pitch " << pitch / radians << " is " << worst << '\n';
    within(worst, .2);
}

void cross_poles() {
    std::vector<MotionQuaternion> attitudes;
    for (int i = -150; i <= 150; ++i) {
        const double pitch = .8 * radians * i;
        attitudes.push_back({std::cos(pitch / 2), std::sin(pitch / 2), 0, 0});
    }
    const std::vector<Vec> carried(attitudes.size(), up);
    const OrientationTrack track(attitudes, carried, .04);
    for (auto hold : {Hold::camera_heading, Hold::fpv}) {
        auto previous = track.camera_to_world(0, hold);
        for (size_t i = 1; i < attitudes.size(); ++i) {
            auto pose = track.camera_to_world(.04 * double(i), hold);
            within(angle(previous.a, pose.a), 4.1);
            within(angle(previous.c, pose.c), 5);
            within(angle(pose.a.cross(pose.b), pose.c), .001);
            previous = pose;
        }
    }
}

void bank(bool pitch) {
    const auto rotate = pitch ? rx : rz;
    constexpr double peak = 30 * radians, vibration = 8 * radians;
    constexpr double slow = std::numbers::pi / 10, fast = 12 * std::numbers::pi;
    std::vector<MotionSample> samples;
    std::vector<Vec> truth;
    for (int i = 0; i <= 2000; ++i) {
        const double t = i * dt;
        const double lean = peak * std::sin(slow * t) + vibration * std::sin(fast * t);
        const float rate =
            float(peak * slow * std::cos(slow * t) + vibration * fast * std::cos(fast * t));
        const Vec gyro = pitch ? Vec{rate, 0, 0} : Vec{0, 0, rate};
        truth.push_back(rotate(float(-lean)) * up);
        samples.push_back({t, gyro, truth.back()});
    }
    const OrientationTrack track(samples, 0);
    // Misleading accelerometer evidence must not enter the FPV solution.
    for (auto& sample : samples)
        sample.accel = sample.accel + Vec{.21f, 0, 0};
    const OrientationTrack biased(samples, 0);
    double worst = 0;
    for (int i = 400; i < 1600; ++i) {
        const double t = i * dt;
        const auto seen = track.camera_to_world(t, Hold::fpv) * truth[i];
        const auto expected = rotate(float(-peak * std::sin(slow * t))) * up;
        worst = std::max(worst, angle(seen, expected));
        within(angle(seen, biased.camera_to_world(t, Hold::fpv) * truth[i]), .001);
        within(angle(track.camera_to_world(t, Hold::camera_heading) * truth[i], up), .15);
    }
    std::cout << "maximum FPV " << (pitch ? "pitch" : "roll") << " error (degrees) " << worst
              << '\n';
    within(worst, .2);
}
} // namespace

int main() try {
    stationary();
    vertical_heading(1.05);
    vertical_heading(1.055);
    follow();
    for (int speed : {-1900, -1800, 1800, 1900})
        fast_turn(speed * radians);
    small_gravity_weights();
    frame_turn(0);
    frame_turn(90 * radians);
    frame_turn(-90 * radians);
    cross_poles();
    bank(false);
    bank(true);
    std::cout << "synthetic camera_heading and FPV passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
