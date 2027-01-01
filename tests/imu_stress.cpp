// Diagnostic only. Finite errors, even large ones, are reported without claiming accuracy.
#include "reference_orientation.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace sisu360;

namespace {
constexpr Vec up{0, -1, 0};
constexpr int hz = 200;

enum class Force { clean, periodic, mixed, world };
struct Scenario {
    const char* name;
    Force force;
    float yaw_frequency;
};
constexpr Scenario scenarios[] = {
    {"clean_fast", Force::clean, .3f}, {"clean", Force::clean, .1f},
    {"body_periodic", Force::periodic, .1f}, {"body_mixed", Force::mixed, .1f},
    {"world_periodic", Force::world, .1f},
};

Vec acceleration(Force force, float t, Mat world_to_body) {
    if (force == Force::clean)
        return {};
    Vec a{.05f * std::sin(.2f * t), .05f * std::sin(3 * t), .05f * std::sin(.6f * t)};
    if (force == Force::mixed)
        a = a + Vec{.005f * std::cos(.47f * t), .005f * std::sin(.51f * t),
                    .005f * std::sin(.91f * t)};
    return force == Force::world ? world_to_body * a : a;
}

float angle(Vec a, Vec b) {
    const auto cross = a.cross(b);
    const float sine = std::sqrt(cross.dot(cross)), cosine = a.dot(b);
    if (!std::isfinite(sine) || !std::isfinite(cosine) || (sine == 0 && cosine == 0))
        throw std::runtime_error("invalid direction in IMU stress test");
    return std::atan2(sine, cosine) / rad;
}

void report(std::vector<float>& errors) {
    std::ranges::sort(errors);
    // Nearest rank over every IMU sample, including both endpoints.
    const auto rank = errors.size() - errors.size() / 20;
    std::cout << ',' << errors[rank - 1] << ',' << errors.back();
}

template <class Solver>
void run(Scenario scenario, int seconds, float amplitude, Vec bias) {
    std::vector<MotionSample> samples;
    std::vector<Mat> truth;
    samples.reserve(seconds * hz + 1);
    truth.reserve(seconds * hz + 1);
    const float w = scenario.yaw_frequency;
    for (int i = 0; i <= seconds * hz; ++i) {
        const double time = double(i) / hz;
        const float t = float(time);
        // Analytic body rates for the Ry Rx Rz trajectory in tests/orientation.cpp.
        const float yaw = 1.65f * std::sin(w * t), pitch = amplitude * std::sin(.7f * t);
        const float roll = amplitude * std::sin(.4f * t);
        const Mat attitude = ry(yaw) * rx(pitch) * rz(roll);
        const Vec dy{0, 1.65f * w * std::cos(w * t), 0};
        const Vec dp{amplitude * .7f * std::cos(.7f * t), 0, 0};
        const Vec dr{0, 0, amplitude * .4f * std::cos(.4f * t)};
        const Vec rate = rz(-roll) * (rx(-pitch) * dy + dp) + dr;
        const auto world_to_body = attitude.inv();
        const Vec force = world_to_body * up + acceleration(scenario.force, t, world_to_body);
        samples.push_back({time, rate + bias, force});
        truth.push_back(attitude);
    }

    const Solver track(samples, 0);
    std::vector<float> horizon, forward;
    horizon.reserve(samples.size());
    forward.reserve(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto actual = track.camera_to_world(samples[i].seconds);
        // Horizon measures residual tilt after removing the true pose.
        horizon.push_back(angle(actual * (truth[i].inv() * up), up));
        forward.push_back(angle(actual.c, truth[i].c));
    }
    std::cout << scenario.name << ',' << seconds << ',' << amplitude << ',' << w << ','
              << bias.x << ',' << bias.y << ',' << bias.z;
    report(horizon);
    report(forward);
    std::cout << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    const bool reference = argc == 2 && std::string_view(argv[1]) == "--reframe";
    if (argc != 1 && !reference)
        throw std::invalid_argument("usage: imu_stress [--reframe]");
    const auto evaluate = reference ? run<ReferenceOrientation> : run<OrientationTrack>;
    std::cout << "scenario,duration_s,amplitude_rad,yaw_frequency_rad_s,"
                 "bias_x_rad_s,bias_y_rad_s,bias_z_rad_s,"
                 "horizon_p95_deg,horizon_max_deg,forward_p95_deg,forward_max_deg\n";
    for (const auto& scenario : scenarios)
        for (int seconds : {76, 180, 300})
            for (float amplitude : {.2f, .65f})
                for (Vec bias : {Vec{.004f, -.004f, .004f}, Vec{-.004f, .004f, -.004f}, Vec{}})
                    evaluate(scenario, seconds, amplitude, bias);
    return std::cout.flush() ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
