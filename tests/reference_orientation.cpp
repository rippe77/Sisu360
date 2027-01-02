// Includes cases adapted from reframe360 orientation_tests.blood and max_tests.blood
// (joshp123, MIT, rippe77 fork 9695556). See THIRD_PARTY_NOTICES.md.
#include "reference_orientation.hpp"
#include "project.cuh"
#include "ray_fixture.hpp"
#include "reference_trig.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace sisu360;
constexpr double degree = std::numbers::pi / 180;
constexpr Vec up{0, -1, 0};

double angle(Vec a, Vec b) {
    const auto c = a.cross(b);
    return std::atan2(std::sqrt(c.dot(c)), a.dot(b)) / degree;
}

void within(double error, double maximum, const char* message) {
    if (!(std::abs(error) <= maximum)) {
        std::cerr << message << " (degrees): " << error << " exceeds " << maximum << '\n';
        throw std::runtime_error(message);
    }
}

template <class F> void reject(F attempt) {
    try {
        attempt();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid reference motion accepted");
}

// The fork's short-arc normalized linear mix differs from spherical interpolation.
// Select an angular speed and sensor cadence that distinguish them within a frame.
void shutter_rows() {
    constexpr double dt = .04, speed = 12, first = .027;
    std::vector<MotionSample> samples;
    for (int i = 0; i <= 8; ++i)
        samples.push_back({i * dt, {0, speed, 0}, up});
    const ReferenceOrientation track(samples, first);
    auto yaw = [](double t) {
        const double i = std::floor(t / dt);
        const double u = t / dt - i, half = .5 * speed * dt;
        return i * speed * dt + 2 * std::atan2(u * std::sin(half), 1 - u + u * std::cos(half));
    };
    for (double center : {first, first + .0007, .109, .21})
        for (int row = 0; row <= 16; ++row) {
            const double time = center + .002 * (row - 8);
            const auto pose = track.pose_at(center, row / 16., .032);
            const auto expected = ry(float(yaw(first) - yaw(time)));
            within(angle(pose.c, expected.c), .00003, "rolling shutter");
            within(angle(pose.a, expected.a), .00003, "camera basis");
        }
    // OrientationTrack.at keeps the outermost pose outside the sample range.
    within(angle(track.camera_to_world(-1).c, track.camera_to_world(0).c), .00001, "pre-roll");
    within(angle(track.camera_to_world(1).c, track.camera_to_world(.32).c), .00001, "post-roll");
}

void gyro_rounding() {
    constexpr double interval = 1. / 32;
    constexpr double half_turn = 120 * .000731;
    constexpr Vec64 rate{0, 2 * half_turn / interval, 0};
    const ReferenceMotionSample samples[] = {{0, rate, {0, -1, 0}}, {interval, rate, {0, -1, 0}}};
    const auto pose = ReferenceOrientation(samples, 0).frame_pose64(1, Hold::world);
    // The pinned trig result integrates to this forward component. The MSVC
    // standard trig result lands one double-precision step away.
    if (pose.c.x != -0x1.6575f6343bd2cp-3)
        throw std::runtime_error("reference gyro integration rounding");
}

void gyro_prior() {
    // At rest gravity cannot observe yaw. Two full stationary seconds contribute
    // two independent direct readings to the zero-centered prior. The fork treats
    // even a genuine constant yaw rate this way. This pins a known limitation.
    std::vector<MotionSample> samples;
    for (int i = 0; i < 400; ++i)
        samples.push_back({i * .005, {0, .5f, 0}, up});
    const double residual = .5 / (1 + 2 * std::pow(.007 / .0009, 2));
    const auto actual = ReferenceOrientation(samples, 0).camera_to_world(1.75);
    within(angle(actual.c, ry(float(1.75 * residual)).c), .00001, "motionless rate prior");

    // A spread over 0.0026 rad/s in each second must suppress both direct readings.
    for (auto& sample : samples)
        if (std::fmod(sample.seconds, 1.) < .2)
            sample.gyro.y += .003f;
    double yaw = 0;
    for (size_t i = 1; i < samples.size(); ++i)
        yaw += .0025 * (double(samples[i - 1].gyro.y) + samples[i].gyro.y);
    const auto swept = ReferenceOrientation(samples, 0).camera_to_world(samples.back().seconds);
    within(angle(swept.c, ry(float(yaw)).c), .00001, "turn misidentified as stationary");
}

void x4_follow() {
    // A ramp in body rate integrates to quadratic yaw. Follow the unwrapped
    // curve through three turns and include both clamped ends of the kernel.
    std::vector<MotionSample> samples;
    for (int i = 0; i <= 2000; ++i)
        samples.push_back({i * .005, {0, float(.002 * i), 0}, up});
    const ReferenceOrientation track(samples, .47);
    auto smoothed = [](int i) {
        double sum = 0, weight = 0;
        for (int j = -36; j <= 36; ++j) {
            const double t = std::min(10., (.5 + std::clamp(i + j, 0, 100)) * .1);
            const double w = std::exp(-.5 * j * j / 144.);
            sum += w * .2 * t * t;
            weight += w;
        }
        return sum / weight;
    };
    for (double t : {0., .1, 3.8, 5.02, 9.95, 10.}) {
        const double pos = std::max(t * 10 - .5, 0.);
        const int i = int(pos);
        const double held = std::lerp(smoothed(i), smoothed(i + 1), pos - i);
        const auto output = track.camera_to_world(t, Hold::camera_heading);
        within(angle(output.c, ry(float(.2 * t * t - held)).c), .00005, "X4 heading smoothing");
    }
}

void handheld() {
    // Match the fork's handheld_minute. Carry the vectors by Rodrigues'
    // formula independently of the solver's quaternion integration.
    Vec force = rx(-.6f) * up;
    Vec landmark = rx(-.6f) * Vec{.6f, -.2f, .77f}.unit();
    Vec first{};
    std::vector<MotionSample> samples;
    for (int i = 0; i < 12000; ++i) {
        const double t = i * .005;
        const Vec rate{float(.5 * std::sin(.9 * t)), float(.4 * std::cos(.6 * t)),
                       float(.45 * std::sin(.7 * t + 1))};
        const Vec axis = rate.unit();
        const double step = -.005 * std::sqrt(rate.dot(rate));
        auto carry = [&](Vec v) {
            const Vec c = axis.cross(v);
            return v + (c * float(std::sin(step)) + axis.cross(c) * float(1 - std::cos(step)));
        };
        force = carry(force);
        landmark = carry(landmark);
        if (!i)
            first = landmark;
        samples.push_back({t, rate, force});
    }
    const ReferenceOrientation clean(samples, 0);
    for (size_t i : {0u, 3000u, 7500u, 11999u})
        within(angle(clean.camera_to_world(samples[i].seconds) * samples[i].accel, up), .5,
               "reference minute horizon");
    for (auto& sample : samples)
        sample.gyro = sample.gyro + Vec{.24f, -.28f, .27f} * float(degree);
    const ReferenceOrientation biased(samples, 0);
    const auto start = biased.camera_to_world(0) * first;
    const auto end = biased.camera_to_world(samples.back().seconds) * landmark;
    within(angle(start, end), 5, "reference minute landmark");
}

void known_drift() {
    // Differentiate the three rotations analytically. Neither the generated
    // poses nor the accelerometer depend on the solver's integration.
    std::vector<MotionSample> samples;
    std::vector<Mat> truth;
    for (int i = 0; i < 12000; ++i) {
        const float t = float(.005 * i);
        const float yaw = .8f * std::sin(.4f * t), pitch = .7f * std::sin(.9f * t);
        const float roll = .5f * std::sin(.8f * t);
        const Mat attitude = ry(yaw) * rx(pitch) * rz(roll);
        truth.push_back(attitude);
        const Vec dy{0, .32f * std::cos(.4f * t), 0};
        const Vec dp{.63f * std::cos(.9f * t), 0, 0};
        const Vec dr{0, 0, .4f * std::cos(.8f * t)};
        const auto gyro = rz(-roll) * (rx(-pitch) * dy + dp) + dr;
        samples.push_back({i * .005, gyro + Vec{.004f, -.004f, .004f}, attitude.inv() * up});
    }
    const ReferenceOrientation track(samples, 0);
    for (size_t i = 0; i < samples.size(); i += 50) {
        const auto pose = track.camera_to_world(samples[i].seconds);
        within(angle(pose * (truth[i].inv() * up), up), .5, "biased gyro tilt");
    }
    // Negative control. Independent matrix integration and a linear solve
    // predict these forward errors. This is a fidelity check, not a quality
    // pass: the reference fails to recover the full yaw bias on this path.
    const auto drift = [&](size_t i) {
        return angle(track.camera_to_world(samples[i].seconds).c, truth[i].c);
    };
    within(drift(3000) - 1.8835087, .001, "reference drift at 15 s");
    within(drift(7500) - 5.0649398, .001, "reference drift at 37.5 s");
    within(drift(11900) - 9.033379, .001, "reference drift at 59.5 s");
    std::cout << "known reference forward error at 59.5 s (degrees) " << drift(11900) << '\n';
}

void corner() {
    for (bool edge : {false, true}) {
        std::vector<MotionSample> samples;
        for (int i = 0; i < (edge ? 3000 : 6000); ++i) {
            const double t = i * .01;
            const bool turning = edge ? t < 1 : (t >= 25 && t <= 35);
            samples.push_back({t, {}, turning ? Vec{float(std::tan(20 * degree)), -1, 0} : up});
        }
        const ReferenceOrientation track(samples, 0);
        const auto seen = track.camera_to_world(edge ? 0 : 30) * up;
        within(angle(seen, up), edge ? 1.5 : 4.5, "corner tilt");
    }
}

// Simulate an upright world, reporting down in the moving camera body.
ReferenceMaxFrame max_frame(MotionQuaternion camera) {
    return {camera, {}, camera.matrix64() * Vec64{0, 1, 0}};
}

void max_gravity() {
    const double tilt = 20 * degree;
    std::vector<ReferenceMaxFrame> frames(5, max_frame({}));
    frames[3].down = frames[4].down = {-std::sin(tilt), std::cos(tilt), 0};
    const std::vector<Vec64> rates{{}, {}, {}, {0, 1.22, 0}, {0, 1.22, 0}};
    const ReferenceOrientation track(frames, 25, rates);
    // Two buckets at 25 Hz. Gyro rates affect the relative gravity confidence,
    // with an in-bounds Gaussian at the edge and no second integration.
    const double weight = std::exp(-4 - .5 / (150. * 150.));
    const double correction = std::atan2(weight * std::sin(tilt), 1 + weight * std::cos(tilt));
    const auto world = track.frame_pose(0, Hold::world);
    within(angle(world.a, rz(float(correction)).a), .00001, "MAX gyro gravity weight");

    const ReferenceMaxFrame inverted[] = {{{}, {}, {0, -1, 0}}};
    const ReferenceOrientation upside_down(inverted, 25, {});
    within(angle(upside_down.camera_to_world(0) * up, {0, 1, 0}), .00001, "MAX antipode");
}

void max_follow() {
    constexpr double dt = 1. / 30;
    std::vector<ReferenceMaxFrame> frames;
    // Alternating quaternion signs, wrap, and a vertical start. At the pole the
    // camera's right axis still defines a heading. The ten-second interval
    // gives the default 1.2 s Gaussian full support in the middle.
    for (int i = 0; i <= 300; ++i) {
        const double t = i * dt;
        const double pitch = (90 + 10 * std::sin(t * std::numbers::pi / 5)) * degree;
        const double half = (170 + 30 * t) * degree * .5;
        const double a = std::cos(half), b = std::sin(half);
        const double sign = i % 2 ? -1 : 1;
        const double c = sign * std::cos(.5 * pitch), d = sign * std::sin(.5 * pitch);
        frames.push_back(max_frame({a * c, -a * d, -b * c, b * d}));
    }
    const ReferenceOrientation track(frames, 30, {});
    if (track.size() != frames.size())
        throw std::runtime_error("MAX frame count");
    for (int i = 0; i <= 300; ++i) {
        const double time = i * dt;
        const Mat world = track.frame_pose(i, Hold::world).inv();
        within(angle(world.a, ry(float(30 * time * degree)).a), .00004, "MAX world heading");
        if (i >= 120 && i <= 180) {
            const auto follow = track.camera_to_world(time, Hold::camera_heading);
            within(angle(follow.a, {1, 0, 0}), .001, "MAX vertical heading");
        }
    }
}

void fpv() {
    std::vector<MotionSample> samples;
    std::vector<ReferenceMaxFrame> observations;
    const double frequency = 12 * std::numbers::pi, amplitude = 6 * degree;
    for (int i = 0; i <= 800; ++i) {
        const double t = i / 200.;
        const float rate = float(amplitude * frequency * std::cos(frequency * t));
        samples.push_back({t, {0, 0, rate}, {3, -1, 0}});
        if (i % 8 == 0) {
            const double roll = 25 * degree + amplitude * std::sin(frequency * t);
            const double sign = i % 16 ? -1 : 1;
            observations.push_back(max_frame({sign * std::cos(.5 * roll), 0, 0,
                                              -sign * std::sin(.5 * roll)}));
        }
    }
    const ReferenceOrientation x4(samples, .01), frames(observations, 25, {});
    for (int i = 25; i <= 75; ++i) {
        const double t = i * .04;
        const float roll = float(25 * degree + amplitude * std::sin(frequency * t));
        for (const auto* track : {&frames, &x4}) {
            const auto held = track->camera_to_world(t, Hold::fpv) * (rz(-roll) * up);
            within(angle(held, rz(float(-25 * degree)) * up), .1, "FPV bank");
        }
    }
}

struct PoseVector {
    int variant, hold;
    double center, row;
    Mat64 pose;
    double heading;
};

constexpr PoseVector pose_vectors[] = {
#include "reference/orientation_vectors.inc"
};
static_assert(std::size(pose_vectors) == 180);

void fork_vectors() {
    constexpr Hold holds[] = {Hold::world, Hold::camera_heading, Hold::fpv};
    constexpr double readout = .016;
    for (int variant = 0; variant < 2; ++variant) {
        std::vector<ReferenceMotionSample> samples;
        samples.reserve(4001);
        for (int i = 0; i <= 4000; ++i) {
            const bool moving = i >= 400;
            const Vec64 rate = moving ? Vec64{(i % 251 - 125) / 400., (i % 371 - 185) / 500.,
                                              (i % 193 - 96) / 370.}
                                      : Vec64{};
            const double tilt = moving ? (i % 503 - 251) / 1800. : 0.;
            const double pulse = moving && variant == 1 ? (i % 59 - 29) / 110. : 0.;
            samples.push_back({i / 200., rate + Vec64{.003, -.004, .002},
                               {tilt + pulse, -1., tilt * .6 - pulse * .4}});
        }
        const ReferenceOrientation track(samples, .037);
        for (const auto& test : pose_vectors) {
            if (test.variant != variant)
                continue;
            const auto pose = track.pose_at64(test.center, test.row, readout, holds[test.hold]);
            constexpr double tolerance = 1e-10;
            const auto check_basis = [&](Vec64 actual, Vec64 expected) {
                const auto error = actual - expected;
                if (!(error.dot(error) <= tolerance * tolerance)) {
                    std::cerr << "variant " << variant << ", hold " << test.hold << ", center "
                              << test.center << ", row " << test.row
                              << ", basis error " << std::sqrt(error.dot(error)) << '\n';
                    throw std::runtime_error("fork pose vector differs");
                }
            };
            check_basis(pose.a, test.pose.a);
            check_basis(pose.b, test.pose.b);
            check_basis(pose.c, test.pose.c);
            if (holds[test.hold] == Hold::camera_heading) {
                const double time = test.center + (test.row - .5) * readout;
                within((track.held_heading(time) - test.heading) / degree,
                       tolerance / degree, "fork held heading");
            }
        }
    }
}

void camera_angles() {
    using namespace sisu360::reference;
    // Pinned double precision values trigger different face and grid choices
    // in the MAX chart. Also exercise the full domain used for camera rays.
    const double focal = 197.13372138218176;
    if (camera_sincos(1.1219642322172476).cos != .43391360064979556 ||
        2 * camera_atan2(-178.5, 2 * focal) != -.8502576461365694)
        throw std::runtime_error("reference projection rounding");
    for (int i = -1024; i <= 1024; ++i) {
        const double a = i * (pi64 / 128);
        const auto wave = camera_sincos(a);
        if (!(std::abs(wave.sin - std::sin(a)) < 5.e-16 &&
              std::abs(wave.cos - std::cos(a)) < 5.e-16 &&
              std::abs(camera_atan2(a, 2) - std::atan2(a, 2)) < 5.e-16))
            throw std::runtime_error("camera angle outside numerical tolerance");
    }
    if (!std::signbit(camera_atan2(-0., 1)) || !std::signbit(camera_sincos(-0.).sin))
        throw std::runtime_error("lost signed zero");
    reject([] { reference_aim(std::numeric_limits<double>::max(), 0, 0); });
}

using test::mix_bits;

void focal_vectors() {
    struct FocalSet {
        int projection;
        uint32_t checksum;
    };
    constexpr FocalSet sets[] = {
#include "reference/focal_vectors.inc"
    };
    constexpr int limits[] = {145, 340, 175, 220};
    for (const auto& c : sets) {
        uint64_t sum = 0;
        for (int i = 0; i <= 1024; ++i) {
            const double fov = 5 + (limits[c.projection] - 5) * i / 1024.;
            const View view{
                3840,     2160, 0,        0, 0, fov, test::projection_names[c.projection],
                "camera", 16,   "reframe"};
            sum = mix_bits(sum, reference::focal(view));
        }
        if (sum != c.checksum)
            throw std::runtime_error(std::string{"reference focal length mismatch for "} +
                                     test::projection_names[c.projection]);
    }
}

void ray_vectors() {
    test::check_rays([](const View& view, int, test::Rays& rays) {
        for (int i = 0; i < test::ray_count; ++i)
            rays[i] = reference::direction(view, test::ray_vertex(i, 43, view.width),
                                           test::ray_vertex(i, 97, view.height));
    });
}

void mount_vectors() {
    struct Mount {
        double x, y, z;
        int rear;
        uint32_t checksum;
    };
    constexpr Mount mounts[] = {
#include "reference/mount_vectors.inc"
    };
    for (const auto& m : mounts) {
        const auto [a, b, c] = reference_mount(m.x, m.y, m.z, m.rear != 0);
        uint64_t sum = 0;
        // The reference stores rows. Mat64 stores columns.
        for (double v : {a.x, b.x, c.x, a.y, b.y, c.y, a.z, b.z, c.z})
            sum = mix_bits(sum, v);
        if (sum != m.checksum)
            throw std::runtime_error("reference lens mounting mismatch");
    }
}

void heading_angles() {
    using sisu360::reference::heading_atan2;
    // Blood 0.0.24 golden angles on both sides of |y| = |x|. These
    // synthetic directions distinguish its rounding from standard atan2.
    struct Bearing {
        double y, x, angle;
    };
    constexpr Bearing bearings[] = {
        {13. / 128, -24. / 128, 0x1.5294ed62d4322p+1},
        {14. / 128, -40. / 128, 0x1.67078c2eef45ep+1},
        {16. / 128, -15. / 128, 0x1.29771d7e77920p+1},
        {16. / 128, -22. / 128, 0x1.41a34fb542c00p+1},
        {20. / 128, -13. / 128, 0x1.12d6846b76642p+1},
        {37. / 128, -13. / 128, 0x1.e89ee49cc8e48p+0},
    };
    for (const auto& test : bearings)
        if (heading_atan2(test.y, test.x) != test.angle ||
            heading_atan2(-test.y, test.x) != -test.angle)
            throw std::runtime_error("reference heading rounding");
    if (heading_atan2(-0., -0.) != -std::numbers::pi ||
        !std::signbit(heading_atan2(-0., 0.)) ||
        heading_atan2(1., -0.) != std::numbers::pi / 2 ||
        heading_atan2(0x1p-600, 0x1p-600) != std::numbers::pi / 4)
        throw std::runtime_error("reference heading on axis or near pole");
}

void max_projection_vectors() {
    struct Vector {
        Vec64 ray;
        int track, offset;
        double u, v;
    };
    constexpr Vector vectors[] = {
#include "reference/max_projection_vectors.inc"
    };
    static_assert(std::size(vectors) == 96);
    for (const auto& test : vectors) {
        const auto point = eac_point(test.ray);
        if (point.track != test.track || point.offset != test.offset ||
            point.u != float(test.u) || point.v != float(test.v)) {
            std::cerr << "MAX ray " << test.ray.x << ", " << test.ray.y << ", " << test.ray.z
                      << " selected track " << point.track << " offset " << point.offset
                      << " at " << point.u << ", " << point.v << '\n';
            throw std::runtime_error("fork MAX projection vector differs");
        }
    }
}

void invalid() {
    MotionSample samples[] = {{0, {}, up}, {.01, {}, up}};
    const ReferenceOrientation track(samples, 0);
    reject([&] { track.pose_at(.005, 1.1, .01); });
    reject([&] { track.pose_at(.005, .5, -.1); });
    reject([&] { track.camera_to_world(std::numeric_limits<double>::quiet_NaN()); });
    reject([&] { ReferenceOrientation(samples, .02); });
    samples[1].seconds = .05;
    reject([&] { ReferenceOrientation(samples, 0); });
    const ReferenceMaxFrame bad[] = {{{0, 0, 0, 0}, {}, {0, 1, 0}}};
    reject([&] { ReferenceOrientation(bad, 25, {}); });
    const ReferenceMaxFrame valid[] = {max_frame({})};
    const Vec64 rates[2]{};
    reject([&] { ReferenceOrientation(valid, 25, rates); });
    reject([&] { ReferenceOrientation(valid, 0, {}); });
}
} // namespace

int main() try {
    shutter_rows();
    gyro_rounding();
    gyro_prior();
    x4_follow();
    handheld();
    known_drift();
    corner();
    max_gravity();
    max_follow();
    fpv();
    fork_vectors();
    camera_angles();
    focal_vectors();
    ray_vectors();
    mount_vectors();
    heading_angles();
    max_projection_vectors();
    invalid();
    std::cout << "synthetic reference motion passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
