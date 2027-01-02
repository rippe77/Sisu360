// Independent controls for reframe360 shot.blood and shot_model.blood
// (joshp123, MIT, rippe77 fork 9695556). See THIRD_PARTY_NOTICES.md.
#include "reference_plan.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace sisu360;
using reference::ShotPlan;

void check(bool valid, const char* message) {
    if (!valid)
        throw std::runtime_error(message);
}

template <class F> void reject(F attempt) {
    try {
        attempt();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid shot accepted");
}

Info clock_at(int frames, int seconds = 1) {
    Info info;
    info.start_pts = 13;
    info.num = 1;
    info.den = frames * 3;
    info.motion_step_pts = seconds * 3;
    info.motion_frames = 2400;
    info.fps = double(frames) / seconds;
    return info;
}

ShotSpec still(int duration = 1) {
    ShotSpec spec;
    spec.duration_frames = duration;
    spec.source_time_s = {{0, 0}};
    return spec;
}

ShotSample single(const ShotPlan& plan, int index = 0) {
    auto samples = plan.samples(index);
    check(samples.size() == 1, "expected one sample");
    return samples.front();
}

void clocks() {
    const auto info = clock_at(24);
    auto spec = still(7);
    const auto view = single(ShotPlan(spec, info)).view;
    check(view.width == 1920 && view.height == 1080 && view.bits == 16 &&
              view.projection == "rectilinear" && view.stabilization == "world" &&
              view.interpolation == "reframe" && view.fov == 80,
          "defaults");

    // A sub-frame start and a small clock drift cross a rounding boundary.
    const double start = .4995 / 24;
    spec.source_time_s = {{0, start}, {6, start + .25 + .00008}};
    const ShotPlan locked(spec, info);
    for (int i = 0; i < 7; ++i)
        check(single(locked, i).source_frame == i, "real-time lock");
    spec.width = 16;
    spec.height = 1920;
    const ShotPlan preview(spec, info, {}, {.proxy = {}, .preview = true, .start_frame = 4});
    const auto cropped = single(preview);
    check(preview.frame_count() == 3 && cropped.source_frame == 4, "preview uses full shot lock");
    check(cropped.view.width == 16 && cropped.view.height == 960, "portrait preview minimum");
    spec.virtual_shutter_angle_deg = {{0, 360}};
    check(single(ShotPlan(spec, info), 4).source_frame == 5, "full shutter overrides lock");
    spec.virtual_shutter_angle_deg = {{0, 0}};
    spec.fps_num = 2400005;
    spec.fps_den = 100000;
    check(single(ShotPlan(spec, info), 4).source_frame == 4, "rate within lock tolerance");
    spec.fps_num = 2400025;
    check(single(ShotPlan(spec, info), 4).source_frame == 5, "rate outside lock tolerance");
    spec.fps_num = 0;
    spec.fps_den = 1;
    spec.source_time_s.back().value += .00004;
    check(single(ShotPlan(spec, info), 4).source_frame == 5, "outside real-time tolerance");
    spec.source_time_s = {{0, start}, {3, start + .125 + .0002}, {6, start + .25}};
    check(single(ShotPlan(spec, info), 3).source_frame == 4, "interior timing breaks lock");

    const auto ntsc = clock_at(30000, 1001);
    spec = still(4);
    spec.fps_num = 60000;
    spec.fps_den = 1001;
    spec.source_time_s = {{0, .1 / ntsc.fps}, {4, 2.1 / ntsc.fps}};
    const ShotPlan upsample(spec, ntsc);
    for (int i = 0; i < 4; ++i)
        check(single(upsample, i).source_frame == (i + 1) / 2, "59.94 nearest playback");

    spec = still(3);
    spec.source_time_s = {{0, .5 / 24}};
    spec.fps_num = 1;
    spec.fps_den = std::numeric_limits<int>::max();
    check(single(ShotPlan(spec, info), 2).source_frame == 1, "half-frame tie at low rate");
    spec.fps_num = spec.fps_den;
    spec.fps_den = 1;
    check(single(ShotPlan(spec, info), 2).source_frame == 1, "freeze at high rate");
}

void heading() {
    const auto info = clock_at(30000, 1001);
    auto spec = still(3);
    spec.virtual_shutter_angle_deg = {{0, 0}};
    spec.stabilization = "camera_heading";
    spec.yaw_deg = {{0, 15}};
    const double at = 1120.25 / info.fps;
    spec.source_time_s = {{0, at}};
    const auto adjust = [&](std::int64_t frame, double offset) {
        check(frame == 1120 && offset == at - 1120 / info.fps, "front sensor offset");
        return 2.;
    };
    check(single(ShotPlan(spec, info, adjust), 2).view.yaw == 17, "positive heading correction");
    spec.source_time_s = {{0, 1119.75 / info.fps}};
    const auto negative = [](std::int64_t frame, double offset) {
        check(frame == 1120 && offset < 0, "negative sensor offset");
        return -2.;
    };
    check(single(ShotPlan(spec, info, negative)).view.yaw == 13, "negative heading correction");
    for (const char* hold : {"camera", "world", "fpv"}) {
        spec.stabilization = hold;
        check(single(ShotPlan(spec, info, adjust)).view.yaw == 15, "unexpected heading callback");
    }
}

void shutter() {
    const auto info = clock_at(24);
    auto spec = still(5);
    spec.width = 144;
    spec.height = 80;
    spec.horizontal_fov_deg = {{0, 90}};
    spec.yaw_deg = {{0, 0, "linear"}, {4, 120}};
    const ShotPlan pan(spec, info);
    // Focal length 72 px, 15 degrees of travel across a half-frame shutter.
    const auto samples = pan.samples(2);
    check(samples.size() == 8 && samples.front().view.yaw == 53.4375 &&
              samples.back().view.yaw == 66.5625,
          "180 degree shutter");
    const auto start = pan.samples(0), end = pan.samples(4);
    check(start.size() == 4 && start[1].view.yaw == 0 && start[3].view.yaw == 5.625 &&
              end.size() == 4 && end[2].view.yaw == 120,
          "clipped endpoint views");
    spec.virtual_shutter_angle_deg = {{0, 360}};
    check(ShotPlan(spec, info).samples(2).size() == 16, "360 degree shutter");
    spec.virtual_shutter_angle_deg = {{0, 0}};
    check(single(ShotPlan(spec, info), 2).view.yaw == 60, "sharp shutter");
    spec.virtual_shutter_angle_deg.clear();
    spec.roll_deg.swap(spec.yaw_deg);
    check(ShotPlan(spec, info).samples(2).size() == 6, "corner motion with fixed centre");
    spec.width = 7680;
    check(ShotPlan(spec, info).samples(2).size() == 64, "adaptive sample cap");

    spec = still(5);
    spec.source_time_s = {{0, 0}, {4, 17.5 / 24}};
    spec.virtual_shutter_angle_deg = {{0, 360}};
    const auto fast = ShotPlan(spec, info).samples(2);
    check(fast.size() == 4, "fast playback");
    for (std::size_t i = 0; i < fast.size(); ++i)
        check(fast[i].source_frame == 7 + std::int64_t(i), "ordered source exposures");

    // Heading compensation follows the actual subview source, not the nominal
    // output centre. A tiny correction keeps source travel in control of count.
    spec.stabilization = "camera_heading";
    const auto offset = [](std::int64_t k, double dt) { return .001 * double(k) + dt; };
    const auto adjusted = ShotPlan(spec, info, offset).samples(2);
    check(adjusted.size() == fast.size(), "heading sample count");
    for (std::size_t i = 0; i < adjusted.size(); ++i) {
        const auto k = fast[i].source_frame;
        const double f = 1.5 + (double(i) + .5) / 4;
        const double expected = offset(k, f * 4.375 / 24 - double(k) / 24);
        check(std::abs(adjusted[i].view.yaw - expected) < 1e-13, "subview sensor offset");
    }

    // Source travel is measured on the full shutter even when every view
    // clamps to frame zero. Preserve repeated samples and their weights.
    spec = still();
    spec.source_time_s = {{-1, 0}, {1, 8.25 / 24}};
    spec.virtual_shutter_angle_deg = {{0, 360}};
    const auto clipped = ShotPlan(spec, info).samples(0);
    check(clipped.size() == 4, "unclipped source travel");
    for (const auto& sample : clipped)
        check(sample.source_frame == 4, "clipped sample time");
}

void fork_decisions() {
    struct Shutter {
        double start, step, turn, shutter;
        int width, index;
        std::vector<std::int64_t> sources;
    };
    const Shutter cases[] = {
#include "reference/shot_vectors.inc"
    };
    const auto info = clock_at(24);
    for (const auto& test : cases) {
        auto spec = still(5);
        spec.stabilization = "camera";
        spec.width = test.width;
        spec.height = 80;
        spec.source_time_s = {{0, test.start / 24, "linear"}, {4, (test.start + 4 * test.step) / 24}};
        spec.yaw_deg = {{0, 0, "linear"}, {4, test.turn}};
        spec.horizontal_fov_deg = {{0, 90}};
        spec.virtual_shutter_angle_deg = {{0, test.shutter}};
        const auto samples = ShotPlan(spec, info).samples(test.index);
        check(samples.size() == test.sources.size(), "fork shutter sample count");
        for (std::size_t i = 0; i < samples.size(); ++i)
            check(samples[i].source_frame == test.sources[i], "fork shutter source order");
    }

    struct Reduction {
        int side, width;
        double fov;
        int decoded;
    };
    constexpr Reduction reductions[] = {
#include "reference/lens_size_vectors.inc"
    };
    for (const auto& test : reductions) {
        View view;
        view.width = test.width;
        view.height = 80;
        view.fov = test.fov;
        check(test.side / reframe_divisor(test.side, {&view, 1}) == test.decoded,
              "fork lens size");
    }
}

void boundaries() {
    auto info = clock_at(24);
    info.motion_frames = 2;
    auto spec = still(2);
    const double edge = 1. / 24 + (.5 / 24 + 1e-6);
    spec.source_time_s = {{0, 0}, {1, edge}};
    check(single(ShotPlan(spec, info), 1).source_frame == 1, "last frame clamp");
    spec.source_time_s[1].value = std::nextafter(edge, 1.);
    reject([&] { ShotPlan(spec, info); });
    const auto plan = ShotPlan(still(), info);
    reject([&] { plan.samples(-1); });
    reject([&] { plan.samples(1); });

    const auto bad = [&](auto change) {
        auto s = still();
        auto i = info;
        change(s, i);
        reject([&] { ShotPlan(s, i); });
    };
    bad([](auto& s, auto&) { s.duration_frames = 0; });
    bad([](auto& s, auto&) { s.source_time_s.clear(); });
    bad([](auto& s, auto&) { s.fps_num = -1; });
    bad([](auto& s, auto&) { s.fps_den = 0; });
    bad([](auto& s, auto&) { s.fps_den = 2; });
    bad([](auto& s, auto&) { s.width = 31; });
    bad([](auto& s, auto&) { s.height = 7682; });
    bad([](auto& s, auto&) { s.bits = 9; });
    bad([](auto& s, auto&) { s.projection = "unknown"; });
    bad([](auto& s, auto&) { s.stabilization = "unknown"; });
    bad([](auto& s, auto&) { s.stabilization = "camera_heading"; });
    bad([](auto& s, auto&) { s.horizontal_fov_deg = {{0, 50}, {10, 146}}; });
    bad([](auto& s, auto&) { s.virtual_shutter_angle_deg = {{0, -1}}; });
    bad([](auto& s, auto&) { s.virtual_shutter_angle_deg = {{0, 361}}; });
    bad([](auto&, auto& i) { i.motion_frames = 0; });
    bad([](auto&, auto& i) { i.motion_step_pts = 0; });
    bad([](auto&, auto& i) { i.num = -1; });
    bad([](auto&, auto& i) { i.motion_frames = std::numeric_limits<std::int64_t>::max(); });
    bad([](auto&, auto& i) { i.fps = std::numeric_limits<double>::quiet_NaN(); });
    bad([](auto&, auto& i) { i.fps = 23; });
    bad([](auto&, auto& i) { i.start_pts = std::numeric_limits<std::int64_t>::max(); });

    spec = still();
    spec.stabilization = "camera_heading";
    const auto invalid = [](std::int64_t, double) {
        return std::numeric_limits<double>::infinity();
    };
    reject([&] { ShotPlan(spec, info, invalid).samples(0); });
    spec.heading_smoothing_s = 0;
    reject([&] { ShotPlan(spec, info, invalid); });
}
} // namespace

int main() try {
    clocks();
    heading();
    shutter();
    fork_decisions();
    boundaries();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
