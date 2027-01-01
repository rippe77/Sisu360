// Port of reframe360 shot.blood, shot_model.blood, clip.blood and shot_tools.blood
// (joshp123, MIT, rippe77 fork 9695556). See THIRD_PARTY_NOTICES.md.
#include "reference_plan.hpp"
#include "reference_camera.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace sisu360::reference {
namespace {
void require(bool valid, const char* message) {
    if (!valid)
        throw std::invalid_argument(message);
}

struct Rate {
    double frames, seconds;
};

Rate output_rate(const ShotSpec& spec, const Info& info) {
    constexpr auto max_tick = std::numeric_limits<std::int64_t>::max();
    constexpr auto exact = std::int64_t{1} << 53;
    require(info.motion_frames > 0 && info.motion_frames <= exact && info.motion_step_pts > 0 &&
                info.num > 0 && info.den > 0,
            "shot requires a valid motion clock");
    const auto step = info.motion_step_pts;
    const auto last = info.motion_frames - 1;
    require(step <= max_tick / info.num && last <= max_tick / step &&
                info.start_pts <= max_tick - last * step,
            "shot clock overflow");
    const auto ticks = step * info.num;
    const auto common = std::gcd(info.den, ticks);
    const Rate input{double(info.den / common), double(ticks / common)};
    require(ticks / common <= exact && input.frames / input.seconds == info.fps,
            "inconsistent shot frame rate");
    if (spec.fps_num == 0 && spec.fps_den == 1)
        return input;
    require(spec.fps_num > 0 && spec.fps_den > 0, "invalid shot output rate");
    return {double(spec.fps_num), double(spec.fps_den)};
}

int sample_count(const View& first, const View& last, double passed) {
    const auto angle = [&](double x, double y) {
        const auto a = direction(first, x, y), b = direction(last, x, y);
        const auto cross = a.cross(b);
        const double degrees =
            std::atan2(std::sqrt(cross.dot(cross)), a.dot(b)) * 180 / std::numbers::pi;
        require(std::isfinite(degrees), "invalid shot direction");
        return degrees;
    };
    const double w = first.width - 1, h = first.height - 1;
    double furthest = angle(.5 * w, .5 * h);
    for (double y : {0., h})
        for (double x : {0., w})
            furthest = std::max(furthest, angle(x, y));
    const double pixels_per_degree = focal(first) * std::numbers::pi / 180;
    const double count = std::ceil(furthest * pixels_per_degree / 2.5);
    return int(std::clamp(std::max(count, passed), 1., 64.));
}
} // namespace

ShotPlan::ShotPlan(const ShotSpec& spec, const Info& info, Heading heading,
                   const ShotOptions& options)
    : time_(spec.source_time_s, 0, Channel::time), yaw_(spec.yaw_deg, 0, Channel::angle),
      pitch_(spec.pitch_deg, 0), roll_(spec.roll_deg, 0, Channel::angle),
      fov_(spec.horizontal_fov_deg, 80), shutter_(spec.virtual_shutter_angle_deg, 180),
      heading_(std::move(heading)), duration_(spec.duration_frames), start_(options.start_frame),
      fps_(info.fps) {
    const auto rate = output_rate(spec, info);
    require(duration_ > 0 && !spec.source_time_s.empty(), "missing shot duration or source time");
    const int end = options.end_frame.value_or(duration_);
    require(start_ >= 0 && start_ < end && end <= duration_, "invalid shot output range");
    count_ = end - start_;
    for (int side : {spec.width, spec.height})
        require(side >= 16 && side <= 7680 && side % 2 == 0, "invalid shot dimensions");
    require(spec.bits == 8 || spec.bits == 16, "invalid shot bit depth");
    const auto& hold = spec.stabilization;
    require(hold == "camera" || hold == "world" || hold == "fpv" || hold == "camera_heading",
            "invalid shot stabilization");
    require(std::isfinite(spec.heading_smoothing_s) &&
                (hold != "camera_heading" || (heading_ && spec.heading_smoothing_s > 0)),
            "camera_heading requires a heading track and positive smoothing");
    base_.width = spec.width;
    base_.height = spec.height;
    constexpr int preview_max_side = 960;
    const int longest = std::max(spec.width, spec.height);
    if (options.preview && longest > preview_max_side) {
        const auto scale = [longest](int side) {
            return std::max(16, side * preview_max_side / longest / 2 * 2);
        };
        base_.width = scale(spec.width);
        base_.height = scale(spec.height);
    }
    base_.bits = spec.bits;
    base_.projection = spec.projection;
    base_.stabilization = hold;
    base_.interpolation = "reframe";
    base_.fov = 80;
    (void)focal(base_);
    for (const auto& key : spec.horizontal_fov_deg) {
        base_.fov = key.value;
        (void)focal(base_);
    }
    for (const auto& key : spec.virtual_shutter_angle_deg)
        require(key.value >= 0 && key.value <= 360, "invalid virtual shutter angle");

    last_ = info.motion_frames - 1;
    const double start = time_.at(0);
    const double limit = double(last_) / fps_ + (.5 * (1 / fps_) + 1e-6);
    require(start <= limit && time_.at(duration_ - 1) <= limit, "shot outside motion coverage");
    first_ = nearest(start);

    // Check the whole shot, even for a request starting midway through it.
    const auto matches = [&](int i) {
        const double expected = start + i * rate.seconds / rate.frames;
        return std::abs(time_.at(i) - expected) <= 1e-4;
    };
    realtime_ = std::abs(rate.frames / rate.seconds - fps_) <= 1e-4 && matches(duration_ - 1);
    for (int i = 1; realtime_ && i < duration_ - 1; ++i)
        realtime_ = matches(i);
}

std::int64_t ShotPlan::nearest(double seconds) const {
    const double index = std::round(std::max(seconds, 0.) * fps_);
    require(std::isfinite(index), "invalid shot source index");
    return std::int64_t(std::min(index, double(last_)));
}

View ShotPlan::aim(double frame, std::int64_t source) const {
    View view = base_;
    view.yaw = yaw_.at(frame);
    view.pitch = pitch_.at(frame);
    view.roll = roll_.at(frame);
    view.fov = fov_.at(frame);
    (void)focal(view);
    if (view.stabilization == "camera_heading")
        view.yaw += heading_(source, time_.at(frame) - double(source) / fps_);
    for (double degrees : {view.yaw, view.pitch, view.roll})
        require(std::isfinite(degrees * std::numbers::pi), "invalid shot angle");
    return view;
}

std::vector<ShotSample> ShotPlan::samples(int output_index) const {
    require(output_index >= 0 && output_index < count_, "invalid shot output index");
    output_index += start_;
    const auto shown =
        realtime_ ? std::min(first_ + output_index, last_) : nearest(time_.at(output_index));
    const double open = std::clamp(shutter_.at(output_index), 0., 360.) / 360;
    const double begin = output_index - .5 * open, end = output_index + .5 * open;
    // The shutter measures source travel before clamping the view times.
    const double travel = (time_.at(end) - time_.at(begin)) * fps_;
    require(std::isfinite(travel), "invalid shot shutter travel");
    const double passed = std::max(0., std::floor(travel));
    const auto clamp = [&](double f) { return std::clamp(f, 0., double(duration_ - 1)); };
    int count = 1;
    if (open > 1e-6) {
        const auto first = aim(clamp(begin), shown);
        const auto last = aim(clamp(end), shown);
        count = sample_count(first, last, passed);
    }
    std::vector<ShotSample> result;
    result.reserve(std::size_t(count));
    for (int i = 0; i < count; ++i) {
        const double f = clamp(begin + (i + .5) / count * open);
        const auto source = passed >= 1 ? nearest(time_.at(f)) : shown;
        result.push_back({source, aim(f, source)});
    }
    return result;
}
} // namespace sisu360::reference
