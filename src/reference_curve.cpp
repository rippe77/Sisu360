// Port of reframe360 shot_model.blood and camera_path.blood
// (joshp123, MIT, rippe77 fork 9695556). See THIRD_PARTY_NOTICES.md.
#include "reference_curve.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sisu360::reference {
namespace {
double checked(double value, bool source_time = false) {
    if (!std::isfinite(value))
        throw std::invalid_argument("non-finite shot curve");
    if (source_time && value < 0)
        throw std::invalid_argument("negative source time");
    return value;
}

double unwrap(double previous, double from, double to) {
    // Test the written pair, even when earlier turns shifted the running angle.
    const double step = checked(to - from);
    const double turns = std::abs(from) > 180 || std::abs(to) > 180 ? 0 : std::round(step / 360);
    return checked(previous + step - turns * 360);
}

double limited(double speed, double slope) {
    if (speed * slope <= 0)
        return 0;
    const double limit = checked(2 * std::abs(slope));
    return std::clamp(speed, -limit, limit);
}

struct Speeds {
    double arriving, leaving;
};

Speeds tangents(std::span<const ShotKey> keys, std::span<const double> slopes, std::size_t i,
                Channel kind) {
    const bool first = i == 0, last = i == slopes.size();
    const double left = slopes[first ? 0 : i - 1], right = slopes[last ? i - 1 : i];
    const bool linear_in = !first && keys[i - 1].ease == "linear";
    const bool linear_out = !last && keys[i].ease == "linear";
    if (kind == Channel::time) {
        // Keep the slower segment at its own rate and ease within the faster one.
        const double meeting = std::min(left, right);
        return {linear_in ? left : meeting, linear_out ? right : meeting};
    }
    double speed = 0;
    if (linear_in) {
        speed = left;
    } else if (linear_out) {
        speed = right;
    } else if (!first && !last && left * right > 0) {
        const double before = keys[i].frame - keys[i - 1].frame;
        const double after = keys[i + 1].frame - keys[i].frame;
        const double divisor = checked((2 * after + before) / left + (after + 2 * before) / right);
        const double mean = checked(3 * (before + after) / divisor);
        speed = limited(limited(mean, left), right);
    }
    return {linear_in || first ? speed : limited(speed, left), linear_out ? right
                                                               : last     ? speed
                                                                          : limited(speed, right)};
}
} // namespace

Curve::Curve(std::span<const ShotKey> keys, double fallback, Channel kind)
    : source_time_(kind == Channel::time) {
    if (kind != Channel::scalar && kind != Channel::angle && kind != Channel::time)
        throw std::invalid_argument("invalid shot channel");
    checked(fallback, source_time_);
    if (keys.empty()) {
        knots_.push_back({0, fallback});
        return;
    }
    knots_.reserve(keys.size());
    std::vector<double> slopes;
    slopes.reserve(keys.size() - 1);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const auto& key = keys[i];
        const double frame = checked(key.frame);
        double value = checked(key.value, source_time_);
        if (key.ease != "smooth" && key.ease != "linear")
            throw std::invalid_argument("invalid shot easing");
        if (i > 0) {
            const auto& previous = knots_.back();
            if (frame <= previous.frame)
                throw std::invalid_argument("shot keyframes must strictly increase");
            if (source_time_ && value < previous.value - 1e-9)
                throw std::invalid_argument("source time runs backwards");
            if (kind == Channel::angle)
                value = unwrap(previous.value, keys[i - 1].value, value);
            const double span = checked(frame - previous.frame);
            slopes.push_back(checked((value - previous.value) / span));
        }
        knots_.push_back({frame, value});
    }
    if (slopes.empty())
        return;

    // Store glide's coefficients in the starting knot of each interval.
    double outgoing = tangents(keys, slopes, 0, kind).leaving;
    for (std::size_t i = 1; i < knots_.size(); ++i) {
        auto& start = knots_[i - 1];
        const auto& end = knots_[i];
        const auto speed = tangents(keys, slopes, i, kind);
        const double span = end.frame - start.frame;
        start.linear = checked(outgoing * span);
        const double rise = end.value - start.value - start.linear;
        const double gain = speed.arriving * span - start.linear;
        start.cubic = checked(10 * rise - 4 * gain);
        start.quartic = checked(7 * gain - 15 * rise);
        start.quintic = checked(6 * rise - 3 * gain);
        outgoing = speed.leaving;
    }
}

double Curve::at(double frame) const {
    checked(frame);
    if (knots_.empty())
        throw std::invalid_argument("empty shot curve");
    if (frame <= knots_.front().frame)
        return knots_.front().value;
    if (frame >= knots_.back().frame)
        return knots_.back().value;
    const auto end = std::ranges::upper_bound(knots_, frame, {}, &Knot::frame);
    const auto& start = *(end - 1);
    const double t = std::clamp((frame - start.frame) / (end->frame - start.frame), 0., 1.);
    const double value = start.value + start.linear * t +
                         t * t * t * (start.cubic + t * (start.quartic + t * start.quintic));
    return checked(value, source_time_);
}
} // namespace sisu360::reference
