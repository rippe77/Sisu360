// Port of reframe360 orientation.blood, max_orientation.blood, geometry.blood and clip.blood
// (joshp123, MIT, rippe77 fork 9695556). See THIRD_PARTY_NOTICES.md.
#include "reference_orientation.hpp"
#include "reference_trig.cuh"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace sisu360 {
namespace {
using Q = MotionQuaternion;
using std::size_t;
constexpr double gravity_step = .1;
constexpr double fpv_step = .02;
constexpr double gravity_smoothing = 15;
constexpr double fpv_smoothing = .25;
constexpr double heading_smoothing = 1.2;
constexpr double gravity_noise = .18;
constexpr double likely_error = .007;
constexpr double motionless_error = .0009;
constexpr double motionless_spread = .0026;

void check(bool valid, const char* message) {
    if (!valid)
        throw std::invalid_argument(message);
}

// Keep double precision and the fork's row order up to the final Mat conversion.
struct DVec {
    double x = 0, y = 0, z = 0;

    DVec operator+(DVec v) const { return {x + v.x, y + v.y, z + v.z}; }
    DVec operator-(DVec v) const { return {x - v.x, y - v.y, z - v.z}; }
    DVec operator*(double k) const { return {x * k, y * k, z * k}; }
    double dot(DVec v) const { return x * v.x + y * v.y + z * v.z; }
    DVec cross(DVec v) const { return {y * v.z - z * v.y, z * v.x - x * v.z, x * v.y - y * v.x}; }
    double length() const { return std::sqrt(dot(*this)); }
    DVec normalized() const { return *this * (1 / std::max(length(), 1.e-12)); }
};

template <class T> DVec widen(Vector3<T> v) {
    return {v.x, v.y, v.z};
}

struct Rows {
    DVec x, y, z;

    Rows operator+(Rows b) const { return {x + b.x, y + b.y, z + b.z}; }
    Rows operator*(double k) const { return {x * k, y * k, z * k}; }
    DVec apply(DVec v) const { return {x.dot(v), y.dot(v), z.dot(v)}; }
    // Keep every reference rotation in this translation unit. Native
    // quaternion conversions may use a different FP contraction policy.
    Mat64 columns() const {
        return {{x.x, y.x, z.x}, {x.y, y.y, z.y}, {x.z, y.z, z.z}};
    }
    DVec solve(DVec b) const {
        const DVec a = y.cross(z), c = z.cross(x), d = x.cross(y);
        const double determinant = x.dot(a);
        check(std::isfinite(determinant) && determinant > 0, "invalid reference gyro fit");
        return (a * b.x + c * b.y + d * b.z) * (1 / determinant);
    }
};

Rows matrix(Q q) {
    const auto [w, x, y, z] = q;
    return {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
            {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
            {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}};
}

double dot(Q a, Q b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

Q normalized(Q q) {
    const double n = std::sqrt(dot(q, q));
    check(n > 0 && std::isfinite(n), "invalid reference quaternion");
    const double k = 1 / n;
    return {q.w * k, q.x * k, q.y * k, q.z * k};
}

Q inverse(Q q) {
    return {q.w, -q.x, -q.y, -q.z};
}

// The control's operator* normalizes every product. Here only normalize
// where the source does, and mix by normalized linear interpolation.
Q after(Q q, Q first) {
    return {q.w * first.w - q.x * first.x - q.y * first.y - q.z * first.z,
            q.w * first.x + q.x * first.w + q.y * first.z - q.z * first.y,
            q.w * first.y - q.x * first.z + q.y * first.w + q.z * first.x,
            q.w * first.z + q.x * first.y - q.y * first.x + q.z * first.w};
}

Q mix(Q a, Q b, double share) {
    const double side = dot(a, b) < 0 ? -share : share;
    const double keep = 1 - share;
    return normalized({a.w * keep + b.w * side, a.x * keep + b.x * side, a.y * keep + b.y * side,
                       a.z * keep + b.z * side});
}

Q rotation_vector(DVec v) {
    const double half = v.length() * .5;
    // Keep the fork's rounding through repeated gyro integration.
    const auto turn = reference::camera_sincos(half);
    const double k = half < 1.e-8 ? .5 : turn.sin / (half * 2);
    return {turn.cos, v.x * k, v.y * k, v.z * k};
}

Q to_up(DVec from) {
    constexpr DVec up{0, -1, 0};
    const auto a = from.normalized();
    const double w = 1 + a.dot(up);
    if (w < 1.e-9) {
        const auto aside = std::abs(a.x) < .9 ? DVec{1, 0, 0} : DVec{0, 1, 0};
        const auto axis = a.cross(aside).normalized();
        return {0, axis.x, axis.y, axis.z};
    }
    const auto c = a.cross(up);
    return normalized({w, c.x, c.y, c.z});
}

Q at(std::span<const double> times, std::span<const Q> rotations, double seconds) {
    const auto next = std::upper_bound(times.begin(), times.end(), seconds);
    if (next == times.begin())
        return rotations.front();
    if (next == times.end())
        return rotations.back();
    const auto i = size_t(next - times.begin() - 1);
    const double share = (seconds - times[i]) / (times[i + 1] - times[i]);
    return mix(rotations[i], rotations[i + 1], share);
}

struct Position {
    size_t before, after;
    double share;
};

Position grid_position(double pos, size_t count) {
    const size_t i = size_t(std::clamp(pos, 0., double(count - 1)));
    return {i, std::min(i + 1, count - 1), std::clamp(pos - double(i), 0., 1.)};
}

// The follow filters hold endpoints. Gravity uses only in-bounds observations.
enum class Edge { hold, truncate };

template <class Value>
std::vector<double> smooth(size_t count, double spread, Edge edge, Value value) {
    using Index = std::ptrdiff_t;
    const auto reach = Index(std::ceil(spread * 3));
    const auto last = Index(count - 1);
    std::vector<double> weights(size_t(reach + 1)), out(count);
    for (Index i = 0; i <= reach; ++i) {
        const double t = double(i) / spread;
        weights[size_t(i)] = std::exp(-.5 * t * t);
    }
    for (Index i = 0; i <= last; ++i) {
        const Index lo = edge == Edge::hold ? i - reach : std::max(Index(0), i - reach);
        const Index hi = edge == Edge::hold ? i + reach : std::min(last, i + reach);
        double total = 0, weight = 0;
        for (Index j = lo; j <= hi; ++j) {
            const double w = weights[size_t(std::abs(i - j))];
            total += w * value(size_t(std::clamp(j, Index(0), last)));
            weight += w;
        }
        out[size_t(i)] = total / weight;
    }
    return out;
}

template <class Sample>
void integrate(std::span<const Sample> samples, DVec bias, std::span<Q> rotations) {
    rotations[0] = Q{};
    for (size_t i = 1; i < samples.size(); ++i) {
        const auto& a = samples[i - 1];
        const auto& b = samples[i];
        const auto rate = (widen(b.gyro) + widen(a.gyro)) * .5 - bias;
        const auto turn = rotation_vector(rate * (b.seconds - a.seconds));
        rotations[i] = normalized(after(rotations[i - 1], turn));
    }
}

struct Step {
    DVec force, rate;
    Rows reach;
    double trust = 0;
};

// Accumulate the reach of a constant gyro error from the start, without
// restarting the fit at block boundaries. MAX already supplies carried force.
template <class Observation>
std::vector<Step> slow_steps(std::span<const double> times, std::span<const Q> rotations,
                             Observation observation) {
    std::vector<Step> steps;
    Rows reach{};
    size_t i = 0;
    while (i < times.size()) {
        const double end = times[0] + double(steps.size() + 1) * gravity_step;
        Step total{};
        const auto begin = i;
        while (i < times.size() && times[i] < end) {
            const auto axes = matrix(rotations[i]);
            if (i)
                reach = reach + axes * (times[i] - times[i - 1]);
            const auto [force, rate] = observation(i, axes);
            total.force = total.force + force;
            total.rate = total.rate + rate;
            total.reach = total.reach + reach;
            ++i;
        }
        const double share = 1 / double(std::max(size_t(1), i - begin));
        Step step{total.force * share, total.rate * share, total.reach * share};
        const double off = (step.force.length() - 1) / .08;
        const double turn = step.rate.length() / .61;
        step.trust = std::exp(-off * off - turn * turn);
        steps.push_back(step);
    }
    return steps;
}

DVec gyro_error_left(std::span<const Step> steps, DVec assumed) {
    DVec mean_force{};
    Rows mean_reach{};
    double total = 0;
    for (const auto& step : steps) {
        total += step.trust;
        mean_force = mean_force + step.force * step.trust;
        mean_reach = mean_reach + step.reach * step.trust;
    }
    const double inv = 1 / std::max(total, 1.e-9);
    mean_force = mean_force * inv;
    mean_reach = mean_reach * inv;
    const auto up = mean_force.normalized();
    constexpr double prior = 1 / (likely_error * likely_error);
    const Rows identity = matrix(Q{});
    Rows evidence = identity * prior;
    DVec pull = assumed * -prior;
    for (const auto& step : steps) {
        const double weight = step.trust / (gravity_noise * gravity_noise);
        const auto reach = step.reach + mean_reach * -1;
        const auto wander = step.force - mean_force;
        const auto add = [&](DVec tilt, double seen) {
            const Rows outer{tilt * tilt.x, tilt * tilt.y, tilt * tilt.z};
            evidence = evidence + outer * weight;
            pull = pull + tilt * (weight * seen);
        };
        add(reach.y * up.z - reach.z * up.y, wander.x);
        add(reach.z * up.x - reach.x * up.z, wander.y);
        add(reach.x * up.y - reach.y * up.x, wander.z);
    }

    // The reference checks only the spread of a full second of rates.
    // This can mistake a steady pan for gyro offset.
    constexpr double direct = 1 / (motionless_error * motionless_error);
    for (size_t i = 0; i + 10 <= steps.size(); i += 10) {
        DVec lo = steps[i].rate, hi = lo, sum{};
        for (const auto& step : steps.subspan(i, 10)) {
            const auto r = step.rate;
            lo = {std::min(lo.x, r.x), std::min(lo.y, r.y), std::min(lo.z, r.z)};
            hi = {std::max(hi.x, r.x), std::max(hi.y, r.y), std::max(hi.z, r.z)};
            sum = sum + r;
        }
        const auto range = hi - lo;
        if (std::max({range.x, range.y, range.z}) <= motionless_spread) {
            evidence = evidence + identity * direct;
            pull = pull + (sum * .1 - assumed) * direct;
        }
    }
    return evidence.solve(pull);
}

void level(std::span<Q> rotations, std::span<const double> times, std::vector<Step> steps) {
    double total = 0;
    for (const auto& step : steps)
        total += step.trust;
    if (total < 1)
        for (auto& step : steps)
            step.trust += .001;
    const auto component = [&](double DVec::* axis) {
        return smooth(steps.size(), gravity_smoothing / gravity_step, Edge::truncate,
                      [&](size_t i) { return (steps[i].force.*axis) * steps[i].trust; });
    };
    const auto x = component(&DVec::x), y = component(&DVec::y), z = component(&DVec::z);
    std::vector<Q> lean(steps.size());
    for (size_t i = 0; i < lean.size(); ++i)
        lean[i] = to_up({x[i], y[i], z[i]});
    for (size_t i = 0; i < rotations.size(); ++i) {
        const auto [a, b, t] =
            grid_position((times[i] - times[0]) / gravity_step - .5, lean.size());
        rotations[i] = after(mix(lean[a], lean[b], t), rotations[i]);
    }
}

// Smooth on a uniform grid before returning to the native clock. Neither
// gravity nor the X4 bias estimate is part of the FPV residual.
std::vector<Q> fpv_residual(std::span<const double> times, std::span<const Q> rotations) {
    if (rotations.size() == 1)
        return {rotations.front()};
    const double origin = times.front();
    const auto count = size_t((times.back() - origin) / fpv_step) + 1;
    std::vector<Q> grid(count);
    for (size_t i = 0; i < count; ++i) {
        const auto q = at(times, rotations, origin + double(i) * fpv_step);
        grid[i] = i && dot(grid[i - 1], q) < 0 ? Q{-q.w, -q.x, -q.y, -q.z} : q;
    }
    const auto component = [&](double Q::* axis) {
        return smooth(count, fpv_smoothing / fpv_step, Edge::hold,
                      [&](size_t i) { return grid[i].*axis; });
    };
    const auto x = component(&Q::x), y = component(&Q::y);
    const auto z = component(&Q::z), w = component(&Q::w);
    for (size_t i = 0; i < count; ++i) {
        const Q q{w[i], x[i], y[i], z[i]};
        if (dot(q, q) > 1.e-12)
            grid[i] = normalized(q);
    }
    std::vector<Q> residual(times.size());
    for (size_t i = 0; i < times.size(); ++i) {
        const auto [a, b, t] = grid_position((times[i] - origin) / fpv_step, count);
        residual[i] = after(inverse(mix(grid[a], grid[b], t)), rotations[i]);
    }
    return residual;
}

double nearest_turn(double angle, double reference) {
    constexpr double turn = 2 * std::numbers::pi;
    return angle - turn * std::round((angle - reference) / turn);
}

reference::SinCos half_angle(double degrees) {
    const double angle = degrees * std::numbers::pi / 180 * .5;
    check(std::isfinite(angle), "invalid reference angle");
    return reference::camera_sincos(angle);
}
} // namespace

Mat64 reference_mount(double x, double y, double z, bool rear) {
    // Match FisheyeLens.from_calibration. Folding the rear half turn into
    // the Y angle can change the last bit of a projected sensor coordinate.
    const auto a = half_angle(x), b = half_angle(y), c = half_angle(90 - z);
    const Q tilt = after({a.cos, a.sin, 0, 0}, {b.cos, 0, b.sin, 0});
    const Q front = after({c.cos, 0, 0, c.sin}, tilt);
    if (!rear)
        return matrix(front).columns();
    const auto turn = reference::camera_sincos(std::numbers::pi * .5);
    return matrix(after(front, {turn.cos, 0, turn.sin, 0})).columns();
}

Mat64 reference_aim(double yaw, double pitch, double roll) {
    const auto y = half_angle(yaw);
    const auto p = half_angle(pitch);
    const auto r = half_angle(roll);
    const Q horizontal{y.cos, 0, y.sin, 0};
    const Q vertical{p.cos, p.sin, 0, 0};
    const Q bank{r.cos, 0, 0, r.sin};
    return matrix(after(after(horizontal, vertical), bank)).columns();
}

ReferenceOrientation::ReferenceOrientation(std::span<const MotionSample> samples,
                                           double first_exposure_s) {
    solve_x4(samples, first_exposure_s);
}

ReferenceOrientation::ReferenceOrientation(std::span<const ReferenceMotionSample> samples,
                                           double first_exposure_s) {
    solve_x4(samples, first_exposure_s);
}

template <class Sample>
void ReferenceOrientation::solve_x4(std::span<const Sample> samples, double first_exposure_s) {
    check(samples.size() >= 2, "insufficient motion samples");
    times_.reserve(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        const auto& s = samples[i];
        check(std::isfinite(s.seconds) && std::isfinite(s.gyro.dot(s.gyro)) &&
                  std::isfinite(s.accel.dot(s.accel)),
              "nonfinite motion sample");
        if (i) {
            const double dt = s.seconds - samples[i - 1].seconds;
            const auto prior = samples[i - 1].gyro;
            check(dt > 0 && dt < .05, "invalid motion interval");
            check(dt * std::sqrt(std::max(prior.dot(prior), s.gyro.dot(s.gyro))) < std::numbers::pi,
                  "ambiguous angular velocity");
        }
        times_.push_back(s.seconds);
    }
    check(first_exposure_s >= times_.front() && first_exposure_s <= times_.back(),
          "first exposure outside motion coverage");
    world_.resize(times_.size());
    const auto observe = [&](size_t i, const Rows& axes) {
        return std::pair{axes.apply(widen(samples[i].accel)), widen(samples[i].gyro)};
    };
    DVec bias{};
    integrate(samples, bias, world_);
    fpv_ = fpv_residual(times_, world_);
    for (int pass = 0; pass < 2; ++pass) {
        bias = bias + gyro_error_left(slow_steps(times_, world_, observe), bias);
        integrate(samples, bias, world_);
    }
    level(world_, times_, slow_steps(times_, world_, observe));
    follow(first_exposure_s, false);
}

ReferenceOrientation::ReferenceOrientation(std::span<const ReferenceMaxFrame> frames, double fps,
                                           std::span<const Vec64> rates) {
    check(!frames.empty() && std::isfinite(fps) && fps >= 1 / gravity_step,
          "invalid frame attitude clock");
    check(rates.empty() || rates.size() == frames.size(), "invalid MAX gyro sample count");
    times_.reserve(frames.size());
    world_.reserve(frames.size());

    // Keep the fork's product order. CORI^-1 and IORI^-1 carry image rays
    // to the initial frame. Gravity enters slow_steps in stored-image axes.
    const auto& first = frames.front();
    const auto settle = to_up(matrix(inverse(first.camera)).apply(widen(first.down) * -1));
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto& f = frames[i];
        check(std::isfinite(f.down.dot(f.down)) && f.down.dot(f.down) > 0, "invalid MAX gravity");
        check(rates.empty() || std::isfinite(rates[i].dot(rates[i])), "invalid MAX gyro rate");
        times_.push_back(double(i) / fps);
        world_.push_back(normalized(after(after(settle, inverse(f.camera)), inverse(f.image))));
    }
    fpv_ = fpv_residual(times_, world_);
    const auto observe = [&](size_t i, const Rows& axes) {
        const auto force = matrix(frames[i].image).apply(widen(frames[i].down) * -1);
        return std::pair{axes.apply(force), rates.empty() ? DVec{} : widen(rates[i])};
    };
    level(world_, times_, slow_steps(times_, world_, observe));
    follow(times_.front(), true);
}

void ReferenceOrientation::follow(double first_exposure_s, bool max_camera) {
    constexpr DVec forward{0, 0, 1};
    auto previous = at(times_, world_, first_exposure_s);
    const auto start = matrix(previous);
    const auto lens = start.apply(forward);
    if (!max_camera) {
        heading_ = reference::heading_atan2(lens.x, lens.z);
    } else if (lens.x * lens.x + lens.z * lens.z < 1.e-4) {
        const auto right = start.apply({1, 0, 0});
        heading_ = std::atan2(-right.z, right.x);
    } else {
        heading_ = std::atan2(lens.x, lens.z);
    }
    double heading = max_camera ? heading_ : 0;
    const auto count = size_t((times_.back() - times_.front()) / gravity_step) + 1;
    std::vector<double> headings(count);
    for (size_t i = 0; i < count; ++i) {
        const double t = times_.front() + (double(i) + .5) * gravity_step;
        const auto q = at(times_, world_, t);
        const auto front = matrix(q).apply(forward);
        if (max_camera) {
            // MAX transports yaw through the poles, then gradually reacquires
            // the lens heading. The X4 reference only unwraps projected yaw.
            const auto change = after(q, inverse(previous));
            heading += nearest_turn(2 * std::atan2(change.y, change.w), 0);
            const double horizontal = std::sqrt(front.x * front.x + front.z * front.z);
            const double weight = std::clamp((horizontal - .25) / .35, 0., 1.);
            constexpr double limit = 10 * std::numbers::pi / 180;
            const double bearing = std::atan2(front.x, front.z);
            const double correction = nearest_turn(bearing, heading) - heading;
            heading += weight * std::clamp(correction, -limit, limit);
            previous = q;
        } else {
            heading = nearest_turn(reference::heading_atan2(front.x, front.z), heading);
        }
        headings[i] = heading;
    }
    followed_ = smooth(count, heading_smoothing / gravity_step, Edge::hold,
                       [&](size_t i) { return headings[i]; });
}

double ReferenceOrientation::held_heading(double seconds) const {
    check(!times_.empty() && std::isfinite(seconds), "invalid reference orientation time");
    const auto [a, b, t] =
        grid_position((seconds - times_.front()) / gravity_step - .5, followed_.size());
    return followed_[a] * (1 - t) + followed_[b] * t;
}

MotionQuaternion ReferenceOrientation::camera_rotation(double seconds, Hold hold) const {
    check(!times_.empty() && std::isfinite(seconds), "invalid reference orientation time");
    if (hold == Hold::fpv)
        return at(times_, fpv_, seconds);
    double yaw = heading_;
    if (hold == Hold::camera_heading) {
        yaw = held_heading(seconds);
    } else {
        check(hold == Hold::world, "invalid reference hold");
    }
    const auto turn = reference::camera_sincos(-.5 * yaw);
    const Q anchor{turn.cos, 0, turn.sin, 0};
    return after(anchor, at(times_, world_, seconds));
}

Mat ReferenceOrientation::camera_to_world(double seconds, Hold hold) const {
    return matrix(camera_rotation(seconds, hold)).columns().as<float>();
}

Mat ReferenceOrientation::world_to_camera(double seconds, Hold hold) const {
    return camera_to_world(seconds, hold).inv();
}

Mat ReferenceOrientation::pose_at(double center_s, double normalized_row, double readout_s,
                                  Hold hold) const {
    return pose_at64(center_s, normalized_row, readout_s, hold).as<float>();
}

Mat64 ReferenceOrientation::pose_at64(double center_s, double normalized_row, double readout_s,
                                      Hold hold) const {
    check(normalized_row >= 0 && normalized_row <= 1 && readout_s >= 0,
          "invalid sensor row or duration");
    const auto q = camera_rotation(center_s + (normalized_row - .5) * readout_s, hold);
    return matrix(q).columns().inv();
}
} // namespace sisu360
