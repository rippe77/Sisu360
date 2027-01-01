// Gyro bias and gravity estimation adapted from reframe360.
#include "orientation.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>

namespace sisu360 {
namespace {
constexpr double max_interval_s = .05;
constexpr double bucket_s = .1;
// The linearized drift model loses accuracy over long recordings. Estimate one
// common bias using local gravity directions and a fresh reach integral every two minutes.
constexpr size_t fit_window = size_t(120 / bucket_s);
constexpr double gravity_sigma_s = 15;
constexpr double gravity_noise_g = .18;
constexpr double quiet_g = .005;
constexpr double gyro_error_rad_s = .007;
constexpr double fpv_step_s = .02;
constexpr double fpv_sigma_s = .25;
constexpr double heading_sigma_s = 1.2;

void check(bool valid, const char* message) {
    if (!valid)
        throw std::invalid_argument(message);
}

double row_time(double center, double row, double readout) {
    check(row >= 0 && row <= 1 && readout >= 0, "invalid sensor row or duration");
    const double t = center + (row - .5) * readout;
    check(std::isfinite(t), "invalid exposure time");
    return t;
}

MotionQuaternion normalized(MotionQuaternion q) {
    const double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    check(std::isfinite(n) && n > 0, "invalid orientation quaternion");
    return {q.w / n, q.x / n, q.y / n, q.z / n};
}

MotionQuaternion compose(MotionQuaternion a, MotionQuaternion b) {
    return normalized({a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
                       a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                       a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                       a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w});
}

double dot(MotionQuaternion a, MotionQuaternion b) {
    return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
}

// The heading filter runs at 10 Hz, so one interval can span more than
// half a turn. Use native poses to recover whole turns only. Keep the
// existing endpoint measurements when the turn is unambiguous.
struct HeadingPath {
    MotionQuaternion previous;
    size_t next = 1;

    double advance(MotionQuaternion current) {
        // Vertical component and scalar of current * inverse(previous).
        // Choose the shorter arc even when stored quaternion signs alternate.
        const double y = current.y * previous.w - current.w * previous.y +
                         current.x * previous.z - current.z * previous.x;
        const double w = dot(current, previous);
        previous = current;
        return 2 * std::atan2(w < 0 ? -y : y, std::abs(w));
    }

    template <class Keys>
    double unwrap(const Keys& keys, double time, MotionQuaternion current, double wrapped) {
        double turn = 0;
        while (next < keys.size() && keys[next].seconds < time)
            turn += advance(keys[next++].pose);
        turn += advance(current);
        constexpr double cycle = 2 * std::numbers::pi;
        if (std::abs(turn - wrapped) <= cycle * .5)
            return wrapped;
        return wrapped + cycle * std::round((turn - wrapped) / cycle);
    }
};

// Hold the endpoint values beyond the clip for the two follow filters.
// Gravity estimation instead uses only actual observations.
template <typename Add> void gaussian(size_t count, double width, Add add) {
    const auto radius = static_cast<std::ptrdiff_t>(std::ceil(3 * width));
    std::vector<double> weights(static_cast<size_t>(2 * radius + 1));
    double sum = 0;
    for (auto j = -radius; j <= radius; ++j) {
        const double t = double(j) / width;
        const double w = std::exp(-.5 * t * t);
        weights[j + radius] = w;
        sum += w;
    }
    for (double& value : weights)
        value /= sum;
    const auto last = static_cast<std::ptrdiff_t>(count - 1);
    for (std::ptrdiff_t i = 0; i <= last; ++i)
        for (auto j = -radius; j <= radius; ++j)
            add(i, std::clamp<std::ptrdiff_t>(i + j, 0, last), weights[j + radius]);
}

MotionQuaternion increment(Vec omega, double dt) {
    const double half = .5 * dt * std::sqrt(omega.dot(omega));
    check(half < pi * .5, "ambiguous angular increment");
    const double scale = .5 * dt * (half == 0 ? 1 : std::sin(half) / half);
    return {std::cos(half), scale * omega.x, scale * omega.y, scale * omega.z};
}

MotionQuaternion align_up(Vec force) {
    const double side = std::hypot(double(force.x), double(force.z));
    if (side == 0)
        return force.y < 0 ? MotionQuaternion{} : MotionQuaternion{0, 0, 0, 1};
    const double half = .5 * std::atan2(side, -double(force.y));
    const double scale = std::sin(half) / side;
    return {std::cos(half), scale * force.z, 0, -scale * force.x};
}

// Average the specific force in the frame established by integrating the gyro.
// Each column of reach is the integral of a camera axis in that same frame.
struct Bucket {
    Vec force{};
    Mat to_body;
    std::array<Vec, 3> reach{};
    float trust = 0;
};

Vec solve(double (&normal)[3][4]) {
    // The strictly positive prior makes the normal matrix positive definite.
    for (int i = 0; i < 3; ++i) {
        const double pivot = normal[i][i];
        check(std::isfinite(pivot) && pivot > 0, "degenerate gyro bias");
        for (int j = i; j < 4; ++j)
            normal[i][j] /= pivot;
        for (int k = 0; k < 3; ++k) {
            if (i == k)
                continue;
            const double scale = normal[k][i];
            for (int j = i; j < 4; ++j)
                normal[k][j] -= normal[i][j] * scale;
        }
    }
    return Vec{float(normal[0][3]), float(normal[1][3]), float(normal[2][3])};
}

void outer(Mat& sum, Vec a, Vec b) {
    sum.a = sum.a + a * b.x;
    sum.b = sum.b + a * b.y;
    sum.c = sum.c + a * b.z;
}

constexpr size_t block_size = size_t(30 / bucket_s);

constexpr size_t periodic_lag = size_t(2 / bucket_s);
// Drop the last bucket, which may contain a partial interval.
constexpr size_t periodic_samples = block_size - 1 - 2 * periodic_lag;

bool accept_periodic(double (&normal)[3][4], const double (&sums)[3][4], double error,
                     double energy) {
    // Reject weak predictions and require the bias correction to explain
    // at least 90% of the remaining error, including its regularization cost.
    if (error <= 0 || error > .05 * energy)
        return false;
    const double variance = quiet_g * quiet_g + error / periodic_samples;
    double trial[3][4];
    for (int j = 0; j < 3; ++j) {
        std::copy_n(sums[j], 4, trial[j]);
        trial[j][j] += variance / (gyro_error_rad_s * gyro_error_rad_s);
    }
    const Vec bias = solve(trial);
    if (bias.x * sums[0][3] + bias.y * sums[1][3] + bias.z * sums[2][3] < .9 * error)
        return false;
    for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 4; ++k)
            normal[j][k] += sums[j][k] / variance;
    return true;
}

// A sinusoid satisfies f(t-h) + f(t+h) = 2 cos(omega h) f(t). In an unknown
// fixed frame a mixture of three such modes has a 3x3 matrix in place of
// the scalar coefficient. Treat this as a testable local model of the force,
// never as evidence of absolute heading.
bool periodic_force(double (&normal)[3][4], std::span<const Bucket> block) {
    using Row = std::array<Vec, 4>;
    std::array<Row, block_size> rows;
    const auto& origin = block[block_size / 2].reach;
    for (size_t t = 0; t < block_size - 1; ++t) {
        const auto& step = block[t];
        if (step.trust == 0)
            return false;
        // Yaw errors rotate lateral acceleration as well as gravity.
        for (int j = 0; j < 3; ++j)
            rows[t][j] = (step.reach[j] - origin[j]).cross(step.force);
        rows[t][3] = step.force;
    }

    Row mean{}, neighbors{};
    for (size_t t = periodic_lag; t < periodic_lag + periodic_samples; ++t)
        for (int j = 0; j < 4; ++j) {
            mean[j] = mean[j] + rows[t][j];
            neighbors[j] = neighbors[j] + rows[t - periodic_lag][j] + rows[t + periodic_lag][j];
        }
    // Fit an intercept per channel by centering the two sides separately.
    const auto x = [&](size_t t, int j) { return rows[t][j] - mean[j] * (1.f / periodic_samples); };
    const auto y = [&](size_t t, int j) {
        return rows[t - periodic_lag][j] + rows[t + periodic_lag][j] -
               neighbors[j] * (1.f / periodic_samples);
    };
    Mat covariance{{}, {}, {}}, cross{{}, {}, {}};
    for (size_t t = periodic_lag; t < periodic_lag + periodic_samples; ++t) {
        outer(covariance, x(t, 3), x(t, 3));
        outer(cross, y(t, 3), x(t, 3));
    }
    const auto [a, b, c] = covariance;
    const float energy = a.x + b.y + c.z;
    const float det = a.dot(b.cross(c));
    if (energy <= periodic_samples * quiet_g * quiet_g || det <= 1e-6f * energy * energy * energy)
        return false;
    const Mat inverse{b.cross(c) * (1 / det), c.cross(a) * (1 / det), a.cross(b) * (1 / det)};
    const Mat model = cross * inverse;
    // Refitting the recurrence absorbs any Jacobian component in the span
    // of the observed force. Project these components out before fitting bias.
    std::array<Mat, 3> absorbed;
    for (int j = 0; j < 3; ++j) {
        Mat terms{{}, {}, {}};
        for (size_t t = periodic_lag; t < periodic_lag + periodic_samples; ++t)
            outer(terms, y(t, j) - model * x(t, j), x(t, 3));
        absorbed[j] = terms * inverse;
    }
    double sums[3][4]{}, error = 0;
    for (size_t t = periodic_lag; t < periodic_lag + periodic_samples; ++t) {
        Row residual;
        residual[3] = y(t, 3) - model * x(t, 3);
        error += residual[3].dot(residual[3]);
        for (int j = 0; j < 3; ++j)
            residual[j] = y(t, j) - model * x(t, j) - absorbed[j] * x(t, 3);
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 4; ++k)
                sums[j][k] += residual[j].dot(residual[k]);
    }
    return accept_periodic(normal, sums, error, energy);
}

// In camera coordinates the predicted specific force is R^T g plus the
// acceleration on each sensor axis. Estimate a local gravity vector along
// with gyro bias. Otherwise a tilt error can look like periodic acceleration.
bool periodic_body_force(double (&normal)[3][4], std::span<const Bucket> block) {
    Vec sum{};
    for (const auto& step : block) {
        if (step.trust == 0)
            return false;
        sum = sum + step.force;
    }
    if (sum.dot(sum) < .25f * block_size * block_size)
        return false;
    const Vec gravity = sum.unit();
    const auto& origin = block[block_size / 2].reach;
    // Columns are local gravity, bias and the observed residual. Only
    // gravity rotates relative to a force fixed in camera coordinates.
    using Row = std::array<Vec, 7>;
    std::array<Row, block_size> rows;
    for (size_t t = 0; t < block_size - 1; ++t) {
        const auto& step = block[t];
        const Mat axes = step.to_body;
        rows[t][0] = axes.a;
        rows[t][1] = axes.b;
        rows[t][2] = axes.c;
        for (int j = 0; j < 3; ++j)
            rows[t][j + 3] = axes * (step.reach[j] - origin[j]).cross(gravity);
        rows[t][6] = axes * (step.force - gravity);
    }
    double sums[6][7]{};
    double error = 0, energy = 0;
    for (Vec unit : {Vec{1, 0, 0}, Vec{0, 1, 0}, Vec{0, 0, 1}}) {
        const auto x = [&](size_t t, int j) { return double(unit.dot(rows[t][j])); };
        const auto y = [&](size_t t, int j) {
            return double(unit.dot(rows[t - periodic_lag][j] + rows[t + periodic_lag][j]));
        };
        double covariance = 0, square = 0;
        for (size_t t = periodic_lag; t < periodic_lag + periodic_samples; ++t) {
            covariance += x(t, 6) * y(t, 6);
            square += x(t, 6) * x(t, 6);
        }
        if (square <= quiet_g * quiet_g * periodic_samples)
            return false;
        energy += square;
        const double model = covariance / square;
        double absorbed[6]{};
        for (size_t t = periodic_lag; t < periodic_lag + periodic_samples; ++t) {
            double residual[7];
            for (int j = 0; j < 7; ++j)
                residual[j] = y(t, j) - model * x(t, j);
            error += residual[6] * residual[6];
            for (int j = 0; j < 6; ++j) {
                absorbed[j] += residual[j] * x(t, 6);
                for (int k = 0; k < 7; ++k)
                    sums[j][k] += residual[j] * residual[k];
            }
        }
        // Eliminate changes explained by refitting this axis's frequency.
        for (int j = 0; j < 6; ++j)
            for (int k = 0; k < 6; ++k)
                sums[j][k] -= absorbed[j] * absorbed[k] / square;
    }
    // Eliminate the three local gravity coordinates. Only the remaining
    // bias constraints can contribute across independent blocks.
    for (int j = 0; j < 3; ++j) {
        const double pivot = sums[j][j];
        if (!(pivot > 1e-6))
            return false;
        error -= sums[j][6] * sums[j][6] / pivot;
        for (int k = j + 1; k < 6; ++k)
            for (int l = j + 1; l < 7; ++l)
                sums[k][l] -= sums[k][j] * sums[j][l] / pivot;
    }
    double bias[3][4];
    for (int j = 0; j < 3; ++j)
        std::copy_n(sums[j + 3] + 3, 4, bias[j]);
    return accept_periodic(normal, bias, error, energy);
}

void add_window(double (&normal)[3][4], std::span<const Bucket> steps, bool refine) {
    Vec gravity{};
    std::array<Vec, 3> mean{};
    float total = 0;
    for (const auto& step : steps) {
        total += step.trust;
        gravity = gravity + step.force * step.trust;
        for (int i = 0; i < 3; ++i)
            mean[i] = mean[i] + step.reach[i] * step.trust;
    }
    if (total <= 0 || gravity.dot(gravity) <= total * total * .25f)
        return;
    gravity = gravity * (1 / total);
    for (auto& axis : mean)
        axis = axis * (1 / total);

    // A small constant bias rotates gravity by (reach * bias) cross up.
    // Regularization keeps unobservable components (e.g. yaw at rest) near zero.
    double noise2 = gravity_noise_g * gravity_noise_g;
    if (refine) {
        // After the first fit, clean gravity measurements constrain small residual
        // errors much more tightly. Keep a 5 mg floor to avoid amplifying roundoff.
        double scatter = 0, magnitude_error = 0;
        for (const auto& step : steps) {
            const Vec residual = step.force - gravity;
            const double deviation = std::sqrt(step.force.dot(step.force)) - 1;
            magnitude_error += step.trust * deviation * deviation;
            scatter += step.trust * residual.dot(residual);
        }
        // Correlated acceleration can mimic gyro drift for many seconds.
        // Tighten the fit only when the observed magnitude is consistent
        // with gravity to within the same 5 mg noise floor.
        if (magnitude_error <= total * quiet_g * quiet_g) {
            noise2 = std::clamp(scatter / total, quiet_g * quiet_g, noise2);
        } else if (steps.size() >= 2 * block_size) {
            // Use one physical frame per window. Require two complete
            // supporting blocks before applying either refinement.
            for (auto fit : {periodic_force, periodic_body_force}) {
                double local[3][4]{};
                int supported = 0;
                for (size_t i = 0; i + block_size <= steps.size(); i += block_size)
                    supported += fit(local, steps.subspan(i, block_size));
                if (supported < 2)
                    continue;
                for (int j = 0; j < 3; ++j)
                    for (int k = 0; k < 4; ++k)
                        normal[j][k] += local[j][k];
                break;
            }
        }
    }
    const Vec up = gravity.unit();
    for (const auto& step : steps) {
        const Vec residual = step.force - gravity;
        // A brief lateral acceleration can remain close to 1 g. Limit its effect on the bias.
        const double weight = step.trust / (noise2 + residual.dot(residual));
        Vec tilt[3];
        for (int i = 0; i < 3; ++i)
            tilt[i] = (step.reach[i] - mean[i]).cross(up);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j)
                normal[i][j] += weight * tilt[i].dot(tilt[j]);
            normal[i][3] += weight * tilt[i].dot(residual);
        }
    }
}
Vec fit_bias(std::span<const Bucket> steps, Vec previous, bool refine) {
    constexpr double prior = 1 / (gyro_error_rad_s * gyro_error_rad_s);
    double normal[3][4] = {{prior, 0, 0, -prior * previous.x},
                           {0, prior, 0, -prior * previous.y},
                           {0, 0, prior, -prior * previous.z}};
    while (!steps.empty()) {
        const size_t count = std::min(fit_window, steps.size());
        add_window(normal, steps.first(count), refine);
        steps = steps.subspan(count);
    }

    return previous + solve(normal);
}

std::vector<MotionQuaternion> gravity_corrections(const std::vector<Bucket>& steps) {
    constexpr size_t radius = size_t(3 * gravity_sigma_s / bucket_s);
    std::array<float, radius + 1> weights{};
    for (size_t i = 0; i <= radius; ++i) {
        const double d = double(i) * bucket_s / gravity_sigma_s;
        weights[i] = float(std::exp(-.5 * d * d));
    }
    std::vector<MotionQuaternion> result;
    result.reserve(steps.size());
    for (size_t i = 0; i < steps.size(); ++i) {
        Vec force{};
        float total = 0;
        const size_t first = i > radius ? i - radius : 0;
        const size_t last = std::min(i + radius + 1, steps.size());
        for (size_t j = first; j < last; ++j) {
            const float weight = steps[j].trust * weights[i > j ? i - j : j - i];
            force = force + steps[j].force * weight;
            total += weight;
        }
        // In sustained fast turns both squares can underflow in float.
        const double length = std::hypot(double(force.x), double(force.y), double(force.z));
        check(total > 0 && length > .5 * total, "unreliable local gravity direction");
        // Align relative to a fixed frame. Near upside-down, solving every bucket
        // independently would let tiny force changes turn the camera by half a revolution.
        if (result.empty())
            result.push_back(align_up(force));
        else
            result.push_back(compose(align_up(result.front().matrix() * force), result.front()));
    }
    return result;
}
} // namespace

double exposure_time(std::uint64_t stamp_us, std::uint64_t origin_us, double delay_ms, double lag_s,
                     double exposure_s, double row, double readout_s) {
    check(exposure_s > 0 && lag_s >= 0, "invalid exposure or lag");
    const double delta_us =
        stamp_us >= origin_us ? double(stamp_us - origin_us) : -double(origin_us - stamp_us);
    return row_time(delta_us * 1e-6 + delay_ms * 1e-3 - lag_s - exposure_s * .5, row, readout_s);
}

Mat MotionQuaternion::matrix() const {
    return matrix64().as<float>();
}

Mat64 MotionQuaternion::matrix64() const {
    // Mat stores columns, ordered as the camera's right, down and forward axes.
    return {
        {1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)},
        {2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)},
        {2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)}};
}

MotionQuaternion MotionQuaternion::interpolate(MotionQuaternion other, double share) const {
    check(share >= 0 && share <= 1, "invalid rotation interpolation");
    const double dot = w * other.w + x * other.x + y * other.y + z * other.z;
    double a = 1 - share, b = share;
    if (std::abs(dot) < .9995) {
        const double angle = std::acos(std::abs(dot));
        a = std::sin(a * angle);
        b = std::sin(b * angle);
    }
    if (dot < 0)
        b = -b;
    return normalized(
        {a * w + b * other.w, a * x + b * other.x, a * y + b * other.y, a * z + b * other.z});
}

MotionQuaternion MotionQuaternion::operator*(MotionQuaternion right) const {
    return compose(*this, right);
}

OrientationTrack::OrientationTrack(std::span<const MotionQuaternion> rotations,
                                   std::span<const Vec> up, double frame_s,
                                   std::span<const Vec> rates)
    : has_frame_attitude_(true) {
    check(!up.empty() && rotations.size() == up.size() && frame_s > 0 && frame_s <= bucket_s,
          "invalid frame attitude clock");
    check(rates.empty() || rates.size() == up.size(), "invalid MAX gyro sample count");
    keys_.reserve(rotations.size());
    for (size_t i = 0; i < rotations.size(); ++i)
        keys_.push_back({double(i) * frame_s, normalized(rotations[i])});
    smooth_fpv(); // Preserve pitch and lean before correcting the residual tilt.
    // The camera has already estimated gravity. Average the residual in the
    // carried frame without integrating gyro again or inferring yaw from tilt.
    std::vector<Bucket> steps;
    double total = 0;
    for (size_t i = 0; i < up.size();) {
        const auto first = i;
        const double end = double(steps.size() + 1) * bucket_s;
        Bucket step;
        Vec rate{};
        do {
            if (!rates.empty())
                rate = rate + rates[i];
            step.force = step.force + up[i++];
        } while (i < up.size() && double(i) * frame_s < end);
        const float mean = 1.f / float(i - first);
        step.force = step.force * mean;
        step.trust = 1;
        if (!rates.empty()) {
            rate = rate * mean;
            const float error = (std::sqrt(step.force.dot(step.force)) - 1) / .08f;
            step.trust = std::exp(-error * error - rate.dot(rate) / (.61f * .61f));
        }
        total += step.trust;
        steps.push_back(step);
    }
    // When the entire clip is turning, keep a small baseline of evidence.
    if (total < 1)
        for (auto& step : steps)
            step.trust += .001f;
    const auto corrections = gravity_corrections(steps);
    const Mat initial = corrections.front().matrix() * keys_.front().pose.matrix();
    // At a pole the right axis still defines a local heading.
    const float heading = std::hypot(initial.c.x, initial.c.z) < .01f
                              ? std::atan2(-initial.a.z, initial.a.x)
                              : std::atan2(initial.c.x, initial.c.z);
    heading_ = ry(-heading);
    for (size_t i = 0; i < rotations.size(); ++i) {
        const double t = std::max(0., double(i) * frame_s / bucket_s - .5);
        const size_t a = std::min(size_t(t), corrections.size() - 1);
        const size_t b = std::min(a + 1, corrections.size() - 1);
        const auto lean = corrections[a].interpolate(corrections[b], t - double(a));
        keys_[i].pose = lean * keys_[i].pose;
    }

    smooth_heading(heading);
}

OrientationTrack::OrientationTrack(std::span<const MotionSample> samples, double first_exposure_s) {
    check(samples.size() >= 2, "insufficient motion samples");
    for (size_t i = 0; i < samples.size(); ++i) {
        const auto& s = samples[i];
        check(std::isfinite(s.seconds) && std::isfinite(s.gyro.dot(s.gyro)) &&
                  std::isfinite(s.accel.dot(s.accel)),
              "nonfinite motion sample");
        if (i > 0) {
            const double dt = s.seconds - samples[i - 1].seconds;
            check(dt > 0 && dt < max_interval_s, "invalid motion interval");
            const auto& prev = samples[i - 1].gyro;
            check(dt * std::sqrt(std::max(prev.dot(prev), s.gyro.dot(s.gyro))) < pi,
                  "ambiguous angular velocity");
        }
    }
    check(first_exposure_s >= samples.front().seconds && first_exposure_s <= samples.back().seconds,
          "first exposure outside motion coverage");
    keys_.resize(samples.size());
    const double origin = samples.front().seconds;
    Vec bias{};
    std::vector<Bucket> steps;
    for (int pass = 0; pass <= 2; ++pass) {
        steps.clear();
        MotionQuaternion pose;
        std::array<Vec, 3> reach{};
        size_t i = 0;
        while (i < samples.size()) {
            if (steps.size() % fit_window == 0)
                reach = {};
            const size_t first = i;
            const double end = double(steps.size() + 1) * bucket_s;
            Bucket bucket;
            Vec rate{};
            do {
                const auto& sample = samples[i];
                if (i > 0) {
                    const auto& prev = samples[i - 1];
                    const double dt = sample.seconds - prev.seconds;
                    const Vec midpoint = (sample.gyro + prev.gyro) * .5f - bias;
                    pose = compose(pose, increment(midpoint, dt));
                    const Mat axes = pose.matrix();
                    reach[0] = reach[0] + axes.a * float(dt);
                    reach[1] = reach[1] + axes.b * float(dt);
                    reach[2] = reach[2] + axes.c * float(dt);
                }
                keys_[i] = {sample.seconds, pose};
                rate = rate + sample.gyro;
                bucket.force = bucket.force + pose.matrix() * sample.accel;
                for (int j = 0; j < 3; ++j)
                    bucket.reach[j] = bucket.reach[j] + reach[j];
                ++i;
            } while (i < samples.size() && samples[i].seconds - origin < end);
            const float scale = 1.f / float(i - first);
            if (pass == 1)
                bucket.to_body = keys_[(first + i) / 2].pose.matrix().inv();
            bucket.force = bucket.force * scale;
            rate = rate * scale;
            for (auto& axis : bucket.reach)
                axis = axis * scale;
            const float error = (std::sqrt(bucket.force.dot(bucket.force)) - 1) / .08f;
            // Trust gravity less under acceleration and rapid rotation.
            if (std::abs(error) < 3)
                bucket.trust = std::exp(-error * error) / (1 + rate.dot(rate) / (.61f * .61f));
            steps.push_back(bucket);
        }
        if (pass == 0)
            smooth_fpv(); // Only raw integrated gyro, before gravity and bias fitting.
        if (pass < 2)
            bias = fit_bias(steps, bias, pass > 0);
    }

    const auto corrections = gravity_corrections(steps);
    for (auto& key : keys_) {
        const double t = std::max(0., (key.seconds - origin) / bucket_s - .5);
        const size_t a = std::min(size_t(t), corrections.size() - 1);
        const size_t b = std::min(a + 1, corrections.size() - 1);
        const auto lean = corrections[a].interpolate(corrections[b], t - double(a));
        key.pose = compose(lean, key.pose);
    }
    const Vec forward = camera_to_world(first_exposure_s).c;
    check(std::hypot(forward.x, forward.z) > 1e-6f, "first exposure has no horizontal heading");
    heading_ = ry(-std::atan2(forward.x, forward.z));
    smooth_heading(std::atan2(forward.x, forward.z));
}

void OrientationTrack::smooth_fpv() {
    const double origin = keys_.front().seconds;
    const double duration = keys_.back().seconds - origin;
    const size_t count = size_t(duration / fpv_step_s) + 1;
    std::vector<MotionQuaternion> grid(count);
    for (size_t i = 0; i < count; ++i) {
        auto q = rotation(std::min(origin + double(i) * fpv_step_s, keys_.back().seconds));
        if (i && dot(q, grid[i - 1]) < 0)
            q = {-q.w, -q.x, -q.y, -q.z};
        grid[i] = q;
    }
    std::vector<MotionQuaternion> smooth(count, {0, 0, 0, 0});
    gaussian(count, fpv_sigma_s / fpv_step_s, [&](size_t i, size_t j, double weight) {
        smooth[i].w += grid[j].w * weight;
        smooth[i].x += grid[j].x * weight;
        smooth[i].y += grid[j].y * weight;
        smooth[i].z += grid[j].z * weight;
    });
    for (size_t i = 0; i < count; ++i)
        smooth[i] = dot(smooth[i], smooth[i]) > 1e-12 ? normalized(smooth[i]) : grid[i];
    fpv_.reserve(keys_.size());
    for (const auto& key : keys_) {
        const double t = (key.seconds - origin) / fpv_step_s;
        const size_t a = std::min(size_t(t), count - 1);
        const size_t b = std::min(a + 1, count - 1);
        const auto base = smooth[a].interpolate(smooth[b], t - double(a));
        const auto q = compose({base.w, -base.x, -base.y, -base.z}, key.pose);
        fpv_.push_back({float(q.w), float(q.x), float(q.y), float(q.z)});
    }
}

void OrientationTrack::smooth_heading(double initial) {
    const double origin = keys_.front().seconds;
    const double duration = keys_.back().seconds - origin;
    std::vector<double> yaw(size_t(duration / bucket_s) + 1);
    double previous = initial;
    bool recovering = false;
    HeadingPath path{keys_.front().pose};
    for (size_t i = 0; i < yaw.size(); ++i) {
        const double t = std::min(origin + (double(i) + .5) * bucket_s, keys_.back().seconds);
        const auto current = rotation(t);
        const Vec forward = current.matrix().c;
        const auto horizontal = std::hypot(forward.x, forward.z);
        constexpr double cycle = 2 * std::numbers::pi;
        if (has_frame_attitude_ || recovering || horizontal < .25f) {
            // Near a pole the projected forward axis can flip by half a turn
            // during pure pitch. Carry yaw using rotation about world vertical,
            // then gradually reacquire the projected heading as in the MAX path.
            const auto& p = path.previous;
            const auto delta = current * MotionQuaternion{p.w, -p.x, -p.y, -p.z};
            const double wrapped = std::remainder(2 * std::atan2(delta.y, delta.w), cycle);
            previous += path.unwrap(keys_, t, current, wrapped);
            const double weight = std::clamp((horizontal - .25) / .35, 0., 1.);
            const double error = std::remainder(std::atan2(forward.x, forward.z) - previous, cycle);
            constexpr double limit = std::numbers::pi / 18;
            previous += weight * std::clamp(error, -limit, limit);
            recovering = weight < 1 || std::abs(error) > limit;
        } else {
            const double angle = std::atan2(double(forward.x), double(forward.z));
            const double wrapped = std::remainder(angle - previous, cycle);
            previous += path.unwrap(keys_, t, current, wrapped);
        }
        yaw[i] = previous;
    }
    followed_.resize(yaw.size());
    gaussian(yaw.size(), heading_sigma_s / bucket_s,
             [&](size_t i, size_t j, double weight) { followed_[i] += weight * yaw[j]; });
}

MotionQuaternion OrientationTrack::rotation(double seconds, bool fpv) const {
    check(!keys_.empty() && seconds >= keys_.front().seconds && seconds <= keys_.back().seconds,
          "orientation outside motion coverage");
    const auto next = std::lower_bound(keys_.begin(), keys_.end(), seconds,
                                       [](const Key& k, double t) { return k.seconds < t; });
    const auto at = [&](const Key& key) {
        if (!fpv)
            return key.pose;
        const auto& q = fpv_[&key - keys_.data()];
        return normalized({q[0], q[1], q[2], q[3]});
    };
    if (next->seconds == seconds)
        return at(*next);
    const auto& prev = *(next - 1);
    const double share = (seconds - prev.seconds) / (next->seconds - prev.seconds);
    return at(prev).interpolate(at(*next), share);
}

Mat OrientationTrack::camera_to_world(double seconds, Hold hold) const {
    const auto pose = rotation(seconds, hold == Hold::fpv).matrix();
    if (hold == Hold::world)
        return heading_ * pose;
    if (hold == Hold::fpv)
        return pose;
    check(hold == Hold::camera_heading && !followed_.empty(), "unreliable camera heading");
    // IMU-only tracks have no bearing at the singular instant. Other
    // timestamps remain usable even when a smoothing sample hits the pole.
    check(has_frame_attitude_ || std::hypot(pose.c.x, pose.c.z) >= 1e-6f,
          "unreliable camera heading");
    const double t = std::max(0., (seconds - keys_.front().seconds) / bucket_s - .5);
    const size_t a = std::min(size_t(t), followed_.size() - 1);
    const size_t b = std::min(a + 1, followed_.size() - 1);
    const double yaw = std::lerp(followed_[a], followed_[b], t - double(a));
    return ry(float(std::remainder(-yaw, 2 * std::numbers::pi))) * pose;
}

Mat OrientationTrack::world_to_camera(double seconds, Hold hold) const {
    return camera_to_world(seconds, hold).inv();
}

Mat OrientationTrack::pose_at(double center_s, double normalized_row, double readout_s,
                              Hold hold) const {
    return world_to_camera(row_time(center_s, normalized_row, readout_s), hold);
}
} // namespace sisu360
