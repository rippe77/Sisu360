// Independent controls for reframe360 shot_model.blood and camera_path.blood
// (joshp123, MIT, rippe77 fork 9695556). See THIRD_PARTY_NOTICES.md.
#include "reference_curve.hpp"
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using sisu360::ShotKey;
using sisu360::reference::Channel;
using sisu360::reference::Curve;

Curve curve(std::initializer_list<ShotKey> keys, Channel kind = Channel::scalar) {
    return Curve(keys, 0, kind);
}

void expect(double actual, double expected, const char* message) {
    if (!(std::abs(actual - expected) <= 1e-13)) {
        std::cerr << "Expected " << expected << ", got " << actual << '\n';
        throw std::runtime_error(message);
    }
}

template <class F> void reject(F attempt) {
    try {
        attempt();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid shot curve accepted");
}

void scalar() {
    expect(Curve({}, 80).at(-3), 80, "empty channel");
    expect(curve({{1, 42}}).at(5), 42, "single key");
    const auto linear = curve({{-.5, 1, "linear"}, {.5, 9}});
    expect(linear.at(-1), 1, "before first key");
    expect(linear.at(-.25), 3, "fractional linear keys");
    expect(linear.at(1), 9, "after last key");
    const auto turn = curve({{0, 0}, {1, 1}, {2, 0}});
    expect(turn.at(.25), .103515625, "quintic from rest");
    expect(turn.at(1.5), .5, "stop at reversal");

    // With widths 1 and 3 and slopes 1 and 2, the middle speed is 24/19.
    // A quintic midpoint adds 5/32 of the scaled endpoint speed difference.
    const auto smooth = curve({{0, 0}, {1, 1}, {4, 7}});
    expect(smooth.at(.5), .5 - 5. / 32 * (24. / 19), "weighted incoming speed");
    expect(smooth.at(2.5), 4 + 15. / 32 * (24. / 19), "weighted outgoing speed");

    const auto mixed = curve({{0, 0}, {1, 1, "linear"}, {2, 11}, {3, 12}});
    expect(mixed.at(.5), .1875, "clipped arrival at linear segment");
    expect(mixed.at(1.5), 6, "linear segment");
    expect(mixed.at(2.5), 11.8125, "clipped departure from linear segment");
}

void angles() {
    constexpr auto angle = Channel::angle;
    expect(curve({{0, 0}, {1, 180}}, angle).at(.5), -90, "positive half turn");
    expect(curve({{0, 0}, {1, -180}}, angle).at(.5), 90, "negative half turn");
    expect(curve({{0, -180}, {1, 180}}, angle).at(.5), -180, "same bearing");
    expect(curve({{0, 0}, {1, 720}}, angle).at(.5), 360, "explicit spin");
    const auto turns = curve({{0, 170}, {1, -170}, {2, 190}, {3, -170}, {4, 170}}, angle);
    expect(turns.at(1), 190, "unwrap across 180");
    expect(turns.at(2), 550, "explicit turn after unwrapping");
    expect(turns.at(4), 170, "unwrap using the original pair");
}

void source_time() {
    constexpr auto time = Channel::time;
    const auto ramp = curve({{0, 10}, {2, 12}, {4, 18}, {6, 20}, {7, 20}}, time);
    expect(ramp.at(.5), 10.5, "constant speed before ramp");
    expect(ramp.at(2.5), 12.9140625, "slower speed at both sides of ramp");
    expect(ramp.at(6.5), 20, "freeze");
    const auto linear = curve({{0, 10}, {2, 12, "linear"}, {4, 18}, {6, 20}}, time);
    expect(linear.at(2.5), 13.5, "linear timing override");
    constexpr double limit = 1 - 1e-9;
    expect(curve({{0, 1}, {1, limit}}, time).at(1), limit, "tolerated timestamp noise");
    reject([&] { curve({{0, 1}, {1, std::nextafter(limit, 0.)}}, time); });
    reject([&] { curve({{0, -1e-12}}, time); });
    reject([&] { Curve({}, -1, time); });
    // A tolerated 1 ns decrease across a very short key interval can produce
    // a large negative tangent in the following freeze.
    reject([&] { curve({{0, 1e-9}, {1e-12, 0}, {2, 0}}, time).at(1); });
}

void invalid() {
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double huge = std::numeric_limits<double>::max();
    reject([&] { Curve({}, nan); });
    reject([] { Curve({}, 0, static_cast<Channel>(-1)); });
    reject([&] { curve({{nan, 1}}); });
    reject([&] { curve({{0, inf}}); });
    reject([&] { curve({{0, 1}}).at(-inf); });
    reject([] { curve({{0, 1}, {0, 2}}); });
    reject([] { curve({{1, 1}, {0, 2}}); });
    reject([] { curve({{0, 1}, {1, 2, "cubic"}}); });
    reject([&] { curve({{-huge, 1}, {huge, 2}}); });
    reject([&] { curve({{0, -huge}, {1, huge}}, Channel::angle); });
    reject([&] { curve({{0, 0}, {.5, huge}}); });
    reject([&] { curve({{0, 0}, {1, huge}}); });
}
} // namespace

int main() try {
    scalar();
    angles();
    source_time();
    invalid();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
