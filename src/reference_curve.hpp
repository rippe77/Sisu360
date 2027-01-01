// Port of reframe360 shot_model.blood and camera_path.blood
// (joshp123, MIT, rippe77 fork 9695556). See THIRD_PARTY_NOTICES.md.
#pragma once
#include "sisu360/shot.hpp"
#include <span>
#include <vector>

namespace sisu360::reference {
enum class Channel { scalar, angle, time };

// Owned keys in output frame units. Each segment holds its quintic coefficients.
class Curve {
  public:
    Curve(std::span<const ShotKey> keys, double fallback, Channel kind = Channel::scalar);
    double at(double frame) const;

  private:
    struct Knot {
        double frame, value;
        double linear = 0, cubic = 0, quartic = 0, quintic = 0;
    };
    std::vector<Knot> knots_;
    bool source_time_;
};
} // namespace sisu360::reference
