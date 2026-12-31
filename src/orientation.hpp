#pragma once
#include "math.hpp"
#include <cstdint>
#include <span>
#include <vector>

namespace sisu360 {

// Apply only after the recording reader verifies the model and the sensor units.
inline Vec x4_camera_axes(Vec chip) {
    return {-chip.z, chip.x, -chip.y};
}

struct MotionSample {
    double seconds; // Relative to the IMU clock origin.
    Vec gyro;       // Body angular velocity, radians per second.
    Vec accel;      // Specific force in g. At rest an upright camera reads (0, -1, 0).
};

// The timestamp marks the end of exposure. Row 0 is the first row read out.
double exposure_time(std::uint64_t stamp_us, std::uint64_t origin_us, double delay_ms, double lag_s,
                     double exposure_s, double row = .5, double readout_s = 0);

struct MotionQuaternion {
    double w = 1, x = 0, y = 0, z = 0;

    Mat matrix() const;
    MotionQuaternion interpolate(MotionQuaternion other, double share) const;
};

// Camera basis +X right, +Y down, +Z forward. World heading zero is the
// horizontal projection of the front lens at its first exposure center.
class OrientationTrack {
  public:
    OrientationTrack(std::span<const MotionSample> samples, double first_exposure_s);

    Mat camera_to_world(double seconds) const;
    Mat world_to_camera(double seconds) const;
    // Use the exposure center and readout duration of the selected lens.
    Mat pose_at(double center_s, double normalized_row, double readout_s) const;

  private:
    struct Key {
        double seconds;
        MotionQuaternion pose;
    };
    std::vector<Key> keys_;
    Mat heading_;
};
} // namespace sisu360
