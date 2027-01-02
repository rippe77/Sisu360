// Private port of reframe360 (joshp123, MIT, rippe77 fork 9695556).
// See THIRD_PARTY_NOTICES.md.
#pragma once
#include "orientation.hpp"

namespace sisu360 {

// Written angles are in degrees. Keep complete turns and the source's
// quaternion operation order for rays landing exactly on a cube edge.
Mat64 reference_aim(double yaw, double pitch, double roll);

// Mounting angles 5 through 7 from the original calibration, in degrees.
Mat64 reference_mount(double x, double y, double z, bool rear);

// Preserve the fork's double precision from unpacking through the pose rows.
struct ReferenceMotionSample {
    double seconds;
    Vec64 gyro, accel;
};

struct ReferenceMaxFrame {
    MotionQuaternion camera, image; // CORI and IORI before inversion.
    Vec64 down;                     // Unit GRAV in the camera body.
};

// Comparison solver for already validated X4 and original MAX observations.
// Use the fork's default 1.2 s heading smoothing and zero manual trim.
class ReferenceOrientation {
  public:
    ReferenceOrientation(std::span<const ReferenceMotionSample> samples, double first_exposure_s);
    ReferenceOrientation(std::span<const ReferenceMaxFrame> frames, double fps,
                         std::span<const Vec64> rates);
    // Synthetic X4 controls share the native solver's inputs.
    ReferenceOrientation(std::span<const MotionSample> samples, double first_exposure_s);
    std::size_t size() const { return times_.size(); }
    Mat frame_pose(std::size_t frame, Hold hold) const {
        return world_to_camera(times_.at(frame), hold);
    }
    Mat64 frame_pose64(std::size_t frame, Hold hold) const {
        return pose_at64(times_.at(frame), .5, 0, hold);
    }
    Mat camera_to_world(double seconds, Hold hold = Hold::world) const;
    Mat world_to_camera(double seconds, Hold hold = Hold::world) const;
    double held_heading(double seconds) const;
    Mat pose_at(double center_s, double normalized_row, double readout_s,
                Hold hold = Hold::world) const;
    Mat64 pose_at64(double center_s, double normalized_row, double readout_s,
                    Hold hold = Hold::world) const;

  private:
    std::vector<double> times_;
    std::vector<MotionQuaternion> world_, fpv_;
    double heading_ = 0;
    std::vector<double> followed_;

    template <class Sample>
    void solve_x4(std::span<const Sample> samples, double first_exposure_s);
    void follow(double first_exposure_s, bool max_camera);
    MotionQuaternion camera_rotation(double seconds, Hold hold) const;
};
} // namespace sisu360
