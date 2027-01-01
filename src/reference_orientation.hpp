// Private port of reframe360 (joshp123, MIT, rippe77 fork 9695556).
// See THIRD_PARTY_NOTICES.md.
#pragma once
#include "orientation.hpp"

namespace sisu360 {

// Comparison solver for already validated X4 and original MAX observations.
// Use the fork's default 1.2 s heading smoothing and zero manual trim.
class ReferenceOrientation {
  public:
    ReferenceOrientation(std::span<const MotionSample> samples, double first_exposure_s);
    // MAX inputs are already CORI^-1 IORI^-1 and CORI^-1(-GRAV).
    ReferenceOrientation(std::span<const MotionQuaternion> rotations, std::span<const Vec> up,
                         double frame_s, std::span<const Vec> rates = {});
    std::size_t size() const { return times_.size(); }
    Mat frame_pose(std::size_t frame, Hold hold) const {
        return world_to_camera(times_.at(frame), hold);
    }
    Mat64 frame_pose64(std::size_t frame, Hold hold) const {
        return camera_rotation(times_.at(frame), hold).matrix64().inv();
    }
    Mat camera_to_world(double seconds, Hold hold = Hold::world) const;
    Mat world_to_camera(double seconds, Hold hold = Hold::world) const;
    Mat pose_at(double center_s, double normalized_row, double readout_s,
                Hold hold = Hold::world) const;

  private:
    std::vector<double> times_;
    std::vector<MotionQuaternion> world_, fpv_;
    double heading_ = 0;
    std::vector<double> followed_;

    void follow(double first_exposure_s, bool max_camera);
    MotionQuaternion camera_rotation(double seconds, Hold hold) const;
};
} // namespace sisu360
