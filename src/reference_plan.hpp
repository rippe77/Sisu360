// Port of reframe360 shot.blood and shot_model.blood
// (joshp123, MIT, rippe77 fork 9695556). See THIRD_PARTY_NOTICES.md.
#pragma once
#include "reference_curve.hpp"
#include <functional>

namespace sisu360::reference {
// Nearest-frame playback without optical flow. Consecutive subviews of
// the same source frame form a single exposure in the reference renderer.
class ShotPlan {
  public:
    // Yaw delta in degrees for the selected frame and a signed offset in
    // seconds from the middle of its front exposure. Required for camera_heading.
    using Heading = std::function<double(std::int64_t, double)>;
    ShotPlan(const ShotSpec& spec, const Info& info, Heading heading = {},
             const ShotOptions& options = {});
    int frame_count() const { return count_; }
    std::vector<ShotSample> samples(int output_index) const;

  private:
    Curve time_, yaw_, pitch_, roll_, fov_, shutter_;
    Heading heading_;
    View base_;
    int duration_, start_, count_;
    double fps_;
    std::int64_t last_, first_;
    bool realtime_;

    std::int64_t nearest(double seconds) const;
    View aim(double frame, std::int64_t source) const;
};
} // namespace sisu360::reference
