#pragma once
#include "orientation.hpp"
#include <cstdint>
#include <memory>

struct AVFormatContext;
struct AVStream;

namespace sisu360 {
struct MaxMotion {
    std::int64_t ticks = 0;
    bool gyro_weighted = false;
    OrientationTrack track;
    std::int64_t end_pts() const { return std::int64_t(track.size()) * ticks; }
    std::size_t index(std::int64_t pts) const;
    Mat world_to_image(std::int64_t pts, Hold hold) const {
        return track.frame_pose(index(pts), hold);
    }
};

// Inspect the first GPMF packet, or the complete orientation timeline on
// explicit request. Rewind the demuxer before decoding.
std::shared_ptr<const MaxMotion> validate_max(AVFormatContext&, const AVStream& upper,
                                             const AVStream& lower, bool motion);
}
