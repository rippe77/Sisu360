#pragma once
#include "math.hpp"
#include <cstdint>
#include <memory>
#include <vector>

struct AVFormatContext;
struct AVStream;

namespace sisu360 {
struct MaxMotion {
    std::int64_t ticks = 0;
    bool gyro_weighted = false;
    std::vector<Mat> poses;
    std::int64_t end_pts() const { return std::int64_t(poses.size()) * ticks; }
    const Mat& world_to_image(std::int64_t pts) const;
};

// Inspect the first GPMF packet, or the complete orientation timeline on
// explicit request. Rewind the demuxer before decoding.
std::shared_ptr<const MaxMotion> validate_max(AVFormatContext&, const AVStream& upper,
                                             const AVStream& lower, bool motion);
}
