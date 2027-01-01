#pragma once
#include "orientation_solver.hpp"
#include <cstdint>
#include <memory>

struct AVFormatContext;
struct AVStream;

namespace sisu360 {
struct MaxMotion {
    std::int64_t ticks = 0;
    bool gyro_weighted = false;
    OrientationSolver track;
    std::size_t frames() const {
        return std::visit([](const auto& poses) { return poses.size(); }, track);
    }
    std::int64_t end_pts() const { return std::int64_t(frames()) * ticks; }
    std::size_t index(std::int64_t pts) const;
    Mat world_to_image(std::int64_t pts, Hold hold) const {
        const auto frame = index(pts);
        return std::visit([&](const auto& poses) { return poses.frame_pose(frame, hold); }, track);
    }
    Mat64 world_to_image64(std::int64_t pts, Hold hold) const {
        if (const auto* port = std::get_if<ReferenceOrientation>(&track))
            return port->frame_pose64(index(pts), hold);
        return world_to_image(pts, hold).as<double>();
    }
};

// Inspect the first GPMF packet, or the complete orientation timeline on
// explicit request. Rewind the demuxer before decoding.
std::shared_ptr<const MaxMotion> validate_max(AVFormatContext&, const AVStream& upper,
                                             const AVStream& lower, bool motion, bool reference);
}
