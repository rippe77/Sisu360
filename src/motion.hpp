#pragma once
#include "orientation_solver.hpp"
#include <array>
#include <filesystem>
#include <iosfwd>
#include <limits>
#include <memory>

namespace sisu360 {
struct Info;

struct MotionRecord {
    std::streamoff offset = 0;
    std::uint32_t bytes = 0;
};

// Preserve the exact container rate through motion validation. A guessed or
// rounded display rate is not evidence that the exposure clock matches.
struct X4Rate {
    int num = 0, den = 0;
    bool matches(int n, int d) const {
        return num > 0 && den > 0 && std::int64_t(num) * d == std::int64_t(den) * n;
    }
};

// Original-file offsets. [begin, end) excludes the directory and footer.
struct MotionInput {
    X4Rate rate;
    std::streamoff begin = 0, end = 0;
    MotionRecord imu;
    std::array<MotionRecord, 2> exposures;
    std::uint64_t first_us = 0, raw = 0, g = 0, dps = 0;
    double delay_ms = std::numeric_limits<double>::quiet_NaN();
    double readout_ms = std::numeric_limits<double>::quiet_NaN();
    double lag_s = std::numeric_limits<double>::quiet_NaN();
    bool shared_shutter() const { return exposures[1].offset == 0 && exposures[1].bytes == 0; }
};

// Experimental X4 mode. Load only on explicit request after validating both video clocks.
// The immutable result owns the complete trajectory, with no dependency on open streams.
class X4Motion {
  public:
    struct Timing {
        std::size_t source_frame;
        std::array<double, 2> sensor_s, exposure_s;
        double readout_s;
    };
    static X4Motion read(std::istream& file, const MotionInput&, const Info&, std::int64_t frames);
    bool shared_shutter() const { return shared_; }
    std::int64_t ticks() const { return static_cast<std::int64_t>(ticks_); }
    Timing timing(std::int64_t pts) const;
    double center(std::int64_t pts, int side) const;
    double heading_delta(std::int64_t pts, double offset_s) const;
    void pose_rows(std::int64_t pts, Mat (&rows)[2][17], Hold hold = Hold::world) const;
    void pose_rows(std::int64_t pts, Mat64 (&rows)[2][17], Hold hold = Hold::world) const;

  private:
    struct Exposure {
        double center, duration;
    };
    using Times = std::vector<std::array<Exposure, 2>>;
    X4Motion(std::int64_t start, std::uint64_t ticks, double readout, bool shared, Times times,
             OrientationSolver track);
    std::size_t index(std::int64_t pts) const;
    std::int64_t start_;
    std::uint64_t ticks_;
    double readout_;
    bool shared_;
    Times times_;
    OrientationSolver track_;
};

std::shared_ptr<const X4Motion> read_x4_motion(const std::filesystem::path&, const Info&,
                                               X4Rate, std::int64_t frames, double lag_s);
} // namespace sisu360
