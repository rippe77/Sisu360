#pragma once
#include "gpu_profile.hpp"
#include "sisu360/sisu360.hpp"
#include <span>
#include <functional>
#include <stdexcept>
#include <string_view>

namespace sisu360 {
class Shot;
namespace detail {
struct ShotAccess {
    struct DecoderCounts {
        uint64_t seeks, decoded, seam_updates;
    };
    struct StageTimes {
        double decode_s = 0, upload_s = 0, reduction_s = 0, seam_gather_s = 0, seam_solve_s = 0,
               exposure_s = 0;
        GpuProfile gpu;
    };
    using Observer = std::function<void(const Frame&, std::span<const View>)>;
    static void render(Shot&, int, void*, size_t stride, size_t bytes, const Observer&,
                       StageTimes* = nullptr);
    static DecoderCounts decoder_counts(const Shot&);
};
} // namespace detail
// Internal diagnostic for comparing the two optical projections before blending.
void sample_lenses(const Frame&, const View&, std::span<float> samples);
void seam_values(const Frame&, std::span<double> values);
void pose_values(const Frame&, const View&, std::span<double> values);
bool matches_source(const Frame&, std::string_view expected);

// Validate dimensions before either the native or Python caller allocates storage.
inline size_t row_size(const View& v) {
    if (v.width <= 0 || v.width > 16384 || v.height <= 0 || v.height > 16384 ||
        int64_t(v.width) * v.height > 67108864 || (v.bits != 8 && v.bits != 16))
        throw std::invalid_argument("invalid output size or depth");
    return size_t(v.width) * 3 * (v.bits / 8);
}
} // namespace sisu360
