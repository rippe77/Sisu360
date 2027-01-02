#pragma once
#include "sisu360/sisu360.hpp"
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sisu360 {
// Position in output frames, including fractional positions. Ease applies
// to the segment leaving this key and must be "smooth" or "linear".
struct ShotKey {
    double frame = 0, value = 0;
    std::string ease = "smooth";
};

// Video-only reframe shot. Output indices run from zero to duration_frames - 1.
// The default rate 0/1 inherits the source clock. A single time key freezes it.
struct ShotSpec {
    int duration_frames = 0, width = 1920, height = 1080, bits = 16;
    int fps_num = 0, fps_den = 1;
    std::string projection = "rectilinear", stabilization = "world";
    double heading_smoothing_s = 1.2;
    // At least one nonnegative source time in seconds from video start.
    std::vector<ShotKey> source_time_s;
    // Yaw and roll take the shortest turn unless a key exceeds 180 degrees in magnitude.
    std::vector<ShotKey> yaw_deg, pitch_deg, roll_deg;
    // Defaults are 80 degrees of horizontal field and a 180-degree shutter.
    std::vector<ShotKey> horizontal_fov_deg, virtual_shutter_angle_deg;
};

// One equally weighted shutter sample. Consecutive samples may share a picture.
struct ShotSample {
    std::int64_t source_frame;
    View view;
};
namespace detail {
struct ShotAccess;
}
struct DeviceTarget;

// Playback options for a reference shot. X4 requires an explicit bare profile.
struct ShotOptions {
    std::string backend = "cpu", lens = "auto";
    std::filesystem::path proxy;
    // Scale the raster to the reference preview size. Select the input with proxy.
    bool preview = false;
    // Half-open range on the full shot timeline. Seam history starts at this range.
    int start_frame = 0;
    std::optional<int> end_frame = std::nullopt;
    // Overlap one adjacent selected decode with drawing. Retains one
    // extra source picture and joins the worker before returning.
    bool prefetch = false;
    // With backend "cuda", decode on the CPU and upload selected pictures.
    // The default CUDA shot decodes directly into device memory with NVDEC.
    bool software_decode = false;
    // See Options::color_grade. Apply the transform to each shutter sample.
    std::string color_grade = "none";
};

// A video-only shot with its own decoder and the reference seam history.
// Serialize access to each instance. Output index zero is the first frame of the range.
class Shot {
    struct Impl;
    friend struct detail::ShotAccess;
    friend void render_shot_device(Shot&, int, const DeviceTarget&);
    std::unique_ptr<Impl> impl_;
    const Impl& state() const;

  public:
    Shot(const std::filesystem::path&, const ShotSpec&, const ShotOptions& = {});
    Shot(Shot&&) noexcept;
    ~Shot();
    const Info& info() const;
    int frame_count() const;
    std::vector<ShotSample> samples(int output_index) const;
    Image render(int output_index);
    void render_into(int output_index, void* dst, std::size_t stride, std::size_t bytes);
};
} // namespace sisu360
