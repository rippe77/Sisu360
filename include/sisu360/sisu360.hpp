#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace sisu360 {
inline constexpr char version[] = "0.1.0";
// Increment when rendering semantics change, independently of the package version.
inline constexpr int pixel_revision = 17;
struct View {
    int width=1280, height=720;
    double yaw=0, pitch=0, roll=0, fov=90;
    std::string projection="rectilinear", stabilization="camera";
    int bits=8;
    // "cubic" uses Catmull-Rom luma. "bilinear_2x2" averages four projected rays.
    // "reframe" reproduces the fork's 8x8 cells for a reframe seam or MAX EAC.
    std::string interpolation = "bilinear";
};
struct Options {
    std::string layout="auto", backend="cpu", lens="auto";
    std::filesystem::path proxy;
    bool motion = false;
    // Experimental "reframe" matching requires a confirmed bare X4.
    std::string seam = "fixed";
    // Alternative "reframe" orientation requires motion=true.
    std::string orientation = "native";
    // Optional shot boundary for the reference seam. Absolute source PTS.
    // Earlier frames remain readable. Seeking to this frame starts fresh.
    std::optional<int64_t> seam_reset_pts = std::nullopt;
    // Power-of-two X4 reduction applied once per picture before the seam.
    // Use reframe_divisor() with the whole shot to match the reference.
    int reframe_divisor = 1;
    // "selected" updates the reference seam in acquisition order, including
    // repeated or backward seeks. Use a fresh source for each still batch.
    std::string seam_history = "timeline";
    // "none" preserves the recorded curve. "rec709" converts I-Log before exposure.
    std::string color_grade = "none";
    // Request FFmpeg stream discovery during inspect(). open() always probes.
    bool probe_streams = false;
};
struct Info {
    std::string layout, model, color, calibration, backend, fallback, lens;
    bool proxy=false, imu=false;
    int tracks=0, width=0, height=0, num=0, den=0;
    int64_t start_pts=0;
    double fps=0, duration=0;
    std::string firmware, mode, calibration_id;
    std::vector<std::string> capabilities, warnings;
    std::string primaries, transfer, matrix, range;
    int source_bits=0, stream_probes=0;
    // Validated sensor coverage from start_pts, independent of picture integrity.
    // Both are zero until motion is requested and its timeline passes validation.
    int64_t motion_frames=0, motion_step_pts=0;
    // The operator selected this Insta360 profile. Flags alone cannot verify optics.
    bool lens_explicit = false;
    std::string seam = "fixed";
    std::string orientation = "native";
    std::optional<int64_t> seam_reset_pts = std::nullopt;
    // Width and height describe the selected stream before reduction.
    int reframe_divisor = 1;
    std::string seam_history = "timeline";
    // Output interpretation, separate from the source stream and camera tags.
    // Log curves without a standard transfer identifier have empty output tags.
    std::string output_color = "unknown", output_primaries, output_transfer;
    bool ilog_to_rec709 = false;
};
// Choose one X4 reduction for all views of a shot. Use the actual lens
// height of the selected original or proxy. MAX stays at native size.
int reframe_divisor(int lens_height, std::span<const View> views);
struct Image {
    int width, height, bits;
    size_t stride;
    std::vector<uint8_t> pixels;
    uint8_t* data() { return pixels.data(); }
};
struct FrameData;
// Copies retain the same picture. A moved-from frame rejects access until reassigned.
class Frame {
    friend struct FrameAccess;
    std::shared_ptr<const FrameData> data_;
    const FrameData& data() const;
public:
    explicit Frame(std::shared_ptr<const FrameData> data);
    int64_t pts() const;
    double seconds() const;
    const Info& info() const;
    Image render(const View&) const;
    void render_into(const View&, void* dst, size_t stride, size_t bytes) const;
    // One source picture, 1..64 equally weighted reframe views in shutter
    // order. All views share output size, depth, projection and stabilization.
    Image render_exposure(std::span<const View> views) const;
    void render_exposure_into(std::span<const View> views, void* dst, size_t stride,
                              size_t bytes) const;
    // Sample at double the output dimensions and box-average developed codes.
    // The usual size limit also applies to the double-size render.
    Image render_still(std::span<const View> views) const;
    void render_still_into(std::span<const View> views, void* dst, size_t stride,
                           size_t bytes) const;
};
// Serialize access to a source, including close. A frame retains its metadata
// after the source closes. Copy the Source::info() result if needed beyond close.
class Source {
    struct Impl;
    friend class Shot;
    friend Info inspect(const std::filesystem::path&, const Options&);
    std::unique_ptr<Impl> impl_;
public:
    Source(const std::filesystem::path&, const Options&);
    Source(Source&&) noexcept;
    ~Source();
    void close();
    const Info& info() const;
    uint64_t decoded() const;
    // Demuxer seek attempts summed across all video tracks.
    uint64_t seeks() const;
    // Number of successful explicit transfers of decoded hardware frames to host.
    uint64_t downloads() const;
    // Successful overlap measurements, including replay. On CUDA each
    // measurement transfers a bounded sample grid, never a full picture.
    uint64_t seam_updates() const;
    // Cumulative FFmpeg AVIO input bytes including probes, rereads and proxy validation.
    // Excludes separate metadata readers and does not measure physical disk traffic.
    uint64_t demux_bytes() const;
    std::optional<Frame> next();
    std::optional<Frame> seek(double seconds);
    // Absolute presentation timestamp in info().num / info().den seconds per tick.
    std::optional<Frame> seek_pts(int64_t pts);
};
Source open(const std::filesystem::path&, const Options& options={});
// No Source decoder or GPU is started. FFmpeg may probe incomplete headers.
// Options::motion additionally validates the full sensor timeline.
Info inspect(const std::filesystem::path&, const Options& options={});
}
