#pragma once
#include "sisu360/sisu360.hpp"
#include "math.hpp"
#include "seam.hpp"
#include <stdexcept>
#include <array>
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext.h>
}
namespace sisu360 {
class X4Motion;
struct MaxMotion;
using Picture=std::shared_ptr<AVFrame>;
inline Picture picture() {
    AVFrame* p=av_frame_alloc();
    if (!p) throw std::bad_alloc();
    return {p, [](AVFrame* f){av_frame_free(&f);}};
}
inline void check(int result, const char* action) {
    if (result<0) {
        char msg[AV_ERROR_MAX_STRING_SIZE]{};
        av_strerror(result,msg,sizeof msg);
        throw std::runtime_error(std::string(action)+": "+msg);
    }
}
inline void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
// Preserve factory precision until rounding the nearest overlap sample.
// Render jobs retain the portable single-precision lens representation.
using SamplingLens = LensModel<double, std::array<double, 9>>;
struct Metadata {
    Info info;
    Lens lens[2]{};
    SamplingLens sampling_lens[2]{};
    int front=0;
    std::shared_ptr<const X4Motion> motion;
    std::shared_ptr<const MaxMotion> max_motion;
};
bool insta(Metadata&, const std::filesystem::path&, const Options&);
struct FrameData {
    std::shared_ptr<const Metadata> meta;
    Picture pic[2];
    int64_t pts;
    std::shared_ptr<const seam::Result> corrections;
};
struct FrameAccess {
    static const FrameData& get(const Frame& frame) { return frame.data(); }
};
Surface decoded_surface(const AVFrame&);
std::vector<seam::Spot> seam_spots(const Metadata&);
void sample_overlap(const FrameData&, std::span<const seam::Spot>, std::span<seam::Pair>);
}
