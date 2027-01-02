#pragma once
#include "sisu360/sisu360.hpp"
#include "math.hpp"
#include "reference_grade.cuh"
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
namespace reference {
void configure_color(Info&, bool convert);
Grade cuda_ilog_table(AVBufferRef* device);
}
struct Metadata {
    Info info;
    reference::Grade grade;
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

    // A native pair can be packed in one picture or split across two.
    int picture_count() const {
        const int count = pic[1] ? 2 : 1;
        require(pic[0] && meta && meta->info.tracks == count, "incomplete decoded frame");
        return count;
    }
};
struct FrameAccess {
    static const FrameData& get(const Frame& frame) { return frame.data(); }
};
Surface decoded_surface(const AVFrame&);
void reduce_x4(FrameData&, AVBufferRef* pool);
std::vector<seam::Spot> seam_spots(const Metadata&);
std::shared_ptr<seam::DeviceSamples> cuda_seam_samples(AVBufferRef*, std::span<const seam::Spot>);
void sample_overlap(const FrameData&, std::span<const seam::Spot>, std::span<seam::Pair>,
                    seam::DeviceSamples*);
}
