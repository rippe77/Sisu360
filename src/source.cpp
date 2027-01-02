#include "detail.hpp"
#include "legacy.hpp"
#include "motion.hpp"
#include "max.hpp"
#include "exposure.hpp"
#include "output.hpp"
#include "reference_camera.hpp"
#include "reference_normalization.hpp"
#include "reference_plan.hpp"
#ifdef SISU360_CUDA
#include "sisu360/cuda.hpp"
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <utility>
extern "C" {
#include <libavutil/pixdesc.h>
#include <libavutil/spherical.h>
#ifdef SISU360_CUDA
#include <libavutil/hwcontext_cuda.h>
#endif
}

namespace sisu360 {
namespace {
using StageTimes = detail::ShotAccess::StageTimes;

class StageTimer {
    using Clock = std::chrono::steady_clock;
    double* seconds_;
    Clock::time_point start_;

  public:
    explicit StageTimer(double* seconds)
        : seconds_(seconds), start_(seconds ? Clock::now() : Clock::time_point{}) {}
    ~StageTimer() {
        if (seconds_)
            *seconds_ += std::chrono::duration<double>(Clock::now() - start_).count();
    }
};

#ifdef SISU360_CUDA
AVBufferRef* primary_cuda_device() {
    // FFmpeg's AV_CUDA_USE_PRIMARY_CONTEXT requests blocking sync and rejects
    // other flags on an active context. Preserve the caller's scheduling policy.
    static const CUdevice device = [] {
        CUdevice id;
        if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&id, 0) != CUDA_SUCCESS)
            throw std::runtime_error("CUDA device 0 unavailable");
        return id;
    }();
    auto* ref = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_CUDA);
    if (!ref) throw std::runtime_error("cannot allocate FFmpeg CUDA device");
    auto* ctx = reinterpret_cast<AVHWDeviceContext*>(ref->data);
    auto* cuda = static_cast<AVCUDADeviceContext*>(ctx->hwctx);
    if (cuDevicePrimaryCtxRetain(&cuda->cuda_ctx, device) != CUDA_SUCCESS) {
        av_buffer_unref(&ref);
        throw std::runtime_error("cannot retain CUDA primary context");
    }
    // The last frame can outlive the source and be released on a different thread.
    ctx->free = [](AVHWDeviceContext*) { cuDevicePrimaryCtxRelease(device); };
    const int result = av_hwdevice_ctx_init(ref);
    if (result < 0) av_buffer_unref(&ref);
    check(result, "initialize FFmpeg CUDA device");
    return ref;
}
#endif

int64_t start_of(const AVStream* s) { return s->start_time==AV_NOPTS_VALUE?0:s->start_time; }

int64_t add_ticks(int64_t pts, int64_t ticks) {
    require(ticks >= 0 && pts <= std::numeric_limits<int64_t>::max() - ticks,
            "invalid timestamp or duration");
    return pts + ticks;
}

std::optional<int64_t> end_of(const AVStream* s) {
    if (s->duration == AV_NOPTS_VALUE || s->duration == 0) return {};
    return add_ticks(start_of(s), s->duration);
}

struct Track {
    AVFormatContext* format=nullptr;
    AVCodecContext* decoder=nullptr;
    AVPacket* packet=nullptr;
    AVStream* stream=nullptr;
    bool draining=false, device=false, probed=false;
    bool keep_device = false, decoder_failed = false, nvdec_rejected = false;
    uint64_t decoded = 0, downloads = 0, seeks = 0;
    Picture pending;
    int64_t previous = AV_NOPTS_VALUE;
    Track() = default;
    Track(const Track&) = delete;
    Track& operator=(const Track&) = delete;
    ~Track() {
        av_packet_free(&packet);
        avcodec_free_context(&decoder);
        avformat_close_input(&format);
    }
    uint64_t demux_bytes() const {
        return format && format->pb ? static_cast<uint64_t>(format->pb->bytes_read) : 0;
    }
    bool supports_nvdec() const {
        const auto* codec = avcodec_find_decoder(stream->codecpar->codec_id);
        require(codec, "no decoder");
        for (int i = 0; const auto* config = avcodec_get_hw_config(codec, i); ++i) {
            if (config->device_type == AV_HWDEVICE_TYPE_CUDA &&
                config->pix_fmt == AV_PIX_FMT_CUDA &&
                (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX))
                return true;
        }
        return false;
    }
    int inspect(const std::filesystem::path& path, int ordinal, bool headers_only = false) {
        auto filename=path.u8string();
        check(avformat_open_input(&format,reinterpret_cast<const char*>(filename.c_str()),nullptr,nullptr),"open media");
        // The MOV demuxer can defer MPEG-4 dimensions to bitstream parsing.
        // Let FFmpeg probe only incomplete headers during public inspection.
        // MAX candidates need pixel type and color information from HEVC.
        probed = !headers_only;
        for (unsigned j = 0; j < format->nb_streams; ++j) {
            const auto* video = format->streams[j];
            const auto* p = video->codecpar;
            if (p->codec_type == AVMEDIA_TYPE_VIDEO &&
                !(video->disposition & AV_DISPOSITION_ATTACHED_PIC) &&
                (!p->width || !p->height ||
                 (p->codec_id == AV_CODEC_ID_HEVC && p->width == 4096 && p->height == 1344) ||
                 (!video->avg_frame_rate.num && !video->r_frame_rate.num)))
                probed = true;
        }
        if (probed) check(avformat_find_stream_info(format,nullptr),"inspect media");
        int count=0;
        for (unsigned i=0;i<format->nb_streams;++i) {
            AVStream* s=format->streams[i];
            if (s->codecpar->codec_type!=AVMEDIA_TYPE_VIDEO || s->disposition & AV_DISPOSITION_ATTACHED_PIC) continue;
            if (count++==ordinal) stream=s;
        }
        require(stream && stream->time_base.num>0 && stream->time_base.den>0,"missing video track or time base");
        return count;
    }
    void start(AVBufferRef* gpu, bool resident) {
        keep_device = resident;
        const AVCodec* codec=avcodec_find_decoder(stream->codecpar->codec_id);
        require(codec,"no decoder");
        // Keep the previous decoder (and its device reference) alive until a
        // replacement is fully initialized, including when a retry fails.
        auto release = [](AVCodecContext* p) { avcodec_free_context(&p); };
        std::unique_ptr<AVCodecContext, decltype(release)> replacement(avcodec_alloc_context3(codec));
        auto* ctx = replacement.get();
        if (!packet) packet = av_packet_alloc();
        if (!ctx || !packet) throw std::bad_alloc();
        check(avcodec_parameters_to_context(ctx,stream->codecpar),"configure decoder");
        ctx->pkt_timebase=stream->time_base;
        ctx->thread_count=gpu?1:4;
        // Never knowingly deliver a concealed picture as an exact camera instant.
        ctx->err_recognition |= AV_EF_EXPLODE;
        if (gpu) {
            ctx->hw_device_ctx=av_buffer_ref(gpu);
            if (!ctx->hw_device_ctx) throw std::bad_alloc();
            ctx->opaque = this;
            ctx->get_format=[](AVCodecContext* context,const AVPixelFormat* p){
                for (;*p!=AV_PIX_FMT_NONE;++p) if (*p==AV_PIX_FMT_CUDA) return *p;
                // FFmpeg asks again without CUDA if this device cannot
                // initialise the format advertised by the bitstream.
                static_cast<Track*>(context->opaque)->nvdec_rejected = true;
                return AV_PIX_FMT_NONE;
            };
        }
        check(avcodec_open2(ctx,codec,nullptr),"start decoder");
        avcodec_free_context(&decoder);
        decoder = replacement.release();
        device = gpu != nullptr;
        nvdec_rejected = false;
        decoder_failed = false;
    }
    void seek(int64_t pts) {
        pending.reset();
        previous = AV_NOPTS_VALUE;
        ++seeks;
        check(av_seek_frame(format,stream->index,pts,AVSEEK_FLAG_BACKWARD),"seek");
        // Some damaged HEVC parameter sets survive avcodec_flush_buffers and
        // prevent the next clean keyframe from decoding even at the origin.
        if (decoder_failed)
            start(decoder->hw_device_ctx, keep_device);
        else
            avcodec_flush_buffers(decoder);
        av_packet_unref(packet);
        draining=false;
    }
    void check_eof() const {
        auto* io = format->pb;
        if (!io) return;
        if (io->error != AVERROR_EOF) check(io->error, "read packet");
        // A front-indexed MP4 can end on a complete packet boundary. FFmpeg
        // then reports ordinary EOF even though the last sample is missing.
        const int count = avformat_index_get_entries_count(stream);
        if (count <= 0 || !(io->seekable & AVIO_SEEKABLE_NORMAL)) return;
        const auto* last = avformat_index_get_entry(stream, count - 1);
        if (!last || last->pos < 0 || last->size <= 0) return;
        const int64_t bytes = avio_size(io);
        if (bytes >= 0)
            require(last->pos <= bytes - last->size, "truncated indexed video");
    }
    Picture next() try {
        if (pending) return std::exchange(pending, nullptr);
        auto f=picture();
        for (;;) {
            int r=avcodec_receive_frame(decoder,f.get());
            if (!r) {
                require(!(f->flags & AV_FRAME_FLAG_CORRUPT) && !f->decode_error_flags,
                        "corrupt decoded video frame");
                require(f->best_effort_timestamp!=AV_NOPTS_VALUE,"missing video PTS");
                f->pts=f->best_effort_timestamp;
                if (f->chroma_location == AVCHROMA_LOC_UNSPECIFIED)
                    f->chroma_location = stream->codecpar->chroma_location;
                require(f->pts > previous, "non-increasing video PTS");
                require(f->duration >= 0, "negative frame duration");
                previous = f->pts;
                ++decoded;
                require(!device || f->format==AV_PIX_FMT_CUDA,"NVDEC unavailable for codec");
                if (device && !keep_device) {
                    auto host=picture();
                    check(av_hwframe_transfer_data(host.get(),f.get(),0),"download decoded surface");
                    ++downloads;
                    check(av_frame_copy_props(host.get(),f.get()),"copy surface properties");
                    return host;
                }
                return f;
            }
            if (r==AVERROR_EOF) return {};
            if (r!=AVERROR(EAGAIN)) check(r,"decode");
            if (draining) throw std::runtime_error("decoder stalled at EOF");
            do {
                av_packet_unref(packet);
                r=av_read_frame(format,packet);
                if (r==AVERROR_EOF) {draining=true;break;}
                check(r,"read packet");
            } while (packet->stream_index!=stream->index);
            require(draining || !(packet->flags & AV_PKT_FLAG_CORRUPT), "corrupt video packet");
            check(avcodec_send_packet(decoder,draining?nullptr:packet),"submit packet");
            av_packet_unref(packet);
        }
    } catch (...) {
        decoder_failed = true;
        throw;
    }

    // Seek each track separately. The keyframe intervals can differ, but both
    // tracks must select the same presentation instant before returning a pair.
    Picture select(int64_t target) {
        int64_t anchor = target;
        seek(anchor);
        auto current = next();
        // A decode-order index can land beyond the target near a B-frame
        // boundary. Back up to the preceding keyframe before scanning forward.
        while (current && current->pts > target && anchor > start_of(stream)) {
            const auto* key = avformat_index_get_entry_from_timestamp(
                stream, anchor, AVSEEK_FLAG_BACKWARD);
            anchor = key && key->timestamp > start_of(stream) && key->timestamp <= anchor
                         ? key->timestamp - 1
                         : start_of(stream);
            seek(anchor);
            current = next();
        }
        if (!current) return {};
        require(current->pts <= target, "missing video at seek target");
        while (current->pts < target) {
            auto following = next();
            if (!following) {
                // Lookahead may reach a damaged tail while the requested
                // instant still lies inside the last complete picture.
                if (current->duration > 0 && target < add_ticks(current->pts, current->duration))
                    return current;
                if (!end_of(stream)) {
                    require(current->duration > 0, "unknown final frame duration");
                    return {};
                }
                // A VFR stream can declare a longer final presentation
                // interval than the decoder reports. read() bounds it.
                check_eof();
                return current;
            }
            if (following->pts > target) {
                require(!current->duration || target < add_ticks(current->pts, current->duration),
                        "gap in video timestamps");
                pending = std::move(following);
                break;
            }
            current = std::move(following);
        }
        return current;
    }
};

void color_info(Info& i, const AVCodecParameters& p) {
    auto label = [](const char* name) { return name ? name : "unknown"; };
    i.primaries = label(av_color_primaries_name(p.color_primaries));
    i.transfer = label(av_color_transfer_name(p.color_trc));
    i.matrix = label(av_color_space_name(p.color_space));
    i.range = label(av_color_range_name(p.color_range));
    if (const auto* desc = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(p.format)))
        i.source_bits = desc->comp[0].depth;
    else
        i.source_bits = p.bits_per_raw_sample;
}

bool equirectangular(const AVCodecParameters& p) {
    const auto* side = av_packet_side_data_get(p.coded_side_data, p.nb_coded_side_data,
                                               AV_PKT_DATA_SPHERICAL);
    if (!side) return false;
    require(side->size >= sizeof(AVSphericalMapping), "incomplete spherical projection");
    const auto& mapping = *reinterpret_cast<const AVSphericalMapping*>(side->data);
    require(mapping.projection == AV_SPHERICAL_EQUIRECTANGULAR, "unsupported spherical projection");
    require(!mapping.yaw && !mapping.pitch && !mapping.roll, "rotated spherical projection");
    return true;
}

// Bound the probe independently of recording length. Sort presentation times
// because the proxy and original can use different B-frame reorder depths.
using Sample = std::vector<int64_t>;
std::array<Sample, 2> sample_clocks(Track& track, int count) {
    std::array<Sample, 2> samples;
    track.packet = av_packet_alloc();
    if (!track.packet) throw std::bad_alloc();
    for (int n = 0; n < 512; ++n) {
        int result = av_read_frame(track.format, track.packet);
        if (result == AVERROR_EOF) break;
        check(result, "check video clock");
        const auto* stream = track.format->streams[track.packet->stream_index];
        if (stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
            !(stream->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
            require(track.packet->pts != AV_NOPTS_VALUE, "missing sample PTS");
            auto& sample = samples[stream == track.stream ? 0 : 1];
            if (sample.size() < 16) sample.push_back(track.packet->pts);
        }
        av_packet_unref(track.packet);
        if (samples[0].size() == 16 && (count == 1 || samples[1].size() == 16)) break;
    }
    av_packet_free(&track.packet);
    for (int k = 0; k < count; ++k) {
        auto& sample = samples[k];
        require(!sample.empty(), "missing video samples");
        std::sort(sample.begin(), sample.end());
        if (sample.size() > 8) sample.resize(8);
        require(std::adjacent_find(sample.begin(), sample.end()) == sample.end(),
                "duplicate sample PTS");
    }
    return samples;
}

std::string_view legacy_clock(const Track& track) {
    const auto* s = track.stream;
    const auto* p = s->codecpar;
    const auto* creation = av_dict_get(track.format->metadata, "creation_time", nullptr, 0);
    require(p->width > 0 && p->width <= 16384 && p->height > 0 && p->height <= 16384 &&
                s->start_time != AV_NOPTS_VALUE && s->duration > 0 && s->nb_frames > 0 &&
                s->avg_frame_rate.num > 0 && s->avg_frame_rate.den > 0 &&
                creation && creation->value && *creation->value,
            "incomplete legacy stream identity");
    return creation->value;
}

void inspect_legacy(Info& info, const std::filesystem::path& path, const Options& opt,
                    Track& selected) {
    require(opt.layout == "auto" || opt.layout == info.layout, "layout mismatch");
    require(info.tracks == 1, "ambiguous legacy stream selection");
    Track original;
    if (info.proxy) {
        require(original.inspect(path, 0, true) == 1, "ambiguous legacy original");
        info.stream_probes += original.probed;
    }
    Track& primary = info.proxy ? original : selected;
    const auto creation = legacy_clock(primary);
    const auto* s = primary.stream;
    const auto* p = s->codecpar;
    const bool split = p->width == p->height;
    require(split || p->width == 2 * p->height, "invalid legacy projection shape");
    const auto pts = sample_clocks(primary, 1)[0];
    require(pts.front() == s->start_time, "legacy clock origin mismatch");
    const auto compare = [&](Track& other, bool proxy) {
        const auto* t = other.stream;
        const auto* q = t->codecpar;
        require(legacy_clock(other) == creation &&
                    av_cmp_q(s->time_base, t->time_base) == 0 &&
                    av_cmp_q(s->avg_frame_rate, t->avg_frame_rate) == 0 &&
                    s->start_time == t->start_time && s->duration == t->duration &&
                    s->nb_frames == t->nb_frames && pts == sample_clocks(other, 1)[0],
                "legacy capture clock mismatch");
        if (proxy)
            require(q->width == 2 * q->height && q->height < p->height,
                    "invalid legacy proxy shape");
        else
            require(p->width == q->width && p->height == q->height && p->codec_id == q->codec_id,
                    "legacy lens streams differ");
    };
    if (split) {
        Track rear;
        require(rear.inspect(legacy::secondary(path), 0, true) == 1, "ambiguous secondary lens");
        info.stream_probes += rear.probed;
        compare(rear, false);
        if (!info.proxy)
            info.tracks = 2;
    }
    if (info.proxy) {
        legacy::check_proxy_name(path, opt.proxy, split);
        compare(selected, true);
    }
    info.warnings.emplace_back("X3 inspection only. Initial timing sampled. "
                               "Optics, motion and rendering unverified.");
    if (p->height == 1472 && av_q2d(s->avg_frame_rate) >= 99)
        info.warnings.emplace_back("X3 3K high frame rate. A lens may lag by one frame.");
}

// A dynamic FFmpeg pool lets each retained device picture outlive its source.
std::shared_ptr<AVBufferRef> make_cuda_pool(AVBufferRef* device, int width, int height,
                                           AVPixelFormat format) {
    auto pool = std::shared_ptr<AVBufferRef>(av_hwframe_ctx_alloc(device),
                                             [](AVBufferRef* ref) { av_buffer_unref(&ref); });
    if (!pool)
        throw std::bad_alloc();
    auto* config = reinterpret_cast<AVHWFramesContext*>(pool->data);
    config->format = AV_PIX_FMT_CUDA;
    config->sw_format = format;
    config->width = width;
    config->height = height;
    check(av_hwframe_ctx_init(pool.get()), "create CUDA frame pool");
    return pool;
}
} // namespace

struct Source::Impl {
    std::shared_ptr<Metadata> m=std::make_shared<Metadata>();
    Track tracks[2];
    uint64_t validation_bytes = 0;
    // Enforce a limit before advancing either decoder. Retained frames own
    // their surfaces independently and can still be rendered after close.
    std::array<std::weak_ptr<const FrameData>, 8> resident_frames;
    std::weak_ptr<const FrameData> last_frame;
    std::optional<int64_t> last_pts;
    using Snapshot = std::shared_ptr<const seam::Result>;
    std::map<int64_t, Snapshot> checkpoints;
    Snapshot previous_seam;
    std::optional<int64_t> previous_seam_pts;
    std::vector<seam::Spot> spots;
    std::vector<seam::Pair> overlap;
    std::shared_ptr<seam::DeviceSamples> device_overlap;
    std::shared_ptr<AVBufferRef> reduction_pool, upload_pool;
    std::optional<ReferenceNormalization> normalization;
    uint64_t updates = 0;
    bool ended=false;
    bool try_initial_nvdec = false;
    std::optional<reference::ShotPlan> shot;
    std::vector<int64_t> selected;

    struct ShotRequest {
        const ShotSpec& spec;
        const ShotOptions& options;
    };

    void prepare_shot(const ShotSpec& spec, const ShotOptions& options) {
        auto& info = m->info;
        require(spec.stabilization != "camera_heading" || spec.heading_smoothing_s == 1.2,
                "reference shot heading smoothing must be 1.2 seconds");
        shot.emplace(spec, info, [this](int64_t index, double offset) {
            double change;
            if (m->motion) {
                change = m->motion->heading_delta(shot_pts(index), offset);
            } else {
                const auto& track = std::get<ReferenceOrientation>(m->max_motion->track);
                const double centre = double(index) / m->info.fps;
                change = track.held_heading(centre + offset) - track.held_heading(centre);
            }
            return change * 180 / pi64;
        }, options);

        double finest = 0;
        View finest_view;
        for (int out = 0; out < shot->frame_count(); ++out) {
            int64_t previous = -1;
            for (const auto& sample : shot->samples(out)) {
                if (sample.source_frame == previous)
                    continue;
                previous = sample.source_frame;
                require(selected.empty() || previous >= selected.back(),
                        "shot exposures select a source picture out of order");
                if (selected.empty() || previous != selected.back())
                    selected.push_back(previous);
                if (info.layout == "insta") {
                    const double focal = reference::focal(sample.view);
                    if (focal > finest) {
                        finest = focal;
                        finest_view = sample.view;
                    }
                }
            }
        }
        if (info.layout == "insta") {
            const int divisor = reframe_divisor(info.height, {&finest_view, 1});
            info.reframe_divisor = divisor;
            const auto scale = [divisor]<class T, class R>(LensModel<T, R>& lens) {
                const T shift = (T(1) / divisor - 1) / 2;
                lens.fx /= divisor;
                lens.fy /= divisor;
                lens.cx = lens.cx / divisor + shift;
                lens.cy = lens.cy / divisor + shift;
            };
            for (int k = 0; k < 2; ++k) {
                scale(m->lens[k]);
                scale(m->sampling_lens[k]);
            }
        }
    }

    int64_t shot_pts(int64_t index) const {
        // ShotPlan validated the full motion clock before requesting an index.
        const auto& info = m->info;
        require(index >= 0 && index < info.motion_frames, "shot index outside motion coverage");
        return add_ticks(info.start_pts, index * info.motion_step_pts);
    }

    Impl(const std::filesystem::path& path, const Options& opt, bool headers_only = false,
         std::optional<ShotRequest> request = std::nullopt) {
        Info& i=m->info;
        require(opt.color_grade == "none" || opt.color_grade == "rec709", "unknown color grade");
        const bool resident = opt.backend == "cuda";
        const bool software_decode = request && request->options.software_decode;
        require(!software_decode || resident, "software_decode requires CUDA rendering");
        require(opt.backend=="cpu" || opt.backend=="auto" || opt.backend=="nvdec" || resident,"unknown backend");
        require(opt.lens=="auto" || opt.lens=="bare" || opt.lens=="guard" || opt.lens=="nd","unknown lens profile");
        require(opt.seam == "fixed" || opt.seam == "reframe", "unknown seam mode");
        i.seam = opt.seam;
        require(opt.seam_history == "timeline" || opt.seam_history == "selected",
                "unknown seam history");
        require(opt.seam_history != "selected" || (i.seam == "reframe" && !opt.seam_reset_pts),
                "selected seam history requires reframe seam without a reset PTS");
        i.seam_history = opt.seam_history;
        int divisor = opt.reframe_divisor;
        require(divisor > 0 && divisor <= 128 && (divisor & (divisor - 1)) == 0,
                "invalid X4 reduction divisor");
        require(divisor == 1 || i.seam == "reframe", "reduction requires reframe seam");
        i.reframe_divisor = divisor;
        require(!opt.seam_reset_pts || i.seam == "reframe", "seam reset requires reframe seam");
        i.seam_reset_pts = opt.seam_reset_pts;
        const bool reference = opt.orientation == "reframe";
        require(reference || opt.orientation == "native", "unknown orientation mode");
        require(!reference || opt.motion, "reframe orientation requires motion");
        i.orientation = opt.orientation;
        i.proxy=!opt.proxy.empty();
        const bool quick_inspection = headers_only && !opt.probe_streams;
        i.tracks=tracks[0].inspect(i.proxy?opt.proxy:path,0,quick_inspection);
        i.stream_probes = tracks[0].probed;
        auto s=tracks[0].stream;
        color_info(i, *s->codecpar);
        i.width=s->codecpar->width;
        i.height=s->codecpar->height;
        require(i.width>0 && i.width<=16384 && i.height>0 && i.height<=16384,"invalid dimensions");
        // The fork halves only sides divisible by 32 on every step.
        require(divisor == 1 || i.height % (16 * divisor) == 0, "invalid lens reduction divisor");
        i.num=s->time_base.num; i.den=s->time_base.den;
        i.start_pts=start_of(s);
        i.fps=av_q2d(av_guess_frame_rate(tracks[0].format,s,nullptr));
        if (!(i.fps > 0)) i.fps = av_q2d(s->avg_frame_rate);
        require(std::isfinite(i.fps) && i.fps>0,"unknown frame rate");
        i.duration = end_of(s) ? s->duration * av_q2d(s->time_base) : 0;
        bool native_profile = true;
        bool x4_motion_profile = false;
        const X4Rate rate{s->avg_frame_rate.num, s->avg_frame_rate.den};
        if (insta(*m,path,opt)) {
            if (i.model == "Insta360 X3") {
                require(opt.seam == "fixed", "reference seam requires X4");
                require(headers_only, "X3 is inspection-only");
                require(!opt.motion, "unverified motion profile");
                inspect_legacy(i, path, opt, tracks[0]);
                reference::configure_color(i, opt.color_grade == "rec709");
                return;
            }
            require((i.tracks==2 && i.width==i.height) || (i.tracks==1 && i.width==2*i.height),"unknown native lens layout");
            if (i.proxy) {
                Track original;
                int n=original.inspect(path,0,true);
                i.stream_probes += original.probed;
                auto o=original.stream;
                native_profile = o->codecpar->width == 3840 && o->codecpar->codec_id == AV_CODEC_ID_HEVC;
                require(n==2 && o->codecpar->width>0 && o->codecpar->width==o->codecpar->height && i.tracks==1 &&
                        o->nb_frames>0 && o->nb_frames==s->nb_frames &&
                        av_cmp_q(o->time_base,s->time_base)==0 && start_of(o)==i.start_pts &&
                        o->duration==s->duration && av_cmp_q(o->avg_frame_rate,s->avg_frame_rate)==0,
                        "proxy timeline mismatch");
                for (unsigned j = 0; j < original.format->nb_streams; ++j) {
                    const auto* other = original.format->streams[j];
                    if (other == o || other->codecpar->codec_type != AVMEDIA_TYPE_VIDEO ||
                        (other->disposition & AV_DISPOSITION_ATTACHED_PIC)) continue;
                    require(other->codecpar->width == o->codecpar->width &&
                            other->codecpar->height == o->codecpar->height &&
                            other->codecpar->codec_id == o->codecpar->codec_id &&
                            av_cmp_q(other->time_base, o->time_base) == 0 &&
                            start_of(other) == start_of(o) && other->duration == o->duration &&
                            other->nb_frames == o->nb_frames &&
                            av_cmp_q(other->avg_frame_rate, o->avg_frame_rate) == 0,
                            "proxy original tracks differ");
                }
                auto native = sample_clocks(original, 2);
                // This additional reader closes as soon as the proxy is validated.
                validation_bytes = original.demux_bytes();
                auto packed = sample_clocks(tracks[0], 1);
                require(native[0] == native[1] && native[0] == packed[0], "proxy sample PTS mismatch");
                if (!headers_only)
                    check(av_seek_frame(tracks[0].format, s->index, i.start_pts, AVSEEK_FLAG_BACKWARD),
                          "rewind verified proxy");
            }
        } else {
            require(!i.proxy,"proxy requires verified original calibration");
            if (i.tracks==2 && i.width==4096 && i.height==1344 && s->codecpar->codec_id==AV_CODEC_ID_HEVC) {
                i.layout="max_eac";
            } else {
                bool spherical = equirectangular(*s->codecpar);
                require(i.tracks==1 && i.width==2*i.height && (opt.layout=="equirect" || spherical),"unrecognized recording (explicit equirect required for untagged 2:1)");
                i.layout="equirect";
            }
        }
        require(opt.layout=="auto" || opt.layout==i.layout,"layout mismatch");
        if (request && i.layout == "max_eac")
            i.seam = "fixed";
        if (i.seam == "reframe") {
            require(i.layout == "insta" && i.model == "Insta360 X4" && opt.lens == "bare",
                    "reference seam requires explicit bare X4 profile");
            i.warnings.emplace_back("Experimental reference seam. Seeks may replay earlier pictures.");
        }
        if (i.tracks==2) {
            tracks[1].inspect(path,1,quick_inspection);
            i.stream_probes += tracks[1].probed;
            auto t=tracks[1].stream;
            require(s->codecpar->codec_id==t->codecpar->codec_id && t->codecpar->width==i.width && t->codecpar->height==i.height &&
                    av_compare_ts(i.start_pts, s->time_base, start_of(t), t->time_base) == 0,
                    "incompatible camera tracks");
            if (end_of(t) && (!end_of(s) ||
                    av_compare_ts(t->duration, t->time_base, s->duration, s->time_base) < 0))
                i.duration = t->duration * av_q2d(t->time_base);
        }
        if (i.layout == "equirect") {
            i.mode = "stitched";
            i.capabilities.emplace_back("camera");
        } else if (i.layout == "max_eac") {
            require(!request || opt.lens == "auto", "GoPro MAX requires the auto lens profile");
            m->max_motion = validate_max(*tracks[0].format, *s, *tracks[1].stream, opt.motion,
                                         reference);
            if (!headers_only)
                check(av_seek_frame(tracks[0].format, s->index, i.start_pts, AVSEEK_FLAG_BACKWARD),
                      "rewind MAX strip");
            i.model = "GoPro MAX";
            if (m->max_motion) {
                i.imu = true;
                i.motion_frames = static_cast<int64_t>(m->max_motion->frames());
                i.motion_step_pts = m->max_motion->ticks;
                i.warnings.emplace_back("Experimental MAX stabilization. Sensor alignment unverified.");
                if (!m->max_motion->gyro_weighted)
                    i.warnings.emplace_back("No MAX gyro data. Gravity is weighted uniformly.");
                if (m->max_motion->frames() <
                    size_t(std::min(s->nb_frames, tracks[1].stream->nb_frames))) {
                    i.duration = m->max_motion->end_pts() * double(i.num) / i.den;
                    i.warnings.emplace_back("Last MAX frame omitted because it lacks orientation.");
                }
            } else {
                i.warnings.emplace_back("Experimental MAX layout. Only initial metadata checked. Orientation unverified.");
            }
        } else {
            // Reversed tracks are tested on synthetic originals only. The packed
            // proxy order and motion timing have no evidence for that variant.
            const bool bare_x4 = i.model == "Insta360 X4" && i.mode == "standard" && i.lens == "bare";
            const bool observed_order = m->front == 1;
            if (!headers_only && !opt.motion)
                require(bare_x4 && (observed_order || (i.tracks == 2 && opt.lens == "bare")),
                        "unverified camera, lens or track profile");
            const bool x4 = native_profile && bare_x4 && observed_order &&
                            ((i.proxy && i.width == 1664 && s->codecpar->codec_id == AV_CODEC_ID_H264) ||
                             (i.tracks == 2 && i.width == 3840 && s->codecpar->codec_id == AV_CODEC_ID_HEVC));
            const bool known = x4 && rate.matches(30'000, 1001);
            // The 24 fps clock is experimental. Never infer a bare lens for it
            // from camera flags or advertise new capabilities at inspection.
            x4_motion_profile = known || (x4 && rate.matches(24, 1) && opt.lens == "bare");
            if ((known || (opt.motion && x4_motion_profile)) && !i.proxy) {
                auto samples = sample_clocks(tracks[0], 2);
                require(av_cmp_q(s->time_base, tracks[1].stream->time_base) == 0 &&
                        samples[0] == samples[1], "lens sample PTS mismatch");
                if (!headers_only)
                    check(av_seek_frame(tracks[0].format, s->index, i.start_pts, AVSEEK_FLAG_BACKWARD),
                          "rewind verified track");
            }
            if (known) i.capabilities.emplace_back("camera");
            i.warnings.emplace_back(known ? "Experimental camera view. Only initial timing sampled."
                                          : "Unverified model, mode, rate, lens or layout.");
        }
        if (opt.motion && !m->max_motion) {
            require(!reference || opt.lens == "bare",
                    "reframe orientation requires explicit bare X4 lenses");
            require(x4_motion_profile, "unverified motion profile");
            if (i.tracks == 2) {
                const auto* other = tracks[1].stream;
                require(s->nb_frames == other->nb_frames && s->duration == other->duration &&
                            av_cmp_q(s->avg_frame_rate, other->avg_frame_rate) == 0,
                        "motion requires matched lens clocks");
            }
            // Experimental lag from the reference renderer. X4 timing is not verified.
            m->motion = read_x4_motion(path, i, rate, s->nb_frames, .0005);
            i.motion_frames = s->nb_frames;
            i.motion_step_pts = m->motion->ticks();
            if (rate.matches(24, 1))
                i.warnings.emplace_back("Experimental X4 24 fps motion. Timing and geometry unverified.");
            i.imu = true;
            i.warnings.emplace_back("Experimental stabilization. X4 sensor lag unverified.");
            if (m->motion->shared_shutter())
                i.warnings.emplace_back("Experimental common shutter. No separate rear exposure table.");
        }
        if (i.seam_reset_pts) {
            const auto reset = *i.seam_reset_pts;
            require(seek_ticks(reset).has_value(), "seam reset outside source");
            // Header inspection never decodes. A VFR source can confirm the
            // exact picture only when a read reaches the requested boundary.
            if (i.motion_step_pts > 0) {
                const auto elapsed = uint64_t(reset) - uint64_t(i.start_pts);
                require(elapsed % uint64_t(i.motion_step_pts) == 0,
                        "seam reset requires exact frame PTS");
                require(elapsed / uint64_t(i.motion_step_pts) < uint64_t(i.motion_frames),
                        "seam reset outside motion timeline");
            }
        }
        reference::configure_color(i, opt.color_grade == "rec709");
        if (headers_only) return;
        if (request) {
            prepare_shot(request->spec, request->options);
            divisor = i.reframe_divisor;
        }
        const bool fast_color = i.matrix == "bt709" && (i.range == "tv" || i.range == "pc");
        if ((x4_motion_profile || i.color == "I_Log") && i.seam == "reframe" && !fast_color) {
            normalization.emplace();
            i.warnings.emplace_back("X4 reference color normalization uses FFmpeg host filters.");
        } else if (divisor > 1) {
            require(fast_color, "X4 reduction requires BT.709 matrix and range metadata");
        }
        if (i.seam == "reframe") {
            spots = seam_spots(*m);
            overlap.resize(seam::count);
        }
        AVBufferRef* device=nullptr;
        if (opt.backend != "cpu" && !software_decode &&
            !std::all_of(tracks, tracks + i.tracks, [](const Track& track) {
                return track.supports_nvdec();
            })) {
            require(opt.backend == "auto", "NVDEC unavailable for video codec");
            i.fallback = "NVDEC unavailable for video codec";
        } else if (resident) {
#ifdef SISU360_CUDA
            device = primary_cuda_device();
#else
            throw std::invalid_argument("CUDA projection was disabled at build time");
#endif
        } else if (opt.backend!="cpu") {
            int result=av_hwdevice_ctx_create(&device,AV_HWDEVICE_TYPE_CUDA,nullptr,nullptr,0);
            if (opt.backend=="nvdec") check(result,"NVDEC device");
            if (result<0) i.fallback="CUDA device unavailable";
        }
        i.backend=resident?"cuda":(device?"nvdec":"cpu");
        try_initial_nvdec = device && opt.backend == "auto";
        try {
#ifdef SISU360_CUDA
            if (resident && !spots.empty())
                device_overlap = cuda_seam_samples(device, spots);
#endif
            if (i.ilog_to_rec709) {
#ifdef SISU360_CUDA
                if (resident)
                    m->grade = reference::cuda_ilog_table(device);
                else
#endif
                    m->grade = reference::ilog_table();
            }
            if (resident && (divisor > 1 || normalization))
                reduction_pool = make_cuda_pool(device, i.width / divisor, i.height / divisor,
                                                AV_PIX_FMT_P010LE);
            if (software_decode && !normalization) {
                auto format = static_cast<AVPixelFormat>(tracks[0].stream->codecpar->format);
                if (format == AV_PIX_FMT_YUVJ420P)
                    format = AV_PIX_FMT_YUV420P;
                require(format == AV_PIX_FMT_YUV420P || format == AV_PIX_FMT_NV12 ||
                            format == AV_PIX_FMT_P010LE,
                        "unsupported software upload format");
                upload_pool = make_cuda_pool(device, i.width, i.height, format);
            }
            for (int k = 0; k < i.tracks; ++k)
                tracks[k].start(software_decode ? nullptr : device, resident);
        } catch (...) {
            av_buffer_unref(&device);
            throw;
        }
        av_buffer_unref(&device);
    }
    using Ticks = std::array<int64_t, 2>;
    std::optional<Ticks> seek_ticks(int64_t target) const {
        const auto base = tracks[0].stream->time_base;
        Ticks ticks{};
        if (target < m->info.start_pts) return {};
        if (m->max_motion && target >= m->max_motion->end_pts()) return {};
        for (int k = 0; k < m->info.tracks; ++k) {
            const auto* stream = tracks[k].stream;
            ticks[k] = av_rescale_q_rnd(target, base, stream->time_base, AV_ROUND_DOWN);
            const auto end = end_of(stream);
            if (ticks[k] < start_of(stream) || (end && ticks[k] >= *end)) return {};
        }
        return ticks;
    }

    std::shared_ptr<FrameData> read_pair(std::optional<Ticks> target = {}) {
        if (!std::exchange(try_initial_nvdec, false))
            return decode_pair(target);
        try {
            return decode_pair(target);
        } catch (const std::runtime_error&) {
            // Retry only failed initial format negotiation, never ordinary
            // decode errors or a backend change after publishing a frame.
            if (std::none_of(tracks, tracks + m->info.tracks,
                             [](const Track& track) { return track.nvdec_rejected; }))
                throw;
            // A second-track failure can leave the first decoder ahead.
            // Restart both on the same request before applying seam history.
            for (int k = 0; k < m->info.tracks; ++k) {
                tracks[k].start(nullptr, false);
                if (!target)
                    tracks[k].seek(start_of(tracks[k].stream));
            }
            m->info.backend = "cpu";
            m->info.fallback = "NVDEC rejected initial video format";
            return decode_pair(target);
        }
    }

    std::shared_ptr<FrameData> decode_pair(std::optional<Ticks> target) {
        const auto base = tracks[0].stream->time_base;
        auto d=std::make_shared<FrameData>();
        d->meta=m;
        // Each track owns its demuxer, decoder, lookahead and counters. Bound the
        // overlap to this request. The future joins the other decoder even if
        // the first one throws, so no work can outlive read() or race a new seek.
        const auto read_track = [&](int k) {
            auto frame = target ? tracks[k].select((*target)[k]) : tracks[k].next();
            if (!frame) tracks[k].check_eof();
            return frame;
        };
        std::future<Picture> second;
        // Software decoders already use frame threads while advancing.
        // Overlap their independent keyframe prerolls only on a seek.
        if (m->info.tracks == 2 &&
            ((m->info.backend == "cuda" && tracks[0].device) || (target && !tracks[0].device)))
            second = std::async(read_track, 1);
        d->pic[0] = read_track(0);
        // Check both tracks even at EOF. The shorter lens may have ended
        // cleanly while the other decoder encountered an invalid picture.
        if (m->info.tracks == 2)
            d->pic[1] = second.valid() ? second.get() : read_track(1);
        if (!d->pic[0] || (m->info.tracks == 2 && !d->pic[1])) return {};
        d->pts = d->pic[0]->pts;
        if (m->info.tracks == 2) {
            require(av_compare_ts(d->pts, base, d->pic[1]->pts, tracks[1].stream->time_base) == 0,
                    "lens timestamp mismatch");
            if (m->front) std::swap(d->pic[0], d->pic[1]);
        }
        return d;
    }

    static constexpr int max_forward_steps = 4;
    static constexpr int max_still_steps = 8;

    std::shared_ptr<FrameData> read_forward_exact(int64_t before, int64_t step, int count) {
        std::shared_ptr<FrameData> current;
        auto expected = before;
        for (int i = 0; i < count; ++i) {
            expected = add_ticks(expected, step);
            current.reset();
            current = read_pair();
            if (!current || current->pts != expected)
                return {};
        }
        return current;
    }

    Frame shot_picture(int64_t index, std::optional<int64_t> previous, StageTimes* timing) {
        const auto pts = shot_pts(index);
        const auto ticks = seek_ticks(pts);
        require(ticks.has_value(), "shot exposure outside video timeline");
        std::shared_ptr<FrameData> picture;
        // Keep short forward retimes in the current decoder. Bound the work
        // independently of the size of the file and of its keyframe interval.
        // Discard the skipped pictures without updating the shot's seam.
        {
            const StageTimer decoding(timing ? &timing->decode_s : nullptr);
            if (previous && index - *previous <= max_forward_steps)
                picture = read_forward_exact(shot_pts(*previous), m->info.motion_step_pts,
                                             int(index - *previous));
            else
                picture = read_pair(ticks);
        }
        require(picture && picture->pts == pts, "missing exact source picture for shot exposure");
        if (upload_pool) {
            const StageTimer transfer(timing ? &timing->upload_s : nullptr);
            upload(*picture, upload_pool.get());
        }
        if (!spots.empty())
            correct(*picture, timing);
        return Frame(std::move(picture));
    }

    std::shared_ptr<const seam::Result> solve_corrections(const FrameData& data,
                                                         const seam::Result* previous,
                                                         double settle_frames, StageTimes* timing) {
        {
            const StageTimer gathering(timing ? &timing->seam_gather_s : nullptr);
            sample_overlap(data, spots, overlap, device_overlap.get());
        }
        const StageTimer solving(timing ? &timing->seam_solve_s : nullptr);
        return std::make_shared<const seam::Result>(seam::compare(overlap, previous, settle_frames));
    }

    void upload(FrameData& data, AVBufferRef* pool) const {
        const auto* config = reinterpret_cast<const AVHWFramesContext*>(pool->data);
        const int count = data.picture_count();
        for (int k = 0; k < count; ++k) {
            auto& host = *data.pic[k];
            // YUVJ420P stores the same planes as YUV420P with full-range codes.
            if (host.format == AV_PIX_FMT_YUVJ420P) {
                host.format = AV_PIX_FMT_YUV420P;
                host.color_range = AVCOL_RANGE_JPEG;
            }
            require(host.width == config->width && host.height == config->height &&
                        host.format == config->sw_format,
                    "software upload dimensions or format changed");
            auto device = picture();
            check(av_hwframe_get_buffer(pool, device.get(), 0), "allocate CUDA picture");
            check(av_hwframe_transfer_data(device.get(), &host, 0), "upload software picture");
            check(av_frame_copy_props(device.get(), &host), "copy uploaded picture properties");
            data.pic[k] = std::move(device);
        }
    }

    void normalize(FrameData& data, ReferenceNormalization& converter) {
        const int count = data.picture_count();
        if (data.pic[0]->format == AV_PIX_FMT_CUDA) {
            auto download = [&](Picture& input, Track& track) {
                auto host = picture();
                check(av_hwframe_transfer_data(host.get(), input.get(), 0), "download X4 color input");
                ++track.downloads;
                check(av_frame_copy_props(host.get(), input.get()), "copy X4 color properties");
                input = std::move(host);
            };
            // Pictures are in logical lens order, counters in decoder order.
            download(data.pic[0], tracks[count == 2 ? m->front : 0]);
            if (count == 2)
                download(data.pic[1], tracks[1 ^ m->front]);
        }
        converter.convert(data);
        if (reduction_pool)
            upload(data, reduction_pool.get());
    }

    void correct(FrameData& data, StageTimes* timing = nullptr) {
        // Leave unobserved decoder lookahead untouched. A checkpoint holds
        // only the seam state, so its picture also needs reducing on a seek.
        if (normalization || m->info.reframe_divisor > 1) {
            const StageTimer reduction(timing ? &timing->reduction_s : nullptr);
            if (normalization)
                normalize(data, *normalization);
            else
                reduce_x4(data, reduction_pool.get());
        }
        if (m->info.seam_history == "selected") {
            previous_seam = data.corrections = solve_corrections(data, previous_seam.get(), 1., timing);
            ++updates;
            return;
        }
        const auto reset = m->info.seam_reset_pts;
        auto known = checkpoints.find(data.pts);
        if (known == checkpoints.end()) {
            if (reset && data.pts > *reset)
                require(previous_seam_pts && *previous_seam_pts >= *reset,
                        "seam reset requires exact frame PTS");
            const auto* previous = reset == data.pts ? nullptr : previous_seam.get();
            auto result = solve_corrections(data, previous, .25 * m->info.fps, timing);
            known = checkpoints.emplace(data.pts, std::move(result)).first;
            ++updates;
        }
        previous_seam = data.corrections = known->second;
        previous_seam_pts = data.pts;
        // Retain only correction data, never decoder surfaces. Dropping a
        // checkpoint can cost replay time but cannot change a frame's pixels.
        if (checkpoints.size() > 128)
            checkpoints.erase(checkpoints.begin());
    }

    std::shared_ptr<FrameData> replay(int64_t target, const Ticks& ticks,
                                      std::optional<int64_t> before) {
        auto after = checkpoints.upper_bound(target);
        auto anchor =
            after == checkpoints.begin() ? m->info.start_pts : std::prev(after)->first;
        // Never warm a shot from a checkpoint belonging to the previous one.
        const auto reset = m->info.seam_reset_pts;
        if (reset && target >= *reset)
            anchor = std::max(anchor, *reset);
        // Continue only from the same checkpoint that a cold seek would use.
        // The decoder may already have the next raw pair in lookahead.
        std::shared_ptr<FrameData> current;
        if (before == anchor && previous_seam_pts == anchor && target > anchor)
            current = read_pair();
        if (!current || current->pts > target) {
            // A tick inside the previous picture still needs that picture.
            // The caller may already have released it.
            current.reset();
            const auto start = seek_ticks(anchor);
            require(start.has_value(), "invalid seam checkpoint");
            current = read_pair(start);
            if (!current) return {};
            require(current->pts == anchor, reset == anchor ? "seam reset requires exact frame PTS"
                                                          : "missing seam checkpoint frame");
            previous_seam.reset();
            previous_seam_pts.reset();
        }
        correct(*current);
        while (current->pts < target) {
            auto following = read_pair();
            if (!following || following->pts > target) {
                // Return the frame covering this tick. Put any lookahead back
                // into demux order, without observing it in the seam filter.
                for (int k = 0; k < m->info.tracks; ++k) {
                    const int lens = m->info.tracks == 2 ? k ^ m->front : 0;
                    const auto& pic = *current->pic[lens];
                    if (following) {
                        require(!pic.duration || ticks[k] < add_ticks(pic.pts, pic.duration),
                                "gap in video timestamps");
                        tracks[k].pending = std::move(following->pic[lens]);
                    } else if (!end_of(tracks[k].stream)) {
                        require(pic.duration > 0, "unknown final frame duration");
                        if (ticks[k] >= add_ticks(pic.pts, pic.duration)) return {};
                    }
                }
                break;
            }
            current = std::move(following);
            correct(*current);
        }
        return current;
    }

    std::shared_ptr<FrameData> seek_pair(const Ticks& ticks, std::optional<int64_t> before) {
        // Use the validated motion clock for short exact skips. In a still
        // batch only the returned picture contributes to the seam filter.
        const bool x4_still = m->motion && m->info.seam_history == "selected";
        if ((m->max_motion || x4_still) && before && ticks[0] > *before) {
            const auto delta = uint64_t(ticks[0]) - uint64_t(*before);
            const auto step = m->info.motion_step_pts;
            const auto distance = delta / uint64_t(step);
            const auto limit = uint64_t(x4_still ? max_still_steps : max_forward_steps);
            if (delta % uint64_t(step) == 0 && distance <= limit) {
                try {
                    if (auto picture = read_forward_exact(*before, step, int(distance)))
                        return picture;
                } catch (const std::invalid_argument&) {
                    // Retry at the seek target if the intervening span is invalid.
                } catch (const std::runtime_error&) {
                    // Seeking also restarts a decoder that failed on the span.
                }
            }
        }
        return read_pair(ticks);
    }

    std::optional<Frame> read(std::optional<int64_t> target = {}) {
        if (!target && ended) return {};
        const bool timeline = m->info.seam_history == "timeline";
        if (target && timeline) {
            const auto held = last_frame.lock();
            if (held && held->pts == *target) return Frame(held);
        }
        auto slot = resident_frames.end();
        if (m->info.backend == "cuda") {
            slot = std::find_if(resident_frames.begin(), resident_frames.end(),
                                [](const auto& frame) { return frame.expired(); });
            if (slot == resident_frames.end())
                throw std::runtime_error("CUDA retained frame limit reached");
        }
        ended = true; // An error must never leave a partially advanced pair usable.
        last_frame.reset();
        const auto before = std::exchange(last_pts, std::nullopt);
        std::optional<Ticks> ticks;
        if (target) {
            ticks = seek_ticks(*target);
            if (!ticks) return {};
        }
        const bool rebuilding = target && !spots.empty() && timeline;
        std::shared_ptr<FrameData> d;
        if (rebuilding)
            d = replay(*target, *ticks, before);
        else if (ticks)
            d = seek_pair(*ticks, before);
        else
            d = read_pair();
        if (!d) return {};
        if (!rebuilding && !spots.empty()) correct(*d);
        if (slot != resident_frames.end()) *slot = d;
        if (m->max_motion) {
            m->max_motion->index(d->pts); // Validate the decoded frame clock.
            ended = d->pts == m->max_motion->end_pts() - m->max_motion->ticks;
        } else {
            ended = false;
        }
        last_pts = d->pts;
        last_frame = d;
        return Frame(d);
    }
    std::optional<Frame> seek(double t) {
        auto& i=m->info;
        require(std::isfinite(t) && t>=0 && t<1e8,"invalid seek time");
        // Compare with the same boundary exposed by Frame::seconds(). An
        // epsilon would silently select a future frame just before a boundary.
        auto seconds = [&](int64_t tick) { return tick * double(i.num) / i.den; };
        int64_t tick = static_cast<int64_t>(t * i.den / i.num);
        if (seconds(tick) > t) --tick;
        else if (seconds(tick + 1) <= t) ++tick;
        return read(add_ticks(i.start_pts, tick));
    }
};

struct Shot::Impl {
    using Observer = detail::ShotAccess::Observer;
    std::unique_ptr<Source::Impl> source;
    ExposureWorkspace workspace;
    std::optional<Frame> held;
    std::optional<int64_t> current;
    bool prefetch;
    std::future<Frame> following;

    static Options options(const ShotOptions& spec) {
        Options opts;
        opts.backend = spec.backend;
        opts.lens = spec.lens;
        opts.proxy = spec.proxy;
        opts.color_grade = spec.color_grade;
        opts.seam = "reframe";
        opts.motion = true;
        opts.orientation = "reframe";
        return opts;
    }

    Impl(const std::filesystem::path& path, const ShotSpec& spec, const ShotOptions& setup)
        : source(std::make_unique<Source::Impl>(path, options(setup), false,
                                                Source::Impl::ShotRequest{spec, setup})),
          prefetch(setup.prefetch) {}

    const reference::ShotPlan& plan() const {
        if (!source->shot)
            throw std::logic_error("missing shot plan");
        return *source->shot;
    }

    void reset() {
        if (following.valid()) {
            following.wait();
            following = {};
        }
        held.reset();
        current.reset();
        source->previous_seam.reset();
        source->previous_seam_pts.reset();
    }

    const Frame& picture(int64_t index, StageTimes* timing) {
        if (current == index)
            return *held;
        // X4 visits every selected picture in order to carry the seam.
        // MAX can skip a prefetched picture, so restart its decoder then.
        if (current && (index < *current ||
                        (following.valid() && source->spots.empty() && index != *current + 1)))
            reset();
        auto decode = [&](int64_t next) {
            held.reset();
            if (following.valid()) {
                require(next == *current + 1, "unexpected prefetched picture");
                held = following.get();
            } else {
                held = source->shot_picture(next, current, timing);
            }
            current = next;
        };
        if (source->spots.empty()) {
            decode(index);
        } else {
            const auto& wanted = source->selected;
            auto next = current ? std::upper_bound(wanted.begin(), wanted.end(), *current)
                                : wanted.begin();
            while (next != wanted.end() && *next <= index)
                decode(*next++);
        }
        require(current == index, "missing source picture in shot plan");
        return *held;
    }

    void prepare_next(int64_t index, StageTimes* timing) {
        const auto& selected = source->selected;
        if (following.valid() || index >= selected.back() ||
            !std::binary_search(selected.begin(), selected.end(), index + 1))
            return;
        // Only this worker advances the source. Rendering reads immutable
        // frame data with its own seam result. Defer any decoder exception
        // to the request that actually consumes the next picture.
        following = std::async([this, index, timing] {
            return source->shot_picture(index + 1, index, timing);
        });
    }

    void render(std::span<const ShotSample> samples, void* dst, size_t stride, size_t bytes,
                const DeviceTarget* device = nullptr, const Observer& observe = {},
                StageTimes* timing = nullptr) {
        reference::Exposure exposure(samples.front().view, samples.size(), dst, stride, bytes,
                                      device);
        std::vector<View> views;
        views.reserve(samples.size());
        try {
            for (size_t begin = 0, end = 0; begin < samples.size(); begin = end) {
                views.clear();
                const auto index = samples[begin].source_frame;
                do {
                    views.push_back(samples[end++].view);
                } while (end < samples.size() && samples[end].source_frame == index);
                const auto& frame = picture(index, timing);
                if (observe)
                    observe(frame, views);
                if (prefetch && end == samples.size())
                    prepare_next(index, timing);
                const StageTimer drawing(timing ? &timing->exposure_s : nullptr);
                exposure.add(frame, views, timing ? &timing->gpu : nullptr, &workspace);
            }
            // Timing storage belongs to this call. No thread may outlive
            // it, including on failure (reset joins before clearing state).
            if (following.valid())
                following.wait();
        } catch (...) {
            workspace = {};
            reset();
            throw;
        }
    }
};

Shot::Shot(const std::filesystem::path& path, const ShotSpec& spec, const ShotOptions& options)
    : impl_(std::make_unique<Impl>(path, spec, options)) {}
Shot::Shot(Shot&&) noexcept = default;
Shot::~Shot() = default;

const Shot::Impl& Shot::state() const {
    require(bool(impl_), "empty shot");
    return *impl_;
}

const Info& Shot::info() const { return state().source->m->info; }

int Shot::frame_count() const { return state().plan().frame_count(); }

std::vector<ShotSample> Shot::samples(int output_index) const {
    return state().plan().samples(output_index);
}

Image Shot::render(int output_index) {
    const auto plan = samples(output_index);
    const auto& v = plan.front().view;
    Image image{v.width, v.height, v.bits, row_size(v), {}};
    image.pixels.resize(image.stride * image.height);
    impl_->render(plan, image.data(), image.stride, image.pixels.size());
    return image;
}

void Shot::render_into(int output_index, void* dst, size_t stride, size_t bytes) {
    const auto plan = samples(output_index);
    impl_->render(plan, dst, stride, bytes);
}

void detail::ShotAccess::render(Shot& shot, int output_index, void* dst, size_t stride,
                              size_t bytes, const Observer& observe, StageTimes* timing) {
    const auto plan = shot.samples(output_index);
    shot.impl_->render(plan, dst, stride, bytes, nullptr, observe, timing);
}

detail::ShotAccess::DecoderCounts detail::ShotAccess::decoder_counts(const Shot& shot) {
    const auto& source = *shot.state().source;
    return {source.tracks[0].seeks + source.tracks[1].seeks,
            source.tracks[0].decoded + source.tracks[1].decoded, source.updates};
}

#ifdef SISU360_CUDA
void render_shot_device(Shot& shot, int output_index, const DeviceTarget& target) {
    const auto plan = shot.samples(output_index);
    shot.impl_->render(plan, target.data, target.pitch, target.bytes, &target);
}
#endif

Source::Source(const std::filesystem::path& p,const Options& o):impl_(std::make_unique<Impl>(p,o)) {}
Source::Source(Source&&) noexcept=default;
Source::~Source()=default;
void Source::close(){impl_.reset();}
const Info& Source::info() const {require(bool(impl_),"closed source");return impl_->m->info;}
uint64_t Source::decoded() const {
    info();
    return impl_->tracks[0].decoded + impl_->tracks[1].decoded;
}
uint64_t Source::seeks() const {
    info();
    return impl_->tracks[0].seeks + impl_->tracks[1].seeks;
}
uint64_t Source::downloads() const {
    info();
    return impl_->tracks[0].downloads + impl_->tracks[1].downloads;
}
uint64_t Source::seam_updates() const {
    info();
    return impl_->updates;
}
uint64_t Source::demux_bytes() const {
    info();
    return impl_->validation_bytes + impl_->tracks[0].demux_bytes() + impl_->tracks[1].demux_bytes();
}
std::optional<Frame> Source::next(){info();return impl_->read();}
std::optional<Frame> Source::seek(double t){info();return impl_->seek(t);}
std::optional<Frame> Source::seek_pts(int64_t pts){info();return impl_->read(pts);}
Source open(const std::filesystem::path& path,const Options& opt){return Source(path,opt);}
Info inspect(const std::filesystem::path& path, const Options& opt) {
    Source::Impl probe(path, opt, true);
    return probe.m->info;
}
Frame::Frame(std::shared_ptr<const FrameData> d) : data_(std::move(d)) {
    require(bool(data_), "null frame");
}
const FrameData& Frame::data() const {
    require(bool(data_), "empty frame");
    return *data_;
}
int64_t Frame::pts() const { return data().pts; }
const Info& Frame::info() const { return data().meta->info; }
double Frame::seconds() const {
    const auto& i = info();
    const auto delta = static_cast<uint64_t>(pts()) - static_cast<uint64_t>(i.start_pts);
    require(pts() >= i.start_pts && delta <= uint64_t(std::numeric_limits<int64_t>::max()),
            "frame outside source timeline");
    return static_cast<double>(delta) * i.num / i.den;
}
}
