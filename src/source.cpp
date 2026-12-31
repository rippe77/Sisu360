#include "detail.hpp"
#include <array>
#include <limits>
#include <utility>

namespace sisu360 {
namespace {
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
    bool draining=false, device=false;
    Picture pending;
    int64_t previous = AV_NOPTS_VALUE;
    ~Track() {
        av_packet_free(&packet);
        avcodec_free_context(&decoder);
        avformat_close_input(&format);
    }
    int inspect(const std::filesystem::path& path,int ordinal) {
        auto filename=path.u8string();
        check(avformat_open_input(&format,reinterpret_cast<const char*>(filename.c_str()),nullptr,nullptr),"open media");
        check(avformat_find_stream_info(format,nullptr),"inspect media");
        int count=0;
        for (unsigned i=0;i<format->nb_streams;++i) {
            AVStream* s=format->streams[i];
            if (s->codecpar->codec_type!=AVMEDIA_TYPE_VIDEO || s->disposition & AV_DISPOSITION_ATTACHED_PIC) continue;
            if (count++==ordinal) stream=s;
        }
        require(stream && stream->time_base.num>0 && stream->time_base.den>0,"missing video track or time base");
        return count;
    }
    void start(AVBufferRef* gpu) {
        const AVCodec* codec=avcodec_find_decoder(stream->codecpar->codec_id);
        require(codec,"no decoder");
        decoder=avcodec_alloc_context3(codec);
        packet=av_packet_alloc();
        if (!decoder || !packet) throw std::bad_alloc();
        check(avcodec_parameters_to_context(decoder,stream->codecpar),"configure decoder");
        decoder->pkt_timebase=stream->time_base;
        decoder->thread_count=gpu?1:4;
        if (gpu) {
            decoder->hw_device_ctx=av_buffer_ref(gpu);
            if (!decoder->hw_device_ctx) throw std::bad_alloc();
            decoder->get_format=[](AVCodecContext*,const AVPixelFormat* p){
                for (;*p!=AV_PIX_FMT_NONE;++p) if (*p==AV_PIX_FMT_CUDA) return *p;
                return AV_PIX_FMT_NONE;
            };
            device=true;
        }
        check(avcodec_open2(decoder,codec,nullptr),"start decoder");
    }
    void seek(int64_t pts) {
        pending.reset();
        previous = AV_NOPTS_VALUE;
        check(av_seek_frame(format,stream->index,pts,AVSEEK_FLAG_BACKWARD),"seek");
        avcodec_flush_buffers(decoder);
        av_packet_unref(packet);
        draining=false;
    }
    Picture next(uint64_t& count) {
        if (pending) return std::exchange(pending, nullptr);
        auto f=picture();
        for (;;) {
            int r=avcodec_receive_frame(decoder,f.get());
            if (!r) {
                require(f->best_effort_timestamp!=AV_NOPTS_VALUE,"missing video PTS");
                f->pts=f->best_effort_timestamp;
                require(f->pts > previous, "non-increasing video PTS");
                require(f->duration >= 0, "negative frame duration");
                previous = f->pts;
                ++count;
                require(!device || f->format==AV_PIX_FMT_CUDA,"NVDEC unavailable for codec");
                if (device) {
                    auto host=picture();
                    check(av_hwframe_transfer_data(host.get(),f.get(),0),"download decoded surface");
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
            check(avcodec_send_packet(decoder,draining?nullptr:packet),"submit packet");
            av_packet_unref(packet);
        }
    }

    // Seek each track separately. The keyframe intervals can differ, but both
    // tracks must select the same presentation instant before returning a pair.
    Picture select(int64_t target, uint64_t& count) {
        int64_t anchor = target;
        seek(anchor);
        auto current = next(count);
        // A decode-order index can land beyond the target near a B-frame
        // boundary. Back up to the preceding keyframe before scanning forward.
        while (current && current->pts > target && anchor > start_of(stream)) {
            const auto* key = avformat_index_get_entry_from_timestamp(
                stream, anchor, AVSEEK_FLAG_BACKWARD);
            anchor = key && key->timestamp > start_of(stream) && key->timestamp <= anchor
                         ? key->timestamp - 1
                         : start_of(stream);
            seek(anchor);
            current = next(count);
        }
        if (!current) return {};
        require(current->pts <= target, "missing video at seek target");
        while (current->pts < target) {
            auto following = next(count);
            if (!following || following->pts > target) {
                // FFmpeg 7 can report the penultimate sample's duration for
                // the final MP4 frame. read() already checked the stream end.
                if (!following && end_of(stream)) return current;
                if (current->duration > 0) {
                    if (target >= add_ticks(current->pts, current->duration)) {
                        require(!following, "gap in video timestamps");
                        return {};
                    }
                } else if (!following) {
                    throw std::invalid_argument("unknown final frame duration");
                }
                pending = std::move(following);
                break;
            }
            current = std::move(following);
        }
        return current;
    }
};
}

struct Source::Impl {
    std::shared_ptr<Metadata> m=std::make_shared<Metadata>();
    Track tracks[2];
    uint64_t count=0;
    bool ended=false;
    Impl(const std::filesystem::path& path,const Options& opt) {
        Info& i=m->info;
        require(opt.backend=="cpu" || opt.backend=="auto" || opt.backend=="nvdec","unknown backend");
        require(opt.lens=="auto" || opt.lens=="bare" || opt.lens=="guard" || opt.lens=="nd","unknown lens profile");
        i.proxy=!opt.proxy.empty();
        i.tracks=tracks[0].inspect(i.proxy?opt.proxy:path,0);
        auto s=tracks[0].stream;
        i.width=s->codecpar->width;
        i.height=s->codecpar->height;
        require(i.width>0 && i.width<=16384 && i.height>0 && i.height<=16384,"invalid dimensions");
        i.num=s->time_base.num; i.den=s->time_base.den;
        i.start_pts=start_of(s);
        i.fps=av_q2d(av_guess_frame_rate(tracks[0].format,s,nullptr));
        require(std::isfinite(i.fps) && i.fps>0,"unknown frame rate");
        i.duration = end_of(s) ? s->duration * av_q2d(s->time_base) : 0;
        if (insta(*m,path,opt)) {
            require((i.tracks==2 && i.width==i.height) || (i.tracks==1 && i.width==2*i.height),"unknown native lens layout");
            if (i.proxy) {
                Track original;
                int n=original.inspect(path,0);
                auto o=original.stream;
                require(n==2 && o->codecpar->width==o->codecpar->height && i.tracks==1 &&
                        o->nb_frames>0 && o->nb_frames==s->nb_frames &&
                        av_cmp_q(o->time_base,s->time_base)==0 && start_of(o)==i.start_pts &&
                        o->duration==s->duration && av_cmp_q(o->avg_frame_rate,s->avg_frame_rate)==0,
                        "proxy timeline mismatch");
            }
        } else {
            require(!i.proxy,"proxy requires verified original calibration");
            if (i.tracks==2 && i.width==4096 && i.height==1344 && s->codecpar->codec_id==AV_CODEC_ID_HEVC) {
                bool gpmf=false;
                for (unsigned j=0;j<tracks[0].format->nb_streams;++j)
                    gpmf |= tracks[0].format->streams[j]->codecpar->codec_tag==MKTAG('g','p','m','d');
                require(gpmf,"MAX recording missing GPMF");
                i.layout="max_eac"; i.model="GoPro MAX";
            } else {
                bool spherical=av_packet_side_data_get(s->codecpar->coded_side_data,s->codecpar->nb_coded_side_data,AV_PKT_DATA_SPHERICAL)!=nullptr;
                require(i.tracks==1 && i.width==2*i.height && (opt.layout=="equirect" || spherical),"unrecognized recording (explicit equirect required for untagged 2:1)");
                i.layout="equirect";
            }
        }
        require(opt.layout=="auto" || opt.layout==i.layout,"layout mismatch");
        if (i.tracks==2) {
            tracks[1].inspect(path,1);
            auto t=tracks[1].stream;
            require(s->codecpar->codec_id==t->codecpar->codec_id && t->codecpar->width==i.width && t->codecpar->height==i.height &&
                    av_compare_ts(i.start_pts, s->time_base, start_of(t), t->time_base) == 0,
                    "incompatible camera tracks");
            if (end_of(t) && (!end_of(s) ||
                    av_compare_ts(t->duration, t->time_base, s->duration, s->time_base) < 0))
                i.duration = t->duration * av_q2d(t->time_base);
        }
        AVBufferRef* device=nullptr;
        if (opt.backend!="cpu") {
            int result=av_hwdevice_ctx_create(&device,AV_HWDEVICE_TYPE_CUDA,nullptr,nullptr,0);
            if (opt.backend=="nvdec") check(result,"NVDEC device");
            if (result<0) i.fallback="CUDA device unavailable";
        }
        i.backend=device?"nvdec":"cpu";
        try { for(int k=0;k<i.tracks;k++) tracks[k].start(device); }
        catch (...) { av_buffer_unref(&device); throw; }
        av_buffer_unref(&device);
    }
    std::optional<Frame> read(std::optional<int64_t> target = {}) {
        if (!target && ended) return {};
        ended = true; // An error must never leave a partially advanced pair usable.
        const auto base = tracks[0].stream->time_base;
        std::array<int64_t, 2> ticks{};
        if (target) {
            for (auto& track : tracks) track.pending.reset();
            if (*target < m->info.start_pts) return {};
            for (int k = 0; k < m->info.tracks; ++k) {
                const auto* stream = tracks[k].stream;
                ticks[k] = av_rescale_q_rnd(*target, base, stream->time_base, AV_ROUND_DOWN);
                const auto end = end_of(stream);
                if (ticks[k] < start_of(stream) || (end && ticks[k] >= *end)) return {};
            }
        }
        auto d=std::make_shared<FrameData>();
        d->meta=m;
        for (int k = 0; k < m->info.tracks; ++k) {
            auto& track = tracks[k];
            const auto tb = track.stream->time_base;
            d->pic[k] = target ? track.select(ticks[k], count) : track.next(count);
            if (!d->pic[k]) return {};
            if (k == 0) d->pts = d->pic[k]->pts;
            else require(av_compare_ts(d->pts, base, d->pic[k]->pts, tb) == 0,
                         "lens timestamp mismatch");
        }
        if (m->info.tracks == 2 && m->front) std::swap(d->pic[0], d->pic[1]);
        ended = false;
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

Source::Source(const std::filesystem::path& p,const Options& o):impl_(std::make_unique<Impl>(p,o)) {}
Source::Source(Source&&) noexcept=default;
Source::~Source()=default;
void Source::close(){impl_.reset();}
const Info& Source::info() const {require(bool(impl_),"closed source");return impl_->m->info;}
uint64_t Source::decoded() const {info();return impl_->count;}
std::optional<Frame> Source::next(){info();return impl_->read();}
std::optional<Frame> Source::seek(double t){info();return impl_->seek(t);}
std::optional<Frame> Source::seek_pts(int64_t pts){info();return impl_->read(pts);}
Source open(const std::filesystem::path& path,const Options& opt){return Source(path,opt);}
Frame::Frame(std::shared_ptr<const FrameData> d):data_(std::move(d)){}
int64_t Frame::pts() const{return data_->pts;}
const Info& Frame::info() const{return data_->meta->info;}
double Frame::seconds() const {
    const auto& i = info();
    const auto delta = static_cast<uint64_t>(pts()) - static_cast<uint64_t>(i.start_pts);
    require(pts() >= i.start_pts && delta <= uint64_t(std::numeric_limits<int64_t>::max()),
            "frame outside source timeline");
    return static_cast<double>(delta) * i.num / i.den;
}
}
