#include "native_mux.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
}

namespace sisu360::test {
// Verification tool for known limited-range BT.709 H.264 and test PCM.
// The caller supplies the source interval and a fresh destination.
void check_ffmpeg(int status, const char* label) {
    if (status < 0) {
        char reason[AV_ERROR_MAX_STRING_SIZE]{};
        av_strerror(status, reason, sizeof(reason));
        throw std::runtime_error(std::string(label) + ": " + reason);
    }
}

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template<auto Close, typename T>
auto own(T* pointer) {
    return std::unique_ptr<T, decltype([](T* value) { Close(&value); })>(pointer);
}

void close_output(AVFormatContext* context) {
    if (context->pb)
        avio_closep(&context->pb);
    avformat_free_context(context);
}

class OutputFile {
    std::filesystem::path destination_;
    std::filesystem::path workspace_;
    std::filesystem::path temporary_;

public:
    explicit OutputFile(const char* filename)
        : destination_(filename), workspace_(destination_.string() + ".mux-work"),
          temporary_(workspace_ / "movie.mp4") {
        require(!std::filesystem::exists(destination_), "movie destination already exists");
        require(std::filesystem::create_directory(workspace_), "movie workspace already exists");
    }

    ~OutputFile() {
        std::error_code ignored;
        std::filesystem::remove(temporary_, ignored);
        std::filesystem::remove(workspace_, ignored);
    }

    std::string path() const { return temporary_.string(); }

    void finish() const {
        require(!std::filesystem::exists(destination_), "movie destination already exists");
        std::filesystem::rename(temporary_, destination_);
    }
};

std::vector<int16_t> read_pcm(const char* audio, int channels) {
    require(channels == 1 || channels == 2, "expected mono or stereo input");
    std::ifstream pcm_file(audio, std::ios::binary | std::ios::ate);
    require(bool(pcm_file), "open input PCM");
    const std::streamoff bytes = pcm_file.tellg();
    require(bytes > 0 && bytes % (channels * 2) == 0, "invalid PCM length");
    std::vector<int16_t> pcm(static_cast<size_t>(bytes) / 2);
    pcm_file.seekg(0);
    require(bool(pcm_file.read(reinterpret_cast<char*>(pcm.data()), bytes)), "read input PCM");
    return pcm;
}

void write_mp4(AVFormatContext* input, std::span<const int16_t> pcm, const char* filename, int channels,
               int fps_num, int fps_den) {
    constexpr int sample_rate = 48000;
    require(fps_num > 0 && fps_den > 0, "invalid video frame rate");
    require((channels == 0 && pcm.empty()) ||
                ((channels == 1 || channels == 2) && !pcm.empty() && pcm.size() % channels == 0),
            "invalid PCM layout");
    const int divisor = std::gcd(fps_num, fps_den);
    const AVRational clock{1, fps_num / divisor};
    const int duration = fps_den / divisor;
    const auto movie_scale = std::lcm(int64_t{sample_rate}, int64_t{clock.den});
    require(movie_scale <= std::numeric_limits<int>::max(), "video and audio clocks exceed MP4 timescale");
    check_ffmpeg(avformat_find_stream_info(input, nullptr), "read stream parameters");
    require(input->nb_streams == 1 && input->streams[0]->codecpar->video_delay == 0,
            "expected one H.264 stream without frame reordering");

    AVBSFContext* bsf_context = nullptr;
    check_ffmpeg(av_bsf_alloc(av_bsf_get_by_name("h264_metadata"), &bsf_context), "allocate H.264 filter");
    auto bsf = own<av_bsf_free>(bsf_context);
    check_ffmpeg(avcodec_parameters_copy(bsf->par_in, input->streams[0]->codecpar), "copy input parameters");
    bsf->time_base_in = input->streams[0]->time_base;
    const auto ticks = std::to_string(int64_t{clock.den} * 2) + "/" + std::to_string(duration);
    check_ffmpeg(av_opt_set(bsf->priv_data, "tick_rate", ticks.c_str(), 0), "set H.264 clock");
    for (const auto* key : {"colour_primaries", "transfer_characteristics", "matrix_coefficients"})
        check_ffmpeg(av_opt_set_int(bsf->priv_data, key, 1, 0), "set known H.264 Rec.709 metadata");
    check_ffmpeg(av_opt_set_int(bsf->priv_data, "video_full_range_flag", 0, 0), "set limited range");
    check_ffmpeg(av_bsf_init(bsf.get()), "start H.264 filter");

    const OutputFile file(filename);
    const auto temporary = file.path();
    AVFormatContext* context = nullptr;
    check_ffmpeg(avformat_alloc_output_context2(&context, nullptr, "mp4", temporary.c_str()), "allocate MP4");
    auto output = std::unique_ptr<AVFormatContext, decltype(&close_output)>(context, &close_output);
    auto* picture = avformat_new_stream(output.get(), nullptr);
    auto* sound = channels ? avformat_new_stream(output.get(), nullptr) : nullptr;
    require(picture && (!channels || sound), "allocate movie streams");
    check_ffmpeg(avcodec_parameters_copy(picture->codecpar, bsf->par_out), "copy H.264 parameters");
    picture->codecpar->color_range = AVCOL_RANGE_MPEG;
    picture->codecpar->color_primaries = AVCOL_PRI_BT709;
    picture->codecpar->color_trc = AVCOL_TRC_BT709;
    picture->codecpar->color_space = AVCOL_SPC_BT709;
    picture->codecpar->codec_tag = 0;
    picture->time_base = clock;
    picture->avg_frame_rate = {clock.den, duration};

    auto codec = own<avcodec_free_context>(static_cast<AVCodecContext*>(nullptr));
    if (sound) {
        auto* lossless = avcodec_find_encoder(AV_CODEC_ID_ALAC);
        require(lossless, "find ALAC encoder");
        codec.reset(avcodec_alloc_context3(lossless));
        require(bool(codec), "allocate ALAC audio");
        av_channel_layout_default(&codec->ch_layout, channels);
        codec->sample_rate = sample_rate;
        codec->sample_fmt = AV_SAMPLE_FMT_S16P;
        codec->time_base = {1, sample_rate};
        codec->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        check_ffmpeg(avcodec_open2(codec.get(), lossless, nullptr), "open ALAC encoder");
        check_ffmpeg(avcodec_parameters_from_context(sound->codecpar, codec.get()), "export audio parameters");
        sound->time_base = codec->time_base;
    }
    check_ffmpeg(avio_open(&output->pb, temporary.c_str(), AVIO_FLAG_WRITE), "open movie");
    check_ffmpeg(av_opt_set_int(output->priv_data, "video_track_timescale", clock.den, 0), "set video timescale");
    check_ffmpeg(av_opt_set_int(output->priv_data, "movie_timescale", movie_scale, 0), "set movie timescale");
    check_ffmpeg(avformat_write_header(output.get(), nullptr), "write movie header");

    auto compressed = own<av_packet_free>(av_packet_alloc());
    auto packet = own<av_packet_free>(av_packet_alloc());
    auto encoded = own<av_packet_free>(av_packet_alloc());
    auto frame = own<av_frame_free>(av_frame_alloc());
    require(compressed && packet && encoded && frame, "allocate movie packets");
    const int64_t samples = sound ? static_cast<int64_t>(pcm.size() / channels) : 0;
    int64_t next_sample = 0;
    auto write_audio = [&](AVFrame* input_frame) {
        check_ffmpeg(avcodec_send_frame(codec.get(), input_frame), "submit PCM");
        for (;;) {
            const int result = avcodec_receive_packet(codec.get(), encoded.get());
            if (result == AVERROR(EAGAIN) || result == AVERROR_EOF)
                return;
            check_ffmpeg(result, "read ALAC packet");
            encoded->stream_index = sound->index;
            av_packet_rescale_ts(encoded.get(), codec->time_base, sound->time_base);
            check_ffmpeg(av_interleaved_write_frame(output.get(), encoded.get()), "mux audio packet");
        }
    };
    auto write_until = [&](int64_t sample) {
        while (next_sample < sample && next_sample < samples) {
            av_frame_unref(frame.get());
            frame->format = codec->sample_fmt;
            frame->sample_rate = sample_rate;
            frame->nb_samples = static_cast<int>(std::min<int64_t>(codec->frame_size, samples-next_sample));
            frame->pts = next_sample;
            check_ffmpeg(av_channel_layout_copy(&frame->ch_layout, &codec->ch_layout), "set PCM channels");
            check_ffmpeg(av_frame_get_buffer(frame.get(), 0), "allocate PCM frame");
            for (int channel = 0; channel < channels; ++channel) {
                auto* plane = reinterpret_cast<int16_t*>(frame->extended_data[channel]);
                for (int i = 0; i < frame->nb_samples; ++i)
                    plane[i] = pcm[(next_sample+i)*channels+channel];
            }
            write_audio(frame.get());
            next_sample += frame->nb_samples;
        }
    };

    int64_t next_picture = 0;
    for (;;) {
        const int result = av_read_frame(input, compressed.get());
        if (result == AVERROR_EOF)
            break;
        check_ffmpeg(result, "read H.264 picture");
        check_ffmpeg(av_bsf_send_packet(bsf.get(), compressed.get()), "filter H.264 picture");
        check_ffmpeg(av_bsf_receive_packet(bsf.get(), packet.get()), "read filtered H.264 picture");
        const int64_t pts = next_picture++ * duration;
        if (sound)
            write_until(av_rescale_q(pts, clock, codec->time_base));
        packet->pts = packet->dts = pts;
        packet->duration = duration;
        packet->stream_index = picture->index;
        av_packet_rescale_ts(packet.get(), clock, picture->time_base);
        check_ffmpeg(av_interleaved_write_frame(output.get(), packet.get()), "mux video packet");
    }
    if (input->pb)
        check_ffmpeg(input->pb->error, "drain encoded video");
    require(next_picture > 0, "no encoded pictures");
    if (sound) {
        // Audio ends on the closest sample boundary. Video keeps its exact packet clock.
        require(av_rescale_q(next_picture * duration, clock, codec->time_base) == samples,
                "video and audio coverage differ");
        write_until(samples);
        write_audio(nullptr);
    }
    check_ffmpeg(av_write_trailer(output.get()), "finish movie");
    check_ffmpeg(avio_closep(&output->pb), "close movie");
    output.reset();
    file.finish();
}

}
