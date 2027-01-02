#include "native_mux.hpp"
#include "sisu360/cuda.hpp"
#include "sisu360/shot.hpp"
#include <algorithm>
#include <iostream>
#include <memory>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudacodec.hpp>
#include <stdexcept>
#include <string>

extern "C" {
#include <libavformat/avformat.h>
}

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

class VideoPackets final : public cv::cudacodec::EncoderCallback {
  public:
    std::vector<uint8_t> bytes;
    std::size_t next = 0;
    bool finished = false;

    void onEncoded(const std::vector<std::vector<uint8_t>>& packets,
                   const std::vector<uint64_t>& timestamps) override {
        require(packets.size() == timestamps.size(), "incomplete encoder callback");
        for (std::size_t i = 0; i < packets.size(); ++i) {
            require(timestamps[i] == next++, "encoder callback reordered pictures");
            bytes.insert(bytes.end(), packets[i].begin(), packets[i].end());
        }
    }

    bool setFrameIntervalP(int interval) override { return interval <= 1; }
    void onEncodingFinished() override { finished = true; }
};

struct MemoryVideo {
    std::span<const uint8_t> bytes;

    static int read(void* opaque, uint8_t* target, int capacity) {
        auto& self = *static_cast<MemoryVideo*>(opaque);
        const auto count = std::min(self.bytes.size(), static_cast<std::size_t>(capacity));
        if (!count)
            return AVERROR_EOF;
        std::copy_n(self.bytes.begin(), count, target);
        self.bytes = self.bytes.subspan(count);
        return static_cast<int>(count);
    }
};

void free_io(AVIOContext* io) {
    av_freep(&io->buffer);
    avio_context_free(&io);
}

void export_shot(const char* original, const char* audio, const char* output, int channels, int count) {
    require(count > 0 && count <= 10, "expected one to ten pictures");
    sisu360::ShotSpec spec;
    spec.duration_frames = count;
    spec.fps_num = 30000;
    spec.fps_den = 1001;
    spec.bits = 8;
    spec.projection = "stereographic";
    const double end = count;
    spec.source_time_s = {{0, 30 * 1001. / 30000, "linear"}, {end, (30 + end) * 1001. / 30000, "linear"}};
    spec.yaw_deg = {{0, 68, "linear"}, {end, 100, "linear"}};
    spec.pitch_deg = {{0, -5}};
    spec.horizontal_fov_deg = {{0, 110}};
    spec.virtual_shutter_angle_deg = {{0, 180}};

    sisu360::ShotOptions options;
    options.backend = "cuda";
    options.lens = "bare";
    sisu360::Shot shot(original, spec, options);
    cv::cuda::GpuMat target(spec.height, spec.width, CV_8UC3);
    auto callback = cv::makePtr<VideoPackets>();
    cv::cudacodec::EncoderParams params;
    params.tuningInfo = cv::cudacodec::ENC_TUNING_INFO_LOW_LATENCY;
    auto writer = cv::cudacodec::createVideoWriter("", {spec.width, spec.height}, cv::cudacodec::Codec::H264,
        spec.fps_num / double(spec.fps_den), cv::cudacodec::ColorFormat::BGR, params, callback);
    for (int i = 0; i < shot.frame_count(); ++i) {
        sisu360::render_shot_device(shot, i, {target.data, target.step, target.step * spec.height, 0, nullptr});
        writer->write(target);
    }
    writer->release();
    require(callback->finished && callback->next == static_cast<std::size_t>(shot.frame_count()),
            "encoder did not deliver the complete shot");

    MemoryVideo memory{callback->bytes};
    constexpr int buffer_size = 16384;
    auto* buffer = static_cast<uint8_t*>(av_malloc(buffer_size));
    require(buffer != nullptr, "allocate H.264 reader buffer");
    auto* reader = avio_alloc_context(buffer, buffer_size, 0, &memory, &MemoryVideo::read, nullptr, nullptr);
    if (!reader) {
        av_free(buffer);
        throw std::bad_alloc();
    }
    auto io = std::unique_ptr<AVIOContext, decltype(&free_io)>(reader, &free_io);
    auto* av_input = avformat_alloc_context();
    require(av_input != nullptr, "allocate H.264 reader");
    av_input->pb = io.get();
    av_input->flags |= AVFMT_FLAG_CUSTOM_IO;
    sisu360::test::check_ffmpeg(avformat_open_input(&av_input, nullptr, av_find_input_format("h264"), nullptr),
                               "open encoded shot");
    auto close = [](AVFormatContext* context) { avformat_close_input(&context); };
    auto input = std::unique_ptr<AVFormatContext, decltype(close)>(av_input, close);
    auto pcm = sisu360::test::read_pcm(audio, channels);
    sisu360::test::write_mp4(input.get(), pcm, output, channels, spec.fps_num, spec.fps_den);
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 6, "expected original, S16LE, MP4, channel count and picture count");
        export_shot(argv[1], argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
