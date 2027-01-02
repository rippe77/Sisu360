#include "native_mux.hpp"
#include "sisu360/cuda.hpp"
#include "sisu360/shot.hpp"
#include <algorithm>
#include <exception>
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
    std::size_t total_bytes = 0;
    std::size_t peak_bytes = 0;
    bool finished = false;

    void onEncoded(const std::vector<std::vector<uint8_t>>& packets,
                   const std::vector<uint64_t>& timestamps) override {
        require(packets.size() == timestamps.size(), "incomplete encoder callback");
        for (std::size_t i = 0; i < packets.size(); ++i) {
            require(timestamps[i] == next++, "encoder callback reordered pictures");
            bytes.insert(bytes.end(), packets[i].begin(), packets[i].end());
            total_bytes += packets[i].size();
        }
        peak_bytes = std::max(peak_bytes, bytes.size());
    }

    bool setFrameIntervalP(int interval) override { return interval <= 1; }
    void onEncodingFinished() override { finished = true; }
};

struct MemoryVideo {
    sisu360::Shot& shot;
    cv::cuda::GpuMat& target;
    cv::cudacodec::VideoWriter& writer;
    VideoPackets& packets;
    int padding;
    bool cancel;
    std::exception_ptr failure{};
    std::size_t offset = 0;
    int frame = 0;

    void submit() {
        const int index = frame - padding;
        if (cancel && index == 3)
            throw std::runtime_error("cancelled during shot");
        if (index >= 0 && index < shot.frame_count()) {
            sisu360::render_shot_device(shot, index, {target.data, target.step,
                target.step * target.rows, 0, nullptr});
        } else {
            // Flat frames carry a unique grey level across both edit boundaries.
            target.setTo(cv::Scalar::all(20 + 10 * frame));
        }
        writer.write(target);
        ++frame;
    }

    // Let libavformat pull encoded data. Stop pumping the writer as soon
    // as another batch is available and drain it before writing again.
    static int read(void* opaque, uint8_t* target, int capacity) noexcept {
        auto& self = *static_cast<MemoryVideo*>(opaque);
        if (self.failure)
            return AVERROR_EXTERNAL;
        try {
            while (self.offset == self.packets.bytes.size()) {
                self.packets.bytes.clear();
                self.offset = 0;
                if (self.frame < self.shot.frame_count() + 2 * self.padding) {
                    self.submit();
                } else if (!self.packets.finished) {
                    self.writer.release();
                    require(self.packets.finished && self.packets.next == static_cast<std::size_t>(self.frame),
                            "encoder did not deliver the complete shot");
                } else {
                    return AVERROR_EOF;
                }
            }
            const auto count = std::min(self.packets.bytes.size() - self.offset, static_cast<std::size_t>(capacity));
            std::copy_n(self.packets.bytes.data() + self.offset, count, target);
            self.offset += count;
            return static_cast<int>(count);
        } catch (...) {
            self.failure = std::current_exception();
            return AVERROR_EXTERNAL;
        }
    }
};

void free_io(AVIOContext* io) {
    av_freep(&io->buffer);
    avio_context_free(&io);
}

void export_shot(const char* original, const char* audio, const char* output, int channels, int count,
                 const std::string& mode) {
    require(count > 0 && count <= 10, "expected one to ten pictures");
    const bool cancel = mode == "cancel-prefetch";
    const bool mixed = mode == "mixed" || mode == "mixed-prefetch" || cancel;
    require(mode == "shot" || (mixed && count == 7), "expected a single shot or a seven-picture mixed cut");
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
    options.prefetch = mode == "mixed-prefetch" || cancel;
    sisu360::Shot shot(original, spec, options);
    cv::cuda::GpuMat target(spec.height, spec.width, CV_8UC3);
    auto callback = cv::makePtr<VideoPackets>();
    cv::cudacodec::EncoderParams params;
    params.tuningInfo = cv::cudacodec::ENC_TUNING_INFO_LOW_LATENCY;
    auto writer = cv::cudacodec::createVideoWriter("", {spec.width, spec.height}, cv::cudacodec::Codec::H264,
        spec.fps_num / double(spec.fps_den), cv::cudacodec::ColorFormat::BGR, params, callback);
    MemoryVideo memory{shot, target, *writer, *callback, mixed ? count : 0, cancel};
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
    // Limit how much compressed video FFmpeg can retain while finding stream parameters.
    av_input->probesize = 1024 * 1024;
    av_input->max_analyze_duration = AV_TIME_BASE;
    const int opened = avformat_open_input(&av_input, nullptr, av_find_input_format("h264"), nullptr);
    auto close = [](AVFormatContext* context) { avformat_close_input(&context); };
    auto input = std::unique_ptr<AVFormatContext, decltype(close)>(av_input, close);
    try {
        sisu360::test::check_ffmpeg(opened, "open encoded shot");
        auto pcm = sisu360::test::read_pcm(audio, channels);
        sisu360::test::write_mp4(input.get(), pcm, output, channels, spec.fps_num, spec.fps_den);
    } catch (...) {
        if (!callback->finished)
            writer->release();
        if (memory.failure)
            std::rethrow_exception(memory.failure);
        throw;
    }
    std::cout << callback->peak_bytes << ' ' << callback->total_bytes << '\n';
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 6 || argc == 7, "expected original, S16LE, MP4, channels, pictures and optional mode");
        export_shot(argv[1], argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]),
                    argc == 7 ? argv[6] : "shot");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
