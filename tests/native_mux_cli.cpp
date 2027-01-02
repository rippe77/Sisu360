#include "native_mux.hpp"
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" {
#include <libavformat/avformat.h>
}

int main(int argc, char** argv) {
    try {
        if (argc != 7)
            throw std::invalid_argument("expected H.264, S16LE, MP4, channel count, FPS numerator and denominator");
        const auto channels = std::stoi(argv[4]);
        const auto pcm = sisu360::test::read_pcm(argv[2], channels);
        AVFormatContext* context = nullptr;
        sisu360::test::check_ffmpeg(avformat_open_input(&context, argv[1], av_find_input_format("h264"), nullptr),
                                   "open H.264 packets");
        auto close = [](AVFormatContext* input) { avformat_close_input(&input); };
        auto input = std::unique_ptr<AVFormatContext, decltype(close)>(context, close);
        sisu360::test::write_mp4(input.get(), pcm, argv[3], channels, std::stoi(argv[5]), std::stoi(argv[6]));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
