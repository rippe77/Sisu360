#include "reference_normalization.hpp"
#include <cstddef>
#include <utility>
extern "C" {
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
}

namespace sisu360 {
void ReferenceNormalization::configure(const FrameData& data,
                                       const std::array<InputFormat, 2>& formats) {
    const auto& info = data.meta->info;
    std::unique_ptr<AVFilterGraph, FreeGraph> graph(avfilter_graph_alloc());
    if (!graph)
        throw std::bad_alloc();
    graph->nb_threads = 1;

    auto filter = [](const char* name) {
        const auto* result = avfilter_get_by_name(name);
        if (!result)
            throw std::invalid_argument(std::string("missing FFmpeg filter: ") + name);
        return result;
    };
    std::array<AVFilterContext*, 2> inputs{};
    for (int k = 0; k < info.tracks; ++k) {
        const auto& f = formats[k];
        auto* input = avfilter_graph_alloc_filter(graph.get(), filter("buffer"), k ? "rear" : "front");
        if (!input)
            throw std::bad_alloc();
        std::unique_ptr<AVBufferSrcParameters, decltype(&av_free)> params(
            av_buffersrc_parameters_alloc(), av_free);
        if (!params)
            throw std::bad_alloc();
        params->format = f.format;
        params->width = f.width;
        params->height = f.height;
        params->time_base = {1, 1};
        params->sample_aspect_ratio = {f.aspect_num, f.aspect_den};
        params->color_space = f.matrix;
        params->color_range = f.range;
        params->chroma_location = f.chroma;
        params->alpha_mode = f.alpha;
        check(av_buffersrc_parameters_set(input, params.get()), "set X4 normalization input");
        check(avfilter_init_dict(input, nullptr), "start X4 normalization input");
        inputs[k] = input;
    }

    auto add_filter = [&](const char* type, const char* name, const char* options) {
        AVFilterContext* next = nullptr;
        check(avfilter_graph_create_filter(&next, filter(type), name, options, nullptr, graph.get()),
              "add X4 normalization filter");
        return next;
    };
    auto ready = inputs;
    for (int k = 0; k < info.tracks; ++k) {
        // The pinned software decoder feeds planar YUV to scale. Keep that
        // format for the matrix conversion after an NVDEC download.
        const auto format = formats[k].format;
        if (format != AV_PIX_FMT_NV12 && format != AV_PIX_FMT_P010LE)
            continue;
        const auto* planar = format == AV_PIX_FMT_NV12 ? "pix_fmts=yuv420p" : "pix_fmts=yuv420p10le";
        ready[k] = add_filter("format", k ? "planar_rear" : "planar_front", planar);
        check(avfilter_link(inputs[k], 0, ready[k], 0), "unpack X4 color input");
    }

    auto* tail = ready[0];
    auto append = [&](const char* type, const char* name, const char* options) {
        auto* next = add_filter(type, name, options);
        check(avfilter_link(tail, 0, next, 0), "link X4 normalization filter");
        tail = next;
    };
    if (info.tracks == 2) {
        append("hstack", "join", "inputs=2");
        check(avfilter_link(ready[1], 0, tail, 1), "join rear X4 lens");
    }
    if (info.reframe_divisor > 1) {
        const auto size = std::to_string(info.width * info.tracks / info.reframe_divisor) + ":" +
                          std::to_string(info.height / info.reframe_divisor) + ":flags=area";
        append("scale", "reduce", size.c_str());
    }
    append("scale", "normalize", "out_range=tv:out_color_matrix=bt709");
    append("format", "p010", "pix_fmts=p010le");
    append("buffersink", "output", nullptr);
    check(avfilter_graph_config(graph.get(), nullptr), "configure X4 normalization graph");
    inputs_ = inputs;
    sink_ = tail;
    graph_ = std::move(graph);
    formats_ = formats;
    next_pts_ = 0;
}

void ReferenceNormalization::convert(FrameData& data) {
    const auto& info = data.meta->info;
    std::array<InputFormat, 2> formats{};
    for (int k = 0; k < info.tracks; ++k) {
        const auto& f = *data.pic[k];
        require(f.width == info.width && f.height == info.height, "source dimensions changed");
        formats[k] = {f.width, f.height, f.format, f.sample_aspect_ratio.num, f.sample_aspect_ratio.den,
                      f.colorspace, f.color_range, f.chroma_location, f.alpha_mode};
    }
    if (!graph_ || formats != formats_)
        configure(data, formats);
    auto output = picture();
    try {
        for (int k = 0; k < info.tracks; ++k) {
            auto input = picture();
            check(av_frame_ref(input.get(), data.pic[k].get()), "retain X4 normalization input");
            // Framesync sees ordered pairs even when the caller seeks backward.
            input->pts = next_pts_;
            input->duration = 1;
            check(av_buffersrc_add_frame(inputs_[k], input.get()), "submit X4 normalization input");
        }
        check(av_buffersink_get_frame(sink_, output.get()), "read normalized X4 picture");
    } catch (...) {
        graph_.reset();
        throw;
    }
    ++next_pts_;
    output->pts = data.pts;
    output->duration = data.pic[0]->duration;
    const int width = info.width / info.reframe_divisor;
    require(output->format == AV_PIX_FMT_P010LE && output->colorspace == AVCOL_SPC_BT709 &&
                output->color_range == AVCOL_RANGE_MPEG && output->width == width * info.tracks &&
                output->height == info.height / info.reframe_divisor,
            "invalid normalized X4 picture");
    if (info.tracks == 2) {
        auto rear = picture();
        check(av_frame_ref(rear.get(), output.get()), "retain normalized rear lens");
        rear->width = width;
        // P010 luma and interleaved chroma have the same byte width.
        const auto offset = std::ptrdiff_t{2} * width;
        rear->data[0] += offset;
        rear->data[1] += offset;
        output->width = width;
        data.pic[1] = std::move(rear);
    }
    data.pic[0] = std::move(output);
}
} // namespace sisu360
