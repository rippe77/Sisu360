#pragma once

#include "detail.hpp"
extern "C" {
#include <libavfilter/avfilter.h>
}

namespace sisu360 {
class ReferenceNormalization {
  public:
    void convert(FrameData&);

  private:
    struct InputFormat {
        int width, height, format, aspect_num, aspect_den;
        AVColorSpace matrix;
        AVColorRange range;
        AVChromaLocation chroma;
        AVAlphaMode alpha;
        bool operator==(const InputFormat&) const = default;
    };
    struct FreeGraph {
        void operator()(AVFilterGraph* graph) const { avfilter_graph_free(&graph); }
    };

    void configure(const FrameData&, const std::array<InputFormat, 2>&);
    std::unique_ptr<AVFilterGraph, FreeGraph> graph_;
    std::array<AVFilterContext*, 2> inputs_{};
    AVFilterContext* sink_ = nullptr;
    std::array<InputFormat, 2> formats_{};
    int64_t next_pts_ = 0;
};
} // namespace sisu360
