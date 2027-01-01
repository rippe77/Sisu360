#pragma once
#include "detail.hpp"
#include "exposure.hpp"

namespace test {
// Attach a synthetic lens pair to an existing 2:1 test picture. This lets
// the C++ device contract exercise retained NVDEC frames without requiring
// camera metadata, Python or a private recording.
inline auto dual_metadata(int side) {
    auto meta = std::make_shared<sisu360::Metadata>();
    auto& info = meta->info;
    info.tracks = 1;
    info.width = 2 * side;
    info.height = side;
    info.layout = "insta";
    info.seam = "reframe";
    for (int i = 0; i < 2; ++i) {
        auto& lens = meta->sampling_lens[i];
        if (i)
            lens.transform = {{-1, 0, 0}, {0, 1, 0}, {0, 0, -1}};
        lens.mirror = 1;
        lens.fx = lens.fy = side * .375;
        lens.cx = lens.cy = side * .5;
    }
    return meta;
}

inline sisu360::Frame dual_picture(const std::shared_ptr<sisu360::Metadata>& meta,
                                   sisu360::Picture picture) {
    auto data = std::make_shared<sisu360::FrameData>();
    data->meta = meta;
    data->corrections = std::make_shared<sisu360::seam::Result>();
    data->pic[0] = std::move(picture);
    return sisu360::Frame(data);
}
} // namespace test
