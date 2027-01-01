// Private input identity check for the Python trace driver. Hash exactly the
// P010LE bytes of the joined pictures. Never include pitch padding or metadata.
#include "detail.hpp"
#include "output.hpp"
#include "seam_samples.cuh"
#include <cstring>
extern "C" {
#include <libavutil/sha.h>
}

namespace sisu360 {
namespace {
void hash_row(AVSHA* sha, std::vector<uint8_t>& line, const Surface& surface, int y, bool uv) {
    for (int x = 0; x < surface.width; ++x) {
        const int plane = !uv ? 0 : surface.packed ? 1 : 1 + x % 2;
        const int col = uv && !surface.packed ? x / 2 : x;
        const int code = limited10(level10(surface, plane, y, col), surface.full, uv);
        line[2 * x] = static_cast<uint8_t>((code & 3) << 6);
        line[2 * x + 1] = static_cast<uint8_t>(code >> 2);
    }
    av_sha_update(sha, line.data(), line.size());
}
} // namespace

bool matches_source(const Frame& frame, std::string_view expected) {
    const auto& data = FrameAccess::get(frame);
    const auto& info = data.meta->info;
    require(info.layout == "insta" || info.layout == "max_eac", "camera source required");
    std::array<uint8_t, 32> digest{};
    require(expected.size() == digest.size(), "invalid source digest");
    std::unique_ptr<AVSHA, decltype(&av_free)> sha(av_sha_alloc(), av_free);
    if (!sha)
        throw std::bad_alloc();
    check(av_sha_init(sha.get(), 256), "initialize source digest");
    Picture host[2];
    Surface inputs[2];
    for (int i = 0; i < info.tracks; ++i) {
        const AVFrame* pic = data.pic[i].get();
        if (pic->format == AV_PIX_FMT_CUDA) {
            // Explicit diagnostics only. A retained frame has no source
            // counter to update. The driver reports these transfers separately.
            host[i] = picture();
            check(av_hwframe_transfer_data(host[i].get(), pic, 0), "copy diagnostic input");
            check(av_frame_copy_props(host[i].get(), pic), "copy diagnostic properties");
            pic = host[i].get();
        }
        require(pic->width == info.width / info.reframe_divisor &&
                    pic->height == info.height / info.reframe_divisor,
                "source dimensions changed");
        inputs[i] = decoded_surface(*pic);
    }
    std::vector<uint8_t> line(size_t(inputs[0].width) * 2);
    for (bool uv : {false, true}) {
        const int height = inputs[0].height / (uv ? 2 : 1);
        // MAX is stacked vertically. Dual-track X4 is joined horizontally
        // in front/rear order. Packed proxies are already in that order.
        if (info.layout == "max_eac") {
            for (int i = 0; i < info.tracks; ++i)
                for (int y = 0; y < height; ++y)
                    hash_row(sha.get(), line, inputs[i], y, uv);
        } else {
            for (int y = 0; y < height; ++y)
                for (int i = 0; i < info.tracks; ++i)
                    hash_row(sha.get(), line, inputs[i], y, uv);
        }
    }
    av_sha_final(sha.get(), digest.data());
    return std::memcmp(digest.data(), expected.data(), digest.size()) == 0;
}
} // namespace sisu360
