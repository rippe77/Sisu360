// MAX strip and GPMF conventions adapted from reframe360.
#include "max.hpp"
#include "detail.hpp"
#include <cmath>
#include <cstring>
#include <string_view>

namespace sisu360 {
namespace {
using Bytes = std::string_view;

int be16(Bytes bytes) {
    return 256 * static_cast<unsigned char>(bytes[0]) + static_cast<unsigned char>(bytes[1]);
}

struct Field {
    Bytes key, data;
    char type{};
    size_t width{};
};

// The big-endian size is in rows. Only the enclosing record includes word padding.
Field take(Bytes& bytes) {
    require(bytes.size() >= 8, "truncated GPMF header");
    Field field{bytes.substr(0, 4), {}, bytes[4], static_cast<unsigned char>(bytes[5])};
    const size_t size = field.width * be16(bytes.substr(6, 2));
    const size_t padded = (size + 3) / 4 * 4;
    bytes.remove_prefix(8);
    require(padded <= bytes.size(), "GPMF field crosses record boundary");
    field.data = bytes.substr(0, size);
    bytes.remove_prefix(padded);
    return field;
}

void channel(Bytes bytes, bool& orientation, bool& gravity) {
    Field stamp, scale, rows;
    while (!bytes.empty()) {
        const auto field = take(bytes);
        if (field.key == "STMP")
            stamp = field;
        else if (field.key == "SCAL")
            scale = field;
        else if (field.key == "CORI" || field.key == "GRAV") {
            require(rows.key.empty(), "duplicate GPMF sensor data");
            rows = field;
        }
    }
    if (rows.key.empty())
        return;
    const bool quaternion = rows.key == "CORI";
    bool& seen = quaternion ? orientation : gravity;
    require(!seen && rows.type == 's' && rows.width == (quaternion ? 8u : 6u) && !rows.data.empty(),
            "invalid MAX sensor rows");
    require(stamp.type == 'J' && stamp.width == 8 && stamp.data.size() == 8,
            "invalid MAX sensor timestamp");
    require(scale.type == 's' && scale.width == 2 && scale.data.size() == 2 &&
                be16(scale.data) > 0 && be16(scale.data) <= 32767,
            "invalid MAX sensor scale");
    seen = true;
}

// Check identity only in the device that owns both attitude channels. Ignore
// unrelated sensor contents and never copy arbitrary metadata to Info.
void check_identity(Bytes bytes) {
    bool found = false;
    while (!bytes.empty()) {
        auto device = take(bytes);
        if (device.key != "DEVC")
            continue;
        require(device.type == 0, "invalid GPMF device");
        bool orientation = false, gravity = false;
        Field name;
        while (!device.data.empty()) {
            const auto field = take(device.data);
            if (field.key == "DVNM") {
                require(name.key.empty() && field.type == 'c', "invalid GPMF device name");
                name = field;
            } else if (field.key == "STRM") {
                require(field.type == 0, "invalid GPMF stream");
                channel(field.data, orientation, gravity);
            }
        }
        if (orientation || gravity) {
            require(!found && orientation && gravity && name.data == "GoPro Max",
                    "unsupported MAX device or missing sensor channels");
            found = true;
        }
    }
    require(found, "missing MAX device and sensor evidence");
}

void check_strip(const AVStream& stream, bool lower) {
    const auto& p = *stream.codecpar;
    require(p.codec_id == AV_CODEC_ID_HEVC && p.width == 4096 && p.height == 1344 &&
                (p.format == AV_PIX_FMT_YUV420P || p.format == AV_PIX_FMT_YUVJ420P) &&
                p.color_space == AVCOL_SPC_BT709 && p.color_trc == AVCOL_TRC_BT709 &&
                (p.color_range == AVCOL_RANGE_MPEG || p.color_range == AVCOL_RANGE_JPEG),
            "expected 8-bit 4:2:0 BT.709 MAX HEVC strips");
    const auto* side = av_packet_side_data_get(p.coded_side_data, p.nb_coded_side_data,
                                               AV_PKT_DATA_DISPLAYMATRIX);
    if (side) {
        constexpr int32_t identity[] = {65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30};
        // Some original MAX files leave the auxiliary track's matrix unset.
        constexpr int32_t unset[9]{};
        require(side->size == sizeof identity &&
                    (!std::memcmp(identity, side->data, sizeof identity) ||
                     (lower && !std::memcmp(unset, side->data, sizeof unset))),
                "transformed MAX strip");
    }
    const auto rate = stream.avg_frame_rate;
    require(stream.start_time == 0 && stream.nb_frames > 0 && stream.duration > 0 &&
                rate.den > 0 && av_q2d(rate) >= 23.976 && av_q2d(rate) <= 30 &&
                av_cmp_q(rate, stream.r_frame_rate) == 0 &&
                std::abs(stream.duration * av_q2d(stream.time_base) * av_q2d(rate) -
                         stream.nb_frames) <= 0.001,
            "invalid MAX strip clock");
}
}

void validate_max(AVFormatContext& input, const AVStream& upper, const AVStream& lower) {
    check_strip(upper, false);
    check_strip(lower, true);
    require(upper.codecpar->color_range == lower.codecpar->color_range &&
                upper.codecpar->format == lower.codecpar->format &&
                av_cmp_q(upper.avg_frame_rate, lower.avg_frame_rate) == 0 &&
                std::abs(upper.nb_frames - lower.nb_frames) <= 1,
            "incompatible MAX strips");
    const AVStream* data = nullptr;
    for (unsigned j = 0; j < input.nb_streams; ++j) {
        const auto* stream = input.streams[j];
        if (stream->codecpar->codec_tag == MKTAG('g', 'p', 'm', 'd')) {
            require(!data && stream->codecpar->codec_type == AVMEDIA_TYPE_DATA,
                    "ambiguous GPMF track");
            data = stream;
        }
    }
    require(data && data->start_time == 0, "missing or shifted GPMF track");
    auto release = [](AVPacket* packet) { av_packet_free(&packet); };
    std::unique_ptr<AVPacket, decltype(release)> packet(av_packet_alloc());
    if (!packet)
        throw std::bad_alloc();
    // Bound the initial probe independently of clip duration. This does not
    // validate the full sensor timeline or authorize any stabilized view.
    for (int n = 0; n < 512; ++n) {
        const int result = av_read_frame(&input, packet.get());
        if (result == AVERROR_EOF)
            break;
        check(result, "read MAX metadata");
        if (packet->stream_index == data->index) {
            require(packet->pts == 0 && packet->size > 0 && packet->size <= 1024 * 1024 &&
                        !(packet->flags & AV_PKT_FLAG_CORRUPT),
                    "invalid first GPMF packet");
            check_identity({reinterpret_cast<const char*>(packet->data), size_t(packet->size)});
            return;
        }
        av_packet_unref(packet.get());
    }
    throw std::invalid_argument("missing initial GPMF packet");
}
}
