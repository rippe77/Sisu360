// MAX strip and GPMF conventions adapted from reframe360.
#include "max.hpp"
#include "detail.hpp"
#include "orientation.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>
#include <type_traits>
#include <utility>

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

std::uint64_t unsigned_value(Bytes bytes) {
    std::uint64_t value = 0;
    for (unsigned char c : bytes)
        value = (value << 8) | c;
    return value;
}

struct Channel {
    Bytes rows;
    size_t width = 0;
    double scale = 1;
    std::uint64_t timestamp = 0;
    std::optional<std::uint64_t> total;
    size_t count() const { return width ? rows.size() / width : 0; }

    double component(size_t i, int axis) const {
        const int n = be16(rows.substr(i * width + 2 * axis, 2));
        return (n < 32768 ? n : n - 65536) / scale;
    }

    template <bool reference> MotionQuaternion rotation(size_t i, bool image) const {
        const double w = component(i, 0), x = component(i, 1);
        const double y = component(i, 2), z = component(i, 3);
        const double n2 = reference ? x * x + y * y + z * z + w * w
                                    : w * w + x * x + y * y + z * z;
        require(std::abs(n2 - 1) <= .02, "invalid MAX quaternion");
        const double n = std::sqrt(n2);
        // The native path consumes inverse rotations. The fork composes them
        // after establishing the initial basis and normalizes by multiplication.
        const double k = 1 / n;
        const auto q = reference ? MotionQuaternion{w * k, x * k, y * k, z * k}
                                 : MotionQuaternion{w / n, -x / n, -y / n, -z / n};
        // IORI is an optional in-camera roll of at most 20 degrees.
        if (image && std::abs(q.w) < .99999)
            require(std::abs(q.x) <= .0001 && std::abs(q.y) <= .0001 &&
                        std::abs(q.w) >= std::cos(reference ? 10.005 * pi64 / 180 : 10.005 * rad),
                    "unsupported MAX image rotation");
        return q;
    }

    template <class T> Vector3<T> vector(size_t i) const {
        return {T(component(i, 0)), T(component(i, 1)), T(component(i, 2))};
    }

    template <class T> Vector3<T> down(size_t i) const {
        const auto v = vector<T>(i);
        require(std::abs(std::sqrt(v.dot(v)) - 1) <= T(.02), "invalid MAX gravity");
        return v.unit();
    }
};

// Non-owning views into one demuxed packet.
struct Sensors {
    Channel camera, gravity, image, gyro, accel;
    std::vector<Channel> shutters;
    Mat gyro_axes;
};

Mat imu_axes(const Field& matrix) {
    require(matrix.type == 'f' && matrix.data.size() == 36, "invalid MAX IMU matrix");
    auto axis = [&](size_t i) {
        return std::bit_cast<float>(std::uint32_t(unsigned_value(matrix.data.substr(i * 4, 4))));
    };
    const Vec x{axis(0), axis(1), axis(2)}, y{axis(3), axis(4), axis(5)},
        z{axis(6), axis(7), axis(8)};
    auto unit = [](Vec v) { return std::abs(std::sqrt(v.dot(v)) - 1) < .05f; };
    require(unit(x) && unit(y) && unit(z) && std::abs(x.dot(y)) < .05f &&
                std::abs(y.dot(z)) < .05f && std::abs(z.dot(x)) < .05f &&
                std::abs(x.cross(y).dot(z) - 1) < .05f,
            "invalid MAX IMU axes");
    // MTRX stores rows from sensor to body. Camera axes are -Y, -X, -Z.
    return Mat{y * -1.f, x * -1.f, z * -1.f}.inv();
}

void channel(Bytes bytes, Sensors& sensors, bool motion, bool read_accel) {
    Field stamp, scale, counter, rows, matrix;
    bool duplicate = false;
    while (!bytes.empty()) {
        const auto field = take(bytes);
        auto assign = [&](Field& dest) {
            duplicate |= !dest.key.empty();
            dest = field;
        };
        if (field.key == "STMP")
            assign(stamp);
        else if (field.key == "SCAL")
            assign(scale);
        else if (field.key == "TSMP")
            assign(counter);
        else if (motion && field.key == "MTRX")
            assign(matrix);
        else if (field.key == "CORI" || field.key == "GRAV" ||
                 (motion && (field.key == "IORI" || field.key == "SHUT" || field.key == "GYRO")) ||
                 (read_accel && field.key == "ACCL"))
            assign(rows);
    }
    if (rows.key.empty())
        return;
    Channel shutter_rows;
    auto& out = rows.key == "CORI"   ? sensors.camera
                : rows.key == "GRAV" ? sensors.gravity
                : rows.key == "IORI" ? sensors.image
                : rows.key == "GYRO" ? sensors.gyro
                : rows.key == "ACCL" ? sensors.accel
                                     : shutter_rows;
    const bool shutter = rows.key == "SHUT";
    const bool vector = rows.key == "GRAV" || rows.key == "GYRO" || rows.key == "ACCL";
    const auto width = shutter ? 4u : vector ? 6u : 8u;
    require(!duplicate && !out.count() && rows.type == (shutter ? 'f' : 's') &&
                rows.width == width && !rows.data.empty(),
            "invalid MAX sensor rows");
    require(stamp.type == 'J' && stamp.width == 8 && stamp.data.size() == 8,
            "invalid MAX sensor timestamp");
    if (!shutter) {
        require(scale.type == 's' && scale.width == 2 && scale.data.size() == 2 &&
                    be16(scale.data) > 0 && be16(scale.data) <= 32767,
                "invalid MAX sensor scale");
        out.scale = be16(scale.data);
    }
    if (motion && !counter.key.empty()) {
        require(counter.type == 'L' && counter.width == 4 && counter.data.size() == 4,
                "invalid MAX sensor counter");
        out.total = unsigned_value(counter.data);
    }
    if (rows.key == "GYRO")
        sensors.gyro_axes = imu_axes(matrix);
    if (rows.key == "ACCL")
        imu_axes(matrix);
    out.rows = rows.data;
    out.width = width;
    out.timestamp = unsigned_value(stamp.data);
    if (shutter)
        sensors.shutters.push_back(shutter_rows);
}

// Some MAX footage omits the device name. Validate any supplied name in the
// device with both attitude channels and retain the independent strip checks.
Sensors sensors(Bytes bytes, bool motion, bool read_accel) {
    Sensors result;
    while (!bytes.empty()) {
        auto device = take(bytes);
        if (device.key != "DEVC")
            continue;
        require(device.type == 0, "invalid GPMF device");
        Sensors values;
        Field name;
        while (!device.data.empty()) {
            const auto field = take(device.data);
            if (field.key == "DVNM") {
                require(name.key.empty() && field.type == 'c', "invalid GPMF device name");
                name = field;
            } else if (field.key == "STRM") {
                require(field.type == 0, "invalid GPMF stream");
                channel(field.data, values, motion, read_accel);
            }
        }
        if (values.camera.count() || values.gravity.count() || values.image.count()) {
            require(!result.camera.count() && values.camera.count() && values.gravity.count() &&
                        (name.key.empty() || name.data == "GoPro Max"),
                    "unsupported MAX device or missing sensor channels");
            result = std::move(values);
        }
    }
    require(result.camera.count(), "missing MAX device and sensor evidence");
    return result;
}

// ACCL is required by the reference input contract. The MAX orientation
// solver uses GRAV, so retain only the raw accelerometer clock and counters.
struct AccelerometerClock {
    static constexpr double nominal_hz = 200;
    std::uint64_t stamp = 0;
    std::size_t rows = 0;
    std::optional<std::uint64_t> total;
    double base_s = 0, step_s = 1 / nominal_hz;

    void append(const Channel& channel, std::uint64_t origin, double period_s) {
        const double us = channel.timestamp >= origin ? double(channel.timestamp - origin)
                                                      : -double(origin - channel.timestamp);
        if (rows == 0) {
            require(std::abs(us / 1e6) <= period_s, "invalid MAX ACCL start");
        } else {
            require(channel.timestamp > stamp, "non-increasing MAX ACCL clock");
            require(!total || !channel.total || *channel.total == *total + channel.count(),
                    "invalid MAX ACCL counter");
            step_s = double(channel.timestamp - stamp) / (1e6 * double(rows));
            const double ratio = step_s * nominal_hz;
            require(ratio >= .5 && ratio <= 2., "invalid MAX ACCL rate");
        }
        stamp = channel.timestamp;
        rows = channel.count();
        total = channel.total;
        base_s = us / 1e6 - .010;
    }

    void check_coverage(double last_frame_s, double period_s) const {
        require(rows > 0, "GoPro MAX requires an ACCL stream");
        const double last = base_s + double(rows - 1) * step_s;
        require(last + period_s >= last_frame_s, "incomplete MAX ACCL coverage");
    }
};

// Keep at most one raw packet while waiting for the next STMP to establish
// its sample interval. The output holds one angular velocity per video frame.
template <class T> struct GyroClock {
    std::vector<Vector3<T>> pending, rates;
    std::optional<std::uint64_t> total;
    std::uint64_t stamp = 0;
    double fps;
    double base_s = 0, step_s = 1. / 800;

    explicit GyroClock(double rate) : fps(rate) {}

    void sample(size_t frames, double frame_s, double until_s) {
        size_t row = 0;
        while (rates.size() < frames) {
            // A one-ULP difference can select the previous gyro sample at
            // an exact boundary. Use the same clock as the selected solver.
            const double index = double(rates.size());
            const double t = std::is_same_v<T, double> ? index / fps : index * frame_s;
            if (t >= until_s)
                break;
            while (row + 1 < pending.size() && base_s + double(row + 1) * step_s <= t)
                ++row;
            rates.push_back(pending[row]);
        }
    }

    void append(const Channel& c, Mat axes, std::uint64_t origin, size_t frames, double frame_s) {
        const double us = c.timestamp >= origin ? double(c.timestamp - origin)
                                                : -double(origin - c.timestamp);
        // The reference estimates 10 ms from the raw gyro to the image. CORI
        // and GRAV are already frame-synchronous and must never be shifted.
        const double next = us / 1e6 - .010;
        if (pending.empty()) {
            require(std::abs(us) <= 1e6 * frame_s && (!c.total || *c.total >= c.count()),
                    "invalid MAX gyro start");
        } else {
            require(c.timestamp > stamp, "non-increasing MAX gyro clock");
            require(c.total.has_value() == total.has_value() &&
                        (!total || *c.total == *total + c.count()),
                    "inconsistent MAX gyro counter");
            step_s = double(c.timestamp - stamp) / (1e6 * double(pending.size()));
            require(step_s >= .5 / 800 && step_s <= 2. / 800, "invalid MAX gyro rate");
            sample(frames, frame_s, next);
        }
        stamp = c.timestamp;
        total = c.total;
        base_s = next;
        pending.resize(c.count());
        const auto basis = axes.as<T>();
        for (size_t i = 0; i < c.count(); ++i)
            pending[i] = basis * c.vector<T>(i);
    }

    std::span<const Vector3<T>> finish(size_t frames, double frame_s) {
        if (pending.empty())
            return {};
        const double last = base_s + double(pending.size() - 1) * step_s;
        require(last + frame_s >= double(frames - 1) * frame_s, "incomplete MAX gyro coverage");
        sample(frames, frame_s, std::numeric_limits<double>::infinity());
        return std::span<const Vector3<T>>(rates).first(frames);
    }
};

// CORI/GRAV and optional IORI must describe the same rows within each packet
// for this profile. A counter may start midway through a recording chapter.
template <class T> struct Timeline {
    static constexpr bool reference = std::is_same_v<T, double>;
    struct Boundary {
        size_t poses, exposures;
    };
    std::int64_t ticks;
    std::vector<MotionQuaternion> attitudes;
    std::vector<Vec> carried_up;
    std::vector<ReferenceMaxFrame> precise;
    GyroClock<T> gyro;
    AccelerometerClock accel;
    std::vector<Boundary> packets;
    std::vector<double> shutter_errors;
    std::optional<std::uint64_t> origins[4];
    std::uint64_t start_us = 0;
    bool image = false, shutter = false;
    size_t frames;
    double period_s;

    Timeline(const AVStream& video, std::int64_t count)
        : gyro(av_q2d(video.avg_frame_rate)), frames(size_t(count)), period_s(1 / gyro.fps) {
        require(count > 0 && count <= 300000, "invalid MAX motion frame count");
        const auto period = av_inv_q(video.avg_frame_rate);
        ticks = av_rescale_q(1, period, video.time_base);
        require(ticks > 0 && ticks <= std::numeric_limits<std::int64_t>::max() / count &&
                    av_compare_ts(1, period, ticks, video.time_base) == 0,
                "nonintegral MAX frame clock");
        if constexpr (reference)
            precise.reserve(frames);
        else {
            attitudes.reserve(frames);
            carried_up.reserve(frames);
        }
    }

    size_t pose_count() const { return reference ? precise.size() : attitudes.size(); }

    double error_us(const Channel& c, size_t offset, int index) {
        const size_t end = offset + c.count();
        require(end <= frames + 2, "excessive MAX sensor count");
        auto& origin = origins[index];
        if (c.total) {
            require(*c.total >= end, "invalid MAX cumulative count");
            if (offset == 0)
                origin = *c.total - end;
            require(origin && *origin == *c.total - end, "gap in MAX sensor counter");
        } else {
            require(!origin, "missing MAX sensor counter");
        }
        const double us = c.timestamp >= start_us ? double(c.timestamp - start_us)
                                                  : -double(start_us - c.timestamp);
        return std::abs(us - double(offset) * period_s * 1e6);
    }

    void append(const Sensors& s) {
        const bool has_shutter = !s.shutters.empty();
        if (packets.empty()) {
            start_us = s.camera.timestamp;
            image = s.image.count() != 0;
            shutter = has_shutter;
        }
        const size_t count = s.camera.count(), at = pose_count();
        if (!packets.empty())
            require(bool(s.gyro.count()) == !gyro.pending.empty(), "missing MAX gyro packet");
        if (s.gyro.count())
            gyro.append(s.gyro, s.gyro_axes, start_us, frames, period_s);
        if constexpr (reference) {
            if (s.accel.count())
                accel.append(s.accel, start_us, period_s);
        }
        require(s.gravity.count() == count && s.image.count() == (image ? count : 0) &&
                    has_shutter == shutter,
                "inconsistent MAX sensor packet");
        require(error_us(s.camera, at, 0) <= 1000 && error_us(s.gravity, at, 1) <= 1000 &&
                    (!image || error_us(s.image, at, 2) <= 1000),
                "shifted MAX attitude clock");
        require(origins[0] == origins[1] && (!image || origins[0] == origins[2]),
                "inconsistent MAX attitude counters");
        size_t exposures = packets.empty() ? 0 : packets.back().exposures;
        // A MAX GPMF packet can carry several consecutive SHUT streams.
        for (const auto& group : s.shutters) {
            shutter_errors.push_back(error_us(group, exposures, 3));
            for (size_t i = 0; i < group.count(); ++i) {
                const auto bits = std::uint32_t(unsigned_value(group.rows.substr(4 * i, 4)));
                const float seconds = std::bit_cast<float>(bits);
                require(seconds > 0 && seconds <= 1, "invalid MAX exposure");
            }
            exposures += group.count();
        }
        for (size_t i = 0; i < count; ++i) {
            const auto body = s.camera.rotation<reference>(i, false);
            const auto roll = image ? s.image.rotation<reference>(i, true) : MotionQuaternion{};
            if constexpr (reference) {
                precise.push_back({body, roll, s.gravity.down<double>(i)});
            } else {
                carried_up.push_back(body.matrix() * (s.gravity.down<float>(i) * -1.f));
                attitudes.push_back(body * roll);
            }
        }
        packets.push_back({at + count, exposures});
    }

    void check_shutter(bool tail) const {
        const size_t n = shutter_errors.size(), count = packets.back().exposures;
        if (tail) {
            require(n >= 3 && n == packets.size() && image && shutter && origins[0] &&
                        origins[0] == origins[1] &&
                        origins[0] == origins[2] && origins[0] == origins[3] &&
                        (count == frames || count + 1 == frames),
                    "unverified MAX orientation tail");
        } else if (shutter) {
            require(count >= frames, "incomplete MAX exposure clock");
        }
        // A brief shutter timestamp error is distinct from a missing attitude.
        // Never relax the CORI, GRAV or IORI clock tolerance.
        size_t late = 0, run = 0;
        for (size_t i = 0; i < n; ++i) {
            const bool last = i + 1 == n;
            if (tail && !last) {
                const auto [poses, exposures] = packets[i];
                require(poses <= exposures + 2 && exposures <= poses + 1 &&
                            (i + 2 != n || poses == exposures || poses == exposures + 1),
                        "unaligned MAX exposure tail");
            }
            const auto error = shutter_errors[i];
            if (error <= 1000) {
                run = 0;
                continue;
            }
            ++late;
            ++run;
            const bool supported =
                tail ? error <= 13000 && run <= 5 && late * 2 < n &&
                           (!last || (count + 1 == frames && run == 1 && error <= 2000))
                     : !last && error <= 10000 && run <= 2 && late <= std::max<size_t>(1, n / 10) &&
                           origins[3] && count == pose_count();
            require(i > 0 && supported, "shifted MAX exposure clock");
        }
    }

    std::shared_ptr<const MaxMotion> finish() {
        const size_t count = pose_count();
        require(!packets.empty() && count + 1 >= frames, "incomplete MAX attitude");
        check_shutter(count + 1 == frames);
        const size_t usable = std::min(frames, count);
        const auto rates = gyro.finish(usable, period_s);
        if constexpr (reference) {
            require(!rates.empty(), "GoPro MAX requires a GYRO stream");
            accel.check_coverage(double(usable - 1) / gyro.fps, period_s);
            precise.resize(usable);
            return std::make_shared<MaxMotion>(
                MaxMotion{ticks, !rates.empty(), ReferenceOrientation(precise, gyro.fps, rates)});
        } else {
            attitudes.resize(usable);
            carried_up.resize(usable);
            return std::make_shared<MaxMotion>(MaxMotion{
                ticks, !rates.empty(), OrientationTrack(attitudes, carried_up, period_s, rates)});
        }
    }
};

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

std::size_t MaxMotion::index(std::int64_t pts) const {
    require(pts >= 0 && pts < end_pts() && pts % ticks == 0, "frame outside MAX attitude clock");
    return size_t(pts / ticks);
}

template <class T>
static std::shared_ptr<const MaxMotion> read_max(AVFormatContext& input, const AVStream& upper,
                                                 const AVStream& lower, bool motion) {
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
    std::optional<Timeline<T>> timeline;
    std::vector<AVDiscard> flags;
    if (motion) {
        timeline.emplace(upper, std::min(upper.nb_frames, lower.nb_frames));
        // Skip compressed video and audio while reading the timed metadata.
        // The caller rewinds before decoding and closes this context on error.
        for (unsigned j = 0; j < input.nb_streams; ++j) {
            auto* stream = input.streams[j];
            flags.push_back(stream->discard);
            if (stream != data)
                stream->discard = AVDISCARD_ALL;
        }
    }
    std::int64_t previous = -1;
    size_t bytes = 0;
    int skipped = 0;
    for (;;) {
        const int result = av_read_frame(&input, packet.get());
        if (result == AVERROR_EOF)
            break;
        check(result, "read MAX metadata");
        if (packet->stream_index == data->index) {
            require((previous < 0 ? packet->pts == 0 : packet->pts > previous) &&
                        packet->size > 0 && packet->size <= 1024 * 1024 &&
                        !(packet->flags & AV_PKT_FLAG_CORRUPT),
                    "invalid GPMF packet");
            bytes += size_t(packet->size);
            require(bytes <= 256 * 1024 * 1024, "excessive GPMF data");
            const auto payload = Bytes(reinterpret_cast<const char*>(packet->data), packet->size);
            const auto values = sensors(payload, motion, motion && std::is_same_v<T, double>);
            if (!timeline)
                return {};
            timeline->append(values);
            previous = packet->pts;
            skipped = 0;
        } else {
            require(++skipped < 512, "missing GPMF packet");
        }
        av_packet_unref(packet.get());
    }
    require(timeline && data->nb_frames == std::int64_t(timeline->packets.size()),
            "incomplete GPMF track");
    for (size_t j = 0; j < flags.size(); ++j)
        input.streams[j]->discard = flags[j];
    return timeline->finish();
}

std::shared_ptr<const MaxMotion> validate_max(AVFormatContext& input, const AVStream& upper,
                                             const AVStream& lower, bool motion, bool reference) {
    return reference ? read_max<double>(input, upper, lower, motion)
                     : read_max<float>(input, upper, lower, motion);
}
}
