#include "detail.hpp"
#include "exposure.hpp"
#include "reference_camera.hpp"
#include "motion.hpp"
#include "reference_orientation.hpp"
#include "max.hpp"
#include "output.hpp"
#include "grid.cuh"
#include "reduction.cuh"
#include <algorithm>
#include <cstring>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>
extern "C" {
#include <libavutil/pixdesc.h>
}

#ifdef SISU360_CUDA
extern "C" {
#include <libavutil/hwcontext_cuda.h>
}
#include "gpu_profile.hpp"
#endif

namespace sisu360 {
Surface decoded_surface(const AVFrame& f) {
    Surface s;
    int format = f.format;
#ifdef SISU360_CUDA
    if (format == AV_PIX_FMT_CUDA) {
        require(f.hw_frames_ctx && f.hw_frames_ctx->data, "missing CUDA frame context");
        const auto* frames = reinterpret_cast<const AVHWFramesContext*>(f.hw_frames_ctx->data);
        require(frames->format == AV_PIX_FMT_CUDA, "invalid CUDA frame context");
        format = frames->sw_format;
    }
#endif
    s.width = f.width;
    s.height = f.height;
    require(!(s.width % 2 || s.height % 2), "even 420 dimensions required");
    switch (format) {
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_YUVJ420P:
        break;
    case AV_PIX_FMT_YUV420P10LE:
        s.depth = 10;
        break;
    case AV_PIX_FMT_NV12:
        s.packed = true;
        break;
    case AV_PIX_FMT_P010LE:
        s.packed = true;
        s.depth = 10;
        break;
    default:
        throw std::invalid_argument("unsupported pixel format");
    }
    for (int k = 0; k < 3; ++k) {
        s.planes[k] = f.data[k];
        s.pitch[k] = f.linesize[k];
    }
    s.full = f.color_range == AVCOL_RANGE_JPEG || format == AV_PIX_FMT_YUVJ420P;
    // Keep centered sampling for unspecified or unknown locations.
    int x, y;
    if (f.chroma_location != AVCHROMA_LOC_UNSPECIFIED &&
        av_chroma_location_enum_to_pos(&x, &y, f.chroma_location) == 0) {
        s.chroma_x = float(x) / 256;
        s.chroma_y = float(y) / 256;
    }
    if (f.colorspace == AVCOL_SPC_BT470BG || f.colorspace == AVCOL_SPC_SMPTE170M) {
        s.kr = .299f;
        s.kb = .114f;
    }
    if (f.colorspace == AVCOL_SPC_BT2020_NCL) {
        s.kr = .2627f;
        s.kb = .0593f;
    }
    return s;
}

namespace {
void validate_target(const View& v, void* dst, size_t stride, size_t bytes) {
    size_t minimum = row_size(v);
    require(dst && stride >= minimum && bytes >= minimum &&
                (bytes - minimum) / stride >= size_t(v.height - 1),
            "short target");
}

int projection_index(const View& v) {
    constexpr std::string_view names[] = {"rectilinear", "stereographic", "panini", "fisheye"};
    constexpr int limit[] = {145, 340, 175, 220};
    for (int i = 0; i < 4; ++i) {
        if (v.projection == names[i]) {
            require(v.fov >= 5 && v.fov <= limit[i], "FOV outside projection limits");
            return i;
        }
    }
    throw std::invalid_argument("unknown projection");
}

// The reference chooses one size for the whole shot, from the highest
// central pixel density. The vertical extent does not enter the decision.
double reference_focal(const View& v, int projection) {
    const double half = (v.fov * pi64 / 180) * .5;
    const double w = v.width * .5;
    switch (projection) {
    case 0:
        return w / reference::camera_tangent(half);
    case 1:
        return w / (2 * reference::camera_tangent(half * .5));
    case 2: {
        const auto angle = reference::camera_sincos(half);
        return w / (2 * angle.sin / (1 + angle.cos));
    }
    default:
        return w / half;
    }
}

double wrapped_degrees(double degrees) {
    // Both representations of a half turn and both signed zeros must
    // produce the same rotation, even for 16-bit output at the seam.
    const double wrapped = std::remainder(degrees, 360.);
    if (wrapped == 0.)
        return 0.;
    return wrapped == 180. ? -180. : wrapped;
}

float radians(double degrees) {
    return static_cast<float>(wrapped_degrees(degrees)) * rad;
}

// A job may refer to this view's immutable X4 row table. Keep its storage
// alive until every CPU worker or the synchronous CUDA launch has finished.
struct PreparedView {
    Job job{};
    std::optional<CellOptics> optics;

    PreparedView(const FrameData&, const View&, bool uncorrected = false);
    PreparedView(const PreparedView&) = delete;
    PreparedView& operator=(const PreparedView&) = delete;
};

void configure_camera(Job& j, const View& v) {
    require(std::isfinite(v.yaw) && std::isfinite(v.pitch) && std::isfinite(v.roll),
            "invalid angle");
    j.projection = projection_index(v);
    const float half = float(v.fov) * rad / 2;
    j.scale = (j.projection == 3 ? half : tanf(j.projection == 0 ? half : half / 2)) / v.width;
    j.view = ry(radians(v.yaw)) * rx(radians(v.pitch)) * rz(radians(v.roll));
    if (j.cells) {
        j.focal = reference_focal(v, j.projection);
        j.precise_view = reference_aim(v.yaw, v.pitch, v.roll);
        j.small = j.layout == 2 && j.focal * pi64 / 180 < 5;
    }
}

PreparedView::PreparedView(const FrameData& data, const View& v, bool uncorrected) {
    const int pictures = data.picture_count();
    const auto& info = data.meta->info;
    auto& j = job;
    j.supersample = v.interpolation == "bilinear_2x2";
    j.cells = v.interpolation == "reframe";
    j.grade = data.meta->grade.get();
    require(!j.grade || j.cells, "I-Log conversion requires reframe interpolation");
    require(v.interpolation == "bilinear" || v.interpolation == "cubic" || j.supersample || j.cells,
            "unknown interpolation");
    j.bits = v.bits;
    j.width = v.width;
    j.height = v.height;
    j.layout = info.layout == "insta" ? 1 : info.layout == "max_eac" ? 2 : 0;
    if (j.cells) {
        require(j.layout == 2 || (data.corrections && info.height / info.reframe_divisor >= 10),
                "reframe interpolation requires MAX EAC or a reframe seam");
        if (j.layout == 1)
            j.optics = &optics.emplace();
    }
    configure_camera(j, v);
    if (v.stabilization != "camera") {
        require(data.meta->motion || data.meta->max_motion, "motion not requested");
        Hold hold;
        if (v.stabilization == "world")
            hold = Hold::world;
        else if (v.stabilization == "camera_heading")
            hold = Hold::camera_heading;
        else if (v.stabilization == "fpv")
            hold = Hold::fpv;
        else
            throw std::invalid_argument("unknown stabilization");
        if (data.meta->max_motion) {
            // Stitched in-camera. A single projection applies to all faces.
            if (j.cells)
                j.image_from_world = data.meta->max_motion->world_to_image64(data.pts, hold);
            else
                j.view = data.meta->max_motion->world_to_image(data.pts, hold) * j.view;
        } else {
            if (optics) {
                data.meta->motion->pose_rows(data.pts, optics->pose, hold);
                for (int k = 0; k < 2; ++k)
                    for (int row = 0; row <= 16; ++row)
                        j.pose[k][row] = optics->pose[k][row].as<float>();
            } else {
                data.meta->motion->pose_rows(data.pts, j.pose, hold);
            }
            j.rolling = true;
        }
    }
    j.adaptive = data.corrections && !uncorrected;
    if (j.adaptive) {
        for (int i = 0; i < seam_steps; ++i) {
            const auto& bin = (*data.corrections)[i];
            j.shifts[i] = {float(bin.apart), bin.colour};
            if (optics)
                optics->apart[i] = bin.apart;
        }
    }
    for (int k = 0; k < 2; k++) {
        j.lens[k] = data.meta->lens[k];
        if (optics)
            optics->lens[k] = data.meta->sampling_lens[k];
        auto& f = *data.pic[k % pictures];
        require(f.width == info.width / info.reframe_divisor &&
                    f.height == info.height / info.reframe_divisor,
                "source dimensions changed");
        require((f.format == AV_PIX_FMT_CUDA) == (data.pic[0]->format == AV_PIX_FMT_CUDA),
                "inconsistent frame storage");
        j.surface[k] = decoded_surface(f);
        j.surface[k].cubic = v.interpolation == "cubic" || j.cells;
        if (j.cells)
            require(j.surface[k].kr == .2126f && j.surface[k].kb == .0722f,
                    "reframe interpolation requires BT.709 matrix");
        if (j.adaptive || j.cells) {
            j.surface[k].reference_levels = true;
            j.surface[k].chroma_x = 0;
            j.surface[k].chroma_y = .5f;
        }
    }
}

// The reference advances each attribute by one rounded addition per
// column. On the CPU each scanline can keep that value between pixels.
template <class T> struct Scanline {
    T value, delta;

    Scanline(T a, T b, T c, T d, float down)
        : value(grid::mix(a, c, down)),
          delta((grid::mix(b, d, down) - value) * (1.f / grid::size)) {}

    T next() {
        const auto current = value;
        value = value + delta;
        return current;
    }
};

int single_lens(const grid::Corner* points) {
    const int k = points[0].weight[0] == 1 ? 0 : 1;
    for (int i = 0; i < 4; ++i) {
        const auto& p = points[i];
        if (p.weight[k] != 1 || p.weight[1 - k] != 0 || !p.lens[k].visible || p.extended[k])
            return -1;
    }
    return k;
}

template <class Write>
bool draw_single_lens(const Job& job, const grid::Corner* points, int k, int left, int top,
                      int columns, int rows, Write write) {
    const auto& s = job.surface[k];
    const reference::Region region{s, s.width == s.height ? 0 : k * s.height};
    const auto& a = points[0].lens[k];
    const auto& b = points[1].lens[k];
    const auto& c = points[2].lens[k];
    const auto& d = points[3].lens[k];
    const float edge = float(s.height - 8);
    for (int dy = 0; dy < rows; ++dy) {
        const float down = float(dy) / grid::size;
        Scanline u(a.u, b.u, c.u, d.u, down);
        Scanline v(a.v, b.v, c.v, d.v, down);
        Scanline shift(points[0].colour, points[1].colour, points[2].colour,
                       points[3].colour, down);
        for (int dx = 0; dx < columns; ++dx) {
            const float x = u.next(), y = v.next();
            const Vec correction = shift.next();
            Vec colour;
            if (inside_lens(x, y, s.height)) {
                const auto pixel = region.interior(bounded(x, 2.f, edge), bounded(y, 2.f, edge));
                const auto bgr = reference::to_bgr(pixel + (k ? correction * -1.f : correction));
                colour = reference::grade_bgr(job.grade, bgr);
            } else if (!grid::sample(job, points, left + dx, top + dy, colour)) {
                return false;
            }
            write(dx, dy, colour);
        }
    }
    return true;
}

// A worker walks one strip left to right. Adjacent cells share two
// corners, including the full-precision rolling shutter calculation.
template <class Point> struct Cell {
    Point points[4]{};

    void advance(const Job& job, int left, int top) {
        if (job.small)
            return;
        if (left == 0) {
            grid::corner(job, left, top, 0, points);
            grid::corner(job, left, top, 2, points);
        } else {
            points[0] = points[1];
            points[2] = points[3];
        }
        grid::corner(job, left, top, 1, points);
        grid::corner(job, left, top, 3, points);
    }

    template <class Write>
    bool draw(const Job& job, int left, int top, int columns, int rows, Write write) const {
        if constexpr (std::is_same_v<Point, grid::Corner>) {
            const int k = single_lens(points);
            if (k >= 0)
                return draw_single_lens(job, points, k, left, top, columns, rows, write);
        }
        for (int dy = 0; dy < rows; ++dy)
            for (int dx = 0; dx < columns; ++dx) {
                Vec colour;
                if (!grid::sample(job, points, left + dx, top + dy, colour))
                    return false;
                write(dx, dy, colour);
            }
        return true;
    }
};

template <class Point>
void render_cells(const Job& j, void* dst, size_t stride) {
    int uncovered = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : uncovered) if (j.width * j.height >= 64000)
#endif
    for (int top = 0; top < j.height; top += grid::size) {
        Cell<Point> cell;
        for (int left = 0; left < j.width; left += grid::size) {
            cell.advance(j, left, top);
            const int rows = std::min(j.height - top, grid::size);
            const int columns = std::min(j.width - left, grid::size);
            if (!cell.draw(j, left, top, columns, rows, [&](int dx, int dy, Vec colour) {
                    auto* row = static_cast<uint8_t*>(dst) + stride * (top + dy);
                    store_color(j, colour, row + (left + dx) * 3 * (j.bits / 8));
                }))
                uncovered = 1;
        }
    }
    require(!uncovered, "uncovered ray in lens projection");
}

template <class Point>
void expose_cpu(std::span<const Job> jobs, grid::Pass pass, void* dst, size_t pitch) {
    const auto& first = jobs.front();
    constexpr int size = grid::size;
    int uncovered = 0;
#ifdef _OPENMP
    // A band crossing the seam can cost more on every shutter sample.
    // Assign complete bands as workers finish, keeping the sample order per pixel.
#pragma omp parallel for schedule(dynamic) reduction(| : uncovered) if (first.width * first.height >= 64000)
#endif
    for (int top = 0; top < first.height; top += size) {
        const int rows = std::min(first.height - top, size);
        Cell<Point> cells[grid::max_samples];
        for (int left = 0; left < first.width; left += size) {
            const int columns = std::min(first.width - left, size);
            grid::Light tile[size][size]{};
            if (pass.resume)
                for (int dy = 0; dy < rows; ++dy)
                    for (int dx = 0; dx < columns; ++dx)
                        tile[dy][dx] = pass.start((top + dy) * first.width + left + dx);
            for (size_t i = 0; i < jobs.size(); ++i) {
                const auto& job = jobs[i];
                cells[i].advance(job, left, top);
                if (!cells[i].draw(job, left, top, columns, rows, [&](int dx, int dy, Vec colour) {
                        tile[dy][dx].add(colour);
                    }))
                    uncovered = 1;
            }
            for (int dy = 0; dy < rows; ++dy)
                for (int dx = 0; dx < columns; ++dx)
                    pass.finish(first, left + dx, top + dy, tile[dy][dx],
                                static_cast<uint8_t*>(dst), pitch);
        }
    }
    require(!uncovered, "uncovered ray in lens projection");
}

const View& first_view(std::span<const View> views) {
    require(!views.empty() && views.size() <= grid::max_samples, "expected 1 to 64 shutter samples");
    return views.front();
}

template <bool Supersample>
void render_cpu(const Job& j, void* dst, size_t stride) {
    int uncovered = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : uncovered) if (j.width * j.height >= 64000)
#endif
    for (int y = 0; y < j.height; y++) {
        auto row = static_cast<uint8_t*>(dst) + stride * y;
        for (int x = 0; x < j.width; x++) {
            if (!write_pixel<Supersample>(j, x, y, row + x * 3 * (j.bits / 8))) {
                uncovered = 1;
                break;
            }
        }
    }
    require(!uncovered, "uncovered ray in lens projection");
}

#ifdef SISU360_CUDA
const AVCUDADeviceContext& cuda_source(const FrameData& data) {
    const int count = data.picture_count();
    auto device_of = [](const AVFrame& f) {
        if (f.format != AV_PIX_FMT_CUDA || !f.hw_frames_ctx)
            throw std::invalid_argument("CUDA source required");
        const auto* frames = reinterpret_cast<const AVHWFramesContext*>(f.hw_frames_ctx->data);
        if (!frames || !frames->device_ctx || frames->device_ctx->type != AV_HWDEVICE_TYPE_CUDA)
            throw std::invalid_argument("missing CUDA device");
        const auto* device = static_cast<const AVCUDADeviceContext*>(frames->device_ctx->hwctx);
        if (!device || !device->cuda_ctx)
            throw std::invalid_argument("missing CUDA context");
        return device;
    };
    const auto* input = device_of(*data.pic[0]);
    if (count == 2)
        require(input == device_of(*data.pic[1]), "mismatched CUDA device");
    return *input;
}
#endif
} // namespace

double reference::focal(const View& view) {
    row_size(view);
    return reference_focal(view, projection_index(view));
}

Vec64 reference::direction(const View& view, double x, double y) {
    const int projection = projection_index(view);
    return reference_aim(view.yaw, view.pitch, view.roll) *
           view_ray(projection, reference_focal(view, projection), x - (view.width - 1) * .5,
                    y - (view.height - 1) * .5);
}

int reframe_divisor(int lens_height, std::span<const View> views) {
    require(lens_height > 0 && lens_height <= 16384 && lens_height % 2 == 0,
            "invalid X4 lens height");
    require(!views.empty(), "shot must contain a view");
    double finest = 0;
    for (const auto& view : views) {
        row_size(view);
        const double focal = reference_focal(view, projection_index(view));
        finest = std::max(finest, focal * pi64 / 180);
    }
    const double needed = finest * 200 * 1.5;
    int side = lens_height;
    while (side % 32 == 0 && side / 2 >= needed)
        side /= 2;
    const int divisor = lens_height / side;
    require(divisor <= 128, "unsupported X4 reduction divisor");
    return divisor;
}

// Reduce only synchronized pictures in logical front/rear order. Keep
// both inputs alive until the last footprint across their join is read.
void reduce_x4(FrameData& data, AVBufferRef* pool) {
    const int count = data.picture_count();
    const auto& info = data.meta->info;
    reference::Reduction source{{}, info.reframe_divisor};
    for (int k = 0; k < count; ++k) {
        const auto& f = *data.pic[k];
        require(f.width == info.width && f.height == info.height, "source dimensions changed");
        require((f.format == AV_PIX_FMT_CUDA) == bool(pool), "inconsistent X4 reduction storage");
        auto& s = source.input[k];
        s = decoded_surface(f);
        require(f.colorspace == AVCOL_SPC_BT709 &&
                    (f.color_range == AVCOL_RANGE_MPEG || f.color_range == AVCOL_RANGE_JPEG) &&
                    s.full == (info.range == "pc"),
                "X4 reduction requires consistent BT.709 matrix and range");
        require(s.chroma_y == .5f && (s.chroma_x == 0 || s.chroma_x == .5f),
                "unsupported X4 reduction chroma location");
        const auto& front = source.input[0];
        require(s.depth == front.depth && s.chroma_x == front.chroma_x && s.full == front.full,
                "reference reduction requires matching lens formats");
    }
    Picture result[2];
    for (int k = 0; k < count; ++k) {
        result[k] = picture();
        AVFrame& out = *result[k];
        if (pool) {
            check(av_hwframe_get_buffer(pool, &out, 0), "allocate reduced X4 device frame");
        } else {
            out.width = info.width / info.reframe_divisor;
            out.height = info.height / info.reframe_divisor;
            out.format = AV_PIX_FMT_P010LE;
            check(av_frame_get_buffer(&out, 32), "allocate reduced X4 frame");
        }
        const AVFrame& in = *data.pic[k];
        out.pts = in.pts;
        out.duration = in.duration;
        out.color_range = AVCOL_RANGE_MPEG;
        out.colorspace = AVCOL_SPC_BT709;
        out.chroma_location = AVCHROMA_LOC_LEFT;
        const reference::ReducedPicture dst{{out.data[0], out.data[1]},
                                            {out.linesize[0], out.linesize[1]},
                                            out.width,
                                            out.height,
                                            k * out.width};
#ifdef SISU360_CUDA
        if (pool) {
            const auto& device = cuda_source(data);
            reduce_cuda(source, dst, device.cuda_ctx, device.stream);
            continue;
        }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (dst.width * dst.height >= 64000)
#endif
        for (int y = 0; y < dst.height; ++y)
            for (int x = 0; x < dst.width; ++x)
                dst.write(source, x, y);
    }
    for (int k = 0; k < count; ++k)
        data.pic[k] = std::move(result[k]);
}

std::vector<seam::Spot> seam_spots(const Metadata& m) {
    const int side = m.info.height / m.info.reframe_divisor;
    const auto index = [side](double coordinate) {
        require(std::isfinite(coordinate), "invalid seam sample coordinate");
        return int(float(std::clamp(coordinate, 0., double(side - 1))) + .5f);
    };
    std::vector<seam::Spot> grid(seam::count);
    for (int c = 0; c < seam_steps * seam::columns; ++c) {
        const double angle = 2 * std::numbers::pi * ((c + .5) / seam::columns - .5) / seam_steps;
        for (int r = 0; r < seam::rows; ++r) {
            const double elevation = (r - seam::rows / 2) * seam::row_height;
            const double x = std::cos(elevation) * std::cos(angle);
            const double y = std::cos(elevation) * std::sin(angle);
            const double z = std::sin(elevation);
            auto& spot = grid[c * seam::rows + r];
            for (int k = 0; k < 2; ++k) {
                const auto& lens = m.sampling_lens[k];
                const Vec64 ray = (lens.transform * Vec64{x, y, z}).unit();
                const auto point = project_aligned(lens, ray.x, ray.y, ray.z);
                require(point.visible, "lens cannot project seam strip");
                const int start = m.info.tracks == 1 ? k * side : 0;
                spot.x[k] = static_cast<uint16_t>(start + index(point.u));
                spot.y[k] = static_cast<uint16_t>(index(point.v));
            }
        }
    }
    return grid;
}

void sample_overlap(const FrameData& data, std::span<const seam::Spot> grid,
                    std::span<seam::Pair> output, [[maybe_unused]] seam::DeviceSamples* samples) {
    const int pictures = data.picture_count();
    const auto& info = data.meta->info;
    require(grid.size() == seam::count && output.size() == grid.size(), "invalid overlap grid");
    Surface input[2];
    for (int k = 0; k < 2; ++k) {
        const auto& pic = *data.pic[k % pictures];
        require(pic.width == info.width / info.reframe_divisor &&
                    pic.height == info.height / info.reframe_divisor,
                "source dimensions changed");
        require((pic.format == AV_PIX_FMT_CUDA) == (info.backend == "cuda"),
                "inconsistent overlap storage");
        input[k] = decoded_surface(pic);
        require(input[k].kr == .2126f && input[k].kb == .0722f,
                "reference seam requires BT.709 matrix");
    }
#ifdef SISU360_CUDA
    if (info.backend == "cuda") {
        const auto& device = cuda_source(data);
        require(samples != nullptr, "missing CUDA overlap storage");
        gather_cuda(input[0], input[1], samples, output.data(), device.cuda_ctx, device.stream);
        return;
    }
#endif
    for (size_t i = 0; i < grid.size(); ++i)
        output[i] = seam::gather(input[0], input[1], grid[i]);
}

Image Frame::render(const View& v) const {
    Image im{v.width, v.height, v.bits, row_size(v), {}};
    im.pixels.resize(im.stride * im.height);
    render_into(v, im.data(), im.stride, im.pixels.size());
    return im;
}
void Frame::render_into(const View& v, void* dst, size_t stride, size_t bytes) const {
    validate_target(v, dst, stride, bytes);
    const auto& input = data();
    const PreparedView prepared(input, v);
    const auto& j = prepared.job;
#ifdef SISU360_CUDA
    if (input.pic[0]->format == AV_PIX_FMT_CUDA) {
        const auto& device = cuda_source(input);
        project_cuda_to_host(j, device.cuda_ctx, device.stream, dst, stride);
        return;
    }
#endif
    if (j.cells && j.layout == 1)
        render_cells<grid::Corner>(j, dst, stride);
    else if (j.cells && !j.small)
        render_cells<FacePoint>(j, dst, stride);
    else if (j.supersample)
        render_cpu<true>(j, dst, stride);
    else
        render_cpu<false>(j, dst, stride);
}

reference::Exposure::Exposure(const View& view, size_t samples, void* output, size_t pitch,
                              size_t bytes, const DeviceTarget* device)
    : format_(view), total_(samples), output_(output), pitch_(pitch), bytes_(bytes), device_(device) {
    require(samples >= 1 && samples <= grid::max_samples, "expected 1 to 64 shutter samples");
    require(view.interpolation == "reframe", "exposure requires reframe interpolation");
    validate_target(view, output, pitch, bytes);
}

void reference::Exposure::add(const Frame& frame, std::span<const View> views,
                              [[maybe_unused]] GpuProfile* profile,
                              [[maybe_unused]] ExposureWorkspace* workspace) {
    require(!views.empty() && views.size() <= total_ - count_, "invalid exposure sample count");
    const auto& data = FrameAccess::get(frame);
    require(!source_ || source_ == data.meta, "different sources in exposure");
    for (const auto& v : views)
        require(v.width == format_.width && v.height == format_.height && v.bits == format_.bits &&
                    v.projection == format_.projection && v.stabilization == format_.stabilization &&
                    v.interpolation == "reframe",
                "inconsistent exposure views");
#ifndef SISU360_CUDA
    require(!device_, "CUDA build required");
#endif
    if (total_ == 1) {
#ifdef SISU360_CUDA
        if (workspace && data.pic[0]->format == AV_PIX_FMT_CUDA &&
            (!device_ || data.meta->info.layout == "insta")) {
            // Shots own one workspace across both single and multi-sample draws.
            // MAX needs no scratch when it writes directly into a device target.
            PreparedView single(data, views.front());
            const auto& device = cuda_source(data);
            expose_cuda({&single.job, 1}, {nullptr, 1.f, false}, device_levels_, device.cuda_ctx,
                        device.stream, output_, pitch_, device_, profile, workspace);
        } else if (device_)
            render_device(frame, views.front(), *device_);
        else if (profile && data.pic[0]->format == AV_PIX_FMT_CUDA)
            profile->render(frame, views.front(), output_, pitch_, bytes_);
        else
#endif
            frame.render_into(views.front(), output_, pitch_, bytes_);
        count_ = 1;
        return;
    }
    const PreparedView first(data, views.front());
    // Each group shares one pose table and seam. Keep first alive through
    // the synchronous launch so every copied optics pointer remains valid.
    std::vector<Job> jobs(views.size(), first.job);
    for (size_t i = 1; i < jobs.size(); ++i)
        configure_camera(jobs[i], views[i]);
    const bool final = count_ + views.size() == total_;
    grid::Pass pass{nullptr, final ? 1.f / float(total_) : 0.f, count_ > 0};
#ifdef SISU360_CUDA
    if (device_ || data.pic[0]->format == AV_PIX_FMT_CUDA) {
        const auto& device = cuda_source(data);
        expose_cuda(jobs, pass, device_levels_, device.cuda_ctx, device.stream, output_, pitch_,
                    device_, profile, workspace);
    } else
#endif
    {
        if (!final && !count_)
            levels_.resize(size_t(format_.width) * format_.height);
        pass.levels = levels_.data();
        if (first.job.layout == 1)
            expose_cpu<grid::Corner>(jobs, pass, output_, pitch_);
        else
            expose_cpu<FacePoint>(jobs, pass, output_, pitch_);
    }
    source_ = data.meta;
    count_ += views.size();
}

Image Frame::render_exposure(std::span<const View> views) const {
    const auto& v = first_view(views);
    Image result{v.width, v.height, v.bits, row_size(v), {}};
    result.pixels.resize(result.stride * result.height);
    render_exposure_into(views, result.data(), result.stride, result.pixels.size());
    return result;
}

void Frame::render_exposure_into(std::span<const View> views, void* dst, size_t stride,
                                 size_t bytes) const {
    reference::Exposure exposure(first_view(views), views.size(), dst, stride, bytes);
    exposure.add(*this, views);
}

#ifdef SISU360_CUDA
void render_exposure_device(const Frame& frame, std::span<const View> views,
                            const DeviceTarget& target) {
    reference::Exposure exposure(first_view(views), views.size(), target.data, target.pitch,
                                 target.bytes, &target);
    exposure.add(frame, views);
}
#endif

Image Frame::render_still(std::span<const View> views) const {
    const auto& v = first_view(views);
    Image result{v.width, v.height, v.bits, row_size(v), {}};
    result.pixels.resize(result.stride * result.height);
    render_still_into(views, result.data(), result.stride, result.pixels.size());
    return result;
}

namespace {
std::vector<View> fine_views(std::span<const View> views) {
    const auto& v = first_view(views);
    // Scaling the focal length and the pixel centre together gives the
    // fork's (pixel + 0.5) / 2 - 0.5 sampling grid. The retained picture
    // keeps the lens reduction chosen from the final output size.
    std::vector<View> fine(views.begin(), views.end());
    for (auto& sample : fine) {
        require(sample.width == v.width && sample.height == v.height && sample.bits == v.bits,
                "inconsistent still views");
        sample.width *= 2;
        sample.height *= 2;
        sample.bits = 16;
    }
    row_size(fine.front());
    return fine;
}
} // namespace

void Frame::render_still_into(std::span<const View> views, void* dst, size_t stride,
                              size_t bytes) const {
    const auto& v = first_view(views);
    validate_target(v, dst, stride, bytes);
    const auto fine = fine_views(views);
#ifdef SISU360_CUDA
    const auto& data = FrameAccess::get(*this);
    if (data.pic[0]->format == AV_PIX_FMT_CUDA) {
        const auto& device = cuda_source(data);
        still_cuda(*this, fine, v, device.cuda_ctx, device.stream, dst, stride, nullptr);
        return;
    }
#endif
    const auto high = render_exposure(fine);
    const int depth = v.bits / 8;
    const auto* pixels = high.pixels.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (v.width * v.height >= 64000)
#endif
    for (int y = 0; y < v.height; ++y) {
        const auto* above = pixels + 2 * y * high.stride;
        const auto* below = above + high.stride;
        auto* out = static_cast<uint8_t*>(dst) + y * stride;
        for (int x = 0; x < v.width; ++x) {
            for (int c = 0; c < 3; ++c) {
                uint16_t a, b, d, e;
                const auto offset = 12 * x + 2 * c;
                std::memcpy(&a, above + offset, 2);
                std::memcpy(&b, above + offset + 6, 2);
                std::memcpy(&d, below + offset, 2);
                std::memcpy(&e, below + offset + 6, 2);
                const auto code = reference::box_average(a, b, d, e);
                if (depth == 1)
                    *out = reference::box_bgr8(code);
                else
                    std::memcpy(out, &code, 2);
                out += depth;
            }
        }
    }
}

#ifdef SISU360_CUDA
void render_still_device(const Frame& frame, std::span<const View> views,
                         const DeviceTarget& target) {
    const auto& v = first_view(views);
    validate_target(v, target.data, target.pitch, target.bytes);
    const auto fine = fine_views(views);
    const auto& device = cuda_source(FrameAccess::get(frame));
    still_cuda(frame, fine, v, device.cuda_ctx, device.stream, target.data, target.pitch, &target);
}
#endif

void pose_values(const Frame& frame, const View& view, std::span<double> values) {
    row_size(view);
    require(values.size() == 2 * 17 * 9, "incorrect rotation count");
    const PreparedView prepared(FrameAccess::get(frame), view);
    const auto& j = prepared.job;
    for (int side = 0; side < 2; ++side) {
        for (int row = 0; row <= 16; ++row) {
            Mat64 p;
            if (j.optics && j.rolling)
                p = j.optics->pose[side][row] * j.precise_view;
            else if (j.cells)
                p = j.image_from_world * j.precise_view;
            else
                p = (j.rolling ? j.pose[side][row] * j.view : j.view).as<double>();
            // Row-major camera-from-view matrices, including the virtual aim.
            for (double v : {p.a.x, p.b.x, p.c.x, p.a.y, p.b.y, p.c.y, p.a.z, p.b.z, p.c.z}) {
                values.front() = v;
                values = values.subspan(1);
            }
        }
    }
}

void seam_values(const Frame& frame, std::span<double> values) {
    const auto& data = FrameAccess::get(frame);
    require(data.corrections && values.size() == seam_steps * 5, "no reference seam");
    for (const auto& bin : *data.corrections) {
        values[0] = bin.choice;
        values[1] = bin.apart;
        values[2] = bin.colour.x;
        values[3] = bin.colour.y;
        values[4] = bin.colour.z;
        values = values.subspan(5);
    }
}

void sample_lenses(const Frame& frame, const View& view, std::span<float> samples) {
    const auto& input = FrameAccess::get(frame);
    require(input.meta->info.layout == "insta", "dual lenses required");
    require(input.pic[0]->format != AV_PIX_FMT_CUDA, "host picture required");
    row_size(view);
    const size_t count = size_t(view.width) * view.height * 3;
    require(samples.size() == 2 * count, "incorrect lens sample count");
    const PreparedView prepared(input, view, true);
    const auto& j = prepared.job;
    require(!j.supersample && !j.cells, "lens diagnostic requires single-ray sampling");
    constexpr float missing = std::numeric_limits<float>::quiet_NaN();
    for (int y = 0; y < j.height; ++y) {
        const float v = float(2 * y + 1 - j.height) * j.scale;
        for (int x = 0; x < j.width; ++x) {
            const float u = float(2 * x + 1 - j.width) * j.scale;
            const Vec direction = j.view * ray(j, u, v);
            for (int k = 0; k < 2; ++k) {
                Vec color;
                if (!lens_pixel(j, direction, k, color))
                    color = {missing, missing, missing};
                const size_t i = k * count + 3 * (y * j.width + x);
                samples[i] = color.x;
                samples[i + 1] = color.y;
                samples[i + 2] = color.z;
            }
        }
    }
}

#ifdef SISU360_CUDA
void GpuProfile::render(const Frame& frame, const View& v, void* dst, size_t stride,
                        size_t bytes) {
    validate_target(v, dst, stride, bytes);
    const auto& data = FrameAccess::get(frame);
    const auto& device = cuda_source(data);
    project_cuda_to_host(PreparedView(data, v).job, device.cuda_ctx, device.stream, dst, stride,
                         this);
}

void render_device(const Frame& frame, const View& v, const DeviceTarget& target) {
    validate_target(v, target.data, target.pitch, target.bytes);
    const auto& data = FrameAccess::get(frame);
    const auto& device = cuda_source(data);
    project_cuda(PreparedView(data, v).job, device.cuda_ctx, device.stream, target);
}
#endif
} // namespace sisu360
