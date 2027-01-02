#include "sisu360/sisu360.hpp"
#include "sisu360/shot.hpp"
#include "output.hpp"
#include "math.hpp"
#ifdef SISU360_CUDA
#include "gpu_profile.hpp"
#include "sisu360/cuda.hpp"
#endif
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>
#include "detail.hpp"
#include "motion.hpp"
#include <mutex>
#include <utility>
namespace py=pybind11;
using namespace sisu360;
using namespace pybind11::literals;
namespace {
class PythonSource {
    Source source;
    std::mutex mutex;

    // Arguments are values before releasing the GIL. Return by value so even
    // info() is copied while locked. Unlock before reacquiring the GIL.
    auto call(auto method, auto... args) {
        py::gil_scoped_release release;
        std::lock_guard lock(mutex);
        return (source.*method)(args...);
    }

  public:
    explicit PythonSource(Source value) : source(std::move(value)) {}
    Info info() { return call(&Source::info); }
    uint64_t decoded() { return call(&Source::decoded); }
    uint64_t seeks() { return call(&Source::seeks); }
    uint64_t downloads() { return call(&Source::downloads); }
    uint64_t seam_updates() { return call(&Source::seam_updates); }
    uint64_t demux_bytes() { return call(&Source::demux_bytes); }
    std::optional<Frame> next() { return call(&Source::next); }
    std::optional<Frame> seek(double seconds) { return call(&Source::seek, seconds); }
    std::optional<Frame> seek_pts(int64_t pts) { return call(&Source::seek_pts, pts); }
    void close() { call(&Source::close); }
};

py::array render_image(const View& view, auto project) {
    const auto stride = row_size(view);
    const auto type = view.bits == 8 ? py::dtype::of<uint8_t>() : py::dtype::of<uint16_t>();
    py::array image(type, {view.height, view.width, 3});
    void* data = image.mutable_data();
    {
        py::gil_scoped_release release;
        project(data, stride, stride * view.height);
    }
    return image;
}

py::array render(const Frame& frame, View view) {
    return render_image(view, [&](auto... target) { frame.render_into(view, target...); });
}

py::array lens_samples(const Frame& frame, View view) {
    row_size(view);
    py::array_t<float> pair({2, view.height, view.width, 3});
    std::span<float> output(pair.mutable_data(), static_cast<size_t>(pair.size()));
    {
        py::gil_scoped_release release;
        sample_lenses(frame, view, output);
    }
    return pair;
}

void write_output(const View& view, py::array& out, auto project) {
    const auto stride = row_size(view);
    const bool type_ok = view.bits == 8 ? py::isinstance<py::array_t<uint8_t>>(out)
                                        : py::isinstance<py::array_t<uint16_t>>(out);
    if (!type_ok || out.ndim() != 3 || out.shape(0) != view.height || out.shape(1) != view.width ||
        out.shape(2) != 3 || !out.writeable() || !out.owndata() ||
        !(out.flags() & py::array::c_style))
        throw std::invalid_argument("expected an owning, writable, C-contiguous HxWx3 array "
                                    "with matching native uint8 or uint16 depth");
    // Prevent Python threads from forcibly resizing the caller's array
    // during the write. Fresh, private images still release the GIL.
    project(out.mutable_data(), stride, stride * view.height);
}

void render_into(const Frame& frame, View view, py::array out) {
    write_output(view, out, [&](auto... target) { frame.render_into(view, target...); });
}

class PythonShot {
    Shot shot;
    std::mutex mutex;

    auto call(auto method, auto... args) {
        py::gil_scoped_release release;
        std::lock_guard lock(mutex);
        return (shot.*method)(args...);
    }

  public:
    explicit PythonShot(Shot value) : shot(std::move(value)) {}
    Info info() { return call(&Shot::info); }
    int frame_count() { return call(&Shot::frame_count); }
    std::vector<ShotSample> samples(int index) { return call(&Shot::samples, index); }

    py::dict decoder_counts() {
        std::lock_guard lock(mutex);
        const auto counts = detail::ShotAccess::decoder_counts(shot);
        return py::dict("seeks"_a = counts.seeks, "decoded"_a = counts.decoded,
                        "seam_updates"_a = counts.seam_updates);
    }

    py::array render(int index) {
        const auto plan = samples(index);
        return render_image(plan.front().view, [&](auto... target) {
            std::lock_guard lock(mutex);
            shot.render_into(index, target...);
        });
    }

    void render_into(int index, py::array out) {
        const auto plan = samples(index);
        write_output(plan.front().view, out, [&](auto... target) {
            std::lock_guard lock(mutex);
            shot.render_into(index, target...);
        });
    }

#ifdef SISU360_CUDA
    void render_device_into(int index, std::uintptr_t address, size_t pitch, size_t bytes,
                            int device, std::uintptr_t stream) {
        const DeviceTarget target{reinterpret_cast<void*>(address), pitch, bytes, device,
                                  reinterpret_cast<void*>(stream)};
        // Keep the Python owner's buffer exclusive through completion.
        std::lock_guard lock(mutex);
        render_shot_device(shot, index, target);
    }
#endif

    py::tuple render_timed(int index) {
        const auto plan = samples(index);
        detail::ShotAccess::StageTimes timing;
        auto image = render_image(plan.front().view, [&](auto... target) {
            std::lock_guard lock(mutex);
            detail::ShotAccess::render(shot, index, target..., {}, &timing);
        });
        const auto& gpu = timing.gpu;
        return py::make_tuple(
            image, py::dict("decode_s"_a = timing.decode_s, "upload_s"_a = timing.upload_s,
                            "reduction_s"_a = timing.reduction_s,
                            "seam_gather_s"_a = timing.seam_gather_s,
                            "seam_solve_s"_a = timing.seam_solve_s,
                            "exposure_s"_a = timing.exposure_s, "cuda_views"_a = gpu.views,
                            "cuda_allocation_s"_a = gpu.allocation_ms / 1000.,
                            "cuda_optics_s"_a = gpu.optics_ms / 1000.,
                            "cuda_optics_bytes"_a = gpu.optics_bytes,
                            "cuda_descriptors_s"_a = gpu.descriptors_ms / 1000.,
                            "cuda_descriptor_bytes"_a = gpu.descriptor_bytes,
                            "cuda_kernel_s"_a = gpu.kernel_ms / 1000.,
                            "cuda_status_s"_a = gpu.lens_flag_ms / 1000.,
                            "cuda_status_bytes"_a = gpu.lens_flag_bytes,
                            "cuda_exposure_allocations"_a = gpu.exposure_allocations,
                            "cuda_workspace_peak_bytes"_a = gpu.workspace_peak_bytes,
                            "cuda_output_s"_a = gpu.output_ms / 1000.,
                            "cuda_output_bytes"_a = gpu.output_bytes));
    }

    py::tuple verify(int index, const std::vector<std::string>& digests) {
        struct Part {
            int64_t pts;
            X4Motion::Timing timing{};
            std::vector<double> seam, poses;
        };
        const auto plan = samples(index);
        std::vector<Part> parts;
        auto image = render_image(plan.front().view, [&](auto... target) {
            std::lock_guard lock(mutex);
            detail::ShotAccess::render(shot, index, target..., [&](const Frame& frame,
                                                                 std::span<const View> views) {
                require(parts.size() < digests.size(), "missing source digest for exposure");
                require(matches_source(frame, digests[parts.size()]), "shot source digest mismatch");
                auto& part = parts.emplace_back();
                part.pts = frame.pts();
                if (const auto& motion = FrameAccess::get(frame).meta->motion) {
                    part.timing = motion->timing(part.pts);
                    part.seam.resize(120 * 5);
                    seam_values(frame, part.seam);
                }
                constexpr size_t values = 2 * 17 * 9;
                part.poses.resize(views.size() * values);
                for (std::size_t n = 0; n < views.size(); ++n)
                    pose_values(frame, views[n], {part.poses.data() + n * values, values});
            });
        });
        require(parts.size() == digests.size(), "extra source digest for exposure");
        py::list trace;
        for (const auto& part : parts)
            trace.append(py::dict("pts"_a = part.pts, "sensor_s"_a = part.timing.sensor_s,
                                  "exposure_s"_a = part.timing.exposure_s,
                                  "readout_s"_a = part.timing.readout_s,
                                  "seam"_a = part.seam, "poses"_a = part.poses));
        return py::make_tuple(image, trace);
    }
};

#ifdef SISU360_CUDA
py::tuple profile_views(const Frame& frame, std::vector<View> views, py::object targets) {
    GpuProfile profile;
    py::list images;
    if (!targets.is_none() && py::len(targets) != views.size())
        throw std::invalid_argument("need one target per view");
    for (const auto& view : views) {
        auto project = [&](auto... target) { profile.render(frame, view, target...); };
        if (targets.is_none()) {
            images.append(render_image(view, project));
        } else {
            py::object item = targets[py::int_(images.size())];
            if (!py::isinstance<py::array>(item))
                throw std::invalid_argument("expected a NumPy array");
            for (auto previous : images)
                if (previous.is(item))
                    throw std::invalid_argument("each view needs a distinct output");
            auto target = py::reinterpret_borrow<py::array>(item);
            write_output(view, target, project);
            images.append(target);
        }
    }
    py::dict stats("kernel_ms"_a = profile.kernel_ms, "lens_flag_ms"_a = profile.lens_flag_ms,
                   "output_ms"_a = profile.output_ms, "output_bytes"_a = profile.output_bytes,
                   "lens_flag_bytes"_a = profile.lens_flag_bytes,
                   "optics_bytes"_a = profile.optics_bytes, "optics_ms"_a = profile.optics_ms,
                   "workspace_peak_bytes"_a = profile.workspace_peak_bytes);
    if (profile.pooled) {
        stats["pool_used_peak_bytes"] = profile.pool_used_peak_bytes;
        stats["pool_reserved_peak_bytes"] = profile.pool_reserved_peak_bytes;
    }
    return py::make_tuple(images, stats);
}
#endif
}

PYBIND11_MODULE(_sisu360,m) {
    m.attr("__version__")=version;
    m.attr("pixel_revision") = pixel_revision;
#ifdef SISU360_CUDA
    m.def("_device_row_size", &row_size);
#endif
    py::class_<View>(m,"View")
        .def(py::init<int,int,double,double,double,double,std::string,std::string,int,std::string>(),
             "width"_a=1280,"height"_a=720,"yaw"_a=0,"pitch"_a=0,"roll"_a=0,"fov"_a=90,
             "projection"_a="rectilinear","stabilization"_a="camera","bits"_a=8,
             "interpolation"_a="bilinear")
#define VIEW_FIELD(name) .def_readonly(#name, &View::name)
        VIEW_FIELD(width) VIEW_FIELD(height) VIEW_FIELD(yaw) VIEW_FIELD(pitch)
        VIEW_FIELD(roll) VIEW_FIELD(fov) VIEW_FIELD(projection) VIEW_FIELD(stabilization)
        VIEW_FIELD(bits) VIEW_FIELD(interpolation);
#undef VIEW_FIELD
    py::class_<ShotKey>(m, "ShotKey")
        .def(py::init<double, double, std::string>(), "frame"_a, "value"_a, "ease"_a = "smooth")
        .def_readwrite("frame", &ShotKey::frame)
        .def_readwrite("value", &ShotKey::value)
        .def_readwrite("ease", &ShotKey::ease);
    py::class_<ShotSpec>(m, "ShotSpec")
        .def(py::init<>())
#define SHOT_FIELD(name) .def_readwrite(#name, &ShotSpec::name)
        SHOT_FIELD(duration_frames) SHOT_FIELD(width) SHOT_FIELD(height) SHOT_FIELD(bits)
        SHOT_FIELD(fps_num) SHOT_FIELD(fps_den) SHOT_FIELD(projection) SHOT_FIELD(stabilization)
        SHOT_FIELD(heading_smoothing_s) SHOT_FIELD(source_time_s) SHOT_FIELD(yaw_deg)
        SHOT_FIELD(pitch_deg) SHOT_FIELD(roll_deg) SHOT_FIELD(horizontal_fov_deg)
        SHOT_FIELD(virtual_shutter_angle_deg);
#undef SHOT_FIELD
    py::class_<ShotSample>(m, "ShotSample")
        .def_readonly("source_frame", &ShotSample::source_frame)
        .def_readonly("view", &ShotSample::view);
    py::class_<PythonShot>(m, "Shot")
        .def_property_readonly("info", &PythonShot::info)
        .def_property_readonly("frame_count", &PythonShot::frame_count)
        .def("samples", &PythonShot::samples, "output_index"_a)
        .def("render", &PythonShot::render, "output_index"_a)
        .def("render_into", &PythonShot::render_into, "output_index"_a, "out"_a.noconvert())
#ifdef SISU360_CUDA
        .def("_render_device_into", &PythonShot::render_device_into)
#endif
        .def("_verify", &PythonShot::verify, "output_index"_a, "source_digests"_a)
        .def("_decoder_counts", &PythonShot::decoder_counts)
        .def("_render_timed", &PythonShot::render_timed, "output_index"_a);
    m.def("open_shot",
          [](std::filesystem::path path, ShotSpec spec, std::string backend, std::string lens,
             std::filesystem::path proxy, bool preview, int start_frame,
             std::optional<int> end_frame, bool prefetch, bool software_decode,
             std::string color_grade) {
              py::gil_scoped_release release;
              ShotOptions options{.backend = std::move(backend), .lens = std::move(lens),
                                  .proxy = std::move(proxy), .preview = preview,
                                  .start_frame = start_frame, .end_frame = end_frame,
                                  .prefetch = prefetch, .software_decode = software_decode,
                                  .color_grade = std::move(color_grade)};
              return std::make_unique<PythonShot>(Shot(path, spec, options));
          },
          "path"_a, "spec"_a, "backend"_a = "cpu", "lens"_a = "auto",
          "proxy"_a = "", py::kw_only(), "preview"_a = false, "start_frame"_a = 0,
          "end_frame"_a = py::none(), "prefetch"_a = false, "software_decode"_a = false,
          "color_grade"_a = "none");
    py::class_<Info>(m,"Info")
#define FIELD(name) .def_readonly(#name,&Info::name)
        FIELD(layout) FIELD(model) FIELD(color) FIELD(calibration) FIELD(backend) FIELD(fallback)
        FIELD(lens) FIELD(proxy) FIELD(imu) FIELD(tracks) FIELD(width) FIELD(height) FIELD(num)
        FIELD(den) FIELD(start_pts) FIELD(fps) FIELD(duration)
        FIELD(firmware) FIELD(mode) FIELD(calibration_id) FIELD(capabilities) FIELD(warnings)
        FIELD(primaries) FIELD(transfer) FIELD(matrix) FIELD(range) FIELD(source_bits)
        FIELD(stream_probes) FIELD(motion_frames) FIELD(motion_step_pts) FIELD(lens_explicit)
        FIELD(seam) FIELD(orientation) FIELD(seam_reset_pts) FIELD(reframe_divisor)
        FIELD(seam_history) FIELD(output_color) FIELD(output_primaries) FIELD(output_transfer)
        FIELD(ilog_to_rec709);
#undef FIELD
    py::class_<Frame>(m,"Frame")
        .def_property_readonly("pts",&Frame::pts)
        .def_property_readonly("seconds",&Frame::seconds)
        .def_property_readonly("time_base",[](const Frame& f){return py::make_tuple(f.info().num,f.info().den);})
        .def("render",&render)
        .def("render_exposure", [](const Frame& frame, std::vector<View> views) {
            require(!views.empty() && views.size() <= 64, "expected 1 to 64 shutter samples");
            return render_image(views.front(), [&](auto... target) {
                frame.render_exposure_into(views, target...);
            });
        }, "views"_a, "Combine 1 to 64 reframe views of this picture before quantization.")
        .def("render_exposure_into", [](const Frame& frame, std::vector<View> views, py::array out) {
            require(!views.empty() && views.size() <= 64, "expected 1 to 64 shutter samples");
            write_output(views.front(), out, [&](auto... target) {
                frame.render_exposure_into(views, target...);
            });
        }, "views"_a, "out"_a.noconvert(),
        "Write one shutter exposure with the same target requirements as render_into.")
        .def("render_still", [](const Frame& frame, std::vector<View> views) {
            require(!views.empty() && views.size() <= 64, "expected 1 to 64 shutter samples");
            return render_image(views.front(), [&](auto... target) {
                frame.render_still_into(views, target...);
            });
        }, "views"_a, "Render reframe views at double size and average the developed RGB48 codes.")
        .def("render_still_into", [](const Frame& frame, std::vector<View> views, py::array out) {
            require(!views.empty() && views.size() <= 64, "expected 1 to 64 shutter samples");
            write_output(views.front(), out, [&](auto... target) {
                frame.render_still_into(views, target...);
            });
        }, "views"_a, "out"_a.noconvert(),
        "Render one reference still with the same target requirements as render_into.")
        .def("_lens_samples", &lens_samples, "view"_a,
             "Unblended front and rear BGR float samples. Missing rays are NaN.")
        .def("_matches_source", [](const Frame& frame, const py::bytes& expected) {
            return matches_source(frame, static_cast<std::string>(expected));
        }, "expected"_a, "Verify a private P010LE digest. Downloads device inputs for diagnostics.")
        .def("_seam", [](const Frame& frame) {
            py::array_t<double> bins({seam_steps, 5});
            seam_values(frame, {bins.mutable_data(), seam_steps * 5});
            return bins;
        }, "Diagnostic copy of discrete choices, radians and P010 offsets in azimuth order.")
        .def("_sensor_times", [](const Frame& frame) {
            const auto& data = FrameAccess::get(frame);
            require(data.meta->motion != nullptr, "X4 sensor timing requires motion data");
            const auto t = data.meta->motion->timing(data.pts);
            return py::dict("source_frame"_a = t.source_frame, "sensor_s"_a = t.sensor_s,
                            "exposure_s"_a = t.exposure_s, "readout_s"_a = t.readout_s);
        }, "X4 front and rear times in seconds. Sensor midpoints use the first IMU sample as zero.")
        .def("_poses", [](const Frame& frame, const View& view) {
            py::array_t<double> rotations({2, 17, 3, 3});
            pose_values(frame, view, {rotations.mutable_data(), 2 * 17 * 9});
            return rotations;
        }, "view"_a, "Camera-from-view matrices by lens and readout row, for local comparisons.")
        .def("render_into", &render_into, "view"_a, "out"_a.noconvert(),
             "Write to an exclusive, writable, owning, C-contiguous HxWx3 NumPy array. "
             "Use native uint8 or uint16 matching the view. This operation holds the GIL. "
             "Keep the array private until return and discard its contents on failure.")
#ifdef SISU360_CUDA
        .def("_profile_views", &profile_views, "views"_a, "targets"_a = py::none())
        .def("_render_device_into", [](const Frame& frame, const View& view,
                                      std::uintptr_t address, size_t pitch, size_t bytes,
                                      int device, std::uintptr_t stream, bool fine) {
            // The caller keeps the object owning the allocation alive and
            // exclusive. Keep the GIL while writing its buffer.
            const DeviceTarget target{reinterpret_cast<void*>(address), pitch, bytes, device,
                                      reinterpret_cast<void*>(stream)};
            if (fine)
                render_still_device(frame, {&view, 1}, target);
            else
                render_device(frame, view, target);
        })
#endif
        .def("render_views",[](const Frame& f,std::vector<View> views){
            py::list result;
            for(const auto& v:views) result.append(render(f,v));
            return result;
        });
    py::class_<PythonSource>(m, "Source")
        .def_property_readonly("info", &PythonSource::info)
        .def_property_readonly("decoded", &PythonSource::decoded)
        .def_property_readonly("seeks", &PythonSource::seeks)
        .def_property_readonly("downloads", &PythonSource::downloads)
        .def_property_readonly("seam_updates", &PythonSource::seam_updates)
        .def_property_readonly("demux_bytes", &PythonSource::demux_bytes)
        .def("next", &PythonSource::next)
        .def("seek", &PythonSource::seek)
        .def("seek_pts", &PythonSource::seek_pts, "pts"_a)
        .def("close", &PythonSource::close)
        .def("__enter__", [](PythonSource& s) -> PythonSource& { return s; },
             py::return_value_policy::reference_internal)
        .def("__exit__", [](PythonSource& s, py::args) { s.close(); });
    m.def(
        "reframe_divisor",
        [](int lens_height, const std::vector<View>& views) {
            return sisu360::reframe_divisor(lens_height, views);
        },
        "lens_height"_a, "views"_a, "Select a single X4 decode divisor for the whole shot.");
    m.def(
        "inspect",
        [](std::filesystem::path path, std::string layout, std::string backend, std::string lens,
           std::filesystem::path proxy, bool motion, std::string seam, std::string orientation,
           std::optional<int64_t> seam_reset_pts, int divisor, std::string seam_history,
           std::string color_grade, bool probe_streams) {
            py::gil_scoped_release release;
            return sisu360::inspect(path, {.layout = layout, .backend = backend, .lens = lens,
                .proxy = proxy, .motion = motion, .seam = seam, .orientation = orientation,
                .seam_reset_pts = seam_reset_pts, .reframe_divisor = divisor,
                .seam_history = seam_history, .color_grade = std::move(color_grade),
                .probe_streams = probe_streams});
        },
        "path"_a, "layout"_a = "auto", "backend"_a = "cpu", "lens"_a = "auto", "proxy"_a = "",
        "motion"_a = false, "seam"_a = "fixed", "orientation"_a = "native",
        "seam_reset_pts"_a = py::none(), "reframe_divisor"_a = 1, "seam_history"_a = "timeline",
        "color_grade"_a = "none", py::kw_only(), "probe_streams"_a = false);
    m.def(
        "open",
        [](std::filesystem::path path, std::string layout, std::string backend, std::string lens,
           std::filesystem::path proxy, bool motion, std::string seam, std::string orientation,
           std::optional<int64_t> seam_reset_pts, int divisor, std::string seam_history,
           std::string color_grade) {
            py::gil_scoped_release release;
            return std::make_unique<PythonSource>(
                sisu360::open(path, {.layout = layout, .backend = backend, .lens = lens,
                    .proxy = proxy, .motion = motion, .seam = seam, .orientation = orientation,
                    .seam_reset_pts = seam_reset_pts, .reframe_divisor = divisor,
                    .seam_history = seam_history, .color_grade = std::move(color_grade)}));
        },
        "path"_a, "layout"_a = "auto", "backend"_a = "cpu", "lens"_a = "auto", "proxy"_a = "",
        "motion"_a = false, "seam"_a = "fixed", "orientation"_a = "native",
        "seam_reset_pts"_a = py::none(), "reframe_divisor"_a = 1, "seam_history"_a = "timeline",
        "color_grade"_a = "none");
}
