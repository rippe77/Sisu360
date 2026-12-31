#include "sisu360/sisu360.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>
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
    uint64_t downloads() { return call(&Source::downloads); }
    std::optional<Frame> next() { return call(&Source::next); }
    std::optional<Frame> seek(double seconds) { return call(&Source::seek, seconds); }
    std::optional<Frame> seek_pts(int64_t pts) { return call(&Source::seek_pts, pts); }
    void close() { call(&Source::close); }
};

py::array render(const Frame& f,const View& v) {
    auto im=std::make_unique<Image>();
    View copy=v;
    {
        py::gil_scoped_release release;
        *im=f.render(copy);
    }
    auto p=im.get();
    py::capsule owner(p,[](void* data){delete static_cast<Image*>(data);});
    im.release();
    return py::array(p->bits==8?py::dtype::of<uint8_t>():py::dtype::of<uint16_t>(),
                     {p->height,p->width,3},p->data(),owner);
}
}

PYBIND11_MODULE(_sisu360,m) {
    m.attr("__version__")=version;
    py::class_<View>(m,"View")
        .def(py::init<int,int,double,double,double,double,std::string,std::string,int>(),
             "width"_a=1280,"height"_a=720,"yaw"_a=0,"pitch"_a=0,"roll"_a=0,"fov"_a=90,
             "projection"_a="rectilinear","stabilization"_a="camera","bits"_a=8);
    py::class_<Info>(m,"Info")
#define FIELD(name) .def_readonly(#name,&Info::name)
        FIELD(layout) FIELD(model) FIELD(color) FIELD(calibration) FIELD(backend) FIELD(fallback)
        FIELD(lens) FIELD(proxy) FIELD(imu) FIELD(tracks) FIELD(width) FIELD(height) FIELD(num)
        FIELD(den) FIELD(start_pts) FIELD(fps) FIELD(duration)
        FIELD(firmware) FIELD(mode) FIELD(calibration_id) FIELD(capabilities) FIELD(warnings)
        FIELD(primaries) FIELD(transfer) FIELD(matrix) FIELD(range) FIELD(source_bits)
        FIELD(stream_probes);
#undef FIELD
    py::class_<Frame>(m,"Frame")
        .def_property_readonly("pts",&Frame::pts)
        .def_property_readonly("seconds",&Frame::seconds)
        .def_property_readonly("time_base",[](const Frame& f){return py::make_tuple(f.info().num,f.info().den);})
        .def("render",&render)
        .def("render_views",[](const Frame& f,std::vector<View> views){
            py::list result;
            for(const auto& v:views) result.append(render(f,v));
            return result;
        });
    py::class_<PythonSource>(m, "Source")
        .def_property_readonly("info", &PythonSource::info)
        .def_property_readonly("decoded", &PythonSource::decoded)
        .def_property_readonly("downloads", &PythonSource::downloads)
        .def("next", &PythonSource::next)
        .def("seek", &PythonSource::seek)
        .def("seek_pts", &PythonSource::seek_pts, "pts"_a)
        .def("close", &PythonSource::close)
        .def("__enter__", [](PythonSource& s) -> PythonSource& { return s; },
             py::return_value_policy::reference_internal)
        .def("__exit__", [](PythonSource& s, py::args) { s.close(); });
    m.def("inspect",[](std::filesystem::path path, std::string layout, std::string backend,
                       std::string lens, std::filesystem::path proxy) {
        py::gil_scoped_release release;
        return sisu360::inspect(path, {layout, backend, lens, proxy});
    }, "path"_a, "layout"_a="auto", "backend"_a="cpu", "lens"_a="auto", "proxy"_a="");
    m.def("open",[](std::filesystem::path path,std::string layout,std::string backend,std::string lens,std::filesystem::path proxy, bool motion){
        py::gil_scoped_release release;
        return std::make_unique<PythonSource>(sisu360::open(path, {layout, backend, lens, proxy, motion}));
    },"path"_a,"layout"_a="auto","backend"_a="cpu","lens"_a="auto","proxy"_a="", "motion"_a=false);
}
