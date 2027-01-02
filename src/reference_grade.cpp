// Reference I-Log curve, gamut and display fit from reframe360 grade.blood.
#include "detail.hpp"
#ifdef SISU360_CUDA
#include "cuda_context.hpp"
extern "C" {
#include <libavutil/hwcontext_cuda.h>
}
#endif
#include <algorithm>
#include <array>
#include <cmath>

namespace sisu360::reference {
namespace {
double linear_light(double code) {
    if (code < .154402)
        return (code - .09055934) / 5.77837328;
    return std::exp((code - .623992) / .280055 * 2.302585092994046) - .01;
}

double display(double light) {
    if (light <= 0)
        return 0;
    const double exposed = std::pow(light * .07374, .86829);
    constexpr double shoulder = .0399;
    return std::min(exposed * (1. + shoulder) / (exposed + shoulder), 1.);
}

Vec convert(double r, double g, double b) {
    const double red = display(1.660491 * r - .587641 * g - .07285 * b);
    const double green = display(-.12455 * r + 1.1329 * g - .008349 * b);
    const double blue = display(-.018151 * r - .100579 * g + 1.11873 * b);
    const double grey = .2126 * red + .7152 * green + .0722 * blue;
    const auto saturate = [grey](double c) {
        return float(std::clamp(grey + (c - grey) * 1.11893, 0., 1.));
    };
    return {saturate(blue), saturate(green), saturate(red)};
}
} // namespace

Grade ilog_table() {
    // Defer all allocation and transcendental math until the first graded source.
    static const Grade table = [] {
        std::array<double, grade_side> light{};
        for (int i = 0; i < grade_side; ++i)
            light[i] = linear_light(double(i) / (grade_side - 1));
        auto result = std::make_shared_for_overwrite<GradePoint[]>(grade_count);
        int index = 0;
        for (double b : light)
            for (double g : light)
                for (double r : light)
                    result[index++] = {convert(r, g, b), 0};
        return result;
    }();
    return table;
}

void configure_color(Info& info, bool convert) {
    // The camera trailer takes precedence over stream tags. In particular,
    // a stream labelled bt709 can contain I-Log codes.
    if (info.color == "I_Log") {
        if (!convert) {
            info.output_color = "I-Log";
            return;
        }
        require(info.seam == "reframe", "I-Log conversion requires the reference seam");
        info.ilog_to_rec709 = true;
    } else if (info.color == "log") {
        require(!convert, "X3 LOG conversion is unavailable");
        info.output_color = "X3 LOG";
        return;
    } else if (info.transfer == "arib-std-b67") {
        require(!convert, "HLG conversion is unavailable");
        info.output_color = "HLG";
        info.output_primaries = "bt2020";
        info.output_transfer = info.transfer;
        return;
    } else {
        const auto missing = [](const std::string& name) {
            return name.empty() || name == "unknown" || name == "unspecified";
        };
        // A transfer tag alone does not establish a different gamut.
        const bool standard_x4 = info.model == "Insta360 X4" && info.color == "standard";
        if ((info.transfer != "bt709" && !(standard_x4 && missing(info.transfer))) ||
            (info.primaries != "bt709" && !missing(info.primaries))) {
            require(!convert, "cannot establish Rec.709 input");
            return;
        }
    }
    info.output_color = "Rec.709";
    info.output_primaries = "bt709";
    info.output_transfer = "bt709";
}

#ifdef SISU360_CUDA
Grade cuda_ilog_table(AVBufferRef* device) {
    // Retained frames share the allocation, including after the source closes.
    auto owner = std::shared_ptr<AVBufferRef>(av_buffer_ref(device),
                                              [](AVBufferRef* ref) { av_buffer_unref(&ref); });
    if (!owner)
        throw std::bad_alloc();
    const auto* hw = reinterpret_cast<const AVHWDeviceContext*>(owner->data);
    require(hw->type == AV_HWDEVICE_TYPE_CUDA, "expected CUDA grade device");
    const auto context = static_cast<const AVCUDADeviceContext*>(hw->hwctx)->cuda_ctx;
    const auto table = ilog_table();
    CurrentContext current(context);
    constexpr size_t bytes = grade_count * sizeof(GradePoint);
    CUdeviceptr memory;
    if (cuMemAlloc(&memory, bytes) != CUDA_SUCCESS)
        throw std::runtime_error("cannot allocate CUDA grade table");
    Grade result(reinterpret_cast<GradePoint*>(memory), [context, owner](const GradePoint* ptr) {
        if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
            cuMemFree(reinterpret_cast<CUdeviceptr>(ptr));
            CUcontext previous;
            cuCtxPopCurrent(&previous);
        }
    });
    if (cuMemcpyHtoD(memory, table.get(), bytes) != CUDA_SUCCESS)
        throw std::runtime_error("cannot upload CUDA grade table");
    return result;
}
#endif
} // namespace sisu360::reference
