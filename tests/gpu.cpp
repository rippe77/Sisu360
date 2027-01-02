#include <sisu360/cuda.hpp>
#include "grade_fixture.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace test {
void check_device_rays();
}

namespace {
using namespace sisu360;

void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void cuda_check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}

void reject(const Frame& frame, const View& view, DeviceTarget out, const char* message) {
    try {
        render_device(frame, view, out);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

void compare(const View& view, const Image& cpu, const Image& gpu) {
    check(cpu.stride == gpu.stride && cpu.pixels.size() == gpu.pixels.size() && !cpu.pixels.empty(),
          "image size mismatch");
    const size_t step = view.bits / 8;
    std::vector<double> errors;
    errors.reserve(cpu.pixels.size() / step);
    for (size_t i = 0; i < cpu.pixels.size(); i += step) {
        uint16_t a = 0, b = 0;
        std::memcpy(&a, cpu.pixels.data() + i, step);
        std::memcpy(&b, gpu.pixels.data() + i, step);
        errors.push_back(std::abs(a - b) / (step == 1 ? 1.0 : 257.0));
    }
    std::sort(errors.begin(), errors.end());
    const auto p99 = errors[(errors.size() * 99 - 1) / 100];
    std::cout << view.projection << " " << view.interpolation << " BGR" << view.bits << " p99=" << p99
              << " max=" << errors.back() << " (8-bit units)\n";
    check(p99 <= 2 && errors.back() <= 8, "GPU projection disagrees with NVDEC + CPU");
}

void check_target(const Frame& frame, const Frame& host, const View& view, const Image& image) {
    const auto row = image.stride, pitch = row + 11, bytes = pitch * view.height;
    const auto required = bytes - (pitch - row);
    void* data = nullptr;
    cuda_check(cudaMalloc(&data, bytes));
    std::unique_ptr<void, decltype(&cudaFree)> memory(data, cudaFree);
    cudaStream_t stream{};
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> owner(
        stream, cudaStreamDestroy);
    const DeviceTarget out{data, pitch, required, 0, stream};
    reject(host, view, out, "accepted a host frame");
    reject(frame, view, {nullptr, pitch, bytes, 0, stream}, "accepted null pointer");
    reject(frame, view, {data, row - 1, bytes, 0, stream}, "accepted short pitch");
    reject(frame, view, {data, pitch, required - 1, 0, stream}, "accepted short output");
    reject(frame, view, {data, pitch, bytes + 10000000, 0, stream}, "accepted inflated capacity");
    reject(frame, view, {data, pitch, bytes, 1, stream}, "accepted wrong device");
    std::vector<uint8_t> result(bytes);
    reject(frame, view, {result.data(), pitch, bytes, 0, stream}, "accepted host memory");
    View bad = view;
    bad.bits = 10;
    reject(frame, bad, out, "accepted unsupported format");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    reject(frame, view, out, "accepted a capturing stream");
    cudaGraph_t graph{};
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphDestroy(graph));

    constexpr uint8_t sentinel = 143;
    const auto verify = [&] {
        for (int y = 0; y < view.height; ++y) {
            const auto* p = result.data() + y * pitch;
            check(std::memcmp(p, image.pixels.data() + y * row, row) == 0, "row mismatch");
            check(std::all_of(p + row, p + pitch, [](uint8_t v) { return v == sentinel; }),
                  "row padding overwritten");
        }
    };
    for (auto target : {out, DeviceTarget{data, pitch, bytes, 0, nullptr}}) {
        auto queue = static_cast<cudaStream_t>(target.stream);
        cuda_check(cudaMemsetAsync(data, sentinel, bytes, queue));
        render_device(frame, view, target);
        cuda_check(cudaStreamQuery(queue));
        cuda_check(cudaMemcpy(result.data(), data, bytes, cudaMemcpyDeviceToHost));
        verify();
    }
    std::fill(result.begin(), result.end(), sentinel);
    frame.render_into(view, result.data(), pitch, required);
    verify();
}

void check_limit(Source& source) {
    std::vector<Frame> held;
    for (int i = 0; i < 8; ++i)
        held.push_back(source.next().value());
    const auto count = source.decoded();
    try {
        source.next();
        throw std::logic_error("accepted a ninth retained frame");
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()) != "CUDA retained frame limit reached")
            throw;
    }
    check(source.decoded() == count, "exhaustion consumed a frame");
    const auto previous = held.back().pts();
    held.pop_back();
    const auto next = source.next().value();
    check(source.decoded() == count + 1 && next.pts() > previous,
          "failed to resume after releasing a frame");
}

// Keep one mode per process so a profiler can attribute every host transfer.
void trace(const std::filesystem::path& path, std::string_view mode) {
    Options options;
    options.layout = "equirect";
    options.backend = mode == "nvdec" ? "nvdec" : "cuda";
    auto source = open(path, options);
    check(source.info().width == 512 && source.info().height == 256 &&
              source.info().tracks == 1 && source.info().source_bits == 8,
          "use the synthetic H.264 GPU fixture for transfer checks");
    const View view{320, 180};
    constexpr size_t pitch = 320 * 3, bytes = pitch * 180;
    void* target = nullptr;
    if (mode == "device")
        cuda_check(cudaMalloc(&target, bytes));
    std::unique_ptr<void, decltype(&cudaFree)> owner(target, cudaFree);
    for (int i = 0; i < 12; ++i) {
        const auto frame = source.next().value();
        if (target)
            render_device(frame, view, {target, pitch, bytes, 0, nullptr});
        else
            check(frame.render(view).pixels.size() == bytes, "unexpected host image size");
    }
    check(source.decoded() == 12 && source.downloads() == (mode == "nvdec" ? 12u : 0u),
          "unexpected decode or full-frame download count");
}

Picture upload_texture(const Frame& first, const Picture& texture) {
    // Upload the exact synthetic texture in the decoder's CUDA context.
    // Encoding it for NVDEC would change its luma and chroma codes.
    const auto& input = FrameAccess::get(first).pic[0];
    const auto* frames = reinterpret_cast<const AVHWFramesContext*>(input->hw_frames_ctx->data);
    auto pool = std::shared_ptr<AVBufferRef>(av_hwframe_ctx_alloc(frames->device_ref),
                                             [](AVBufferRef* ref) { av_buffer_unref(&ref); });
    if (!pool)
        throw std::bad_alloc();
    auto* config = reinterpret_cast<AVHWFramesContext*>(pool->data);
    config->format = AV_PIX_FMT_CUDA;
    config->sw_format = AV_PIX_FMT_NV12;
    config->width = texture->width;
    config->height = texture->height;
    sisu360::check(av_hwframe_ctx_init(pool.get()), "create grid texture pool");
    auto device = picture();
    sisu360::check(av_hwframe_get_buffer(pool.get(), device.get(), 0), "allocate grid texture");
    sisu360::check(av_hwframe_transfer_data(device.get(), texture.get(), 0), "upload grid texture");
    sisu360::check(av_frame_copy_props(device.get(), texture.get()), "copy grid texture properties");
    return device;
}

void check_device_grid(const Frame& first) {
    auto device = upload_texture(first, test::grid_texture());
    test::check_fork_grid(test::dual_picture(test::dual_metadata(128), device));
    const auto graded = test::dual_metadata(128);
    const auto* pool = reinterpret_cast<const AVHWFramesContext*>(device->hw_frames_ctx->data);
    graded->grade = reference::cuda_ilog_table(pool->device_ref);
    test::check_grade_images(test::dual_picture(graded, device));
    auto cube = test::cube_texture();
    for (auto& strip : cube->pic)
        strip = upload_texture(first, strip);
    test::check_fork_cube(Frame(cube));
}

void shutter_target(const Frame& first, const Frame& second, const Frame& host,
                    const Frame& other) {
    const auto source = test::dual_metadata(256);
    const auto cpu = test::dual_metadata(256);
    const auto a = test::dual_picture(source, FrameAccess::get(first).pic[0]);
    const auto b = test::dual_picture(source, FrameAccess::get(second).pic[0]);
    const auto c = test::dual_picture(cpu, FrameAccess::get(host).pic[0]);
    const auto d = test::dual_picture(cpu, FrameAccess::get(other).pic[0]);
    for (int bits : {8, 16}) {
        View v{97, 55, 87, 3, 5, 95, "rectilinear", "camera", bits, "reframe"};
        View views[]{v, v, v};
        views[1].yaw += 6;
        views[2].yaw += 9;
        auto expected = c.render_exposure(views);
        check(expected.pixels == a.render_exposure(views).pixels, "host exposure mismatch");
        const auto pitch = expected.stride + 7, bytes = pitch * v.height;
        void* data = nullptr;
        cuda_check(cudaMalloc(&data, bytes));
        std::unique_ptr<void, decltype(&cudaFree)> allocation(data, cudaFree);
        cudaStream_t stream{};
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> owner(
            stream, cudaStreamDestroy);
        const DeviceTarget target{data, pitch, bytes - 7, 0, stream};
        auto verify = [&] {
            cuda_check(cudaStreamQuery(stream));
            std::vector<uint8_t> result(bytes);
            cuda_check(cudaMemcpy(result.data(), data, bytes, cudaMemcpyDeviceToHost));
            for (int y = 0; y < v.height; ++y) {
                const auto* row = result.data() + pitch * y;
                check(!std::memcmp(row, expected.data() + y * expected.stride, expected.stride),
                      "device exposure mismatch");
                for (auto k = expected.stride; k < pitch; ++k)
                    check(row[k] == 0x7d, "device exposure overwrote padding");
            }
        };
        cuda_check(cudaMemsetAsync(data, 0x7d, bytes, stream));
        render_exposure_device(a, views, target);
        verify();
        try {
            auto invalid = target;
            ++invalid.device;
            render_exposure_device(a, views, invalid);
            throw std::runtime_error("exposure accepted wrong device");
        } catch (const std::invalid_argument&) {
        }
        // Three source groups, uneven weights, no reset on a change of picture.
        reference::Exposure gpu(v, 7, data, pitch, target.bytes, &target);
        reference::Exposure ref(v, 7, expected.data(), expected.stride, expected.pixels.size());
        for (auto* pair : {&gpu, &ref}) {
            pair->add(pair == &gpu ? a : c, views);
            pair->add(pair == &gpu ? b : d, {views, 1});
            pair->add(pair == &gpu ? b : d, views);
        }
        verify();
    }
}

void run(const std::filesystem::path& path) {
    Options options;
    options.layout = "equirect";
    options.backend = "cuda";
    auto source = open(path, options);
    check(source.info().backend == "cuda", "CUDA backend not selected");
    check_limit(source);
    options.backend = "nvdec";
    auto reference = open(path, options);
    check(reference.info().backend == "nvdec", "NVDEC backend not selected");
    const auto first = source.seek(0).value();
    const auto host = reference.next().value();
    check(host.pts() == first.pts(), "first frame PTS mismatch");
    const auto count = source.decoded();
    reject(first, View{}, {}, "accepted an empty target");
    const View sample{97, 55};
    const auto before = first.render(sample);
    check(source.decoded() == count, "render triggered another decode");
    const auto second = source.next().value();
    const auto other = reference.next().value();
    check(second.pts() == other.pts() && first.pts() < second.pts(), "second frame PTS mismatch");
    check(source.seek(0).value().pts() == first.pts(), "seek while retaining frames failed");
    check(source.next().value().pts() == second.pts(), "seek did not preserve the next PTS");
    while (const auto next = source.next()) {
        check(next->pts() == reference.next().value().pts(), "decoder timelines differ");
    }
    check(!source.next() && !reference.next(), "unstable or premature end of stream");
    check(source.downloads() == 0, "CUDA backend downloaded a full decoded frame");
    check(reference.downloads() == reference.decoded() && reference.downloads() > 0,
          "NVDEC reference did not download each decoded frame");
    source.close();
    reference.close();
    test::check_device_rays();
    check_device_grid(first);
    shutter_target(first, second, host, other);
    check(first.render(sample).pixels == before.pixels, "retained frame changed after close");
    compare(sample, other.render(sample), second.render(sample));
    for (auto projection : {"rectilinear", "panini", "stereographic", "fisheye"}) {
        for (int bits : {8, 16}) {
            for (auto filter : {"bilinear", "cubic", "bilinear_2x2"}) {
                View view{321, 181, 137.3, -17, 7, 130, projection, "camera", bits, filter};
                const auto gpu =
                    std::async(std::launch::async, [&] { return first.render(view); }).get();
                compare(view, host.render(view), gpu);
                check_target(first, host, view, gpu);
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    check(argc == 2 || argc == 3, "expected a synthetic 2:1 NVDEC fixture and optional mode");
    const std::string_view mode = argc == 3 ? argv[2] : "";
    if (argc == 2) {
        run(argv[1]);
    } else if (mode == "device" || mode == "host" || mode == "nvdec") {
        trace(argv[1], mode);
    } else {
        check(mode == "preinitialized", "unknown GPU test mode");
        // A consumer may already own allocations in the primary context.
        cuda_check(cudaSetDevice(0));
        void* data = nullptr;
        cuda_check(cudaMalloc(&data, 1));
        std::unique_ptr<void, decltype(&cudaFree)> memory(data, cudaFree);
        cuda_check(cudaMemset(data, 42, 1));
        run(argv[1]);
        uint8_t value{};
        cuda_check(cudaMemcpy(&value, data, 1, cudaMemcpyDeviceToHost));
        check(value == 42, "caller allocation changed after closing the decoder");
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
