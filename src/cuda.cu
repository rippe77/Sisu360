#include "cuda_context.hpp"
#include "cuda_launch.cuh"
#include "grid.cuh"
#include "exposure.hpp"
#include "reduction.cuh"
#include "gpu_profile.hpp"
#include "output.hpp"
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace sisu360 {
namespace {
void check_cuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

// Keep by-value kernel parameters within the portable 4 KiB launch budget.
static_assert(sizeof(Job) + 2 * sizeof(void*) + sizeof(size_t) <= 4096);
static_assert(std::is_trivially_copyable_v<CellOptics>);
static_assert(sizeof(CellOptics) % sizeof(unsigned) == 0);

size_t scratch_bytes(const Job& job, int count = 1) {
    if (job.layout != 1)
        return 0;
    if (!job.optics)
        return sizeof(unsigned);
    // The corner grid follows the coverage flag in each private workspace.
    static_assert(alignof(grid::Corner) <= alignof(unsigned));
    const size_t vertices = size_t(grid::vertex_count(job.width)) * grid::strip_rows(job, count);
    return sizeof(CellOptics) + sizeof(unsigned) + vertices * count * sizeof(grid::Corner);
}

__global__ void gather_overlap(Surface front, Surface back, const seam::Spot* spots,
                               seam::Pair* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < seam::count)
        output[i] = seam::gather(front, back, spots[i]);
}

template <bool Supersample>
__global__ void project_view(const S360_GRID_CONSTANT Job job, uint8_t* data, size_t pitch,
                             unsigned* uncovered) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    const bool missing = x < job.width && y < job.height &&
                         !write_pixel<Supersample>(job, x, y, data + y * pitch + x * 3 * (job.bits / 8));
    if (uncovered && __syncthreads_or(missing) && !threadIdx.x && !threadIdx.y)
        atomicExch(uncovered, 1u);
}

__global__ void reduce_picture(reference::Reduction source, reference::ReducedPicture target) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < target.width && y < target.height)
        target.write(source, x, y);
}

__global__ void box_still(const uint16_t* source, int width, int height, int depth,
                          uint8_t* output, size_t pitch) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
        return;
    const auto* above = source + (2 * y * width + x) * 6;
    const auto* below = above + width * 6;
    auto* out = output + y * pitch + x * 3 * depth;
    for (int c = 0; c < 3; ++c) {
        const auto code = reference::box_average(above[c], above[c + 3], below[c], below[c + 3]);
        if (depth == 1) {
            out[c] = reference::box_bgr8(code);
        } else {
            out[2 * c] = uint8_t(code);
            out[2 * c + 1] = uint8_t(code >> 8);
        }
    }
}

struct Event {
    cudaEvent_t handle;
    Event() { check_cuda(cudaEventCreate(&handle), "create timing event"); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { cudaEventDestroy(handle); }

    void mark(cudaStream_t stream) const {
        check_cuda(cudaEventRecord(handle, stream), "record timing event");
    }
    double since(const Event& start) const {
        float ms;
        check_cuda(cudaEventElapsedTime(&ms, start.handle, handle), "elapsed CUDA time");
        return ms;
    }
};

struct Timings {
    Event upload, start, kernel, flag;
};

struct ExposureTimings {
    Event optics, descriptors, start, kernel, flag, output;
};

template <bool Measure = false>
void launch(const Job& job, void* dst, size_t pitch, cudaStream_t stream,
            unsigned* uncovered = nullptr, Timings* times = nullptr) {
    check_cuda(cudaGetLastError(), "previous CUDA operation");
    // Keep diagnostics independent for concurrent views. The only control
    // readback is a 4-byte flag for the calibrated dual-lens layout.
    std::unique_ptr<unsigned, decltype(&cudaFree)> status(nullptr, cudaFree);
    CellOptics* optics = nullptr;
    if (job.layout == 1) {
        if (!uncovered) {
            check_cuda(cudaMalloc(&uncovered, scratch_bytes(job)), "allocate lens workspace");
            status.reset(uncovered);
        }
        if (job.optics) {
            optics = reinterpret_cast<CellOptics*>(uncovered);
            uncovered += sizeof(CellOptics) / sizeof(unsigned);
        }
        check_cuda(cudaMemsetAsync(uncovered, 0, sizeof(unsigned), stream), "clear lens status");
    }
    if (job.optics) {
        if constexpr (Measure)
            times->upload.mark(stream);
        check_cuda(
            cudaMemcpyAsync(optics, job.optics, sizeof(CellOptics), cudaMemcpyHostToDevice, stream),
            "upload X4 optics");
    }
    // Keep host geometry alive even if timing or launching fails after an upload.
    auto check_after_upload = [&](cudaError_t status_code, const char* action) {
        if (status_code != cudaSuccess && optics)
            cudaStreamSynchronize(stream);
        check_cuda(status_code, action);
    };
    if constexpr (Measure)
        check_after_upload(cudaEventRecord(times->start.handle, stream), "record projection start");
    auto* pixels = static_cast<uint8_t*>(dst);
    if (job.cells) {
        launch_cells(job, optics, pixels, pitch, uncovered, stream);
    } else {
        const dim3 block(32, 8);
        const dim3 blocks((job.width + block.x - 1) / block.x,
                          (job.height + block.y - 1) / block.y);
        if (job.supersample)
            project_view<true><<<blocks, block, 0, stream>>>(job, pixels, pitch, uncovered);
        else
            project_view<false><<<blocks, block, 0, stream>>>(job, pixels, pitch, uncovered);
    }
    check_after_upload(cudaGetLastError(), "launch projection");
    // Even on an event failure, finish queued work before releasing the frame.
    const auto kernel_recorded =
        Measure ? cudaEventRecord(times->kernel.handle, stream) : cudaSuccess;
    // Keep the flag on the same stream and wait even if enqueueing its copy
    // fails. The caller can release a device target as soon as we return.
    unsigned value = 0;
    const auto copied = uncovered ? cudaMemcpyAsync(&value, uncovered, sizeof(value),
                                                    cudaMemcpyDeviceToHost, stream)
                                  : cudaSuccess;
    // Defer timing errors until no queued copy can still use the stack flag.
    const auto recorded =
        Measure && uncovered ? cudaEventRecord(times->flag.handle, stream) : cudaSuccess;
    check_cuda(cudaStreamSynchronize(stream), "complete projection");
    check_cuda(copied, "read lens status");
    if constexpr (Measure) {
        check_cuda(kernel_recorded, "record projection time");
        check_cuda(recorded, "record lens status time");
    }
    if (value)
        throw std::invalid_argument("uncovered ray in lens projection");
}
} // namespace

void reduce_cuda(const reference::Reduction& source, const reference::ReducedPicture& target,
                 CUcontext context, CUstream stream) {
    CurrentContext current(context);
    const dim3 block(32, 8);
    const dim3 blocks((target.width + block.x - 1) / block.x,
                      (target.height + block.y - 1) / block.y);
    check_cuda(cudaGetLastError(), "previous CUDA operation");
    reduce_picture<<<blocks, block, 0, stream>>>(source, target);
    check_cuda(cudaGetLastError(), "launch X4 reduction");
    check_cuda(cudaStreamSynchronize(stream), "complete X4 reduction");
}

void gather_cuda(const Surface& front, const Surface& back, seam::DeviceSamples* buffer,
                 seam::Pair* samples, CUcontext context, CUstream input) {
    CurrentContext current(context);
    constexpr size_t download = sizeof(buffer->pairs);
    static_assert(sizeof(buffer->spots) == 272640 && download == 408960);
    constexpr int block = 256;
    gather_overlap<<<(seam::count + block - 1) / block, block, 0, input>>>(
        front, back, buffer->spots, buffer->pairs);
    const auto launched = cudaGetLastError();
    const auto copied = launched == cudaSuccess
                            ? cudaMemcpyAsync(samples, buffer->pairs, download, cudaMemcpyDeviceToHost, input)
                            : launched;
    // Complete the readback before solving or reusing this source's sample area.
    check_cuda(cudaStreamSynchronize(input), "complete seam measurement");
    check_cuda(launched, "launch seam measurement");
    check_cuda(copied, "download seam samples");
}

namespace {
CUstream target_stream(CUcontext context, CUstream input, const DeviceTarget& target) {
    CUdevice device;
    CUcontext owner;
    CUdeviceptr base;
    size_t bytes;
    const auto ptr = reinterpret_cast<CUdeviceptr>(target.data);
    if (cuCtxGetDevice(&device) != CUDA_SUCCESS || target.device != device ||
        cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT, ptr) != CUDA_SUCCESS ||
        owner != context || cuMemGetAddressRange(&base, &bytes, ptr) != CUDA_SUCCESS ||
        ptr < base || ptr - base > bytes || target.bytes > bytes - (ptr - base))
        throw std::invalid_argument("invalid CUDA allocation, device or capacity");

    const auto stream = static_cast<CUstream>(target.stream);
    if (stream && (cuStreamGetCtx(stream, &owner) != CUDA_SUCCESS || owner != context))
        throw std::invalid_argument("invalid CUDA stream or context");
    CUstreamCaptureStatus status;
    if (cuStreamIsCapturing(stream, &status) != CUDA_SUCCESS ||
        status != CU_STREAM_CAPTURE_STATUS_NONE)
        throw std::invalid_argument("CUDA stream capture is unsupported");
    if (input != stream)
        check_cuda(cudaStreamSynchronize(input), "wait for decoded surface");
    return stream;
}
} // namespace

void project_cuda(const Job& job, CUcontext context, CUstream input, const DeviceTarget& target) {
    CurrentContext current(context);
    const auto stream = target_stream(context, input, target);
    launch(job, target.data, target.pitch, stream);
}

void still_cuda(const Frame& frame, std::span<const View> fine, const View& view,
                CUcontext context, CUstream input, void* output, size_t pitch,
                const DeviceTarget* target) {
    CurrentContext current(context);
    const auto stream = target ? target_stream(context, input, *target) : input;
    int id;
    check_cuda(cudaGetDevice(&id), "query CUDA device");
    const size_t fine_pitch = row_size(fine.front());
    const size_t fine_bytes = fine_pitch * fine.front().height;
    const size_t row = row_size(view);
    uint8_t* image;
    check_cuda(cudaMalloc(&image, fine_bytes + (target ? 0 : row * view.height)),
               "allocate fine still workspace");
    const std::unique_ptr<void, decltype(&cudaFree)> workspace(image, cudaFree);
    render_exposure_device(frame, fine, {image, fine_pitch, fine_bytes, id, input});

    auto* reduced = target ? static_cast<uint8_t*>(output) : image + fine_bytes;
    const dim3 block(32, 8);
    const dim3 blocks((view.width + block.x - 1) / block.x,
                      (view.height + block.y - 1) / block.y);
    box_still<<<blocks, block, 0, stream>>>(reinterpret_cast<uint16_t*>(image), view.width,
                                           view.height, view.bits / 8, reduced,
                                           target ? pitch : row);
    const auto launched = cudaGetLastError();
    const auto copied = launched == cudaSuccess && !target
                            ? cudaMemcpy2DAsync(output, pitch, reduced, row, row, view.height,
                                                cudaMemcpyDeviceToHost, stream)
                            : cudaSuccess;
    check_cuda(cudaStreamSynchronize(stream), "complete fine still reduction");
    check_cuda(launched, "launch fine still reduction");
    check_cuda(copied, "download reduced still");
}

void expose_cuda(std::span<Job> jobs, grid::Pass pass, std::shared_ptr<Vec>& levels,
                 CUcontext context, CUstream input, void* output, size_t pitch,
                 const DeviceTarget* target, GpuProfile* profile, ExposureWorkspace* reuse) {
    CurrentContext current(context);
    const auto stream = target ? target_stream(context, input, *target) : input;
    const auto& first = jobs.front();
    const auto* host_optics = first.optics;
    const size_t row = size_t(first.width) * 3 * (first.bits / 8);
    const bool download = !target && pass.share != 0;
    check_cuda(cudaGetLastError(), "previous CUDA exposure operation");
    // Only the explicit host profiling API needs events. All passes share
    // the accumulator and only the final one downloads an image.
    std::optional<ExposureTimings> times;
    if (profile)
        times.emplace();
    using Clock = std::chrono::steady_clock;
    const auto allocation_start = profile ? Clock::now() : Clock::time_point{};
    const size_t accumulator = size_t(first.width) * first.height * sizeof(Vec);
    const auto release = [context](void* ptr) noexcept {
        if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
            cudaFree(ptr);
            CUcontext previous;
            cuCtxPopCurrent(&previous);
        }
    };
    if (pass.share == 0 && !levels) {
        Vec* image;
        check_cuda(cudaMalloc(&image, accumulator), "allocate exposure accumulator");
        levels.reset(image, release);
    }
    pass.levels = levels.get();

    // Descriptors share one sensor pose, projection parameters and colour
    // corrections for each selected picture. Only the last pass needs BGR.
    static_assert(alignof(Job) >= alignof(CellOptics));
    static_assert(std::is_trivially_copyable_v<Job>);
    // A unit share is one view for the entire image. Pass its descriptor
    // directly to preserve the single-view kernel and its rounding.
    const bool single = pass.share == 1.f;
    const size_t descriptor_bytes = single ? 0 : jobs.size_bytes();
    const size_t scratch = descriptor_bytes + scratch_bytes(first, int(jobs.size()));
    const size_t bytes = scratch + (download ? row * first.height : 0);
    // Retain at most one UHD BGR16 image plus the corner grid per shot.
    // Oversized views still render, with storage local to this pass.
    constexpr size_t retained_limit = 64u << 20;
    ExposureWorkspace local;
    if (reuse && bytes > retained_limit) {
        *reuse = {};
        reuse = nullptr;
    }
    auto& workspace = reuse ? *reuse : local;
    if (workspace.capacity < bytes) {
        workspace = {};
        uint8_t* memory;
        check_cuda(cudaMalloc(&memory, bytes), "allocate exposure workspace");
        workspace.data.reset(memory, release);
        workspace.capacity = bytes;
        if (profile)
            ++profile->exposure_allocations;
    }
    auto* storage = workspace.data.get();
    if (profile)
        profile->allocation_ms +=
            std::chrono::duration<double, std::milli>(Clock::now() - allocation_start).count();
    auto* descriptors = reinterpret_cast<Job*>(storage);
    auto* optics = reinterpret_cast<CellOptics*>(storage + descriptor_bytes);
    unsigned* uncovered = host_optics ? reinterpret_cast<unsigned*>(optics + 1) : nullptr;
    auto* pixels = target ? static_cast<uint8_t*>(target->data) : storage + scratch;
    unsigned missing = 0;
    try {
        if (host_optics) {
            check_cuda(cudaMemsetAsync(uncovered, 0, sizeof(unsigned), stream), "clear lens status");
            if (times)
                times->optics.mark(stream);
            check_cuda(cudaMemcpyAsync(optics, host_optics, sizeof(CellOptics), cudaMemcpyHostToDevice,
                                       stream), "upload exposure optics");
            for (auto& job : jobs)
                job.optics = optics;
        }
        if (times)
            times->descriptors.mark(stream);
        if (!single)
            check_cuda(cudaMemcpyAsync(descriptors, jobs.data(), descriptor_bytes,
                                       cudaMemcpyHostToDevice, stream),
                       "upload exposure views");
        if (times)
            times->start.mark(stream);
        const size_t pitch_out = target ? target->pitch : row;
        if (single)
            launch_cells(first, host_optics ? optics : nullptr, pixels, pitch_out, uncovered,
                         stream);
        else
            launch_exposure(first, descriptors, int(jobs.size()), pass, pixels, pitch_out,
                            uncovered, stream);
        check_cuda(cudaGetLastError(), "launch shutter exposure");
        if (times)
            times->kernel.mark(stream);
        if (uncovered) {
            check_cuda(cudaMemcpyAsync(&missing, uncovered, sizeof(missing), cudaMemcpyDeviceToHost,
                                       stream), "read exposure coverage");
            if (times)
                times->flag.mark(stream);
        }
        if (download) {
            check_cuda(cudaMemcpy2DAsync(output, pitch, pixels, row, row, first.height,
                                         cudaMemcpyDeviceToHost, stream), "download exposure");
            if (times)
                times->output.mark(stream);
        }
    } catch (...) {
        // The views, optics, status and caller's target may all be in flight.
        cudaStreamSynchronize(stream);
        throw;
    }
    check_cuda(cudaStreamSynchronize(stream), "complete shutter exposure");
    if (missing)
        throw std::invalid_argument("uncovered ray in lens projection");
    if (profile) {
        profile->views += jobs.size();
        profile->workspace_peak_bytes = std::max<uint64_t>(
            profile->workspace_peak_bytes, workspace.capacity + (levels ? accumulator : 0));
        if (!single) {
            profile->descriptor_bytes += descriptor_bytes;
            profile->descriptors_ms += times->start.since(times->descriptors);
        }
        profile->kernel_ms += times->kernel.since(times->start);
        if (host_optics) {
            profile->optics_bytes += sizeof(CellOptics);
            profile->optics_ms += times->descriptors.since(times->optics);
            profile->lens_flag_bytes += sizeof(missing);
            profile->lens_flag_ms += times->flag.since(times->kernel);
        }
        if (download) {
            profile->output_bytes += row * first.height;
            profile->output_ms += times->output.since(uncovered ? times->flag : times->kernel);
        }
    }
}

void project_cuda_to_host(const Job& job, CUcontext context, CUstream input, void* dst,
                          size_t stride, GpuProfile* profile) {
    CurrentContext current(context);
    const size_t row = size_t(job.width) * 3 * (job.bits / 8);
    // Place optional cell geometry and the status word in the same private
    // allocation after the image. Preserve alignment even for odd-width BGR8.
    const size_t alignment = job.optics ? alignof(CellOptics) : sizeof(unsigned);
    const size_t padded = (row * job.height + alignment - 1) / alignment * alignment;
    const size_t bytes = padded + scratch_bytes(job);
    int id, pools;
    check_cuda(cudaGetDevice(&id), "query CUDA device");
    check_cuda(cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, id),
               "query stream-ordered allocation support");
    unsigned* device;
    using Clock = std::chrono::steady_clock;
    const auto allocation_start = profile ? Clock::now() : Clock::time_point{};
    check_cuda(pools ? cudaMallocAsync(&device, bytes, input) : cudaMalloc(&device, bytes),
               "allocate projected image");
    if (profile)
        profile->allocation_ms +=
            std::chrono::duration<double, std::milli>(Clock::now() - allocation_start).count();
    auto release = [input, pools](void* p) {
        if (pools)
            cudaFreeAsync(p, input);
        else
            cudaFree(p);
    };
    std::unique_ptr<void, decltype(release)> buffer(device, release);
    auto* uncovered = job.layout == 1 ? device + padded / sizeof(unsigned) : nullptr;
    auto download = [&] {
        check_cuda(cudaMemcpy2D(dst, stride, device, row, row, job.height, cudaMemcpyDeviceToHost),
                   "download projected image");
    };
    if (!profile) {
        launch(job, device, row, input, uncovered);
        download();
        return;
    }

    Timings times;
    launch<true>(job, device, row, input, uncovered, &times);
    if (job.optics) {
        profile->optics_ms += times.start.since(times.upload);
        profile->optics_bytes += sizeof(CellOptics);
    }
    profile->kernel_ms += times.kernel.since(times.start);
    if (uncovered) {
        profile->lens_flag_ms += times.flag.since(times.kernel);
        profile->lens_flag_bytes += sizeof(unsigned);
    }
    // cudaMemcpy2D uses the default stream. These markers include pageable
    // staging and submission gaps, so this is not a raw DMA measurement.
    times.start.mark(nullptr);
    download();
    times.kernel.mark(nullptr);
    check_cuda(cudaEventSynchronize(times.kernel.handle), "wait for download event");
    profile->output_ms += times.kernel.since(times.start);
    profile->output_bytes += row * job.height;
    ++profile->views;
    profile->workspace_peak_bytes = std::max<uint64_t>(profile->workspace_peak_bytes, bytes);
    if (pools) {
        cudaMemPool_t pool;
        check_cuda(cudaDeviceGetMemPool(&pool, id), "query CUDA memory pool");
        check_cuda(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh,
                                           &profile->pool_used_peak_bytes),
                   "peak used bytes");
        check_cuda(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh,
                                           &profile->pool_reserved_peak_bytes),
                   "peak reserved bytes");
        profile->pooled = true;
    }
}
} // namespace sisu360
