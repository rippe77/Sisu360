#include "cuda_context.hpp"
#include "detail.hpp"
#include <type_traits>
extern "C" {
#include <libavutil/hwcontext_cuda.h>
}

namespace sisu360 {
namespace {
// Keep the FFmpeg device alive until the last owner releases the allocation.
// A retained graded frame can outlive its source and be used on another thread.
template <class T>
std::shared_ptr<T> upload_storage(AVBufferRef* device, const void* src, size_t bytes,
                                  size_t capacity) {
    using Element = std::remove_extent_t<T>;
    static_assert(std::is_trivially_copyable_v<Element>);
    require(src && bytes && bytes <= capacity, "invalid CUDA storage dimensions");
    auto owner = std::shared_ptr<AVBufferRef>(av_buffer_ref(device),
                                              [](AVBufferRef* ref) { av_buffer_unref(&ref); });
    if (!owner)
        throw std::bad_alloc();
    const auto* hw = reinterpret_cast<const AVHWDeviceContext*>(owner->data);
    require(hw->type == AV_HWDEVICE_TYPE_CUDA, "expected CUDA storage device");
    const auto context = static_cast<const AVCUDADeviceContext*>(hw->hwctx)->cuda_ctx;
    CurrentContext current(context);
    CUdeviceptr memory;
    if (cuMemAlloc(&memory, capacity) != CUDA_SUCCESS)
        throw std::runtime_error("cannot allocate CUDA source storage");
    // CUDA returns an integer device address. Only kernels read the pointed-to storage.
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    std::shared_ptr<T> result(reinterpret_cast<Element*>(memory), [context, owner](Element* ptr) {
        if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
            cuMemFree(reinterpret_cast<CUdeviceptr>(ptr));
            CUcontext previous;
            cuCtxPopCurrent(&previous);
        }
    });
    // The host may be pageable. Finish the initial copy before publishing
    // the pointer to a worker or a caller-owned non-blocking stream.
    if (cuMemcpyHtoD(memory, src, bytes) != CUDA_SUCCESS ||
        cuStreamSynchronize(nullptr) != CUDA_SUCCESS)
        throw std::runtime_error("cannot initialize CUDA source storage");
    return result;
}
} // namespace

reference::Grade reference::cuda_ilog_table(AVBufferRef* device) {
    const auto table = ilog_table();
    constexpr size_t bytes = grade_count * sizeof(GradePoint);
    return upload_storage<const GradePoint[]>(device, table.get(), bytes, bytes);
}

std::shared_ptr<seam::DeviceSamples> cuda_seam_samples(AVBufferRef* device,
                                                       std::span<const seam::Spot> spots) {
    require(spots.size() == seam::count, "invalid overlap grid");
    return upload_storage<seam::DeviceSamples>(device, spots.data(), spots.size_bytes(),
                                               sizeof(seam::DeviceSamples));
}
} // namespace sisu360
