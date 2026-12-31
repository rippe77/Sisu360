#include "project.cuh"
#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>
#include <string>

namespace sisu360 {
namespace {
void check_cuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

// A retained frame can be rendered by a thread different from the one that decoded it.
// Keep the decoder's context current for both the launch and temporary storage lifetime.
class CurrentContext {
  public:
    explicit CurrentContext(CUcontext context) {
        if (cuCtxPushCurrent(context) != CUDA_SUCCESS)
            throw std::runtime_error("cannot enter the decoder's CUDA context");
    }
    CurrentContext(const CurrentContext&) = delete;
    CurrentContext& operator=(const CurrentContext&) = delete;
    ~CurrentContext() {
        CUcontext previous;
        cuCtxPopCurrent(&previous);
    }
};

__global__ void project_view(const Job job, uint8_t* data, size_t pitch, unsigned* uncovered) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    const bool missing = x < job.width && y < job.height &&
                         !write_pixel(job, x, y, data + y * pitch + x * 3 * (job.bits / 8));
    if (uncovered && __syncthreads_or(missing) && !threadIdx.x && !threadIdx.y)
        atomicExch(uncovered, 1u);
}

void launch(const Job& job, void* dst, size_t pitch, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid((job.width + block.x - 1) / block.x, (job.height + block.y - 1) / block.y);
    check_cuda(cudaGetLastError(), "previous CUDA operation");
    // Keep diagnostics independent for concurrent views. The only control
    // readback is a 4-byte flag for the calibrated dual-lens layout.
    std::unique_ptr<unsigned, decltype(&cudaFree)> status(nullptr, cudaFree);
    unsigned* uncovered = nullptr;
    if (job.layout == 1) {
        check_cuda(cudaMalloc(&uncovered, sizeof(unsigned)), "allocate lens status");
        status.reset(uncovered);
        check_cuda(cudaMemsetAsync(uncovered, 0, sizeof(unsigned), stream), "clear lens status");
    }
    project_view<<<grid, block, 0, stream>>>(job, static_cast<uint8_t*>(dst), pitch, uncovered);
    check_cuda(cudaGetLastError(), "launch projection");
    check_cuda(cudaStreamSynchronize(stream), "complete projection");
    if (status) {
        unsigned value;
        check_cuda(cudaMemcpy(&value, status.get(), sizeof(value), cudaMemcpyDeviceToHost),
                   "read lens status");
        if (value)
            throw std::invalid_argument("uncovered ray in lens projection");
    }
}
} // namespace

void project_cuda(const Job& job, CUcontext context, CUstream input, const DeviceTarget& target) {
    CurrentContext current(context);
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
    launch(job, target.data, target.pitch, stream);
}

void project_cuda_to_host(const Job& job, CUcontext context, CUstream input, void* dst,
                          size_t stride) {
    CurrentContext current(context);
    const size_t row = size_t(job.width) * 3 * (job.bits / 8);
    void* device;
    check_cuda(cudaMalloc(&device, row * job.height), "allocate projected image");
    std::unique_ptr<void, decltype(&cudaFree)> buffer(device, cudaFree);
    launch(job, device, row, input);
    check_cuda(cudaMemcpy2D(dst, stride, device, row, row, job.height, cudaMemcpyDeviceToHost),
               "download projected image");
}
} // namespace sisu360
