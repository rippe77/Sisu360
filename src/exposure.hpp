#pragma once
#include "math.hpp"
#include "sisu360/sisu360.hpp"

#ifdef SISU360_CUDA
#include <cuda.h>
#endif

namespace sisu360 {
struct DeviceTarget;
struct GpuProfile;
struct Metadata;

// A Shot serializes exposure calls and outlives their CUDA stream work.
// Reuse scratch space only. The light accumulator belongs to each image.
struct ExposureWorkspace {
    std::shared_ptr<uint8_t> data;
    size_t capacity = 0;
};

#ifdef SISU360_CUDA
namespace grid {
struct Pass;
}
void expose_cuda(std::span<Job>, grid::Pass, std::shared_ptr<Vec>&, CUcontext, CUstream,
                 void* output, size_t pitch, const DeviceTarget*, GpuProfile*, ExposureWorkspace*);
void launch_exposure(const Job& first, const Job* jobs, int count, grid::Pass, uint8_t* output,
                     size_t pitch, unsigned* uncovered, CUstream);
void still_cuda(const Frame&, std::span<const View> fine, const View&, CUcontext, CUstream,
                void* output, size_t pitch, const DeviceTarget*);
#endif

namespace reference {
S360_HD inline uint16_t box_average(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    return uint16_t((uint32_t(a) + b + c + d) / 4);
}

S360_HD inline uint8_t box_bgr8(uint16_t code) {
    return uint8_t((uint32_t(code) + 128) / 257);
}

// A synchronous render operation. Submit consecutive views of one decoded
// picture per call. Only a change of source picture needs a full light buffer.
class Exposure {
  public:
    Exposure(const View& view, size_t samples, void* output, size_t pitch, size_t bytes,
             const DeviceTarget* device = nullptr);
    void add(const Frame&, std::span<const View>, GpuProfile* = nullptr,
             ExposureWorkspace* = nullptr);

  private:
    View format_;
    size_t count_ = 0, total_;
    void* output_;
    size_t pitch_, bytes_;
    const DeviceTarget* device_;
    std::shared_ptr<const Metadata> source_;
    std::vector<Vec> levels_;
    std::shared_ptr<Vec> device_levels_;
};
} // namespace reference
} // namespace sisu360
