#pragma once
#include <cuda.h>
#include <stdexcept>

namespace sisu360 {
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
} // namespace sisu360
