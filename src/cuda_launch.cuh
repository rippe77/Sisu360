#pragma once

// Device helpers take launch parameters by reference. Keep one read-only
// parameter per grid on supported targets to avoid a thread-local copy.
#if defined(__NVCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#define S360_GRID_CONSTANT __grid_constant__
#else
#define S360_GRID_CONSTANT
#endif
