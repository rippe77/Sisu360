// Keep contraction settings for reference cells independent of the native kernels.
#include "grid.cuh"
#include "exposure.hpp"
#include <cuda_runtime.h>

#if defined(__NVCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#define S360_GRID_CONSTANT __grid_constant__
#else
#define S360_GRID_CONSTANT
#endif

namespace sisu360 {
namespace {
// Device helpers take the job by reference. Keep one read-only launch
// parameter for the grid to avoid a copy of the job on every thread's stack.
template <class Point, int CellsAcross = 1>
__global__ void project_cells(const S360_GRID_CONSTANT Job job, uint8_t* data, size_t pitch,
                              unsigned* uncovered) {
    __shared__ Point points[CellsAcross][4];
    const int left = blockIdx.x * (grid::size * CellsAcross), top = blockIdx.y * grid::size;
    const int x = left + threadIdx.x, y = top + threadIdx.y;
    if constexpr (std::is_same_v<Point, FacePoint>) {
        // Small MAX views evaluate every ray. This branch is uniform for the block.
        if (job.small) {
            if (x < job.width && y < job.height)
                write_pixel<false>(job, x, y, data + y * pitch + x * 3 * (job.bits / 8));
            return;
        }
    }
    if constexpr (CellsAcross == 2) {
        // Two horizontal X4 cells share their middle two corners. Store each
        // result in the original corner order used by the pixel sampler.
        if (!threadIdx.y && threadIdx.x < 6) {
            const int column = int(threadIdx.x) % 3;
            const int row = int(threadIdx.x) / 3;
            Point corner;
            grid::locate(job, left + column * grid::size, top + row * grid::size, corner);
            if (column < 2)
                points[0][row * 2 + column] = corner;
            if (column > 0)
                points[1][row * 2 + column - 1] = corner;
        }
    } else if (!threadIdx.y && threadIdx.x < 4) {
        grid::corner(job, left, top, threadIdx.x, points[0]);
    }
    __syncthreads();
    const auto* cell = points[threadIdx.x / grid::size];
    const bool missing = x < job.width && y < job.height &&
                         !grid::draw(job, cell, x, y, data + y * pitch + x * 3 * (job.bits / 8));
    if (uncovered && __syncthreads_or(missing) && !threadIdx.x && !threadIdx.y)
        atomicExch(uncovered, 1u);
}

template <class Point>
__global__ void expose_cells(const Job* jobs, int count, grid::Pass pass, uint8_t* output,
                             size_t pitch, unsigned* uncovered) {
    __shared__ Point points[4];
    const int left = blockIdx.x * grid::size, top = blockIdx.y * grid::size;
    const int x = left + threadIdx.x, y = top + threadIdx.y;
    const auto& first = jobs[0];
    const bool active = x < first.width && y < first.height;
    grid::Light light{};
    if (active)
        light = pass.start(y * first.width + x);
    bool missing = false;
    for (int i = 0; i < count; ++i) {
        const auto& job = jobs[i];
        if (!job.small && !threadIdx.y && threadIdx.x < 4)
            grid::corner(job, left, top, threadIdx.x, points);
        __syncthreads();
        if (active) {
            Vec colour;
            if (grid::sample(job, points, x, y, colour))
                light.add(colour);
            else
                missing = true;
        }
        // Every thread must finish reading this tile before the next view.
        __syncthreads();
    }
    if (active)
        pass.finish(first, x, y, light, output, pitch);
    if (uncovered && __syncthreads_or(missing) && !threadIdx.x && !threadIdx.y)
        atomicExch(uncovered, 1u);
}
} // namespace

void launch_cells(Job job, const CellOptics* optics, uint8_t* pixels, size_t pitch,
                  unsigned* uncovered, CUstream stream) {
    const dim3 block(optics ? 2 * grid::size : grid::size, grid::size);
    const dim3 blocks((job.width + block.x - 1) / block.x, (job.height + block.y - 1) / block.y);
    job.optics = optics;
    if (optics)
        project_cells<grid::Corner, 2><<<blocks, block, 0, stream>>>(job, pixels, pitch, uncovered);
    else
        project_cells<FacePoint><<<blocks, block, 0, stream>>>(job, pixels, pitch, uncovered);
}

void launch_exposure(const Job& first, const Job* jobs, int count, grid::Pass pass,
                     uint8_t* output, size_t pitch, unsigned* uncovered, CUstream stream) {
    const dim3 block(grid::size, grid::size);
    const dim3 blocks((first.width + block.x - 1) / block.x, (first.height + block.y - 1) / block.y);
    if (first.optics)
        expose_cells<grid::Corner><<<blocks, block, 0, stream>>>(jobs, count, pass, output, pitch,
                                                               uncovered);
    else
        expose_cells<FacePoint><<<blocks, block, 0, stream>>>(jobs, count, pass, output, pitch,
                                                            uncovered);
}
} // namespace sisu360
