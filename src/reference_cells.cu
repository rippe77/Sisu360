// Keep contraction settings for reference cells independent of the native kernels.
#include "cuda_launch.cuh"
#include "grid.cuh"
#include "exposure.hpp"
#include <algorithm>
#include <cuda_runtime.h>

namespace sisu360 {
namespace {
// A single projection fits in the kernel parameter area. An exposure
// references a device array because its shutter can contain up to 64 views.
__device__ const Job& view_at(const Job& job, int) { return job; }
__device__ const Job& view_at(const Job* jobs, int i) { return jobs[i]; }

// Compute each vertex once per strip, assigning consecutive vertices to a warp.
// A strip bounds temporary storage independently of shutter length.
template <class Views>
__global__ void project_corners(const S360_GRID_CONSTANT Views jobs, grid::Corner* corners,
                                int columns, int rows, int top) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int area = columns * rows;
    if (index >= area)
        return;
    const int x = (index % columns) * grid::size;
    const int y = top + (index / columns) * grid::size;
    grid::locate(view_at(jobs, blockIdx.y), x, y, corners[blockIdx.y * area + index]);
}

template <class Views>
__global__ void sample_exposure(const S360_GRID_CONSTANT Views jobs, int count, grid::Pass pass,
                                uint8_t* output, size_t pitch, unsigned* uncovered,
                                const grid::Corner* corners, int columns, int rows, int top) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    const int y = top + dy;
    const auto& first = view_at(jobs, 0);
    if (x >= first.width || y >= first.height)
        return;
    const int start = (dy / grid::size) * columns + x / grid::size;
    if constexpr (std::is_same_v<Views, Job>) {
        Vec colour;
        if (grid::sample(first, corners + start, x, y, colour, columns))
            store_color(first, colour, output + y * pitch + x * 3 * (first.bits / 8));
        else
            atomicExch(uncovered, 1u);
        return;
    }
    auto light = pass.start(y * first.width + x);
    for (int i = 0; i < count; ++i) {
        Vec colour;
        if (!grid::sample(view_at(jobs, i), corners + start + i * columns * rows, x, y, colour, columns)) {
            atomicExch(uncovered, 1u);
            return;
        }
        light.add(colour);
    }
    pass.finish(first, x, y, light, output, pitch);
}

template <class Views>
void launch_x4(const Job& first, const Views& jobs, int count, grid::Pass pass, uint8_t* output,
               size_t pitch, unsigned* uncovered, CUstream stream) {
    auto* corners = reinterpret_cast<grid::Corner*>(uncovered + 1);
    const int columns = grid::vertex_count(first.width);
    const int strip = grid::strip_rows(first, count) - 1;
    for (int top = 0; top < first.height; top += strip * grid::size) {
        const int rows = std::min(strip + 1, grid::vertex_count(first.height - top));
        const dim3 vertices((columns * rows + 127) / 128, count);
        project_corners<<<vertices, 128, 0, stream>>>(jobs, corners, columns, rows, top);
        const dim3 block(32, 4);
        static_assert(grid::size % 4 == 0);
        const dim3 blocks((first.width + block.x - 1) / block.x, (rows - 1) * grid::size / block.y);
        sample_exposure<<<blocks, block, 0, stream>>>(jobs, count, pass, output, pitch, uncovered,
                                                      corners, columns, rows, top);
    }
}

__global__ void project_max(const S360_GRID_CONSTANT Job job, uint8_t* data, size_t pitch) {
    __shared__ FacePoint points[4];
    const int left = blockIdx.x * grid::size, top = blockIdx.y * grid::size;
    const int x = left + threadIdx.x, y = top + threadIdx.y;
    if (!job.small && !threadIdx.y && threadIdx.x < 4)
        grid::corner(job, left, top, threadIdx.x, points);
    __syncthreads();
    if (x < job.width && y < job.height)
        grid::draw(job, points, x, y, data + y * pitch + x * 3 * (job.bits / 8));
}

__global__ void expose_max(const Job* jobs, int count, grid::Pass pass, uint8_t* output,
                            size_t pitch) {
    __shared__ FacePoint points[4];
    const int left = blockIdx.x * grid::size, top = blockIdx.y * grid::size;
    const int x = left + threadIdx.x, y = top + threadIdx.y;
    const auto& first = jobs[0];
    const bool active = x < first.width && y < first.height;
    grid::Light light{};
    if (active)
        light = pass.start(y * first.width + x);
    for (int i = 0; i < count; ++i) {
        const auto& job = jobs[i];
        if (!job.small && !threadIdx.y && threadIdx.x < 4)
            grid::corner(job, left, top, threadIdx.x, points);
        __syncthreads();
        if (active) {
            Vec colour;
            grid::sample(job, points, x, y, colour);
            light.add(colour);
        }
        // Every thread must finish reading this tile before the next view.
        __syncthreads();
    }
    if (active)
        pass.finish(first, x, y, light, output, pitch);
}
} // namespace

void launch_cells(Job job, const CellOptics* optics, uint8_t* pixels, size_t pitch,
                  unsigned* uncovered, CUstream stream) {
    if (optics) {
        job.optics = optics;
        launch_x4(job, job, 1, {}, pixels, pitch, uncovered, stream);
        return;
    }
    const dim3 block(grid::size, grid::size);
    const dim3 blocks((job.width + block.x - 1) / block.x, (job.height + block.y - 1) / block.y);
    project_max<<<blocks, block, 0, stream>>>(job, pixels, pitch);
}

void launch_exposure(const Job& first, const Job* jobs, int count, grid::Pass pass,
                     uint8_t* output, size_t pitch, unsigned* uncovered, CUstream stream) {
    if (first.optics) {
        launch_x4(first, jobs, count, pass, output, pitch, uncovered, stream);
        return;
    }
    const dim3 block(grid::size, grid::size);
    const dim3 blocks((first.width + block.x - 1) / block.x, (first.height + block.y - 1) / block.y);
    expose_max<<<blocks, block, 0, stream>>>(jobs, count, pass, output, pitch);
}
} // namespace sisu360
