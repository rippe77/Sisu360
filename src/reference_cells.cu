// Keep contraction settings for reference cells independent of the native kernels.
#include "grid.cuh"
#include <cuda_runtime.h>

namespace sisu360 {
namespace {
template <class Point>
__global__ void project_cells(const Job job, uint8_t* data, size_t pitch, unsigned* uncovered) {
    __shared__ Point points[4];
    const int left = blockIdx.x * grid::size, top = blockIdx.y * grid::size;
    const int x = left + threadIdx.x, y = top + threadIdx.y;
    if constexpr (std::is_same_v<Point, FacePoint>) {
        // Small MAX views evaluate every ray. This branch is uniform for the block.
        if (job.small) {
            if (x < job.width && y < job.height)
                write_pixel<false>(job, x, y, data + y * pitch + x * 3 * (job.bits / 8));
            return;
        }
    }
    if (!threadIdx.y && threadIdx.x < 4)
        grid::corner(job, left, top, threadIdx.x, points);
    __syncthreads();
    const bool missing = x < job.width && y < job.height &&
                         !grid::draw(job, points, x, y, data + y * pitch + x * 3 * (job.bits / 8));
    if (uncovered && __syncthreads_or(missing) && !threadIdx.x && !threadIdx.y)
        atomicExch(uncovered, 1u);
}
} // namespace

void launch_cells(Job job, const CellOptics* optics, uint8_t* pixels, size_t pitch,
                  unsigned* uncovered, CUstream stream) {
    const dim3 block(grid::size, grid::size);
    const dim3 blocks((job.width + block.x - 1) / block.x, (job.height + block.y - 1) / block.y);
    job.optics = optics;
    if (optics)
        project_cells<grid::Corner><<<blocks, block, 0, stream>>>(job, pixels, pitch, uncovered);
    else
        project_cells<FacePoint><<<blocks, block, 0, stream>>>(job, pixels, pitch, uncovered);
}
} // namespace sisu360
