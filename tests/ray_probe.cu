#include "ray_fixture.hpp"
#include "reference_view.cuh"
#include <cuda_runtime.h>
#include <memory>

namespace test {
using namespace sisu360;
namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}

__global__ void project(Job job, Vec64* rays) {
    const int i = int(threadIdx.x);
    if (i < ray_count)
        rays[i] =
            reference::direction(job, ray_vertex(i, 43, job.width), ray_vertex(i, 97, job.height));
}
} // namespace

void check_device_rays() {
    Vec64* output = nullptr;
    check(cudaMalloc(&output, ray_count * sizeof(Vec64)));
    std::unique_ptr<Vec64, decltype(&cudaFree)> owner(output, cudaFree);
    check_rays([&](const View& view, int projection, Rays& rays) {
        Job j{};
        j.projection = projection;
        j.width = view.width;
        j.height = view.height;
        j.focal = reference::focal(view);
        project<<<1, ray_count>>>(j, output);
        check(cudaGetLastError());
        check(cudaMemcpy(rays.data(), output, rays.size() * sizeof(Vec64), cudaMemcpyDeviceToHost));
    });
}
} // namespace test
