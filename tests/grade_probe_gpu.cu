#include "reference_grade.cuh"
#include "reference_sampling.cuh"
#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>

using namespace sisu360;

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}

template <class T> auto upload(const T* data, int count) {
    T* pointer = nullptr;
    const auto bytes = sizeof(T) * count;
    check(cudaMalloc(&pointer, bytes));
    std::unique_ptr<T, decltype(&cudaFree)> owner(pointer, cudaFree);
    check(cudaMemcpy(pointer, data, bytes, cudaMemcpyHostToDevice));
    return owner;
}

__global__ void apply_grade(const reference::GradePoint* table, Vec* samples, int count) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count)
        samples[i] = reference::grade_bgr(table, reference::to_bgr(samples[i]));
}
} // namespace

void grade_on_device(const reference::GradePoint* table, Vec* samples, int count) {
    const auto lut = upload(table, reference::grade_count);
    const auto data = upload(samples, count);
    apply_grade<<<(count + 255) / 256, 256>>>(lut.get(), data.get(), count);
    check(cudaGetLastError());
    check(cudaMemcpy(samples, data.get(), sizeof(Vec) * count, cudaMemcpyDeviceToHost));
}
