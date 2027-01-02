#pragma once
#include "sisu360/sisu360.hpp"

namespace sisu360 {
// Accumulated across one synchronous set of Python host views.
struct GpuProfile {
    uint64_t views = 0, exposure_allocations = 0;
    double allocation_ms = 0;
    double optics_ms = 0;
    uint64_t optics_bytes = 0;
    double descriptors_ms = 0;
    uint64_t descriptor_bytes = 0;
    double kernel_ms = 0, lens_flag_ms = 0, output_ms = 0;
    uint64_t lens_flag_bytes = 0, output_bytes = 0, workspace_peak_bytes = 0;
    uint64_t pool_used_peak_bytes = 0, pool_reserved_peak_bytes = 0;
    bool pooled = false;

    void render(const Frame&, const View&, void*, size_t stride, size_t bytes);
};
} // namespace sisu360
