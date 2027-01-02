#pragma once
#include "sisu360.hpp"

namespace sisu360 {
// Caller-owned writable device storage from cudaMalloc or cudaMallocPitch.
// Pitch and capacity are bytes. Stream is a cudaStream_t or nullptr for the default stream.
// Use the same primary device context as the decoded frame. CUDA graph capture is unsupported.
struct DeviceTarget {
    void* data;
    size_t pitch;
    size_t bytes;
    int device;
    void* stream;
};

// Available in CUDA builds for device-resident frames. Writes packed BGR8 or BGR16,
// leaves row padding intact and waits for completion before returning.
void render_device(const Frame& frame, const View& view, const DeviceTarget& target);
void render_exposure_device(const Frame& frame, std::span<const View> views,
                            const DeviceTarget& target);
void render_still_device(const Frame& frame, std::span<const View> views,
                         const DeviceTarget& target);
class Shot;
void render_shot_device(Shot&, int output_index, const DeviceTarget&);
} // namespace sisu360
