# Sisu360

Experimental standalone C++20 library for projecting several virtual cameras from one decoded 360° instant. The first intended consumer is [SisuCutAI](https://github.com/rippe77/sisucutai). The library has no Python or SisuCutAI runtime requirement. This repository contains a **feasibility prototype**. Use trusted local test files only.

**Continue development** with the [implementation plan](docs/superpowers/plans/2026-12-31-sisu360.md), [design and compatibility matrix](docs/superpowers/specs/2026-12-31-sisu360.md) and [initial measurements](docs/feasibility.md).

- Tested on one X4 recording, camera-relative view, bare lenses, original and matched LRV. A static blend covers the lens boundary. No stabilization, motion correction, automatic seam fitting or grading yet.
- Synthetic equirectangular tests cover axes, wrap, poles, seeking and retained frames. MAX EAC is experimental. Other Insta360 models still need original recordings. No capability is production-qualified.
- CPU projection directly samples YUV420 surfaces. Optional NVDEC currently downloads the full input. No CUDA renderer or device output yet.

## Build and install

Use CMake 3.24+, a C++20 compiler and FFmpeg development libraries (tested with shared FFmpeg 8.1 on Windows x64, avformat, avcodec and avutil). Set `FFMPEG_ROOT` to the SDK containing `include`, `lib` and `bin`. Use matching DLLs. OpenMP is detected automatically. CUDA tools are optional for future GPU development.

```powershell
$env:PATH = "$env:FFMPEG_ROOT\bin;$env:PATH"
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release --prefix "$PWD/build/prefix"
cmake -S examples -B build/app "-DCMAKE_PREFIX_PATH=$PWD/build/prefix"
cmake --build build/app --config Release
.\build\app\Release\views.exe $env:SISU360_ORIGINAL
```

`examples` is a separate CMake project. It uses `find_package(Sisu360 0.1 CONFIG REQUIRED)` and links `Sisu360::sisu360`. With an OpenCV C++ SDK available at configure time, the example wraps the host output in a `cv::Mat` and converts it to grayscale. Keep the `Image` alive while using its storage.

```cpp
#include <sisu360/sisu360.hpp>
#include <opencv2/core.hpp>

void process(const std::filesystem::path& path) {
    auto source = sisu360::open(path);
    auto f = source.next();
    if (!f) return;
    auto image = f->render({1280, 720});
    cv::Mat bgr(image.height, image.width, CV_8UC3, image.data(), image.stride);
    cv::Scalar mean = cv::mean(bgr);
}
```

## Python and OpenCV

Build the thin extension from this checkout in a clean virtual environment with the FFmpeg SDK still configured. Set `SISU360_ORIGINAL` and optionally `SISU360_PROXY` to local media paths. Select the actual lens profile for the recording.

```powershell
python -m pip install . opencv-python-headless
python tests/sphere.py
python examples/views.py $env:SISU360_ORIGINAL
python examples/views.py $env:SISU360_ORIGINAL --proxy $env:SISU360_PROXY
python examples/bench.py $env:SISU360_ORIGINAL --backend nvdec --width 1920 --views 2
```

```python
import cv2
import sisu360

with sisu360.open(path, backend="cpu") as source:
    frame = source.next()
    if frame is None:
        raise ValueError("empty recording")
    front, side = frame.render_views([sisu360.View(), sisu360.View(yaw=90)])
gray = cv2.cvtColor(front, cv2.COLOR_BGR2GRAY)
print(frame.pts, frame.time_base, gray.shape)
```

## Prototype contract

- One caller per source. `next()` returns the next presentation instant. `seek(seconds)` uses time relative to stream start and selects the last PTS at or before that time. Seeking flushes the decoder. A later frame read during selection is buffered. EOF returns an empty optional or Python `None`. Invalid options, missing timestamps, desynchronized tracks and unsupported formats raise exceptions. Random-access edge cases remain under test.
- A frame owns its decoded surfaces and survives further decoding, seeking and closing. `decoded` counts returned decoder frames across tracks, including seek work. Codec-internal reference frames are outside this counter. Rendering does no I/O. C++ `render_into` accepts a writable BGR target with byte stride and capacity. NumPy results own separate storage. Render releases the GIL. Avoid concurrent calls on a source.
- Camera axes are right, down, forward. Angles in degrees, positive yaw right and pitch up. Apply roll, pitch, yaw in that order. Horizontal FOV starts at 5°, maximum 145° rectilinear, 175° Panini, 220° fisheye or 340° stereographic. Only `camera` stabilization is accepted. Set `layout="equirect"` for an untagged stitched 2:1 source.
- BGR8 or native-endian BGR16, bilinear filtering. 16-bit output retains finer steps from a 10-bit input. Matrix/range conversion is provisional. No transfer function conversion or I-Log display transform. The default CPU path needs no NVIDIA runtime. `nvdec` requires compatible hardware and FFmpeg. `auto` falls back at device creation only. Inspect `source.info.backend` and `source.info.fallback`.
- API and ABI may change before 1.0. Rebuild consumers against the exact release. No SisuCutAI configuration or installer changes are required for these tests.

## Attribution and distribution

Camera geometry, calibration and format conventions were adapted from the MIT-licensed reframe360 project. See [the upstream notice](https://github.com/joshp123/reframe360/blob/2c32239a7b32960861e955cbecaba8f92b3b77f4/LICENSE) and the reference revisions in the design. No separate license has yet been selected for original Sisu360 code. No camera media, third-party binaries, FFmpeg or NVIDIA SDK are bundled. Review the [FFmpeg licensing guidance](https://ffmpeg.org/legal.html) and the actual build configuration before distributing any package.
