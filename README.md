# Sisu360

Experimental standalone C++20 library for projecting several virtual cameras from one decoded 360° instant. The first intended consumer is [SisuCutAI](https://github.com/rippe77/sisucutai). The library has no Python or SisuCutAI runtime requirement. This repository contains a **feasibility prototype**. Use trusted local test files only.

**Continue development** with the [implementation plan](docs/superpowers/plans/2026-12-31-sisu360.md), [design and compatibility matrix](docs/superpowers/specs/2026-12-31-sisu360.md) and [initial measurements](docs/feasibility.md).

- Tested on one X4 recording, camera-relative view, bare lenses, original and matched LRV. A static blend covers the lens boundary. No stabilization, motion correction, automatic seam fitting or grading yet.
- Synthetic equirectangular tests cover axes, wrap, poles, seeking and retained frames. MAX EAC is experimental. Other Insta360 models still need original recordings. No capability is production-qualified.
- CPU projection directly samples YUV420 surfaces. Optional NVDEC currently downloads the full input. No CUDA renderer or device output yet.

## Build and install

Use CMake 3.24+, Ninja, an ISO C++20 compiler and shared FFmpeg development libraries (avformat, avcodec and avutil). The CPU package has no OpenCV, Python or NVIDIA requirement. OpenMP is detected automatically. Use an empty build tree per compiler. Keep older Visual Studio generator builds outside the presets' `build/` directory on case-insensitive filesystems.

| Platform | Locally exercised CPU configurations | Installed consumers |
|---|---|---|
| Windows x64 | MSVC 19.44 Debug, Release, RelWithDebInfo and ASan. clang-cl 22 Release without OpenMP | FFmpeg 8.1, C++ OpenCV 4.12 on both compilers, Python 3.13 wheel with MSVC |
| Debian 13 x86_64 | GCC 14 Debug, Release, RelWithDebInfo and ASan/UBSan. Clang 19 Release without OpenMP | FFmpeg 7.1, C++ OpenCV 4.10 on both compilers, Python 3.13 wheel with GCC |

These are synthetic checks. Newer toolchains, other distributions, cameras and GPU paths require their own verification. Keep both platforms in scope for every feature.

### Windows x64

Use an x64 Developer PowerShell for MSVC Build Tools with the Windows SDK. The Visual Studio IDE is optional. Set `FFMPEG_ROOT` to an SDK with matching headers, import libraries and DLLs in `include`, `lib` and `bin`. For the OpenCV path, set `OpenCV_DIR` to the directory containing OpenCVConfig.cmake and add the matching runtime directory to PATH.

```powershell
$env:CXX = "cl"
$env:PATH = "$env:FFMPEG_ROOT\bin;$env:PATH"
cmake --preset release
cmake --build --preset release
ctest --preset release
cmake --install build/release
cmake -S examples -B build/app -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$PWD/build/release/prefix"
cmake --build build/app
.\build\app\views.exe build/release/contract-sphere.y4m --equirect
```

### Linux x86_64

On Debian 13, omit `libopencv-dev` for a plain C++ consumer. Install `clang` and `libomp-dev` for an alternative toolchain.

```sh
sudo apt-get update
sudo apt-get install cmake ninja-build g++ libavcodec-dev libavformat-dev libavutil-dev libopencv-dev
export CXX=g++
cmake --preset release
cmake --build --preset release
ctest --preset release
cmake --install build/release
cmake -S examples -B build/app -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/build/release/prefix"
cmake --build build/app
build/app/views build/release/contract-sphere.y4m --equirect
```

### Development checks

- The GitHub Actions workflow runs synthetic checks only on manual dispatch. Reproduce the optional, negative and strict installed OpenCV checks with `python tests/check_install.py build/release` after CTest and installation, using a shell with the same compiler and SDKs.
- Add `-DSISU360_REQUIRE_OPENCV=ON` to the example configure command to require grayscale conversion. CTest generates the synthetic file in the build tree. No recording is needed.
- Replace `release` in the configure, build and test commands with `debug`, `relwithdebinfo` or `sanitize`. The latter instruments the native tests with ASan on MSVC and ASan plus UBSan on GCC/Clang. Use a developer shell with the sanitizer runtime on PATH.
- Use `$env:CXX = "clang-cl"` or `export CXX=clang++` before configuring fresh library and example trees. Add `-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON` to the library configuration for the tested serial path.
- Opt in at configure time with `-DSISU360_CLANG_TIDY=ON` or `-DSISU360_IPO=ON` for static analysis or a Release LTO experiment. Check changed C++ lines using the project's clang-format style. Retain the portable baseline for performance comparisons.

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

Build the thin extension from this checkout with the same compiler and FFmpeg SDK. On Windows run `python -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. On Debian install `python3-dev python3-venv`, then run `python3 -m venv .venv` and `. .venv/bin/activate`. Test with the installed wheel in either activated environment.

```sh
python -m pip install . opencv-python-headless pytest
python tests/sphere.py
python -m pytest -q tests
```

For optional local media checks in PowerShell, use the commands below. Set `SISU360_ORIGINAL` and optionally `SISU360_PROXY` to local media paths. Select the actual lens profile for the recording.

```powershell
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

- `sisu360::inspect(path, options)` and Python `sisu360.inspect(path, **options)` return metadata without creating a GPU context or starting the source decoder. FFmpeg can decode internally when a header lacks dimensions or timing. `stream_probes` counts calls to its stream discovery routine. Unknown firmware is empty, unknown bit depth is zero. A calibration identifier describes the original lens data, crop, track order and cover. Keep it private. Read `warnings` before using `capabilities`, which describe experimental operations only. A matching proxy passes capture, track and initial timestamp checks. Continue to verify timing on real inputs.
- One caller per source. `next()` advances sequentially. `seek_pts(tick)` uses **absolute** presentation timestamps in `info.num / info.den` seconds per tick. `seek(seconds)` uses time relative to stream start. Both choose the last PTS at or before the target in a half-open interval. A seek flushes the decoders and buffers at most one later frame per track. Seek once per contiguous segment and advance with `next()` to avoid redundant decoding.
- Outside the recording, `seek_pts` returns an empty optional or Python `None`. After EOF, `next()` remains empty until a successful seek. Negative seconds, non-increasing timestamps, mismatched lens times and ambiguous final frame duration during selection raise errors. The shorter lens limits the output. The compressed timing tests use FFmpeg and ffprobe on PATH.
- A frame owns its decoded surfaces and survives further decoding, seeking and closing. `decoded` counts returned decoder frames across tracks, including seek work. Codec-internal reference frames are outside this counter. Rendering does no I/O. C++ `render_into` accepts a writable BGR target with byte stride and capacity. NumPy results own separate storage. Render releases the GIL. Avoid concurrent calls on a source.
- Camera axes are right, down, forward. Angles in degrees, positive yaw right and pitch up. Apply roll, pitch, yaw in that order. Horizontal FOV starts at 5°, maximum 145° rectilinear, 175° Panini, 220° fisheye or 340° stereographic. Only `camera` stabilization is accepted. Set `layout="equirect"` for an untagged stitched 2:1 source.
- BGR8 or native-endian BGR16, bilinear filtering. 16-bit output retains finer steps from a 10-bit input. Matrix/range conversion is provisional. No transfer function conversion or I-Log display transform. The default CPU path needs no NVIDIA runtime. `nvdec` requires compatible hardware and FFmpeg. `auto` falls back at device creation only. Inspect `source.info.backend` and `source.info.fallback`.
- API and ABI may change before 1.0. Rebuild consumers against the exact release. No SisuCutAI configuration or installer changes are required for these tests.

## Attribution and distribution

Camera geometry, calibration and format conventions were adapted from the MIT-licensed reframe360 project. See [the upstream notice](https://github.com/joshp123/reframe360/blob/2c32239a7b32960861e955cbecaba8f92b3b77f4/LICENSE) and the reference revisions in the design. No separate license has yet been selected for original Sisu360 code. No camera media, third-party binaries, FFmpeg or NVIDIA SDK are bundled. Review the [FFmpeg licensing guidance](https://ffmpeg.org/legal.html) and the actual build configuration before distributing any package.
