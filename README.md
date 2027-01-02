# Sisu360

Sisu360 is an experimental C++20 library for reading 360° video and rendering virtual camera views in memory. It runs independently of Python, OpenCV, NVIDIA hardware and [SisuCutAI](https://github.com/rippe77/sisucutai). Use trusted local recordings only.

**Continue development** with the [implementation plan](docs/superpowers/plans/2026-12-31-sisu360.md), [design and compatibility matrix](docs/superpowers/specs/2026-12-31-sisu360.md) and [initial measurements](docs/feasibility.md). See [development evidence](docs/validation.md) for profiling and reference checks.

- Tested bare X4 originals and matched LRVs at 30000/1001 and 24/1. [Inventory and exclusions](docs/support.md#x4-evidence) distinguish inspection, motion loading and image tests. The reference shot path includes adaptive seams, motion stabilization and a virtual shutter.
- Synthetic equirectangular tests cover axes, wrap, poles, seeking and retained frames. MAX EAC is experimental. X3 inspection is limited to metadata and pairing. See [recording evidence](docs/support.md). No capability is production-qualified.
- CPU projection directly samples YUV420 surfaces. The `nvdec` backend downloads decoded frames. The optional `cuda` backend projects from device memory.

## Architecture

![Sisu360 routes synchronized video and camera data through either CPU or CUDA processing to host buffers or GPU buffers for an application to consume.](docs/architecture.svg)

Use [VideoCapture](#python-and-opencv) to grab one source instant and retrieve several views.
The renderer samples the requested views directly from the decoded surfaces. Dual fisheye
footage needs no intermediate 8K panorama. Use [Shot](#reference-shots) for a planned
camera move with exact timing, stabilization and ordered shutter samples.

For a tagged X4 original, the CUDA path can keep full images on the GPU from NVDEC
through projection to an application-owned NVENC writer. The CPU still handles camera
metadata, pose and seam decisions. Small overlap samples and status flags cross the
bus. Untagged X4 footage may require a full host transfer for color normalization.
The application owns encoding, audio and container output.

## X4 to 4K export

The camera turns once with world stabilization and a 180° shutter
on the same 8K X4 original. Each run writes **1,350 H.264 frames at 3840 × 2160** in a
video-only MP4. That is 45.045 seconds at 30000/1001 fps. The table shows
medians of three exports per route on Windows 11, Core i7-13850HX and
RTX A1000 Laptop GPU (6 GB). Times include opening, rendering, encoding
and finishing the file. The reference CLIs include their own checks.
Independent verification runs separately.

| Renderer | Decode | Projection and delivery | H.264 encoder | Seconds | fps |
|---|---|---|---|---:|---:|
| [Josh's reframe360](https://github.com/joshp123/reframe360/commit/2c32239a7b32960861e955cbecaba8f92b3b77f4) | CPU | CPU → host | x264 fast | 264.98 | 5.09 |
| Sisu360 | CPU | CPU → host | x264 fast | 222.39 | 6.07 |
| Sisu360 | CPU | Upload → CUDA → host | x264 fast | 140.25 | 9.63 |
| [MAX-capable fork](https://github.com/rippe77/reframe360/commit/969555648c4b95d203faa097dd96c83dc4bc9333) | NVDEC | CPU → host | FFmpeg NVENC P6 | 140.00 | 9.64 |
| Sisu360 | NVDEC | CUDA → host | FFmpeg NVENC P6 | 61.53 | 21.94 |
| Sisu360 | NVDEC | CUDA → host → GPU | OpenCV NVENC P5 | 41.64 | 32.42 |
| Sisu360 | NVDEC | CUDA → GPU writer | OpenCV NVENC P5 | 34.65 | 38.97 |
| Sisu360 | NVDEC | CUDA → GPU writer with prefetch | OpenCV NVENC P5 | **28.11** | **48.02** |

Compare rows **within the same encoder group**. The first five routes
deliver 16 bits per RGB channel to FFmpeg. The last three use 8-bit BGR
and OpenCV CUDA with a different NVENC preset and a larger output file.
The host round trip downloads each 4K frame and uploads it again.
Direct delivery renders into the writer's GPU buffer. Prefetch also lets
one reader decode the next selected source picture and update the seam
while CUDA renders the current view.

The P6 exports were byte-identical across both renderers. Sisu360 was
**2.28× as fast as the fork** in this comparison. The three P5 routes
also produced identical files within their group. In a separate check,
all 1,350 uncompressed RGB48 frames from CPU and CUDA matched both
reference renderers. Threaded x264 with rate limits produced different
files even on repeated encodes of identical input.

A [follow-up at pixel revision 17](docs/validation.md#x4-single-view-rgb48-rounding)
also checked the same move with the virtual shutter set to 0°.
All 1,350 RGB48 frames matched the fork at both shutter angles on
four Sisu360 routes. The table retains the original benchmark timings.

Against the same uncompressed sequence, [mean luma SSIM](docs/validation.md#encoded-image-quality-on-the-4k-matrix)
was 0.98575 for P6 (570 MB) and 0.99117 for P5 (958 MB). The higher
P5 data rate matters when comparing delivery quality.

In a [follow-up with reusable CUDA storage](docs/validation.md#isolating-the-native-4k-writer),
prefetch delivered **48.38 fps** with NVENC at 99.4% mean utilization.
The same camera move without encoding reached 64.65 fps including
startup. The writer alone processed 57.95 fps after staging a repeating
30-picture sequence in GPU memory.

See the [full measurements](docs/validation.md#sustained-4k-x4-export)
for ranges, background load, encoder settings, checksums and limits.
[Reproduce the matrix](tests/reference/reframe360-9695556.md#moving-4k-export-matrix)
with a private recording.

## Build and install

Use CMake 3.24+, Ninja, an ISO C++20 compiler and shared FFmpeg 9.1 development libraries. The CPU core works without OpenCV, Python or NVIDIA. OpenMP is detected automatically. Use an empty build tree per compiler. After changing SDKs, configure with `--fresh`, reinstall and rebuild consumers and wheels.

### Dependencies

- The core uses `libavformat` for streams, packets and seeking, `libavcodec` for CPU or NVDEC decoding, `libavutil` for frames and hardware contexts, and `libavfilter` for reference color normalization. Sisu360 handles camera geometry, stabilization, seams and projection. Test fixtures, independent probes and export examples use the `ffmpeg` and `ffprobe` programs separately.
- For OpenCV integration use 5.1 or later in the 5.x series. The C++ consumer uses `core` and `imgproc`. The optional Python extra installs `opencv-python-headless>=5.1,<6` for the same version range as SisuCutAI. The base wheel requires NumPy and the FFmpeg runtime.
- Local setup and manual CI pin [FFmpeg 9.1 shared builds](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/tag/autobuild-2026-12-31-12-43) at `n9.1-70-g8012bd6348` and [OpenCV 5.1.0](https://github.com/opencv/opencv/releases/tag/5.1.0). The Windows SDK is the LGPL build with libopenh264. The Linux development SDK is the GPL build with libx264 for synthetic tests. Keep these third-party downloads under the ignored build directory. Review distribution terms separately before packaging any binaries.
- The scripts verify archive digests and leave system installations unchanged. For a manually supplied SDK, set `FFMPEG_ROOT` to a prefix containing matching `include`, `lib` and `bin` directories and put its programs and shared libraries on the executable and library search paths. For the strict example set `OpenCV_DIR` to the directory containing `OpenCVConfig.cmake` and make the matching runtime available. Use the same environment when running the application.

The [current verification record](docs/validation.md#installed-builds-with-the-input-counter) covers the four compiler jobs and the two local CUDA runs. See the [integration branch results](docs/consumer.md#integration-branch) for the separate consumer tests.

### Windows x64

Use an x64 Developer PowerShell for MSVC Build Tools with the Windows SDK and 7-Zip. The Visual Studio IDE is optional. Run the SDK script again in each new shell to activate the cached files.

```powershell
$env:CXX = "cl"
& .\scripts\sdk.ps1
cmake --preset release --fresh
cmake --build --preset release
ctest --preset release
cmake --install build/release
cmake -S examples -B build/app --fresh -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$PWD/build/release/prefix" -DSISU360_REQUIRE_OPENCV=ON
cmake --build build/app
.\build\app\views.exe build/release/contract-sphere.y4m --equirect
```

### Linux x86_64

On Debian 13 use the following commands. For Clang install `clang` and `libomp-dev` and select `CXX=clang++` in a separate build tree. The first SDK setup builds OpenCV from source. In subsequent shells source the generated environment file.

```sh
sudo apt-get update
sudo apt-get install ca-certificates curl xz-utils pkg-config cmake ninja-build g++
export CXX=g++
bash scripts/sdk.sh
. build/sdk/env.sh
cmake --preset release --fresh
cmake --build --preset release
ctest --preset release
cmake --install build/release
cmake -S examples -B build/app --fresh -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/build/release/prefix" -DSISU360_REQUIRE_OPENCV=ON
cmake --build build/app
build/app/views build/release/contract-sphere.y4m --equirect
```

### Optional NVIDIA build

Use a separate prefix and virtual environment. Install an NVIDIA driver, NVCC with a compatible C++20 host compiler and FFmpeg with CUDA/NVDEC support. Use `cuda-release`, `cuda-debug` or `cuda-relwithdebinfo`. The examples below use a local GPU for CMake architecture discovery and run hardware tests. For compilation without hardware, omit `SISU360_GPU_TESTS` and set `CMAKE_CUDA_ARCHITECTURES` to the intended target. A CUDA binary needs the NVIDIA driver at runtime. Keep a CPU build for machines without that driver.

Windows x64, with the CPU prerequisites, CUDA Toolkit on PATH and FFmpeg with libopenh264, in a developer PowerShell.

```powershell
$env:CXX = "cl"
$env:CUDACXX = (Get-Command nvcc).Source
cmake --preset cuda-release -DCMAKE_CUDA_ARCHITECTURES=native -DSISU360_GPU_TESTS=ON -DSISU360_TEST_ENCODER=libopenh264
cmake --build --preset cuda-release
ctest --preset cuda-release
cmake --install build/cuda-release
$env:CMAKE_ARGS = "-DSISU360_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native"
python -m pip install .
Remove-Item Env:CMAKE_ARGS
```

Linux x86_64, with the CPU prerequisites, CUDA Toolkit on PATH and FFmpeg with libx264.

```sh
export CXX=g++
export CUDACXX="$(command -v nvcc)"
cmake --preset cuda-release -DCMAKE_CUDA_ARCHITECTURES=native -DSISU360_GPU_TESTS=ON
cmake --build --preset cuda-release
ctest --preset cuda-release
cmake --install build/cuda-release
CMAKE_ARGS="-DSISU360_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native" python -m pip install .
```

Keep the same CUDA Toolkit on PATH when configuring a new consumer. If multiple SDKs are installed, set `CUDAToolkit_ROOT` to the chosen toolkit directory. For the independent C++ consumer use the CPU commands with `build/cuda-app` and `build/cuda-release` in place of `build/app` and `build/release`. Select `backend="cuda"` explicitly. The other backends retain their original semantics. The new path keeps decoded NV12/P010 surfaces on CUDA device 0, with at most eight live frame instants per source. Release a frame and retry if that limit is reached. Host calls return BGR with one output-sized download per view. Python fills a NumPy-owned array directly. Host-bound CUDA renders use stream-ordered allocation where available. See [retained-frame and sequential measurements](docs/validation.md#retained-frame-projection-and-allocation). Calibrated dual-lens views also read back a four-byte coverage flag, including on device output. A view fails if neither lens covers a ray. Discard caller-owned output after an error because it can be partially written. For caller-owned GPU storage, include `<sisu360/cuda.hpp>` and call `sisu360::render_device(frame, view, {ptr, pitch, capacity, 0, stream})`. Use a device 0 primary-context allocation from `cudaMalloc` or `cudaMallocPitch`. Pitch and remaining capacity are bytes. The function waits for completion. Pass the caller's CUDA stream or `nullptr`. Use an ordinary CUDA stream. Pitched OpenCV CUDA targets are described in the Python section below.

For Python GPU tests set `SISU360_TEST_CUDA=1` in the environment. With a working NVENC encoder also set `SISU360_TEST_NVENC=1`. Run `python -m pytest -q tests` with the installed CUDA package. Synthetic H.264 fixtures use libx264 if available, then libopenh264. Set the environment variable `SISU360_TEST_ENCODER` to override the fixture encoder. CTest uses the separate CMake cache entry of the same name.

Manual CI can also compile the CUDA test and consumer on both primary compilers. The separate runtime job requires a provisioned Linux runner identified by the repository variable `SISU360_GPU_RUNNER`, a dispatch on main and the runtime input. Only enable this on isolated, disposable hardware with the dependencies above. The default dispatch uses CPU tests only.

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

Build the thin extension from this checkout with the same compiler and FFmpeg SDK. On Windows run `python -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. On Debian install `python3-dev python3-venv`, then run `python3 -m venv .venv` and `. .venv/bin/activate`. Use `python -m pip install .` for just the bindings. For the full test suite install the OpenCV extra as follows.

```sh
python -m pip install ".[opencv]" pytest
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

See [offline consumer experiments](docs/consumer.md) for shared random views, exact presentation sequences and stitched camera conventions.

`VideoCapture` keeps one decoded picture for interactive camera changes.
`read()` advances and renders a BGR NumPy image. After `grab()` or
`seek_pts()`, `retrieve()` and `render_views()` can render the held picture
repeatedly. Use `read_into()` or `retrieve_into()` to reuse a NumPy buffer.

```python
with sisu360.VideoCapture(path, lens="bare", motion=True) as camera:
    camera.set_resolution(640, 360)
    camera.set_stabilization("world")
    if camera.grab():
        front, right, back, left = camera.render_views(
            [{"yaw": angle} for angle in (0, 90, 180, -90)]
        )
        print(camera.pts, camera.time_base)
```

The example assumes a confirmed bare X4 recording. Pass `motion=True` at
open to enable stabilized views. A clean EOF returns `(False, None)` from
`read()`. Access after `release()` and decoder failures raise errors
during acquisition. Use the normal source options to select input layout,
proxy, processing backend and reference configuration.

Use `render_views(views, fine=True)` with reference views for the still
filter used in reframe360 parity checks. With [CUDA OpenCV](docs/opencv-cuda.md)
and `backend="cuda"`, `read_cuda()` returns an owning `cv2.cuda.GpuMat`.
Pass a preallocated `GpuMat` to `read_into()` or `retrieve_into()` to
reuse the target. An optional `stream` accepts an OpenCV CUDA stream.
Use `fine=True` with `interpolation="reframe"` on the single-image methods
to select the same still filter. With CUDA, reduction happens on the GPU.
NumPy delivery downloads the reduced image and `GpuMat` delivery keeps it
on the device.
Calls complete the write before returning. Finish any consumer work on
a target before reusing it, or use the same stream for both operations.
The [optional OpenCV NVENC build](docs/opencv-cuda.md#optional-nvenc-video-only-check)
can encode these device targets to a video-only H.264 stream.

For an exact `Shot` opened on the CUDA backend, call
`sisu360.render_shot_cuda(shot, output_index)` to return an owning GPU
image. Pass `out=target` and an optional OpenCV CUDA `stream` to reuse a
matching `GpuMat`. The output is packed BGR at the shot's size and 8-bit
or 16-bit depth, with the same source selection and ordered shutter
samples as `shot.render()`. The function waits for the device write to
complete before returning.

For a batch of selected X4 stills, open a fresh capture with
`seam="reframe", seam_history="selected"`. Each acquisition contributes
once to the seam in the order requested, with the fork's one-frame
still settling. Rendering more views of the
held picture adds no observations. Use the default timeline history for
playback and timeline seeks, including seeks to an explicit seam reset.

## Prototype contract

- `sisu360::inspect(path, options)` and Python `sisu360.inspect(path, **options)` return metadata without creating a GPU context or starting the source decoder. FFmpeg can decode internally when a header lacks dimensions or timing. For color or bit depth stored in the encoded stream, use `inspect(path, probe_streams=True)` or set `Options::probe_streams` in C++. This uses the same stream discovery as opening a source while keeping unverified cameras inspection-only. `stream_probes` counts calls to its stream discovery routine. Unknown firmware is empty, unknown bit depth is zero. A calibration identifier describes the original lens data, crop, track order and cover. Keep it private. Read `warnings` before using `capabilities`, which describe experimental operations only. A matching proxy passes capture, track and initial timestamp checks. Continue to verify timing on real inputs.
- For a full X4 or MAX sensor check pass `motion=True` to `inspect` or `open` (C++ `Options::motion`). This reads and integrates the sensor timeline, so it costs more than a header check. Both `Info.motion_frames` and `Info.motion_step_pts` are zero without validation. Otherwise the covered frame starts are `start_pts + i * motion_step_pts` for `0 <= i < motion_frames`. Use the integer count and step for the exclusive end. The check cannot establish that every video picture decodes or that a hold is accurate. Unsupported profiles fail explicitly.
- One caller per source. `next()` advances sequentially. `seek_pts(tick)` uses **absolute** presentation timestamps in `info.num / info.den` seconds per tick. `seek(seconds)` uses time relative to stream start. Both choose the last PTS at or before the target in a half-open interval. A seek may reuse the decoder position and buffers at most one later frame per track. With timeline seam history, forward seeks continue from the current picture when it is the applicable checkpoint. Each intervening picture still updates the seam. For consecutive frames, seek once and advance with `next()`.
- Outside the recording, `seek_pts` returns an empty optional or Python `None`. After EOF, `next()` remains empty until a successful seek. Negative seconds, non-increasing timestamps, mismatched lens times and ambiguous final frame duration during selection raise errors. If a seekable input ends before its last indexed video packet, sequential reading and seeks into the missing tail report an error. This check needs a known file size and a usable packet extent. The shorter lens still limits the output. The compressed timing tests use FFmpeg and ffprobe on PATH.
- A frame owns its decoded surfaces and survives further decoding, seeking and closing. `decoded` counts returned decoder frames across tracks, including seek work. Codec-internal reference frames are outside this counter. Rendering does no I/O. C++ `render_into` accepts a writable BGR target with byte stride and capacity. NumPy results own separate storage. Python releases the GIL for `render`, `render_views`, decoding and seeking. On two-track CUDA inputs independent decoders may run concurrently within one call. Calls on one Python source are serialized, including close. A sequence of calls still requires external coordination. C++ callers must serialize source access. Distinct retained frames may be rendered in parallel.
- Camera axes are right, down, forward. Angles in degrees, positive yaw right and pitch up. Apply roll, pitch, yaw in that order. Horizontal FOV starts at 5°, maximum 145° rectilinear, 175° Panini, 220° fisheye or 340° stereographic. Only `camera` is available without a validated motion track. Set `layout="equirect"` for an untagged stitched 2:1 source.
- BGR8 or native-endian BGR16. Bilinear filtering is the default. Use `view.interpolation = "cubic"` in C++ or `View(interpolation="cubic")` in Python to try 4 × 4 Catmull-Rom luma with bilinear chroma. It can sharpen detail or introduce ringing. [Both filters can alias during reduction](docs/validation.md#sampling-near-edges-and-during-reduction). [Measured costs and comparisons](docs/validation.md#optional-luma-interpolation) vary with output scale. Rebuild C++ clients after this layout change. Include both `pixel_revision` and interpolation in image cache keys. 16-bit output retains finer steps from a 10-bit input. The renderer uses the decoded frame's 4:2:0 chroma location, falling back to stream metadata and then centered sampling. Matrix and range conversion depend on the sampling profile. The [I-Log display transform](#i-log-and-output-color) is opt-in.
- The default CPU path needs no NVIDIA runtime. `nvdec` requires compatible hardware and FFmpeg. `auto` selects CPU when FFmpeg lacks a CUDA device configuration for the video codec or CUDA device creation fails. Some formats can only be checked when decoding starts. If NVDEC rejects the initial format during FFmpeg negotiation, `auto` retries the first read or seek on CPU for all tracks. Inspect `source.info.backend` and `source.info.fallback` after that request. Explicit `nvdec` and `cuda` requests remain strict. Ordinary packet errors and later decoder failures still propagate to the caller.
- API and ABI may change before 1.0. Rebuild consumers against the exact release. No SisuCutAI configuration or installer changes are required for these tests.

### Reducing fine detail

For small views of a high-resolution source try `view.interpolation = "bilinear_2x2"`
in C++ or `sisu360.View(640, 360, interpolation="bilinear_2x2")` in Python.
The benchmark, comparison and video tools accept `--interpolation bilinear_2x2`.
The default remains single-sample bilinear.

The CPU and CUDA paths project four rays at quarter-pixel offsets. Each ray
uses bilinear sampling with its own exposure, lens validity and seam blend.
The renderer clamps each BGR sample, averages in the encoded color space
and quantizes once. Any uncovered ray fails the view. This costs four
projections per pixel and can soften detail. It avoids allocating or
downloading a double-width, double-height image. It cannot remove all
aliasing. Include the interpolation string in cache keys.

### Experimental GoPro MAX originals

For a 5.6K MAX original use `sisu360.inspect(path)` to check strip geometry, timing and initial GPMF evidence. No proxy or MAX2 profile is available. Plain `open` exposes the common video interval. Set `motion=True` to validate the sensor timeline and request `world`, `camera_heading` or `fpv`. The heading follows the leveled camera direction through the poles. FPV preserves banking and attenuates fast shake using the measured frame attitudes. All six faces share one rotation per frame. IMU presence indicates a loaded trajectory, without a quality guarantee. When a validated GYRO track is present, rapid turns reduce the weight of gravity measurements. The experimental lag is 10 ms. Without that track gravity receives uniform weight and the source reports a warning. In a verified one-sample tail mismatch this option trims the uncovered instant and adds a warning. Read `source.info.duration` after opening. There is no pose extrapolation. Use the optional `SISU360_MAX` fixture for `python -m pytest -q tests/test_max.py`.

### Experimental X4 stabilization

For native Insta360 video, only the bare X4 profile can render. `inspect` can report other models and accessory flags for diagnosis. `open` rejects X4 Air, X5, X6, guards, ND and unresolved optics before decoder startup. Check the [track order and accessory limits](docs/support.md#x4-evidence) before overriding a camera flag.

X4 flags 68 = 6 and 104 = 3 can be ambiguous. Automatic selection preserves the existing bare mapping and reports a warning. `Info.lens_explicit` distinguishes a caller selection from metadata inference. Confirm the physical optics before passing `lens="bare"` for a quality comparison. An override cannot bypass proxy validation. Rebuild C++ clients after changes to `Info`.

For the experimental reframe360 seam set `options.lens = "bare"` and
`options.seam = "reframe"` in C++ or use
`sisu360.open(path, lens="bare", seam="reframe")`. The default `"fixed"` retains the previous
blend. Include `Info.seam`, interpolation and `pixel_revision` in cache keys.
This option targets standard X4 footage with the BT.709 matrix. It requires a
confirmed lens profile. Original MAX uses the in-camera EAC stitch.

Set `view.interpolation = "reframe"` in C++ or pass `interpolation="reframe"`
to `sisu360.View` to reproduce the fork's 8 × 8 cells on CPU or CUDA. This
requires the experimental seam on X4. On MAX EAC, leave `seam="fixed"`.
The cell path interpolates sampling positions, lens weights and color offsets.
It combines limited-range P010 samples before applying the BT.709 matrix.
The 16-bit output corresponds to the ungraded RGB48 image in BGR order.
The 8-bit path rounds each 16-bit channel to the nearest byte using
`(code + 128) / 257` with integer division. These settings describe one
exposure at native decode size. The fork can choose a smaller lens raster
for an entire shot, and its virtual shutter can combine several views.
It uses exact rays across cube edges and for small MAX views. On X4 a cell
can include a corner beyond a sensor edge. The renderer keeps its projected
position for interpolation and checks the actual ray before extending an
edge sample. A ray outside both lenses still fails the view.
To isolate the effect of cell interpolation on X4, keep the same seam and
select `interpolation="cubic"` for direct per-pixel projection.

To match the fork's X4 resolution choice, pass **all** views of the shot
to `sisu360::reframe_divisor(info.height, views)` in C++ or use the Python
equivalent below. Set the result on `Options::reframe_divisor` before opening
the source. Use the same proxy at inspection and open. A single tight view
can require full detail for the entire shot.

```python
import sisu360

views = [sisu360.View(640, 360, fov=f, interpolation="reframe") for f in (90, 110, 130)]
options = dict(lens="bare", seam="reframe")
info = sisu360.inspect(path, **options)
divisor = sisu360.reframe_divisor(info.height, views)
with sisu360.open(path, reframe_divisor=divisor, **options) as source:
    images = [source.next().render(view) for view in views]
```

For these views a 3840-pixel lens is filtered to 1920 pixels before seam
matching. Output stays 640 × 360. The default divisor is 1. Supported
divisors are powers of two through 128 with each halving leaving a multiple
of 16. Tagged BT.709 material with a known TV or PC range uses the CPU or
device area filter once per synchronized picture. On verified X4 input
with missing or different matrix and range tags, the reference path uses
the fork's FFmpeg color conversion and area reduction on the host. A CUDA
source downloads the decoded picture and uploads its normalized result before
rendering. Check the source warnings and `downloads` counter when timing it.
`Info.width` and `Info.height` retain the selected stream dimensions.
Include `Info.reframe_divisor` in cache keys and rebuild C++ consumers.
MAX always uses the original size.

The source measures overlap once per new synchronized picture. The resulting
frame keeps its correction across views, seeks and close. A fresh seek may
replay every picture since the start. The source retains up to 128 correction
snapshots, with no decoded images in that cache. `Source.seam_updates()`
in C++ or `source.seam_updates` in Python counts measurements including replay.
The CUDA overlap measurement uploads 272,640 bytes of coordinates and
downloads 408,960 bytes of samples per measurement. Correction values
travel as kernel arguments.
Each X4 view using reference cells also uploads 3,840 bytes for lens
calibration, readout matrices and angular displacements. The GPU profile
reports this upload separately. The cell corners use double precision until
the sampling coordinates and weights are ready for interpolation.
NVCC compiles the reference cell kernels separately with multiply-add
contraction disabled to preserve the same rounding steps as the fork.
These are architectural limits. Interactive seek latency remains unqualified.

The fork starts its recursive seam filter at the first picture of each shot.
To reproduce a clip beginning partway through an X4 source, set
`Options::seam_reset_pts` or the Python keyword `seam_reset_pts` to that
picture's absolute PTS in the selected stream. Use `seek_pts` to request
it. This optional boundary affects only the `reframe` seam. Earlier frames
remain readable, the source origin stays fixed and both sides use the same
motion track. A later seek replays from the boundary or a later checkpoint.
An in-between tick is invalid, even for VFR. Inspection checks the available
header and motion clocks. Decoding validates the actual frame boundary.
Omit the option for continuous history. Include `Info.seam_reset_pts` in
cache keys and rebuild clients after this C++ layout change.

Keep the default camera-relative mode for ordinary opens. For a confirmed bare X4 standard original at 30000/1001 or exactly 24 fps, request motion loading with `Options::motion = true` or `sisu360.open(path, lens="bare", motion=True)`. A matching LRV uses the original's IMU and exposure tables. The solver runs once at open. Invalid sensor ranges, incomplete coverage and mismatched clocks raise errors. A retained frame shares the immutable trajectory.

Set `View.stabilization` in C++ or pass `stabilization=` to the Python view constructor. `camera` uses camera coordinates without rolling correction. `world` levels against estimated gravity with zero yaw at the first exposed frame. `camera_heading` follows a smoothed horizontal heading. `fpv` removes high-frequency rotation using the raw gyro and retains banking. The latter three modes compensate sensor readout. They currently share the same conservative gravity and initial-heading requirements. Use `--stabilization` in the benchmark and comparison tools to select a matching mode.

For comparison with the pinned fork, choose `Options::orientation = "reframe"`
with `motion = true`. The default solver is `"native"`. Choose the seam and
interpolation separately. Include `Info.orientation` in rendered cache keys.
The experimental solver reproduces the fork's gyro bias estimate, leveling,
heading and FPV filters, including [known drift](docs/validation.md#reference-orientation).
X4 comparisons require an explicitly confirmed bare lens. Original MAX
uses the recorded attitude with one center pose across both EAC strips.

```python
import sisu360

view = sisu360.View(640, 360, yaw=90, fov=50, bits=16,
                    stabilization="world", interpolation="reframe")
with sisu360.open(path, lens="bare", motion=True, orientation="reframe",
                  seam="reframe") as source:
    image = source.next().render(view)
```

For an original MAX omit the lens and seam arguments. Neither comparison
requires an external renderer at runtime. To test against real fork output,
follow the [local comparison procedure](tests/reference/reframe360-9695556.md#compare-the-installed-wheel).

`examples/compare_fork.py` accepts an existing local trace or generates one
with `--diagnostic reframe360-diagnostic`. Use `--end-view 290 25 15 130`
to vary yaw, pitch, roll and horizontal FOV through a sequence. It checks
the projection and virtual camera for each frame before scoring the images.

`Info.imu` reports a loaded trajectory. Experimental holds remain absent from the advertised capabilities until the X4 lag, horizon, drift, lens timing and visual comparisons are independently verified. An absent rear exposure table uses the common front timing with a warning. A malformed table fails. The assumed 0.5 ms lag needs an X4 measurement. At 24/1, motion requires an explicit bare profile. Inspection advertises no new capability. An explicit profile that conflicts with the accessory flags produces a warning. A proxy with different timing remains ineligible.

Use `python examples/imu_drift.py --lens bare --frames 21 --stride 6` on a local stationary scene with distant features to estimate residual motion. Set `SISU360_ORIGINAL` and optionally `SISU360_PROXY` with `--proxy`. OpenCV and NumPy are required. The report measures rotation relative to the first render. Inspect the accepted fraction and endpoint agreement before interpreting it.

To compare the two solvers on X4, keep `--seam reframe --interpolation reframe`
fixed and repeat the same window with `--orientation native` and
`--orientation reframe`. Use the same timestamp, stride and backend.
For original MAX, set `SISU360_ORIGINAL` to the MAX file and omit
`--seam` and `--lens`. A gap in accepted tracks invalidates net rotation.

### Measuring X4 seam alignment

To reproduce the synthetic chart from a checkout, install the CPU package and run
`python examples/compare_seam.py --case all`. Add `--seam reframe` to test
the adaptive seam and `--interpolation reframe` to use the fork's cells.
Use `--yaw -90 --direction -1`
for a reversed crossing at the other seam. Set `--reference` to a local
reframe360 executable for paired ProRes HQ comparisons. This optional step
needs FFmpeg and FFprobe on PATH or in `FFMPEG` and `FFPROBE`. The driver
generates all inputs locally. It checks both lens streams, timestamps and
coverage and reports pole failures separately from similarity. See
[the fixed control](docs/validation.md#installed-fixed-blend-control) and
[the local pre-encoder test hook](tests/reference/reframe360-9695556.md).

For a direct comparison of intermediate values, use
`python examples/trace_seam.py --case all --diagnostic reframe360-diagnostic`.
This [synthetic test](tests/reference/reframe360-9695556.md#trace-the-moving-seam-chart)
compares both programs on the same lossless HEVC input. It measures the
seam decisions and pre-encoder images separately from the scene truth.

Set `SISU360_ORIGINAL` to an approved bare X4 original. With the installed
Python package and OpenCV, run `python examples/seam_alignment.py --lens bare --frames 12`.
Use `--start-pts` for an exact native timestamp. To test its matching proxy
set `SISU360_PROXY` and add `--proxy`. The default path decodes on CPU.
`--backend nvdec` downloads decoded frames for the same host diagnostic.

The tool compares the two unblended optical projections at yaw −90° and +90°.
Units are pixels at 1920 × 1080 with a rectilinear 90° horizontal field of
view. Report match count alongside displacement. Repetitive patterns, low
contrast or large shifts can leave no reliable measurement. A missing value
is JSON `null`. A gap in both lenses aborts the check.

For an offline experiment, estimate the median front-to-rear shifts on a
separate training clip. Supply `--left-shift DX DY` and/or `--right-shift DX DY`
on held-out clips. Positive directions are right and down. The relative shift
is limited to four pixels. Compare the same accepted patch locations before
and after, the total matches and the grayscale disagreement in the blend.
The adjustment only affects this diagnostic. Depth, scene motion and lens
timing can also cause disparity. See the [validation notes](docs/validation.md#front-and-rear-alignment).

### Reusable NumPy output

Use `frame.render_into(view, out)` when the caller can reuse host memory.

Use `frame.render_exposure(views)` to combine up to 64 ordered, equally weighted
`reframe` views from one decoded picture. Each view must specify the same size,
bit depth, projection and stabilization. Aim and FOV may vary. The method sums
squared display levels after clipping, develops the mean and quantizes once.
`frame.render_exposure_into(views, out)` accepts the same reusable target as
`render_into`. CUDA builds also offer `render_exposure_device` in the optional
device header.

Use `frame.render_still(views)` for the fork's fine still sampling, or
`frame.render_still_into(views, out)` with a reusable host target.
Open the X4 source with the divisor calculated from the final still
views. The renderer evaluates each exposure on a grid twice as wide
and twice as high. It averages four integer RGB48 codes before optional
BGR8 conversion. The usual dimension limits apply to the intermediate
image. On CUDA, the first implementation downloads the double-size
image for the integer reduction on the host. The still retains the
frame's decoded input and existing seam state. Open at the intended
shot boundary for a fresh single-picture seam.

### I-Log and output color

The default `color_grade="none"` preserves the recorded curve. Set
`color_grade="rec709"` on `open`, `VideoCapture` or `open_shot`, or use
the same string in C++ `Options` or `ShotOptions`. For I-Log, use the
reference seam and `interpolation="reframe"`. Reference shots already
select both. The converter reads the camera trailer's `I_Log` marker.
A BT.709 video stream tag alone cannot identify the camera curve.

The reference path normalizes the YUV matrix and range as needed, blends
the lenses, then applies the 65³ display table to each RGB sample before
shutter accumulation and still downsampling. The ungraded path has no
table allocation. A Rec.709 input is unchanged. Conversion of X3 LOG or
HLG is unsupported and fails explicitly.

Read `info.output_color`, `info.output_primaries` and
`info.output_transfer` to decide how to label output. The original
`color`, `primaries`, `transfer`, `matrix` and `range` describe the
source. `info.ilog_to_rec709` records whether conversion is active.
Ungraded I-Log leaves output primaries and transfer tags empty. Do not
apply another I-Log LUT to a converted image.

The [rendering tests](docs/validation.md#synthetic-i-log-rendering) use
generated scenes. In a separate [X6 check](docs/validation.md#native-x6-i-log-samples),
294,912 unprojected I-Log samples from three originals matched the fork
bit for bit on CPU and CUDA. The display fit differs from
[Insta360's SDR tables](docs/validation.md#i-log-display-tables-and-the-reference-look).
X5 I-Log and both cameras' optical and
motion profiles still need verification. [X5 and X6 rendering](docs/support.md)
remains disabled.

### Reference shots

Use the C++ `Shot` API from `<sisu360/shot.hpp>` or Python's
`open_shot(path, spec, backend="cpu", lens="bare")` for an X4 shot.
Pass the original path and the matching `proxy` separately to render
from an LRV. Use the original with `lens="auto"` for GoPro MAX.
The shot owns its source, including the seam state. Its output indices
run from zero through `shot.frame_count - 1` in Python or
`shot.frame_count() - 1` in C++. Render in sequence
for playback or request an index directly. Seeking may replay selected
source pictures to reconstruct the same seam corrections.

```python
import sisu360 as s

spec = s.ShotSpec()
spec.duration_frames = 24
spec.width, spec.height = 640, 360
spec.source_time_s = [s.ShotKey(0, 0.125, "linear"), s.ShotKey(23, 1.0833333333, "linear")]
spec.yaw_deg = [s.ShotKey(0, 65), s.ShotKey(23, 110)]
shot = s.open_shot(original, spec, lens="bare")
image = shot.render(0)
```

In this example the source advances 23 frames on a 24 fps recording.
By default the output inherits the source rate and uses a 180° shutter.
Time values are in seconds from video start, and key positions are in
output frames. `shot.samples(i)` lists the ordered source indices and
aims for one output. Use `shot.render_into(i, out)` to reuse an owning
NumPy buffer. The CUDA header also exposes `render_shot_device` for a
caller-owned device target. Use 1.2 s for camera-heading smoothing.
The shot path implements nearest-frame time mapping and outputs BGR.
Optical-flow interpolation, sound, grading and encoding remain separate.

For the fork's moving preview raster, pass `preview=True` to `open_shot`
or set `ShotOptions::preview` in C++. When the longer side exceeds 960
pixels, both dimensions are scaled, rounded down to even values and
clamped to at least 16 pixels. Select the input independently with the
`proxy` option. Pass `start_frame` and `end_frame` for a half-open range
on the full shot timeline. The end defaults to `spec.duration_frames`.
The first returned frame has output index zero. The shot evaluates keys
and shutter on the full timeline, then uses the selected range to choose
the lens decode resolution and start a fresh seam history.

For sequential delivery, use `s.open_shot(original, spec, backend="cuda",
lens="bare", prefetch=True)` or set `ShotOptions::prefetch = true` in
C++. This overlaps drawing with decoding the next adjacent selected
source picture. It retains up to one extra decoded picture or lens pair,
stops at the shot boundary and waits for the worker before returning.
An error decoding that picture is reported when it is needed. A backward
seek discards the lookahead and reconstructs the required seam history.
Leave the default `False` for random access or when memory is tight.
The [4K measurements](docs/validation.md#one-picture-shot-prefetch) cover
one CUDA export. Check the actual workload before opting in on CPU.

CUDA shots can retain [up to 64 MiB of projection scratch](docs/validation.md#reusing-cuda-storage-for-single-view-shots)
per open shot. Larger requests use temporary storage. Account for
this separately from decoder surfaces and the caller's output buffers.

For CUDA projection with a software decoder, pass `software_decode=True`
to `open_shot(..., backend="cuda")` or set `ShotOptions::software_decode`.
FFmpeg decodes both tracks on the host. Sisu360 uploads the selected
pictures before stitching and projection. An untagged X4 shot runs the
reference color filters on the host before upload. Direct uploads accept
planar 8-bit 4:2:0, NV12 and P010. Other software output formats fail
explicitly. This setting is optional and specific to shots. The default
CUDA route uses NVDEC.

The in-place render calls return `None` and complete before the next statement. Supply
a writable, owning, C-contiguous array of shape `(height, width, 3)` with
native `numpy.uint8` or `numpy.uint16` matching the view. Slices and
array-like objects are rejected to avoid accidental copies and aliases.
The caller must have exclusive access to this array and any aliases for
the duration of the write. Discard its contents if projection fails.
The method holds the GIL to prevent another Python thread from forcing
a resize during the write. Regular `render` and `render_views` still
release the GIL and produce fresh, independent images.

```python
view = s.View(1920, 1080)
out = np.empty((1080, 1920, 3), dtype=np.uint8)
while (frame := src.next()) is not None:
    frame.render_into(view, out)
    consume_now(out)  # The next iteration overwrites the same array.
```

A deferred reader needs a separate buffer for each in-flight image.
Use `examples/bench.py --reuse-output` to retain one array for each view
on the first successful frame and reuse those same arrays for subsequent
frames and cold seeks. Include the usual warmup when measuring reuse.
This mode works with CPU and CUDA. Add `--backend cuda --gpu-profile` for
a separate instrumented diagnostic run.

See the [real X4 measurements](docs/validation.md#overlapping-decoder-work-and-reusing-output).

### Measuring projection alone

Use `examples/bench.py` with `--retain-first --pattern moving --reuse-output`
to vary the view over one retained picture. The initial seek runs once
before warmup even with `--warmup 0`. It counts towards `warmup_decoded`
and `demux_bytes.warmup`. Timed requests must read no new input and decode
no additional pictures. The rate measures view sets delivered to the host
per second on that picture. Omit `--retain-first` to measure playback.
Use separate invocations for stride or random-seek comparisons.

To exercise zoom, add `--projection fisheye --fov-sweep 70 110` and compare
against the same command with a fixed 90° horizontal FOV. The sweep starts
at 70° on request zero, reaches 110° at request 30 and repeats every 60
requests, including warmup. Moving yaw is independent. A random-seek pass
restarts at request zero and replay uses the same angles. The JSON report
includes the start angle and the sweep parameters. The fixed four-view
`--analysis` preset does not allow a sweep.

### Input bytes

Use `source.demux_bytes()` in C++ or `source.demux_bytes` in Python to read
FFmpeg's cumulative AVIO byte count. Both lens readers contribute, including
rereads, buffering and the original used to validate a proxy. Reading a
retained frame for another view adds no input bytes. Separate camera
metadata readers, GPU transfers and OS caching are outside this metric.

In `examples/bench.py --json`, each pass reports `demux_bytes.open`,
`warmup`, `timed` and their sum `total`. Reopened seeks sum all opens in
the first field. Older wheels report `null` for the group.

### Background load during benchmarks

Install `python -m pip install psutil` in the benchmark environment and add
`--host-load` to `examples/bench.py` or `examples/video_bench.py`. For NVIDIA
utilization also install `python -m pip install nvidia-ml-py`. Both packages
are optional. The tools sample at the beginning, about once per second and
at the end. Use the same monitoring settings on both sides of a comparison.

The `host_load` block covers the full diagnostic including setup, warmup
and any seek passes. For video it ends after verification, before reference
comparison. It contains aggregate counters only.

For `bench.py`, use `host_load.passes` to check the load during each
measurement. It reports either `sequential` or `retained_frame` and any
`ordered_seeks`, `cold_seeks` and `retained_seeks`. Each pass starts after
warmup and any one-time open. Cold seeks include reopening each source.
Pass durations include bookkeeping and any signature checks between requests.
Boundary samples contribute to the full report and sit outside individual
request timers. Compare the same pass across runs. Background load can vary
between a short playback test and a longer series of seeks.

- `process_cpu_s` counts CPU seconds across the Python process and its native
  threads. `system_cpu_pct` is the busy fraction across all logical CPUs.
  `outside_process_cpu_pct` subtracts the process CPU time from system busy
  time. Its peak is the highest sampled interval. Other processes include
  encoder and verification children. Intervals under 250 ms have no CPU
  percentage. Different counter resolutions make the subtraction approximate.
- `min_available_bytes`, disk read and write byte deltas and the sampled
  `gpu0_peak_pct` (NVML device 0) describe the entire system visible to the
  process. Missing counters are `null`. Guest counters can omit host activity.
  Compare these values across runs and repeat noisy pairs on a quiet machine.
  Keep the original measured latency even when other work is present.
- [`gpu0_decoder` and `gpu0_encoder`](docs/validation.md#video-engine-utilization)
  summarize NVML video engine utilization inside the measured interval.
  They include the driver's sample period. Short runs and unsupported
  counters can return `null`.

### Random access

Add `--json --seek-seed 43 --seeks 30 --compare-seeks` to a benchmark run.
The benchmark reopens the input for every request and then repeats the same
requests on one source. It checks every selected PTS and every view's bytes
outside the timers. The JSON `seeks.total` includes each open.
`seeks.retained.total` measures selection and delivery.
`seeks.retained.including_open_mean_ms` also spreads the single open across
all requests. See [measurements and limitations](docs/validation.md#reopened-and-retained-random-seeks).

For [ordered analysis samples](docs/validation.md#ordered-analysis-requests), use
`--analysis --width 640 --warmup 3 --frames 30 --compare-stride 5 --json`.
This renders one set per five source instants and times the intervening decodes.
`ordered_seeks` replays the observed absolute PTS on one newly opened source,
verifying all images and timestamps. Subtract `warmup_decoded` from `decoded`
in each pass for the timed decode count. In this mode `fps` measures sampled
view sets per second.

### Measuring CUDA work

Pass `--backend cuda --gpu-profile --json` to `examples/bench.py` for [kernel and output event measurements](docs/validation.md#cuda-event-diagnostics), transferred bytes and projector workspace. Pool peaks include warmup and other users of that pool. NVDEC allocations are outside this measurement. Omit profiling for throughput comparisons.

Use Nsight Systems for [CUDA timelines and transfer checks](docs/validation.md#repeatable-transfer-and-fallback-checks). Its distribution includes the [Nsight Systems agent skill](https://docs.nvidia.com/nsight-systems/InstallationGuide/#installing-the-ai-skill) for collecting and inspecting local reports. For kernel-level counters use Nsight Compute on a selected launch. The NVIDIA driver must allow [GPU performance counter access](https://developer.nvidia.com/ERR_NVGPUCTRPERM) for the account running the capture. Keep profiler reports and private inputs local. Retest speed without kernel replay and verify pixels against the same reference.

## Reference checks

For short, locally matched clips set `SISU360_ORIGINAL` and `SISU360_REFERENCE`, and optionally `SISU360_PROXY`. Run `python examples/compare.py --lens bare --start-pts 0 --frames 12` only for confirmed bare lenses with this timing and frame count. Use `--proxy` for the same verified companion used by the reference. The utility checks dimensions, relative timestamps and frame count, then reports channel and spatial errors. Both comparison tools reject FFprobe error diagnostics even if the decoder conceals the damage and returns every timestamp. Keep the FFmpeg tools on PATH for these independent checks. Set per-frame angles with `--moving` as described in `--help`. Encoded references include codec and color conversion effects. Keep reports local. The [comparison protocol](docs/superpowers/plans/2026-12-31-sisu360.md#paired-comparison-with-reframe360) also requires independent quality and matched end-to-end speed tests.

## License and attribution

Sisu360 is distributed under the [MIT License](LICENSE). Parts of its camera processing are based on [joshp123's work on reframe360](https://github.com/joshp123/reframe360) (© 2026 joshp123, MIT). See [third-party notices and source revisions](THIRD_PARTY_NOTICES.md).

No camera media, third-party binaries, FFmpeg or NVIDIA SDK are bundled. Review the [FFmpeg licensing guidance](https://ffmpeg.org/legal.html) and the actual build configuration before distributing any package.

### Video-only throughput

Set `SISU360_ORIGINAL` to an approved original. Run `python examples/video_bench.py --lens bare --rate 30000/1001 --frames 120 --start-pts 0 --step 0.25` for the [X4 test trajectory](docs/validation.md#encoded-original-diagnostic) using CPU and libx264. With the pinned Windows SDK add `--encoder libopenh264`. To test hardware add `--backend cuda --encoder h264_nvenc`. Add `--reuse-output` for [buffer reuse](#reusable-numpy-output) after each complete encoder write. For stitched media use `--layout equirect` instead of a lens profile. The FFmpeg executable needs the requested H.264 encoder. Both FFmpeg and ffprobe must be on PATH. The tool measures video through a temporary MP4 including a full frame count and PTS check. It requires a constant cadence and assumes BT.709 without grading. It excludes audio and application delivery.

OpenH264 targets 0.35 bits per pixel per frame with frame skipping disabled. The libx264 default uses CRF 18 and the fast preset with the same nominal rate ceiling. These settings have different rate control. Use identical encoders and settings for renderer comparisons. See the [separate CPU encoding test](docs/validation.md#cpu-encoding-at-similar-file-sizes) for an example of matching output sizes.

Use `--prefetch` to let a single reader decode at most one future frame while the caller renders the current frame and writes it to FFmpeg. The reader joins before the source closes, including on failure. With this flag the JSON field `decode_wait` measures the time the caller waits, including the first seek and scheduling. It cannot be used as total decoder time. Keep `--reuse-output` independent. No frame is dropped to meet a deadline.

For a matched video-only H.264 reference set `SISU360_REFERENCE` and add `--compare`. The two videos must use the same source, timing, trajectory and settings. The decoded BGR8 differences are calculated after timing. Set `SISU360_TEST_NVENC=1` to run `python -m pytest -q tests/test_video_bench.py` with hardware encoding when available.

### Rehearse a wheel update offline

Follow the [migration and rollback guide](docs/migration.md) before changing any installed application.

Use the target Python interpreter, its standard venv and ensurepip modules, the matching FFmpeg shared libraries, and trusted local Sisu360 and NumPy wheels for the same OS, interpreter and architecture. On Debian install python3-venv. On Windows set `FFMPEG_ROOT` to the SDK root. Set `CANDIDATE_WHEEL`, `PREVIOUS_WHEEL` and `NUMPY_WHEEL` to the full names of the local wheel files.

Windows PowerShell

```powershell
python tests/check_wheel.py "$env:CANDIDATE_WHEEL" --previous "$env:PREVIOUS_WHEEL" --numpy "$env:NUMPY_WHEEL"
```

Linux

```sh
python3 tests/check_wheel.py "$CANDIDATE_WHEEL" --previous "$PREVIOUS_WHEEL" --numpy "$NUMPY_WHEEL"
```

The script uses a disposable virtual environment. It disables index access and automatic dependency installation. Each step runs a new interpreter with isolated imports and a PATH restricted to the virtual environment. It checks dependency consistency, absence of optional consumers and OpenCV, Python and native version agreement, installed wrapper and extension bytes, and the synthetic CPU sphere. It verifies removal before a clean candidate installation. A candidate failure still triggers a rollback attempt and returns a failing result. The caller's Python environment remains untouched.

Omit `--previous` for a clean installation and removal check only. Supply two different builds of the same version to rehearse replacement. A version upgrade needs a strictly newer X.Y.Z wheel. Use the same synthetic CPU contract for both versions. Existing project history currently uses 0.1.0, so a direct comparison between two local commits exercises replacement only.

For a CUDA candidate on a compatible GPU, first run `ctest --preset cuda-release` with GPU tests enabled. Append `--cuda-fixture build/cuda-release/synthetic-360.mp4` to either command. On each candidate installation the probe compares NVDEC with a host download against device-resident CUDA projection. It checks backend selection, presentation timestamps, BGR8 pixels and decoded-frame download counts. The previous wheel only needs to pass the CPU contract. A failed replacement still triggers rollback and returns a failing status.

This manual check cannot certify hardware independence of a CUDA build, camera quality, an external application's project compatibility, redistribution rights, or a release. Record platform, dependency and wheel hashes separately. Do not treat synthetic version numbers as published versions.
