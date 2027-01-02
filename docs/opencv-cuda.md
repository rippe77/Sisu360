# CUDA OpenCV development builds

Build the optional CUDA OpenCV consumer SDK in its own prefix and Python
environment on each platform. Use the same FFmpeg 9.1 SDK as the
Sisu360 CUDA wheel. Install NumPy and pytest into the chosen Python
environment. The normal host checks use the regular OpenCV wheel in a
separate environment.

Use `VideoCapture.read_cuda()` for a moving camera that chooses its view
per picture. Use `sisu360.render_shot_cuda(shot, index, out=target)`
for a planned shot with exact source and shutter selection. Both paths
accept reusable OpenCV targets on the decoding device. Use an ordinary
CUDA stream and keep caller-owned targets exclusive during rendering.

## Sources and toolkit

Use the following archives. Verify the SHA-256 digest before extraction.
Build from the two OpenCV source trees. For a minimal CUDA Toolkit,
extract the matching NPP archive and combine its `include`, `lib` and
runtime library directories with the toolkit in a dedicated local prefix.

| Source | SHA-256 |
|---|---|
| [OpenCV 5.1.0](https://github.com/opencv/opencv/archive/refs/tags/5.1.0.tar.gz) | `638c1dae7e37e45afea21aa217dc667ad7cf57acc66cdf652c074f1e0e5ad6d2` |
| [opencv_contrib 5.1.0](https://github.com/opencv/opencv_contrib/archive/refs/tags/5.1.0.tar.gz) | `6aee68285f0e7b7bf77d3656bc6568820c6f15704860fc0922def357d40ebeff` |
| [NPP 12.3.3.100 for CUDA 12.8.1 on Windows](https://developer.download.nvidia.com/compute/cuda/redist/libnpp/windows-x86_64/libnpp-windows-x86_64-12.3.3.100-archive.zip) | `03496f131bf2b6685b476e5765f609a43917e0521fe08a3d8604da2ad4d2a390` |
| [NPP 13.0.3.3 for CUDA 13.1.1 on Linux](https://developer.download.nvidia.com/compute/cuda/redist/libnpp/linux-x86_64/libnpp-linux-x86_64-13.0.3.3-archive.tar.xz) | `9c8471e8c12071ca46966301bfff7bf913d8a9c43b33c38384e477fb5f927989` |

The verified configurations use MSVC 19.44 with NVCC 12.8.93 on Windows
and GCC 14.2 with NVCC 13.1.115 on Debian 13 under WSL2. Both used Python
3.13 and an RTX A1000 Laptop GPU on driver 621.47. The commands below use
compute capability 8.6 for this GPU. Set `--arch` for the device being
qualified. Choose paths for the extracted sources and toolkit before
running the commands.

## Build and smoke test

On Windows, run from an x64 Developer PowerShell with the test Python
environment active and the FFmpeg SDK on `PATH`.

```powershell
python scripts/build_opencv_cuda.py --opencv $cvSource --contrib $cvContrib --toolkit $cudaSdk --arch 86 --build build/ocw --prefix build/opencv-cuda/windows
$env:CUDA_PATH = $cudaSdk
$env:PYTHONPATH = (Resolve-Path build/opencv-cuda/windows/python).Path
$env:SISU360_TEST_CUDA = '1'
$env:SISU360_TEST_CUDA_OPENCV = '1'
python -m pytest -q tests/test_capture_gpu.py
```

On Linux, activate the test Python environment and allow the isolated test
environment to access the NVIDIA device. Source the FFmpeg SDK environment
first. Add the driver directory to the runtime library path when using
WSL2.

```sh
python scripts/build_opencv_cuda.py --opencv "$cv_source" --contrib "$cv_contrib" \
  --toolkit "$cuda_sdk" --arch 86 --build build/ocl --prefix build/opencv-cuda/linux
export PYTHONPATH="$PWD/build/opencv-cuda/linux/python"
export LD_LIBRARY_PATH="$PWD/build/opencv-cuda/linux/lib:$cuda_sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
SISU360_TEST_CUDA=1 SISU360_TEST_CUDA_OPENCV=1 python -m pytest -q tests/test_capture_gpu.py
```

Install the CUDA-enabled Sisu360 wheel into this environment before
running the tests. The build recipe selects CUDA image processing and
Python bindings. The [validation log](validation.md#cuda-opencv-capture)
records the interop and transfer checks.

Use the standard OpenCV 5.1 Python wheel in a separate environment for
the full CPU suite. The small CUDA build used for interop and NVENC
omits tracking functions such as `goodFeaturesToTrack` and
`calcOpticalFlowPyrLK` that the IMU drift diagnostic uses. Keep the
CUDA build's Python directory off that environment's `PYTHONPATH`.

## Optional NVENC video-only check

Use the NVIDIA `nvEncodeAPI.h` interface from the
[FFmpeg nv-codec-headers n13.1.15.0 archive](https://github.com/FFmpeg/nv-codec-headers/archive/refs/tags/n13.1.15.0.tar.gz).
Its SHA-256 digest is
`2255bc74d038b95aa4be30f5f66322c2176acbdb90ada1851db6993536fbeaf7`.
The interface corresponds to Video Codec SDK 13.1 and needs a compatible
NVIDIA driver and NVENC device. Copy `include/ffnvcodec/nvEncodeAPI.h`
from the extracted archive into the dedicated toolkit's `include`
directory. [NVIDIA SDK requirements](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/read-me/index.html)

On Windows, use the Video Codec SDK x64 `nvencodeapi.lib` import library,
or generate an import library in the build directory with the following
module definition and `lib.exe` from MSVC Build Tools. The runtime DLL
comes from the NVIDIA driver.

```text
LIBRARY nvEncodeAPI64.dll
EXPORTS
    NvEncodeAPIGetMaxSupportedVersion
    NvEncodeAPICreateInstance
```

```powershell
lib.exe /nologo /machine:x64 /def:build/nvencodeapi.def /out:build/nvencodeapi.lib
python scripts/build_opencv_cuda.py --opencv $cvSource --contrib $cvContrib --toolkit $cudaSdk --arch 86 --build build/ocw --prefix build/opencv-cuda/windows-nvenc --nvenc-library build/nvencodeapi.lib
$env:CUDA_PATH = $cudaSdk
$env:PYTHONPATH = (Resolve-Path build/opencv-cuda/windows-nvenc/python).Path
$env:SISU360_TEST_NVENC = '1'
python -m pytest -q tests/test_capture_nvenc.py
```

On Linux, point `--nvenc-library` to the installed `libnvidia-encode.so`.
Under WSL2, the NVIDIA driver exposes it in `/usr/lib/wsl/lib`. Keep the
same CUDA toolkit and Python as the image processing build.

```sh
python scripts/build_opencv_cuda.py --opencv "$cv_source" --contrib "$cv_contrib" \
  --toolkit "$cuda_sdk" --arch 86 --build build/ocl --prefix build/opencv-cuda/linux-nvenc \
  --nvenc-library "$nvenc_library"
export PYTHONPATH="$PWD/build/opencv-cuda/linux-nvenc/python"
export LD_LIBRARY_PATH="$PWD/build/opencv-cuda/linux-nvenc/lib:$cuda_sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
SISU360_TEST_NVENC=1 python -m pytest -q tests/test_capture_nvenc.py
```

Keep the FFmpeg 9.1 binaries on `PATH` for the synthetic input and the
independent encoded-stream checks. This OpenCV build writes a raw H.264
stream. The verified writer uses `ENC_TUNING_INFO_LOW_LATENCY` because
the raw sink cannot handle encoder frame reordering. Keep the same
`GpuMat` target type and dimensions on each write. Use the independent
packet durations for cadence checks on elementary streams.

### Fractional-rate export check

The second NVENC test encodes a known limited-range BT.709 NV12 chart,
then exercises packet timing and final muxing through the FFmpeg test
tools. It verifies all ten 30000/1001 fps pictures, the BT.709 tags and
16,016 lossless samples of synthetic audio. See the [validation
log](validation.md#fractional-rate-nvenc-muxing) for the controls.

To repeat the same check using the native C++ FFmpeg muxer test, build
the explicit `native_mux` target from a CMake build with testing enabled.
Set `SISU360_TEST_NATIVE_MUX` to the built executable's path
(`native_mux.exe` on Windows), alongside `SISU360_TEST_NVENC=1`, and
rerun `python -m pytest -q tests/test_capture_nvenc.py`. The test uses
low-latency H.264 and lossless 48 kHz audio as independent controls for
the rational clock and color metadata. In addition to the ten-picture
control, it tests seven and eight pictures at 30000/1001 fps and seven
at 24 fps. Video keeps its exact packet cadence and the audio span
ends at the nearest sample boundary.

### In-memory native export proof

Configure a separate Ninja build with CUDA and the optional test
target. Point `OpenCV_DIR` at the CMake package of the NVENC-enabled
OpenCV build above. Build from the MSVC developer shell or the Linux
GCC and NVCC environment with its FFmpeg SDK on the library path.

```sh
cmake -S . -B build/native-export -G Ninja -DCMAKE_BUILD_TYPE=Release -DSISU360_CUDA=ON -DSISU360_OPENCV_NVENC_TEST=ON -DOpenCV_DIR="<CUDA OpenCV CMake directory>"
cmake --build build/native-export --target native_gpu_export
python tests/check_native_gpu_export.py
```

Set `SISU360_NATIVE_GPU_EXPORT` to the built executable's path
(`native_gpu_export.exe` on Windows). Set `SISU360_ORIGINAL` to an
approved bare X4 original at 30000/1001 fps with 48 kHz audio starting
at zero. The test extracts the matching PCM and verifies the MP4.
The test executable renders to a GpuMat and hands the encoded packets
from OpenCV's callback to libavformat through an in-memory reader.
The reader requests more pictures as it needs packets and drains each
callback batch before encoding more. The probe window in libavformat
has its own limits. The test still receives its audio as PCM input.
The proof uses seven- and ten-picture windows with a 180° shutter at 1080p.
It also runs a 21-picture timeline through one writer. Seven flat test
frames precede and follow the seven X4 frames. The check interrupts the
middle clip, verifies cleanup, then compares the full sequential and
prefetched H.264 payloads, packet information and decoded audio. It
requires enough host memory to decode 21 BGR images at once
(about 131 MB) and reads the camera original without modifying it.

The pinned OpenCV mux wrapper takes an integer frame rate. Establish
timestamps on the exact rational clock and assign verified color metadata
in the consumer's writer. Verify the encoder's conversion when giving it
BGR frames. The synthetic SD and HD color checks found different matrices
on the same GPU. [Task 11](superpowers/plans/2026-12-31-sisu360.md#task-11--sisucutai--sample-preview-export-and-rollback)
tracks in-process muxing, the production GPU color conversion and original
audio mapping. [OpenCV 5.1.0 writer source](https://github.com/opencv/opencv_contrib/blob/5.1.0/modules/cudacodec/src/video_writer.cpp)
