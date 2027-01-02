# CUDA OpenCV development builds

Build the optional CUDA OpenCV consumer SDK in its own prefix and Python
environment on each platform. Use the same FFmpeg 9.1 SDK as the
Sisu360 CUDA wheel. Install NumPy and pytest into the chosen Python
environment. The normal host checks use the regular OpenCV wheel in a
separate environment.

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
Python bindings. [Task 11](superpowers/plans/2026-12-31-sisu360.md#task-11--sisucutai--sample-preview-export-and-rollback)
qualifies NVENC export separately. The [validation log](validation.md#cuda-opencv-capture)
records the interop and transfer checks.
