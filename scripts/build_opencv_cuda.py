"""Build the optional OpenCV CUDA image-processing and Python SDK."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opencv", type=Path, required=True, help="OpenCV 5.1.0 source directory")
    parser.add_argument("--contrib", type=Path, required=True, help="matching opencv_contrib source directory")
    parser.add_argument("--toolkit", type=Path, required=True, help="CUDA Toolkit including NPP")
    parser.add_argument("--arch", required=True, help="CMake CUDA architecture, such as 86")
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--nvenc-library", type=Path,
                        help="build cudacodec for raw NVENC output using this import or driver library")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()

    contrib = args.contrib.resolve() / "modules"
    toolkit = args.toolkit.resolve()
    nvcc = toolkit / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
    if not (args.opencv / "CMakeLists.txt").is_file() or not (contrib / "cudaimgproc").is_dir():
        parser.error("provide OpenCV and matching opencv_contrib source trees")
    if not nvcc.is_file() or not (toolkit / "include" / "npp.h").is_file():
        parser.error("provide a CUDA Toolkit with NVCC and matching NPP headers and libraries")
    if args.jobs < 1:
        parser.error("jobs must be positive")
    modules = "core,imgproc,cudev,cudaarithm,cudaimgproc,python3"
    codec_flags = ["-DWITH_NVCUVENC=OFF"]
    if args.nvenc_library is not None:
        library = args.nvenc_library.resolve()
        if not library.is_file() or not (toolkit / "include" / "nvEncodeAPI.h").is_file():
            parser.error("NVENC needs its link library and nvEncodeAPI.h inside the toolkit include directory")
        codec_modules = ("imgcodecs", "videoio", "cudawarping", "cudacodec")
        modules += "," + ",".join(codec_modules)
        key = "CUDA_nvencodeapi_LIBRARY" if os.name == "nt" else "CUDA_nvidia-encode_LIBRARY"
        codec_flags = ["-DWITH_NVCUVENC=ON", f"-D{key}:FILEPATH={library}",
                       *(f"-DBUILD_opencv_{module}=ON" for module in codec_modules)]

    import numpy as np

    env = dict(os.environ, CUDACXX=str(nvcc), CUDAToolkit_ROOT=str(toolkit), CUDA_PATH=str(toolkit))
    env["PATH"] = str(nvcc.parent) + os.pathsep + os.environ.get("PATH", "")
    build = str(args.build.resolve())
    subprocess.run([
        "cmake", "-S", str(args.opencv.resolve()), "-B", build, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_INSTALL_PREFIX={args.prefix.resolve()}",
        f"-DOPENCV_EXTRA_MODULES_PATH={contrib}",
        f"-DBUILD_LIST={modules}", "-DBUILD_opencv_python3=ON",
        f"-DPYTHON3_EXECUTABLE={sys.executable}", f"-DPYTHON3_NUMPY_INCLUDE_DIRS={np.get_include()}",
        "-DOPENCV_PYTHON3_INSTALL_PATH=python", "-DENABLE_CUDA_FIRST_CLASS_LANGUAGE=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={args.arch}", "-DWITH_CUDA=ON", f"-DCUDAToolkit_ROOT={toolkit}",
        "-DWITH_CUBLAS=OFF", "-DWITH_CUFFT=OFF", "-DWITH_CUDNN=OFF", "-DWITH_CUDNNJIT=OFF",
        "-DWITH_NVCUVID=OFF", *codec_flags, "-DWITH_IPP=OFF", "-DWITH_ITT=OFF",
        "-DWITH_MSMF=OFF", "-DWITH_DSHOW=OFF", "-DWITH_V4L=OFF", "-DWITH_1394=OFF",
        "-DWITH_OPENCL=OFF", "-DWITH_FFMPEG=OFF", "-DWITH_GSTREAMER=OFF", "-DBUILD_TESTS=OFF",
        "-DBUILD_opencv_gapi=OFF",
        "-DBUILD_PERF_TESTS=OFF", "-DBUILD_EXAMPLES=OFF", "-DBUILD_opencv_apps=OFF", "-DBUILD_JAVA=OFF",
        "-DCPU_DISPATCH=",
    ], check=True, env=env)
    if args.nvenc_library is not None:
        config = Path(build, "cvconfig.h").read_text(encoding="utf-8")
        enabled = Path(build, "opencv2", "opencv_modules.hpp").read_text(encoding="utf-8")
        if "#define HAVE_NVCUVENC\n" not in config or "#define HAVE_OPENCV_CUDACODEC\n" not in enabled:
            parser.error("OpenCV did not detect NVENC. Check the header, library and CMake configuration.")
    bindings = Path(build, "modules", "python_bindings_generator")
    header = bindings / "pyopencv_generated_include.h"
    config = bindings / "gen_python_config.json"
    # OpenCV 5.1's Python generator does not track the generated module list.
    # Reconfigure safely when switching the codec module on or off.
    if header.is_file() and config.stat().st_mtime_ns > header.stat().st_mtime_ns:
        header.unlink()
    subprocess.run(["cmake", "--build", build, "--parallel", str(args.jobs)], check=True, env=env)
    subprocess.run(["cmake", "--install", build], check=True, env=env)


if __name__ == "__main__":
    main()
