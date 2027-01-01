#!/usr/bin/env bash
# Prepare an isolated Linux x86_64 SDK. Source the generated env.sh in each new shell.
set -euo pipefail
root=${1:-"$(dirname "$0")/../build/sdk"}
mkdir -p "$root"
root=$(cd "$root" && pwd)
cd "$root"
ff=ffmpeg-n9.1-70-g8012bd6348-linux64-gpl-shared-9.1
release=https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-12-31-12-43
fetch() {
    local url=$1 file=$2 digest=$3
    if [[ ! -f $file ]]; then
        curl --fail --location --retry 3 "$url" --output "$file"
    fi
    printf '%s  %s\n' "$digest" "$file" | sha256sum --check
}
fetch "$release/$ff.tar.xz" "$ff.tar.xz" 39f675e619780e5a4301801c3b4144419ef030c73b5d9302c55e63db1d197217
fetch https://github.com/opencv/opencv/archive/refs/tags/5.1.0.tar.gz opencv-5.1.0.tar.gz 638c1dae7e37e45afea21aa217dc667ad7cf57acc66cdf652c074f1e0e5ad6d2
tar xf "$ff.tar.xz"
cv="$root/opencv-5.1.0-install"
if [[ ! -f "$cv/lib/cmake/opencv5/OpenCVConfig.cmake" ]]; then
    tar xf opencv-5.1.0.tar.gz
    cmake -S opencv-5.1.0 -B opencv-5.1.0-build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$cv" \
        -DBUILD_LIST=core,imgproc -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF \
        -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF \
        -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_OPENCL=OFF -DWITH_FFMPEG=OFF \
        -DWITH_GSTREAMER=OFF -DWITH_ADE=OFF -DCPU_DISPATCH=
    cmake --build opencv-5.1.0-build --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
    cmake --install opencv-5.1.0-build
fi
test -x "$root/$ff/bin/ffmpeg"
test -f "$cv/lib/cmake/opencv5/OpenCVConfig.cmake"
{
    printf 'export FFMPEG_ROOT=%q\n' "$root/$ff"
    printf 'export OpenCV_DIR=%q\n' "$cv/lib/cmake/opencv5"
    printf 'export PATH=%q:"$PATH"\n' "$root/$ff/bin"
    printf 'export LD_LIBRARY_PATH=%q"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n' "$root/$ff/lib:$cv/lib"
} > env.sh
