# First feasibility run · 2026-12-31

The narrow question was whether a standalone library could open a native recording, expose a real presentation instant, and return two independently aimed OpenCV images without a second decode or intermediate movie. **Yes for the tested X4 pair.** Real-time 1080p30 original playback is still open.

## Reproduction

Use the [README commands](../README.md) with one bare-lens X4 standard recording at 30000/1001 fps. Use the same input for each row and vary `--backend`, `--views`, `--width` and `--proxy` in `examples/bench.py`. The test seeks to zero, warms up one frame and measures the next 30, serially. No file paths or original frames are distributed. See the [plan](superpowers/plans/2026-12-31-sisu360.md) for a longer protocol.

Windows x64, i7-13850HX (28 logical CPUs), RTX A1000 Laptop 6 GiB, driver 621.47, MSVC 19.44 Release, CMake 4.3.3, FFmpeg 8.1 shared, Python 3.13.14, pybind11 3.1.0, NumPy 2.6.0 and CPU OpenCV 5.1.0. Sisu360 0.1.0 development build. No SisuCutAI installed in the Python environment. C++ tested through a separately configured executable linked to the installation. OpenCV tested through Python. C++ OpenCV SDK unavailable.

Original HEVC uses two 3840 × 3840 tracks. The 1664 × 832 LRV packs both lenses into one track. In both paths the first frame was PTS 0 at time base 1/30000. Returning 0° and 90° views at 640 × 360 advanced the returned-frame counter by zero after the first two or one track frames respectively. The same side view was byte identical after closing the source. Seek, next, EOF and reuse after EOF were exercised. An original MAX file also produced two distinct images at PTS 0 (1/90000). That does not validate MAX orientation or seams.

## Timing

Milliseconds. NVDEC includes full input download. Render includes allocation and host delivery. The seek column excludes opening and starts at zero. These short runs include scheduling noise and use no cache flush. Each original run returned 62 track frames including warm-up, each proxy run 31.

| Input | Decode | Output | Views | Open | Seek | Decode p50/p95 | Render p50/p95 | Total p50/p95 | fps |
|---|---|---|---:|---:|---:|---|---|---|---:|
| Original | CPU | 1080p | 1 | 7.9 | 380.6 | 87.1/255.8 | 29.8/157.3 | 133.0/415.7 | 6.23 |
| Original | CPU | 1080p | 2 | 6.8 | 400.5 | 72.5/178.0 | 63.1/376.9 | 137.9/510.9 | 4.56 |
| Original | NVDEC | 1080p | 1 | 113.3 | 113.6 | 31.5/38.0 | 27.3/30.1 | 57.0/66.1 | 17.41 |
| Original | NVDEC | 1080p | 2 | 109.4 | 127.1 | 32.6/42.0 | 59.0/188.3 | 89.7/227.5 | 9.42 |
| Proxy | CPU | 360p | 1 | 33.4 | 29.6 | 0.07/0.15 | 2.94/3.20 | 3.08/3.62 | 282.26 |
| Proxy | NVDEC | 360p | 1 | 142.3 | 29.7 | 1.36/1.68 | 2.98/3.25 | 4.32/4.80 | 231.47 |

NVDEC improves original throughput. The benchmark cannot separate decoder execution from transfer, or prove that a fused CUDA path will meet 33.3 ms. CPU proxy preview merits its own measurements before selecting an automatic backend. No memory, PCIe or GPU timeline profile yet.

## Reference check

SisuCutAI `camera.x4_clip` with reframe360 0.6.8, camera-relative rectilinear 90° horizontal FOV, all angles 0°, 640 × 360, 0 to 0.4 seconds, Rec.709, NVDEC + H.264 NVENC. One invocation took 1.33 s on original and 3.14 s on proxy including export and verification. These measure different work from the in-process benchmark. Compare the first decoded reference image with the first Sisu360 BGR8 image. Mean absolute channel difference was 2.54/255 on original and 1.81/255 on LRV. Flattened channel correlation was 0.9897 and 0.9951. Reduced images showed the same forward view. Compression, resampling, color and geometry all contribute. This single scene cannot establish seam accuracy, timing throughout the recording, horizon stability or general model compatibility.
