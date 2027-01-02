# Unprojected I-Log sample check

This diagnostic can exercise real color data without choosing a lens
profile. Start with a separate, clean archive of fork `9695556` and
[the pinned Blood toolchain](reframe360-9695556.md). Replace **only in that archive**
`src/main.blood` with [the test entry point](grade_samples_main.blood).
Run `blood --frozen check` and
`blood --frozen build --lto thin -o <local-executable>`.
The diagnostic calls the original `to_rgb` and `Grade.i_log().apply`.
It writes three IEEE binary32 results per sample in RGB order.

In the Sisu360 checkout, use a test build with `BUILD_TESTING=ON`.
Run `cmake --build <build-directory> --target grade_probe`. Set
`SISU360_GRADE_PROBE` and `SISU360_ILOG_FORK` to the two executables.
Use an installed Python package, NumPy, FFmpeg and ffprobe 9.1.
Set `SISU360_ILOG_SAMPLE` to a permitted X5 or X6 original with two
matching BT.709 HEVC streams and an `I_Log` trailer. Then run

```console
python examples/check_ilog_samples.py --work build
python examples/check_ilog_samples.py --work build --cuda
```

The second command requires a CUDA-enabled probe and an FFmpeg CLI
with CUDA and NVDEC. It adds hardware decoding and the device grade.
The first command requires neither. Each reads pictures 0, halfway
to the last selected picture and that last picture (at most index 120)
from each track. A regular 128 × 128 grid includes the edges.
Each site supplies an actual luma code and the corresponding 4:2:0
chroma pair. Check the original planar codes against NVDEC when
requested. Compare the library's range conversion with FFmpeg P010,
then compare every transformed RGB component bit for bit with the
fork. Keep the temporary directory private. No lens projection,
stitching, IMU, proxy, encoded video or official camera LUT is
tested by this diagnostic.

For a check on a second platform add `--write-control <new-directory>`
to a successful first run. This explicitly retains the two sets of
packed YUV samples and the fork's RGB floats. Keep all three files
private. Use the same original, a local probe and
`--read-control <directory>` on the second platform. It can omit
`SISU360_ILOG_FORK`. Both newly decoded sample sets must match the
retained inputs before the saved grades can be used. The C++ comparator
still checks every output. A normal run retains no samples.
