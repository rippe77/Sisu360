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

## Compare with an independent display table

Use a locally obtained, red-fastest 65³ SDR `.cube` in the unit RGB
domain. Set `SISU360_ILOG_LUT` to that file and `SISU360_GRADE_PROBE`
to the test executable built above. Compare each camera only to its
own table. No table is distributed with Sisu360.

```console
python examples/compare_ilog_lut.py --verify-ffmpeg
python examples/compare_ilog_lut.py --verify-ffmpeg --control <verified-control-directory>
```

The first command compares the 274,625 nodes and 65 neutral steps
with the computed Sisu360 table. The optional FFmpeg 9.1 check uses
`lut3d` with trilinear interpolation on the nodes and an equal number
of reproducible random RGB triplets. It passes temporary float GBR
planes to the filter and checks a maximum normalized error of 0.000001.
Omit `--verify-ffmpeg` to use only the probe and NumPy.

For the second command, supply one or more `--control` directories from
the same camera's `--write-control` runs. The tool reads the saved
limited-range P010 samples, reproduces the fork's RGB conversion and
requires a bitwise match with the retained binary32 output before
computing differences. All reported table differences are absolute
per-channel errors scaled by 255, without 8-bit rounding. Percentiles
use the empirical distribution. `channels_over_32` counts individual
components strictly above 32. The FFmpeg filter check alone reports
normalized error. The tool prints only aggregate statistics and does
not change the renderer. Keep the LUTs, test samples and diagnostic
files in private storage.
