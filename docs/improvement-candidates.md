# Improvement candidates

The first target is a reproducible 1:1 port of the [reference fork](https://github.com/rippe77/reframe360/commit/969555648c4b95d203faa097dd96c83dc4bc9333). Keep the original result available when trying alternatives. Record a port mismatch in the [execution plan](superpowers/plans/2026-12-31-sisu360.md#algorithm-development-and-verification) and fix it in the compatibility path. Record a shared limitation or optimization idea here when first observed. A candidate is a question for a later experiment.

For each new entry give the date, status, observation, evidence, possible consequence and next test. Distinguish real footage, synthetic controls and hypotheses. Add the outcome and reason when a candidate is tested or rejected. Keep private details and derived media local.

## Numerical decisions at projection boundaries

**Recorded 2027-01-01. Deferred.** A synthetic MAX Panini shot at 720 × 360 and a horizontal FOV of 128.56763054136823° reached exactly 5 pixels per degree in the fork. The MSVC standard library result was just under 5. The fork switched to cell interpolation, changing 12,777 pixels relative to the per-ray calculation. At a cube edge, even two adjacent floating-point values can select different faces.

For the half-angle actually passed to cosine, the nearest binary64 value was the Windows result. Blood selected the next higher value. Across 4,096 evenly spaced FOVs each library was sometimes closer. This deliberate boundary case establishes sensitivity. Its incidence in footage is unknown.

After parity, compare continuous zooms through the threshold with a direct per-ray control. Try a stable decision near the threshold and a consistent geometric rule for coincident faces. Measure temporal jumps, local edge displacement, fine texture and rendering time on both CPUs and CUDA. Keep the fork's decision for compatibility.

## Fine moving objects at the lens seam

**Recorded 2027-01-01. Deferred.** The [upstream and fork control](validation.md#upstream-control) lost a synthetic bright pole for two of 21 frames in one direction and one in the reverse direction. [Orbis improved a region average](validation.md#synthetic-comparison-of-reframe360-and-orbis-core) but also lost contrast. The peak column at the crossing was 144.4 for reframe360 and 162.6 for direct Orbis, against 220 in the ideal image.

Try an occlusion-aware choice between the two lenses in a separate experiment. Measure missed and duplicated objects, position, contrast, background detail and flicker in both directions. Include new widths and depths, low-texture scenes, color changes and a real crossing. A higher average SSIM alone cannot settle this choice.

## Long turns and acceleration

**Recorded 2027-01-01. Deferred.** The [300-second analytic controls](validation.md#long-motion-controls) exposed a large heading error in upstream, the MAX-capable fork and the port. The fork reached a 164.44° forward p95 error in the biased world-periodic acceleration case. The gravity fit also inferred a bias with a perfect gyro. Uniform turns can separately look stationary to the bias estimator. These are constructed counterexamples. Real prevalence is unknown.

Isolate those two effects. Compare known bias, disabled correction and a confidence-weighted estimate. Measure horizon error, yaw drift, response to deliberate turns and recovery after acceleration. Verify long real shots with independent static landmarks and retain the mixed-acceleration control that also challenged the native solver.

## Dark areas after strong lens reduction

**Recorded 2027-01-01. Deferred.** The [FFmpeg 9.1 area controls](validation.md#x4-lens-reduction) produced a 10-bit luma of 67 in the upper rows of an 8-bit full-range black image at 16× reduction and 64 in the final two rows. At 128× the values were 91 and 64. The reference mode preserves this rounding. The 128× case is a synthetic filter stress test.

Compare a single final rounding and explicit range conversion on near-black ramps, uniform patches and dark footage. Check all rows and chroma planes, especially the join between lenses. Compare the resulting seam decisions and temporal brightness at actual preview sizes. Keep the original FFmpeg controls for compatibility.

## Singular lens grid vertices

**Reproduced 2027-01-02 on a synthetic pair.** In a disposable copy
of the [grid generator](../tests/reference/grid_golden.blood), run
`(0.0, 220.0)` and `(180.0, 220.0)` separately in the 17 × 17 test.
The centre vertex of the opposite lens has zero depth denominator
when the mirror parameter is 1. With the wide stereographic view a
neighbouring vertex in the same cell needs that lens. On Windows,
the native release test of fork `9695556` with Blood 0.0.24 trapped
in `sample_p010` at `stitch.blood:209` with integer overflow in
both cases. There is no reference raster at these two settings.

An MSVC CPU probe populated both the float and double lens models with
focal length 48, centre (64, 64) and the two opposing rotations.
Sisu360 completed both wide views using the existing per-pixel fallback.
Changing yaw by 0.1° toward the seam gave matching RGB48 checksums.
At 50° all four directions matched, including the two exact axes.
These results describe a synthetic calibration. No affected camera
recording has been identified.

Keep the current fallback while reproducing the fork. A future alternative
could use a double-precision ray and the reference lens filter when the
grid position is undefined. Sweep yaw, pitch and mirror parameter on
both sides of the singularity. Check continuity, physical coverage,
CPU/CUDA agreement and the six finite controls before accepting any
pixel change. Keep rejection for rays genuinely outside both lenses.

## Source selection at a full shutter

**Recorded 2027-01-02. Shared behavior.** With a 24 fps source and
output, a 0.5-frame start, 360° shutter and linear 120° pan over four
intervals, the pinned fork selected source frames 1 and 2 equally for
output 1, just 3 for output 2, and 3 and 4 equally for output 3.
The [synthetic control](../tests/reference/shot_golden.blood) shows the
same decisions in the port. The one-frame source travel is subject to
rounding before the floor operation. At this boundary the planner can
alternate between the locked frame and per-sample source selection.
The three starts at 0.4995, 0.5 and 0.5005 frames produced no backward
step. This does not establish that all valid curves are monotone.

An uneven distribution of source times could affect motion smoothness.
Before considering a different rule, compare a translating high-contrast
target across shutter angles just below and at 360°, several frame rates
and starts around the tie. Measure displacement and frame-to-frame changes
in edge spread. Keep the pinned output as the control.

## Virtual shutter and bright edges

**Recorded 2027-01-01. Hypothesis.** The fork clips each converted sample to the display range, squares it and averages before taking the square root. This is an approximation to averaging light. The port must reproduce the sample order, clipping, weighting and final RGB48 quantization.

After the [shot comparisons](superpowers/plans/2026-12-31-sisu360.md#c3-port-the-reference-seam), compare transfer-aware accumulation on a synthetic moving light with known radiance and matched real highlights. Track clipping, color shifts, edge visibility and runtime. Check that the input transfer function is known before drawing conclusions.

## Repeated input work

**Recorded 2027-01-01. Deferred.** The [input byte counters](validation.md#ffmpeg-input-bytes-for-four-simultaneous-views) and [bounded packet dispatch experiment](validation.md#bounded-packet-dispatch-experiment) separate repeated demux work from projection cost. Skipped and repeated source pictures in a retimed shot can create different costs again.

Once the shot sequence is qualified, compare sequential decoding, selective seeking and packet sharing on the same requested picture indices. Count demux bytes, decoded surfaces, transfers and seam updates as well as time and peak memory. Require identical input selections, seam history and output pixels. Repeat under comparable host load before selecting an optimization.

### Planning very long retimed shots

**Recorded 2027-01-01. Deferred.** The reference shot visits all output indices once to determine lens resolution and the sequence of selected source pictures. It computes the views again when rendering each requested index. This retains only unique source indices rather than all shutter samples. Runtime and heap cost on long shots have not been measured.

Measure open time, first-picture latency, working set and sequential or random rendering on long one-to-one, frozen and retimed sequences. If the planning pass dominates, evaluate reusing calculations within a bounded window. Keep source indices, first-view lens resolution and exact shutter behavior as acceptance checks.

The [164-picture preview](validation.md#preview-history-across-164-source-pictures)
includes backward seeks through the moving seam history. Keep it as a
correctness control. If backwards scrubbing becomes a measured workload,
compare sparse checkpoints and replay from the preview boundary. Preserve
the selected picture order, exact seek points and initial preview seam.

### Reducing fine stills on the device

**Recorded 2027-01-01. Device reduction implemented.** Reference stills quantize each point on
a grid twice as wide and twice as high, then sum four RGB48 codes and
divide by four. The first implementation reuses the ordinary CUDA render
and reduces on the host. A 1920 × 1080 still therefore returns about
47.5 MiB of high-resolution BGR16 samples before reduction.

The [CUDA reduction](validation.md#cuda-fine-still-delivery) preserves these
codes and only transfers the final host image. The intermediate raster
still occupies device memory. Compare the current implementation with a
tile that combines its four developed codes in registers. Measure GPU
working set and latency at the same output sizes. Preserve integer
division, the same sensor samples, padding and exact output.

### Decoder work in selected still batches

The [12-instant X4 comparison](validation.md#selected-x4-still-batches)
originally decoded 138 proxy pictures including preroll. Reusing the
decoder on short exact forward reads reduced the count to 59. Before
changing the eight-picture bound, compare more request intervals and
keyframe periods. Preserve the selected seam observations, request order
and exact decoded input and still pixels.

### Color interpretation for untagged X4 footage

Insta360 specifies BT.709 for X4 video. One approved original and proxy
pair omit the coded matrix and range tags. The [reference decode](validation.md#untagged-x4-24-fps-color-normalization)
applies the fork's FFmpeg conversion to those values. Compare direct
BT.709 interpretation against an Insta360 Studio export of the same view
and an independently photographed color chart. Record the camera mode,
range, software version and decoded transfer characteristics for each
sample. [Insta360 X Series color specifications](https://onlinemanual.insta360.com/x6/en-us/specs/color-chroma)

The host color path also adds downloads and uploads to CUDA rendering.
Measure those transfers independently before considering a device
implementation. Keep the FFmpeg path as the pixel-accurate control.

## GPU-resident YUV output for video

**Recorded 2027-01-01. Candidate.** The current renderer exposes packed
BGR8 and BGR16, including caller-owned CUDA buffers. A video encoder can
consume NV12 or P010 when the device and codec support the format. Both
are 4:2:0 layouts. Without row padding, a 3840 × 2160 P010 frame occupies
24.9 MB and BGR16 occupies 49.8 MB. A compatible encoder can consume a
registered CUDA buffer directly. [YUV layouts](https://learn.microsoft.com/en-us/windows/win32/medfound/10-bit-and-16-bit-yuv-video-formats)
[NVENC input buffers](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvenc-video-encoder-api-prog-guide/index.html#input-buffers-allocated-externally)

Compare host BGR delivery, device BGR followed by device conversion, and
direct NV12 or P010 output into a compatible encoder surface. Keep the
fork's RGB-domain grade and shutter processing before the output
conversion. Match the encoder's format, bit depth, range, matrix,
primaries, transfer and chroma siting. Use the existing BGR renderer plus
the matched encoder conversion as the reference for each YUV plane.
Check pitch and padding, decoded output and presentation timestamps.
Measure conversion time, transfers and render-to-encoder latency at
the same quality and settings. Leave encoder selection and ownership
with the caller.

The [2160p comparison](validation.md#matched-2-2160p-export-timing)
isolated one avoidable host cost. Feeding packed BGR16 to FFmpeg directly
preserved the decoded output and removed about one second of channel
packing across eight pictures. Use the direct BGR path as the host
control in GPU delivery tests. Include the fork with NVDEC enabled.
The [installed C++ comparison](validation.md#host-and-device-output-for-the-same-2160p-shot)
found a 0.12–0.22 s draw difference across eight pictures. Split input
selection, overlap correction and projection before attributing the
remaining gap to host transfers.

## CUDA projection work at 2160p

**Recorded 2027-01-02. Candidate.** The
[draw stage split](validation.md#timed-stages-within-a-reference-draw)
puts most of the 2160p CUDA draw time in exposure. The CUDA cell kernel
projects four corners per block. Adjacent blocks project shared grid
corners separately. The per-pixel interpolation also repeats the fork's
ordered additions to preserve its rounding.

The [CUDA events](validation.md#cuda-kernel-and-delivery-within-an-exposure)
place 1.895 s of 2.003 s in the kernel. A block covering two horizontal
cells can compute six shared corners in place of eight. Compare kernel
time, working set and latency at preview and native export sizes.
Validate RGB48 and BGR8 before encoding and keep the reference's float
accumulation order.

The [paired test](validation.md#shared-corners-in-single-sample-x4-projection)
confirmed a small kernel improvement with two horizontal cells per
block. Profile the remaining per-pixel work, including the ordered
interpolation and the luma and chroma reads. Test any reuse against
the current corner-sharing path at both sizes.

## MP4 movie clock precision

**Recorded 2027-01-01. Deferred.** A ten-frame 30 fps reference MP4
reported a 5115-tick edit duration on a 15360 Hz stream clock. Its
ten media samples each occupied exactly 512 ticks at the correct
presentation times. The default 1000 Hz movie clock rounds the edit
before it is interpreted on the media clock.

If a consumer needs sub-millisecond edit precision, test a movie
timescale that can represent the chosen rational frame cadence and
account for audio. Check playback and seeking with the real consumers.
Keep the fork's default MP4 behavior as the comparison control.

## RGB48 rounding in a longer X4 preview

**Recorded 2027-01-02. Resolved in pixel revision 15.** In the 120-picture
960 × 540 World stereographic preview from the approved untagged 24 fps
LRV, output frame 67 differs at one pixel by one RGB48 code. Use source
picture 23 as the start and the benchmark's two-degree yaw step.
The BGR8 view at that instant matches. The difference reproduced at
pixel revision 14 on Windows CPU and CUDA through both Source and Shot.
Using the same pinned-fork trace, GCC CPU and CUDA wheel delivery on
WSL2 exactly match all 120 RGB48 and BGR8 views at pixel revision 14.
Keep the Windows case as the reproducer.

The decoded source digests, selected clock, focal length and seam bins
match. Before composing the virtual view, the maximum difference in
the Windows sensor-row rotations is 1.55 × 10⁻¹⁵. The corresponding WSL2
rotation matrices match exactly. The Windows maximum with the virtual
view included is 1.32 × 10⁻¹⁵, with equal rounded single-precision
pose components.
Changing stereographic ray math left the difference. Using the fork's
sine and cosine in gyro integration and heading anchoring reproduced
the reference rotations and fixed the pixel. A synthetic two-sample
gyro case distinguishes the reference result from the prior Windows
standard-library result. Keep the two-depth reference check strict
and measure the delivered BGR8 workflow with its own exact comparison.

## H.264 quality during camera moves

**Recorded 2027-01-02. Candidate.** A moving 1080p X4 shot matched the
pinned reference before encoding. With the same render, an explicit
NVENC preset and lower quantization reduced decoded error from 3.89 to
1.70 codes per BGR channel. See the [moving export comparison](validation.md#moving-1080p-and-4k-export).
The higher-quality setting used more bits. Compare several moving
shots at a fixed size budget. Inspect motion boundaries and stitch
seams against the uncompressed frames, and cross-check encoder delay,
buffering and bitrate before choosing consumer settings.

## RGB48 rounding in a 4K shutter sweep

**Recorded 2027-01-02. Resolved in pixel revision 16.** In the [120-picture
4K export control](validation.md#moving-1080p-and-4k-export), 28 pixels
out of 995,328,000 differed by one RGB48 code at revision 15. The same
37 channel differences reproduced on Windows and WSL2, on CPU and CUDA.
All BGR8 pixels matched. The reference selected the same 120 source
pictures and 238 shutter views, with matching decoded P010 and seam bins.

Every difference was in one picture across three adjacent 8 × 8 cells.
Substituting the fork's sensor-row poses removed all 37 differences.
The gravity-levelled orientations and row clocks in the affected
interval matched exactly. The initial heading differed by one double
precision step, which changed one rounded lens coordinate at a cell
corner in the second shutter view. Using the pinned `atan2` evaluation
for X4 headings reproduced all affected row poses. The synthetic
orientation test covers both rear quadrants and the signed axes. Retain
the full two-depth sweep as a real-input control.

## X4 single-sample camera rounding

**Resolved in pixel revision 17.** A [moving 4K view with a closed
virtual shutter](validation.md#x4-single-view-rgb48-rounding) exposed
two rounding differences that a 180° shutter concealed. Preserve both
angles in real controls. A different zoom trajectory could still reveal
a rare disagreement between adjacent lens vertices. Exercise all four
projections with a continuous FOV change and compare RGB48 before
deciding which additional math needs reference-specific treatment.

## 4K multi-sample exposure

**Recorded 2027-01-02. Measured.** The [direct 4K export stage timings](validation.md#4k-render-and-encode-stage-timings)
put most wall time inside the shot renderer. In a separate short CUDA
trace, `expose_cells` accounted for 99.8% of kernel time. NVENC encoded
ready GPU frames at about 68 fps with the same H.264 settings.

Profile the fused kernel's lens sampling, accumulation and synchronization.
Then test applying the existing [single-sample corner reuse](validation.md#shared-corners-in-single-sample-x4-projection)
to adjacent cells in multi-sample X4 exposure. Preserve the order of the
four corners and the shutter accumulations. Compare staged timings at
1080p and 4K on the same fixtures, plus exact RGB48 and BGR8 images and
the ordered shutter samples. Include pictures with one source instant
and pictures that accumulate across two source instants.

The [dense vertex grid and CPU scanline reuse](validation.md#exact-x4-grid-reuse-and-4k-delivery)
improved both delivery sizes. Reprofile the new mix of projection,
sampling, decode and synchronization before adding stream overlap or
long-lived scratch buffers. Measure both latency and peak device memory.
Keep the rolling shutter, calibrated projection and ordered accumulation
as exact controls.

## Direct horizontal interpolation

**Isolated experiment, 2027-01-02. Requires owner approval.** Replace
the repeated float additions along each eight-pixel cell with one
multiply and add in a separate CUDA build. Five alternating Windows
pairs on the tagged 4K control (36 measured pictures after warm-up)
reduced median draw time from 29.91 to 28.03 ms. Aggregate CPU load
varied from 9% to 21%. Compare with a bounded loop that retains all
the additions before attributing any gain to relaxed rounding.

In the 120-picture UHD diagnostic, 2,789,865 of 995,328,000 BGR8 pixels
changed (0.2803%). Maximum absolute channel error was one code, mean
absolute channel error 0.000942 and PSNR 78.39 dB. RGB48 changed at
281,166,358 pixels (28.25%), with maximum error 42 codes, mean absolute
channel error 0.242 and PSNR 98.80 dB. These metrics cover one moving
shot. They cannot establish perceptual equivalence for all subjects,
especially after grading or re-encoding. Keep the reference step order.
Before considering a separate mode, compare high-contrast motion across
the seam and real low-light footage after final encoding and grading.

Four further rotating comparisons of ordinary 40-picture 4K draws
on the tagged control measured 29.24 ms for the original loop,
27.70 ms with a fixed seven-iteration bound preserving all roundings,
28.20 ms with forced CUDA inlining as well, and 27.35 ms with the
multiply. Aggregate CPU load was 15–29%. The approximate path saved
only 0.35 ms over the bounded loop in this sample. The fixed bound
also preserved CPU output (224.43 vs 221.08 ms for the median of
four ten-picture runs at 27–41% aggregate CPU load). Adopt the
portable fixed bound and leave the approximate path out of production.

## Untagged X4 filter threads

The 24 fps original has two 3840 × 3840 inputs without matrix or range
tags. At 960 × 540 the selected lens divisor is one. On Windows, try
four threads in the FFmpeg normalization graph instead of one. Use
three alternating pairs of 36 moving views starting at index 23.
The BGR8 digests and decoded counts agreed, and the synthetic P010
comparisons passed. Median steady grab time changed from 94.5 to
92.8 ms on CPU and from 10.8 to 10.9 ms on CUDA. Aggregate CPU usage
spanned 16–46%. Keep one thread. The measurements do not separate
decoder, filter and transfer time. Profile the normalization stage
and check exact P010 planes on both platforms before attempting a
different filter or transfer schedule.

## Native I-Log input normalization

The two non-neutral synthetic 10-bit patches in the
[grade checks](validation.md#synthetic-i-log-rendering) changed when the
FFV1 fixture lost its range and matrix tags. Neutral grey alone cannot
detect this failure. A BT.709 transfer flag can coexist with BT.2020
primaries or a camera I-Log marker. For each native X5 and X6 mode
record the trailer and stream color fields separately, compare P010
codes on saturated patches after software and NVDEC normalization, then
compare the graded RGB48 before encoding. Do not infer the recording
curve from the output appearance or the transfer flag alone.

## Manufacturer display tables

The [independent SDR controls](validation.md#i-log-display-tables-and-the-reference-look)
show different neutral responses for the X5 table and occasional large
color differences on X6 samples. These differences are shared with the
fork. Keep the current grade stable. For a possible separate opt-in mode,
test a user-supplied table for the exact camera and display target. Use
native I-Log chart, skin tone and highlight footage with known optics.
Check the full blend and moving exposure on both backends. Compare
neutral ramps, saturated objects and clipped channels to the matching
manufacturer workflow. Review representative views before adoption.

## CUDA storage across a moving shot

The [36-picture NVENC trace](validation.md#cuda-and-video-api-trace)
showed 73 runtime allocations and 74 frees. The overlap grid is
constant for one calibrated reader. Keep its sample coordinates and
one mutable gather area on the device until that reader closes. Keep
the solved correction in each frame so old frames and concurrent
sources are independent. Require a single 272,640-byte grid upload
per source and 36 unchanged 408,960-byte readbacks in the same trace.

The [cached seam grid](validation.md#reusing-cuda-seam-storage)
and [bounded multi-sample workspace](validation.md#bounded-cuda-exposure-storage)
eliminated most per-frame allocations. The
[single-view follow-up](validation.md#reusing-cuda-storage-for-single-view-shots)
reduced latency at 0° shutter and the tracked peak for 180° sweeps.
Keep standalone frames independent. Before sharing storage across
other APIs, measure repeated views of one picture and test concurrent
use, non-default streams and early stops.

## NV12 sampling

The [projection profile](validation.md#projection-kernel-profile)
found 107 registers per thread, about 32% achieved occupancy and
high L1/TEX traffic in the UHD sampler. Resolve the 8-bit NV12 layout
before the filter taps and test unsigned range conversion separately.
Measure both kernel time and whole-frame time at fixed camera motion.
Keep the tap order and integer rounding. Reject differences against
the fork and check planar input and P010 as controls.

## X5 shooting-mode field

The [Orbis X5 format notes](https://github.com/Schabo/orbis-reframe/blob/main/docs/formats/insta360-x5.md)
report an I-Log clip with camera field 26.1 equal to 6. The current
reader only accepts zero. Both standard X5 headers examined locally
used zero. On an approved X5 I-Log original, inspect this field together
with field 22, the two packet clocks and the lens order. Do not treat
it as a display curve or relax the projection gate from a report alone.
A nonzero value may need inspection support before sample verification.

## Missing raw gyro records

An [X5 firmware report](https://github.com/AdrianEddy/telemetry-parser/issues/53)
describes cameras advertising raw gyro data without a type 3 record.
The 25 fps sample examined here contains the record. Check the directory
as well as metadata and fail the clock audit if the record is absent.
Keep color inspection independent of motion availability. Test a future
affected original against the synthetic `missing_imu` case before
attributing the issue to any firmware version or model.

## Direct NVDEC surfaces

The [device-copy trace](validation.md#nvdec-plane-copies-and-video-clocks)
found a second pair of NV12 planes for every mapped X4 picture.
[FFmpeg's NVDEC decoder](https://github.com/FFmpeg/FFmpeg/blob/n9.1/libavcodec/nvdec.c#L614-L615)
can hand out mapped surfaces. The
[public contract](https://github.com/FFmpeg/FFmpeg/blob/n9.1/libavcodec/avcodec.h#L1930-L1941)
warns of a finite surface pool and possible decode failure if the user
keeps too many frames. A private test limited this mode to resident X4
shots, which cannot return their decoded pictures to the caller. It
removed the copies but cost 225 MiB more traced device memory and
gave a median paired gain of only 0.56% with prefetch. Keep normal
decoder ownership. Before reconsidering, prove an upper bound on
retained surfaces with B-frames, seeks, multiple shutter samples and
cancellation. Test at low available memory and require a sustained
gain without exposing the pool to caller-held frames.