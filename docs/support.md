# Recording support and limits

This [development evidence](validation.md) applies to observed configurations only. Check `Info` for the detected layout, selected source, warnings and advertised capabilities. A successful inspection does not authorize a renderer or a particular accessory profile. Preserve original names and companion files, and use only confirmed lens profiles.

| Input | Evidence | Still required |
|---|---|---|
| Stitched 2:1 equirectangular | Synthetic projection, timing, pixel and installed-consumer tests. Select the layout explicitly for untagged media. | Broader color and metadata fixtures |
| X4 standard, bare, 30000/1001 | 72 motion tracks and 71 matching LRVs on Windows. Bit-exact [CPU and CUDA shot controls](validation.md#repeatable-shot-parity-matrix) on both platforms. Windows and WSL2 [opt-in consumer pilot](consumer.md#opt-in-x4-pilot-analysis). | Wider camera-mode coverage and sustained consumer tests |
| X4 standard, bare, 24/1 | Experimental motion. [Untagged Rec.709 comparison](validation.md#untagged-x4-24-fps-color-normalization) on Windows CPU and CUDA, with a WSL2 CUDA image subset. Windows and WSL2 [opt-in consumer pilot](consumer.md#opt-in-x4-pilot-analysis). | More recordings, independent color and stabilization checks, sustained consumer tests |
| X4 accessories, HDR, LOG and other modes | Unqualified | Original pairs, mode-specific timing, optics and color tests |
| X3 paired original | Footer v3 inspection only. One real 2880 × 2880 pair with submode 12. | Mode identification, LRV, optics, clock, motion, render and quality |
| X3 packed and companion roles | Synthetic inspection only | Complete original recordings and companions |
| X4 Air | Synthetic metadata inspection only. Rendering disabled | Separate native evidence per profile |
| X5 | [One standard-color 25 fps original](validation.md#x5-inspection-with-stream-discovery) on Windows and WSL2. [Sensor cadence](validation.md#native-x5-and-x6-sensor-clocks) and [full planes at three instants](validation.md#complete-native-plane-checks) checked. Rendering disabled | Lens cover, sensor alignment, I-Log, other modes and rendering |
| X6 | [Three I-Log originals and a standard control](validation.md#native-x6-i-log-samples) on Windows and WSL2. [Sensor cadence](validation.md#native-x5-and-x6-sensor-clocks) and [full planes at three instants](validation.md#complete-native-plane-checks) checked. Rendering disabled | Lens cover, sensor alignment, other modes and rendering |
| I-Log to Rec.709 | [Synthetic rendering](validation.md#synthetic-i-log-rendering) and [unprojected X6 samples](validation.md#native-x6-i-log-samples) on CPU and CUDA | X5 I-Log, projected X5 and X6 images and motion |
| GoPro MAX original 5.6K | Synthetic equal-angle chart, original recordings at 30000/1001 and 25 fps on Windows, WSL2 subset, experimental world, heading and FPV | Sensor lag, independent landmarks, held-out motion and seams |
| MAX LRV, MAX2 | Unsupported | Independent layout and sensor evidence |

Treat every combination absent from the table as untested. See the [migration guide](migration.md) before trying a new binary or changing a consumer environment.

## Comparisons with the MAX-capable fork

The [Windows comparisons](validation.md#reference-orientation) cover three
bare X4 originals, their three LRVs and three MAX originals. Both 24/1
and 30000/1001 X4 pairs were included. The installed CPU and CUDA wheels
were compared to a local instrumented build before encoding. The
[complete X4 traces](validation.md#sequence-and-image-checks) cover two
of these takes. [MAX face selection](validation.md#max-cell-boundaries)
was also checked in later windows. These comparisons do not extend the
capability list. The [pole and long-run drift tests](validation.md#upstream-control)
reproduce limitations of the reference. The [X4 cell edge correction](validation.md#x4-cell-edges)
reduces the largest local differences. At pixel revision 11, [identical decoded
inputs and output codes](validation.md#all-four-projections-at-native-size)
were checked on 616 frames per Windows backend and 184 frames on
Linux CUDA under WSL2. These are native-resolution
decodes with one ungraded exposure per view and the same shot history.
The [optional X4 reduction](validation.md#x4-lens-reduction) at revision 12
adds 96 input and ProRes output checks per Windows backend. The test
recordings are 8-bit full-range BT.709. Those reduction checks used
explicit colour tags. The synthetic checks also exercise 10-bit surfaces.
The [three additional bare X4 pairs](validation.md#additional-x4-pairs)
cover a further 160 native-size views per Windows backend.
The [Linux CPU subset](validation.md#x4-exposure-timing) includes two of
the X4 pairs and two MAX originals compared with Windows reference traces.
This covers the same physical host under WSL. Native Linux hardware and
other combinations need separate evidence.

The [nearest-frame shot checks](validation.md#reference-shot-timing-and-delivered-images)
also cover fractional starts, variable shutter, repeated source pictures
and speed-up on X4 originals, matching LRVs and original MAX inputs.
Windows and WSL2 Linux matched the pre-encoder output at both bit depths.
Windows also matched the decoded ProRes frames. The
[fine still and analysis checks](validation.md#fine-stills-and-four-analysis-views)
use the fork's contact sheet path on a separate set of output views.
The [clipped moving previews](validation.md#clipped-moving-previews)
verify preview sizing, fresh seam history and full-shot timing on
selected X4 and MAX windows. The [longer LRV run](validation.md#preview-history-across-164-source-pictures)
checks exact output and backward replay across more than 128 source pictures.
The [H.264 comparison](validation.md#h264-delivery-at-preview-and-1080p-sizes)
verifies libx264 and NVENC on Windows and a subset on WSL2.
Sisu360 exposes video frames for the caller's encoder.
The [late X4 shots](validation.md#original-only-2160p-and-a-late-proxy-preview)
include both original-only 2160p delivery and a clipped proxy preview.
The three authorized MAX originals in the local reference set had no
same-stem LRV companions. MAX proxy qualification requires a matching
native pair and independently verified geometry, clock and sensor coverage.
The MAX reference orientation requires raw GYRO and ACCL streams with
valid clocks. The native solver can use the frame-aligned attitude
channels without those streams.
The shot fallback uses nearest source pictures for rate conversion.
Optical-flow interpolation, grading and sound are outside this evidence.

## Motion coverage

Windows recheck with the FFmpeg 9.1 SDK on the same approved set. Full sensor inspection accepted all 88 bare X4 originals, 71 matching 30000/1001 proxies and 12 matching 24/1 proxies. All five mismatched proxies still failed. For the accepted inputs the reported count times the frame period agreed with the stream duration within 10 microseconds. The two known damaged tails remain excluded from complete picture claims.

On all three MAX originals the independent FFprobe strip clocks matched the motion step and started at zero. Two had equal strip counts. One had a one-picture difference. All had one fewer oriented instant than the shorter video strip. The synthetic checks cover a full timeline, a one-picture omission and invalid sensor records. Keep ordinary camera-only inspection and playback independent of this optional scan.

### X4 motion input limits

Sisu360 checks raw timestamps before either orientation solver runs.
The following exclusions also apply to `orientation="reframe"`.
They restrict which recordings can be opened with motion enabled.
They leave the arithmetic for accepted samples unchanged.

| Input | Sisu360 | Fork at 9695556 |
|---|---|---|
| Duplicate or decreasing IMU time, or a gap of at least 50,000 µs | Reject the track. A single 49,999 µs interval passes this check. | [Gyro integration](https://github.com/rippe77/reframe360/blob/969555648c4b95d203faa097dd96c83dc4bc9333/src/orientation.blood#L197-L210) keeps the previous rotation for intervals outside (0, 0.05) seconds. |
| The first or last sensor row falls outside the IMU span | Require the full readout of each exposure on both lenses. | [Pose sampling](https://github.com/rippe77/reframe360/blob/969555648c4b95d203faa097dd96c83dc4bc9333/src/orientation.blood#L177-L189) uses the nearest endpoint beyond the track. |
| IMU span longer than the video frame count times the period plus 60 seconds | Reject before allocating time-indexed solver buffers. | No equivalent duration limit in the reference solver. |
| Too few shutter entries, including a table shortened after excluding pre-roll | Require one measured exposure per video instant in each required table. | [Exposure lookup](https://github.com/rippe77/reframe360/blob/969555648c4b95d203faa097dd96c83dc4bc9333/src/clip.blood#L136-L142) advances from the last known time or uses the clip clock for an empty table. |

The [synthetic X4 reader test](../tests/motion.cpp) checks the exact
failure at each boundary, including missing first and last rows with
valid exposure centres. A future recovery mode should reproduce the
fork's hold behavior and carry a diagnostic before it is considered
for damaged recordings.

## X4 evidence

With `a0652f4` on Windows, the installed package opened the original motion track of 88 confirmed bare-lens X4 standard recordings. All used a common shutter table. Seven camera accessory indications disagreed with the physical profile (six at 24 fps). Use explicit `lens="bare"` only with independent confirmation. The flag discrepancy now produces a warning. Duplicate identity, timing, crop or calibration fields fail validation.

Across these originals the front lens was always on the second video track. The automatic bare candidate is limited to X4 accessory settings 6 and 3 (fields 68 and 104 respectively). Even this combination needs confirmation from the operator. Other settings may signal a cover or unknown optics. A covered or unknown result blocks opening until the operator explicitly confirms a bare X4. Guard and ND remain inspection-only. The previous estimated cover corrections have been removed.

A reversed original track order has synthetic spatial tests only. A camera-relative diagnostic open requires two tracks and explicit `lens="bare"` for that order. Do not infer native capabilities, proxy packing or motion alignment from this diagnostic. Other order values and unsupported camera modes fail inspection.

Of 88 proposed companions, 83 matched calibration, capture, header timing and initial presentation samples. Motion loading succeeded for each accepted pair. The five rejected LRVs start at the expected tick but are longer than their originals, by one frame at 30000/1001 and by 173, 181, 182 and 187 frames at 24/1. Do not truncate or offset these companions without independent alignment evidence. A successful match still needs full timeline and quality checks.

All 88 LRVs repeated the original's factory calibration, sensor crop and accessory flags. They omitted the two-track order tag. X4 pairing now requires identical crop, both calibration fields and accessory indications, plus consistent order if provided. A physical lens override cannot make a mismatched pair valid. This conservative comparison may reject a differently serialized but equivalent payload. The retest kept exactly the 83 matches and the five timing failures.

For one local pair per rate set `SISU360_ORIGINAL`, `SISU360_PROXY`, `SISU360_ORIGINAL_24`, `SISU360_PROXY_24` and `SISU360_TEST_CUDA=1`. Run `python -m pytest -q tests/test_camera_gpu.py`. The start, midpoint and last covered frame each exercise eight directions in four modes, with CPU and GPU projection on NVDEC pictures. The 24/1 pair passed on both Windows and Linux under WSL2. Its clock uses 1000 ticks at 1/24000. The synthetic suite rejects a 24000/1001 recording, a nonintegral cadence and a mismatched exposure table.

In a separate Windows CPU decode versus CUDA check on all 16 originals and 12 accepted proxies at 24/1, each source had three targets, four holds and four directions. All 576 proxy comparisons agreed within one BGR8 code. One original failed with mismatched lens PTS at its final target. A second original showed a maximum difference of 236 codes there. Strict software decoding also reported invalid HEVC data at these tails despite matching stream counts and no packet corruption flags. Both belonged to the group with rejected proxies. Do not treat successful motion initialization or header validation as a complete picture check.

A Windows retest of the four 24 fps originals with rejected companions used the original tracks alone. The CPU, downloaded NVDEC and device-resident CUDA paths all rejected the same two damaged tails and returned both clean final frames. Seeking back to the first picture reproduced the initial 65 × 33 BGR8 view exactly in all twelve trials. The decoder now requests strict error reporting and rejects flagged packets, flagged pictures and decode errors. After a failure, the next seek recreates the affected decoder because a flush alone failed to recover one HEVC stream on NVDEC. Previously retained frames remain valid. Bitstream errors that the decoder does not signal can still escape detection.

## X3 inspection

Use `SISU360_X3` for the primary `VID_…_00_…insv` component, with the original `10` sibling in the same folder. Run `python -m pytest -q tests/test_legacy.py`. The reader bounds the backward descriptor chain and checks identity, creation time, dimensions, frame count, duration and initial presentation timestamps. Synthetic tests also cover the single-file form, the differing companion names and a high-rate warning. Unknown optics stay unknown. X3 open and rendering remain disabled.

The public fixture comes from Maham Riaz, Jinyue Guo and Alexander Refsum Jensenius, University of Oslo, [360-Degree Camera Comparison Dataset, AMBIENT v1](https://zenodo.org/records/21611765), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both native X3 members of the format exemplars matched the published checksum manifest. The installed Windows and Linux CPU packages identified the pair. The Windows probe reported two tracks at 30000/1001, no stream discovery calls, no advertised capability and `unverified_12`. No images or recordings are distributed with Sisu360.
