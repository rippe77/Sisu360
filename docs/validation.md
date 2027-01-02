# Development evidence

Sisu360 commit IDs here and in the plan refer to the current history. Earlier measurements and Actions logs predate the license cleanup in `8ee4bfc`. The corresponding source revisions differ only in the license file and direct references to it. Historical wheel hashes and run links describe the original artifacts. Rebuilding these revisions can produce different package bytes.

Keep the [original measurements](feasibility.md) as a separate baseline. These observations concern development builds. A passing row does not qualify an entire camera or replace a legacy workflow.

[Manual run 53045865209](https://github.com/rippe77/Sisu360/actions/runs/53045865209) on `99cc15a` passed MSVC, clang-cl, GCC and Clang, with CUDA compilation on the primary pair. GPU execution ran locally only.

[Manual run 53047351009](https://github.com/rippe77/Sisu360/actions/runs/53047351009) on `51f5a41` passed the same four hosted jobs. The optional GPU runtime job remained disabled.

## GPU ownership and transfers

[Manual run 53041049429](https://github.com/rippe77/Sisu360/actions/runs/53041049429) on `36dc51e` passed four CPU jobs including optional CUDA compilation on MSVC and GCC. The hosted GPU runtime job was skipped. Local Windows and WSL2 GPU CTests passed on the same laptop with an RTX A1000 6 GB and driver 621.47. See the [toolchain commands](../README.md#optional-nvidia-build).

Using the installed Linux library from the `ae08d82` code, trace a short external C++ consumer with Nsight Systems 2026.5.2 on Debian 13 under WSL2. Run `nsys profile --trace=cuda --sample=none --cpuctxsw=none` once per mode. Use the GPU CTest 512 × 256 H.264 fixture, read 12 sequential frames and request one 320 × 180 BGR8 view each time. For device output allocate one 172,800-byte target before the loop and leave it on the device. Group the SQLite export's `CUPTI_ACTIVITY_KIND_MEMCPY` by direction and size.

| Mode | Device to host per frame | Device to device per frame |
|---|---:|---:|
| NVDEC plus CPU | 131,072 + 65,536 bytes | 131,072 + 65,536 bytes |
| CUDA to host | 172,800 bytes | 131,072 + 65,536 bytes |
| CUDA to device | 0 bytes | 131,072 + 65,536 bytes |

Each transfer size above occurred 12 times. Both CUDA modes ran 12 projection kernels. NVDEC still performed device-side conversion and copies. The trace establishes the host boundary for this fixture only. Investigate device-side layout conversion before claiming zero-copy decoding. Windows transfer tracing remains open. See the [later Linux allocation trace](#peak-live-cuda-allocations).

## Matched reference diagnostic

The installed SisuCutAI paths for X4 and MAX both selected reframe360 0.6.8 with SHA256 `ff76bc68334ba10d7b613d42dc4c5f96107622d9b78c05555be66a3fcfee10dd`. The binary's exact source revision remains unknown. Results below use this deployed binary through the legacy consumer. The source at fork commit `9695556` is a design reference. No separate upstream performance claim is made.

On Windows, `cd332bf` recovered the original X4 pair with zero calls to FFmpeg stream discovery during inspection. The original and LRV use different nested capture settings but the same standard submode and capture stamp. The two factory calibration lengths in the reference include an optional trailing number. The parser now rejects shifted values and extra tokens while accepting the trailing field.

Use `examples/compare.py` with the original 0.4-second [reference settings](feasibility.md#reference-check), bare lens, 12 frames, start PTS 0. Relative PTS matched exactly at 30000/1001. Reduced visual checks of the first frame showed aligned forward views, with the largest differences around fine edges. All values below compare BGR8 to decoded H.264, including encoding and color conversion effects.

| Source | Mean absolute channel error | Worst frame p95 | Maximum | Lowest frame correlation |
|---|---:|---:|---:|---:|
| Original | 2.873 | 10 | 54 | 0.9812 |
| LRV | 1.662 | 5 | 24 | 0.9946 |

This comparison leaves local detail, motion, seam quality, horizon and timing elsewhere unresolved. No matched full export speed ratio is available.

## Initial sustained run

Windows MSVC 19.44 Release, FFmpeg 8.1 and Python 3.13, same laptop and bare X4 pair as the original measurements. In `6330476` use `examples/bench.py --warmup 30 --frames 300 --json`, with `--pattern moving --width 1920` or `--analysis --width 640`. The latter produces four 640 × 360 images per instant. Each table row summarizes three fresh processes. No additional decode occurred during rendering.

**Confounded baseline.** The default OpenMP settings competed with concurrent compilation. Very high latency and large run-to-run variation preclude an optimization decision from these numbers. Repeat under controlled load and explicit thread counts.

| Source | Backend | Work | Range of instants/s | Median run p95 ms | Peak RSS MiB |
|---|---|---|---:|---:|---:|
| Original | CPU | Moving | 2.85–3.21 | 471.04 | 594 |
| Original | CPU | Four | 2.98–3.21 | 523.94 | 591 |
| Original | NVDEC download | Moving | 3.44–3.74 | 365.03 | 584 |
| Original | NVDEC download | Four | 5.51–5.66 | 251.88 | 579 |
| LRV | CPU | Moving | 5.98–6.94 | 207.77 | 78 |
| LRV | CPU | Four | 9.43–17.12 | 154.41 | 75 |
| LRV | NVDEC download | Moving | 5.45–6.56 | 232.21 | 190 |
| LRV | NVDEC download | Four | 9.75–12.79 | 158.32 | 187 |

## Device-resident X4 pass

Repeat the 30 + 300 protocol three times with the Windows `cd332bf` CUDA build on the same laptop, using device 0, NVCC 12.8.93, architecture 86 and BGR8 NumPy delivery. The earlier CPU results used uncontrolled scheduling. Do not divide these tables to estimate a speedup.

| Source | Work | Range of instants/s | Median run p50 / p95 ms | Peak RSS MiB |
|---|---|---:|---:|---:|
| Original | Moving | 41.33–47.20 | 21.64 / 29.45 | 537 |
| Original | Four | 42.56–45.81 | 22.13 / 32.36 | 532 |
| LRV | Moving | 200.11–270.88 | 3.72 / 4.16 | 183 |
| LRV | Four | 219.52–266.93 | 4.10 / 4.85 | 179 |

On the original, median decode latency was about 16 ms. Rendering and delivering one moving 1080p view or four 360p views took about 6 to 8 ms. The worst run's p95 reached 35.04 ms for moving and 34.86 ms for four views. These misses of the 33.3 ms budget warrant further work. No rendering step triggered another decode. With `--seek-seed 1234 --seeks 30 --analysis --width 640` the p50/p95 including reopen, selection and delivery were 498/878 ms on original and 97/207 ms on LRV. Reopening does not evict OS caches. Prefer sequential reads after a cut and reuse an instant when only the view changes. These measurements exclude encoding, audio, stabilization and application delivery.

## Original MAX strip validation

An independent lossless HEVC chart checks six faces including local axes, 12 edges, eight corners and the duplicate columns at either end of the outer-face overlaps in both limited and full BT.709 range. The reader checks the first GPMF device and its attitude channels before accepting the two timed strips. Only the auxiliary strip can have an all-zero display matrix. A nonidentity rotation is rejected.

On Windows the optional `SISU360_MAX` test inspected one original GoPro Max and rendered six 160 × 90 cardinal views at the beginning, midpoint and last frame without decoding again for each view. The auxiliary matrix exception was required for this file. The video and SHUT channels contain 596 frames while CORI, GRAV and IORI each have 595 rows with continuous counters. Inverse rotation of the gravity observations had 2.34° peak deviation from the first direction. This is diagnostic evidence only. Independent orientation, footage across seams and proxy mapping remain open.

### Gyroscope-weighted MAX trial

On the original file the raw gyroscope had continuous packet counters and an observed rate between 791.95 and 792.03 Hz. Validate packet clocks, counts, numeric scale and sensor axes. Downweight unreliable gravity observations during turns using the previous gyro sample on the camera clock, with the fork's provisional 10 ms lag. Keep CORI, GRAV and IORI on their frame indices. If the entire gyro track is absent, use uniform gravity weights and warn. Reject partial data.

Repeating the 12-frame world diagnostics at frames 0, 297 and 583 with CPU projection and the same deployed NVDEC / NVENC reference gave MAE 1.921, 1.870 and 1.843. Worst frame p95 was 6 for all three and lowest frame correlation 0.99903. This is a material improvement over the uniform-weight trial. Maximum single channel differences of 45, 88 and 112 still require spatial inspection. Confirm the lag and horizon on independently measured motion before qualifying a profile.

The installed Windows CUDA build reproduced those three rows. Additional world views at frame 0, yaw +90°, −90° and 180°, had MAE 2.431, 1.559 and 1.415. All results are development diagnostics on a single original.

### Following turns on the MAX

Apply a common rotation to all faces. Smooth unwrapped heading at 100 ms intervals, carrying the vertical component of relative rotation near the poles. Smooth the frame attitudes for FPV before gravity correction. Synthetic turns test alternating quaternion signs, 6 Hz shake, crossing both poles, and yaw rates of 45°/s at zero and ±90° pitch.

On Windows the same three 12-frame intervals at 640 × 360 gave the following differences to the encoded reference. The world results above were unchanged.

| Hold | CPU MAE by interval | CUDA MAE by interval | Worst frame p95 | Lowest correlation |
|---|---|---|---:|---:|
| Camera heading | 1.877, 1.735, 2.074 | 1.877, 1.735, 2.073 | 6 | 0.99886 |
| FPV | 3.297, 1.283, 3.078 | 3.297, 1.283, 3.078 | 14 | 0.96456 |

Check the FPV endpoints on held-out turns before accepting the smoothing window. The test compares two renderers without independent ground truth.

## Experimental X4 holds

**Timing correction.** Through `a1782b4`, `examples/bench.py` opened the motion track and reported the selected hold but omitted the hold when constructing each view. These historical timings and the allocation comparison below used **camera** projection. The paired image comparison and encoded video scripts passed the requested hold independently.

The `eff063c` Windows CUDA wheel ran the same device, bare profile and 30 + 300 protocol as above with `--projection stereographic --stabilization world`. Moving uses a 90° field and one degree of yaw per frame. Four uses 110° and −5° pitch. These are through NumPy, without UI, encoding or audio. Decode counters showed no full input downloads and no extra decode for additional views.

| Source | Work | Range of instants/s | Median run p50 / p95 ms | Peak RSS MiB |
|---|---|---:|---:|---:|
| Original | Moving | 42.16–46.74 | 22.94 / 32.90 | 542 |
| Original | Four | 44.41–45.60 | 22.25 / 30.52 | 536 |
| LRV | Moving | 291.68–308.30 | 3.38 / 3.74 | 188 |
| LRV | Four | 231.15–264.46 | 3.79 / 4.70 | 185 |

For a separate image check use the deployed reframe360 tool through the consumer's legacy clip path with NVDEC and H.264 NVENC. Compare 12 native frames at 640 × 360, 90° stereographic, zero yaw, pitch and roll. Match relative PTS and decode the reference to BGR8. The one available X4 exposure table drives both lenses and the half-millisecond lag is provisional.

| Source | Hold | First index | MAE | Worst frame p95 | Lowest correlation |
|---|---|---:|---:|---:|---:|
| Original | Camera | 0 | 2.265 | 8 | 0.9890 |
| Original | FPV | 0 | 2.255 | 8 | 0.9889 |
| Original | Camera heading | 0 | 9.038 | 36 | 0.9648 |
| Original | World | 0 | 9.555 | 40 | 0.9608 |
| Original | World | 1134 | 14.524 | 72 | 0.4970 |
| Original | World | 2257 | 24.814 | 94 | 0.1951 |
| LRV | World | 0 | 7.395 | 32 | 0.9721 |

The world view diverged over time. Do not use the throughput numbers as evidence of replacement readiness. Investigate gyro bias and gravity trust against independently known motion. Relative timestamps alone cannot establish absolute pose or the deployed binary's revision.

## Lens coverage

The optical branch must have a positive projection denominator and increasing radius. Check the final sensor position after row refinement and before clamping bilinear neighbors. Synthetic tests include seams, poles, a valid black pixel, both sides of the optical tangent and rays entering and leaving the sensor during readout. A single valid lens receives unit weight. Uncovered rays fail the whole view, with a four-byte status read on CUDA. These checks cover geometric visibility within a square sensor. Physical vignetting and finite-distance parallax need independent tests.

After adding coverage checks on Windows, compare the CPU and CUDA projectors on the same NVDEC output at indices 0, 1134 and 2268, separately for the original and LRV. For each of four holds request 320 × 180 views in four horizontal directions, both poles and both seams. All 96 views per input rendered, with BGR8 p99 absolute difference 0 and maximum 1. Across these seeks, full input downloads fell from 50 to 0 on the original and 25 to 0 on the LRV. This measures implementation agreement only.

### MAX orientation trial

A synthetic moving chart exercises signed quaternions, six directions, gravity sign, image roll, vertical and inverted starts, packet discontinuities, seek selection and a missing final pose. On the original under Windows the opt-in world path selected frames 0, 297 and 594 at 3003/90000 s per frame. Frame 595 was unavailable with a warning and remained available in camera-only mode. Across six directions and two holds per instant, comparing CPU projection of downloaded NVDEC surfaces with CUDA gave BGR8 p99 absolute difference 0 and maximum 1. The two paths downloaded 108 and 0 full input surfaces respectively. Reduced views showed the world direction holding during a large camera rotation.

Against the consumer's original MAX export with NVDEC and NVENC, use the same zero-angle 12-frame stereographic diagnostic as for X4 with `--layout max_eac`. At index 0 the camera-relative MAE was 3.358, worst frame p95 16 and lowest correlation 0.9797. World MAE was 12.108, 11.258 and 11.366 at indices 0, 297 and 583, with worst p95 of 65, 61 and 59. Alignment needs further investigation. Do not treat these as horizon measurements or parity evidence.

## Offline CPU wheel rehearsal

With `tests/check_wheel.py`, tested replacement of a local `cf53596` build by the `d7981bd` implementation, rollback, removal, clean install and removal in disposable Python 3.13 environments with NumPy 2.6.0. Both wheels were version 0.1.0. Each installation loaded the exact archived extension and wrapper, passed the synthetic sphere and required no Python OpenCV, consumer or reference package. The hashes identify local builds only.

| System | Baseline SHA256 | Replacement SHA256 |
|---|---|---|
| Windows MSVC | `244b3b9e9d4e25779189ec58d0f8091dde02c35483fbd212d61f04be6f40c9ac` | `237ee98a1af9f8d235b0bed03e914ceeb60e312b5c3ef3f102434f3a4e87d6e3` |
| Debian 13 GCC under WSL2 | `293e007cb4969deb66de9b27acece7ed60db4ac68bdb61a51bf2dc355c71dc05` | `d9840f8ac637eacfdcaeb1307f6cdd57b2b96ff60bcbd9e08cdf518cc13e22b2` |

A separate Windows test used a local version-only 0.1.1 fixture based on `f1319b7` to exercise pip upgrade behavior. A deliberately inconsistent version failed the runtime probe and was rolled back to the baseline. This provides no evidence about future published version compatibility.

## Encoded original diagnostic

Run `python examples/video_bench.py --lens bare --rate 30000/1001 --frames 120 --start-pts 0 --step 0.25 --backend cuda --encoder h264_nvenc` with `SISU360_ORIGINAL` set to the confirmed bare X4 original. Use a temporary directory outside the source folder. The 1920 × 1080 stereographic view moves linearly from 0° yaw by 0.25° per frame at 90° FOV with zero pitch and roll. Compare with the consumer's original-only `camera.x4_clip` using the same two linear keys at indices 0 and 120, camera hold, Rec.709, no virtual shutter and no audio. The standalone script sends BGR16 through a pipe, verifies the format, frame count and every PTS, then deletes the temporary MP4. The NVENC settings follow the pinned fork's P6 HQ VBR CQ 18 with a 0.48 bit/pixel/frame ceiling. The deployed binary identifies itself as 0.6.8 and its exact revision is unknown.

Windows, same laptop, native code as in `375603e`. Three alternating pairs in order reference first, Sisu360 first, reference first. Some development work was concurrent. The comparison includes a fresh Python process on the Sisu360 side and the legacy tool call from an already running consumer on the other. The legacy tool performed its own verification.

| Path | Wall seconds, in trial order | Median frames/s | Output MiB |
|---|---|---:|---:|
| Legacy NVDEC + NVENC | 13.745, 16.655, 18.164 | 7.21 | 15.18 |
| Sisu360 CUDA + NVENC | 6.763, 6.694, 9.143 | 17.75 | 14.74 |

Sisu360's in-process timer through verification measured 6.002, 5.709 and 8.291 s. Input loop p50 ranged from 21.85 to 29.92 ms and p95 from 39.00 to 85.35 ms. The Python process peaked at 559 MiB excluding the encoder. Each run decoded 240 lens pictures, with no full-surface downloads. Each output frame still crosses the host boundary.

A separate run verified all 120 relative timestamps in both MP4s and compared their decoded BT.709 BGR8 images. Mean absolute error was 1.797 codes, worst frame p95 6, maximum 33, aggregate PSNR 39.91 dB. These are differences between outputs. Neither output is independent ground truth. The observed median time ratio of 2.46 applies only to this short video-only diagnostic. Recheck under isolated load, with actual consumer delivery, world stabilization, seam crossings, identical grading and the audio timeline before any replacement decision.

## Retained-frame projection and allocation

The Windows CUDA build now renders straight into NumPy-owned contiguous arrays. For host views use a stream-ordered allocation when supported. Keep the optional status word just past the aligned end of the image and read it on the projection stream. The non-pool allocation branch still requires hardware validation.

With the same laptop, MSVC 19.44, NVCC 12.8.93, synthetic held frames, 30 warmup and 300 timed instants per process, the median p95 over three runs was as follows. Compare the lens coverage code, pooled GPU storage, then pooling with direct NumPy output. At each step rotate through 360° over 300 instants, pitch 15° × sin(phase), roll 6° × cos(2 × phase), horizontal field 100°, camera hold, BGR8. Four views are separated by 90° yaw. These times exclude decode.

| Synthetic input | View | Before ms | Pool ms | Pool and direct output ms |
|---|---|---:|---:|---:|
| Two 3840 × 3840 HEVC tracks | One 1080p | 4.74 | 2.91 | 2.57 |
| Two 3840 × 3840 HEVC tracks | Four 360p | 3.70 | 1.33 | 1.18 |
| 1664 × 832 H.264 | One 1080p | 4.37 | 2.97 | 2.30 |
| 1664 × 832 H.264 | Four 360p | 4.26 | 1.92 | 1.78 |

Scratch stress checks compared exact outputs from 120 concurrent mixed-depth views. Across 500 serial 1080p views, used pool bytes returned to zero, with peak 6,220,804 bytes and 32 MiB reserved at all four checkpoints. Fifty uncovered-ray failures recovered on the next valid render. The installed GPU regression now checks odd-width output, concurrent calls, coverage failures and recovery on Windows and Linux. Run with `SISU360_TEST_CUDA=1` and an FFmpeg H.264 encoder selected by `SISU360_TEST_ENCODER` (default libx264).

### Real X4 repeat

On Windows compare the `375603e` CUDA build and the optimized build based on `99cc15a`. The old benchmark used camera-relative projections with motion loaded despite requesting `--stabilization world --projection stereographic`. Use the same confirmed pair, 30 warmup and 300 timed frames, moving at 1080p or four 360p views. Alternate before/after, after/before, before/after in fresh processes. No concurrent builds or media jobs. Each row gives the throughput range and medians across the three p50 and p95 measurements. No full input downloads or extra decodes were detected.

| Input and work | Before instants/s | After instants/s | Before p95 ms | After p95 ms | Render p50 ms before → after | Peak process MiB before → after |
|---|---:|---:|---:|---:|---:|---:|
| Original moving | 39.53–43.72 | 39.46–50.90 | 36.02 | 29.62 | 7.23 → 5.21 | 542 → 572 |
| Original four | 42.73–44.74 | 55.21–57.18 | 32.51 | 23.42 | 6.59 → 2.06 | 536 → 568 |
| LRV moving | 275.35–306.24 | 551.36–585.78 | 3.84 | 2.06 | 3.25 → 1.55 | 188 → 218 |
| LRV four | 280.99–302.69 | 725.07–810.46 | 3.99 | 1.54 | 3.11 → 1.06 | 185 → 214 |

The four-view and LRV improvements exceeded the spread, with about 30 MiB extra peak working set. Retain the change for these cases. The original moving ranges overlap. One optimized run reached 37.87 ms p95, above the 33.3 ms preview target. Its median decode time alone was 16.77 ms. Repeating the 96-view lens coverage comparison per source still gave p99 0 and maximum 1. These runs exclude audio, encoding and desktop display. The experimental world-view discrepancy remains a separate quality blocker.

### Corrected world-view repeat

Run `examples/bench.py` from `bd68715` with the same Windows CUDA builds (`375603e` and `72a0ec7`), motion data and paired order as in the camera-relative repeat. Pass `--stabilization world --projection stereographic --warmup 30 --frames 300 --json` and either `--pattern moving --width 1920` or `--analysis --width 640`. Check the decoded track count including warmup (660 or 330), no extra decode, no full input download and completion in every run. Results describe synchronous output to NumPy. Both wheels predate the later X4 gyro fit changes.

| Input and work | Before instants/s | After instants/s | Median run p95 ms before → after | Render p50 ms before → after | Peak process MiB before → after |
|---|---:|---:|---:|---:|---:|
| Original moving | 35.59–40.63 | 46.14–51.06 | 40.11 → 26.61 | 9.53 → 4.51 | 541 → 572 |
| Original four | 40.95–44.04 | 52.85–55.97 | 33.00 → 23.29 | 7.36 → 2.43 | 536 → 568 |
| LRV moving | 197.37–267.51 | 334.17–476.80 | 5.57 → 2.53 | 4.67 → 1.97 | 187 → 218 |
| LRV four | 204.07–280.64 | 506.91–662.09 | 5.41 → 2.26 | 4.26 → 1.64 | 184 → 214 |

The optimized original moving p95 values were 26.61, 26.06 and 31.32 ms. Median decode times were 15.42, 15.00 and 15.87 ms. The throughput ranges separated for each workload. LRV timings varied substantially. These are development measurements comparing two Sisu360 builds on one pair. They exclude UI, audio and encoding. Independent horizon accuracy and application delivery remain open.

## Gyro fit under acceleration

A 76-second analytic pan with independent pitch and roll, a 0.004 rad/s offset on each axis and sustained 0.05 g sinusoidal accelerations exposed a failure in the original estimator. It interpreted part of the acceleration as a precisely measurable drift. Maximum forward-axis error reached 25.7° in a local sweep. Only refine the prior using measured force scatter if the weighted RMS deviation in magnitude stays within the 5 mg noise floor. The force residual still limits individual outliers. Compare 60, 120 and 240 s windows to avoid losing sensitivity across the short final partial window. The 120 s window reduced peak error on this track to 2.8° and preserved the existing 300 s clean rotation test. The regression checks a 3° forward-direction bound for this trajectory only. This is separate from the stricter horizon and moving-quality gates.

Stress cases with other periodic accelerations still have substantial drift. For example, with 0.65 rad amplitude pitch and roll and slow panning, forward error reached about 22° over five minutes. Gravity does not identify absolute yaw. More refinement passes alone increased errors in noisy cases.

Repeating the 12-frame original reference comparisons at indices 0, 1134 and 2257 gave world MAE 8.058, 12.097 and 20.543. Lowest frame correlation by interval was 0.9704, 0.6049 and 0.3820 respectively. These improve on the earlier world results but still diverge. Camera heading at index 0 gave 8.017 MAE on the original. World at index 0 on the proxy gave 5.561. At the same initial index, camera-relative views at +90°, −90° and 180° gave MAE 2.341, 2.549 and 2.074, with worst frame p95 8, 8 and 7 codes respectively. These results include H.264 compression. Compare moving seam crossings before tuning the fixed blend.

## Local camera checks on both systems

On the same RTX A1000 laptop, Windows MSVC and Debian GCC under WSL2 ran both CPU and CUDA wheels. Use a CUDA wheel, set `SISU360_TEST_CUDA=1`, `SISU360_ORIGINAL`, `SISU360_PROXY` and `SISU360_MAX` for confirmed 30000/1001 fixtures and run `python -m pytest -q -k local tests/test_inspect.py tests/test_orientation.py tests/test_max.py tests/test_camera_gpu.py`. Each platform passed six tests. The Linux media test used three individual read-only mounts and no network. No input was incorporated in the image.

Each parity test uses independent NVDEC sources with downloaded CPU or device-resident CUDA projection. At start, middle and last covered frame compare four horizontal directions, two poles and two seam views per hold. The initial 240 BGR8 image comparisons per platform covered all X4 holds and MAX camera and world. Extending MAX to include heading and FPV brought the total to 288 per platform. All matched to within one code. The comparison includes retained image use after closing the decoder. This does not measure optical quality or cross-platform bit identity.

## Clean CPU and CUDA replacement trial

Export tracked files from `01c48c8` to an empty directory on both systems. Configure, build, run CTest and install `release` and `cuda-release` separately. Use GPU tests with native architecture 86, MSVC 19.44 with NVCC 12.8 on Windows and GCC 14.2 with NVCC 13.1 on Debian 13 under WSL2. Run `tests/check_install.py` against each prefix to require the OpenCV path, the explicitly disabled path and rejection when required but disabled. Build each Python 3.13 wheel from these sources and run the installed sphere and pytest suite. Both CUDA installations passed 152 tests with seven optional skips. The [manual compiler run](https://github.com/rippe77/Sisu360/actions/runs/53049260570) passed four CPU jobs and the optional CUDA compilation steps. GPU execution was local.

| System | CPU wheel SHA256 | CUDA wheel SHA256 |
|---|---|---|
| Windows | `072599a1c54c1464b0c0ec8c9e3b551ad5717ad1cdae770ba03f61baa352c6a6` | `5a130aab8005cb31d501ab0c417dddaaac24ef3b9889545234d1eb6368f02e83` |
| Debian | `41f2887f485bb5c76a045f122f388f6e14536c4a179020b7c9fbf811fd0d43bf` | `4a012f8734972045057cc4117cf573c6aba648a3cbb1f28df2a123ede85a0906` |

On each system pass the CUDA wheel as candidate, CPU wheel as previous and NumPy 2.6.0 to `tests/check_wheel.py`. The offline CPU → CUDA → CPU replacement, removal, fresh CUDA installation and removal all passed. Both builds carry version 0.1.0. The sphere checks run on CPU. CUDA execution was tested separately above. No cross-version or historical project qualification follows from this rehearsal.

## CUDA event diagnostics

Use a fresh CUDA process with `examples/bench.py --backend cuda --gpu-profile --json`, adding the original path and the same options as the corrected world repeat. Run without profiling to measure throughput. Profiling adds timing events and synchronization. It sums event intervals across views at each requested instant. The lens flag is a four-byte coverage check per native dual-lens view. The output interval includes host staging and submission gaps for pageable NumPy storage. The pool counters describe lifetime peaks on the current pool, including warmup and any other users. They exclude NVDEC surfaces and other allocations outside the pool. Without memory pool support the counters are unavailable.

Windows MSVC, RTX A1000, one diagnostic run per configuration, 30 warmup and 300 timed world requests. Each cell gives p50 / p95 in milliseconds. Decode is wall time. The other three columns use CUDA events.

| X4 input and work | Decode | Projection | Lens flag | Host output |
|---|---:|---:|---:|---:|
| Original moving 1080p | 15.26 / 22.55 | 0.56 / 0.79 | 0.035 / 0.124 | 5.05 / 7.36 |
| Original four 360p | 15.26 / 19.92 | 0.43 / 0.57 | 0.144 / 0.345 | 1.09 / 1.52 |
| LRV moving 1080p | 0.11 / 0.17 | 0.53 / 0.58 | 0.014 / 0.015 | 1.17 / 1.35 |
| LRV four 360p | 0.14 / 0.25 | 0.27 / 0.29 | 0.052 / 0.077 | 0.91 / 1.02 |

The timed host output totaled 1,866,240,000 bytes for 1080p or 829,440,000 bytes for four 360p views. The largest projection request and measured pool use were 6,220,804 or 691,204 bytes respectively. Each pool reserved 32 MiB at peak. No full input downloads or extra decodes occurred. The original decode cost and host output intervals merit investigation before changing projection arithmetic. The difference between equal-size output intervals on original and proxy is one reason to avoid treating these timings as raw bandwidth.

## Inertial stress sweep

Build the optional diagnostic with `cmake --build --preset release --target imu_stress` and run `build/release/imu_stress` (add `.exe` on Windows). The program emits CSV to standard output. It tests analytic motion at 200 Hz across durations of 76, 180 and 300 seconds, two tilt amplitudes, positive, reversed and zero bias vectors, and five acceleration or speed profiles. Compare nearest-rank p95 and worst error over all samples. Horizon is the residual angle of the true vertical after applying the estimate. Forward is the error in the optical axis. Keep the synthetic regressions in CTest separate from these stress diagnostics.

MSVC and GCC completed all 90 cases. The largest horizon error was 2.007° (76 seconds, 0.65 rad amplitude, reversed bias, sensor-relative sinusoidal forces). World-relative periodic acceleration at 300 seconds and 0.2 rad amplitude with reversed bias produced 164.83° p95 and 179.58° maximum forward error, despite 0.68° p95 horizon error. A level horizon can coexist with severe yaw drift. Do not rely on this estimator for sustained world-space framing.

A local experiment fitted a two-lag recurrence to sensor-axis residuals. The 300-second, 0.65 rad positive-bias periodic case improved from about 22.3° to 1°. A weak additional 0.005 g harmonic on the 0.2 rad case worsened the error from about 3° to 7°, and world-relative acceleration remained unresolved. Retain the current estimator pending evidence on broader motion and independent heading references.

## Five paired video-only runs

Repeat the [encoded original diagnostic](#encoded-original-diagnostic) with the Windows `6cbcb6f` CUDA build, SisuCutAI `fb62de6` and the same deployed reference. Use the same 120-frame camera-relative X4 shot, 1080p stereographic, 0.25° yaw step, H.264 NVENC and no audio. Alternate execution order, one process at a time, with no builds running. Use a previously accessed source, new process per invocation and no OS cache flush. Each reference time covers the legacy call from a running consumer. Each Sisu360 time includes Python startup and verification.

| First | Reference s | Sisu360 s | Saved s | Paired ratio |
|---|---:|---:|---:|---:|
| Reference | 11.584 | 5.654 | 5.930 | 2.049 |
| Sisu360 | 10.497 | 5.403 | 5.094 | 1.943 |
| Reference | 10.001 | 5.681 | 4.320 | 1.760 |
| Sisu360 | 10.525 | 5.433 | 5.092 | 1.937 |
| Reference | 10.276 | 5.614 | 4.662 | 1.830 |

Median paired ratio 1.94, range 1.76–2.05. Median saving 5.092 seconds. Peak Sisu360 parent memory was 590 MiB rounded up. Each run decoded 240 lens pictures, with zero full input downloads. The Python process delivered 21.12–22.21 verified frames per wall second including startup. A separate decoded comparison of all 120 frames gave MAE 1.7972, worst frame p95 6, maximum 33 and PSNR 39.91 dB. The results confirm an advantage for this short video-only workload. Cold file access, audio, stabilization, matched in-application execution and independent quality remain open.

## Overlapping decoder work and reusing output

With separate FFmpeg demuxers and decoders, the two X4 lens streams can advance independently until the PTS check. An instrumented Windows trial of four 360p views spent about 14.5 ms per pair submitting packets and 0.83 ms demuxing. Discarding unrelated streams reduced payload delivered by the demuxers from 581 to 290 MiB in 330 instants. It did not consistently improve speed. These counts do not measure disk traffic. With the two decoders overlapping, the median decode interval fell from 15.15 to 7.20 ms. Keep only the overlap on the two-track CUDA path. A single future limits overlap to one request. A deferred launch can still run serially.

Repeat the [corrected world workload](#corrected-world-view-repeat) on Windows MSVC 19.44, CUDA 12.8, driver 621.47, RTX A1000 Laptop 6 GB. Use `examples/bench.py` from `c88194e` with `--backend cuda --lens bare`, one process per run and the original or its verified LRV. Use BGR8, three repetitions in rotated order, 30 warmup and 300 timed instants each. Compare the installed serial `6cbcb6f` build and `c88194e` with and without `--reuse-output`. The LRV uses a single decoder. The latency column gives the median of the three run p95 values.

| Input | Allocation and decode | Instants/s | p95 ms | Peak process MiB |
|---|---|---:|---:|---:|
| Original moving 1080p | Fresh, serial | 47.02–52.01 | 25.42 | 571 |
| Original moving 1080p | Fresh, parallel | 78.43–91.66 | 15.77 | 572 |
| Original moving 1080p | Reused, parallel | 97.96–103.53 | 13.50 | 572 |
| Original four 360p | Fresh, serial | 44.60–55.40 | 24.09 | 567 |
| Original four 360p | Fresh, parallel | 95.51–101.97 | 13.96 | 568 |
| Original four 360p | Reused, parallel | 103.78–105.08 | 12.87 | 568 |
| LRV moving 1080p | Fresh | 449.81–499.08 | 2.45 | 218 |
| LRV moving 1080p | Reused | 660.00–752.16 | 1.78 | 218 |
| LRV four 360p | Fresh | 547.17–658.19 | 2.15 | 215 |
| LRV four 360p | Reused | 897.76–995.12 | 1.33 | 216 |

All timed runs completed with exactly 660 or 330 track frames including warmup, zero render decodes and zero full input downloads. The original moving p95 values with reuse were 13.01, 13.50 and 13.99 ms. These timings end at delivery in host memory. No display, encoding, audio or reference renderer is included. Experimental world alignment remains unqualified. The installed Windows and Linux CUDA builds passed the paired synthetic seek, error recovery and output identity tests, seven CTests, the independent OpenCV consumer and six local camera tests each.

### Synthetic host memory trial

On the same Windows MSVC / NVCC laptop, project a synthetic H.264
512 × 256 test pattern with an artificial packed pair of lenses. Change
yaw by one degree per frame. Use BGR8 output, start with 12 warmup frames
and repeat each scenario three times with the mode order shuffled.
Entries show the median of the runs' render time p50 / p95 in milliseconds.
Timing covers delivery of the full set of views and excludes decoding.
Measure host reuse through `Frame.render_into`. Compare with the default
`Frame.render_views` and an isolated experiment registering the same output
arrays with the CUDA driver once per run. Registration and unregistration
are outside the measurement. The experimental locked total is capped at
32 MiB. The library never pins caller arrays.

| Workload | Frames per run | Fresh | Reused | Reused and pinned |
|---|---:|---:|---:|---:|
| 4 × 640 × 360 | 76 | 0.738 / 0.909 | 0.747 / 0.912 | 0.533 / 0.608 |
| 1 × 1920 × 1080 | 76 | 1.531 / 1.679 | 0.938 / 0.992 | 0.855 / 0.906 |
| 4 × 1920 × 1080 | 36 | 16.056 / 17.776 | 8.575 / 9.656 | 3.949 / 4.246 |
| 1 × 3840 × 2160 | 36 | 18.687 / 22.803 | 7.575 / 8.668 | 3.421 / 3.762 |

The 4K p95 ranges were 19.916–33.739 ms fresh and 3.910–10.423 ms
reused. The four-view 1080p ranges were 17.413–19.243 ms fresh and
4.656–12.241 ms reused. The smaller workloads had overlapping ranges.
A separate CUDA event run put median 4K host delivery at 13.449 ms fresh,
6.260 ms reused and 2.030 ms pinned. These short synthetic diagnostics
motivate an explicit option for large outputs. Host registration needs
an independent lifetime and resource limit design before use in the library.

## Sequential work and reopened random seeks

For one diagnostic repeat of the Windows four-view world workload above, use `c88194e` without output reuse. Set `OMP_NUM_THREADS=6` and add `--seek-seed 43 --seeks 30`. Each backend gets the same 30 random times. Reopen the source for each seek and include motion loading. Do not clear the OS file cache. Each row includes 30 initial and 300 timed sequential instants followed by 30 separate open, seek and render measurements. Some background build and synthetic work overlapped the last CPU random requests. Recheck under isolated load before interpreting CPU tail latency.

| Source | Backend | Sets/s | Sequential p50 / p95 ms | Peak MiB | Full input downloads during sequential work | Random total p50 / p95 ms | Random open / seek / render p50 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | CPU | 4.50 | 213 / 316 | 625 | 0 | 4588 / 7510 | 110 / 4276 / 188 |
| Original | NVDEC + CPU | 4.23 | 237 / 283 | 622 | 660 | 722 / 1202 | 99 / 453 / 168 |
| Original | CUDA | 96.68 | 10.00 / 14.32 | 568 | 0 | 431 / 561 | 130 / 308 / 6 |
| LRV | CPU | 5.98 | 163 / 234 | 78 | 0 | 442 / 502 | 191 / 79 / 160 |
| LRV | NVDEC + CPU | 6.28 | 162 / 197 | 192 | 330 | 336 / 366 | 135 / 39 / 159 |
| LRV | CUDA | 637.51 | 1.48 / 2.28 | 216 | 0 | 110 / 317 | 66 / 44 / 3 |

Each original path decoded 694 track frames across the random requests and each LRV path decoded 347, about 11.6 instants per random request. Four renders needed zero additional decodes. Component medians need not sum to the median total. Selection and opening dominate random CUDA delivery. Compare reusing the source, grouping requests by presentation time and bounded sequential lookahead before caching images. A fast preview does not predict random access latency.

## Paired repeat with decoder overlap and output reuse

Use the [five-pair video protocol](#five-paired-video-only-runs) and `examples/video_bench.py --reuse-output` with the Windows `a0652f4` CUDA build, the same deployed reframe360 tool and the SisuCutAI `fb62de6` legacy clip call. Each invocation verifies 120 native 1080p camera-relative frames through H.264 NVENC. This is a previously accessed original without an OS cache flush. Keep the slower first pair in the results.

| First | Reference s | Sisu360 s | Saved s | Paired ratio |
|---|---:|---:|---:|---:|
| Reference | 13.884 | 8.265 | 5.619 | 1.680 |
| Sisu360 | 10.478 | 4.363 | 6.115 | 2.402 |
| Reference | 11.329 | 4.507 | 6.822 | 2.514 |
| Sisu360 | 10.188 | 4.510 | 5.678 | 2.259 |
| Reference | 10.843 | 4.456 | 6.387 | 2.433 |

Median paired ratio 2.40, median saving 6.115 seconds. Throughput through verification including startup was 14.52–27.51 fps. The Sisu360 process peaked below 578 MiB. All five runs decoded 240 lens pictures, with no full-picture downloads. An additional paired decode check of all 120 images gave MAE 1.7972, worst frame p95 6, maximum 33 and PSNR 39.91 dB, unchanged at the reported precision. The timed comparison predates chroma siting changes. No audio, stabilization, full consumer edit or independent quality sign-off is included.

## Chroma sample positions

The earlier kernel assumed that the chroma origin was half a luma pixel to the right and down. Six of nine synthetic position tests failed before correction, with a worst BGR8 error of 34 codes on a striped chart. The first sampled frames on both X4 original tracks, the X4 LRV and both MAX strips report left siting. This puts the first chroma sample at (0, 0.5) in luma coordinates.

Run `python -m pytest -q tests/test_chroma.py` with FFmpeg and ffprobe. The independent BT.709 calculation works from decoded YUV, so it excludes encoder quantization. It checks all six H.264 positions and a midstream sequence change, with one BGR8 code of tolerance. Y4M covers JPEG, MPEG-2 and 10-bit unspecified siting. Set `SISU360_TEST_CUDA=1` for both NVDEC paths and additionally `SISU360_TEST_NVENC=1` for the six HEVC Main10 cases. Display conversion and camera grading need separate tests.

Windows MSVC with CUDA 12.8 passed all eleven chroma tests including Main10. Linux GCC under WSL2 with CUDA 13.1 passed ten with Main10 encoding disabled. Both passed the nine local camera tests including host and device comparisons at the first, middle and last covered instants on an X4 pair at each rate and one MAX original.

## Post-correction video comparison

Repeat the [same five pairs](#paired-repeat-with-decoder-overlap-and-output-reuse) with Windows CUDA `31c665b` and SisuCutAI `58c5b47`. Keep the camera-relative trajectory, 120 original frames at 30000/1001, 1080p H.264 NVENC and output reuse. Alternate order on a previously accessed source. Include startup and verification.

| First | Reference s | Sisu360 s | Saved s | Paired ratio |
|---|---:|---:|---:|---:|
| Reference | 15.439 | 4.818 | 10.621 | 3.204 |
| Sisu360 | 11.295 | 4.496 | 6.799 | 2.512 |
| Reference | 10.325 | 4.471 | 5.854 | 2.309 |
| Sisu360 | 13.357 | 4.723 | 8.634 | 2.828 |
| Reference | 14.604 | 4.434 | 10.170 | 3.294 |

Median paired ratio 2.83, median saving 8.634 seconds. Sisu360 delivered 24.91–27.06 fps through verification and used less than 578 MiB peak parent RSS. All five runs reported 240 lens pictures and zero full-input downloads. Reference timings varied substantially. The Sisu360 times overlap those before the correction, so the change in ratios cannot establish a performance gain from chroma handling.

An additional verification pair gave BGR8 MAE 1.7964, worst frame p95 6 codes, maximum 31 and PSNR 39.92 dB. The minimum per-frame correlation sampled every 23rd channel value was 0.99234. This is a relative check against encoded reference frames. It does not qualify audio, motion compensation, a full edit or absolute quality.

## Moving seam and wrap comparisons

Use Windows `31c665b` with the same X4 original and deployed reframe360 tool. Compare direct CUDA output with decoded 640 × 360 NVENC reference clips at 90° stereographic FOV, pitch and roll zero. In `examples/compare.py`, use `--moving` and `SISU360_VIEWS` for 60 consecutive frames from PTS 0. Increase yaw by 0.25° per frame and wrap to [−180°, 180°). Use linear reference keys. The tile statistic is the highest mean absolute error across frames and a 4 × 4 grid. The temporal statistic compares successive changes, excluding the first frame.

| Hold | Initial yaw | MAE | Worst frame p95 | Peak | Worst tile | Temporal MAE | Worst temporal p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Camera | 82.5° | 2.749 | 8 | 51 | 4.33 | 3.645 | 11 |
| Camera | −97.5° | 2.928 | 9 | 84 | 6.62 | 3.946 | 12 |
| Camera | 172.5° | 2.368 | 7 | 50 | 4.06 | 3.133 | 9 |
| World | 82.5° | 6.935 | 31 | 146 | 17.74 | 9.970 | 44 |
| World | −97.5° | 5.708 | 24 | 146 | 15.61 | 8.176 | 34 |
| World | 172.5° | 5.839 | 29 | 174 | 18.17 | 8.334 | 42 |

On a second X4 original at 24/1, compare three fixed forward views of 12 frames starting at frame indices 0, 24 and 72. Camera-relative MAE was 1.981, 1.891 and 1.917 with worst frame p95 6 across all three. World MAE was 6.200, 5.804 and 6.048 with worst frame p95 27 and a peak of 200. Neither comparison establishes which renderer is closer to physical motion.

For the 30000/1001 pair, running `examples/imu_drift.py --backend cuda --lens bare --frames 41 --stride 6` from the start and again over the last 241 frames yielded 0/40 and 4/40 accepted intervals on both the original and LRV. This cannot measure cumulative drift. Keep the tests for motion consistency and endpoint closure. Seek stationary landmarks on a different recording.

## Independent motion checks in quieter intervals

On Windows with `5552be1`, screen the 71 accepted 30000/1001 pairs using original gyro and accelerometer records. For each of the 66 long enough to sample, rank 8.5-second windows starting on whole seconds by angular speed RMS in degrees/s plus 100 times the RMS deviation of specific force magnitude from 1 g. Select one interval per recording and take the three lowest scores. This intentionally selects quiet motion and cannot represent general movement.

Run `examples/imu_drift.py --backend cuda --lens bare --frames 41 --stride 6 --start-pts T` and repeat with `--proxy`. On the quietest interval both sources passed all 40 steps. Over 8.008 seconds the original gave estimated net yaw 0.225°, tilt 0.108° and discrepancy from a direct endpoint match 0.121°. The LRV gave 0.270°, 0.073° and 0.132° respectively. The other intervals passed only 25/40 and 39/40 on original, 24/40 and 39/40 on proxy, so they give no net estimates. Scene motion, projection, translation and tracking error can bias this independent check. It cannot certify absolute yaw, sensor lag or a level horizon.

## Optional luma interpolation

Set `view.interpolation = "cubic"` in C++ or pass `interpolation="cubic"` to Python `View`. In `examples/bench.py`, `compare.py` and `video_bench.py` use `--interpolation cubic`. The default remains bilinear. Both paths use the same chroma location and bilinear chroma. Rebuild C++ dependants for the new trailing field. Include `pixel_revision` and the selected interpolation in consumer cache keys. Invalidate pre-revision entries.

On the synthetic 10-bit 33-cycle sinusoid sampled halfway between 256 columns, mean absolute luma error was 17.518 codes with bilinear and 2.082 with cubic. A cubic kernel can overshoot high-contrast edges. The tests cover the half-sample weights, clipping, wrap, sensor and EAC face boundaries, 8/10-bit inputs and 8/16-bit outputs. The Windows Main10 synthetic device test gave p99 zero and maximum 1 BGR8 code or 4 BGR16 codes across four projections and both filters. The test uses identical decoded NVDEC inputs. Linux CTest also passed the H.264 host and device tests.

On the confirmed 30000/1001 X4 pair under Windows CUDA, run three pairs of 30 warmup and 300 timed frames in alternating order. Use world stabilization, stereographic projection, BGR8, output reuse and six OpenMP threads. Moving means one 1920 × 1080 view advancing one degree per instant. Analysis means four fixed 640 × 360 scout views. Each rate counts complete instants, including sequential decode, projection and host delivery. Latency columns report the median across runs. Memory is the maximum parent process RSS. All runs had zero full-input downloads and zero extra decodes to render more views.

| Source | Workload | Filter | Instants/s range | Render p50 ms | Total p95 ms | Peak MiB |
|---|---|---|---:|---:|---:|---:|
| Original | Moving | Bilinear | 100.24–105.87 | 2.32 | 13.02 | 571.84 |
| Original | Moving | Cubic | 102.14–103.35 | 2.38 | 13.39 | 571.91 |
| Original | Analysis | Bilinear | 107.56–109.99 | 1.99 | 12.29 | 568.50 |
| Original | Analysis | Cubic | 105.63–108.18 | 2.03 | 12.52 | 569.00 |
| LRV | Moving | Bilinear | 741.03–752.88 | 1.18 | 1.48 | 218.52 |
| LRV | Moving | Cubic | 663.08–688.55 | 1.31 | 1.76 | 218.21 |
| LRV | Analysis | Bilinear | 979.04–1017.01 | 0.86 | 1.11 | 214.88 |
| LRV | Analysis | Cubic | 943.64–959.56 | 0.91 | 1.13 | 215.10 |

The original's ranges overlap. The LRV clearly exposes the higher projection cost. These results exclude UI, encoding, audio and cold starts.

On the [encoded 1080p camera shot](#post-correction-video-comparison), cubic gave MAE 1.7575, worst frame p95 6, maximum 27 and PSNR 40.19 dB. The [three moving 640 × 360 camera comparisons](#moving-seam-and-wrap-comparisons) went the other way. Cubic gave MAE 2.900, 3.081 and 2.448, worst frame p95 9, 10 and 7 and temporal MAE 3.884, 4.187 and 3.262. Those reference clips include scaling and compression. Do not equate closeness to the encoded clip with sharper or more accurate details. Keep bilinear as default and assess aliasing and ringing separately before selecting a filter for delivery.

## Bounded video decode overlap

A local Windows experiment with the `1c707f6` CUDA wheel compared an external FFmpeg encoder and a temporary in-process PyAV 19.1.0 encoder using the same H.264 NVENC settings. Use the same 120-frame original as the [camera video comparison](#post-correction-video-comparison), BGR16, bilinear filtering and one reusable output. Time source open through MP4 closure, excluding imports and independent verification. Each variant submitted the first seek to one worker. Sequential variants advanced on the calling thread. Prefetch variants submitted just one next frame before rendering the current one. Reverse the order of the four variants on even rounds. No other local build or camera work ran during these rounds.

| Round | FFmpeg s | PyAV s | FFmpeg prefetch s | PyAV prefetch s |
|---|---:|---:|---:|---:|
| 1 | 1.8768 | 3.1277 | 2.2443 | 2.4105 |
| 2 | 2.9057 | 3.1467 | 2.3004 | 2.3979 |
| 3 | 3.3688 | 3.1847 | 2.2946 | 2.5731 |
| 4 | 2.6060 | 3.1870 | 2.3262 | 2.4976 |
| 5 | 2.6899 | 3.1449 | 2.3043 | 2.5399 |
| Median | 2.6899 | 3.1467 | 2.3004 | 2.4976 |

All 20 files passed frame count, timestamp, format and color checks and produced identical full decoded YUV420P frame checksums. Every source decoded 240 lens pictures without a full-frame download. Prefetch improved four of five FFmpeg rounds and every PyAV round. The fastest individual FFmpeg run was sequential. Keep the option explicit. The PyAV experiment used Main profile explicitly and borrowed the BGR48LE array only through synchronous conversion, then submitted a separate YUV420P frame. The in-process variant still moved rendered images to host and did not outperform the prefetched external pipeline. Avoid adding a required dependency. Measure a separate device-input path before choosing an application encoder.

The checked-in `examples/video_bench.py --prefetch` performs the first seek on the calling thread. It reports wait including queue submission separately from render and write. The reader is joined before source close. No extra read follows the requested final frame.

## Prefetched video versus reframe360

Repeat the [post-correction test](#post-correction-video-comparison) on Windows using the `1c707f6` CUDA wheel with `examples/video_bench.py --prefetch --reuse-output`. Keep the same bilinear 120-frame camera trajectory, 1080p H.264 NVENC settings and verification. Include startup. The source had been accessed previously.

| First | Reference s | Sisu360 s | Saved s | Paired ratio |
|---|---:|---:|---:|---:|
| Reference | 10.238 | 4.279 | 5.959 | 2.393 |
| Sisu360 | 11.200 | 4.550 | 6.650 | 2.462 |
| Reference | 9.702 | 4.360 | 5.342 | 2.225 |
| Sisu360 | 10.159 | 4.206 | 5.953 | 2.415 |
| Reference | 10.485 | 4.360 | 6.125 | 2.405 |

Median paired ratio 2.40 and median saving 5.959 seconds. The absolute Sisu360 times improved over the earlier median but reference times were lower too. With verification and startup, throughput was 26.37–28.53 fps. Peak parent RSS stayed below 579 MiB and the frame counts were unchanged, with zero full-input downloads. A separate decoded comparison produced MAE 1.7964, worst frame p95 6, maximum 29 and PSNR 39.92 dB. Audio, stabilized delivery, UI preview and complete consumer export remain outside this result.

## Synthetic projection and shutter rounding

The [fork generators](../tests/reference/reframe360-9695556.md#regenerate-the-synthetic-golden-vectors)
ran in a disposable archive of `9695556` with Blood 0.0.24. All six
generators passed. Regeneration preserved the original orientation,
seam and MAX vectors. The new controls cover 544 shutter samples, 36
lens sizes, 34,080 pairs of nearest seam samples and 38 RGB48 scanlines
crossing the two seams. The MAX checks add 32 images at cube edges
and face centres on both sides of the five-pixels-per-degree cutoff.
These use synthetic geometry and colors.

The portable Windows clang-cl 22.1.8 Release build passed. A separate
build on an AVX2-capable host with `/arch:AVX2` failed two of nine tests.
The first failed projection checksum was at yaw −90°, row 2. A shutter
test also selected a different source frame. Rebuilding just the four
reference translation units with `/clang:-ffp-contract=off` fixed both
failures in that same build. MSVC 19.44 passed all nine tests at its
default floating-point settings with AVX2 enabled. The project keeps its
portable architecture baseline.

To repeat the compiler check, use a fresh Ninja build in a Windows
developer shell on hardware with AVX2 and the usual FFmpeg SDK.

```powershell
cmake -S . -B build/clang-avx2 -G Ninja -DCMAKE_CXX_COMPILER=clang-cl -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_INIT=/arch:AVX2"
cmake --build build/clang-avx2
ctest --test-dir build/clang-avx2 --output-on-failure
```

The GCC and Linux Clang rules already use `-ffp-contract=off` on these
files. Both Windows and WSL2 Linux NVCC builds kept `--fmad=false` on
the reference cells. Each passed all twelve CTests, including the
same synthetic grid checks on CPU and CUDA. The extra upload occurs
only in GPU tests, outside the transfer profiling commands.

## Initial NVDEC format rejection

The [optional GPU tests](../tests/test_decode_gpu.py) use FFmpeg 9.1
with a 10-bit libx264 encoder. On the RTX A1000 Laptop GPU on Windows
and WSL2 Linux, FFmpeg lists NVDEC for H.264 but the decoder rejects
the High 10 format at the first packet. The old automatic route failed
all four Windows controls. The new route checks for FFmpeg withdrawing
the CUDA format during initial negotiation. It retries the request using
software decoding, including the first lens if the second lens failed.

The four cases cover an equirectangular stream and a paired input with
an 8-bit first lens and a High 10 second lens. Start with either the
first frame or a seek between frames. The requested picture, following
picture and backward seek to the beginning all matched CPU PTS and
BGR16 pixels on both platforms. Explicit NVDEC and CUDA still failed
on the unsupported format. Damaged packets in a supported two-track
input raised errors on the initial seek and after a successful read,
with no switch to CPU. This is a decoder capability test on synthetic
inputs. Hardware accepting the profile skips this rejection case.

## Repeatable transfer and fallback checks

Run CTest with `SISU360_GPU_TESTS=ON` first. The GPU contract executable accepts `nvdec`, `host` and `device` for one workload per profiler process. With Nsight Systems 2026.5.2 on Linux and the CUDA Release build, run from the project root in a fresh local trace directory as follows.

```sh
traces=$(mktemp -d)
for mode in nvdec host device; do
  nsys profile --trace=cuda --sample=none --cpuctxsw=none --output="$traces/$mode" \
    build/cuda-release/gpu_contract build/cuda-release/synthetic-360.mp4 "$mode"
  nsys export -t sqlite -o "$traces/$mode.sqlite" "$traces/$mode.nsys-rep"
done
python tests/check_transfers.py "$traces"
```

The check reads SQLite exports in read-only mode. On this Linux driver and profiler the device-output mode executed 12 projection kernels and no D2H copies. Host-output CUDA executed 12 projections and downloaded 12 × 172,800 bytes. NVDEC with CPU projection downloaded the 131,072-byte and 65,536-byte planes 12 times each. These agree with the [original transfer trace](#gpu-ownership-and-transfers). The test isolates a stitched input. A native dual-fisheye projection has an additional four-byte lens coverage check. Keep traces local. The three workloads also ran on Windows, where transfer counts were not independently profiled.

On a CPU wheel without an NVIDIA device, set `SISU360_TEST_NO_DRIVER=1` and run `python -m pytest -q tests/test_driverless.py`. The driverless Debian 13 container verified CPU output, explicit fallback reporting and matching pixels for `auto`, device creation failure for mandatory NVDEC and an explicit build error for mandatory CUDA. This does not make the CUDA binary loadable without its driver.

## Peak live CUDA allocations

With `4e97c9c` on Debian 13 under WSL2, add `--cuda-memory-usage=true` to each Nsight profile command above. Export each SQLite database and run `python tests/check_transfers.py --memory "$traces"`. Use fresh traces covering the entire process on a single GPU. The optional check reconstructs simultaneous live allocations in event order, matching each device pointer or array handle to its release in the same process, context and memory kind. It rejects missing events, double allocations, unbalanced releases and incomplete lifetimes that can be detected this way.

| Synthetic 512 × 256 source | Peak live device and array bytes | Full decoded frame downloads |
|---|---:|---:|
| NVDEC to CPU | 2,555,904 | 12 |
| CUDA to host | 2,728,704 | 0 |
| CUDA to device | 2,728,704 | 0 |

The difference is exactly one packed 320 × 180 BGR8 output. The host path allocated and released the output 12 times at a reused address. The device path held one allocation throughout. These counts cover CUDA device and array events reported by Nsight. Driver internals, static allocations, unused pool reservations, unreported decoder storage and host memory are outside the total. Measure timing separately with tracing disabled.

## Profile gate verification

On `4e97c9c`, MSVC CPU passed 232 Python checks with 29 skips. On Debian 13 under WSL2, GCC CPU with the driverless check passed 242 with 19 skips. Both CPU CTest builds and the Linux sanitizer build passed four tests each. Each installed CUDA wheel passed 250 synthetic Python tests with 11 skips, followed by nine local X4 and MAX checks. Both CUDA builds passed seven CTests. The independent installed OpenCV consumer returned PTS 0, two views, one picture decoded and gray mean 34.4469 on both systems. The Windows installed SisuCutAI bridge and preview tests passed 31 checks. See [the full header inventory](support.md#x4-evidence) for the distinction between paired metadata and pixel evidence.

The subsequent nine allocation tests passed locally on Windows and Linux. [Manual run 53061714772](https://github.com/rippe77/Sisu360/actions/runs/53061714772) on `916a02e` passed GCC, Clang, MSVC and clang-cl with CUDA compilation requested on the primary pair. GPU execution was local. The optional hosted GPU job was skipped.

## Moving CUDA views from 360p to 2160p

Windows x64, MSVC 19.44, NVCC 12.8, FFmpeg 8.1.4, RTX A1000 Laptop 6 GB, installed wheel from `4e97c9c`. Use the same previously accessed 30000/1001 bare X4 pair with each configuration in a fresh process. Vary width across 640, 1280, 1920 and 3840 and views across 1, 2 and 4. Repeat with `--proxy` and the matching LRV. Run the entire matrix three times, reversing order in the second round. The example uses PowerShell.

```powershell
$env:OMP_NUM_THREADS = '6'
python examples/bench.py $env:SISU360_ORIGINAL --backend cuda --lens bare --projection stereographic --stabilization world --reuse-output --warmup 30 --frames 300 --pattern moving --views 1 --width 1920 --json
```

All views use 90° horizontal FOV, pitch zero, bilinear sampling and BGR8 output, with yaw increasing one degree per instant from starting directions 90° apart. The four moving views differ from the fixed `--analysis` preset. Each set includes synchronous selection, rendering and delivery to host memory. Report the throughput range, median and worst run p95 for a set, medians of the stage p50s and maximum process peak RSS. All times are milliseconds. Stage percentiles cannot be added.

| Source | Views | Size | Sets/s | p95 | Worst p95 | Decode p50 | Render p50 | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 1 | 360p | 118.61–125.76 | 10.89 | 10.99 | 7.28 | 1.17 | 566.17 |
| Original | 1 | 720p | 110.87–117.23 | 11.90 | 12.02 | 7.32 | 1.63 | 568.55 |
| Original | 1 | 1080p | 101.48–106.28 | 12.80 | 12.95 | 7.35 | 2.33 | 571.74 |
| Original | 1 | 2160p | 66.88–68.75 | 20.12 | 20.38 | 7.48 | 5.95 | 589.64 |
| Original | 2 | 360p | 114.02–119.95 | 11.62 | 11.70 | 7.31 | 1.44 | 567.34 |
| Original | 2 | 720p | 103.06–107.22 | 12.67 | 12.75 | 7.42 | 2.32 | 571.40 |
| Original | 2 | 1080p | 83.90–85.85 | 16.13 | 16.20 | 7.69 | 3.65 | 577.84 |
| Original | 2 | 2160p | 43.07–43.77 | 29.88 | 30.11 | 8.26 | 16.92 | 613.29 |
| Original | 4 | 360p | 105.01–110.19 | 12.76 | 13.04 | 7.32 | 1.97 | 569.52 |
| Original | 4 | 720p | 80.38–84.40 | 16.41 | 17.28 | 7.72 | 3.73 | 576.53 |
| Original | 4 | 1080p | 60.80–64.24 | 21.59 | 21.67 | 7.57 | 6.44 | 589.68 |
| Original | 4 | 2160p | 23.60–24.90 | 49.68 | 50.11 | 8.55 | 34.99 | 661.43 |
| LRV | 1 | 360p | 1052.75–1074.65 | 1.15 | 1.16 | 0.66 | 0.24 | 212.91 |
| LRV | 1 | 720p | 1095.31–1120.69 | 1.15 | 1.19 | 0.25 | 0.62 | 215.03 |
| LRV | 1 | 1080p | 649.94–727.44 | 1.61 | 1.86 | 0.12 | 1.23 | 218.09 |
| LRV | 1 | 2160p | 198.66–206.18 | 5.48 | 5.50 | 0.16 | 4.80 | 236.52 |
| LRV | 2 | 360p | 1096.15–1105.52 | 1.22 | 1.26 | 0.40 | 0.46 | 213.54 |
| LRV | 2 | 720p | 717.06–728.99 | 1.55 | 1.58 | 0.13 | 1.21 | 217.73 |
| LRV | 2 | 1080p | 353.04–372.19 | 3.08 | 3.27 | 0.15 | 2.56 | 224.03 |
| LRV | 2 | 2160p | 78.40–80.42 | 19.42 | 19.66 | 0.28 | 10.13 | 259.97 |
| LRV | 4 | 360p | 955.00–964.76 | 1.18 | 1.21 | 0.12 | 0.89 | 214.99 |
| LRV | 4 | 720p | 355.03–370.98 | 2.97 | 3.10 | 0.14 | 2.58 | 222.77 |
| LRV | 4 | 1080p | 181.99–189.56 | 5.88 | 5.95 | 0.16 | 5.27 | 235.77 |
| LRV | 4 | 2160p | 32.30–32.55 | 39.07 | 39.38 | 0.75 | 33.66 | 307.28 |

All 72 runs delivered all requested sets. With warmup, each decoded 660 original lens pictures or 330 packed LRV pictures. Rendering triggered no further decodes. There were no full decoded frame downloads. The original source spent more median time in selection than in output for one 1080p view. Output dominated for four 2160p views, which move 99,532,800 bytes of packed BGR per set. Even the LRV missed the 33.3 ms p95 budget for that size and count despite exceeding 30 sets/s. Upscaling a proxy cannot recover original detail. The timings exclude opening, UI work, encoding and audio. They do not establish stabilization accuracy or reference quality.

## X4 GPU allocations and transfers

An independent Nsight Systems 2026.5.2 pass on Debian 13 under WSL2 used the installed `4e97c9c` CUDA build on the same laptop with GCC 14.2, NVCC 13.1 and FFmpeg 7.1.6. Use the same input, projection, hold, warmup and frame counts as the [Windows matrix](#moving-cuda-views-from-360p-to-2160p). The single view uses moving 1080p. For four views use `--analysis --width 640` with the default fixed pattern, 110° FOV and pitch −5°. Each row includes 30 warmup and 300 timed sets. Profile each process individually with the [allocation flags](#peak-live-cuda-allocations), using only local traces. For these individual SQLite exports, call `peak_device_bytes` from `tests/check_transfers.py` on a read-only connection. The three-mode CLI checks specific synthetic transfer sizes.

| Input | Views | Live device and array peak, bytes | Host image copies | Lens status copies |
|---|---|---:|---|---|
| Original | Moving | 454,487,044 | 330 × 6,220,800 | 330 × 4 |
| Original | Analysis | 448,957,444 | 1,320 × 691,200 | 1,320 × 4 |
| LRV | Moving | 27,945,988 | 330 × 6,220,800 | 330 × 4 |
| LRV | Analysis | 22,416,388 | 1,320 × 691,200 | 1,320 × 4 |

For both inputs the difference between peaks is exactly the difference between one 1080p and one 360p output. All four traces contained only these image and status copies from device to host. Original decode counts stayed at 660 and LRV counts at 330. No additional decode occurred during rendering. These observations apply to the measured single-source runs. The driver and pool can reserve additional memory. Exclude profiler runs from throughput and host memory comparisons.

## Retained-frame ray table experiment

A temporary diagnostic build from `4e97c9c` on Debian 13 under WSL2 compared a single cached unit-ray table to recomputation on the retained frame at one second in the same X4 original and LRV. Use the existing `ray` function, cache its three floats per pixel before view rotation, and key the table by width, height, projection and FOV scale. Use either the table lookup or direct calculation in the same pixel writer, selected at compile time. Hold each key constant during a sweep. A 1920 × 1080 table requires 24,883,200 bytes. The diagnostic reserved space for one table up to that size.

Use 110° FOV, pitch −5°, world stabilization, bilinear sampling, BGR8 and one full yaw sweep per run. Discard ten paired warmup views including table creation. Alternate order within the pair and reverse the starting order in round two of three. Measure 300 paired angles per round with CUDA events around projection and 40 per round with a monotonic CPU clock and six OpenMP threads. Exclude decoding, job preparation, device transfers and comparison. All output bytes matched at both 640 × 360 and 1920 × 1080, including warmup.

| 1080p input and projector | Direct p50 ms | Cached p50 ms | Direct p95 range ms | Cached p95 range ms |
|---|---:|---:|---:|---:|
| Original CUDA stereographic | 0.639 | 0.646 | 0.747–0.909 | 0.758–0.904 |
| Original CUDA fisheye | 0.700 | 0.670 | 0.981–1.019 | 0.831–0.935 |
| LRV CUDA stereographic | 0.676 | 0.676 | 0.958–0.971 | 0.775–0.955 |
| LRV CUDA fisheye | 0.708 | 0.677 | 0.837–1.008 | 0.796–0.983 |
| Original CPU stereographic | 78.74 | 74.75 | 86.72–140.29 | 86.13–139.47 |
| Original CPU fisheye | 85.76 | 75.76 | 88.59–92.68 | 80.54–82.79 |
| LRV CPU stereographic | 75.43 | 70.95 | 81.86–82.76 | 77.01–78.48 |
| LRV CPU fisheye | 82.39 | 71.87 | 86.22–93.94 | 75.17–84.94 |

The table shows median run midpoint samples and ranges of nearest-rank p95. Fisheye saves trigonometry. Stereographic CUDA results do not justify adding a persistent table. Keep recomputation for the general path. Before adopting any cache, repeat on sequential CPU fisheye with changing FOV, multiple callers and end-to-end memory accounting. The temporary experiment has no production cache or public API.

## Bounded packet dispatch experiment

A second temporary build based on `4e97c9c` ran on the same Debian 13 WSL2 host, reading the confirmed original through a read-only Windows file mount. Keep both FFmpeg contexts for inspection and preserve two concurrent decoders. Compare their existing independent readers with one shared `av_read_frame` call site protected by a mutex. Move a packet for the other video stream to its queue using `av_packet_move_ref`. Reject overflow before a third pending packet. Scope this experiment to sequential playback from the beginning with matched clocks. Independent keyframe seeking would require separate resynchronization logic.

Each run rendered 30 warmup and 300 timed 1080p stereographic world views at one degree per frame with a reused BGR8 buffer. Alternate order within the three pairs. Compare PTS and a CRC32 over every output after timing each frame. All 330 timestamps and checksums matched the first run in every repetition, each with 660 decoded pictures and zero decoded frame downloads. The maximum queue depth observed was one. Read `AVIOContext::bytes_read` after opening and at completion. The difference measures bytes returned by FFmpeg I/O, independent of OS cache hits.

| First | Independent selection p95 ms | Shared selection p95 ms | Independent delivered p95 ms | Shared delivered p95 ms |
|---|---:|---:|---:|---:|
| Independent | 27.68 | 31.45 | 29.93 | 34.75 |
| Shared | 34.54 | 30.99 | 43.00 | 34.41 |
| Independent | 39.78 | 33.32 | 53.40 | 37.05 |

The two independent readers consumed 606,489,753 bytes in total per run. Shared dispatch consumed 304,560,109 bytes. Latency ranges overlap, and excluding CRC time still leaves intervening work between requests. Keep independent readers. Revisit dispatch on a native filesystem and on Windows with sustained and random requests, unequal keyframe intervals, corruption and bounded recovery before changing the decoder.

## Synthetic lens seams

`tests/test_seam.py` traces rays from two synthetic 512-square sensors with distinct focal lengths, principal points, roll and radial coefficients. It reconstructs a plane at each of ±90° from an inverse stereographic lens model. A full-range Y4M input and BGR16 output isolate geometry from lossy compression. At 1920 × 1080 with a 90° rectilinear field of view, the slanted line has a known center in each column. The central 192 columns measure peak-to-peak deviation after subtracting the slope. The entire background must stay lit.

| Windows CPU | Line p95 at −90° / +90° (px) | Central range (px) | Maximum moving center error (px) | Near disparity range (px) |
|---|---:|---:|---:|---:|
| Bilinear | 0.073 / 0.072 | 0.146 / 0.115 | 0.053 | 19.85–20.11 |
| Cubic luma | 0.075 / 0.072 | 0.156 / 0.120 | 0.044 | 19.86–20.07 |

Nine positions cross each seam in opposite directions in 192 × 112 crops with the same 960 px focal length. The target's nominal 8 px standard deviation measured 8.16–8.27 px with bilinear and 7.94–8.01 px with cubic luma. This checks for splitting even when the center is correct. The near control alternates the illuminated lens to measure a deliberate 20 px disparity. A separate +1 sensor pixel offset in rear calibration raised the bilinear moving error to 4.91 px. Keep these tests separate from physical optics, occlusion handling, compensation for depth and held-out moving footage.

## Reopened and retained random seeks

Windows, one confirmed bare X4 standard 30000/1001 original and its LRV. Use one process per configuration, six OpenMP threads, `examples/bench.py` with `--lens bare --stabilization world --projection stereographic --analysis --width 640 --warmup 1 --frames 3 --reuse-output --seek-seed 43 --seeks 30 --compare-seeks --json`. Each sample delivers four 640 × 360 BGR8 images. The first pass opens a source per seek. The second keeps it open. Compare the selected PTS and SHA-256 of every delivered image before reusing its buffer. Neither pass times hashing or closing. The OS caches were warm. These are single diagnostic runs, with concurrent development work including builds during the CPU measurements.

| Backend | Input | Reopen p50 / p95 (ms) | Retain p50 / p95 (ms) | Mean including opens, reopen / retain (ms) | Process peak MiB |
|---|---|---:|---:|---:|---:|
| CPU | Original | 4700.05 / 8136.22 | 4243.03 / 7349.90 | 4766.03 / 4242.03 | 633 |
| CPU | LRV | 227.53 / 511.18 | 234.39 / 283.34 | 278.18 / 242.44 | 80 |
| NVDEC to host | Original | 779.65 / 1276.60 | 847.60 / 1531.55 | 791.00 / 934.83 | 629 |
| NVDEC to host | LRV | 324.08 / 342.99 | 188.43 / 214.13 | 300.18 / 193.15 | 194 |
| CUDA | Original | 319.68 / 542.96 | 104.42 / 216.03 | 346.51 / 115.18 | 574 |
| CUDA | LRV | 101.57 / 308.41 | 19.19 / 28.68 | 150.41 / 28.64 | 219 |

Retained percentiles exclude the single open. All 180 request pairs and 720 image pairs matched within their configuration. Each pass decoded 694 original strip pictures or 347 proxy pictures. Rendering triggered zero additional decodes. Only NVDEC to host downloaded decoded pictures, one per decode. Its original run was slower with reuse. Start by reusing the CUDA source for nearby analysis requests. Check seek order, spreading and repeated runs before attributing the differences to any individual cost or introducing a frame cache. No comparison to an external renderer is implied.

## FFmpeg 9.1 and OpenCV 5.1

`fc4480c` updates the development SDKs. Local tests of the motion coverage changes in `487beb1` used the pinned 9.1 FFmpeg tools and libraries and OpenCV 5.1.0 in both C++ and Python 3.13. The strict external application reported a grayscale mean of 34.4469 and one decode for two views. The standalone application also ran without OpenCV. The required consumer rejected disabled OpenCV. Installed wheels were tested outside SisuCutAI.

| Local build | CTest | Python passed / skipped |
|---|---:|---:|
| Windows MSVC 19.44 Release CPU | 4/4 | 253 / 29 |
| Windows MSVC 19.44, NVCC 12.8 Release | 7/7 | 271 / 11 |
| Debian 13 GCC 14.2 Release CPU | 4/4 | 263 / 19 |
| Debian 13 Clang 19.1 Release CPU | 4/4 | 263 / 19 |

Both Linux compilers also passed four ASan/UBSan tests each. The Windows GPU run used NVENC for the video tests. The Windows LGPL build lacks libx264, so the CPU-only run skipped those diagnostics. The nine Windows local camera checks were run separately on the CUDA build. See [motion coverage](support.md#motion-coverage) for the aggregate recording checks. Older SDK measurements in this document remain historical.

## Periodic acceleration and heading

Pixel revision 2 adds an experimental refinement to the second X4 bias fit. In a rotating frame, gyro error rotates the measured specific force as well as gravity. A mixture of three fixed-axis sinusoids satisfies a linear relation between each sample and neighbors at ±2 seconds. Fit the relation in each 30 s block and project out changes attributable to refitting that relation. The residual supplies extra constraints on bias only when the force covariance is well conditioned, the prediction error is at most 5% of the centered energy and the regularized correction explains at least 90% of the remaining error. Require two complete qualifying blocks in the same 120 s window. These are conservative experimental thresholds. Quiet and poorly observed motion keep the prior gravity fit.

Repeat the [90-case stress sweep](#inertial-stress-sweep) against `487beb1`. The two 300 s tests in `tests/orientation.cpp` check both signs of a 0.004 rad/s bias during a 0.2 rad pitch and roll excursion with world-relative periodic acceleration. The earlier solver failed the 3° direction limit. On MSVC 19.44 the reversed case changed from 164.828° p95 and 179.575° maximum forward error to 0.535° and 0.890°. GCC 14.2 and Clang 19.1 gave the same new results to three decimals.

All 18 world-relative cases improved in forward error. The largest remaining forward error in that group was 3.196° without injected bias. Two horizon p95 values increased by up to 0.07° despite lower maxima. The other 72 MSVC rows were identical. Body-relative periodic and mixed forces still reached 86.46° and 86.83°. These are synthetic observability failures. Motion quality remains unverified.

An exploratory 200 Hz simulation varied the frequencies, duration, tilt, axes, bias, noise and direction of the acceleration. Across 220 development and 440 second-seed cases, 16 reduced worst forward error and 644 were unchanged, with no larger forward or horizon maximum. Treat the checked-in analytic tests as the reproducible gate. Physical validation still needs independent direction landmarks over long turns.

On Windows CUDA, compare the wheels before and after the change using 83 approved X4 LRVs. Seek to the first, middle and final motion timestamps. Deliver 320 × 180 BGR8 at the four analysis yaws with stereographic projection, pitch −5° and FOV 110° for world, camera heading and FPV. All 2,988 image pairs matched byte for byte with zero decoded-frame downloads. This is a regression check. It does not show improvement on recorded motion.

## Cross-platform check after the gyro change

[Manual Actions run 53106615091](https://github.com/rippe77/Sisu360/actions/runs/53106615091) at `402e791` passed MSVC, clang-cl, GCC and Clang, including the optional CUDA compilation on the two primary toolchains. The hosted jobs used only synthetic inputs. The separate GPU runner was skipped.

Local GPU tests used the same RTX A1000 Laptop GPU and 621.47 driver on Windows and in Debian 13 under WSL2. Windows used NVCC 12.8 with MSVC. Linux used the pinned NVCC 13.1 toolkit with GCC. Both used the FFmpeg 9.1 and OpenCV 5.1 development SDKs. On each system seven CUDA CTests, the installed OpenCV consumer, the synthetic sphere and 271 Python tests passed with 11 skips. In a separate run nine checks passed for the local X4 pairs at both rates and one MAX original. The Linux media test used an offline container with read-only mounts. This is one GPU on two host environments. It does not establish support across GPU models or distributions.

## Ordered analysis requests

On the same Windows GPU and FFmpeg 9.1 SDK as [the gyro checks](#cross-platform-check-after-the-gyro-change), run `examples/bench.py` with `--backend cuda --analysis --width 640 --stabilization world --projection stereographic --lens bare --reuse-output --warmup 3 --frames 30 --compare-stride N --json`. Use the original first argument and add `--proxy` for the LRV. Each row uses one confirmed X4 standard 30000/1001 pair, three runs and a separate process per run. Deliver four BGR8 views at each sampled instant. Read through the intervening pictures first, then reopen once and seek to each exact observed PTS, including warmup. The time columns give the median of the three run means and the median of the three p95 values, in ms per four-view set. The left entry in each pair is continuous reading and the right entry is exact seeking.

| Input | Stride | Pictures decoded over 30 sets | Mean ms | p95 ms |
|---|---:|---:|---:|---:|
| Original | 1 | 60 / 590 | 10.09 / 85.19 | 14.03 / 146.99 |
| Original | 5 | 300 / 510 | 38.04 / 69.03 | 40.38 / 136.83 |
| Original | 15 | 900 / 490 | 116.64 / 75.19 | 151.45 / 145.61 |
| Original | 30 | 1800 / 360 | 259.98 / 70.67 | 316.05 / 132.21 |
| LRV | 1 | 30 / 295 | 1.34 / 14.90 | 1.78 / 23.41 |
| LRV | 5 | 150 / 255 | 5.99 / 12.44 | 6.87 / 20.34 |
| LRV | 15 | 450 / 245 | 15.93 / 11.77 | 16.53 / 19.72 |
| LRV | 30 | 900 / 180 | 30.14 / 8.99 | 31.18 / 14.96 |

Selection includes skipping pictures. Opening, hashing, warmup and closing are outside both latency distributions. The decode columns deduct warmup. All 720 timed PTS pairs and 2,880 delivered image pairs matched. Neither method downloaded decoded pictures or decoded while rendering. Median process peaks ranged from 569 to 572 MiB for the original and 216 to 218 MiB for the LRV. These peaks include both passes.

On this input continuous reading won at strides 1 and 5. At stride 15 on the LRV, seeking improved the mean but increased p95. At stride 30, seeking won on both metrics. Repeat with other starting offsets, GOPs and variable presentation clocks before deriving a scheduling rule. The fixed pass order can favor the second pass in a warm filesystem cache. These are analysis timings, separate from preview and export.

## CUDA seam regression

With `SISU360_TEST_CUDA=1`, `tests/test_seam.py` compares a losslessly encoded HEVC version of the [two-lens chart](#synthetic-lens-seams) on CUDA to the original uncompressed Y4M on CPU. Windows used libkvazaar and Debian used libx265. Each pass covers a 1080p distant line, nine target positions and two parallax controls, in both seam directions. Each CUDA render pair must use the same picture. The decoded count was 12 with zero decoded-frame downloads per interpolation mode.

Bilinear and cubic luma passed on both systems with the RTX A1000 Laptop GPU. Every BGR16 channel differed by at most one source code (257 output levels). The 99th percentile was at most one output level for each comparison. These limits test the synthetic geometry and CPU/GPU agreement. Physical lens quality, occlusion handling and held-out moving subjects remain open.

## Offline CUDA wheel replacement on FFmpeg 9.1

Build the CPU and CUDA variants from separate tracked exports of `b1424da` with CPython 3.13, the [updated SDKs](../README.md#build-and-install) and the same RTX A1000 Laptop GPU on Windows and Debian 13 under WSL2. Use NumPy 2.6.0 and the [offline rehearsal](../README.md#rehearse-a-wheel-update-offline) with the CPU wheel as baseline, CUDA wheel as candidate and `--cuda-fixture` pointing to CTest's synthetic H.264 sphere.

| System | CPU wheel SHA256 | CUDA wheel SHA256 |
|---|---|---|
| Windows | `09148adf80c4b84fcd0fb18d531a001d856e6719b6116fcf988b28b44d249d55` | `c9bf95fc6e30d5ee0893d05ce8618185beafa28de89abdf7843a92678018f738` |
| Debian | `0c5dbc1c3a03ef4fb2eba43f0c596f5a89b2c5fa90311adaf227f88dce9e3273` | `c88203ee0b6c9554b3ac1536eb0347b4f990ca7fd556b24ea83d136b7e1cd2bc` |

Both systems passed CPU installation, replacement with CUDA, CPU rollback, removal, fresh CUDA installation and removal in disposable environments without OpenCV, SisuCutAI or reframe360. The two CUDA installations per system decoded the same PTS once on each backend. The two 160 × 90 BGR8 images agreed within one code. The NVDEC host path downloaded one input picture and the device path downloaded none. Each installation also passed the CPU sphere and the installed files matched their wheels. Both wheels were version 0.1.0. A real version upgrade and rollback with historical consumer projects remain open.

As a negative control on Windows, supply the CPU wheel as a CUDA candidate with the CUDA wheel as the previous build. The candidate failed the device projection probe. The GPU-enabled baseline was reinstalled, its files and CPU sphere passed, and the script still returned failure.

## Paired video after the SDK update

Repeat the [prefetched video test](#prefetched-video-versus-reframe360) on Windows with the CUDA wheel from `402e791`, the benchmark at `b1424da` and the unchanged legacy camera path in SisuCutAI `d2b4f0d`. Pin FFmpeg and ffprobe to the same 9.1 Windows SDK for both commands, including the reference tool override. Use one previously accessed X4 original, 120 frames at 30000/1001, bare lenses, camera-relative linear yaw, stereographic 1080p, NVDEC and NVENC. Time reframe360 from the running consumer with its codec capabilities already checked. Include Python startup for each Sisu360 invocation. Both paths verify their MP4. No other camera or build job ran concurrently.

| First | Reference s | Sisu360 s | Saved s | Paired ratio |
|---|---:|---:|---:|---:|
| Reference | 12.1796 | 6.9537 | 5.2259 | 1.752 |
| Sisu360 | 12.8375 | 4.3131 | 8.5244 | 2.976 |
| Reference | 11.6912 | 4.8963 | 6.7949 | 2.388 |
| Sisu360 | 11.4759 | 4.3602 | 7.1157 | 2.632 |
| Reference | 12.3388 | 5.3199 | 7.0189 | 2.319 |

The median paired ratio was 2.39 and the median saving was 7.0189 seconds. Sisu360 delivered 17.26–27.82 fps through verification. Source opening through encoder close took 1.86–2.50 seconds. Per-frame p95 for input wait, projection and pipe submission together ranged from 12.15 to 17.02 ms. These intervals exclude encoder drain and verification. Each run decoded 240 lens pictures with no full-input downloads. Peak Sisu360 parent RSS was below 577 MiB, excluding the encoder and verifier.

A separate `--compare` pass against the last reference output verified every PTS and measured BGR8 MAE 1.7233, worst frame p95 6, maximum 31 and PSNR 40.16 dB. This measures a difference between two encoded videos. Local optics and color still need independent evaluation. Keep world stabilization, cold access, audio and full consumer export open.

## FFmpeg input bytes for four simultaneous views

Use the Windows CUDA build at `81c2ea1` with FFmpeg 9.1 on the [ordered analysis workload](#ordered-analysis-requests). One diagnostic run per stride. For stride 1 also add `--seek-seed 43 --seeks 30 --compare-seeks`. Each pass opens the source once except the reopened random pass. These are decimal MB from the AVIO counters across all input contexts. They include buffered reads and rereads. They exclude direct camera metadata reads, output traffic and OS cache effects. Do not equate them to physical storage traffic.

| X4 input | Stride | Timed continuous MB | Timed exact seeks MB |
|---|---:|---:|---:|
| Original | 1 | 71.85 | 720.61 |
| Original | 5 | 282.03 | 486.69 |
| Original | 15 | 798.32 | 436.12 |
| Original | 30 | 1583.00 | 326.67 |
| LRV | 1 | 0.97 | 20.50 |
| LRV | 5 | 5.29 | 13.90 |
| LRV | 15 | 16.00 | 12.92 |
| LRV | 30 | 32.05 | 10.70 |

Each cell covers 30 sets of four views, excluding open and three warmup sets. The 240 timed selections and 960 delivered images matched the exact seek replay. In both paths the crossover in read volume fell between strides 5 and 15 for this start position. The result depends on the keyframe layout.

| Random seeks | Open MB | Request MB | Total MB | Decoded pictures |
|---|---:|---:|---:|---:|
| Original, 30 opens | 742.66 | 620.71 | 1363.37 | 694 |
| Original, one open | 24.76 | 620.71 | 645.47 | 694 |
| LRV, 30 opens | 697.22 | 16.54 | 713.76 | 347 |
| LRV, one open | 23.24 | 16.54 | 39.78 | 347 |

All 60 random requests matched across strategies, including all 240 images. The LRV opening count includes the original reader that verifies the companion clock. Keeping the validated source open avoids repeating that work. Preserve the checks when switching recordings. Neither workload downloaded any decoded input or required extra decodes to render additional views.

## Selecting a single stream per FFmpeg reader

Build a temporary variant of `81c2ea1` on both systems. At the start of `Track::start` after metadata and timing validation, set `discard = AVDISCARD_ALL` on every stream other than the track selected in this demuxer. Keep the two independent readers, seeks, validation and decoders unchanged. Compare against the unmodified installed package. The test uses the same [X4 four-view workload](#ffmpeg-input-bytes-for-four-simultaneous-views) with world stabilization and CUDA. The same RTX A1000 Laptop GPU and SSD served both systems. Linux read the Windows files through read-only mounts under WSL2.

Run a separate parity pass per build. Compare a digest of every exact PTS and all four BGR8 images at 330 consecutive instants and 30 random seeks (seed 43). All 1,440 images and their timestamps matched on each system. Each build decoded 660 lens pictures in the continuous pass including warmup, and 694 for random access, with no decoded-frame downloads. For timing, omit hashing, run three pairs in order variant first, baseline first, variant first and use a new process per build. Discard 30 initial consecutive frames, measure 300 more, then open a fresh source once for all 30 random seeks. Exclude opening times. Each cell gives baseline / variant. Latencies include delivery to reusable host arrays.

| Host and workload | AVIO MB | Median mean ms | Median p95 ms | Range of p95 ms |
|---|---:|---:|---:|---:|
| Windows sequential | 536.49 / 267.97 | 9.22 / 9.23 | 12.20 / 12.49 | 11.04–12.33 / 12.10–12.49 |
| Windows random | 620.71 / 317.14 | 106.05 / 102.94 | 181.68 / 181.31 | 153.42–182.16 / 174.59–185.00 |
| WSL2 sequential | 536.49 / 267.97 | 19.97 / 15.26 | 26.34 / 20.57 | 25.63–26.91 / 19.20–20.63 |
| WSL2 random | 620.71 / 317.14 | 228.79 / 153.60 | 402.64 / 262.09 | 383.50–428.71 / 260.51–269.39 |

Selecting only the needed stream reduced AVIO traffic by 50% in continuous playback and 49% on random seeks. WSL2 latency improved beyond run-to-run variation here. Windows p95 ranges overlap and the sequential median increased slightly. The benefit may depend on the filesystem boundary. Keep this experiment outside the default reader. Test on a native Linux filesystem, broader seek patterns and other source layouts before changing the default.

## Installed builds with the input counter

[Manual run 53109855389](https://github.com/rippe77/Sisu360/actions/runs/53109855389) at `81c2ea1` passed Windows MSVC and clang-cl plus Linux GCC and Clang, including CUDA compilation on the primary pair. The hosted GPU job was skipped. Local development used the pinned FFmpeg 9.1 and OpenCV 5.1 SDKs on both systems.

Local CPU tests passed four native CTests for each of MSVC 19.44, clang-cl 22.1.8 without OpenMP, GCC 14.2 and Clang 19.1. The four tests also passed with MSVC ASan and Linux GCC and Clang ASan/UBSan. The independent installed C++ consumer passed with OpenCV required and explicitly disabled, including rejection when both were requested. The Linux CPU wheels each passed 274 Python tests with 21 skips.

The installed CUDA builds used MSVC with NVCC 12.8 on Windows and GCC with NVCC 13.1 on Debian 13 under WSL2. Each passed all seven native CTests, the standalone consumer checks, the synthetic sphere and 284 Python tests with 11 skips. The CUDA toolkit must be discoverable even when configuring a new standalone C++ consumer against an existing CUDA installation.

Run the local tests from `tests/test_inspect.py`, `tests/test_orientation.py`, `tests/test_camera_gpu.py` and `tests/test_max.py` with `-k local`, the 30000/1001 pair, the 24 fps pair and one MAX original. The baseline and the temporary single-stream variant each passed eight checks on each platform. These are repeated regression checks on the same fixtures, with no change to camera qualification.

## Sustained X4 delivery with FFmpeg 9.1

Use the unmodified installed CUDA build at `81c2ea1`, FFmpeg 9.1 and Python 3.13 on the same laptop as [the stream selection trial](#selecting-a-single-stream-per-ffmpeg-reader). Use the same previously accessed 30000/1001 bare X4 pair. Run one fresh process per configuration, six OpenMP threads, no concurrent builds or camera jobs, with the original first positional argument. Append `--proxy` and the verified LRV path for the proxy rows. Use these common arguments.

```
--lens bare --projection stereographic --stabilization world --reuse-output --warmup 30 --frames 300 --json
```

For analysis add `--analysis --width 640` (four 640 × 360 scout views per instant). For moving add `--pattern moving --width 1920` (one 1920 × 1080 view advancing one degree per instant). Use BGR8 bilinear output. Loop over LRV then original, analysis then moving. For each workload run three rounds, rotating the order of `--backend cpu`, `--backend nvdec` and `--backend cuda` by one each round. The NVDEC path downloads full input pictures and projects on CPU. CUDA projects on the device and delivers host output. The CPU backend runs in the same binary.

Count complete sets per second. Report the range of three runs, median run p50 and p95 in ms, slowest run p95, median decode and render p50, highest parent peak RSS in MiB and median timed AVIO reads in decimal MB. Stage percentiles cannot be added. Opening, the initial seek and warmup are outside the timed interval. The results include synchronous host delivery and exclude editing, UI, packing an encoded video and audio.

### Windows MSVC

| Source | Work | Backend | Sets/s | p50 | p95 | Worst p95 | Decode p50 | Render p50 | MiB | MB read |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRV | analysis | cpu | 6.27–6.67 | 159.50 | 167.85 | 214.88 | 0.25 | 159.20 | 76.42 | 10.55 |
| LRV | analysis | nvdec | 6.35–6.50 | 161.50 | 176.06 | 182.22 | 2.57 | 158.67 | 188.16 | 10.52 |
| LRV | analysis | cuda | 890.55–893.91 | 1.07 | 1.43 | 1.51 | 0.10 | 0.96 | 216.59 | 10.52 |
| LRV | moving | cpu | 2.45–2.79 | 358.63 | 393.49 | 562.04 | 0.25 | 358.38 | 79.56 | 10.55 |
| LRV | moving | nvdec | 2.13–2.83 | 395.14 | 677.19 | 765.46 | 4.32 | 386.52 | 191.47 | 10.52 |
| LRV | moving | cuda | 323.91–707.11 | 1.65 | 2.26 | 3.91 | 0.22 | 1.41 | 220.06 | 10.52 |
| Original | analysis | cpu | 3.29–4.90 | 242.73 | 435.16 | 436.25 | 1.35 | 230.96 | 593.01 | 535.75 |
| Original | analysis | nvdec | 3.79–3.81 | 272.69 | 306.94 | 327.84 | 101.76 | 169.31 | 583.76 | 536.49 |
| Original | analysis | cuda | 103.99–110.18 | 9.38 | 12.03 | 12.44 | 7.43 | 2.02 | 570.63 | 536.49 |
| Original | moving | cpu | 2.63–2.78 | 364.09 | 461.49 | 513.27 | 1.35 | 362.70 | 594.81 | 535.75 |
| Original | moving | nvdec | 2.11–2.20 | 458.95 | 582.49 | 623.55 | 111.30 | 353.80 | 587.25 | 536.49 |
| Original | moving | cuda | 103.40–104.23 | 9.48 | 13.19 | 13.27 | 7.31 | 2.28 | 573.82 | 536.49 |

The CPU projection dominated both LRV workloads. Hardware decoding with a full input download did not consistently accelerate CPU output. On the original, the CUDA backend took about 7.3 ms at the median to deliver two synchronized decoded surfaces and another 2.0–2.3 ms to deliver projected views. The proxy moving workload had a wide range of rates, even with no other deliberate camera workload. Keep the range and slowest run visible. These figures cannot isolate thermal effects, OS scheduling or the impact of the SDK upgrade.

### Debian GCC under WSL2

| Source | Work | Backend | Sets/s | p50 | p95 | Worst p95 | Decode p50 | Render p50 | MiB | MB read |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRV | analysis | cpu | 27.59–28.18 | 35.37 | 40.59 | 42.81 | 0.73 | 34.56 | 88.99 | 10.55 |
| LRV | analysis | nvdec | 25.13–25.62 | 38.51 | 46.99 | 47.47 | 3.55 | 34.60 | 177.37 | 10.52 |
| LRV | analysis | cuda | 389.31–397.80 | 2.43 | 3.62 | 3.67 | 1.24 | 1.14 | 208.27 | 10.52 |
| LRV | moving | cpu | 12.50–13.04 | 78.08 | 87.72 | 92.76 | 0.70 | 77.36 | 92.29 | 10.55 |
| LRV | moving | nvdec | 12.08–12.28 | 81.44 | 91.02 | 92.03 | 4.93 | 76.66 | 180.58 | 10.52 |
| LRV | moving | cuda | 194.45–376.72 | 2.66 | 3.63 | 19.15 | 1.23 | 1.42 | 211.36 | 10.52 |
| Original | analysis | cpu | 13.42–14.75 | 66.17 | 98.56 | 98.82 | 15.08 | 50.03 | 603.73 | 535.75 |
| Original | analysis | nvdec | 11.35–12.01 | 84.53 | 99.16 | 102.26 | 46.37 | 37.47 | 357.41 | 536.49 |
| Original | analysis | cuda | 27.68–44.06 | 20.82 | 38.09 | 71.98 | 18.80 | 2.05 | 346.49 | 536.49 |
| Original | moving | cpu | 6.93–9.51 | 105.84 | 132.53 | 216.84 | 13.76 | 91.89 | 606.64 | 535.75 |
| Original | moving | nvdec | 6.74–7.07 | 141.97 | 182.82 | 191.51 | 58.32 | 75.63 | 360.84 | 536.49 |
| Original | moving | cuda | 47.24–51.04 | 19.86 | 26.75 | 28.31 | 17.79 | 2.14 | 350.01 | 536.49 |

Across 72 runs, each original pass decoded 660 pictures and each proxy pass decoded 330 including warmup. The `nvdec` path downloaded every decoded picture. The other paths reported zero explicit decoded-frame downloads. Rendering views never caused another decode. Each timed moving run delivered 1,866,240,000 BGR bytes and each timed analysis run delivered 829,440,000. RSS is process memory, separate from GPU memory.

The original CUDA moving workload stayed above 30 fps and below 33.3 ms p95 on both hosts for in-memory delivery. The WSL2 analysis runs varied widely and missed that budget. Analysis has its own sampling needs. Neither workload establishes an application preview or export rate. WSL2 used a read-only mount of the Windows file, and the OS, compiler, host runtime and driver interface vary together. Investigate the CPU projection time on a retained frame before attributing the difference to the compiler.

## Single-thread projection on a retained frame

Use the installed CPU builds of `81c2ea1` on the same laptop with FFmpeg 9.1 and Python 3.13. Set `OMP_NUM_THREADS=1`. The clang-cl build disabled OpenMP. Supply the same original and approved bare X4 LRV to `examples/bench.py`. Use the options below, varying `--stabilization` between `camera` and `world`. Each process seeks once and reuses the first decoded picture. Each timed request produces a single 640 × 360 view with 90° FOV and yaw increasing one degree per instant.

```
--retain-first --backend cpu --lens bare --projection stereographic --stabilization world --pattern moving --width 640 --views 1 --reuse-output --warmup 5 --frames 40 --json
```

Per host and hold, run three pairs, with Clang first in the second pair. Each row gives the median of the three run means and p95 values, then the range of run p95 values, in ms. All runs decoded one picture during setup with no timed AVIO reads or decodes. Projection includes delivery to a reusable BGR8 NumPy array.

| Host and compiler | Hold | Mean | p95 | Range of p95 |
|---|---|---:|---:|---:|
| Windows MSVC 19.44 | camera | 23.42 | 24.37 | 24.31–25.39 |
| Windows clang-cl 22.1.8 | camera | 20.36 | 21.22 | 21.06–21.36 |
| Debian GCC 14.2 | camera | 16.59 | 17.17 | 17.12–17.52 |
| Debian Clang 19.1 | camera | 17.16 | 17.67 | 17.19–18.05 |
| Windows MSVC 19.44 | world | 51.57 | 54.25 | 52.16–56.91 |
| Windows clang-cl 22.1.8 | world | 45.99 | 48.53 | 48.41–49.57 |
| Debian GCC 14.2 | world | 38.15 | 39.80 | 39.00–40.40 |
| Debian Clang 19.1 | world | 41.85 | 45.09 | 41.81–45.68 |

The world hold cost more than twice the camera hold in every build. Its two rolling shutter refinements project each lens repeatedly. The single-thread MSVC and GCC difference is smaller than the sustained six-thread difference. The workloads and runtime libraries also differ. These results do not isolate compiler effects across operating systems.

### Checking the Windows slowdown

With the Windows MSVC CUDA wheel, repeat the four-view LRV CPU workload from [the sustained test](#sustained-x4-delivery-with-ffmpeg-91), with and without `--retain-first`. Use six OpenMP threads and switch order in the second pair. Each cell gives continuous / retained and times are ms per set of four 640 × 360 views. All retained runs decoded exactly once and all continuous runs decoded 330 pictures including warmup.

| Pair | Mean | p50 | p95 | Render p50 |
|---|---:|---:|---:|---:|
| 1 | 149.66 / 153.06 | 159.70 / 165.32 | 167.49 / 172.08 | 159.44 / 165.32 |
| 2 | 152.26 / 154.63 | 161.46 / 165.35 | 171.36 / 174.06 | 161.20 / 165.35 |
| 3 | 149.95 / 151.28 | 160.07 / 161.93 | 169.58 / 171.53 | 159.81 / 161.93 |

Removing input and decoding from the timed section did not improve delivery. A short preliminary sweep on the same retained view (three warmup, 15 measured) gave p50 values of 43.65 and 42.97 ms at six threads for the CPU and CUDA wheels. One of the single-thread runs varied from about 205 ms p50 to 923 ms p95. Short runs are unsuitable for selecting a thread count here. Profile CPU clocks, scheduling and hot code during sustained work before changing the implementation.

## Concealed output damage

In `tests/test_video_bench.py::test_reject_concealed_output` generate four independent H.264 frames and replace the second half of the last packet payload with zeros. Keep the container and timestamps intact. The clean file passed verification. FFprobe 9.1 reported a decoding error on the damaged file but exited successfully with all four frame timestamps. This reproduced with the Windows NVENC and Linux libx264 fixtures. The earlier video benchmark accepted both damaged files.

Both `examples/video_bench.py` and `examples/compare.py` now reject diagnostic output at FFprobe error level even when the frame count and PTS look correct. The video difference pass also stops on FFmpeg errors. Keep diagnostics private. This catches reported damage and cannot detect every possible bitstream change. These tools run independently of the library's existing packet and decoded-frame error checks.

The updated installed-package suite on the same laptop passed 289 Python tests with 11 skips, the synthetic sphere and seven native CTests per CUDA build on Windows and Debian under WSL2. The Debian GCC CPU run without a driver passed 279 tests with 21 skips and all four CTests.

### Repeat with strict verification

Repeat the [Windows five-pair comparison](#paired-video-after-the-sdk-update) with the installed CUDA build at `81c2ea1` and the stricter diagnostic. Keep FFmpeg 9.1, the SisuCutAI legacy path, device, original, 120-frame camera trajectory and encoder settings fixed. Each timed path includes its own verification. Independently run the stricter check on all five reference MP4s after timing. All passed.

| First | Reference s | Sisu360 s | Saved s | Paired ratio |
|---|---:|---:|---:|---:|
| Reference | 10.8644 | 4.3240 | 6.5404 | 2.513 |
| Sisu360 | 11.2822 | 3.8550 | 7.4272 | 2.927 |
| Reference | 10.4032 | 4.4796 | 5.9236 | 2.322 |
| Sisu360 | 10.7380 | 4.5497 | 6.1883 | 2.360 |
| Reference | 11.1761 | 5.1248 | 6.0513 | 2.181 |

The median paired ratio was 2.36, with a median saving of 6.1883 seconds. Sisu360 delivered 23.42–31.13 fps through verification and used less than 578 MiB peak parent RSS. All five runs reported 240 lens pictures with no decoded-frame downloads. Separately comparing the last reference against a fresh output reproduced the earlier BGR8 differences (MAE 1.7233, worst frame p95 6, maximum 31, PSNR 40.16 dB). This confirms a repeatable advantage on this video-only camera-relative workload. Keep reference quality and full delivery with stabilized poses, audio and mixed cuts unverified.

## Sustained CPU work distribution

On Windows rerun the six-thread [retained LRV experiment](#checking-the-windows-slowdown) using the installed MSVC CUDA wheel on CPU with FFmpeg 9.1. Use four static 640 × 360 scout views at world hold, reuse host arrays and measure ten sets per interval. Take process CPU time and wall time around each interval. Separately sample the Windows aggregate processor performance counters about once per second. Keep processor and power settings unchanged. The final images matched the initial images exactly and no additional reads or decodes occurred.

The first ten sets averaged 45.47 ms and used 5.95 CPU seconds per second of wall time. After the first 30 sets the ten-set averages ranged from 160.81 to 182.35 ms with 5.40–5.97 CPU seconds per second. Concurrent Windows samples reported aggregate clock rates from 1675 to 1900 MHz and a 100% performance limit. These machine-wide counters do not describe individual workers or establish why performance changed. The process kept consuming CPU time throughout. Test under sustained load on another machine and capture per-thread samples before drawing a conclusion about hardware or runtime scheduling.

### OpenMP row assignment

Use a temporary version of `aa6fe95` with the CPU projection loop in `src/render.cpp` changed from `schedule(static)` to `schedule(dynamic, 8)`. Keep the math and compiler options unchanged. The synthetic benchmark, pixel, seam, MAX and inspection subset passed 113 tests with six skips on both MSVC and GCC. Compare against the corresponding CPU-only package. Each process retains the first picture of the same X4 LRV, with six threads and the same four views as above. Exclude 30 warmup sets, time 300 sets and check the final BGR8 images against the other runs on the same host. Each pass decoded just one picture. Use a fresh process for each configuration. Each cell gives static / dynamic times in ms for one set.

| Host | First | Mean | p50 | p95 |
|---|---|---:|---:|---:|
| Windows | Dynamic | 152.43 / 134.48 | 161.99 / 144.70 | 169.87 / 163.85 |
| Windows | Static | 147.10 / 116.61 | 162.76 / 145.41 | 170.78 / 168.12 |
| Windows | Dynamic | 131.37 / 142.39 | 162.89 / 152.75 | 172.14 / 166.45 |
| WSL2 | Dynamic | 34.28 / 33.49 | 33.81 / 33.17 | 37.26 / 36.74 |
| WSL2 | Static | 34.66 / 34.18 | 33.97 / 33.93 | 39.79 / 36.54 |
| WSL2 | Dynamic | 35.67 / 34.33 | 34.69 / 33.80 | 42.88 / 38.61 |

All final images matched within each platform. Dynamic assignment improved paired p95 in all six trials. One Windows mean regressed, the Linux p95 ranges overlapped and neither implementation met 33.3 ms p95 on this retained four-view workload. Keep static scheduling in the library. Revisit smaller tasks only with more host and workload evidence, including one large view and actual playback.

## CPU placement and concurrent load

Use an instrumented copy of `0de8810` on Windows with the same six-thread retained-frame workload. Sample wall time, thread CPU time and logical processor at the boundaries of each 60-row assignment. Use the Windows CPU set efficiency classes on this host. Compare the first 30 sets (120 views) with the remaining 300 sets (1,200 views). All six workers each processed 60 rows per view. One picture was decoded, no more input was read, and the final four images matched the initial four.

- During warmup, 715 of 720 assignments started on class 1 processors. Afterwards 6,763 of 7,200 started on class 0. Across the run, the median time per assignment was 11.40 ms for class 1 starts and 40.54 ms for class 0 starts. A worker could migrate during an assignment.
- After warmup, the median last worker start was only 0.02 ms after dispatch. The median fastest worker finished its own rows in 38.67 ms and the median view took 54.31 ms. The caller accumulated 0.61 CPU seconds per second of elapsed time against 0.88–0.89 for the other workers.

Concurrent development and VM activity were reported on this machine. These samples associate a change in processor placement with a slowdown. They cannot isolate the effects of scheduling, power limits, clock rates or other work. Keep platform defaults and static OpenMP scheduling. Repeat with matched background load before comparing optimizations.

With `827bec9`, check `--host-load` on the same X4 LRV with **continuous** CPU delivery, two threads, three warmup and 30 measured sets of four 640 × 360 world views. On Windows, psutil 7.2.2 and nvidia-ml-py 13.620.70 recorded nine snapshots in 8.59 s. Process CPU time was 16.95 s, system busy time 32.42% and estimated load outside the process 25.46% of machine capacity (peak interval 33.94%). Available memory reached a minimum of 7.89 GiB. System disk counters increased by 43.91 MB read and 11.05 MB written. Sampled GPU use peaked at 27% during this CPU run. The process peaked at 100.45 MiB RSS, decoded 33 pictures with no render decodes and averaged 261.89 ms per set with p95 438.94 ms. This checks monitoring under shared load. Neither the thread count nor the access pattern matches the placement run.

## Reader selection on guest storage

Repeat [the single-stream experiment](#selecting-a-single-stream-per-ffmpeg-reader) using the same two `81c2ea1` builds and the same approved clip copied byte-for-byte to a disposable, offline Linux container's overlay filesystem under WSL2. Check the copy before timing. No input crossed the Windows bind mount during the measured passes. This tests guest storage on the same computer, with other work present. A standalone Linux host remains untested.

| Workload | Median mean ms | Median p95 ms | Range of p95 ms |
|---|---:|---:|---:|
| Sequential | 10.03 / 10.53 | 11.67 / 12.46 | 11.66–12.85 / 11.77–12.57 |
| Retained random seeks | 93.01 / 96.52 | 160.16 / 162.33 | 159.21–170.97 / 156.86–175.81 |

Values are baseline / single stream. All 1,440 images and their PTS matched in the parity pass, with 660 sequential and 694 random lens decodes. AVIO bytes again fell by 50% and 49%. The latency ranges overlap here. The advantage on a Windows mount under WSL2 did not persist on guest storage. Keep independent readers unchanged and distinguish AVIO traffic from disk traffic in future experiments.

## Installed checks after input and monitoring changes

[Manual run 53124034423](https://github.com/rippe77/Sisu360/actions/runs/53124034423) at `827bec9` passed Windows MSVC and clang-cl plus Linux GCC and Clang. It included CUDA compilation on the two primary toolchains. The hosted GPU job was skipped. Windows CUDA locally passed seven CTests and 298 Python tests with 11 skips. The installed C++ consumers passed with and without OpenCV on Windows for both CPU and CUDA. These checks cover the truncated packet regression and host counters before the next motion change.

## Camera-axis periodic acceleration

Pixel revision 3 extends the second X4 bias fit in `f686419`. A force periodic in camera coordinates rotates with the sensor. If the [world model](#periodic-acceleration-and-heading) lacks two qualifying blocks, express the residual in the camera axes at each 100 ms bucket midpoint. Fit one recurrence per axis, remove the component explained by a frequency change, then eliminate the three local gravity coordinates from the linear fit. Only bias constraints carry across blocks. Use the same two-second lag, 30 s blocks, 120 s windows, regularization, maximum 5% prediction error and minimum 90% explained residual as for world acceleration. Require two complete supporting blocks in one coordinate system. Quiet windows keep their original path.

Run the 90-case `imu_stress` diagnostic with MSVC 19.44 Release. The three additional 300 s tests in `tests/orientation.cpp` check both signs of a 0.004 rad/s bias and zero bias at 0.2 rad pitch and roll. The previous solver exceeded the 3° direction limit. Also check the horizon against 2° at each sampled half second. Across the 18 camera-axis periodic cases, all four error metrics improved in every row. The largest forward error fell from 86.460° to 1.523° and the largest horizon error from 2.007° to 1.508°. The remaining 72 rows were unchanged, including mixed acceleration with a worst forward error of 86.826°. Keep the original motion gates.

As a sensitivity check, temporary variants using one and four seconds of lag improved fewer cases. One second also increased one maximum forward error by 2.71°. A separate exploratory 200 Hz simulation varied frequency, phase, amplitude, tilt, mixed acceleration, bias, noise and duration over 160 development and 400 second-seed cases. The new fit reduced forward p95 and maximum error in 48 and 97 cases respectively. No other forward metric changed. Horizon p95 rose in 19 cases by up to 0.043° and the maximum rose in 13 by up to 0.170°. These simulations show a tradeoff and do not establish physical heading accuracy.

Repeat the Windows CUDA image comparison with revision 2 and revision 3. Use the same 88 confirmed bare X4 pairs, with motion, three timestamps (first, middle and last), three holds and four 320 × 180 analysis views per hold. Both versions accepted the same 83 proxies and rejected five mismatches. Every requested PTS matched, all 2,988 image pairs were byte-identical and no full-frame downloads occurred. Sampled background CPU usage averaged 22.23% and 23.25%. System disk reads differed substantially between passes. This comparison checks image stability only.

A separate two-frequency experiment added a fourth-order recurrence for windows without enough supporting blocks. With a two-second lag the mixed-case worst forward error decreased to 31.81°, but two mixed cases regressed, one by 16.78°. Leave the experiment out of the estimator.

## Sampling near edges and during reduction

In `tests/test_interpolation.py`, sweep a 10-bit step from 128 to 896 in twelfths of a source pixel and measure BGR16 output in input codes. Bilinear stayed within the plateaus. Catmull-Rom overshot and undershot by 56.89 codes (2/27 of the step). Both plateaus leave room for ringing before the final output clamp.

Use an equidistant horizontal center row covering 256 input samples with 64 outputs. A repeating four-sample stripe with input levels 272 and 752 covers exactly one period per output pixel. Pan through all 16 quarter-sample phases. The ideal area average stays at 512. The peak deviation was 240 codes with bilinear and 300 with cubic. Averaging four samples across each pixel reduced this deviation below 0.05 codes on the chart. The control uses a single horizontal row with constant vertical content.

This synthetic worst case exposes temporal aliasing during reduction. Sharper interpolation alone cannot prevent it. Keep the point filters and bilinear default. Compare a bounded area filter with direct and supersampled delivery on moving textures, including seam and pole views, before adding a new filtering option. Account for extra source reads, temporary memory and kernel time.

## Installed checks after camera-axis motion changes

[Manual run 53125652070](https://github.com/rippe77/Sisu360/actions/runs/53125652070) at `77a390f` passed the four CPU compiler jobs with the new motion and aliasing checks, including NVCC compilation on the two primary toolchains. Hosted GPU runtime was skipped. Windows CUDA locally passed seven CTests and 300 Python tests with 11 skips. The MSVC CPU and CUDA consumers both passed installation with and without OpenCV.

Repeat [the 12-frame reference comparison](#matched-reference-diagnostic) on both Windows CPU and CUDA. Relative PTS matched exactly on both sources. With bilinear output both backends reproduced the original and LRV BGR8 MAEs of 2.873 and 1.662, worst frame p95 of 10 and 5, and maxima of 54 and 24. This camera-relative comparison excludes motion correction.

## Four-ray reduction on moving views

Use the approved 30000/1001 bare X4 pair with the Windows CUDA package at `77a390f`. Repeat the [three seam and wrap trajectories](#moving-seam-and-wrap-comparisons) for 60 camera-relative instants per input. Use BGR16 reusable outputs at 640 × 360, 90° stereographic, and rotate the filter order per instant. For each pose compare single-sample rendering and double-width, double-height rendering reduced with OpenCV 5.1 `INTER_AREA` against a 2560 × 1440 bilinear render reduced to 640 × 360. Use one OpenCV thread. Measure in 8-bit-equivalent BGR codes before rounding. Temporal MAE measures the change in residual between consecutive instants.

| Source and starting yaw | Bilinear MAE | Cubic MAE | 2×2 bilinear MAE | 2×2 cubic MAE | Temporal MAE, bilinear / 2×2 bilinear |
|---|---:|---:|---:|---:|---:|
| Original 82.5° | 1.553 | 1.908 | 0.265 | 0.430 | 2.269 / 0.388 |
| Original −97.5° | 1.535 | 1.887 | 0.264 | 0.416 | 2.269 / 0.392 |
| Original 172.5° | 1.364 | 1.775 | 0.274 | 0.449 | 2.047 / 0.417 |
| LRV 82.5° | 0.235 | 0.865 | 0.047 | 0.640 | 0.352 / 0.075 |
| LRV −97.5° | 0.203 | 0.741 | 0.040 | 0.546 | 0.310 / 0.066 |
| LRV 172.5° | 0.179 | 0.827 | 0.036 | 0.644 | 0.266 / 0.058 |

Every pose used the same decoded frame across all five renders. There were 120 original and 60 LRV decoded pictures and zero decoded-frame downloads. The denser reference approximates the area average of this renderer's bilinear reconstruction. It favors the same reconstruction kernel and cannot verify real-world optical accuracy or superiority to reframe360. The improvement across all six trajectories motivated an optional fused four-ray mode to avoid the large host intermediate.

### Native 2×2 delivery

With `interpolation="bilinear_2x2"`, CPU and CUDA each take four bilinear samples at ±0.25 output pixels along both axes. Apply lens coverage, rolling shutter correction and blending separately for each ray. Average clamped BGR values before quantization. No higher resolution destination is allocated. The interpolation string distinguishes cache entries. Existing modes keep pixel revision 3.

On Windows CUDA compare three ways of rendering one 640 × 360 BGR16 moving world view from the same original X4. Start yaw at 82.5°, increase it by 0.25° per instant, use 90° stereographic projection and hold pitch and roll at zero. Use one decoded instant for all three variants, rotate their order each frame and reuse arrays. Time projection through host delivery including single-threaded OpenCV 5.1 `INTER_AREA` reduction for the 1280 × 720 variant. Exclude decoding. Each pass decoded 660 lens pictures, selected the same 330 distinct PTS and downloaded no full decoded pictures.

First check every output against the separate 1280 × 720 BGR16 render reduced on the host. The largest difference was one 16-bit code and the mean absolute difference was 0.145 codes. The fused operation rounds once. The two-stage operation also rounds the intermediate. Then time three passes of 30 warmup and 300 measured instants without image comparisons.

| Delivery | Median mean ms | Median p95 ms | Range of p95 ms | BGR payload per view |
|---|---:|---:|---:|---:|
| Single bilinear | 1.290 | 2.277 | 2.132–2.516 | 1,382,400 B |
| Double resolution and host reduction | 4.432 | 5.835 | 5.071–6.159 | 5,529,600 B |
| Native 2×2 bilinear | 2.049 | 3.336 | 2.687–3.779 | 1,382,400 B |

Native 2×2 avoided 75% of the BGR transfer relative to double resolution, with lower p95 in every pair. Single bilinear was faster. The host averaged 29.95% CPU usage including 27.66% outside the process (peak interval 36.83%). Available memory stayed above 8.26 GiB, sampled GPU use peaked at 33%, and peak process RSS for all methods combined was 615.89 MiB. Keep these shared-load timings separate from end-to-end playback and export.

Repeat the [12-frame reference check](#matched-reference-diagnostic) using the new mode. Windows CPU and CUDA agreed to three decimal places. On the original, BGR8 MAE versus the encoded reframe360 reference dropped from 2.873 to 2.201, temporal MAE from 3.835 to 2.855 and worst frame p95 from 10 to 7. On the LRV, MAE increased from 1.662 to 1.739, temporal MAE from 1.677 to 1.797 and worst frame p95 from 5 to 6. Do not select one filter for all sources from these short, camera-relative clips.

Windows passed four CPU and seven CUDA CTests, the installed consumers with OpenCV required and disabled, and 312 synthetic Python tests with 11 skips in the CUDA environment. A separate local run passed eight fixture tests. It included CPU projection of downloaded NVDEC surfaces versus CUDA at first, middle and last instants for both X4 rates, their matching LRVs and one MAX original. The four additional 2×2 world views at each instant agreed within one BGR8 code. The regression checks cover CPU and CUDA equivalence. Physical motion accuracy remains open.

## Three-way video-only delivery with load sampling

On Windows, compare `f765716` with the deployed reframe360 0.6.8 executable identified in [the reference diagnostic](#matched-reference-diagnostic). Use the same previously accessed 30000/1001 bare X4 original, no proxy, 120 frames, linear yaw 0° at index 0 to 30° at index 120, pitch and roll zero, stereographic 90° FOV, camera hold, no virtual shutter, no audio. Both use FFmpeg 9.1, NVDEC, BT.709 and 1920 × 1080 H.264 NVENC output. Start a fresh process for every invocation and measure through process exit. Do not mix this series with in-memory view timings.

- **R** runs the unchanged renderer directly with `clip export`, the same shot specification as the [encoded original diagnostic](#encoded-original-diagnostic), `--decoder nvdec --encoder nvenc --color-grade rec709` and a temporary MP4. Check its reported decoder, encoder, verification, frame count and absence of interpolation. Independently check all 120 presentation times and decode diagnostics after timing.
- **B** runs `python examples/video_bench.py --lens bare --rate 30000/1001 --frames 120 --start-pts 0 --step 0.25 --backend cuda --encoder h264_nvenc --prefetch --reuse-output`.
- **G** adds `--interpolation bilinear_2x2` to B. Both Sisu360 paths include Python startup, source open, verification of all timestamps and temporary output cleanup. Each decoded exactly 240 lens pictures with no full-picture downloads.

Use each of the six possible orders once. Sample machine load around each process from the same parent. The CPU column gives the total system busy percentage for R / B / G, including the tested child. All times are seconds. Savings and ratios are relative to R on the same row.

| Order | R | B | G | Saved B | Saved G | R / B | R / G | System CPU % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R B G | 12.695 | 4.110 | 4.253 | 8.585 | 8.442 | 3.089 | 2.985 | 50.1 / 31.2 / 31.5 |
| B G R | 10.663 | 4.340 | 4.235 | 6.323 | 6.428 | 2.457 | 2.518 | 49.1 / 29.6 / 23.2 |
| G R B | 10.480 | 4.347 | 4.545 | 6.133 | 5.934 | 2.411 | 2.306 | 46.6 / 27.3 / 24.7 |
| B R G | 10.564 | 4.233 | 4.224 | 6.331 | 6.340 | 2.496 | 2.501 | 46.1 / 22.8 / 23.9 |
| R G B | 10.539 | 4.405 | 4.326 | 6.134 | 6.212 | 2.393 | 2.436 | 47.2 / 24.1 / 25.8 |
| G B R | 13.431 | 4.225 | 4.166 | 9.207 | 9.265 | 3.179 | 3.224 | 46.5 / 23.6 / 25.6 |

Median process times were 10.614 s (R), 4.287 s (B) and 4.244 s (G). Median savings were 6.327 and 6.384 s. Median paired ratios were 2.476 (2.393–3.179) and 2.509 (2.306–3.224). The two Sisu360 timing ranges overlapped. Both finished faster than the reference on every round. The sample covers one previously accessed recording, with other host work present. Keep the six observations together, including the two slower reference runs. Repeat under quiet conditions before extrapolating.

Both Sisu360 modes used at most 575.54 MiB parent RSS, excluding FFmpeg. Minimum sampled available memory was about 6,616 MiB. Peak sampled GPU utilization per run ranged from 17% to 45% across all three methods. Sisu360 p95 for input through the encoder write was 11.89–12.53 ms with B and 12.61–13.40 ms with G. The full command delivered 27.24–29.20 fps with B and 26.40–28.80 fps with G. The shorter stage time cannot establish end-to-end 30 fps playback. File lengths were constant across repeats at 15,918,472 B (R), 15,073,086 B (B) and 14,713,273 B (G).

After the first three rounds, run each Sisu360 mode once more with `--compare` against the third R output. The independently decoded 120-frame BGR8 differences were as follows.

| Mode | MAE | Worst frame p95 | Maximum | PSNR dB |
|---|---:|---:|---:|---:|
| Bilinear | 1.7233 | 6 | 31 | 40.16 |
| Bilinear 2×2 | 1.6538 | 6 | 32 | 40.38 |

This measures similarity to an encoded reference. The small change in MAE comes with a slightly larger single-channel maximum. Keep quality, cold access, world stabilization, mixed cuts and audio sync open. No default changes follow from this comparison.

### Separate 24 fps sample

Using `f765716` on Windows CUDA, repeat the [moving reduction comparison](#four-ray-reduction-on-moving-views) over 60 consecutive frames around the midpoint of a different approved 24/1 bare X4 pair. Add two trajectories with initial yaw 0° at pitch +88° and initial yaw 1° at pitch −88°. Maintain the same 0.25° yaw step. Compare native 2×2 delivery with the denser bilinear reconstruction in 8-bit-equivalent BGR codes. Each pair of values is single bilinear / native 2×2.

| View | Original MAE | Original temporal MAE | LRV MAE | LRV temporal MAE |
|---|---:|---:|---:|---:|
| Yaw 82.5° | 1.017 / 0.171 | 1.498 / 0.253 | 0.112 / 0.022 | 0.176 / 0.036 |
| Yaw −97.5° | 1.916 / 0.324 | 2.898 / 0.491 | 0.336 / 0.066 | 0.527 / 0.110 |
| Yaw 172.5° | 0.918 / 0.186 | 1.376 / 0.282 | 0.109 / 0.022 | 0.165 / 0.036 |
| Pitch +88° | 1.998 / 0.312 | 2.986 / 0.466 | 0.348 / 0.067 | 0.569 / 0.106 |
| Pitch −88° | 1.343 / 0.216 | 1.988 / 0.321 | 0.242 / 0.047 | 0.385 / 0.075 |

All source PTS matched the requested cadence. The initial seek and sequential reads decoded 124 original lens pictures and 62 LRV pictures. Rendering added no decodes or full-picture downloads. External CPU use averaged 21.25% and sampled GPU utilization reached 100%. This was a quality check. Do not compare these timings against the earlier latency runs.

The independent synthetic slanted lines and moving dots in `tests/test_seam.py` also passed with native 2×2. A reduced CPU visual check showed one continuous line and one moving spot on each side, without a gap or duplicate spot at the center. The real-world alignment and near-object parallax gates remain open.

### Cross-platform checks for the four-ray mode

[Manual CI at f765716](https://github.com/rippe77/Sisu360/actions/runs/53127148194) passed on Windows with MSVC and clang-cl and on Linux with GCC and Clang. The primary compiler jobs also built the CUDA code. The optional GPU runtime job was skipped.

On the local NVIDIA GPU, an offline Debian 13 container under WSL2 ran the same revision with GCC 14.2, NVCC 13.1, FFmpeg 9.1 and OpenCV 5.1. Limit the container to two CPUs and 3 GiB of RAM. Both installed C++ consumers and the dependency check passed. All seven CTests passed with `SISU360_GPU_TESTS=ON`, including the existing-context test. The installed Python package passed the synthetic sphere and 310 tests with 13 skips using `SISU360_TEST_CUDA=1` and `SISU360_TEST_NVENC=1`. No local recordings were included in this Linux check.

## Load during individual access passes

Use the Windows CUDA wheel from the [four-ray check](#cross-platform-checks-for-the-four-ray-mode) with bilinear camera views on the same approved 30000/1001 bare X4. Run `examples/bench.py` with `--backend cuda --lens bare --analysis --width 640 --warmup 30 --frames 300 --reuse-output --host-load --seek-seed 43 --compare-seeks --seeks 30 --json` on the original, then repeat with the matching LRV. Each request delivers four 640 × 360 BGR8 images. Reopening retains OS caches. Both passes of 30 random seeks checked identical timestamps and pixels per input.

| Input | Pass | p95 ms per set | CPU outside process % | Samples | Peak GPU % |
|---|---|---:|---:|---:|---:|
| Original | Sequential | 12.09 | 24.02 | 5 | 26 |
| Original | Reopened | 472.32 | 34.31 | 17 | 41 |
| Original | Retained | 247.27 | 21.52 | 6 | 23 |
| LRV | Sequential | 1.29 | 22.30 | 2 | 34 |
| LRV | Reopened | 215.44 | 17.18 | 6 | 34 |
| LRV | Retained | 28.69 | 28.67 | 3 | 10 |

The original averaged 30.58% outside the process over the entire run and the LRV averaged 20.05%. The two passes on the original with random access differed by nearly 13 percentage points. The LRV sequential interval lasted only 0.31 seconds. Treat it as a short sample. Background work included concurrent development on the host. Aggregate counters cannot attribute a spike to a specific VM. Keep this single run as a monitoring check. Use repeated comparisons under matched load for performance decisions.

Sequential runs decoded 660 and 330 pictures including warmup. Each random pass decoded 694 and 347 respectively. No rendering step triggered a decode or full-picture download. All boundary samples contributed to the overall extrema. The earlier diagnostic missed a 30% GPU reading on the LRV when polling alone saw at most 13%. Tests now check that the full report includes the samples at pass boundaries.

## CPU encoding at similar file sizes

Isolate CPU encoding on Windows with both encoders in one FFmpeg 9.1 executable (`n9.1-70-g8012bd6348`, GPL build). Use the same 120-frame original and stereographic pan as [the three-way video trial](#three-way-video-only-delivery-with-load-sampling). Render once per series with the CUDA package at `f765716`, single bilinear sampling and BGR16. Convert through the video benchmark's BT.709 limited-range filter to a temporary 1920 × 1080 YUV420P file. Encode those same bytes at 30000/1001. Delete local intermediates after each series. Exclude source decode, projection and color conversion from these times.

Request `-threads 2 -profile:v high -g 60 -movflags +faststart`. Use `-rc_mode bitrate -allow_skip_frames 0` for libopenh264 and select the listed preset for libx264. Use single-pass bitrate targets and allow the encoder to choose picture types. Keep scene changes and encoder defaults otherwise. The initial 8 Mbit/s targets delivered 7.979 Mbit/s for OpenH264 and 8.762 Mbit/s for x264 fast. Adjust target rates to compare similar final file sizes on this short sample. This experiment uses different rate control from the default CRF and capped export diagnostics.

| Encoder | Target bit/s | MP4 Mbit/s | Median wall s | Range s | Runs | PSNR dB | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| libopenh264 | 8784919 | 8.761 | 1.557 | 1.499–1.817 | 7 | 38.685 | 0.950821 |
| libx264 fast | 8000000 | 8.762 | 10.088 | 9.847–10.481 | 3 | 38.394 | 0.952131 |
| libx264 veryfast | 8000000 | 8.757 | 2.564 | 2.166–2.871 | 3 | 38.202 | 0.950885 |
| libx264 ultrafast | 8349411 | 8.763 | 0.462 | 0.454–0.479 | 3 | 36.358 | 0.929625 |

Time the encoder command through exit, including raw input, MP4 writing and startup. Verify decoded timestamps, frame count and format separately after every encode. Score one output per setting against its raw input with the FFmpeg PSNR average and SSIM All filters. The OpenH264 row includes the two additional control pairs from the faster preset checks. OpenH264 scores repeated across the three scored outputs. Whole-system CPU consumption during the timed commands ranged from 19.9% to 48.9%, including the encoder and unrelated work. Available memory stayed above 6.7 GiB. Keep wall times provisional.

OpenH264 was quicker than x264 fast and veryfast on this sample. The best PSNR and best SSIM occurred with different encoders. Ultrafast finished quickest with a lower score on both metrics. Repeat on longer scenes with motion, low light and fine texture and check perceptual quality before choosing any production encoder. The Windows SDK now exercises CPU video verification with OpenH264. Keep the existing default and the matched NVENC comparison unchanged.

## Moving 1080p with per-pass load sampling

Run the [moving FFmpeg 9.1 case](#sustained-x4-delivery-with-ffmpeg-91) at `caaa0d3` on Windows with the CUDA package from the four-ray check and two OpenMP threads. Use `--backend cuda --views 1 --host-load` and vary `--interpolation` between `bilinear` and `bilinear_2x2`. Each round measures the 30000/1001 bare X4 original then its matching LRV. Start with 2×2 for the original in rounds one and three, reverse in round two, and use the opposite order for the LRV. Each fresh process discards 30 warmup instants and delivers 300 moving 1920 × 1080 BGR8 images to host memory. Check aggregate machine load before each process and summarize the sequential interval separately.

| Source | Filter | Views/s, median | Request p95 ms, rounds 1 / 2 / 3 | Render p95 ms, median | CPU outside process % | Peak RSS MiB |
|---|---|---:|---|---:|---|---:|
| Original | Bilinear | 98.43 | 12.603 / 12.720 / 12.594 | 3.492 | 41.48 / 37.86 / 23.24 | 597.04 |
| Original | Bilinear 2×2 | 82.05 | 14.162 / 14.885 / 15.805 | 5.510 | 24.96 / 28.44 / 22.54 | 597.09 |
| LRV | Bilinear | 650.02 | 2.240 / 1.947 / 1.854 | 1.742 | 42.48 / 35.73 / 27.94 | 243.49 |
| LRV | Bilinear 2×2 | 258.78 | 4.560 / 5.382 / 4.913 | 4.748 | 43.47 / 43.10 / 17.51 | 243.30 |

All twelve runs completed. Each original run decoded 660 pictures and each LRV run decoded 330. No rendering call decoded another picture or downloaded a full source frame. Median run p95 increased from 12.603 to 14.885 ms on the original and from 1.947 to 4.913 ms on the LRV. The 2×2 mode had higher p95 on every pair. Sequential intervals included 5–6 samples on originals and 2–3 on LRVs. Minimum observed available memory was about 4,038 MiB and sampled GPU utilization peaked at 91%. Other host work varied substantially. These timings exclude display, playback pacing, consumer work and encoding. They do not validate pose accuracy or establish a production preview rate.

### CPU video verification on the installed packages

On Windows the SDK with libopenh264 previously skipped 12 checks in the video and host load suites without NVENC. With `caaa0d3` all 26 checks passed, including detection of concealed damage, exact timestamps and output reuse. The expanded CPU subset including chroma passed 36 tests with one GPU-only skip. The corresponding GPU run including benchmark, video, host load, lens, decoder and chroma tests passed 89 tests with NVENC enabled and automatic H.264 fixture selection.

The CPU package also completed `examples/video_bench.py --lens bare --backend cpu --step 0.25 --width 640 --height 360 --frames 24 --start-pts 0 --rate 30000/1001 --reuse-output --host-load` with `--encoder libopenh264` and separately with `--encoder libx264` on the same approved X4 original. Each decoded 48 lens pictures and verified the temporary MP4. Initial system CPU load was 42.7%. The two defaults produced different sizes, 244,028 and 459,491 bytes respectively. Keep the timings out of the matched-size comparison.

Repeat the 26 CPU video and host load tests with the Windows FFmpeg 9.1 GPL executable first on PATH. The fixture selector chose libx264 and all 26 passed. The installed Sisu360 CPU package and native SDK were unchanged. The system averaged 27.38% CPU utilization with at least 6,129 MiB available in the samples.

[Manual CPU CI at caaa0d3](https://github.com/rippe77/Sisu360/actions/runs/53129749884) passed all four installed-library and wheel jobs on Windows (MSVC and clang-cl) and Linux (GCC and Clang). The separate GPU runner job was skipped. The [earlier CUDA build and runtime checks](#cross-platform-checks-for-the-four-ray-mode) cover the same native projection code.

Rebuild and install the CUDA wheel at `caaa0d3` on Debian 13 under WSL2. Limit the offline container to one CPU and 2 GiB of RAM. The sphere and 84 of the 89 targeted GPU suite tests passed with automatic fixture selection. Five host load tests skipped because this container lacked psutil. Both CPU CI jobs on Linux install psutil. No camera footage was included in CI or this GPU check.

## Front and rear alignment

Use the installed Windows CPU package with the same renderer as `6a0a6cc`. The new private diagnostic `Frame._lens_samples(view)` returns both optical projections before lens weighting, without clipping or rounding. It uses single-ray host projection from CPU or downloaded NVDEC surfaces. An invalid lens contributes three NaNs so real black pixels remain valid. Test both validity masks against an independent synthetic lens inversion. Reject CUDA-resident inputs without an implicit full-frame download. Reject supersampled views because lens visibility can differ per subray.

Run `python examples/seam_alignment.py --lens bare --frames 12` on the original and add `--proxy` for the matching LRV. Each camera-relative view is a 192 × 1080 central strip of a 1920 × 1080, 90° rectilinear image at yaw −90° or +90°. Require exact native PTS and at least one lens per ray. Match 19 front-lens patches per seam per frame against the corresponding rear-lens strip. Each 40 × 40 patch uses zero-mean normalized correlation on grayscale samples in 8-bit-equivalent units. Reject patches with standard deviation below 3, search boundary peaks at ±24 px, correlation below 0.8, competing peaks within 0.03 outside a four-pixel neighborhood or reverse error above 0.75 px. Refine both coordinates with three-point parabolas. All four known synthetic offsets, including a 20 px disparity, matched within 0.15 px per component. Blank, ambiguous and out-of-coverage cases gave no matches.

**Training sample.** Use the start of the same approved bare 30000/1001 X4 pair as the video check. Of 228 candidates per seam, original left and right had 78 and 80 accepted observations with p95 displacement 3.49 and 0.62 px. The LRV had 79 and 44 with p95 5.38 and 2.60 px. The original component medians rounded to hundredths of a pixel supply the trial arguments `--left-shift -2.56 1.54 --right-shift 0.08 -0.24`. Apply exactly the same arguments on all other clips.

**Held-out test.** Take eight consecutive frames from the middle of ten different approved bare X4 recordings and their verified LRVs, six at 30000/1001 and four at 24/1. Apply half of each shift to each projected grayscale strip in opposite directions with a smooth taper outside the blend. The four-pixel relative bound limits movement to two pixels per side. Compare unmodified and adjusted lens samples on the same frames. Report p95 shift magnitudes at patch locations accepted by both methods, then take the median across measurable clips. Also measure mean absolute lens disagreement on all overlapping samples in the fixed blend band (absolute normalized forward component below 0.025). No adaptive fitting or production blending changes.

| Input | Seam | Matches before / after / common | Median p95 px before / after | Clips improved / worse / no matches | Median band MAE before / after |
|---|---|---:|---|---:|---|
| Original | Left | 734 / 794 / 709 | 3.890 / 5.960 | 2 / 8 / 0 | 14.990 / 17.219 |
| Original | Right | 744 / 741 / 734 | 4.081 / 3.769 | 6 / 3 / 1 | 9.421 / 8.580 |
| LRV | Left | 280 / 297 / 242 | 4.054 / 5.289 | 2 / 8 / 0 | 12.078 / 12.783 |
| LRV | Right | 352 / 358 / 336 | 5.585 / 5.507 | 5 / 4 / 1 | 6.158 / 5.989 |

Each row had 1,520 candidates. All sampled rays were covered by both lenses. One right-hand scene yielded no matches in either source and one left LRV scene had only one common match. Accepted samples can include close subjects, moving objects and projection or timing errors. Correspondences recur across consecutive frames. These are exploratory observations with unknown physical depth. A better average after interpolation can reflect smoothing. Reject global shifts. Keep the distant-landmark gate open and test temporally separated estimates on other footage. This was a quality run under concurrent work, with 28.74% average CPU activity outside the process and 66.20% in the busiest sampled interval.

Windows MSVC CPU and NVCC 12.8 packages passed the sphere and four CPU and seven GPU-build CTests. Both external installed consumer checks worked with OpenCV 5.1 and with OpenCV disabled, including the negative strict check. The CPU lens and seam subset passed 34 tests, with four optional GPU tests skipped. The GPU-enabled run passed 92 tests including the zoom, seek and host-load checks. A seek to PTS 1 in the synthetic chart decoded an earlier picture too. The regression test compares the work with direct seeking and verifies the returned PTS separately.

### Estimating a shift one second earlier

At `7783490`, take ten more verified X4 pairs with no recording in common with the training or held-out clips above. Use the first six remaining 30000/1001 and four 24/1 pairs of at least four seconds. Use NVDEC on Windows, downloading each decoded frame for host analysis. At the middle frame minus 30 or 24 native frames respectively, fit each seam independently on four consecutive frames. Require eight matches spanning at least three frames. Use the component median limited to a Euclidean magnitude of four pixels. Freeze the shift, seek to the middle and measure the next eight frames with the same method. Fit and score each source type independently.

| Input | Seam | Fits out of 10 | Improved / worse / no common matches | Common locations | Median p95 px before / after |
|---|---|---:|---|---:|---|
| Original | Left | 8 | 6 / 2 / 0 | 716 | 2.918 / 2.774 |
| Original | Right | 5 | 3 / 1 / 1 | 302 | 2.117 / 1.856 |
| LRV | Left | 5 | 3 / 1 / 1 | 197 | 3.399 / 3.210 |
| LRV | Right | 4 | 3 / 0 / 1 | 87 | 3.784 / 2.990 |

Only 19 of 40 seam and source combinations supplied a fit and at least one common location. Of those, 15 improved and four worsened. Two left original estimates relied on just one and two common locations when scored. On a right original with 63 common locations p95 grew from 1.968 to 3.214 px. Keep this experiment offline. Test estimates with spatially distributed landmarks, depth labels and temporal consistency through the complete transition. Average outside CPU load was 24.97%. No speed comparison was made.

## X4 shutter clock consistency

At `a64c73d`, a synthetic 30-frame shutter series with an extra 900 µs per interval on both lenses passed validation. The last exposure was 26.1 ms late despite the adjacent checks. Another fixture accumulates error and returns to nominal by the last frame. A third swings from −800 µs to +800 µs over two interior intervals. Check both signs and retain the high timestamp test near the unsigned 64-bit limit.

Measure the shared shutter stamps in the approved bare recordings independently of the orientation solver. Exclude sensor pre-roll and post-roll. Compute the rate error between the first and last video stamps relative to the exact movie cadence. For each recording also measure the largest absolute phase difference from the declared first stamp and the largest excess over a 100 ppm allowance on any pair of video stamps.

| Cadence | Clips | Observed rate error ppm | Largest phase difference µs | Largest adjacent error µs | Largest excess µs |
|---|---:|---|---:|---:|---:|
| 24/1 | 16 | −15.61 to −14.40 | 4,182 | 107.67 | 103.50 |
| 30000/1001 | 72 | +30.63 to +41.73 | 22,578.67 | 79.67 | 78.99 |

A fixed 1 ms cumulative cutoff would reject genuine recordings. Keep the existing per-frame, initial and lens-pair checks. For any interval of nominal duration T now require an absolute elapsed-time mismatch at most 1 ms + 0.0001 T. The rate allowance exceeds twice the largest observed clip rate discrepancy. It is an engineering limit for the experimental profile, without a manufacturer guarantee. Compute both signed envelopes in one pass with two extrema per lens. Subtract integer stamps before converting to double. Continue using the actual exposure times to select IMU poses.

The new MSVC CPU package accepted all 88 original motion tracks. All four CTests passed, including the new positive and negative drift and excursion fixtures. The timestamp and orientation Python subset passed 28 tests with one local fixture skipped. This check detects clock inconsistency. It cannot determine camera lag or prove correspondence with scene motion.

## Synthetic comparison of reframe360 and Orbis core

On 2027-01-01 an isolated Windows investigation compared two existing stitchers to a known virtual camera. This was an exploratory test for the [algorithm plan](superpowers/plans/2026-12-31-sisu360.md#algorithm-development-and-verification). Sisu360 did not participate. No camera footage, GPU stitcher, stabilization or throughput comparison was involved. Rebuild the fixture as a repeatable test in C1 before using it for acceptance.

- The reframe360 executable reported 0.6.8 and matched the deployed SHA-256 `ff76bc68334ba10d7b613d42dc4c5f96107622d9b78c05555be66a3fcfee10dd`. Exact source provenance remains unknown. Use software decode, camera hold, bare lens, zero virtual shutter, Rec.709 and no audio.
- [Orbis b8c4d31](https://github.com/Schabo/orbis-reframe/tree/b8c4d31a7678539c204737f46c0e95a97b3da6b6/lib/orbis-core) built in a separate CMake parent using Ninja, MSVC 19.44, C++20, Threads and OpenCV 5.1. The core and CPU seam-flow targets built without Qt. The upstream test needed `_USE_MATH_DEFINES` for `M_PI`. Both CTests passed. The driver called the CPU flow, color, veil and fade routines with their temporal windows. First render the unmodified equirectangular projection at 4608 × 2304 and resample with Lanczos. In a separate scratch build replace only the output ray generation with matching rectilinear rays. Both approaches gave the same ordering on every row below. These are library experiments, without the editor's Vulkan path.
- Use two ideal 1536 × 1536 opposing MEI lenses, mirror 1, focal length 648 px, center (768, 768), no distortion, optical centers 33 mm apart. Generate an 8-bit grayscale pattern from sinusoids and a narrow curved stripe on a plane. Evaluate each lens independently from its own center. Feed lossless PNG tracks in a synthetic camera container to reframe360 and the corresponding uncompressed samples to Orbis. Generate the expected image from the midpoint. The fixed view looks across the right seam at yaw +90°, horizontal FOV 50°, pitch and roll zero, 640 × 360 at 30 fps.
- Translate the planar pattern 2.25 output pixels per frame. For crossings move a foreground object from −105 to +105 px relative to the center over 21 frames at 0.70 m against a background at 8 m. Use a textured 108 px panel and a bright 10 px pole separately. Compare the direct rays after ProRes 422 HQ encoding on both sides using FFmpeg 9.1. Check frame counts and every output PTS before scoring. Compute local SSIM on decoded 8-bit gray with an 11 × 11 Gaussian, σ 1.5, constants (0.01 × 255)² and (0.03 × 255)². Average over columns [296, 344) and rows [5, 355), then over frames. A higher value indicates closer agreement with the synthetic target in this band.

<details>
<summary>Chart definition for the repeatable fixture</summary>

Use zero-based indices, angles in radians and positive modulo. Set the view focal length `F = 320 / tan(25°)`. For the ideal image use `u = column − 319.5`, `v = row − 179.5` and lens offset `b = 0`. For lens sign `s = +1` (front) or `−1` (rear) use `b = 0.0165 s` metres. For `x = (column − 768) / 648` and `y = (row − 768) / 648` set `u = F (x² + y² − 1) / (2x)` and `v = F y / (s x)`. Fill only the front image's rightmost and the rear image's leftmost 460 columns with the scene. The rest is gray 105. Both lenses use a 90° calibration roll and zero distortion, with the front track first.

Use the following texture for background (j = 0) and foreground (j = 1). Round to the nearest 8-bit code after evaluating the scene.

```text
e = (u + 14 sin(0.045 v) + 126 j) mod 65
T(u,v,j) = 112 + 26 j + 30 sin(0.097 u + 0.013 v) + 22 cos(0.143 v − 0.044 u)
           + 17 sin(0.263 u + 0.084 v) + 9 cos(0.63 u − 0.32 v)
           + 39 clamp(3 − |e − 28|, 0, 1)
```

For plane and band cases subtract `2.25 (frame − 4.5)` from u. A plane at distance d metres samples `T(u − b F / d, v, 0)`. Zero parallax uses infinite d. For the brightness case add `9 b / 0.0165` codes. For the vertical case add `1.6 b / 0.0165` to v. For bands use the foreground texture at 0.70 m when `floor((v + 198) / 53)` is even and background at 8 m elsewhere.

For crossings keep the background stationary at 8 m. Set `p = u − b F / 0.70 − 10.5 (frame − 10)`. Use `T(p,v,1)` where `|p| < 54` for the panel, or 220 where `|p| < 5` for the pole. Use background elsewhere.

</details>

| Right seam scene | Frames | reframe360 SSIM | Orbis CPU direct rays SSIM |
|---|---:|---:|---:|
| Zero parallax control | 10 | 0.997 | 0.995 |
| Plane at 4 m | 10 | 0.996 | 0.939 |
| Plane at 1.2 m | 10 | 0.995 | 0.693 |
| Plane at 0.42 m | 10 | 0.987 | 0.116 |
| Alternating horizontal bands at 0.70 and 8 m | 10 | 0.644 | 0.447 |
| Moving panel | 21 | 0.441 | 0.569 |
| Moving pole | 21 | 0.630 | 0.788 |
| Plane at 4 m with opposite 9-code brightness offsets | 10 | 0.996 | 0.947 |
| Plane at 1.2 m with opposite 1.6 px vertical offsets | 10 | 0.963 | 0.654 |

The same ordering held for the moving subjects with the unmodified Orbis panorama path (0.569 and 0.788). A better average concealed a defect. At frame index 10 the pole should cover ten columns at gray level 220. In the central 84 columns, the brightest column averaged over the middle 350 rows reached only 144.4 for reframe360 and 162.6 for direct Orbis. Neither cleared 170, a diagnostic threshold used to count bright runs in this chart.

The ideal midpoint view favors geometry that stays close to a single pinhole. A locally smooth warp can score poorly even where a viewer sees no double edge. Periodic texture can produce ambiguous matches. Sampling, conversion and encoder differences remain visible in the zero-parallax control. These short sequences cover one synthetic orientation, one texture family and one direction. Use separate object and temporal measurements, additional unseen scenes and independent X4 review before selecting a renderer.

### Installed fixed blend control

Windows x64, MSVC 19.44 Release, FFmpeg 9.1, installed CPU wheel at `50eb09a`, pixel revision 4, NumPy 2.6. The [reproducible chart](../tests/seam_scene.py) uses the same scene definitions as the exploratory comparison. Each of the 18 central sensor images matched the original generator byte for byte. The exact moving center is now `10.5 * (frame - 10)`, with strict open edges. Seven of the 112 right-side midpoint frames differ from the exploratory images by one boundary column due to the earlier floating-point evaluation. Regenerate all sides of a comparison together.

Single-frame tests used full-range packed Y4M, no encoder, explicit bare lenses, camera coordinates, 640 × 360 rectilinear, 50° horizontal FOV, cubic luma and yaw ±90°. At index 4, the fixed blend scored 0.99769 band SSIM for zero parallax, 0.47454 at 1.2 m and 0.32046–0.32047 at 0.42 m. On both seams the pole at index 10 reached only 141.83 against the expected 220, with zero detectable runs at the 170 threshold. This is a known failure in the fixed control. These individual frames do not establish sequence quality.

The [local sequence driver](../examples/compare_seam.py) reproduced all 112 frames at +90° and forward motion on Windows with the installed CPU wheel at `f73afb3`, FFmpeg 9.1 and deployed reframe360 0.6.8 (SHA-256 `ff76bc68334ba10d7b613d42dc4c5f96107622d9b78c05555be66a3fcfee10dd`). The packed Y4M and two lossless PNG tracks had identical gray sample hashes. Both routes used 30 fps, the same camera keys and the profile above. Every timestamp and frame count matched. No output frame failed coverage. Scores are mean band SSIM versus midpoint truth. The two ProRes columns include color conversion, precision and encoder differences. The deployed binary has no raw tap.

| Scene | Fixed raw | Fixed ProRes HQ | Deployed ProRes HQ |
|---|---:|---:|---:|
| Zero | .99760 | .99634 | .99669 |
| Far | .60330 | .60300 | .99623 |
| Plane | .47403 | .47337 | .99511 |
| Near | .31898 | .31904 | .98696 |
| Gain | .60100 | .60091 | .99623 |
| Tilt | .50004 | .49940 | .96257 |
| Layers | .49021 | .49027 | .64446 |
| Wide | .47683 | .47660 | .44095 |
| Pole | .76009 | .75931 | .63083 |

The fixed raw pole disappeared in 3/21 frames and the deployed ProRes pole in 2/21. Neither had double runs. Maximum position error when visible was 16.5 and 15 pixels respectively. The higher mean in the fixed control conceals a lost object. Both fail that case.

### X4 seam port against the pinned fork

Windows x64, MSVC 19.44 Release, FFmpeg 9.1, installed CPU and NVCC 12.8 packages. The [local diagnostic](../tests/reference/reframe360-9695556.md) was built from `9695556`. The unmodified build passed the same 120 Blood tests. A five-frame synthetic export matched byte for byte with tracing enabled. The deployed binary remains a separate comparison.

For each real input use the first eight consecutive source frames, one view at source rate, the camera hold, yaw +90°, pitch and roll 0°, rectilinear 50° horizontal FOV, 640 × 360, bare lens, zero virtual shutter, no grading, no audio, CPU reference decoder. Check the source index and exact relative PTS. Use `clip-export` for originals and `shot-preview` for LRVs. The former silently resolved an LRV to its original in an initial attempt. That run was excluded. Check the diagnostic's `decode_px` against the actual 3840 or 832 pixel lens height. Both streams use full-range BT.709 8-bit 4:2:0.

Compare RGB48 before encoding to Sisu360 BGR16 after channel reversal. Divide absolute channel differences by 257 for an 8-bit scale. Each row covers eight frames. Band MAE uses columns 296–343 over the full height. The last column is the worst individual channel difference over all eight frames. The Sisu360 candidate uses cubic luma and the ported seam with direct per-pixel rays.

| X4 take and rate | Input | Fixed CPU MAE | Port CPU MAE | Port CPU band MAE | Port CPU maximum |
|---|---|---:|---:|---:|---:|
| A, 30000/1001 | Original | 2.037 | .10465 | .22360 | 4.75 |
| A, 30000/1001 | LRV | 1.199 | .04895 | .11288 | 2.68 |
| B, 24/1 | Original | 6.947 | .07111 | .15255 | 3.20 |
| B, 24/1 | LRV | 4.517 | .04147 | .09336 | 1.98 |
| C, 30000/1001 | Original | 12.675 | .10890 | .23746 | 31.49 |
| C, 30000/1001 | LRV | 7.859 | .04536 | .12041 | 25.05 |

Across all 5,760 angular measurements per backend the discrete choices, refined displacements and all three filtered color differences matched the diagnostic exactly after JSON parsing. The first implementation used float projection for the overlap grid. On take A it matched all choices but differed on 88 displacements. Keeping the original coefficients and grid arithmetic in double until the final float coordinate resolved the mismatch. Independent 8-bit and 10-bit ramps confirmed the conversion to left-aligned limited-range P010 samples. The synthetic grid test checks crop, rotation, chroma pairing and all 13 distortion terms, including optional nonzero coefficient 15. Physical evidence for a nonzero fifth radial term remains open.

Device-resident NVDEC and CUDA projection also made eight measurements per input, with zero full-frame downloads. Mean errors against the same CPU reference differed from the CPU values by at most .00001 after rounding. The largest CUDA difference was 31.52. The overlap gather currently uploads 34,080 coordinate pairs and downloads 34,080 YCbCr pairs per new measurement. The test compares the numeric contents, not transfer speed. The worst local errors require an isolated comparison of reference cell interpolation and direct rays. These are short reproduction checks, not a quality or replacement decision.

### Reference cell interpolation

The same Windows inputs, settings and raw traces as above, plus the first eight frames of one original GoPro MAX 5.6K EAC recording at 30000/1001. Pixel revision 5, `interpolation="reframe"`, `seam="reframe"` on X4 only. Each row gives absolute differences in 8-bit channel units before encoding. The CPU and CUDA wheels used software decode and device-resident NVDEC respectively.

| Input | CPU MAE | CPU maximum | CUDA MAE | CUDA maximum |
|---|---:|---:|---:|---:|
| A original | .00156 | .13619 | .00150 | .13230 |
| A LRV | .00092 | .07004 | .00090 | .07004 |
| B original | .00102 | .07782 | .00098 | .07782 |
| B LRV | .00071 | .05837 | .00070 | .05447 |
| C original | .00107 | .14397 | .00104 | .12062 |
| C LRV | .00045 | .07393 | .00044 | .05837 |
| MAX original | .00029 | .01946 | .00030 | .01946 |

Matching the fork's interpolation of lens positions, weights and color offsets over 8 × 8 cells accounts for the large local differences on C. Both paths still matched all 5,760 X4 angular records exactly. The CUDA path downloaded no full decoded pictures. The MAX chart independently checks both sides of a cube edge, the duplicated 64 columns, small views and partial cells. The X4 chart checks a known color step across a sequence, including interpolation beyond the last output sample, and rejects uncovered rays. These checks cover one real camera direction and a short interval. They establish reproduction in that interval only.

For the [synthetic driver](../examples/compare_seam.py), add `--case all --seam reframe --interpolation reframe` and the same deployed executable as the fixed control. All 112 frames at +90° rendered without missing coverage. Here is band SSIM against independent scene truth, with encoded results compared after separate ProRes HQ round trips. The CPU wheel extension SHA-256 was `434db76a63e56bab8afc2a709ffc4907fe41a61cbde766937c7d4e5d80b453d5`.

| Scene | Direct rays raw | Cells raw | Cells ProRes | Deployed ProRes |
|---|---:|---:|---:|---:|
| Zero | .99729 | .99731 | .99605 | .99669 |
| Far | .99684 | .99687 | .99561 | .99623 |
| Plane | .99572 | .99575 | .99451 | .99511 |
| Near | .98759 | .98760 | .98641 | .98696 |
| Gain | .99684 | .99688 | .99561 | .99623 |
| Tilt | .96214 | .96318 | .96197 | .96257 |
| Layers | .64803 | .64493 | .64472 | .64446 |
| Wide | .44063 | .44140 | .44137 | .44095 |
| Pole | .63017 | .63125 | .63095 | .63083 |

Direct rays, cells and the deployed reference each missed the moving pole in 2 of 21 frames. Each saw one run in the other 19, with up to 15 pixels of position error. The center peaks were 144.95, 145.14 and 144.43 respectively against 220. This is a shared image limitation. Preserve it as a port comparison case.

With `--yaw -90 --direction -1`, all 112 frames rendered. Cells and deployed ProRes each missed 1 of 21 pole frames with 15.5 px maximum position error on the remainder. The raw and deployed center peaks were 144.39 and 143.74. The largest absolute band SSIM difference between the two encoded paths across the nine scenes was below .0007.

### Reference orientation

The [fork comparison](../tests/reference/reframe360-9695556.md#compare-the-installed-wheel) uses the same Windows settings, yaw, FOV, eight frames from the start and unencoded 16-bit channel comparison as the cell experiment. Test three bare X4 originals A–C, their three LRVs and three original MAX recordings. Keep cell sampling and the seam fixed, then select `orientation="reframe"` for the stabilized holds. For `camera` the solver has no effect. All 36 input and hold combinations passed the timing and geometry checks on each backend. The 288 comparisons per backend reuse the same 72 decoded instants across four holds. Each row gives the worst of three per-clip mean absolute differences, worst nearest-rank p95 and maximum single-channel difference on a 0–255 scale. Angle is the largest difference in degrees after composing all camera-from-view matrices, including readout.

| Input | Hold | CPU MAE | CUDA MAE | p95 either | CPU maximum | CUDA maximum | Angle either |
|---|---|---:|---:|---:|---:|---:|---:|
| X4 | camera | .00156 | .00150 | .00778 | .144 | .132 | .0000025 |
| X4 | world | .00213 | .00206 | .00778 | .128 | .132 | .0000031 |
| X4 | camera_heading | .00215 | .00209 | .00778 | .152 | .132 | .0000033 |
| X4 | fpv | .00154 | .00149 | .00778 | .128 | .128 | .0000026 |
| LRV | camera | .00092 | .00090 | .00389 | .074 | .070 | .0000025 |
| LRV | world | .00109 | .00107 | .00389 | .066 | .082 | .0000031 |
| LRV | camera_heading | .00109 | .00108 | .00389 | .078 | .062 | .0000033 |
| LRV | fpv | .00092 | .00090 | .00389 | .074 | .074 | .0000026 |
| MAX | camera | .00037 | .00039 | .00389 | .019 | .019 | .0000025 |
| MAX | world | .00054 | .00053 | .00389 | .105 | .105 | .0000030 |
| MAX | camera_heading | .00052 | .00052 | .00389 | .195 | .031 | .0000040 |
| MAX | fpv | .00044 | .00044 | .00389 | .051 | .051 | .0000027 |

Across each backend's 23,040 X4 angular records, all five fields matched exactly. In the 216 CPU control comparisons with `--orientation native`, X4 world and heading differed from the fork by up to .769° and .753° respectively, with worst original MAE 29.48 and 29.42. FPV stayed within .0000026° on X4. For MAX the worst native angle was .000107°, yet isolated pixels differed by up to 61.5 levels. Check cube-face transitions independently. Neither solver has independent ground truth on these recordings. The reference trace identifies source indices and rates. Independent matching of the original file and native timeline is still required.

#### Long motion controls

Build `cmake --build build/release --target imu_stress` and run the executable once without arguments and once with `--reframe`. The two invocations use identical 200 Hz observations and analytic truth. Each row covers 18 combinations of duration (76, 180 and 300 s), motion amplitude (.2 and .65 rad) and gyro bias (zero or opposite signs at .004 rad/s per axis). Values are the largest per-run nearest-rank p95 angular error in degrees across each set of 18, Windows MSVC Release. Forward error measures the optical axis with respect to truth. It includes tilt.

| Acceleration | Native horizon | Fork port horizon | Native forward | Fork port forward |
|---|---:|---:|---:|---:|
| None, faster turns | .0010 | .148 | .134 | 16.01 |
| None | .0013 | .166 | .150 | 33.33 |
| Camera periodic | 1.389 | 1.775 | 1.092 | 61.44 |
| Camera mixed | 1.748 | 1.735 | 82.07 | 62.06 |
| World periodic | .865 | 1.144 | 2.888 | 164.44 |

The port also classifies two seconds of perfectly uniform gyro yaw as evidence for stationary bias. The synthetic CTest checks this behavior and a separate 59.5 s forward error of 9.033°. These negative controls measure reproduction. Short images cannot establish long-term orientation accuracy. The native solver still has a severe failure in the mixed-acceleration case. Retain both implementations for controlled tests.

A separate test fed the same 60,001 timestamps and C++ float vectors to the unmodified Blood `OrientationTrack.solve` at `9695556`. With .2 rad amplitude, .1 rad/s yaw frequency and bias (−.004, +.004, −.004) rad/s, the 300 s clean forward p95 and maximum were 33.32966° and 35.26623°. With zero bias, the maximum was .00023°. With world-periodic acceleration the corresponding p95 and maximum were 164.44251° and 179.08362° with bias, and 153.28144° and 165.63292° with zero bias. The fork reproduces the large error on the same samples. These adversarial synthetic results do not describe the prevalence of drift in camera footage.

An [independent double-precision Blood generator](../tests/reference/reframe360-9695556.md#reproduce-the-long-orientation-controls) reproduced the worst forward error to .0001°. No full second qualified as stationary in either bias pass. With periodic acceleration, the fitted body Y bias was −.00940434 rad/s for a true +.004 and −.00995566 for a true zero. For clean samples with the same biases the final estimates were +.00189745 and approximately zero. In this example the gravity fit interprets periodic acceleration as constant gyro error even with a perfect gyro. This is separate from the stationary-rate problem.

#### Sequence and image checks

The [manual matrix on `0b0212e`](https://github.com/rippe77/Sisu360/actions/runs/53145354967) passed Windows MSVC and clang-cl and Debian GCC and Clang, including installed C++ consumers and Python wheels, Linux sanitizer tests and CUDA compilation with both primary compilers. GPU runtime was skipped on CI. The corresponding Windows release builds passed six CPU and nine CUDA CTests locally. The installed CPU wheel passed 383 tests with 25 optional skips. The selected CUDA suite passed 72 with one optional skip. The camera checks below used Windows NVDEC and CUDA hardware locally.

Complete X4 traces used the same conditions as above and the ported solver at pixel revision 5. Take B (24 fps) used `camera_heading`, C (30000/1001) used `world`. The start, middle and last pictures were included in each sequence. All 67,920 seam records per backend matched across the 566 original and LRV frames. Maximum angular difference was .0000045°. Nearest-rank channel p95 was one code in 16 bits for every run. Results in the table are in 8-bit channel units before encoding.

| Input | Frames | CPU MAE | CUDA MAE | CPU maximum | CUDA maximum |
|---|---:|---:|---:|---:|---:|
| B original | 211 | .001098 | .001064 | .167 | .167 |
| B LRV | 211 | .000684 | .000670 | .066 | .066 |
| C original | 72 | .001055 | .001033 | .187 | .167 |
| C LRV | 72 | .000479 | .000471 | .089 | .078 |

The [independent image check](../examples/imu_drift.py) used four 480 × 320 pinholes with 90° FOV, `world`, CUDA, the reference seam and cell sampling. Compare the native and ported solvers on the same first 21 samples at stride 3. Of 20 consecutive pairs per run, take A produced no reliable fits on either original or LRV. Take B gave 18/18 accepted pairs on the original (native/port) and 17/18 on the LRV. Take C gave 16/16 and 17/17 respectively. No full sequence supported a cumulative measurement at this stride.

Repeating at stride 1 on B's original gave 20 accepted pairs for both solvers. Over 20 frame intervals the estimated net yaw was .807°/.810° and tilt .169°/.177°. At the same cadence in a later B proxy window both solvers also accepted 20 pairs, giving yaw .884°/.914° and tilt .184°/.174°. The direct endpoint checks lacked support. Scene motion, parallax and imperfect tracks remain possible. These short relative estimates establish neither absolute accuracy nor a preferred solver.

#### MAX cell boundaries

Extend the 12 MAX traces above with six eight-frame windows in the middle or at the end of the same three 5.6K recordings. Use the same rectilinear camera, reference holds and cell interpolation. Pixel revision 5 produced two isolated errors in `world` on both Windows backends. In one window the two dominant absolute ray components differed by about 2.23 × 10⁻⁹. Rounding changed the selected cube face and one pixel differed by 6.739 in 8-bit channel units. In another window the local coordinate .9999779 rounded across the boundary between bilinear and cubic sampling. The worst difference there was 1.163.

Pixel revision 6 keeps the reference MAX pose, aim, ray and EAC projection in double precision until conversion to local float coordinates. A [synthetic regression](../tests/test_max.py) samples 45° ± .0000001° on adjacent faces. Across 144 images per backend at 640 × 360 the worst per-window mean absolute channel error was .000050 on both MSVC CPU and NVDEC/CUDA. Every window's 95th percentile was zero. The single-channel maximum was .01946 and the worst angular difference was .00000023°. These are comparisons with the pinned fork before encoding. The default sampling path and native orientation policy are unchanged.

### Synthetic pre-encoder comparison

The [pinned diagnostic chart](../tests/reference/reframe360-9695556.md#trace-the-moving-seam-chart) uses the same lossless limited-range HEVC file in both decoders. This avoids comparing different RGB-to-YUV conversions. The earlier full-range packed and dual PNG results remain separate. Use the installed Windows pixel revision 6 wheel, FFmpeg 9.1 with libkvazaar, software reference decode, no grading, zero virtual shutter and 640 × 360 at 30 fps. The instrumented executable's SHA-256 was `4ad932045e417caeec139afa700b38668090133ba85887c34873e8a05788be98`.

On CPU at +90° with forward motion, all 15,360 records across ten scenes matched exactly in all five fields. This includes the 119-to-0 angular wrap, the first update, foreground motion and the cut. In each of the ten sequences the nearest-rank p95 absolute channel difference was one 16-bit code. The worst single-channel difference was 45 codes (.175 on a 0–255 scale). Each row compares the two pre-encoder images independently against midpoint truth after rounding to 8 bits.

| Scene | Sisu360 band SSIM | Fork band SSIM |
|---|---:|---:|
| Zero | .99717 | .99717 |
| Far | .99667 | .99667 |
| Plane | .99551 | .99551 |
| Near | .98735 | .98735 |
| Gain | .99674 | .99674 |
| Tilt | .96291 | .96291 |
| Layers | .64458 | .64458 |
| Wide | .44111 | .44111 |
| Pole | .63089 | .63089 |
| Cut | .44714 | .44714 |

Both renderers lost the pole in 2 of 21 frames before encoding. They each showed a single run in the other 19, with up to 15 pixels of position error. The midpoint peak was 145.56 against 220. The failure survives removal of the output codec. The low scores on moving foreground and mixed depths remain open even though the fork and port agree.

Repeat with `--yaw -90 --direction -1`, then both runs with the CUDA wheel and device-resident NVDEC. All 30,720 angular records per backend across 256 frames matched the fork in every field. The sensor hashes matched between CPU and CUDA. The nearest-rank p95 was one 16-bit code for each sequence. The largest absolute band SSIM difference between port and fork across all runs was .0000042. The maxima below use 16-bit channel codes. Each loss count was identical in the two renderers.

| Backend | Yaw and motion | Worst scene MAE | Maximum | Lost pole frames | Maximum position error when visible |
|---|---|---:|---:|---:|---:|
| CPU | +90°, forward | .12367 | 45 | 2/21 | 15 px |
| CUDA | +90°, forward | .11747 | 45 | 2/21 | 15 px |
| CPU | −90°, reversed | .10161 | 40 | 1/21 | 15.5 px |
| CUDA | −90°, reversed | .09702 | 40 | 1/21 | 15.5 px |

### Moving views

The [manual matrix on `9befae9`](https://github.com/rippe77/Sisu360/actions/runs/53148343697) passed Windows MSVC and clang-cl, Linux GCC and Clang, sanitizer checks, installed consumers and CUDA compilation with both primary compilers. GPU runtime checks below are local to Windows. Use the [moving-view driver](../tests/reference/reframe360-9695556.md#compare-the-installed-wheel) with pixel revision 6, ungraded RGB48, native CFR, zero virtual shutter, `world` and the fork solver. Take A original and LRV and the first MAX original were each compared on CPU and CUDA. Use 16 frames at 640 × 360 from the start, yaw 70° through 290°, pitch −20° through 25°, roll −15° through 15°. Start at 60° FOV. The table gives worst single-channel absolute errors across the two backends on a 0–255 scale before encoding.

| Projection | Final FOV | A original | A LRV | MAX |
|---|---:|---:|---:|---:|
| Rectilinear | 130° | .844 | .233 | .023 |
| Panini | 162° | 1.016 | .319 | .043 |
| Fisheye | 205° | 2.342 | .611 | .023 |
| Stereographic | 260° | 131.689 | 62.268 | .027 |

The X4 angular records matched in all 15,360 comparisons per backend and the maximum rotational difference was .00001271°. The worst per-window MAE was .00713. The small mean hides large local errors in the wide stereographic sweep. Keep these windows as regressions. An earlier sweep starting at 90° or wider on the original was rejected because the fork automatically reduced the sensor side from 3840 to 1920. The repeated test used a finer first view. All accepted windows had equal decode dimensions.

The `--diagnostic` option also ran directly on eight frames each of A original (`world`, rectilinear), B LRV (`camera_heading`, Panini) and the third MAX (`fpv`, fisheye) on CPU. With the gentler move from (72°, 12°, −3°, 65°) to (108°, −10°, 2°, 85°) the maximum differences were .148, .066 and .004 respectively.

### Starting a new shot

The fork creates a fresh stitcher for each shot. Continuous playback of the same file has a different recursive history. Compare eight 640 × 360 rectilinear frames per window at yaw 90° and 50° horizontal FOV. Use the same validated sensor and source timelines, reference cells, ungraded RGB48 and the reference orientation on Windows. B starts at frame 96 at 24/1 in `camera_heading`. C starts at frame 36 at 30000/1001 in `world`. Each LRV uses the corresponding original's IMU. The table shows absolute channel differences on a 0–255 scale.

| Input | Continuous CPU MAE | Continuous CPU max | Fresh CPU MAE | Fresh CPU max | Fresh CUDA MAE | Fresh CUDA max |
|---|---:|---:|---:|---:|---:|---:|
| B original | .17996 | 14.67 | .001044 | .082 | .001010 | .093 |
| B LRV | .35004 | 22.61 | .000708 | .070 | .000694 | .070 |
| C original | 5.05086 | 211.66 | .001057 | .175 | .001038 | .175 |
| C LRV | 1.73786 | 158.45 | .000499 | .070 | .000495 | .070 |

With the earlier continuous CPU control, discrete matches agreed but 3,800 out of 3,840 smoothed displacements differed. Pixel revision 7 adds the optional `seam_reset_pts` boundary. Starting at the first source PTS of each shot reproduced all 3,840 records in all five fields per backend. The p95 difference was one 16-bit code in each window. Each input required eight overlap measurements instead of 104 or 44. This counts seam updates only. Decoder preroll and the cost of the full motion solve remain separate. Use the [local comparison procedure](../tests/reference/reframe360-9695556.md#compare-the-installed-wheel) to repeat with both histories.

### Upstream control

On Windows, build [Josh's main at `2c32239`](https://github.com/joshp123/reframe360/commit/2c32239a7b32960861e955cbecaba8f92b3b77f4) in a separate clean archive with Blood 0.0.24 and the same locked tools as the [MAX-capable fork at `9695556`](https://github.com/rippe77/reframe360/commit/969555648c4b95d203faa097dd96c83dc4bc9333). Both report 0.6.8. The seam solver source is identical at these revisions. The fork also changes code around the solver for MAX. Test the behavior directly.

Run the [lossless pole chart](../tests/reference/reframe360-9695556.md#trace-the-moving-seam-chart) as an ungraded 640 × 360 ProRes HQ export on upstream, the plain fork and the traced fork. Use software decode on Windows. The upstream CLI takes no `--decoder` argument. In each direction the SHA-256 of all 21 decoded YUV422P10LE pictures was identical across the three builds. At +90° the pole fell below the detection threshold on 2 frames, at −90° with reversed motion on 1. The respective band SSIM scores against ideal were .630629 and .629881 after encoding. Reduced crops show the same loss of contrast at the crossing. The Sisu360 and fork pre-encoder comparisons had the same counts. This check does not imply byte-identical Sisu360 images.

Add only the [analytic test](../tests/reference/imu_analytic_tests.blood) to the disposable upstream tree. In the 300 s world-periodic case with bias the original solver's forward p95 and maximum were 164.44250° and 179.08359°. Without bias they were 153.28138° and 165.63287°. The clean unbiased maximum was .000031°. These agree with the fork's analytic test. This is a counterexample under constructed motion, not a measured error on a real recording.

The owner accepts the current reframe360 quality as the baseline. Reproduce these behaviors in the port. Any improvement is a separate future decision. The [wide X4 discrepancy](#moving-views) is specific to the port and was open at that point. The Windows CPU wheel at `87fbbe8` passed 401 tests with 25 optional skips. The last manual four-compiler matrix above predates the new shot boundary.

### X4 cell edges

Replaying the [moving views](#moving-views) at pixel revision 7 reproduced the large X4 error. At 260° the worst pixels matched the exact-ray control. A single projected corner outside one sensor made Sisu360 abandon the entire cell. The fork interpolates even a zero-weight corner, refines its readout row only near the blend or for positive weight, and extends the edge when sampling. The [synthetic regression](../tests/test_reference_seam.py) uses a 641 × 33 view and both seams. Keeping the corner coordinates fixed the inner samples. Extending an edge sample when the actual ray has coverage fixed the remaining samples. A separate gap test still rejects uncovered rays.

Pixel revision 8 on Windows used the same trajectory, output size and 16 native source frames for each projection. Pair take A and MAX 1 with `world`, B and MAX 2 with `camera_heading`, C and MAX 3 with `fpv`. Include the three paired LRVs. Each installed backend produced 576 frames across 36 comparisons. All 46,080 X4 angular records matched per backend. The table gives the largest absolute channel difference across both CPU and CUDA/NVDEC on a 0–255 scale, calculated from ungraded RGB48 before encoding.

| Projection | X4 originals | X4 LRVs | MAX originals |
|---|---:|---:|---:|
| Rectilinear | .300 | .101 | .023 |
| Panini | .393 | .105 | .043 |
| Fisheye | .272 | .097 | .023 |
| Stereographic | .268 | .086 | .027 |

Worst window MAE was .002408 and maximum angular difference was .00001271°. These comparisons check the intended native indices, decode sizes and view geometry. They predate independent verification of the fork's decoded source buffers. They establish the effect of this correction on the tested views. Exact bytes, encoded delivery and untested modes require separate evidence.

MSVC Release passed six CPU and nine CUDA CTests, synthetic sphere, both standalone installed consumers with and without OpenCV and the focused CUDA tests. The CPU wheel passed 403 tests with 25 optional skips.

### Exact pixels and source identity

Repeat the [moving comparisons](#x4-cell-edges) with the installed pixel revision 8 wheels and `--check-8bit`. Each backend renders both depths from the same frame. Count an exact pixel only if every channel matches the fork. For BGR8 round the fork's RGB48 to the nearest byte, including at the endpoints. Each row represents 44,236,800 pixels per input group, 132,710,400 across the three groups.

| Backend | Depth | X4 originals | X4 LRVs | MAX originals | Exact pixels overall | Maximum channel error in native codes |
|---|---|---:|---:|---:|---:|---:|
| CPU | 16 | 56.4873% | 75.6663% | 98.7923% | 102,163,087 | 99 |
| CPU | 8 | 99.5686% | 99.8380% | 99.9945% | 132,445,492 | 1 |
| CUDA | 16 | 56.9464% | 75.9175% | 98.8108% | 102,485,444 | 101 |
| CUDA | 8 | 99.5767% | 99.8403% | 99.9946% | 132,450,088 | 1 |

The [additional diagnostic patch](../tests/reference/reframe360-9695556-input.patch) records a digest of what the fork actually received at the draw call. All 120 Blood tests passed on Windows. The five-frame dual-lens and three-frame MAX synthetic controls kept the same MOV, pre-encoder RGB48 and pose files, with exact input matches. The installed Sisu360 tests also check 8/10-bit levels, full range, both lens orders, interleaved chroma, vertical strip order and deliberate corruption.

For a separate real-input check, recapture the stereographic column for all nine streams with [both diagnostics](../tests/reference/reframe360-9695556.md#compare-the-installed-wheel). Verify the fork's actual file selection, exact output timestamps, frame count, dimensions and codec. Match every normalized input from each Sisu360 decoder to the fork's draw buffer before scoring the views. All 144 input pictures matched on CPU. The same 144 inputs matched on CUDA/NVDEC with 240 explicit surface downloads for this diagnostic. The maximum difference per output channel on these views was one 8-bit code. The fork exposes a requested source index and exact decoded samples. It does not expose original packet PTS at the draw call. Repeated identical pictures still require a clock check.

### Reference motion precision

Pixel revision 9 preserves double precision from the X4 and MAX sensor records to the reference orientation solver. It uses the fork's time arithmetic for exposure centres, MAX frame times and gyro sampling. The original solver keeps its own arithmetic. A 36-frame synthetic MAX stream with a 25 Hz video clock, 800 Hz gyro, a rotated gyro basis and nontrivial image and camera quaternions exposes a boundary error. At index 35, `35 / 25` precedes `1120 * (1 / 800)` by one double-precision step. Multiplication by the rounded frame period had selected sample 1120 instead of 1119. Both pulse placements failed before the change. The new tests agree with the independently computed rotations within 2 × 10⁻¹³ per matrix element. A separate X4 test exercises both signed gyro extremes across two exposure tables and all 17 rows.

The larger X4 sample representation adds 24 temporary bytes per IMU sample on the opt-in path, up to 96 MB at the 4 million sample guard. Only one sample vector is populated. A Windows CPU check of 126 synthetic views across X4 and MAX kept native poses and pixels byte-identical. Windows Release passed CPU and CUDA CTest, focused installed-wheel tests and independent CMake consumers with and without OpenCV.

Repeat the nine [input-verified stereographic sweeps](#exact-pixels-and-source-identity). Add five eight-frame 80°–130° rectilinear shots at later offsets with the same yaw, pitch and roll. Use X4 B at frame 96 in `camera_heading`, C at 36 in `world` and MAX 1 at 24 in `world`. Originals use 1920 × 1080 and LRVs use 960 × 540. Start with a fresh seam at the requested frame. All 184 inputs on each backend matched the fork's decoded buffers. Every X4 seam field matched. The worst MAX pose difference fell to 6.1 × 10⁻¹⁴ degrees and the maximum channel difference was one RGB48 code on both backends. X4 still rounded to float at projection time. The worst angle there was .00001266° and the worst channel differences were 69 codes on CPU and 68 on CUDA. These checks cover ungraded single-exposure views.

The [manual matrix on `6aa0242`](https://github.com/rippe77/Sisu360/actions/runs/53154414435) passed Windows MSVC and clang-cl, Linux GCC and Clang, sanitizer checks, installed consumers, Python tests and CUDA compilation. It predates the sensor precision change. GPU runtime checks remain local to Windows.

### X4 cell precision

Pixel revision 10 keeps the two calibrated lenses, seam displacement and sensor-row rotations in double precision until a cell corner has a position and weights. An alternating one-pixel stripe exposed the earlier rounding. The installed tests now check the resulting codes against the analytic stripe and check the row matrices at double precision. CUDA copies a 3,840-byte table per reference X4 view on the rendering stream and keeps its lifetime separate from the four-byte coverage flag. An odd-sized BGR8 view checks alignment and profiling.

Repeat the X4 portion of [the revision 9 comparisons](#reference-motion-precision). All 128 input pictures and all 15,360 angular corrections matched on each backend. The largest measured pose difference was 7.3 × 10⁻¹⁴ degrees. Each row covers 63,590,400 pixels in the original and LRV views combined.

| Windows Release | Depth | Pixels with any differing channel | Exact pixels | Maximum channel error in native codes |
|---|---:|---:|---:|---:|
| CPU | 16 | 581,096 | 99.086189% | 1 |
| CPU | 8 | 2,217 | 99.996514% | 1 |
| CUDA | 16 | 566,779 | 99.108703% | 2 |
| CUDA | 8 | 2,194 | 99.996550% | 1 |

A small maximum still leaves differences. Check the filter order, colour blend and final rounding against the fork separately.

### Reference filtering and colour

Pixel revision 11 evaluates the fork's Catmull–Rom columns in order, interpolates the left-sited chroma vertically first and keeps limited-range P010 values through the lens or MAX overlap blend. Convert the result with the fork's BT.709 coefficients, then round RGB48 to the nearest byte when BGR8 is requested. The test chart independently computes 1,089 lens positions and expected codes in NumPy. It failed at revision 10. The alternate direct projection modes retain their own filters and byte conversion.

Windows Release used the [same 184 input-verified pictures](#reference-motion-precision). The first 144 are moving stereographic views of three original X4 recordings, their paired LRVs and three MAX originals. The other 40 are later rectilinear shots, with a new seam at each X4 start. Compare all 91,238,400 pixels per backend and depth. A pixel counts only when the three channels match. BGR8 is compared against a separate integer reduction of the fork's lossless pre-encoder RGB48.

On the first 16-frame X4 and MAX stereographic sequences, CUDA with multiply-add contraction still differed at 47,415 of 7,372,800 RGB48 pixels and 185 BGR8 pixels. Synthetic tests reproduced the error with identical NVDEC samples. Only the reference kernels compile with `--fmad=false` under NVCC. Native kernels keep their existing compilation options.

After the change, **all 184 decoded inputs and all 184 output frames matched** on both CPU and CUDA. No 16-bit channel differed before encoding, no 8-bit channel differed after rounding and all 15,360 X4 angular records matched. The comparison downloaded 304 CUDA surfaces explicitly for source verification. Production rendering did not perform these downloads. The tests used MSVC Release and NVCC 12.8 with FFmpeg 9.1 on Windows. The CPU wheel passed 456 synthetic tests with 26 optional skips. Both installations passed CTest (6 CPU, 9 CUDA), the focused filter tests and the independent installed CMake consumer with and without OpenCV.

This result applies to the tested native-size, single-exposure, ungraded settings. Keep the shot-wide lens reduction, virtual shutter, encoded delivery and unseen material separate.

### Matched ProRes delivery

[Run the live export check](../tests/reference/reframe360-9695556.md#compare-decoded-prores-output) with the same instrumented fork, FFmpeg 9.1 executable, ungraded single exposures and pixel revision 11. Use three 640 × 360 rectilinear sequences of eight frames on X4 A, its paired LRV and MAX 1 in world hold. Sweep yaw from 70° to 290°, pitch from −20° to 25°, roll from −15° to 15° and FOV from 60° to 130°. Repeat the five [later shots](#reference-motion-precision). The eight sequences cover 64 frames and 63,590,400 pixels per backend. They overlap the earlier raw comparison, so do not sum the counts as distinct pictures.

| Windows path | Verified input buffers | Identical RGB48 frames | Identical BGR8 frames | Identical decoded ProRes frames | Reference replay |
|---|---:|---:|---:|---:|---:|
| CPU | 64 | 64 | 64 | 64 | 64 |
| CUDA | 64 | 64 | 64 | 64 | 64 |

The Python driver encodes the installed library's output with the fork's FFmpeg ProRes 422 HQ settings. Both decoded 10-bit YUV buffers and their exact presentation clocks matched. Re-encoding the fork's own pre-encoder RGB48 reproduced those decoded frames independently. The synthetic tests also detected a changed image, a changed colour label, incorrect timing and a damaged reference replay. A one-code RGB48 perturbation disappeared after compression. Preserve the pre-encoder check.

These tests do not compare container bytes, audio, every encoder, colour grading or the default virtual shutter. The driver uses temporary files and subprocesses for verification only.

### X4 exposure timing

The comparison now checks the index, both centres of exposure, both durations and the readout interval per X4 picture using `Frame._sensor_times()`. These are relative to the first IMU sample. The 1 ns absolute tolerance is below the timestamp resolution of the sensor. A negative control changes one clock while keeping poses and images constant. Retaining both durations costs 16 bytes per motion-enabled X4 picture. The pose calculation is unchanged.

On the first 96 moving views checked with this additional diagnostic, all times matched on the 24 fps original B and its paired LRV. The test covered rectilinear, Panini and fisheye views at native decode size, 16 frames per projection per input with camera heading held. This verifies the clocks used by the fork for these pictures. It does not measure optical lag against physical motion.

The [Linux compilation issue](https://github.com/rippe77/Sisu360/actions/runs/53158924051) at revision 11 was an ambiguous dependent template call when widening IMU axes. With the explicit template disambiguator, Debian 13 GCC 14.2 passed CTest, the separate CMake consumer and 169 focused installed-wheel tests with five skips. In a separate read-only test on the same host, the Linux CPU wheel at `5d7ab51` matched all 96 decoded inputs and all 96 views of the Windows reference on both bit depths. These were the six 16-frame stereographic sweeps on X4 A and B, both LRVs and MAX 1 and 2. That run preceded the added exposure timing check.

### All four projections at native size

The [moving sweep](#exact-pixels-and-source-identity) at revision 11 now covers all four projections on all nine input streams with verified draw buffers. Include the five later rectilinear shots from the [motion check](#reference-motion-precision). This gives 41 shot windows, 616 frames and 190,771,200 pixels per backend and depth. The Windows CPU and CUDA wheels each matched every decoded input, all 49,920 X4 angular records and every RGB48 and BGR8 pixel. The largest composed pose difference was below 8 × 10⁻¹⁴ degrees. CUDA input checks used 1,024 explicit surface downloads. These counts include the original 184 controls. They measure overlapping windows and projections of the same recordings.

On the same machine a Debian 13 container under WSL2 used GCC 14.2 and NVCC 13.1 with the Windows NVIDIA driver. Its CUDA wheel at `692e246` matched all 184 control inputs, all 128 X4 exposure timing records and all 91,238,400 pixels per depth. The run required 304 readbacks for source verification. The container used read-only input mounts and no network. Both installed CMake consumer builds and all nine CUDA CTests passed. The [manual compiler matrix](https://github.com/rippe77/Sisu360/actions/runs/53160258072) at `5d7ab51` passed the CPU jobs and CUDA compilation. GPU runtime checks were local.

### X4 lens reduction

Pixel revision 12 reproduces the software decoder's area filter for tagged, progressive BT.709 X4 material. The decoder still produces the complete picture. Apply the filter to the selected picture in logical front/rear order before taking any seam measurements. A chroma tap can cross the lens join. Scale the factory centre as `(centre + 0.5) / divisor - 0.5`. Share the resulting P010 planes across the views and preserve the original frame and IMU clocks. CUDA uses an FFmpeg hardware frame pool, with no full-picture readback in the rendering path. MAX remains at native size.

Use the [local comparator](../tests/reference/reframe360-9695556.md#compare-the-installed-wheel) with `--match-decode --check-source --check-8bit --check-export`. The P010 digest now covers the exact size seen by the stitcher. Compare input at native size separately. Each row below summarizes eight-frame windows of the moving view, with a sharp virtual shutter, no grading, and the same holds as the [projection sweep](#exact-pixels-and-source-identity). Start A at 0, B at 0 or 96 and C at 0 or 36.

| Material | Output sizes | Lens sizes used | Frames per backend | Pixels per depth |
|---|---|---|---:|---:|
| A, B and C originals | 640 × 360, 320 × 180, 160 × 90 | 1920, 960, 480, 240 | 56 | 9,792,000 |
| Paired LRVs | 160 × 90 | 832, 416, 208 | 40 | 576,000 |

On Windows, all **96 of 96** frames matched on each of MSVC CPU and NVDEC/CUDA. This includes the draw buffers, both exposure clocks, 11,520 angular records, RGB48, rounded BGR8 and decoded ProRes 422 HQ. The CUDA diagnostic explicitly downloaded 152 draw surfaces. The improved coverage test came from a real LRV. A 260° stereographic view at 160 × 90 had 56 differing pixels on both backends, up to 19,598 RGB48 codes. A zero-weight corner past the unified camera model's tangent still contributes its coordinates to the cell. Keep a finite position there and check actual ray coverage independently before sampling. The synthetic regression tests both mirror branches.

The 8-bit full-range software filter has a measurable rounding artifact on x86-64 at extreme reductions. With a uniform black input at 16×, the FFmpeg 9.1 graph produces 10-bit Y = 67 on the upper rows and 64 on the last two. At 128× this becomes 91 and 64. Tests compare all luma and chroma codes in a black patch and a ramp to the actual FFmpeg output. Preserve this behavior only on the opt-in reference path. Require explicit range and BT.709 tags, reject unsupported matrices and reject divisors above 128. No claim is made for different FFmpeg builds or filter settings.

### Additional X4 pairs

Freeze the revision 12 sampling behavior before comparing three additional pairs outside the A–C projection sweep. The opt-in tests used confirmed bare optics and matching companions. D was a second 24 fps pair in world hold. Check the first 16 pictures of all four projections at 640 × 360, 60° initial horizontal FOV. E and F were 30000/1001 fps. Compare eight rectilinear frames in camera heading from the middle of E and the final eight in FPV on F. Use 1920 × 1080 on originals, 960 × 540 on LRVs and reset the seam at each shot start.

Each installed Windows wheel matched all 160 native-size draw buffers, both sensor clocks, 19,200 angular records and all 70,963,200 pixels at each depth. The maximum pose difference was below 1.5 × 10⁻¹³ degrees. The CUDA diagnostic used 240 explicit source surface downloads. These counts are separate from the A–C sweep and from the ProRes comparisons. Repeated use of these windows for regressions makes them controls in future work.

At revision 12 the [manual workflow](https://github.com/rippe77/Sisu360/actions/runs/53164902571) passed MSVC, clang-cl, GCC with sanitizers, Clang and both NVCC builds. The hosted jobs used synthetic data. Separately, on local WSL2 Linux with Debian 13, GCC 14.2 and CUDA 13.1, the installed CPU and NVDEC/CUDA wheels each matched 312 of 312 real pre-encoder frames at both depths, or 108,979,200 pixels per depth. These were the 96 reduction controls, the 160 additional X4 frames and 56 MAX controls. The 256 X4 frames passed the sensor and seam checks. The CUDA diagnostics downloaded 504 surfaces. The network-disabled Linux tests read the same recordings and Windows reference traces through read-only mounts. They do not establish native Linux hardware or encoder parity.

### MAX projection boundaries and camera rounding

Pixel revision 13 preserves unwrapped angles, the reference quaternion products and the order of the two rotations in reframe cell mode. Use `image_from_world * (world_from_view * ray)` for MAX. The native filters keep their existing camera model. The [bounded math port](../src/reference_trig.cuh) follows Blood 0.0.24 for camera rotations and Panini rays. User rotation arguments at or above 2²⁶ radians after conversion to half angles fall back to the standard library. The port does not replace the general math library.

Repeat with the [MAX strip chart](../tests/test_max.py), 0° shutter, camera hold, one picture per view, the input digest and RGB48 checked against the pinned fork. The 50 views cover 6,138,832 pixels.

- For each of 32 × 32, 160 × 90 and 640 × 360 use rectilinear FOV `2 * degrees(atan(width / (width - 1)))` with yaw 0°, 90°, 180°, 270°, 360° and 450°. Add 90° FOV and 45° roll at yaw 45°, 135°, 225°, 315°, 405°, −45° and −135°.
- At 720 × 360 use Panini, yaw 70°, pitch 14° and roll −31°. Test FOV 128.56763054136823° and offsets of ±10⁻¹⁰ degrees.
- For rectilinear 130°, stereographic 275°, Panini 168° and fisheye 200° include both 640 × 360 with yaw 405°, pitch 90°, roll 0° and 710 × 438 with yaw −135°, pitch −90°, roll 45°.

On Windows, revision 12 differed on 14 of 50 views, 2,881 pixels and up to 49,717 RGB48 codes. A first change to the evaluation order exposed the sensitivity of the five-pixels-per-degree threshold. At the middle Panini FOV, 12,777 pixels changed when the per-ray path ran instead of cell interpolation. Two rays on the second Panini diagonal selected a different cube face on CPU and twelve on CUDA. After matching the angular functions, all 50 pictures were exact on MSVC CPU and NVDEC/CUDA. Installed Windows builds passed 6 CPU and 9 CUDA CTests, both standalone consumers with and without OpenCV, and 506 CPU and 524 CUDA Python tests with 29 and 11 optional skips respectively.

The actual binary64 half-angle represented by `1.1219642322172476` has cosine 0.43391360064979553142919508… by independent rational series bounds. The MSVC result is the nearest binary64 value, 0.4339136006497955. Blood gives its upper neighbor, 0.43391360064979556, and the final density rounds to exactly 5. This is a deliberately constructed decision boundary.

For an independent check use `fov = 5.0 + 170.0 * i / 4095.0`, `x = fov * pi / 180 * 0.5` for 0 ≤ i < 4096. Compare the bits of the same binary64 argument in Blood, MSVC 19.44 and the C++ port. For each sine and cosine, treat that argument as an exact rational and bound the series by successive partial sums of 17 and 18 terms. Both bounds always rounded to the same binary64 value. Of 125 differing cosines, MSVC was closer on 68 and Blood on 57. Of 113 differing sines, MSVC was closer on 67 and Blood on 46. The port matched all 8,192 Blood values. These counts describe the sample only. See [possible future experiments](improvement-candidates.md#numerical-decisions-at-projection-boundaries).

The installed Windows CPU and NVDEC/CUDA wheels at `ff3e476` each reproduced all 872 [native and reduced controls](#all-four-projections-at-native-size) across 65 shot windows, including 672 X4 pictures with sensor checks and 200 original MAX pictures. Every input matched and all 272,102,400 pixels per backend and depth were exact against the same sharp, ungraded fork traces. The maximum pose difference was below 1.2 × 10⁻¹³ degrees. These windows overlap. They do not measure the virtual shutter or establish general camera support.

The CUDA comparison used 1,416 explicit surface downloads for input verification. The [manual compiler matrix](https://github.com/rippe77/Sisu360/actions/runs/53169497754) passed on Windows with MSVC and clang-cl and on Linux with GCC and Clang, including the sanitizer and two CUDA compilation checks. GPU runtime checks ran locally on Windows. The Linux real-video results above apply to revision 12.

### Virtual shutter accumulation

The frame exposure API combines 1–64 equally weighted reference views in shutter order. Each view is converted to BGR and clamped. The renderer sums squared channels in single precision, takes the square root of the mean and quantizes once. The synthetic chart catches a one-code error from averaging already quantized RGB48 values. Separate C++ controls exercise weighted groups from multiple pictures, partial tiles, caller-owned pitch and identical CPU and CUDA processing of the same NVDEC pictures. A single picture can use tile-local or register-local accumulation. Multiple source groups allocate a floating-point intermediate on the selected backend.

On Windows, compare four 256 × 144 output frames starting at source frame 9 from a bare X4 original at 30000/1001 fps, its matching LRV and a GoPro MAX original at 25 fps. Use world hold, rectilinear 56° horizontal FOV, linear yaw from 74° to 104°, zero pitch and roll, no grade and the fork's default 180° shutter. The diagnostic selected 28 views across four output frames for each source. Supply those sample times to the installed Frame API, verify the SHA-256 digest of each actual draw buffer and verify both sensor clocks on X4. Both Windows backends reproduced all 12 RGB48 pictures and the rounded BGR8 equivalents, totaling 442,368 pixels at each depth per backend. The test exercised accumulation for one source picture per exposure. Source-sequence planning and variable shutter selection require their own checks.

MSVC passed seven CPU and ten CUDA CTests. The installed Python subsets passed 129 and 114 tests with six and one optional skips respectively. Both installed C++ consumers passed with and without OpenCV.

### Reference shot timing and delivered images

The opt-in shot selects exact native source pictures using the fork's
nearest-frame convention. A constant 1× shot increments the initial
selected index consecutively. Continuous heading compensation adjusts the
aim for fractional source times. Exposure groups with one source reuse its
decoded picture and seam. Seeking replays selected X4 pictures in the same
order. Unselected decoder preroll does not update the seam.

Use the [local shot comparator](../tests/reference/reframe360-9695556.md#compare-nearest-frame-shots)
at 256 × 144, with camera heading and the fork's 1.2 s smoothing. Use zero
grade and audio. The tests below use independent traces from the pinned
fork and include source digests, every sample aim and pose, and both X4
sensor clocks and seam values. Output starts at index zero.

| Source | Playback and shutter | Frames | Views | Exposure groups | Selected pictures |
|---|---|---:|---:|---:|---:|
| Bare X4 original, 30000/1001 fps | Start at 23.5 frames, 1×, 0° | 5 | 5 | 5 | 5 |
| Bare X4 original, 24 fps | Start at 32.5 frames, 1×, 180°, smooth aim | 5 | 32 | 5 | 5 |
| X4 LRV, 30000/1001 fps | Start at 7.5 frames, 3×, 130° to 360°, Panini | 5 | 48 | 12 | 11 |
| X4 LRV, 24 fps | Start at 62.75 frames, 30 fps output, freeze then advance by 0.5 source frames, 260° to 0° | 5 | 25 | 5 | 2 |
| GoPro MAX original, 25 fps | Start at 18.5 frames, 2.5×, 360°, stereographic FOV up to 190° | 5 | 94 | 15 | 11 |

All 25 pictures, or 921,600 pixels per depth, matched the fork's ungraded
RGB48 and rounded BGR8 on both Windows CPU and NVDEC/CUDA. All 25 decoded
YUV422P10LE ProRes pictures also matched on each backend, including the
separate reference re-encode. The 15 out-of-order replays per backend
matched sequential delivery. The largest pose difference was below
2.2 × 10⁻¹³ degrees. Compare alternate cuts and longer ungraded scenes before
generalizing these results. Optical-flow interpolation, grading and
sound have separate contracts.

The installed Debian 13 wheel at `28369f9` repeated these comparisons
under WSL2 with GCC 14.2 and NVCC 13.1. Both CPU projection and
NVDEC/CUDA matched all 25 source digests and RGB48 and BGR8 images at each
of 204 sample aims and 42 exposure groups. All 15 out-of-order requests
per backend passed. The test read the saved Windows fork traces and
recordings through read-only mounts in a network-disabled container.
ProRes comparison here refers to the Windows runs.

The [manual compiler matrix](https://github.com/rippe77/Sisu360/actions/runs/53173849492)
passed at `28369f9` with Windows MSVC and clang-cl, Linux GCC and Clang,
the sanitizer job and both CUDA compilations. The hosted jobs used
synthetic inputs. GPU runtime checks were local.

### Fine stills and four analysis views

Match the fork's `Shot.stills` code path separately from a video frame.
Use the [still comparison](../tests/reference/reframe360-9695556.md#compare-the-four-analysis-stills)
through its contact sheet preview. The diagnostic build captures the
unlabelled tile after developing the double-size view and dividing the
sum of four RGB48 codes by four. Keep decoder resolution based on the
final tile. The same decoded picture supplies each of four Sisu360 views.

Windows MSVC CPU and NVDEC/CUDA matched all nine 768 × 432 stills at
both bit depths, or 2,985,984 pixels per backend and depth. The four
stereographic analysis angles were 0°, 90°, 180° and −90°, with −5°
pitch, 110° FOV and world hold. Check source picture 25 on a bare
30000/1001 fps X4 original and its matching LRV. A Panini view at 115°
yaw on source picture 21 of an original MAX supplied the ninth still.
Both input digests and X4 seam records matched alongside the output.
The four X4 views reused one source picture per input. The counts
include initial seek preroll of twelve original and six proxy track
pictures, with no decoding during any still render. The MAX seek
decoded 44 track pictures. Caption and JPEG rendering were outside
the comparison.

The synthetic still tests distinguish reduced codes from a one-ray
render. They cover all four projections at both depths, box division
with a nonzero remainder, multiple shutter views and reuse of a
caller-owned target. The test binary built with the still diagnostic
patch passed all 120 Blood tests. The first implementation reduces a
developed double-size image on the host. A device reduction is a
[separate experiment](improvement-candidates.md#reducing-fine-stills-on-the-device).

The installed Debian 13 wheel at `84ca8f8` also matched all nine
stills on CPU and CUDA under WSL2. It read the original recordings,
matching LRV and saved still traces through read-only mounts. Both
depths, actual input hashes, poses, seam records and the one-picture
reuse check matched. The reference JPEG outputs were not compared.

### Fresh shot windows at 640 × 360

Repeat the live comparison on three windows outside the first shot set.
Render five frames for each, verify all selected input digests before
comparing RGB48 and BGR8, and repeat three positions out of order.
Use ungraded video and verify the decoded ProRes sequence independently.

| Input | Start in source frames | View and playback | Views | Exposure groups |
|---|---:|---|---:|---:|
| Bare X4 original, 30000/1001 fps | 612.5 | 1× FPV with the default 180° shutter, smooth rectilinear FOV 70°–130°, pitch 65°–112° and yaw 165° to −90° | 131 | 5 |
| X4 LRV, 24 fps | 190.5 | 2× in camera coordinates, fisheye FOV 71°–200°, yaw −120° to 270° and shutter 360° to 180° | 292 | 8 |
| GoPro MAX original | 37.5 | 2× world Panini, FOV 86°–159°, yaw 165° to −138° and shutter 360° to 180° | 148 | 8 |

Each Windows backend matched 15 output pictures, 3,456,000 pixels at
each depth, every ordered shutter view and all decoded ProRes frames.
All nine out-of-order results were exact. The X4 timing and seam
checks passed for 13 exposure groups. This adds coverage for rapid aim
changes, pitch through vertical, explicit long turns and unwrapped yaw.

In the fisheye speed-up, the ordered shutter plan used 64, 64, 64, 64
and 36 views. The proof therefore includes the reference's adaptive
sample cap on real footage.

A separate CMake application linked the installed Windows library via
`find_package(Sisu360)`. It used the public C++ shot header, rendered a
variable aim in World hold, replayed an earlier output index, then used
the frame still API on the same authorized X4 original. Its pixel
buffer checks passed alongside the independent installation tests
with and without OpenCV.

### Fractional camera keys at 1080p

Use a fresh window in the 30000/1001 fps bare X4 original from the
vertical FPV check. Start at source position 127.5 and advance at 1×.
Request five 1920 × 1080 views in camera heading and rectilinear
projection. The smooth aim spans yaw 175° to −179°, pitch −5° to −2°,
roll 0° to 3° and horizontal FOV 105° to 109°. The interior frames and
their yaw, pitch, roll and FOV values are
`(1.125, 177, -4.5, 0.8, 106)` and `(2.75, 179.1, -3, 2, 108)`.
These positions reproduce the fractional key units used by the
consumer's camera curves.

Repeat with 0° and 180° shutter. The first shot used five views and
the second used twenty. Both Windows backends reproduced all ten
frames and decoded ProRes pictures, or 20,736,000 exact pixels per
bit depth. All input digests, poses, X4 timing and seam values matched.
Six out-of-order results per backend matched sequential rendering.

Across the initial and fresh Windows shot checks, each backend matched
50 output pictures at both bit depths and after ProRes export. This
covers 800 shutter views, 73 exposure groups and 30 out-of-order
requests per backend. The WSL2 results above cover the first 25 shot
pictures and nine stills before encoding.

The full Windows Python suites for the still checkpoint passed 529
CPU tests and 549 CUDA tests, with 31 and 11 optional skips respectively.
Both standalone install checks passed. CTest passed nine CPU and twelve
CUDA tests, including the synthetic device target and reuse of a caller's
CUDA context.

The [manual still checkpoint matrix](https://github.com/rippe77/Sisu360/actions/runs/53175294186)
passed at `84ca8f8` with MSVC, clang-cl, GCC, Clang, sanitizer tests
and Windows and Linux CUDA compilation. The hosted jobs used
synthetic inputs. Local Windows and WSL2 runs supplied GPU runtime
evidence.

### Preview history across 164 source pictures

Run a 164-frame stereographic preview from a matching 30000/1001 fps
X4 LRV at 256 × 144. Start at source position 189.5 and advance by
1.5 source frames per output. Use camera heading, yaw 169° to −90°,
pitch −5° to 10°, FOV 95° to 130° and shutter 210° to 180°.

Both Windows backends reproduced the 164 distinct source pictures and
their timing, hashes and seam states. This spans the 128-entry seam
cache and skips source pictures throughout. All 6,045,696 RGB48 and
BGR8 pixels and 164 decoded ProRes pictures per backend matched the
pinned fork. Three out-of-order results per backend matched the same
linear output.

### Clipped moving previews

Use the half-open output range on the full shot timeline. The first
selected frame starts a fresh seam at the preview lens resolution.
For a source independently selected by Sisu360 and the fork, compare
the ordered subviews, exact decoded planes, poses, seam updates,
RGB48, BGR8 and all decoded ProRes frames.

| Input | Output range | Requested → preview raster | Projection and playback | Views / exposure groups |
|---|---|---|---|---:|
| Bare X4 original, 30000/1001 fps | [5, 12) of 18 | 1920 × 1080 → 960 × 540 | Rectilinear, camera heading, 1× at source position 127.5 with smooth interior keys | 17 / 7 |
| Matching X4 LRV, 30000/1001 fps | [5, 12) of 18 | 1920 × 1002 → 960 × 500 | Stereographic, camera heading, 1.5× at source position 189.5 with shutter 210° to 180° | 92 / 7 |
| GoPro MAX original, 30000/1001 fps | [4, 9) of 14 | 840 × 1260 → 640 × 960 | Panini, world hold, 2.5× at source position 18.5 with shutter 210° to 180° | 34 / 12 |

On Windows both the CPU and CUDA wheels matched all 19 preview pictures,
totaling 10,060,800 pixels at each depth per backend. All decoded ProRes
frames and nine out-of-order results per backend matched. The fork and
Sisu360 independently selected half lens size for the X4 original and
native lens size for the LRV. The preview fixture keeps the same original
aim knots and source-time curve across and outside the requested interval.

On Debian 13 under WSL2, an installed GCC 14.2 and CUDA 13.1 wheel
matched the same 19 pictures per backend before encoding, at both
depths, including the nine out-of-order results. The camera inputs and
reference traces were mounted read-only and the container had no network.

Use the local diagnostic runner `examples/compare_shot.py` with
`--window START STOP` and the full `--frames` count. Add `--proxy`
for a confirmed matching X4 LRV. Use `--preview` alone to exercise
the preview raster across an entire shot.

### H.264 delivery at preview and 1080p sizes

Compare two real X4 windows on Windows with the pinned fork and FFmpeg
9.1. Use ungraded, video-only H.264 MP4. Run both libx264 and NVENC
with the same encoder settings on both sides.

| Input | Output | Camera and playback | Pictures |
|---|---|---|---:|
| Matching X4 LRV, 24 fps | 960 × 540 at 30 fps | Stereographic camera heading, source position 62.75, initial freeze and half a native frame per output frame. Render [3, 13) of a 17-frame shot. | 10 |
| Bare X4 original, 30000/1001 fps | 1920 × 1080 at source rate | Rectilinear world hold, 1× from source position 134.5, yaw crossing ±180° and no virtual shutter. | 3 |

The clip comparison checks presence of every media frame, exact durations
and presentation timestamps, input digests, poses, seam updates, both
pre-encoder bit depths and the decoded YUV420P samples. Re-encoding
the reference RGB48 through the same pipeline provides an independent
replay check. At 30 fps the rounded MP4 edit reduced the reported
overall duration by five ticks at 15360 Hz. Each sample still occupied
exactly 512 ticks at its expected presentation position.

Each Windows rendering backend matched all 13 decoded pictures for
each H.264 encoder. Each of the four renderer and encoder combinations
also matched 11,404,800 RGB48 and BGR8 pixels and six out-of-order
requests. On Debian 13 under WSL2, FFmpeg 9.1 with libx264 reproduced
the 13 Windows reference MP4 frames with both GCC 14.2 CPU and CUDA
13.1 rendering. The native samples and presentation times matched in
every case, including the reference replay. The same installed wheel
passed 97 synthetic shot and diagnostic tests. A separate WSL2 run
reproduced the ten-frame NVENC proxy preview with both the CPU and CUDA
projection paths, including the native decoded samples and clock.
Audio muxing remains a separate consumer check.

### Original-only 2160p and a late proxy preview

Use a verified bare 24 fps X4 pair. Start the original-only shot
5.5 frames before the end of motion coverage. Render three 3840 ×
2160 stereographic pictures in camera heading, from yaw 169° to
−179° with FOV 95° to 103°, at 1× and with zero shutter. Independently
check a seven-frame, 960 × 540 fisheye preview from the matching LRV.
Use FPV hold, 180° shutter and output range [3, 10) of a shot starting
13.5 source frames before the end of motion coverage.

Both Windows renderers matched all 10 pictures before encoding at
both bit depths and after ProRes decode. This includes 24,883,200
exact 2160p pixels and 3,628,800 exact proxy preview pixels per
backend. The input, pose, seam and exact presentation-time checks
passed. Six out-of-order results per backend matched the linear
render.

### Rec.709 consumer preset

Pass the `rec709` grade selection to the fork and independently
require the reference to identify the recording as Rec.709. Compare
the tagged delivery and both pre-encoder depths. Use the consumer's
stereographic world hold with yaw 171° to −179°, pitch −5° to 10°
and FOV 95° to 103°.

| Input | Output | Verified frames per Windows backend |
|---|---|---:|
| Bare 24 fps X4 original | 2160 × 3840 portrait, sharp shutter, ProRes | 3 |
| Matching X4 LRV | 540 × 960 portrait preview, 180° shutter, H.264 NVENC | 5 |
| Original GoPro MAX | 640 × 360, sharp shutter, ProRes | 3 |

All 11 decoded frames and 28,166,400 pre-encoder pixels at each
depth matched on CPU and CUDA. These cases exercise the Rec.709
preset without a look-up table or a log input. With the latest
diagnostic checks, the Windows CPU wheel passed 531 tests with
33 optional skips. The [manual preview matrix](https://github.com/rippe77/Sisu360/actions/runs/53185199704)
passed with MSVC, clang-cl, GCC and Clang, including Linux sanitizer
checks and Windows and Linux CUDA compilation. The Linux environment
also encoded and decoded all eight frames of a synthetic 640 × 360
H.264 NVENC clip before the [camera preview comparison](#h264-delivery-at-preview-and-1080p-sizes).

### Repeatable shot parity matrix

The [local matrix runner](../tests/reference/reframe360-9695556.md#repeat-the-shot-parity-matrix)
checks four Rec.709 bare X4 groups (original and LRV at each of
30000/1001 and 24 fps) and an original 30000/1001 fps GoPro MAX group.
Each group uses stereographic and rectilinear projection in both
World and Camera Heading hold. Output is 256 × 144. The full original
shots have eight frames, and the proxy previews select [2, 6) of the
shot. Rec.709, exact source rate, both output depths and backward
replay are checked in every case.

All 20 cases per Windows backend matched at both depths, covering
128 pictures, 296 ordered shutter samples and 60 replay requests per
backend. On the first run the exact rate check rejected the MAX
fixture when it was labeled 25 fps. The reference trace recorded
30000/1001 fps. All eight MAX rows passed when repeated with the
correct rate. The Windows CUDA wheel passed 552 Python tests with
12 skips and all 12 CTest checks.

The full pixel-revision-14 matrix was repeated with one approved
untagged bare X4 pair at each rate and one original MAX recording at
30000/1001 fps. Each of Windows CPU, Windows CUDA, WSL2 Linux CPU
and WSL2 Linux CUDA matched all 20 rows. The four combinations
matched the source-picture selections and 1,024 pre-encoder BGR8
and BGR16 image rasters in total. The replay check visited the last,
middle and first picture of each row. Comparisons used the same
recordings and the pinned fork's Windows reference rasters. The
recordings and image digests stayed local.

### Cost of the full 4K reference check

The [continuous 120-picture regression](../tests/reference/reframe360-9695556.md#long-4k-regression)
compares both output depths to the diagnostic fork before compression.
It includes sensor, source, pose and seam checks plus three backward
requests. A subsequent checksum hit tests source selection and output
pixels without a new fork process.

On Windows, isolate the comparison of matching RGB48 and BGR8 images,
including channel order, rounding and both SHA-256 digests. Fill an
in-memory 3840 × 2160 × 3 array with sequential unsigned 16-bit codes
wrapping at 65536. Warm each implementation once and alternate the order
for five pairs. The median fell from 434.01 ms to 157.88 ms per picture
with packed BGR data, one 8-bit conversion and an exact equality check
before computing any error magnitudes. Aggregate CPU usage was 12–25%
and 19–39% respectively. Tests with padded rows check single-bit changes,
two changed channels at one pixel and maximum errors in both directions.

On the bare X4 original the two Windows CUDA runs produced identical
21,211-byte manifests and no differing pixels in either depth. The first
full run retained the diagnostic and took 152.1 s. The second used the
new comparison and discarded its temporary diagnostic after 113.5 s.
Both CUDA rechecks took 12.4 s, and a CPU recheck took 60.2 s. These
single runs used different retention settings and shared the machine
with other work. Use the paired in-memory measurements to assess the
comparison change. These times include test overhead and cannot be used
to infer rendering throughput.

### Synthetic lens axis checks

The [six 17 × 17 views](../tests/reference/reframe360-9695556.md#regenerate-the-synthetic-golden-vectors)
matched the fork's RGB48 checksums with MSVC, clang-cl with AVX2, GCC
and both CUDA builds. Windows and Debian under WSL2 each passed all
12 CTests, including CUDA with fresh and preinitialized contexts.
The [two wide singular views](improvement-candidates.md#singular-lens-grid-vertices)
have no successful fork output and are separate experiments.

When repeating the GPU tests in a local WSL2 container, expose
`/dev/dxg` and mount the complete `/usr/lib/wsl` tree read-only.
Prepend `/usr/lib/wsl/lib` to the library search path. With just the
`lib` subdirectory mounted, the GPU tests reported an insufficient
driver version on this host. The same binaries passed with the full
driver tree on driver 621.47.

### Consumer-generated camera curves and the installed CUDA API

Run the existing adapter and frame-selection suites from an isolated
archive of SisuCutAI's integration checkpoint `d2b4f0d`. The two
suites passed 71 tests with five optional skips without the wheel, and
76 tests with the installed Sisu360 CPU wheel.

Use the same checkpoint's `camera.shot_spec` to build 640 × 360
stereographic World shots with the Rec.709 preset. Use smooth camera
keys at output positions 0, 2.25 and 8, including a yaw wrap and
fractional roll. Compare eight frames from a 24 fps bare X4 original,
the range [3, 7) from its verified LRV and eight frames from a GoPro
MAX original. The comparison sets sound to `none` for video-only
delivery. The consumer's normal preview requests the clip sound.

On Windows the CPU and CUDA wheels each matched 20 pictures at
both depths and after ProRes decode. Each backend matched
4,608,000 pixels per depth and nine backward replay results.
The original and companion selections matched on all eligible
source pictures.

An independent MSVC CMake target linked the installed CUDA package
and used `render_shot_device` on a clipped X4 LRV preview. It rendered
three out-of-order BGR16 results with multiple source pictures per
output into a caller-owned pitched allocation on a non-default stream.
All images matched the CPU shot and the row padding retained its
sentinel value. The calling stream was complete on return.

### First matched timing of the reference preview path

Use a verified bare 24 fps X4 LRV. Render 24 pictures at 960 × 540
from source position 62.75 with World hold, a smooth stereographic
camera move and zero virtual shutter. Use Rec.709, video-only H.264
NVENC and the same FFmpeg 9.1 executable. Time source open through
FFprobe verification on Windows. The plain pinned fork uses software
decoding, and the Sisu360 runs use CPU or CUDA for decode and projection.
Set six OpenMP threads and alternate the order of the paired runs.
The decoded video matched on all 24 pictures in each pair.

| Sisu360 backend | Fork median | Sisu360 median | Fork time / Sisu360 time, range |
|---|---:|---:|---:|
| CPU | 1.35 s | 2.45 s | 0.52–1.07 |
| CUDA | 1.04 s | 1.83 s | 0.56–0.64 |

Three pairs per backend are an initial timing check. Aggregate system
CPU use during the runs was 18–37% on a shared machine. GPU load was
unavailable. The observed timings did not establish a repeatable speed
advantage for this configuration.

Repeat twice per backend with stage timers. The 24 Sisu360 draws,
including source selection, decode, seam work and projection, took
0.46–1.74 s on CPU and 0.76–0.77 s on CUDA. CUDA shot open took
0.16–0.42 s, RGB packing took about 0.20 s and pipe writes took
0.12–0.14 s. Fork verification varied between 0.14 s and 0.73 s.
All pictures remained exact. Isolate input reads and seam processing
from projection before selecting a renderer optimization. This 1×
shot already uses consecutive source frames, so it leaves retimed
seek costs to a separate workload.

### Decoder work in two 2× shots

The Windows CPU and CUDA wheels each drew twelve 256 × 144 pictures
from an approved bare X4 LRV and twelve from an approved GoPro MAX
original. Both shots advanced two source frames per output with zero
virtual shutter. The X4 case used World hold and stereographic
projection. The MAX case used Camera Heading and rectilinear
projection. The selected source, pose, RGB48 and BGR8 matched the
pinned fork in all 48 output comparisons. Three replay requests
per case also matched.

Counts are per backend for the forward pass before replay. A seek or a
decoded picture on either MAX track counts separately.

| Input | Demux seeks | Decoded preroll | Decoded across selected span | Selected pictures | Seam updates |
|---|---:|---:|---:|---:|---:|
| X4 LRV | 1 | 13 | 23 | 12 | 12 |
| MAX original | 2 | 46 | 46 | 12 | 0 |

Use [the shot comparison](../tests/reference/reframe360-9695556.md#compare-nearest-frame-shots)
with `--start 52.75 --frames 12 --advance 2 --shutter 0 --end-shutter 0
--color-grade rec709 --replay`. Select the corresponding input and hold.
The diagnostic reports decoder counts before replay. The synthetic GOP
test independently checks the exact counts. Timing the retimed encoder
path under comparable system load is a separate measurement.

### Matched 2× H.264 preview timing

Use the [matched preview timing runner](../tests/reference/reframe360-9695556.md#time-a-matched-reference-preview)
to repeat this configuration.

Use the same 24 fps bare X4 LRV, 960 × 540, 24 output pictures,
source position 62.75 and the same camera keys as the
[1× timing](#first-matched-timing-of-the-reference-preview-path).
Advance two source pictures per output and use zero virtual shutter.
Time the plain pinned fork with software decode and Sisu360 with CPU
or CUDA from shot open through FFprobe. Use the same FFmpeg 9.1
H.264 NVENC settings and alternate the order of three pairs. Decode
the files for the exact pixel and PTS comparison outside the timer.

| Sisu360 backend | Fork median | Sisu360 median | Fork time / Sisu360 time, range |
|---|---:|---:|---:|
| CPU | 1.37 s | 2.38 s | 0.50–0.79 |
| CUDA | 1.18 s | 1.72 s | 0.63–0.73 |

All six matched pairs had 24 exact decoded output pictures each.
Sisu360 used one seek, 50 decoded pictures (three preroll and
47 across the selected span) and 24 seam updates for each run.
The CPU draws took 1.53–1.61 s, and the CUDA draws took 0.66–0.81 s.
CUDA RGB packing took 0.10–0.21 s and pipe writes took 0.14–0.21 s.
Aggregate system CPU use ranged from 21% to 40% during the runs.
The measurements still favor the fork in this workload and put
the next profiling focus on the cost within each draw and delivery.

With `--reference-decoder nvdec`, three fresh CUDA pairs had medians
of 1.57 s for the fork and 1.58 s for Sisu360. The individual fork-time
to Sisu360-time ratios ranged from 0.80 to 1.27 under 19–37% aggregate
system CPU load. All 24 pictures per pair still matched.

### Matched 2× 2160p export timing

Use the 24 fps bare X4 original from the same pair as the preview. Run
the [timing runner](../tests/reference/reframe360-9695556.md#time-a-matched-reference-preview)
with `--original --start 20.25 --frames 8 --advance 2 --host-load`.
Use 3840 × 2160, software decode in the fork and the same FFmpeg 9.1
H.264 NVENC output settings on both sides. Retain the same stereographic
World camera path, zero virtual shutter and six OpenMP threads.

| Sisu360 backend | Fork median | Sisu360 median | Fork time / Sisu360 time, range |
|---|---:|---:|---:|
| CPU | 7.71 s | 10.30 s | 0.74–0.84 |
| CUDA | 7.24 s | 4.91 s | 1.38–1.53 |

All six matched pairs had eight exact decoded output pictures each.
Sisu360 used two seeks and decoded 30 pictures across the two tracks.
Each run performed eight seam updates. CUDA spent 2.43–2.49 s drawing
and 1.00–1.12 s packing RGB for FFmpeg. Aggregate system CPU use ranged
from 26% to 48%. The GPU reached 100% in the sampled intervals during
each Sisu360 CUDA run.

With `--reference-decoder nvdec`, three fresh CUDA pairs still matched
on all eight pictures per pair. The fork median fell to 3.14 s, and
the Sisu360 median was 4.96 s. The individual fork-time to Sisu360-time
ratios ranged from 0.63 to 0.85 under 33–45% aggregate system CPU load.
For Sisu360, drawing took 2.46–2.49 s and packing took 1.01–1.10 s.
The NVDEC fork result sets the stronger comparison for this export.

Feeding Sisu360's BGR16 output directly to FFmpeg with `--bgr-pipe`
kept all decoded pictures exact in another three pairs at each size.
For 2160p, the NVDEC fork median was 2.99 s and Sisu360's was 3.98 s.
Sisu360's preparation of the packed input took 0.05–0.07 s and drawing
took 2.39–2.47 s. At 960 × 540 the medians were 1.58 s and 1.48 s,
respectively, with per-pair results favoring different renderers.
The direct BGR pipe removes the explicit channel reorder from the
measured pipeline and provides a baseline for GPU-resident delivery.

### Matched 4K shutter export after grid reuse

On Windows, run the [paired timing program](../tests/reference/reframe360-9695556.md#time-a-matched-reference-preview)
against the pinned MAX-capable fork with NVDEC on both sides. Use a
tagged bare X4 original at 30000/1001 fps, beginning at source frame
30. Advance at normal speed and set a 180° shutter. The smooth World
stereographic move changes yaw from 68° to 116°, pitch from −3° to 7°
and FOV from 75° to 90°. Both sides use FFmpeg 9.1 H.264 NVENC P6 HQ,
VBR CQ 18, limited-range BT.709 and no audio. Sisu360 uses CUDA, one
selected picture of prefetch and the packed BGR16 host pipe.

Alternate order for three pairs at each length. These times include
the full external FFprobe decode on both sides. Separate decoded YUV
hashes and timestamp comparisons ran outside the timer.

| Pictures | Fork median s | Sisu360 median s | Paired speedup range | Aggregate CPU, fork / Sisu360 |
|---:|---:|---:|---:|---:|
| 36 | 20.026 | 6.035 | 3.26–3.32× | 79–80% / 19–22% |
| 120 | 28.649 | 12.570 | 2.23–2.32× | 68–69% / 21–23% |

With the same 120-picture shot, repeat three pairs timing completion
of each producing process separately. Before the external probe the
medians were 23.034 s for the fork and 7.227 s for Sisu360 (5.21 and
16.60 fps). Paired ratios ranged from 3.13 to 3.37. The fork performs
additional internal verification before returning. Including the
external probe gave 28.280 s and 12.595 s. Aggregate CPU usage was
67–69% and 22–24% respectively. Each Sisu360 pass used 560 shutter
samples, at most eight in one output, and 260 decoded track pictures.
All decoded YUV samples, frame times and durations matched in every
pair. A separate 36-picture repeat matched all frames with 519 shutter
samples and a peak of 27 per output. The faster camera motion explains
why this shorter cut costs more time per delivered picture.

This compares completed video-only jobs. The direct OpenCV
NVENC experiment uses a different camera path, encoder configuration,
image depth and audio muxer.

### Host and device output for the same 2160p shot

An independent MSVC program linked the installed CUDA package and
drew the eight-picture retime into host images and into a reused
pitched CUDA allocation with `render_shot_device`. The output matched
byte for byte in all three repetitions. Host draws took 2.20–2.30 s
and device draws took 2.06–2.08 s. The separate verification download
of 398 MB took 0.034–0.037 s. The observed draw difference includes
host image allocation, output staging and transfer. Timing ends at
image delivery, before encoding. Aggregate CPU use across each pair
was 19–28%, and the sampled GPU reached 100%.

### Timed stages within a reference draw

Repeat the two 2× X4 configurations with
`--reference-decoder nvdec --bgr-pipe --stage-timing --host-load`.
On Windows, all three pairs per CUDA configuration and both 2160p
CPU pairs matched the decoded output and PTS. Stage times are medians
in seconds summed across each output sequence.

| Output | Backend | Decode | X4 reduction | Seam gather and solve | Exposure | Whole draw |
|---|---|---:|---:|---:|---:|---:|
| 2160p, 8 frames | CUDA | 0.180 | 0 | 0.031 | 1.977 | 2.195 |
| 2160p, 8 frames | CPU | 0.401 | 0 | 0.034 | 1.864 | 2.300 |
| 960 × 540, 24 frames | CUDA | 0.050 | 0 | 0.072 | 0.408 | 0.532 |

Exposure includes view setup, projection, workspace handling and host
delivery. About 90% of CUDA draw time at 2160p was in that stage. The
median end-to-end CUDA times were 3.09 s against 2.70 s for the NVDEC
fork at 2160p and 0.99 s against 1.08 s for the LRV preview. System
CPU use ranged from 26% to 40%. Use timings from the same paired runs
when comparing performance under changing host load.

### CUDA kernel and delivery within an exposure

The same single-sample shots were timed with CUDA events. Three
original-only pairs and two LRV pairs matched the NVDEC fork on decoded
pixels and PTS. The values below are medians across the paired runs.

| Output | Exposure | CUDA kernel | Host allocation call | Output copy stage |
|---|---:|---:|---:|---:|
| 2160p, 8 frames | 2.003 s | 1.895 s | 0.0015 s | 0.082 s |
| 960 × 540, 24 frames | 0.411 s | 0.353 s | 0.0050 s | 0.019 s |

The output events include pageable staging and submission time. At
2160p the kernel accounted for about 95% of the exposure stage, with
398,131,200 bytes delivered to the host. End-to-end medians were 3.15 s
for Sisu360 CUDA and 2.74 s for the NVDEC fork. In two further exact
2160p pairs with Sisu360 NVDEC decode and CPU projection, the medians
were 3.26 s for Sisu360 and 2.76 s for the fork. Sisu360 spent 0.41 s
in decode and 1.81 s in exposure on that path.

### Shared corners in single-sample X4 projection

The updated CUDA launch covers two horizontal cells per block and
computes their six distinct corners. Each cell samples with its
original four positions and the same interpolation order.

Alternate the installed baseline and candidate wheels on the same
two shots with the CUDA stage profiler. Use three 2160p pairs and two
LRV pairs. The output matched the NVDEC fork in every trial.

| Output | Baseline kernel median | Shared-corner kernel median |
|---|---:|---:|
| 2160p, 8 frames | 1.916 s | 1.892 s |
| 960 × 540, 24 frames | 0.364 s | 0.357 s |

End-to-end medians in the 2160p pairs were 3.20 s for the baseline
and 3.19 s for the candidate. A separate comparison against the fork's
pre-encoder trace matched RGB48 and BGR8 across all eight original
pictures, all 24 preview pictures and six replay requests. Windows
CUDA passed 12 CTests and 125 targeted installed-wheel checks with
one optional skip, including partial tiles and both output depths.
The installed CUDA CMake consumer passed with and without OpenCV.
The changed CUDA translation units compiled on Linux with GCC 14.2
and NVCC 13.1. The repeated timings and this revision's GPU runtime
checks were on Windows.

### One read-only job per CUDA grid

NVCC 12.8 compiled the single-sample reference projector with a 3,824-byte
per-thread stack frame for X4 and a 3,904-byte frame for MAX. The device
sampling helpers take the address of the by-value `Job`. On supported
NVCC targets, `__grid_constant__` allows these helpers to read the launch
parameter directly. The respective stack frames shrank to 88 and 160
bytes. The compiler retains the ordinary declaration below compute
capability 7.0. Sampling, pixel arithmetic and launch dimensions are
identical.

On an RTX A1000 Laptop GPU on Windows, Nsight Compute 2026.4.1 collected
the following counters on the first frame of the same original 2160p
X4 shot. Clock and cache controls were disabled for both captures.
Local store sectors count requests at the L1/TEX interface.

| Metric | Baseline | Shared launch parameter |
|---|---:|---:|
| Kernel duration | 230.96 ms | 30.04 ms |
| Local load sectors | 25,973,857 | 3,110,396 |
| Local store sectors | 971,653,905 | 3,240,353 |
| DRAM write bytes | 10.42 GB | 16.82 MB |
| Registers per thread | 106 | 106 |

Repeat without kernel replay using the CUDA event timing from the
[shot driver](../tests/reference/reframe360-9695556.md#time-a-matched-reference-preview).
Use the same 30000/1001 fps bare X4 original and companion throughout.
Alternate the previous and candidate builds in three draw pairs per
output. All BGR16 draws matched byte for byte. The original started at
20.25 source frames and the LRV at 62.75, both at 2× and with zero
shutter. Aggregate CPU usage outside the test process ranged from
about 17–33% across the draw comparisons. The results are medians.

| Output | Baseline kernel | Candidate kernel | Baseline exposure | Candidate exposure |
|---|---:|---:|---:|---:|
| 2160p original, 8 frames | 1.799 s | 0.232 s | 1.932 s | 0.347 s |
| 960 × 540 LRV, 24 frames | 0.346 s | 0.046 s | 0.400 s | 0.101 s |

Run three alternating NVDEC reference and CUDA candidate H.264 NVENC
pairs per size with `--bgr-pipe --stage-timing --host-load`. The encoded
frames matched on decoded pixels and PTS in every pair. Median end-to-end
time was 2.83 s for the fork and 1.69 s for Sisu360 at 2160p, and 1.05 s
and 0.66 s for LRV preview. System CPU load including the tested process
was 27–44% on the fork runs and 17–30% on the paired Sisu360 runs.
An independent pre-encoder comparison matched all 32 X4 pictures at
both depths, including the source and pose checks, and six replay
requests. Eight MAX pictures at 960 × 540 and three replay requests also
matched at both depths on an approved original. These timings cover the
short video-only X4 workloads above.

Windows CUDA passed all 12 CTests, 122 installed-wheel tests with one
optional skip, and the separate installed CMake consumer with and without
OpenCV. A Debian 13 container under WSL2 also passed all 12 CUDA CTests
and both installed CMake consumers with GCC 14.2 and NVCC 13.1. A minimal
launch compiled for both 6.1 and 8.6 with NVCC 12.8 to check the annotation
guard. Runtime measurements were on compute capability 8.6.

#### Native CUDA projection

The native projector uses the same launch parameter annotation. On the
synthetic 512 × 256 stitched input, one device-output projection at
320 × 180 spent 2.869 ms before the change and 0.018 ms after it in
Nsight Compute. Local store sectors fell from 6,933,216 to 43,192 at
64 registers per thread.

On the Windows X4 original, the median of three alternating pairs for
twelve 1920 × 1080 cubic-luma BGR16 views fell from 725.4 to 7.9 ms in
CUDA kernel time and from 1.14 to 0.42 s for open, decode, render and
image comparison. Outside-process CPU load was approximately 14–18%.
On the corresponding LRV, the four 640 × 360 `bilinear_2x2` views per
source frame took 8.90 and 8.91 ms of combined kernel time over twelve
frames. Each LRV run was too short to estimate outside-process CPU load.
All images matched the previous build byte for byte in both workloads.
These are native-projector controls. The camera-specific reference
comparisons are above.

### In-process Python capture

The installed CPU wheels on Windows/MSVC and Debian 13/GCC under WSL2
passed the synthetic `VideoCapture` tests for EOF and seek recovery,
four yaws from a single held PTS, buffer reuse and MJPG video-only output
read back with OpenCV 5.1. Linux also passed the host tests before OpenCV
was installed. Both passed nine CTests and the standalone CMake consumer
checks with and without OpenCV. The installed CUDA wheels passed the
synthetic capture, paired decode and host buffer checks on both systems.

On Windows, open an approved 30000/1001 fps bare X4 original and its
matching LRV separately with the CUDA backend. At source picture 23,
reset the seam and use the reference lens reduction for a 768 × 432
analysis still. Request world hold, stereographic projection, pitch −5°,
horizontal FOV 110° and yaws 0°, 90°, 180° and −90°. A single
`VideoCapture.seek_pts` selected the picture for all four directions.
`render_views(..., fine=True)` matched every pixel of the pinned fork's
[pre-encoder stills](../tests/reference/reframe360-9695556.md#compare-the-four-analysis-stills)
at both depths on the original and the LRV. Rendering the two sets of
views did not advance either decoder. This run verified pixels and reuse.
The CUDA OpenCV build and matched application timings are separate checks.

### Four-view analysis through VideoCapture

On Windows, repeat isolated analysis requests at picture 23 of the same
X4 original and LRV. Use the consumer's four world-hold directions in
stereographic projection at pitch −5° and FOV 110°. The legacy request
starts four pinned reframe360 still previews and reads one JPEG tile per
view. The candidate opens one CUDA capture, seeks once and renders four
fine views at the same 1536 × 864 tile size. Both paths use Pillow Lanczos
to produce four 384 × 216 RGB images for the consumer. A separate raw
comparison matched the 1536 × 864 stills at both depths on both inputs.

Run [the analysis timing driver](../examples/bench_capture.py) with the
approved fixture variables, `--host-load --repeat 5` and the plain pinned
fork. Add `--proxy` for the LRV. Alternate the order. The results are
for serial, single-instant requests on the same laptop. The CPU total
included the legacy renderer processes, and the sampled total across
both routes varied between about 25% and 42%.

| Source | Median reframe360 | Median Sisu360 | Median paired speedup | Paired range |
|---|---:|---:|---:|---:|
| Original | 6.691 s | 0.509 s | 12.83× | 11.14–17.44× |
| LRV | 2.116 s | 0.299 s | 6.75× | 4.47–7.13× |

The capture retained one selected picture across all four views. Its
decoder counts were eight original track pictures or four LRV pictures,
including preroll. These are analysis delivery timings. Interactive
preview and final export have separate qualification gates.

### CUDA OpenCV capture

Build [CUDA OpenCV 5.1](opencv-cuda.md) with Python bindings and CUDA
image processing on Windows and Debian 13 under WSL2. Synthetic tests
passed with the installed CUDA wheels. They exercised BGR8 and BGR16,
reuse into the same allocation, owning `read_cuda()` output, a supplied
OpenCV stream, invalid dimensions, EOF and exact comparison with the
host delivery path. Grayscale conversion through OpenCV also matched
the CPU output on the synthetic control.

On the Windows X4 original, open the CUDA capture with reference seam
and motion enabled. Process eight consecutive source instants, producing
four 640 × 360 BGR8 views into preallocated `GpuMat` targets at each
instant. Use world hold, stereographic projection, pitch −5° and FOV
110°, then convert to grayscale on the supplied OpenCV CUDA stream.
In a separate verification run all 32 views matched host delivery
exactly on both Windows and WSL2. The WSL2 run also performed all 32
OpenCV grayscale conversions. In the Windows Nsight Systems run, leave
verification downloads out.
Check that rendering and conversion leave the same PTS and decoder
count for all views of each instant.

The trace recorded 32 `project_cells` launches and 32 grayscale kernels.
No complete source or output images crossed the host/device boundary.
The D2H copies were eight 408,960-byte seam sample reads and 32 four-byte
coverage flags. H2D copies were eight 272,640-byte seam coordinate
uploads and 32 3,840-byte optics uploads. The decoder also copied planes
between GPU buffers. Device delivery here uses the normal reference view
sampling path.

### CUDA fine still delivery

CUDA reduces the developed double-size BGR16 raster with the reference
integer box filter. A NumPy target downloads the final raster, reducing
that transfer by 8× for BGR8 or 4× for BGR16. A `GpuMat` target receives
the result on the device. Test both bit depths on Windows and WSL2 with
an independently reduced synthetic reference. The reusable target test
writes into an odd-width ROI and verifies its neighbouring pixels.

On Windows, the pinned fork and CUDA host output matched for all four
single-tile 1536 × 864 views at both bit depths, on an X4 original and
its matching LRV. The eight-instant [X4 OpenCV workload](#cuda-opencv-capture)
also passed with `fine=True` on Windows and WSL2. Its Windows Nsight trace contained no
complete image transfers between device and host. Seam samples, optics
tables and coverage flags accounted for all host/device transfers.
Windows CUDA also matched the pinned fork on four 1536 × 864 views
from an original GoPro MAX with a validated reference sensor track.

Compare the [same four-view host request](#four-view-analysis-through-videocapture)
before and after moving the filter, with five alternating pairs per
input. These are new paired timings on the same laptop with aggregate
CPU utilisation of about 16–47%. Use the earlier table for the separate
comparison against the fork.

| Source | Prior median | CUDA filter median | Median pair speedup |
|---|---:|---:|---:|
| Original | 0.450 s | 0.393 s | 1.14× |
| LRV | 0.376 s | 0.333 s | 1.13× |

### Selected X4 still batches

The fork's still command observes only the requested pictures and uses
one-frame seam settling. The timeline seek policy had 204,058 and
206,488 differing RGB48 pixels on the second and third still of the
first X4 proxy comparison. Selecting the requested pictures alone left
differences because the playback filter still used time-based settling.

The explicit selected history matches the fork at both bit depths on
the 30000/1001 fps bare Rec.709 X4 LRV. Windows CUDA matched all four
angles in separate three-instant and 12-instant batches. Windows CPU
matched the three-instant comparison at yaw 90°.
The installed GCC/CUDA wheel on WSL2 produced the same 24 BGR8 and
BGR16 rasters across the three instants and four views as Windows CUDA.
Run [the ordered still comparison](../examples/compare_still_batch.py)
one direction at a time with the pinned raw still diagnostic and approved
fixture variables. Synthetic checks compare skipped, repeated and
backward selections to the same pictures packed in the requested order.

Time the 12-instant request with `examples/bench_capture.py --proxy`,
`--host-load --repeat 5` and `--frames 23 28 33 38 43 48 53 58 63 68 73 78`.
The legacy route produces four JPEG sheets with 512 × 288 image tiles,
and both routes deliver 48 separate 384 × 216 RGB images. The medians
were 4.523 s for reframe360 and 0.757 s for Sisu360 CUDA. The median
paired speedup was 5.97× with a range of 4.97–7.26×. Aggregate CPU
utilisation over these pairs ranged from about 30% to 59%. Sisu360
decoded 138 track pictures including preroll and reused each selected
picture for its four views.

A later Windows comparison isolated decoder progress in seven alternating
pairs per workload. For exact forward steps of at most eight pictures on
a validated X4 motion clock, reuse the current decoder. Only the selected
picture updates the still seam. All 48 views in the dense test remained
pixel-exact against the fork at both depths. Aggregate CPU utilisation
was about 18–35%.

| Source picture interval | Track pictures before / after | Median before | Median after |
|---|---:|---:|---:|
| 5 pictures | 138 / 59 | 0.605 s | 0.488 s |
| 37 pictures | 130 / 130 | 0.623 s | 0.618 s |

The dense request's median time spent seeking and drawing fell from
0.353 s to 0.242 s. The sparse request still uses regular seeks. Reset
and backward access retain their existing behavior.

### Untagged X4 24 fps color normalization

On an approved bare X4 pair with no codec color tags, the reference's
FFmpeg filters changed 1.7 million YUV component codes on a native-size
proxy picture. The largest observed change was 83 ten-bit code values.
Pixel revision 14 uses the reference area reduction and limited-range
BT.709 conversion through libavfilter before estimating the seam. The
CUDA backend downloads these inputs for filtering, unpacks semiplanar
NVDEC input to match the software filter's planar layout, and uploads
the normalized output for CUDA projection. The tagged BT.709 GPU path
uses the native device filter.

All 16 Windows rows of the 24 fps original and proxy shot matrix matched
at both output depths on CPU and CUDA. These checks cover World and
Camera Heading in rectilinear and stereographic projections. The Windows
12-instant analysis check matched all four directions at both depths for
the proxy. A native original still also matched. WSL2 CUDA matched the
same Windows original and proxy results across 98 rasters at the two
depths. Synthetic checks independently verify the normalized decoded
picture bytes, reverse seeks, and the CUDA download count.

Run the [analysis benchmark](../examples/bench_capture.py) with `--proxy`,
`--host-load --repeat 5` and `--frames 3 5 7 9 11 13 15 17 19 21 23 25`.
For 48 delivered 384 × 216 views from this proxy, the Windows medians
were 4.443 s for the pinned fork and 0.532 s for Sisu360 CUDA, including
the host color conversion. The median paired speedup was 8.19×, with a
5.79–9.66× range and about 24–45% total CPU utilisation.

At pixel revision 15, the same 48 pre-encoder views matched at both
depths on Windows CUDA. Five timed pairs gave medians of 4.115 s for
the pinned fork and 0.482 s for Sisu360. The median paired speedup
was 8.11× (6.32–10.17×) at 13–47% aggregate CPU utilisation.

### Moving preview delivered to OpenCV

Run [the live preview check](../examples/bench_live_preview.py) on an
approved bare Rec.709 X4 original and matching LRV with FFmpeg 9.1,
the plain pinned renderer and the pinned raw exposure diagnostic. The
24-picture 960 × 540 preview uses World hold, stereographic projection,
zero virtual shutter, one source picture per output and a two-degree
yaw change per picture. The decoded input clock and pre-encoder RGB48
and BGR8 images matched across all 24 outputs in the Windows check.

Time the first and all 24 usable host images with five alternating
pairs. The file-based control uses the fork's NVDEC/NVENC H.264 preview
and reads it with OpenCV. The in-process route decodes with NVDEC,
renders with CUDA and returns host BGR8 directly. The first request is
cold on both routes. The observed Sisu360 p95 per-picture latency had
a median of 13 ms across the five runs.

| Delivery | Median first image | Median all 24 images |
|---|---:|---:|
| reframe360 preview file opened with OpenCV | 1.392 s | 1.440 s |
| Sisu360 VideoCapture | 0.155 s | 0.426 s |

OpenCV SDK builds were active during these pairs. Total CPU utilisation
was about 48–71%. Repeat five alternating pairs without the SDK builds
at about 15–41% aggregate CPU utilisation. Median times to the first
and last host image were 1.002 s and 1.045 s with the fork and 0.091 s
and 0.257 s with Sisu360. The median in-process p95 per-picture latency
was 8 ms. This check compares two ways to obtain the same moving views
and measures file encoding only in the file-based control. End-to-end
export retains a separate quality and timing check.

#### Sustained 120-picture previews

Repeat with matching bare X4 LRVs at 24/1 and 30000/1001 fps on Windows.
Use the same 960 × 540 World stereographic preview and yaw step, starting
at source picture 23. Run `--frames 120 --repeat 5 --host-load --bgr8-only`.
Require exact source timing and all 120 pre-encoder BGR8 views before
timing. The 30000/1001 fps RGB48 views also matched. At 24 fps one pixel
at pixel revision 14 differed by [one RGB48 code](improvement-candidates.md#rgb48-rounding-in-a-longer-x4-preview).
The default two-depth comparison rejected that run.
Against the same pinned 24 fps trace, the WSL2 CPU and CUDA wheels
matched all 120 pre-encoder views at both depths. Pixel revision 15
matches all 120 views at both depths on Windows and WSL2, on CPU and
CUDA, after using the fork's sine and cosine in reference orientation.
The synthetic two-sample gyro test locks the affected double-precision
rounding. The full X4 and MAX shot matrix was repeated with the same
reference digests at revision 15, with 40 exact cases and 512 exact
output rasters on each platform.

| Source rate | Fork first / all | Sisu360 first / all | Sisu360 p95 per picture | Median paired speedup |
|---|---:|---:|---:|---:|
| 24/1 | 1.384 / 1.521 s | 0.094 / 0.828 s | 6.95 ms | 1.83× |
| 30000/1001 | 1.463 / 1.614 s | 0.089 / 0.809 s | 6.65 ms | 1.98× |

The paired speedup ranged from 1.59× to 2.21× at 24 fps and 1.91× to
2.03× at 30000/1001 fps. Aggregate CPU utilisation spanned 14–40%.
Each in-process run decoded 123 pictures including preroll. These are
unpaced CPU BGR8 deliveries. Measure Linux, larger views and application
display latency separately.

Repeat five alternating Windows pairs at revision 15 with the default
exact RGB48 and BGR8 comparison. All 120 pictures matched at both
depths for both input rates. Aggregate CPU utilisation spanned 14–39%.

| Source rate | Fork first / all | Sisu360 first / all | Sisu360 p95 per picture | Median paired speedup |
|---|---:|---:|---:|---:|
| 24/1 | 1.461 / 1.595 s | 0.101 / 0.877 s | 7.79 ms | 1.76× |
| 30000/1001 | 1.474 / 1.630 s | 0.104 / 0.933 s | 8.90 ms | 1.77× |

Paired speedups ranged from 1.70× to 2.49× at 24 fps and 1.66× to
1.94× at 30000/1001 fps. The file-based fork renders and encodes the
preview before OpenCV can read it. Both times end at usable host images.

#### Steady preview latency after grid reuse

Run `examples/bench_live_preview.py` with `--frames 120 --repeat 3 --host-load`
and the same two pinned executables. Select `--backend cpu` or
`--backend cuda`, then `--width 960 --height 540` or
`--width 640 --height 360`. The reference always uses NVDEC and NVENC.
Each configuration first checks all 120 moving views against the raw
fork output in RGB48 and BGR8. All eight Windows checks passed.

The table gives medians of three alternating pairs in milliseconds.
First includes opening and seeking. Steady percentiles cover the
remaining 119 calls to grab and retrieve a host BGR8 image. All includes
opening and closing. The fork column includes file creation and playback.

| X4 LRV rate | Backend | Width | First | Steady p95 | Steady p99 | All | Fork all |
|---|---|---:|---:|---:|---:|---:|---:|
| 24 | CPU | 960 | 125 | 19.80 | 22.40 | 1920 | 1810 |
| 24 | CPU | 640 | 141 | 13.50 | 14.47 | 1414 | 1592 |
| 24 | CUDA | 960 | 123 | 7.89 | 8.56 | 909 | 1827 |
| 24 | CUDA | 640 | 175 | 7.16 | 8.11 | 833 | 1835 |
| 30000/1001 | CPU | 960 | 108 | 18.82 | 21.96 | 1843 | 1757 |
| 30000/1001 | CPU | 640 | 120 | 11.87 | 13.26 | 1204 | 1441 |
| 30000/1001 | CUDA | 960 | 98 | 5.58 | 6.01 | 730 | 1709 |
| 30000/1001 | CUDA | 640 | 105 | 6.51 | 7.16 | 713 | 1524 |

None of the 2,856 steady requests exceeded its source frame interval.
The slowest took 23.23 ms. Aggregate CPU use spanned 10–59% with
concurrent work. Repeat under matched load before drawing conclusions
about small differences. The CPU route at 960 pixels did not beat the
fork's total time. These measurements exclude the display and user
interaction.

#### Steady preview latency from originals

Repeat the same Windows benchmark at 960 × 540 with `--input x4-original`
and `SISU360_ORIGINAL` for each bare X4, or `--input max-original` and
`SISU360_MAX` for MAX. The default remains `--input x4-proxy`. Require
the selected file, source quality, layout and output size to agree.
All six 120-picture runs matched the pinned fork's source selections,
RGB48 and BGR8 before timing. These measurements used build `48942f6`.

| Original | Backend | First ms | Steady p95 ms | Steady p99 ms | Over interval / 357 | All ms | Fork all ms |
|---|---|---:|---:|---:|---:|---:|---:|
| X4 24 | CPU | 917 | 190.28 | 203.79 | 320 | 14946 | 4650 |
| X4 24 | CUDA | 177 | 21.19 | 24.42 | 0 | 2077 | 6012 |
| X4 30000/1001 | CPU | 783 | 117.21 | 137.37 | 329 | 9234 | 5078 |
| X4 30000/1001 | CUDA | 172 | 26.08 | 28.14 | 1 | 2535 | 6986 |
| MAX 30000/1001 | CPU | 897 | 49.27 | 66.39 | 59 | 4682 | 2307 |
| MAX 30000/1001 | CUDA | 124 | 6.31 | 6.85 | 0 | 670 | 2527 |

Times are medians of three alternating pairs. Counts include all
119 steady requests per pair. The slowest CUDA request for the
30000/1001 X4 took 33.46 ms. CPU delivery exceeded a frame interval
frequently on originals. Aggregate CPU usage spanned 14–55% and some
runs overlapped synthetic builds. The fork always used NVDEC, NVENC
and file playback. The totals compare workflows and include different
delivery costs. Repeat on Linux and measure the consumer display loop
before drawing conclusions about interactive playback.

#### CPU projection from a retained MAX picture

The CPU X4 single-lens path expanded planar 8-bit codes with two
tables per range. Reuse the same tables inside the common interior
filter for X4 overlap and MAX. Keep packed, high-depth, edge and CUDA
reads unchanged. The synthetic exposure test compares the fast filter
to direct conversion for all 256 codes, both ranges, a nonzero region
offset and different pitches for Y, U and V.

On Windows with six OpenMP threads, seek the MAX original to index 23
once and keep that decoded picture. Use world hold, stereographic
projection, pitch −5°, horizontal FOV 90°, and yaw from 68° in 2° steps.
Warm the renderer once and time only BGR8 rendering. Compare full
output digests outside the timer. Five alternating pairs matched at
each size. Median per-view means in milliseconds were as follows.

| Output | Views per run | Previous | Shared lookup |
|---|---:|---:|---:|
| 960 × 540 | 60 | 10.32 | 7.05 |
| 1920 × 1080 | 20 | 39.57 | 26.79 |

Aggregate CPU usage spanned 12–45%. Every pair improved. These
isolated costs exclude initial seeking, reading the next picture and
display. The Windows CPU shot matrix also matched all 20 X4 and MAX
references at both bit depths with prefetch enabled.

#### Concurrent software seeks on two video tracks

The two tracks have independent FFmpeg demuxers, decoders, lookahead
and counters. A Windows trial overlapped both software reads on every
request. Over three alternating pairs of 24 pictures per original,
median first-image times fell by about 36% on each recording. Steady
read times changed little on X4. Each decoder already has four threads.
Keep overlap for software seeks only. The existing future joins before
checking PTS and before another request can start, including on failure.

Repeat with five alternating pairs of 48 pictures using the same view
and start index as the original preview. Measure from opening the
camera to first host image. Report the median of each run's mean
steady grab and retrieve time separately. All times are milliseconds.

| Original | First, serial | First, concurrent seek | Steady grab, serial | Steady grab after change | Retrieve after change |
|---|---:|---:|---:|---:|---:|
| X4 24 | 1055 | 674 | 92.1 | 92.9 | 9.1 |
| X4 30000/1001 | 869 | 588 | 41.8 | 42.3 | 9.6 |
| MAX 30000/1001 | 854 | 541 | 6.3 | 6.3 | 8.7 |

All 15 pairs improved first image delivery. The BGR8 digests,
presentation timestamps and decoded picture counts matched. Aggregate
CPU use ranged from 24 to 46%. No steady playback speedup is claimed.
The installed MAX tests damage each stream in turn, check that the
error reaches the caller and seek again to a clean keyframe.

#### Forward seeks with timeline seam history

On Windows, open a bare X4 original at 30000/1001 fps with both motion
and the reference seam enabled. Seek to the start, then call `seek_pts`
for source pictures 2, 4, …, 24. Release each returned picture before the
next call. Sum the twelve seek times only. Outside the timer, compare a
digest of every returned seam array and 320 × 180 BGR16 reference view
at 90° yaw. Alternate the order of the builds over three pairs per backend.

| Backend | Previous median | Continue from current checkpoint | Aggregate CPU across runs |
|---|---:|---:|---:|
| CPU | 12.935 s | 1.368 s | 26–44% |
| CUDA | 1.251 s | 0.286 s | 11–21% |

All twelve digests matched. Including the initial seek, track seeks fell
from 26 to 2 and decoded track pictures from 258 to 50. Both paths made
25 seam updates. One CPU repeat had 30% outside load, compared with
13–18% in the others. Even that repeat took 1.470 s. A separate CPU
control using two `next()` calls per request took 1.362 s and returned
the same digest. This gain applies to forward timeline seeks. Consecutive
playback and Shot already advance sequentially.

The [variable-rate regression](../tests/test_reference_seam.py) uses
B-frames and requests ticks just before varying frame boundaries.
At the first such stop, the old path made two seeks and decoded five
pictures. The new path made one seek and decoded four, including one
unobserved picture. At index ten, one seek and eleven decoded pictures
covered all requests. The [CUDA reduction test](../tests/test_reframe_scale.py)
also verifies a reset, lookahead and no full-frame downloads. These
controls passed on Windows and WSL2 Linux.

#### Preview checksums on WSL2 Linux

Generate [private preview checksums](../tests/reference/reframe360-9695556.md#moving-preview-checks-across-local-mounts)
on Windows with the pinned fork and NVDEC, then mount them read-only
with the same five inputs. All ten Linux checks matched the 120 source
indices, expected PTS and both depths for every moving 960 × 540 image.
The installed GCC and NVCC build used the concurrent software seek and
shared CPU lookup. No fork executable ran in Linux. The five manifests
occupied 101,615 bytes in total. The installed Windows CPU build also
replayed all five successfully after the seek change.

The table gives median capture times from three runs in milliseconds
after verification. Count all 357 steady calls per configuration.

| Input | Backend | First | Steady p95 | Steady p99 | Over interval | All |
|---|---|---:|---:|---:|---:|---:|
| X4 LRV 24 | CPU | 369 | 25.50 | 29.00 | 0 | 2116 |
| X4 LRV 24 | CUDA | 393 | 8.15 | 10.72 | 0 | 1189 |
| X4 LRV 30000/1001 | CPU | 298 | 24.49 | 28.89 | 0 | 2033 |
| X4 LRV 30000/1001 | CUDA | 370 | 7.93 | 10.25 | 0 | 1159 |
| X4 original 24 | CPU | 1018 | 160.38 | 172.70 | 334 | 13692 |
| X4 original 24 | CUDA | 450 | 50.88 | 63.75 | 64 | 4914 |
| X4 original 30000/1001 | CPU | 787 | 128.57 | 169.37 | 320 | 11366 |
| X4 original 30000/1001 | CUDA | 496 | 45.40 | 49.61 | 103 | 4324 |
| MAX original 30000/1001 | CPU | 590 | 76.71 | 82.37 | 128 | 4874 |
| MAX original 30000/1001 | CUDA | 239 | 12.77 | 15.29 | 0 | 1189 |

Podman had a three-CPU quota and 4 GiB of RAM. Fixtures were mounted
from Windows. Aggregate CPU usage visible inside WSL2 spanned 2–12%
and excludes work on the Windows host, including overlapping synthetic
tests. Both X4 originals exceeded some frame budgets even on CUDA.
Use these as coverage and latency observations. Repeat under matched
load with guest storage before attributing the delays to a component.

#### WSL2 original preview and file location

Repeat the CUDA 960 × 540 case for the two X4 originals. Alternate
three pairs on the Windows mount and a temporary guest-local copy in
the same offline container, under the same three-CPU and 4 GiB limits.
Verify both depths against the private references before timing each
120-picture run. Exclude copying the recording. Keep the sources
read-only and discard the temporary copy after each set of pairs.

| X4 original | Storage | First ms | Steady p95 ms | Over interval / 357 | Total ms |
|---|---|---:|---:|---:|---:|
| 30000/1001 | Windows mount | 480 | 41.24 | 57 | 3680 |
| 30000/1001 | Guest | 151 | 16.30 | 0 | 1789 |
| 24 | Windows mount | 539 | 68.50 | 68 | 4850 |
| 24 | Guest | 142 | 18.11 | 0 | 1892 |

These are medians from the repeat with direct host load monitoring.
Windows aggregate CPU use was 15–19% over each case including setup
and checks. WSL2 reported 1.5–2.5% during capture. An earlier set
with buffered host reporting also saw no guest-local overruns at
either rate. Every timing pair favored guest storage. These are warm
reads and include filesystem and virtualization effects. Use local
storage when characterizing the Linux renderer. Measure the cost of
copying separately before considering staging in a real workflow.

### OpenCV NVENC video-only

Build [OpenCV 5.1 with `cudacodec`](opencv-cuda.md#optional-nvenc-video-only-check)
and the Video Codec SDK 13.1 interfaces. The installed Windows and WSL2
wheels rendered into a reusable BGR8 `GpuMat` consumed by OpenCV's NVENC
writer. The synthetic check independently counts and decodes all eight
H.264 pictures, compares them with their individual source views and
checks the exact packet duration at 30 fps. Use low-latency tuning for
the raw stream sink, which requires pictures in coding order.

The Windows [Nsight Systems](https://developer.nvidia.com/nsight-systems)
trace of an X4 LRV produced 24 960 × 540 H.264 frames through NVDEC,
Sisu360 CUDA and OpenCV NVENC. FFprobe read all 24 output pictures. The
CUDA trace showed 24 seam sample readbacks and 24 scalar flag reads,
with matching seam and optics uploads. The decoder also copied planes
between GPU buffers. No complete source or output images crossed the
host/device boundary in the CUDA trace. Encoded packets were written to
the local raw H.264 file.

### MAX reference sensor validation

The reference path now requires the raw gyro and accelerometer channels
in addition to the video-aligned attitude. Synthetic fixtures reject
missing channels and invalid accelerometer axes, counters, sample rate
and clock coverage. After the change, all three approved MAX originals
matched the fork on Windows CPU and CUDA. Each comparison covered eight
256 × 144 images at both bit depths in rectilinear Camera Heading hold,
at 2× with a virtual shutter varying from 210° to 180°. Across the
three originals, 100 ordered shutter samples and nine replayed outputs
matched per backend.

Three additional original MAX recordings at 25 fps group several SHUT
streams inside a GPMF packet and omit the device name. The pinned fork
accepted these recordings. The port now validates each exposure group
against its own timestamp and cumulative counter, while retaining the
HEVC strip, track clock and raw sensor checks. Windows CPU and CUDA each
matched all four 1536 × 864 directions at both bit depths on all three
recordings. An installed WSL2 CUDA wheel matched the eight Windows
rasters on one of them. Synthetic checks also reject overlapping groups
and ambiguous split-group tails.
On one 25 fps original, the Windows CUDA renderer matched an eight-frame
Panini World shot at 2× and a virtual shutter varying from 210° to 180°.
All 76 shutter samples, three out-of-order replays, both uncompressed
depths and all eight decoded H.264 NVENC output pictures matched.

On WSL2, an installed wheel built with GCC 14.2 and CUDA 13.1 matched
seven pictures from a clipped X4 LRV and five from a MAX original in the
pinned comparison traces. CPU and CUDA each matched both output
depths, 126 ordered shutter samples and six replayed outputs. The X4
clip was 960 × 500 in stereographic Camera Heading hold and the MAX
clip was 640 × 960 in Panini World hold. The MAX preview advanced
2.5 source frames per output and decoded both tracks with one initial
seek per track. These are Linux results on the same physical host
under WSL2.

### Synthetic input matrix check for I-Log

The [fork's decoder graph](https://github.com/rippe77/reframe360/blob/969555648c4b95d203faa097dd96c83dc4bc9333/src/ffmpeg.blood#L108)
normalizes input that needs it before the lens sampler. FFmpeg 9.1 was
tested with 16 × 16 constant YUV420P10 frames tagged limited range,
BT.2020 nonconstant luminance matrix and BT.2020 primaries. Compare
`format=p010le` with
`scale=out_range=tv:out_color_matrix=bt709,format=p010le`. Read the
first Y and interleaved Cb and Cr codes after shifting each word
right by six bits.

| Input Y, Cb, Cr | P010 format only | Fork normalization to P010 |
|---|---|---|
| 512, 512, 512 | 512, 512, 512 | 512, 512, 512 |
| 512, 360, 688 | 512, 360, 688 | 493, 368, 689 |
| 700, 750, 250 | 700, 750, 250 | 715, 638, 257 |

Use the chromatic cases to catch missing matrix normalization before
testing the I-Log RGB table. Native I-Log qualification also needs
camera optics, timelines and real footage checks.

### Installed package and driverless checks

The [manual matrix](https://github.com/rippe77/Sisu360/actions/runs/53198854320)
at `622cd9f` passed on Windows with MSVC and clang-cl and on Linux with
GCC and Clang. It includes the installed C++ consumers, the independent
wheels, Linux ASan and UBSan, and CUDA compilation with both primary
toolchains. The driverless fixture uses H.264 to check behavior without
a CUDA device. The separate FFV1 test covers unsupported codecs.
CUDA runtime checks ran
locally on Windows and under WSL2 for the real-media cases above.

## Fractional-rate NVENC muxing

The [optional OpenCV NVENC test](../tests/test_capture_nvenc.py) passed
on Windows and WSL2 Linux with OpenCV 5.1, the installed Sisu360 CUDA
wheel and FFmpeg 9.1 on the same laptop GPU. It writes ten 320 × 180
limited-range BT.709 NV12 pictures with OpenCV's low-latency H.264
encoder. The Windows chart measured 0.32 RMS code error after H.264
decoding. The fixture varies luma in every picture and uses two fixed
chroma codes to detect a stale frame or changed color conversion.

The FFmpeg test tool copies the H.264 packets, sets the known BT.709
VUI fields and establishes PTS and DTS on the 30000/1001 fps clock
before muxing. Inspection found ten consecutive video packets with
1001 ticks each on a 30,000 Hz media clock. ALAC preserved all 16,016
48 kHz mono samples, including one impulse at sample 8,008 and another
on the final sample. Compare actual numeric range and decoded planes
alongside tags. The synthetic chart supplies its own NV12 values.
Production render-to-NV12 conversion, in-process muxing and original
audio extraction remain on the consumer delivery worklist.

The explicit CMake target `native_mux` repeats the muxing check through
libavformat and libavcodec with the same independent FFmpeg inspection.
It assigns the rational H.264 clock and the known BT.709 fields,
encodes the test PCM with ALAC, and interleaves audio and video on their
media clocks. Reusing the NVENC test through
`SISU360_TEST_NATIVE_MUX` checks the same ten packets and 16,016 samples.
The native Windows proof on an approved X4 shot also preserved all
16,016 original decoded audio samples per stereo channel. The test
uses an elementary stream as input.

The `native_gpu_export` test also drives the CUDA shot, OpenCV NVENC
and libavformat in one process. It passes compressed packets from the
encoder callback through a memory-backed reader and takes PCM supplied
by the test. Windows and WSL2 Linux both reproduced the same ten
1080p video timestamps and 16,016 decoded source samples per stereo
channel on the approved bare X4 original. Independent inspection
confirmed the BT.709 signaling and a mean absolute BGR error of 2.22
codes on each platform. The exporter writes the finished MP4 in a
private staging directory and renames it once writing succeeds. The
checker uses a temporary PCM input to establish an independent audio
control. The synthetic mux test shortens this input by one sample and
verifies that the program leaves no partial movie behind.

The seven-picture 1080p window at 30000/1001 fps ends between audio
samples. On Windows and WSL2 Linux, the native test retained all seven
1001-tick video packets and all 11,211 original samples per stereo
channel. The ten-picture check still retained 16,016 samples. Mean
absolute BGR error was 2.18 and 2.22 codes respectively on both systems.
The synthetic checks also exercise an eight-picture window that rounds
up to 12,813 samples and a seven-picture 24 fps window with 14,000
samples. Shortening any input by one sample still fails without publishing
an incomplete file. A multi-shot edit must derive each interval from the
cumulative output clock before passing its audio to a writer.

The in-memory reader now pulls encoded batches as libavformat requests
them. The peak queued payload was 87,993 of 187,860 encoded bytes in
the seven-picture shot and 90,660 of 221,598 bytes in the ten-picture
shot on both systems. Video timestamps, decoded picture errors and
audio samples reproduced the results above. These figures measure
the callback queue. They exclude FFmpeg's probing buffers, which have
their own limits, and the test's PCM input.

OpenCV's BGR input leaves the color conversion to NVENC. A red RGB patch
encoded as limited-range YUV 81/90/240 at 320 × 180 (BT.601) and
63/102/240 at 1920 × 1080 (BT.709). Both Windows and WSL2 produced
these codes within the two-code synthetic tolerance on the same GPU.
A separate Windows 3840 × 2160 check matched the 1080p result for red,
green, blue, white and black patches. Recheck new output sizes and
drivers before assigning a matrix to the encoder's BGR output.

### Moving 1080p and 4K export

On Windows, render 120 consecutive pictures from an approved bare X4
original at 30000/1001 fps. Use World hold, the stereographic projection,
a 32° yaw move and a 180° virtual shutter. Compare the selected source
picture, decoded P010, seam and pre-encoder RGB48 and BGR8 against the
pinned fork. To capture the full raster sequence, add a stream-copy
image sequence output on the fork encoder's RGB48 input. A three-frame
synthetic check verified that this capture preserves every byte.

At 1920 × 1080, all 248,832,000 pixels matched at each depth. Encode
the same 1080p input with the previous OpenCV NVENC defaults (P3 and
quality target 30) and with P5, constant QP 17 and a 60-frame GOP. Both
use the low-latency path. Compare the decoded BGR8 to the corresponding
uncompressed picture at every timestamp. The mean absolute channel
error fell from 3.89 to 1.70 codes. The share of channel values at least
16 codes away fell from 2.61% to 0.00059%. The higher-quality setting
used more bits. These results quantify the effect of this encoding
configuration on this shot.

At 3840 × 2160, all 995,328,000 BGR8 pixels matched at pixel revision
15. The RGB48 comparison differed at 28 pixels by one 16-bit code. Both
engines used the same 120 source pictures and 238 ordered shutter
views. Source digests, sensor clocks and seam bins matched. The
higher-quality H.264 export had 1.39 codes of mean decoded channel
error and preserved all 192,192 original samples per stereo channel.
Video packet timestamps followed the exact 30000/1001 fps clock.

After [matching the X4 heading evaluation](improvement-candidates.md#rgb48-rounding-in-a-4k-shutter-sweep),
pixel revision 16 matched all 995,328,000 uncompressed pixels at both
depths on Windows CUDA. The same shot control verified all 238 shutter
views, the source digests, the sensor clocks, the seam bins and three
out-of-order replays. The Windows CPU diagnostic matches the affected
picture at RGB48. The installed WSL2 Linux build matches that picture
at RGB48 and BGR8 on CPU and CUDA. All nine Windows CTests and all 12
WSL2 CTests passed. The external C++ consumer ran with and without
OpenCV on WSL2. Windows ran the plain external consumer and the
OpenCV NVENC timing program against the installed library.

### Direct GPU 4K export throughput

On Windows with the RTX A1000 Laptop GPU, use a tagged bare X4
original and render the same 120-picture 3840 × 2160 shot through NVDEC,
CUDA projection and OpenCV NVENC. Use low-latency H.264 P5, constant
QP 17, a 60-frame GOP and lossless 48 kHz stereo. The comparison route
downloads the rendered picture into a reusable page-locked host
buffer and uploads it into the same OpenCV encoder target.

After one warmup pair, alternate delivery order for five timed pairs.
Elapsed time covers source opening through completed MP4 writing and
excludes source-audio extraction and independent inspection. Both routes
produced the same H.264 payload and original audio in every run.
Aggregate CPU utilisation ranged from 12% to 14%.

| Delivery | Median elapsed | Median throughput |
|---|---:|---:|
| Device buffers | 15.513 s | 7.74 fps |
| Host round trip | 16.087 s | 7.46 fps |

The paired median improvement was 3.70%, with a range of 2.99–4.89%.
A separate ten-picture Nsight Systems trace measured ten 24,883,200-byte
downloads and uploads in the host route. The device route had zero
full-picture transfers. Its largest observed host transfer was 408,960
bytes. These measurements cover the native export test at its selected
quality settings. Consumer export and render timings have separate
qualification checks.

#### 4K render and encode stage timings

Time three repeats of the same direct 120-picture shot at pixel revision
16. The median wall time inside the shot renderer was 14.58 s out of
15.31 s from opening the source through MP4 completion. The individual
runs had median NVENC utilisation of 15–17% and median GPU utilisation
of 87–89%, sampled with `nvidia-smi`. Aggregate host CPU use was 15%.

Repeat five paired runs on the first 35 pictures of the control shot
with the same encoder configuration and yaw sweep fitted to the shorter shot.
On one side render each picture as the muxer requests
it. On the other side render the same pictures into `GpuMat` buffers
before feeding the writer. Compare MP4 packet timing, H.264 payload and
decoded stereo PCM in every pair. The payloads matched exactly. With
prepared pictures, the OpenCV encoder path took a median 0.514 s, or
68.0 fps (67.6–68.3 fps), including its input preparation, packet
callback and final flush. This interval excludes rendering and muxing.
NVENC reached 100% in the prepared runs. Aggregate host CPU use ranged
from 13% to 23% across the pairs. The encoder has spare capacity during
the measured full export.

Use the installed shot timer on the same 120-picture sweep with a
BGR8 host target and no encoder. In three passes the median exposure
rendering time was 13.72 s out of 15.15 s. Decoding took 0.93 s and
seam sampling and solving took 0.38 s combined. The exposure time
includes device output transfer to the host in this diagnostic. The
shot's GPU substage counters cover single-view exposure only.
Aggregate host CPU use ranged from 12% to 14% in these passes.

A ten-picture Nsight Systems trace on the direct route attributed
99.8% of recorded CUDA kernel time to `expose_cells`. The ten launches
combine lens projection and sampling, accumulation in linear light and
the output conversion. This share describes CUDA kernels in the short
trace. Use the untraced 120-picture runs for sustained throughput.

#### Exact X4 grid reuse and 4K delivery

On Windows with the same RTX A1000 Laptop GPU, Nsight Compute measured
84.7% SM throughput, 0.85% DRAM throughput and 24.9% achieved occupancy
in the old two-sample 4K exposure kernel. Each 8 × 8 tile used just four
threads for the expensive rolling-shutter corner calculation. Sharing
corners across two horizontal cells reduced exposure time from about
115 to 64 ms. Four horizontal cells took about 67 ms. A separate dense
vertex launch for each shutter sample lets all lanes project adjacent
corners. A second launch samples the original lenses and accumulates
in shutter order. Overlapping strips bound corner storage to 16 MiB per
workspace. The CPU reuses the previous cell's right edge and advances
single-lens attributes by one rounded addition per column. Planar
8-bit input codes use precomputed exact limited-range levels.

Compare to the pre-change pixel revision 16 build with the same tagged
bare X4 original and six OpenMP threads. Alternate order over three pairs.
Skip opening and picture zero. Report medians of run means in ms per
picture. The complete draw includes decode, seam work and host output.
Hash the returned bytes outside the timed interval. All digests matched.

| Backend and host target | Pictures per run | Samples per picture | Exposure before → after | Complete draw before → after |
|---|---:|---:|---:|---:|
| CPU 1080p BGR16 | 12 | 1 | 58.84 → 31.11 | 65.31 → 52.47 |
| CUDA 1080p BGR16 | 16 | 1 | 11.51 → 5.33 | 22.71 → 16.27 |
| CPU 4K BGR8 | 8 | 2 | 417.54 → 198.93 | 424.04 → 205.16 |
| CUDA 4K BGR8 | 16 | 2 | 114.57 → 16.52 | 125.61 → 27.25 |

Aggregate CPU load ranged from 24–33% for CPU runs and 10–21% for CUDA.
Use these short runs for attribution. For sustained delivery repeat the
120-picture 4K direct GPU export above in three alternating pairs.
Median wall time from process start through MP4 completion fell from
15.249 to 3.672 s (7.87 to 32.68 fps, 4.15×), including the encoder and
muxer. Audio preparation and verification ran outside this interval.
The three new runs reached 31.34–33.99 fps with 13–18% aggregate CPU
use across both versions. All six files had identical compressed H.264
payloads, expected packet times and exact decoded stereo PCM. This is
a comparison to the previous Sisu360 implementation on one shot.
Consumer timeline delivery and other input formats need separate tests.

On the separate Windows 120-picture UHD diagnostic, both CPU and CUDA
matched the pinned reference for all 995,328,000 pixels at each depth
(RGB48 and BGR8), 238 shutter samples, 120 X4 clock and seam checks,
source digests and three reverse-order rerenders. WSL2 Linux repeated
the frame 94 rounding regression on both backends and both depths.
The synthetic checks exercise full- and limited-range planar input,
partial edge cells and a 64-sample exposure crossing a grid strip.

#### CPU scheduling across shutter samples

On the same Windows X4 control, compare static, dynamic and guided
OpenMP schedules across eight-row bands. Skip the first frame and time
ten consecutive 4K BGR8 images at two samples per exposure and twelve
1080p BGR16 images at one sample each. Rotate case order over three
runs. Each cell below is the median of run means in ms per image.
Every output digest matched across the three builds and thread counts.
Aggregate CPU load ranged from 30% to 75%.

| Threads | 4K static | 4K dynamic | 4K guided | 1080p static | 1080p dynamic | 1080p guided |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 190.29 | 183.32 | 183.84 | 54.02 | 54.61 | 55.80 |
| 14 | 133.23 | 118.97 | 121.86 | 61.51 | 66.87 | 65.19 |
| 28 | 116.92 | 99.05 | 107.51 | 75.66 | 75.74 | 76.01 |

Isolate the 4K computation by drawing a retained X4 frame ten times
per run. Check the digest after each draw against the corresponding
shot. Dynamic scheduling won all five alternating Windows pairs at
each thread count. The median run mean fell from 233.38 to 185.39 ms
at six threads and from 105.14 to 76.44 ms at 28 threads. Aggregate
CPU use ranged from 26% to 99%. On WSL2 Linux, three pairs with
three threads fell from 291.97 to 251.63 ms with 10–11% aggregate
guest CPU use. Every image matched. Use dynamic assignment for
multi-sample CPU exposures only. Keep the single-sample schedule and
leave the thread count under the application's control.

#### Multi-sample GPU stage accounting

The private `Shot._render_timed` diagnostic now sums every shutter view
across source groups. An 18-sample MAX test previously reported zero
views. It now checks the view count, workspace including the linear-light
accumulator, descriptor uploads and one final host download. CUDA events
are created only for profiling. The host clock measures allocation calls.
GPU stream intervals can include submission gaps and pageable staging.

On Windows, time three runs of the tagged 120-picture 4K control above
to host BGR8. Compare every run's output digest with ordinary rendering.
All matched. Each counted 238 views, 460,800 optics bytes, 881,696
descriptor bytes, 480 status bytes and 2,985,984 bytes of host image
delivery. Peak exposure workspace was 37,408,212 bytes, excluding
decoder surfaces and caller buffers. Aggregate CPU load was 11–15%.

| Median over three runs | Time for 120 pictures |
|---|---:|
| Decode | 0.951 s |
| Seam gathering and solving | 0.397 s |
| Exposure wall time | 2.159 s |
| GPU kernels within exposure | 1.338 s |
| Host image delivery within exposure | 0.572 s |
| Allocation calls within exposure | 0.017 s |

These intervals overlap the exposure wall time. The direct NVENC route
does not download host pictures. Decode and projection are now both
large enough to justify measuring overlap. Allocation calls alone
accounted for under 1% of measured exposure time.

#### One-picture shot prefetch

On Windows, first overlap `Source.next()` on one worker with
`Frame.render_exposure()` on the calling thread. Use the same selected
instants, X4 cut point and 4K shutter views as the tagged export.
Check every returned BGR8 image against ordinary shot rendering.
In three alternating pairs after a repeat under quieter conditions,
the CUDA median interval over 59 transitions fell from 29.76 to
21.01 ms. Both paths decoded 140 track pictures and applied 60 seam
updates. CPU results over 11 transitions were mixed (242.24 ms serial,
252.75 ms overlapped in the repeat). Aggregate CPU load was 13–28%
in the CUDA runs and 31–38% in the CPU runs. Keep prefetch optional.

Next use the installed C++ library with two otherwise identical
consumers. Set `ShotOptions::prefetch` on one. Repeat five alternating
pairs of the 120-picture direct 4K GPU export through OpenCV NVENC
with the same muxer, settings and audio as above. The median time
through MP4 completion was 3.591 s serial and 2.883 s with prefetch.
Throughput rose from 33.42 fps (32.68–35.03) to 41.62 fps (40.25–43.45),
about 24.5%. Median wall time inside the renderer fell from 2.599 s
to 1.937 s. All ten H.264 payloads matched exactly. Packet time and
decoded stereo audio checks passed. Aggregate CPU load ranged from
14% to 22%. This measures the test consumer on one Windows system.
Compare the consumer's full timeline and other hardware separately.
Overlapped decode times can coincide with exposure times, so use wall
time for throughput.

On Windows, all 40 cached X4 and MAX shot comparisons passed with
`--prefetch`. The two independent 120-picture UHD checksum passes
on CPU and CUDA matched the same fork output at both depths, including
three backward requests each. WSL2 Linux repeated the complete UHD
checksum sweep on CPU and CUDA using the same private per-picture
expectations and passed both depths and all replay requests.
Windows and WSL2 Linux synthetic tests
cover repeated access, seeks with an unused prefetched picture, a
clipped range, recovery around a damaged next packet and CUDA OpenCV
targets with pitched storage across multiple shutter groups.

#### Prefetch across edits and early stops

On Windows, run three cycles with one open CUDA shot at a time. Start
with tagged 30000/1001 bare X4, then 30000/1001 MAX, then untagged 24 fps
bare X4. Use the original and its native clock for each. Set 120 output
pictures, 1920 × 1080 host BGR8, World, stereographic, pitch −5°, FOV
110° and 180° shutter. Interpolate source index 23 to 143 and yaw 68°
to 100° linearly over output positions 0 to 120.

In cycles one and three render 0 through 119, then 119, 60, 60 and 0.
In cycle two stop after index 16 and drop the shot with its unused
prefetch. Reopen for each edit. Compare the digest of all 795 images
in order in independent processes with prefetch off and on. They matched.
Peak process working sets were 721,383,424 and 724,742,144 bytes,
respectively, with aggregate CPU usage of 18–22%. After releasing the
last shot the working sets were 243,060,736 and 243,544,064 bytes.

Repeat each process under Nsight Systems with CUDA memory tracking
and export to SQLite. Use `python tests/check_transfers.py --memory TRACE.sqlite`
on each complete local trace. Both contained 795 output copies of
6,220,800 bytes. All traced CUDA device and array allocations balanced,
with an identical peak of 503,250,052 bytes. This excludes untracked
driver and decoder memory. The test stops between requests. It does
not cover interruption within a call, the consumer writer, or muxing
across different clocks.

## GPU shot output and original audio export proof

`render_shot_cuda` exposes the existing CUDA shot renderer through the
installed Python package. Windows passed 23 CUDA, CUDA OpenCV and NVENC
tests. WSL2 Linux passed 18 CUDA and CUDA OpenCV tests with one optional
skip. The reusable-target checks reproduce the host shot's BGR8 and
BGR16 pixels across several source pictures per shutter. They check
out-of-order rendering and sentinel pixels outside a pitched ROI.
The installed Windows CPU wheel passed 12 tests with four GPU skips.
The installed C++ consumer also passed with and without OpenCV on
Windows and WSL2 Linux. Each platform passed all nine synthetic CTests.

On Windows, time seven alternating pairs of 100 renders of the same
retained X4 picture at 3840 × 2160. Reuse an allocated target on both
routes and check identical BGR8 output outside the timed interval.
The medians were 30.02 ms to a NumPy buffer and 28.41 ms to a GpuMat,
a paired median of 1.06×. Aggregate CPU usage was 19% and GPU use
peaked at 99%. This compares only retained-picture drawing and delivery.
A separate eight-draw Nsight Systems trace after preroll found eight
24,883,200-byte image downloads on the host route and zero on the
device route. Both routes recorded one 3,840-byte upload and one
four-byte coverage result per draw.

A separate Windows proof rendered ten 1920 × 1080 pictures at 30000/1001
fps from one approved bare X4 original, with a 180° virtual shutter and
moving camera keys. Sisu360 wrote GPU targets directly for OpenCV
NVENC. The FFmpeg test tool assigned exact H.264 packet times, signaled
BT.709 and muxed 16,016 decoded 48 kHz audio samples per channel from
the selected stereo interval. The output retained all packets at the
specified times and preserved the original decoded samples through
ALAC. Its mean absolute BGR error against the uncompressed output was
2.22 codes. An application-owned writer and equivalent full-cut
comparison remain open.

### Synthetic I-Log rendering

Use the [pinned fork's color controls](../tests/reference/reframe360-9695556.md#regenerate-the-synthetic-golden-vectors)
with the unmodified `grade.blood` implementation. The host test hashes
the three output float bit patterns in RGB order over 274,625 cube
nodes and 5,135 ramp samples. The other three checksums cover a single
37 × 19 RGB48 view, a shutter averaging two different lens directions,
and those views accumulated at double size before integer downsampling.
This distinguishes a per-sample grade from grading the finished picture.
The host checks and all three image checks matched on MSVC and GCC.
NVCC reproduced the same image checksums on Windows and WSL2 Linux.
The CPU controls also passed with clang-cl and Linux Clang.

The default grade is off. A graded camera source shares one 65³ table
with its retained frames. The immutable CPU table is built lazily.
CUDA uploads 4,394,000 bytes once for a graded source in its decoder
context. A retained frame can still render after closing the source.
See [the Python regressions](../tests/test_grade.py) for exact 8- and
16-bit CPU/CUDA output, unmodified seam values, output tags, Rec.709
pass-through, conflicting primaries and unavailable curves.

The 10-bit FFV1 tests repeat the [matrix controls](#synthetic-input-matrix-check-for-i-log)
with a synthetic trailer before and after enabling the grade. Check the
encoded stream tags as well as the decoded P010 codes. Omitting the
frame-level `setparams` filter lost color tags during fixture creation
and changed the two non-neutral results. The expected codes were kept.
This covers software normalization. No original X5 or X6 I-Log take
has been qualified. These tests establish neither camera support nor
how a display should be calibrated.

### RGB48 and x264 repeatability on the long X4 export

The [moving 4K matrix](../tests/reference/reframe360-9695556.md#moving-4k-export-matrix)
uses 1,350 output images and 2,698 ordered shutter samples. On Windows,
the first software-only Sisu360 export differed from upstream after
H.264 decoding in 1,173 pictures, first at zero-based index 109.
The software-decode plus CUDA run differed from the CPU run in 1,194.
This failed the strict decoded-image check.

Repeat outside the speed measurement with the [framehash diagnostics](../tests/reference/reframe360-9695556.md#rgb48-before-compression).
The SHA-256 of every RGB48LE picture **before encoding** agreed between
upstream `2c32239` and fork `9695556`. Sisu360 CPU, software decode with
CUDA, NVDEC with CUDA and NVDEC with CUDA prefetch each matched the
upstream checksums for all 11,197,440,000 pixels. These comparisons
use real footage. The cached reference for one full turn stores 91,800
bytes of checksums, excluding the directory entry. The 8-bit OpenCV
writer has separate controls.

Run `python examples/check_x264_repeatability.py --work build` with
FFmpeg 9.1 and libx264. Encode the same 210 synthetic 960 × 540 YUV420
pictures three times per setting. The input is generated once, with
fixed noise and no camera or renderer. Compare all three pairs of
software-decoded streams. With automatic threading and the reference
VBV limits, 197, 197 and 193 pictures differed. A previous run gave
197 in all three pairs. With one encoder thread and the same limits,
all three pairs were exact. With automatic threading and no VBV limits,
all three pairs were also exact. The [x264 developers describe this interaction](https://mailman.videolan.org/pipermail/x264-devel/2015-April/011036.html).
Thread scheduling can affect the encoder's rate control. These counts
are observations on this machine, never a tolerance for different
pixels. Keep the requested settings for timing and report any encoder
difference separately. Do not waive a raw RGB discrepancy.

### Decode, transfers and encoding on the moving 4K matrix

Use [the stage and writer controls](../tests/reference/reframe360-9695556.md#separate-render-and-writer-diagnostics)
on the same Windows X4 original. Stage measurements use the installed
pre-grade build at `6b1a32b` and 18 OpenMP workers. Each pass renders
120 pictures to NumPy and discards the first 12 from timing statistics.
All passes performed two stream probes, two seeks, 260 decoded lens
pictures including preroll and 120 seam updates. Each cell below is the
median of three per-run means in milliseconds per output picture. The
last column uses the median of the three 95th percentiles.

| Decode and draw to host | Decode | Upload | Seam read | Seam solve | Exposure | GPU kernels | GPU readback | Wall | Wall p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Software and CPU, BGR8 | 0.77 | — | 3.05 | 3.44 | 109.56 | — | — | 116.94 | 122.47 |
| Software and CUDA, BGR8 | 30.04 | 5.05 | 1.12 | 2.45 | 20.30 | 12.74 | 5.45 | 58.59 | 83.66 |
| NVDEC and CUDA, BGR8 | 6.88 | — | 1.25 | 2.05 | 17.31 | 10.16 | 4.94 | 27.58 | 31.30 |
| NVDEC and CUDA with prefetch, BGR8 | 17.98 | — | 1.40 | 2.00 | 18.20 | 10.53 | 5.01 | 21.68 | 23.65 |
| NVDEC and CUDA, BGR16 | 6.92 | — | 1.28 | 2.24 | 23.64 | 10.14 | 10.37 | 34.15 | 40.08 |
| NVDEC and CUDA with prefetch, BGR16 | 24.18 | — | 1.67 | 2.24 | 24.79 | 10.37 | 10.71 | 28.51 | 32.73 |

Decode is time in the reader, including any wait for a ready picture.
FFmpeg can continue decoding while the CPU draws, so 0.77 ms cannot
represent the entire cost of decoding two lens tracks. Prefetch overlaps
the next reader call with the current exposure. Delivery to NumPy uses
ordinary host memory. Kernel and readback event intervals are both
inside exposure. Timing calls and allocation overhead are included.
The CPU-only draws used 83–87% system CPU, software plus CUDA 29–31%,
and NVDEC runs 16–28%. The slowest CPU pass averaged 144 ms. Use
alternating runs and retain exact pixels when testing a change.

On the 36-picture OpenCV control the **staged writer** took 0.745 s
(median of five, 48.3 pictures/s), including initialization and MP4
finalization. Median submission time was 486 ms and drain took 51 ms.
In a normal direct export with rendering interleaved, submission and
drain took 32 and 18 ms, respectively. All ten MP4 files were identical
at 18,356,104 bytes. The entire direct process took 1.452 s versus
1.929 s including staging. System CPU was 13–23%. Staging is a way to
measure writer cost. It prevents overlap and adds nearly 0.9 GB for this
short clip. The short writer-only rate is specific to these pictures
and startup costs. It does not establish a hardware throughput ceiling.

#### CUDA and video API trace

Use Nsight Systems 2026.6.1 on Windows with the exact native 36-picture
benchmark, once each for `device`, `roundtrip` and `prefetch`. Set
`SISU360_EXPORT` and `SISU360_ORIGINAL` as in the
[benchmark instructions](../tests/reference/reframe360-9695556.md#moving-4k-export-matrix).
Use a new private trace directory. Keep command lines, reports, media
and the exported databases local.

```powershell
$mode = "device"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvvideo --cuda-memory-usage=true -o "build/$mode" "$env:SISU360_EXPORT" --benchmark "$env:SISU360_ORIGINAL" "build/$mode.mp4" 36 "$mode"
nsys export -t sqlite -o "build/$mode.sqlite" "build/$mode.nsys-rep"
python tests/check_transfers.py "build/$mode.sqlite" --memory --export "$mode" --frames 36 --grid-uploads 36
```

The `6b1a32b` control measured the following. CUDA event durations and
synchronous host API durations have different time bases and can overlap.
The runs below are diagnostics, excluded from speed measurements.

| 36 outputs | Full BGR downloads / uploads | Sum of full BGR transfer durations | Peak tracked live device and array bytes | Time in 92 decoder map calls |
| --- | ---: | ---: | ---: | ---: |
| Host round trip | 36 / 36 | 138.08 ms | 791,277,012 | 547.61 ms |
| Device | 0 / 0 | 0 | 766,393,812 | 551.16 ms |
| Device with prefetch | 0 / 0 | 0 | 766,393,812 | 165.44 ms |

The full BGR image is 24,883,200 bytes. Downloading into a reusable
pinned buffer and uploading it again consumed 67.98 and 70.10 ms,
or 3.84 ms per frame combined. The tracked peak excludes unreported
driver and codec allocations. All routes recorded 92 NVDEC submissions
and mappings, 92 pairs of device-to-device 3840 × 3840 NV12 plane
copies, 36 seam measurements and 36 bitstream locks. The map times
include preroll and any wait for decoder surfaces. Each route spent
about 9 ms in the 39 NVENC submission calls, including drain calls.
That time cannot be interpreted as the hardware encoder duration.

On the direct route the two projection kernels took a combined
373.07 ms. The grid for selecting seam samples cost 272,640 bytes
per picture, with a 408,960-byte readback. The other downloads were
36 four-byte coverage checks. There were 73 `cudaMalloc` and 74
`cudaFree` calls, occupying 9.59 and 18.52 ms respectively. A
`cudaFree` can include a wait. Test reusing the grid and storage
without changing any of the overlap codes. Recheck both the trace and
unprofiled throughput before accepting an optimization.

### X5 inspection with stream discovery

Use the original sample linked from the [Bennetts X5 review](https://www.bennetts.co.uk/bikesocial/reviews/products/motorcycle-technology/insta360-x5-review-honest-unbiased-best).
Set `SISU360_X5_STANDARD_25` to the local original. Run
`python -m pytest -q tests/test_models.py -k x5_standard` with the
installed package. This is a local check. The manual CI uses generated
inputs only.

The trailer identifies a standard-color X5 with factory27 calibration.
FFprobe reports two HEVC 3840 × 3840 tracks of 611 pictures each at
25/1, full-range 8-bit 4:2:0 and BT.709 matrix, transfer and primaries.
The lightweight inspection returned zero bit depth and unknown stream
tags. On Windows and WSL2 the explicit `probe_streams=True` inspection
used two FFmpeg stream probes and recovered those color fields. The
camera identity, lack of verified capabilities and rejection of rendering
were preserved. No lens cover was assumed. No image, stabilization
or I-Log qualification follows from this file.

## Sustained 4K X4 export

See the [README timings](../README.md#x4-to-4k-export) and
[reproduction commands](../tests/reference/reframe360-9695556.md#moving-4k-export-matrix).
Use the same tagged, full-range bare X4 original, two HEVC 3840 × 3840
tracks, no proxy or audio. Start at source picture 30. A stereographic
110° horizontal view turns almost 360° from yaw 68°, pitch −5° over
1,350 outputs with world stabilization and a 180° shutter. The 30000/1001
clock gives exactly 45.045 s. A Sisu360 run selects 2,698 shutter samples
and updates the seam 1,350 times. It decodes 2,720 pictures across two
tracks including preroll.

Windows 11 x64, i7-13850HX, RTX A1000 Laptop 6 GB, driver 621.47,
MSVC 19.44 Release, CUDA 12.8 (sm_86), FFmpeg 9.1, OpenCV CUDA 5.1,
18 OpenMP threads. Use the fixed Sisu360 executable and package from
the `6b1a32b` benchmark, before the I-Log and scratch-storage changes.
Time the unmodified Blood 0.0.24 reference executables. Each reference
includes its own CLI verification. The native OpenCV times include
process startup. Python pipe timing starts at shot opening and ends
after FFmpeg exits. All independent timing, decoded picture and
pre-encoder comparisons are outside the measured interval.

One job at a time. Repeat in reverse and forward order, with aggregate
host load recorded on every path. Exclude one CPU export that overlapped
a local build and replace it with a separate run. Other activity,
including VM workloads, was not controlled. Total CPU usage includes
the codecs, renderer and background applications. Values are ranges
over three runs and median MP4 sizes in decimal MB.

| Route | Export fps | Total CPU | MB |
|---|---:|---:|---:|
| `upstream` | 5.04–5.19 | 69.0–73.3% | 422.1 |
| `cpu` | 6.05–6.28 | 99.0–99.2% | 422.2 |
| `upload` | 9.38–10.02 | 72.9–75.3% | 426.1 |
| `fork` | 9.45–9.78 | 76.3–77.2% | 570.1 |
| `pipe` | 18.51–22.60 | 23.0–28.8% | 570.1 |
| `roundtrip` | 31.17–33.05 | 16.7–19.2% | 958.3 |
| `device` | 38.31–39.17 | 15.9–19.9% | 958.3 |
| `prefetch` | 47.33–50.69 | 15.5–21.6% | 958.3 |

Compare with the same encoder and delivery settings. x264 uses fast,
CRF 18 and the reference VBV limits. FFmpeg NVENC uses P6 HQ VBR CQ 18.
OpenCV NVENC uses P5 low latency, QP 17 and a 60-frame GOP. These
three groups have different output sizes. Do not divide their frame
rates to estimate a renderer speedup.

At fixed P6 settings Sisu360 ran at 2.28× the fork's throughput.
The two P6 programs produced identical MP4 files, including repeated
exports. At fixed P5 settings direct output was 20% faster than the
pinned host round trip. One-picture prefetch added 23% over direct
output. Prefetch overlaps the next adjacent selected decode and seam
update with the current exposure and joins before returning. It adds
no interpolated or skipped pictures. All three P5 routes produced the
same MP4 bytes. Frame checks covered the entire decoded video,
including exact 30000/1001 timestamps. Full-file matches could reuse
a previously checked local decode outside the timer.

The strict decoded-frame comparison **failed** for x264. See the
[separate uncompressed comparison and repeated synthetic encodes](#rgb48-and-x264-repeatability-on-the-long-x4-export).
No raw difference was waived. Keep this failure visible when rerunning
the matrix with the original codec settings.

## Reusing CUDA seam storage

Repeat the [CUDA and video API trace](#cuda-and-video-api-trace)
on the `da3ee77` control and the same build with per-source storage.
Change `--grid-uploads 36` to `--grid-uploads 1` for the latter.
Each source owns its calibrated coordinates and mutable sample area.
Solved corrections belong to the selected picture. Test distinct
calibrations concurrently with `tests/test_reference_seam.py`, including
backward access and frames retained across a source close.

On all three 36-picture routes the 272,640-byte host-to-device grid
transfer count fell from 36 to one. The 408,960-byte device-to-host
sample count stayed at 36. There was no full image transfer on direct
or prefetch. The pinned control still had 36 in each direction.
All six MP4 files were identical. The direct trace went from 73 to
37 `cudaMalloc` calls and 74 to 38 `cudaFree` calls. One driver
allocation and release replaced the per-frame grid allocations. Peak
tracked device and array bytes increased by 681,600 per live reader,
from 766,393,828 to 767,075,428 on direct and prefetch, or 791,277,028
to 791,958,628 on the host round trip.

Outside the profiler, alternate fresh processes five times per route
on the first 240 outputs of the [same X4 turn](#sustained-4k-x4-export).
Rotate route order, measure whole-process time with host load and
compare complete MP4 bytes. All 30 exports matched. Report the two
median rates and the median of the five paired throughput changes.

| Route | Before fps | Reuse fps | Paired change | Total CPU range |
|---|---:|---:|---:|---:|
| Direct | 34.47 | 34.89 | +1.03% | 14.8–17.9% |
| Host round trip | 29.80 | 29.80 | 0.00% | 15.8–19.2% |
| Prefetch | 42.47 | 42.70 | −0.10% | 15.1–20.4% |

The rates overlap and the direction varied across pairs. Retain the
change for the bounded reduction in transfers and allocations. These
timings do not establish an end-to-end speedup.

## Native X6 I-Log samples

Use the [unprojected sample check](../tests/reference/ilog.md) with
[publicly shared X6 originals](https://www.reddit.com/r/djiosmo360/comments/1vo8xyw/original_insta360_x6_360_footage_insv_files/).
The optional variables below run the header assertions in
`tests/test_models.py`. No clip, lens image, timing origin or reference
sample is distributed. The lens cover was unconfirmed in every case.

| Variable | Trailer color | Rate | Pictures per track | Sites checked |
|---|---|---:|---:|---:|
| `SISU360_X6_ILOG_FIRST` | `I_Log` | 30000/1001 | 500 | 98,304 |
| `SISU360_X6_ILOG_SECOND` | `I_Log` | 30000/1001 | 961 | 98,304 |
| `SISU360_X6_ILOG_FAST` | `I_Log` | 50 | 2,433 | 98,304 |
| `SISU360_X6_STANDARD` | `standard` | 30000/1001 | 676 | Header control only |

All four had two 3840 × 3840 HEVC 4:2:0 tracks, 10-bit limited range,
BT.709 primaries, matrix and transfer tags, and factory27 calibration.
The stream tags alone could not distinguish the two curves. Inspection
used field 22, reported the recorded curve and kept the render capability
set empty. Opening each original for rendering failed as intended.

On each of the three I-Log clips, select positions on a 128 × 128 grid
on both tracks at pictures 0, 60 and 120. With FFmpeg 9.1 the sampled
luma and chroma codes from software decode and NVDEC agreed at all
294,912 sites. Range conversion agreed with the separately extracted
P010 values. For each of CPU and CUDA, all 884,736 RGB components
matched the fork's binary32 output bit for bit. Windows used MSVC
and CUDA 12.8 with a disposable Blood 0.0.24 build of fork `9695556`.
WSL2 Linux used GCC 14 and CUDA 13.1 on the same GPU. Linux decoded
the tracks independently and verified both input sets against the
private Windows controls before comparing with the saved fork output.

For a separate negative control, compare 96,000 deterministic synthetic
triples on MSVC, clang-cl and the Windows CUDA build. All matched.
Flipping one bit in the last reference component failed at site 95,999.

This tests the display transform on real codes. Projected pixels,
stitching, motion compensation and accuracy against a manufacturer
display LUT remain separate questions. X5 still needs a native I-Log
sample. Keep both camera renderers disabled.

## Native X5 and X6 sensor clocks

Run `python examples/check_insta_clock.py` with
`SISU360_TIMING_SAMPLE` set to a permitted original. Use the installed
Python package, NumPy and FFprobe 9.1. The diagnostic reads the packet
timeline of both lenses and the native timing records. It reports only
aggregate intervals. It requires the observed encoding and sensor units,
a constant video cadence, valid exposure lengths and IMU coverage of
each sensor readout under the zero-lag assumption. The shutter time
difference over every interval must stay within 1 ms plus 100 ppm of
the video clock. For two exposure records their absolute skew must also
stay within 1 ms. The diagnostic does not render.

Windows and WSL2 Linux gave the same results on the
[X5](#x5-inspection-with-stream-discovery) and
[X6](#native-x6-i-log-samples) originals. Each track had one packet at
every expected presentation time, including the final frame. The table
uses the larger maximum cadence error when there are two clocks.

| Original | Pictures | IMU samples | IMU intervals (µs) | Readout / delay (ms) | Max accumulated error (µs) | Max skew (µs) |
|---|---:|---:|---:|---:|---:|---:|
| X5 standard 25 | 611 | 24,816 | 918–1,000 | 21.244 / 1.6 | 32 | One record |
| X6 I-Log first | 500 | 17,722 | 1,001–1,002 | 14.56 / 1.1 | 12.667 | 22 |
| X6 I-Log second | 961 | 32,968 | 1,000–1,001 | 14.56 / 1.1 | 0.667 | 14 |
| X6 standard | 676 | 23,464 | 1,000–1,002 | 14.56 / 1.1 | 0.667 | 14 |
| X6 I-Log 50 | 2,433 | 49,501 | 1,000–1,002 | 15.36 / 1.1 | 51 | 50 |

The X5 had a single type-4 table with five entries before the first
picture and two after the last. The X6 had aligned type-4 and type-12
tables with one entry per picture. An X4 cross-check on Windows had
the same pre-roll and post-roll counts as the X5. Over 1,525 pictures
its clock drifted 33.215 ppm. Keep drift and interval jitter separate.

No result establishes absolute sensor latency, IMU axis mapping, lens
assignment or rolling-shutter direction. Verify these against visible
motion and a known lens profile before using any new sensor clock for
rendering.

## Encoded image quality on the 4K matrix

Compare the first outputs of the [45.045-second export](#sustained-4k-x4-export)
with the [quality diagnostic](../tests/reference/reframe360-9695556.md#quality-of-the-encoded-outputs).
Each of the 1,350 reference pictures was checked against the pinned
fork's RGB48 digest before conversion to limited-range BT.709 8-bit
4:2:0. Each MP4 passed the independent frame, color and rational clock
checks. Measure one file per distinct bitstream. Use decimal MB and
compute the average Mbit/s from the whole video-only file. Use the
mean per-picture squared error to compute PSNR. SSIM below is the
mean luma SSIM with the lowest score and its zero-based position.

| Path | MB | Mbit/s | Y PSNR (dB) | YUV PSNR (dB) | Y SSIM | Lowest | Index |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upstream x264 | 423.7 | 75.26 | 41.26 | 42.80 | 0.979742 | 0.963882 | 313 |
| Sisu360 CPU x264 | 421.7 | 74.89 | 41.21 | 42.75 | 0.979565 | 0.960846 | 691 |
| Sisu360 CUDA x264 | 425.0 | 75.49 | 41.30 | 42.84 | 0.979863 | 0.966326 | 311 |
| Fork and Sisu360 FFmpeg NVENC P6 | 570.1 | 101.25 | 44.05 | 45.45 | 0.985746 | 0.973683 | 290 |
| Sisu360 OpenCV NVENC P5, all three routes | 958.3 | 170.19 | 46.28 | 47.57 | 0.991168 | 0.988490 | 899 |

P5 had lower error here and produced a 68% larger file than P6.
The measurements include differences in precision, RGB conversion,
chroma subsampling and compression. They cannot isolate the effect
of the preset. The P6 files matched each other exactly, as did the
three P5 files. The [x264 repeatability failure](#rgb48-and-x264-repeatability-on-the-long-x4-export)
remains visible. Evaluate seams, motion and lens geometry independently
of these compression scores.

## Host waits and video API timing

For the single-process [CUDA and video API trace](#cuda-and-video-api-trace)
add `--timing` to `tests/check_transfers.py`. Use a trace of a complete
export with CUDA runtime, kernel and NVVideo records. Correlate each
host readback with its CUDA API interval, merge overlapping intervals
within each group and intersect them with both projection kernels.
The API intervals include waiting. GPU transfer durations come from
the separate copy records. Never add overlapping columns together.

These are totals in milliseconds on Windows for 36 moving UHD pictures
with the cached seam grid and bounded exposure scratch. The decoder
mapped 92 pictures across both lenses including preroll. Encoder submit
includes 39 calls and bitstream lock includes 36. Neither measures the
time the hardware engine spends on a picture.

| Route | Decoder map | Corners | Sampling | Host wait for status | Of which concurrent with kernels | Submit | Lock |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 301.56 | 129.34 | 255.72 | 386.18 | 384.62 | 8.38 | 0.42 |
| Host round trip | 290.00 | 124.35 | 249.35 | 376.79 | 373.23 | 8.66 | 0.47 |
| Prefetch | 91.35 | 130.19 | 258.99 | 421.89 | 388.83 | 8.57 | 0.48 |

The direct route's 36 four-byte coverage copies took **0.080 ms** on
the device. The host spent 386.18 ms inside those copy calls, almost
entirely concurrent with the kernels. Reducing the flag size would
leave this synchronization cost in place. The 36 overlap sample
transfers took 1.167 ms on the device and 36.69 ms inside host calls.
For comparison, 36 host round trips of 24,883,200 bytes in each
direction occupied 138.12 ms of device copy time. Neither direct route
had those copies. Prefetch reduced time in the decoder map API and
changed where the caller waited. The trace cannot attribute all the
difference to decode hardware.

### Video engine utilization

Install the optional `nvidia-ml-py` package alongside `psutil` in the
benchmark environment. With `--host-load`, `gpu0_decoder` and
`gpu0_encoder` report device-wide observations on NVML device zero.
Each includes the sample count, arithmetic mean, peak and range of
driver sampling periods in microseconds. See the [NVML device queries](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html).
The reader polls once per second and excludes the interval endpoints
from these two summaries. Unsupported readings or intervals without
an interior observation give `null`. Measured zero remains zero.
Activity from other processes can be present. A driver sample need
not cover the whole polling interval. The readings cannot measure
single-frame latency or identify which process used the engine.

## Bounded CUDA exposure storage

A `Shot` keeps one multi-sample CUDA workspace until it closes, grows
the allocation only when necessary and discards it on a failed draw.
The cap on retained scratch is 64 MiB per shot. A larger request
releases any retained allocation and uses temporary storage. The
light accumulator belongs to one output picture. A synchronous
stream wait completes before either the target or workspace is reused.
Neither decoded pictures nor caller buffers are stored in the workspace.

Repeat the [36-picture Nsight Systems check](#host-waits-and-video-api-timing)
with the cached seam grid on both sides. The 34 interior pictures
share one 12,525,028-byte allocation for two sets of corners, view
descriptors, optics and coverage status. Host delivery additionally
needs 24,883,200 bytes for UHD BGR8 or 49,766,400 bytes for BGR16.
The two single-view endpoints use their own projection path. Overlap
with that last single draw accounts for the higher tracked peak.

| Route | Runtime malloc / free before | After | Peak device bytes before | After |
|---|---:|---:|---:|---:|
| Direct or prefetch | 37 / 38 | 4 / 5 | 767,075,428 | 773,336,120 |
| Host round trip | 35 / 36 | 2 / 3 | 791,958,628 | 823,102,520 |

All routes kept five driver allocation calls, one overlap grid
upload and 36 sample readbacks. Neither direct route transferred a
full output image through host memory. All MP4 bytes matched.
`cuda_exposure_allocations` in the private shot diagnostic counts
only allocations of this scratch. Check larger temporary workspaces,
backward seeks, grouped exposure passes, pitched targets, host
output and prefetch in `tests/test_shot.py` and
`tests/test_capture_gpu.py`. These passed with MSVC and GCC on the
same GPU under Windows and WSL2.

### Projection kernel profile

In the direct trace, median device times for the 34 two-sample
pictures were 3.721 ms for `project_corners` and 7.379 ms for
`sample_exposure`. The two single-sample endpoints took 1.849 and
1.777 ms for corners and 3.872 and 3.531 ms for sampling. Their
view directions also differ.

On this RTX A1000 Laptop, collect each kernel separately with Nsight
Compute 2026.4.1 on a 12-picture direct export. Skip the first two
matching launches and collect the next using `--launch-skip 2
--launch-count 1 --clock-control none --cache-control none`. Use the
Systems trace for timings because counter replay can affect duration.

| Kernel | Registers per thread | Theoretical / achieved occupancy | SM throughput | L1/TEX throughput |
|---|---:|---:|---:|---:|
| Project corners | 52 | 75.00 / 68.72% | 84.78% | 3.70% |
| Sample exposure | 107 | 33.33 / 32.29% | 49.76% | 70.14% |

The sampling grid ran 8,294,400 threads in blocks of 128. Register
availability limits occupancy. The L1 hit rate was 98.34% and
neither kernel reported local register spills. Test changes to tap
addressing with exact RGB comparisons before considering any
different interpolation arithmetic.

### Six paired 4K exports per route

Use the [45.045-second moving X4 export](#sustained-4k-x4-export)
with the cached seam grid and identical OpenCV NVENC settings. Compare
fresh processes with and without retained projection storage. Rotate
the route order each round and reverse the order within each pair
on the second pass. All 36 MP4 files were byte identical to the
earlier long OpenCV control. The change column uses the median
of the six within-pair changes. The rate columns are independent
medians. CPU ranges cover the whole machine, including the writer
subprocess and any concurrent work.

| Route | Before fps | Reuse fps | Paired change | Draw ms before → after | Total CPU |
|---|---:|---:|---:|---:|---:|
| Direct | 38.99 | 40.41 | +4.06% | 22.477 → 21.482 | 16.6–22.5% |
| Host round trip | 32.33 | 35.04 | +8.44% | 25.072 → 23.233 | 16.7–21.9% |
| Prefetch | 47.29 | 47.94 | +1.42% | 17.735 → 17.364 | 17.9–22.9% |

One control on the round trip took 11.42 s outside the instrumented
draw, upload, writer submission and drain intervals, compared with
about 3–4 s on most runs. Keep it in the results. All six host pairs
improved. One direct and one prefetched pair were slower with reuse.
The allocation savings are consistent. The small prefetched
difference is close to the observed variation.

[Video engine utilization](#video-engine-utilization) was available
on the three reversed pairs. Each driver observation covered 100 ms.
The table reports medians of the per-process sample means, including
startup, with the highest individual reading on the new build.

| Route | NVDEC before → after | NVENC before → after | Decoder / encoder peak | Samples after |
|---|---:|---:|---:|---:|
| Direct | 22.7 → 24.5% | 76.4 → 79.5% | 32 / 96% | 96 |
| Host round trip | 19.2 → 20.4% | 60.5 → 65.9% | 27 / 82% | 114 |
| Prefetch | 29.6 → 30.8% | 96.2 → 98.7% | 39 / 100% | 83 |

Prefetch drove encoder activity to 97.5–99.1% across the three
runs with reuse. This makes the hardware encoder a likely constraint
on this route. Low decoder activity can coexist with high wall time
on the critical path while waiting for a particular input picture.

## Isolating the native 4K writer

Use the [moving X4 matrix](#sustained-4k-x4-export) environment with
the release build of `native_gpu_export` and NVML monitoring.

```text
python examples/profile_export.py --isolate --frames 1350 --repeat 3 --host-load
```

Each repetition starts three fresh processes, with order reversed
on alternate repetitions. All three construct the same 1,350-picture
shot. Wall time includes process startup and shutdown. Timing and
color checks and a full software decode of each distinct file take
place outside that interval.

- `draw` decodes and projects with one picture of lookahead to a
  reusable GPU target. No encoder or muxer is created. `draw_s`
  covers the entire sequence after opening the shot and target.
- `prefetch` delivers that sequence with the OpenCV P5 NVENC writer
  and native MP4 muxer. It is the only full export in this test.
- `replay` renders the first 30 pictures to separate GPU buffers,
  then cycles those buffers through the same writer. The 30 images
  contain 746,496,000 active BGR bytes. `prepared_writer_s` starts
  after staging, includes writer creation, conversion from BGR,
  encoding, drain and muxing, and ends before process teardown.
  Use this to estimate throughput with a full input queue. A repeated
  second has different motion and compression demands from the turn.

Check exact PTS, durations, color tags and all decoded YUV frames.
Require byte-identical repeats within each writer route and matching
decoded frames on their shared prefix. Use the separate `--writer`
test for one-to-one comparisons on all pictures up to 36 frames.

Three rounds on the same Windows machine with the bounded workspace
gave these medians. NVML sampled the whole native process, including
the staging step on replay. System load includes unrelated activity.
One replay overlapped other development work. Its post-staging rate
was 57.95 fps, between the other two observations.

| Control | Whole process fps | Inner loop fps | NVDEC | NVENC | System CPU range |
|---|---:|---:|---:|---:|---:|
| Prefetched sequence without writer | 64.65 | 65.80 | 40.9% | 0.0% | 17.5–19.2% |
| Prefetched full export | 48.38 | — | 31.2% | 99.4% | 16.4–21.3% |
| Replayed GPU pictures | 55.22 | 57.95 | 1.0% | 95.8% | 17.4–29.1% |

The full export sustained 48.18–48.40 fps. NVENC activity averaged
99.4–99.9% across its runs. The post-staging writer achieved
57.53–58.01 fps in isolation. The prefetched pipeline keeps the encoder
busy. Standalone writer throughput cannot predict the end-to-end rate
when projection and encoding share GPU resources. The direct and
replayed files both repeated exactly and their first 30 decoded
frames matched. All 1,350 RGB48 frames of each CUDA delivery mode
also matched the cached fork hashes in separate unencoded checks
with the bounded workspace installation.

## Complete native plane checks

Use the [sensor clock fixtures](#native-x5-and-x6-sensor-clocks)
one at a time. Set `SISU360_TIMING_SAMPLE` to the approved original,
`SISU360_GRADE_PROBE` to the compiled `grade_probe` executable and
`FFMPEG` and `FFPROBE` to the 9.1 programs. Run the following with
the installed package and the optional CUDA driver.

```text
python examples/check_insta_planes.py --cuda
```

Check the first, middle and last pictures of the first 121 per
track, or of the whole clip when shorter. Compare **every** Y, Cb
and Cr code in the six selected pictures. Canonicalize planar
software output and the NVDEC NV12 or P010 download to ten-bit
planar values before hashing in row order. Reject invalid padding
bits. Use the same `limited10` implementation as the renderer for
all 1,024 possible input levels, then compare the normalized planes
against a separate software decode with FFmpeg producing P010.
The standard-color control receives no I-Log grade.

| Camera | Inputs | Per-track pictures | Coding | Compared values per OS |
|---|---:|---|---|---:|
| X5, standard | 1 | 0, 60, 120 | HEVC 8-bit full | 132,710,400 |
| X6, standard | 1 | 0, 60, 120 | HEVC 10-bit limited | 132,710,400 |
| X6, I-Log | 3 | 0, 60, 120 | HEVC 10-bit limited | 398,131,200 |

Both comparisons passed for all 663,552,000 values on Windows and
again on WSL2. Synthetic tests detect a single changed bit in any
sample of a small planar or packed frame. The separate [floating-point
display transform test](#native-x6-i-log-samples) still uses a sampled
grid. These checks cover selected decoded planes and range conversion.
Optical calibration, physical synchronization, projected shots and
a real X5 I-Log recording remain open.

## NVDEC plane copies and video clocks

Run the [video trace](#cuda-and-video-api-trace) with `--timing` on
the same two 3840 × 3840 NV12 tracks. The checker counts each mapped
picture and each device-to-device copy of 14,745,600 and 7,372,800
bytes. It rejects a partial set of planes and reports other sizes
separately. This size test is specific to this input. The device
copy is internal to the GPU. It does not send the picture across
the host bus.

In 36 output pictures with pre-roll, the regular Windows build mapped
92 pictures and issued 184 such copies, totaling 2,034,892,800 bytes.
Nsight Systems measured 28.17 ms in the direct run and 27.98 ms with
prefetch, with no overlap between those copies and the measured
projection kernels. A private build using
[`AV_HWACCEL_FLAG_UNSAFE_OUTPUT`](improvement-candidates.md#direct-nvdec-surfaces)
only for device-resident X4 shots eliminated all 184 operations.
The tracked peak grew from 773,336,120 to 1,009,265,720 bytes on
both routes. The trace measures a subset of graphics allocations.

Two batches of five untraced pairs per route exported 300 pictures
per run. All 20 files within each batch matched byte for byte. Route
order alternated by round. Reversing the order of the two builds in
the second batch reduced the apparent sequential gain from 2.13% in
the first batch to 0.36% across both. System CPU ranged from 14.5%
to 27.6%. One sequential run reached that peak and lost 3.00%.
The paired gains compare rates within each pair before taking the median.

| NVDEC → CUDA → OpenCV P5 | Normal median fps | Direct surfaces median fps | Median paired gain | Paired range |
|---|---:|---:|---:|---:|
| Sequential | 36.78 | 37.41 | +0.36% | −3.00 to +4.70% |
| One picture ahead | 43.66 | 44.25 | +0.56% | −2.76 to +2.04% |

Median NVENC activity with prefetch was 100% and 99.4%. The small
and inconsistent gain there does not justify the finite surface pool
and additional memory. No runtime switch was added.

The optional NVML sampler now records SM and video clock readings in
MHz. Missing counters remain unknown. Like utilization, the clock
summary excludes start and stop samples. No clock or power policy
was changed.

A fresh three-round 1,350-picture run rotated the order of the
[writer controls](#isolating-the-native-4k-writer). The full export
matched the previous P5 file byte for byte. All replays also matched
each other. These are medians of the per-run means for the whole
process, including the first 30 pictures of staging for replay.

| Control | Whole process fps | SM MHz | Video MHz | NVDEC | NVENC | System CPU range |
|---|---:|---:|---:|---:|---:|---:|
| Draw only | 65.13 | 1,659 | 1,460 | 41.0% | 0.0% | 19.7–20.9% |
| Prefetched export | 48.26 | 1,624 | 1,432 | 30.4% | 99.5% | 16.3–21.1% |
| Replay | 54.76 | 1,882 | 1,658 | 1.1% | 95.8% | 18.6–19.8% |

After staging, the replay writer ran at 57.51 fps. The encoder was
busy almost continuously on the full turn, where the observed video
clock was about 14% lower than in the replay process. Both the video
clock and the image sequence changed between controls. These readings
support encoder saturation during delivery. They cannot isolate the
effects of clocks, input complexity or conversion work.

## One or two shutter samples in the same 4K move

Using the installed Windows release build with bounded exposure storage, vary
both shutter keys together on the [moving turn](#sustained-4k-x4-export).
Each case renders 120 pictures to BGR8 NumPy arrays. Exclude the first
ten from timing. At 0° each picture needs one view. At 180° the 118
interior pictures each need two. The same 260 decoded lens pictures,
two seeks and 120 seam updates serve either request. No encoder runs.

```sh
python examples/profile_export.py --route cuda --route prefetch --frames 120 --warmup 10 --shutter 0 --repeat 4 --host-load
python examples/profile_export.py --route cuda --route prefetch --frames 120 --warmup 10 --shutter 180 --repeat 4 --host-load
```

| Shutter | NVDEC schedule | CUDA kernels ms | Output copy ms | Exposure ms | Call ms |
|---|---|---:|---:|---:|---:|
| 0° | Sequential | 5.30 | 4.71 | 11.46 | 21.40 |
| 0° | One ahead | 5.38 | 4.76 | 11.85 | 15.11 |
| 180° | Sequential | 10.73 | 5.58 | 16.49 | 26.89 |
| 180° | One ahead | 11.13 | 5.85 | 17.39 | 20.93 |

These are medians of four per-run means. System CPU varied from
16.0% to 30.4%. Kernel and copy times are parts of the exposure.
Concurrent decode and seam work can overlap it. Doubling the views
roughly doubled the kernel time, while the prefetched call took
38.5% longer. The 0° case still allocated a fresh projection buffer
for every picture in this build.

A separate three-pair test at 180° compared reuse of the seam grid
alone to reuse of both the grid and the multi-sample workspace. Each
case used 75 outputs with the first ten excluded. The median time in
the BGR8 call went from 29.12 to 25.78 ms sequentially and from 22.44
to 20.80 ms with prefetch. The corresponding BGR16 changes were
35.37 to 31.74 ms and 29.60 to 25.28 ms. System CPU was 15.0–26.5%.
These are host delivery times. For bitwise regression use the complete
[RGB48 check](../tests/reference/reframe360-9695556.md#rgb48-before-compression)
outside the stage timers.

## Reusing 4K verification

The Windows CUDA check compared the first 120 outputs of the fixed
1,350-picture turn to the fork's cached RGB48LE hashes. Three
rounds rotated the methods with prefetch enabled. This times drawing,
channel order and SHA-256 together. Export benchmarks exclude this work.

| Check | Median ms per picture | Range | System CPU range |
|---|---:|---:|---:|
| Serial | 102.35 | 94.72–108.32 | 17.8–21.0% |
| NumPy check during the next draw | 59.22 | 47.82–60.56 | 18.7–23.7% |
| OpenCV check during the next draw | 41.11 | 34.43–43.38 | 24.5–29.1% |

All three methods saw the same bytes. Independently of these timings,
the [RGB48 checker](../tests/reference/reframe360-9695556.md#rgb48-before-compression)
matched all 1,350 cached pictures with ordinary CUDA and NumPy and
again with CUDA prefetch and OpenCV. Both modes use a single comparison
worker and one reusable RGB array. At most one comparison is pending.

Two 90-frame isolation runs used the same private
[MP4 verification cache](../tests/reference/reframe360-9695556.md#verified-mp4-cache).
The two distinct files produced two 6,188-byte manifests, each with a
check value and 90 frame hashes. The second run reused both entries.
Synthetic tests change an active bit in the first, interior and final
raw pictures, mutate an MP4 byte, replace the tools and damage a
manifest. None can produce a false match in the tests.

## Reusing the host image for CUDA output

Three rotated Windows trials rendered the same 120-picture X4 turn to
host arrays with prefetch. Each route kept its own shot and excluded
the first 12 draws. A separate control compared six selected outputs
of each registered array with fresh renders. Registration and setup
are outside these per-picture timings.

| NumPy output | BGR8 mean ms | BGR8 p95 ms | BGR16 mean ms | BGR16 p95 ms |
|---|---:|---:|---:|---:|
| Fresh allocation | 20.31 | 21.69 | 24.41 | 27.04 |
| Reused contiguous array | 18.63 | 20.31 | 19.77 | 21.65 |
| CUDA page-locked array | 18.35 | 19.52 | 18.95 | 19.64 |

Values are medians of the three run means and percentiles. System CPU
varied from 14.0 to 23.9%. Reuse avoids a fresh output allocation.
The extra gain from locking pages was smaller. Callers with a synchronous
consumer can reuse normal storage with `shot.render_into(index, array)`.
They must finish reading a picture before the next write.

A separate 180-picture P6 experiment used the
[16-bit pipe](../tests/reference/reframe360-9695556.md#host-buffers-for-the-16-bit-pipe)
with prefetch. Three turns per method gave median rates of 22.48 fps
for fresh allocation, 26.63 for reuse and 28.85 for a pinned target.
The rates included opening, allocating, writing and draining. All nine
pipe movies were byte-identical. An experimental in-process PyAV 19.1
writer using FFmpeg 9.1 on the same pictures reached 27.53 fps for
ordinary reuse and 30.53 fps for pinned output. Its six MP4s matched
one another. All 15 runs matched in every decoded YUV picture, duration
and PTS. The two containers differed. System CPU ranged from 21.1 to
35.8%, with a slower last round on every route. Treat the close
differences as provisional. Retain the allocating benchmark as the
control for the original eight-route table.

## Reusing CUDA storage for single-view shots

Extend [bounded storage](#bounded-cuda-exposure-storage) to single-view
draws. A shot keeps one allocation for the largest draw within the
64 MiB limit. One view still travels by value. It needs no device
descriptor array. A MAX shot drawing one view directly into a device
target needs no projection scratch at all. Standalone frames do not
share a shot workspace.

On Windows, compare four alternating trials per build and mode on the
same moving 4K X4 original. Use 0° shutter throughout, 90 pictures,
discard the first ten and report the median of run means. The control
already reuses storage for multiple samples. The trials check selected
pictures, lens counts, seeks and seam updates.

| Host output | NVDEC schedule | Previous call ms | Reused call ms | Previous kernel ms | Reused kernel ms |
|---|---|---:|---:|---:|---:|
| BGR8 | Sequential | 21.48 | 20.01 | 5.32 | 5.32 |
| BGR8 | One ahead | 15.53 | 14.12 | 5.45 | 5.47 |
| BGR16 | Sequential | 28.11 | 24.86 | 5.38 | 5.41 |
| BGR16 | One ahead | 21.36 | 19.26 | 5.44 | 5.48 |

System CPU ranged from 14.7 to 27.6%. The kernels took about the
same time. No scratch allocations occurred after warmup. The one-view
workspaces used 31,143,892 bytes for BGR8 and 56,027,092 for BGR16.

Repeat the 36-picture 180° trace with its two single-view endpoints.
Both direct and prefetched GPU delivery went from four to three
`cudaMalloc` calls and five to four frees. One `cudaMallocPitch`
remained. Tracked peak device storage fell from 773,336,120 to
767,075,428 bytes. Both MP4 files matched their earlier controls.
There were no host transfers of a full output image. With the longer
1,350-picture sweep both CUDA schedules matched every cached fork
RGB48 checksum. The installed MAX tests cover both shutter settings
below and above the retention limit.

## X4 single-view RGB48 rounding

Pixel revision 16 was exact on the 1,350-picture 180° control on both
CUDA decoding routes. Setting both shutter keys to 0° on the same
camera path exposed differences from the pinned fork at pictures 563
and 1270, numbered from zero. The [bounded replay](../tests/reference/reframe360-9695556.md#rgb48-before-compression)
recovered both from the diagnostic fork and verified their original
RGB48 hashes before reporting errors.

| Output | Location of the differing cell vertex | CUDA differing pixels | CUDA differing channels | Peak error in 16-bit codes |
|---:|---|---:|---:|---:|
| 563 | Rear lens, vertical coordinate at (816, 672) | 8 | 13 | 1 |
| 1270 | Front lens, horizontal coordinate at (2632, 712) | 1 | 1 | 1 |

The first picture matched on the original MSVC CPU path. The second
also differed there. Rounding the resulting codes to BGR8 hid all the
differences. The same decoded picture digests, sensor rows and seam
bins on both sides ruled out a different seek or seam history. A local
trace recovered the first mismatch before filtering the image. One
projected float differed by 1/16384 of a sensor pixel and the other by
1/131072. The discrepancies survived a change from NVDEC to software
decoding followed by upload. Matching the camera ray alone made CPU
and CUDA agree on the wrong side of the first rounding boundary.

Pixel revision 17 follows the fork's quaternion order and performs the
rear lens's half turn last. It uses the reference trigonometry for
stereographic and fisheye rays and a compensated tangent for the focal
length. This is specific to reference views. The native projector keeps
its established arithmetic. The C++ checks compare 10,280 synthetic
rays, 4,100 focal lengths and eight lens mounting matrices to the fork.
The optional CUDA check repeats the same ray vectors on the device.
Before the change, MSVC missed 20 of the 40 ray sets and the focal
length checks for rectilinear and stereographic projections. The switch
in calibration order resolved both real examples after the ray change.

At pixel revision 17, all 1,350 RGB48 frame checksums matched the
pinned fork on each of four Windows paths at **both 0° and 180°**.
Use the [same long 4K move](#sustained-4k-x4-export), with CPU,
CUDA with NVDEC, CUDA with one-picture prefetch and CUDA with software
decoding followed by upload. This covered 10,800 frames across the
eight runs, including the two previously failing frames. The check
precedes compression. It covers these camera settings and this source.

The synthetic vectors also pass in an optimized clang-cl AVX2 build.
The first attempt there exposed two more places where fused
multiply-add could affect a check. Compile the reference orientation
test with the same contraction policy as the library and build the
quaternion matrix inside the reference translation unit. The ordinary
MSVC, GCC and Clang builds keep their portable CPU targets.

## I-Log display tables and the reference look

The Sisu360 option `color_grade="rec709"` reproduces the analytical
fit in [the pinned fork](https://github.com/rippe77/reframe360/blob/969555648c4b95d203faa097dd96c83dc4bc9333/src/grade.blood).
Use the [separate comparison](../tests/reference/ilog.md#compare-with-an-independent-display-table)
with the SDR tables in Insta360's [X5 archive](https://wassets.insta360.com/common/056218ae92504c73965e6f40eb394d79/Insta360%20X5%20LUT.zip)
and [X6 archive](https://wassets.insta360.com/common/8d7c0e7275dd49baa6a2295197f46744/X6_I-Log_LUTs.zip).
These controls are `X5_I-Log_To_Rec.709_V1.0.cube` and
`X6_I-Log_to_Rec709_BT1886_s65_v2.cube`. No manufacturer table is bundled
with the library. Results below measure the absolute difference in each
RGB component on a continuous 0–255 scale.

| Camera | Input | RGB sites | Mean | p95 | p99 | Peak | Channels over 32 |
|---|---|---:|---:|---:|---:|---:|---:|
| X5 | Unit cube nodes | 274,625 | 21.48 | 86.67 | 148.83 | 209.68 | 225,676 |
| X5 | Neutral nodes | 65 | 26.22 | 55.37 | 56.32 | 56.36 | 81 |
| X6 | Unit cube nodes | 274,625 | 65.18 | 230.59 | 242.82 | 248.09 | 333,249 |
| X6 | Neutral nodes | 65 | 0.98 | 2.12 | 2.21 | 2.21 | 0 |
| X6 | First 30000/1001 original | 98,304 | 3.12 | 10.58 | 16.79 | 58.41 | 51 |
| X6 | Second 30000/1001 original | 98,304 | 2.26 | 12.11 | 19.50 | 32.56 | 1 |
| X6 | 50 fps original | 98,304 | 1.76 | 7.93 | 12.29 | 165.75 | 108 |

The full grid includes combinations far from typical camera colors.
On the [three X6 originals](#native-x6-i-log-samples) 160 of 884,736
channels (0.018%) differed by more than 32. These are unprojected
samples from both lenses, including the edges. They do not measure
visibility in a final image. The X5 table also differs along the neutral
axis. There is no corresponding native X5 I-Log control yet.

Windows and WSL2 Linux gave the same statistics. For each cube, compare
all 274,625 nodes and 274,625 seed-42 uniform RGB triplets to FFmpeg 9.1
using float GBR and trilinear interpolation. The peak normalized difference
was below 2 × 10⁻⁹ for X5 and zero for X6. Replaying the Sisu360 table at
the native sample sites reproduced every saved fork bit before measuring
these separate display differences. Keep the fork as the compatibility
target. A [camera-specific display grade](improvement-candidates.md#manufacturer-display-tables)
would require a separate choice and validation.
