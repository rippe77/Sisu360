# Sisu360 worklist

The target is an installed, in-process camera library for SisuCutAI and
other consumers. SisuCutAI can adapt to Sisu360's Python API. The MAX-capable
reframe360 fork at `9695556` remains the reference for image quality and
timing. Require a clear speedup for each equivalent workflow proposed for
replacement. See the [execution plan](2026-12-31-sisu360.md), the
[January 1 review](../../review-2027-01-01.md) and the separate
[validation log](../../validation.md).

## Next milestones

1. [ ] **Python capture with in-memory BGR output.** Implement the
   [capture interface](2026-12-31-sisu360.md#task-4a--in-process-python-capture-and-cuda-opencv)
   over the installed C++20 engine. Expose one grab and several virtual
   views of the same PTS, plus buffer reuse on the host. First verify
   SisuCutAI's four analysis views, then interactive preview. Time the
   two workflows from request to usable images, separately from export.
   Qualify both platforms and the supported input configurations before
   routing them through the consumer's integration branch.
   - [x] Implement the host API and test the installed CPU wheel with
     MSVC and GCC, including video-only OpenCV export.
   - [x] Measure the [four-view X4 analysis request](../../validation.md#four-view-analysis-through-videocapture)
     on an original and its LRV with equivalent still settings.
   - [x] Measure the [moving preview](../../validation.md#moving-preview-delivered-to-opencv)
     from a matching X4 LRV and repeat under quieter load.
   - [x] Match the [multi-instant analysis batch](../../validation.md#selected-x4-still-batches)
     for a 30000/1001 fps X4 LRV with request-order still settling and
     reference sheet dimensions. Compare Windows and WSL2. Measure the
     12-instant, 48-view workflow against the pinned fork.
   - [x] Qualify [untagged 24 fps analysis](../../validation.md#untagged-x4-24-fps-color-normalization)
     with an approved X4 original and proxy on Windows and WSL2.
   - [x] Run the [opt-in SisuCutAI pilot](../../consumer.md#opt-in-x4-pilot-analysis)
     on Windows and WSL2 Linux CUDA with one bare X4 pair at each verified
     rate. Check stable batches and cached reruns. Verify rollback to
     legacy observations on Windows.
   - [x] Connect the [consumer's film review sheet](../../consumer.md#opt-in-x4-film-review-sheets)
     to the in-process shot renderer. Compare the selected views and
     verify normal preview and rollback.
   - [x] Measure [120-picture BGR8 previews](../../validation.md#sustained-120-picture-previews)
     from the two X4 proxy rates on Windows. Fix the
     [RGB48 discrepancy](../../improvement-candidates.md#rgb48-rounding-in-a-longer-x4-preview)
     at 24 fps and repeat strict two-depth timing at both rates.
   - [x] Measure [steady preview latency](../../validation.md#steady-preview-latency-after-grid-reuse)
     at both X4 LRV rates and two host sizes with Windows CPU and CUDA.
   - [x] Measure [original X4 and MAX preview](../../validation.md#steady-preview-latency-from-originals)
     on Windows CPU and CUDA. Separate first image time and steady
     delivery and count requests over the source frame interval.
   - [x] Reuse exact planar 8-bit code conversion for [MAX CPU projection](../../validation.md#cpu-projection-from-a-retained-max-picture)
     and the X4 overlap filter. Isolate the cost on a retained picture.
   - [x] Measure software decoding separately and [overlap both tracks](../../validation.md#concurrent-software-seeks-on-two-video-tracks)
     during CPU seeks. Retain the sequential read path between seeks.
   - [x] Verify [five sustained previews on WSL2](../../validation.md#preview-checksums-on-wsl2-linux)
     with CPU and CUDA using the same private Windows fork checksums.
   - [x] Test [preview checksum failure recovery](../../../tests/reference/reframe360-9695556.md#moving-preview-checks-across-local-mounts)
     with stored and regenerated traces. A 12-picture Windows X4 LRV
     control used 2,028 bytes for the manifest or 37,568,864 bytes
     including raw diagnostics. Changing only output 9's checksum in
     disposable copies failed both runs and preserved the original
     error after exact replays. Synthetic single-bit changes in BGR8
     and RGB48 also failed on Windows and WSL2.
   - [x] [Compare storage on WSL2](../../validation.md#wsl2-original-preview-and-file-location).
     Recheck CUDA on both X4 originals using guest-local storage and
     monitor both host and guest load.
   - [x] Time the [consumer's film review sheet](../../consumer.md#time-to-a-usable-x4-review-sheet)
     from request through thumbnail generation and sheet writing.
     Check cold and warm caches separately. At integration revision
     `32602a6` the CLI selects individual frames for a sheet and has no
     interactive display loop. Keep continuous delivery and any future
     display timing separate from sheet timing.
   - [x] Measure [lossless review cache reuse](../../consumer.md#repeated-x4-review-with-a-lossless-cache)
     on both X4 rates. Verify invalidation, damaged frames, storage
     failure and rollback. Keep the setting off by default on the
     integration branch.
   - [x] Exercise [selected and legacy shots together](../../consumer.md#mixed-x4-review-and-rollback)
     in a 12-second Windows review. Verify per-shot invalidation across
     revisions and rollback. Check labels and sync-event samples on
     synthetic inputs on both platforms.
   - [ ] Verify a wider set of existing projects and interactive delivery
     when a consumer display loop is available. Keep the two X4 rates
     and the confirmed lens profile as the limits of the current pilot.
2. [x] **Build and verify optional CUDA OpenCV.** Build OpenCV 5.1 with
   Python bindings and the CUDA modules on Windows and Linux in isolated
   development environments. Verify four views from one decoded X4 instant
   directly into reusable `GpuMat` targets. Compare exact BGR8 pixels to
   host delivery and trace the capture and OpenCV operation to verify zero
   full-image transfers to or from the host. Then expose `read_cuda()` as
   a convenience for callers who need an owning GPU image.
   - [x] Build the two [CUDA OpenCV environments](../../opencv-cuda.md) and
     verify reusable and owning GPU output on Windows and WSL2. Trace the
     [eight-instant X4 run](../../validation.md#cuda-opencv-capture) on
     Windows. Scalar flags and bounded seam samples remain visible.
   - [x] Run the fine-still box filter on CUDA and verify exact host and
     pitched device delivery. See the [transfer checks and timing](../../validation.md#cuda-fine-still-delivery).
3. [ ] **Qualify in-process export separately.** Verify video-only
   output with `cv2.VideoWriter` and test OpenCV `cudacodec` for
   GPU-resident NVENC input. Qualify full SisuCutAI export with exact shot
   timing, virtual shutter, color metadata, original audio and muxing. Use
   in-process FFmpeg when those controls require it. Compare the same full
   delivery workflow against the pinned fork. The [GPU YUV candidate](../../improvement-candidates.md#gpu-resident-yuv-output-for-video)
   describes the input layout experiment.
   - [x] Verify OpenCV NVENC with [video-only H.264](../../validation.md#opencv-nvenc-video-only)
     from Sisu360 GPU buffers on Windows and WSL2. Profile the Windows
     X4 LRV route through the encoder.
   - [x] [Verify fractional muxing](../../validation.md#fractional-rate-nvenc-muxing)
     with OpenCV-encoded BT.709 NV12, exact packet cadence and lossless
     synthetic audio on Windows and WSL2.
   - [x] Deliver exact shot exposures to reusable CUDA OpenCV targets from
     Python. Verify color depth, pitched storage, shutter order and
     out-of-order access on Windows and WSL2.
   - [x] Exercise native FFmpeg muxing with the OpenCV encoder callback
     and one exact X4 shot. Verify color, timing and original PCM.
   - [x] Check [cuts between audio samples](../../validation.md#fractional-rate-nvenc-muxing)
     with exact video packets at 30000/1001 fps. Verify both rounding
     directions and the 24 fps case in the standalone mux test.
   - [x] Stream encoded packets to the native test muxer one callback
     batch at a time. Verify packet cadence, decoded color and lossless
     audio on Windows and WSL2.
   - [x] Verify cumulative audio sample boundaries in the synthetic
     three-clip [mixed timeline](../../consumer.md#mixed-cut-and-audio)
     on Windows and WSL2.
   - [x] Compare the [120-picture 1080p and 4K outputs](../../validation.md#moving-1080p-and-4k-export)
     before and after NVENC on Windows. Resolve the 4K
     [RGB48 rounding difference](../../improvement-candidates.md#rgb48-rounding-in-a-4k-shutter-sweep)
     and repeat the full sweep at both bit depths.
   - [x] [Time and trace 4K delivery](../../validation.md#direct-gpu-4k-export-throughput)
     directly on the GPU and with a host image round trip at equal quality.
   - [x] [Separate 4K rendering and encoding times](../../validation.md#4k-render-and-encode-stage-timings)
     with staged GPU frames and equal encoded payloads.
   - [x] [Trace the 4K multi-sample exposure](../../validation.md#4k-render-and-encode-stage-timings)
     and identify its dominant CUDA kernel.
   - [x] [Profile the 4K exposure kernel](../../improvement-candidates.md#4k-multi-sample-exposure)
     and verify [exact CPU and CUDA reuse](../../validation.md#exact-x4-grid-reuse-and-4k-delivery)
     at 1080p and 4K. Repeat direct GPU delivery against the earlier build.
   - [x] [Compare OpenMP schedules](../../validation.md#cpu-scheduling-across-shutter-samples)
     and isolate computation on a retained frame. Assign bands dynamically
     for multi-sample CPU exposures. Preserve the order of samples.
   - [x] [Measure multi-sample GPU stages](../../validation.md#multi-sample-gpu-stage-accounting)
     separately from host delivery. Count each group and the final image.
   - [x] [Overlap one selected picture](../../validation.md#one-picture-shot-prefetch)
     with projection on request. Check exact frames, audio and packet times.
     Retain the [direct interpolation experiment](../../improvement-candidates.md#direct-horizontal-interpolation)
     for owner review. Keep all intermediate roundings in production.
   - [x] [Check CUDA prefetch across nine shot instances](../../validation.md#prefetch-across-edits-and-early-stops)
     with repeated edit points, early stops between requests and traced
     peak device allocations. Compare all 795 output images.
   - [x] Check [prefetch with a continuous NVENC writer](../../consumer.md#continuous-nvenc-writer-across-two-cuts)
     in a standalone consumer on Windows and WSL2. Verify cancellation
     between requests, encoder drain, packet identity and cumulative
     audio offsets around an X4 shot.
   - [x] Compare [4K shutter exports against the fork](../../validation.md#matched-4k-shutter-export-after-grid-reuse)
     on Windows at two turn speeds. Match FFmpeg NVENC settings,
     decoded YUV frames and timestamps. Separate the external probe
     from the producing processes in a second timing series.
   - [x] [Verify native-rate consumer cuts and original audio](../../consumer.md#consumer-camera-keys-and-original-audio)
     at 30000/1001 and 24/1 on both platforms. Match the fork at equal
     encoder settings and verify every sample of the consumer's mix.
   - [ ] Connect the application-owned writer. Use cumulative sample
     boundaries across edits, exercise cancellation during a frame and
     check full project export and rollback in an isolated workspace.

## What closes C6 for the first reference rendering preset

- Keep a fixed local corpus of approved Rec.709 bare X4 originals and their
  LRVs at 24/1 and 30000/1001 fps, plus original MAX. Use fixture variables
  and preserve the original files. Use the same takes across Windows and
  Linux for each CPU or CUDA comparison.
- Run the [shot matrix](../../../tests/reference/reframe360-9695556.md#repeat-the-shot-parity-matrix)
  for World and Camera Heading in stereographic and rectilinear projection.
  Add the four analysis views, fine stills, clipped preview and
  original-only shot controls for the same selected sources. Record coverage
  by input and backend. Keep the existing extended-motion, projection and
  size controls as separate regressions.
- Require the same source pictures, PTS, shutter order and exact RGB48 and
  BGR8 pixels on the pinned comparison controls. Lock discrete decisions
  in CI with synthetic data from the fork. Set tolerances for continuous
  intermediates using measured compiler variation and keep the discrete
  controls exact. The [support table](../../support.md) records unqualified
  modes and input restrictions.
- The [reference matrix](../../validation.md#repeatable-shot-parity-matrix)
  matched all 40 cases each on Windows and WSL2 across CPU and CUDA
  for the approved X4 pairs and MAX original. The
  [pixel revision 15 repeat](../../validation.md#sustained-120-picture-previews)
  confirmed the full matrix and the longer 24 fps preview. Finish
  sustained consumer use and full-cut delivery separately. Keep further
  stabilization experiments in the candidate list. Validate
  I-Log as a separate reference rendering configuration.
- Use the [private checksum cache](../../../tests/reference/reframe360-9695556.md#fast-local-regression-runs)
  for development iterations. Repeat full diagnostics without the cache
  for qualification, including decoded inputs and motion intermediates.
  Windows ran all 40 cases twice after grid reuse. The first run created
  20 reference entries shared across CPU and CUDA. The second matched
  all 40 cases without launching the reference. Manifests used 22,646
  bytes and the complete cache with retained traces used 30,527,260 bytes.
- [x] Repeat a [continuous 120-picture 4K check](../../../tests/reference/reframe360-9695556.md#long-4k-regression)
  with an opt-in 6 GiB RGB allowance. On Windows the fresh X4 CUDA
  comparison matched the pinned fork on all 120 clock and seam checks,
  238 shutter samples and 995,328,000 pixels at both depths. CPU and CUDA
  reused the 21,211-byte manifest with three backward checks and zero
  differing pixels. Including the optional trace took 5,974,462,298 bytes.
  The normal 512 MiB limit remains in place. The extension passed all 120
  Blood tests. Synthetic Windows and WSL2 tests cover low space, the
  upper bound and rejection of an incomplete diagnostic.

## Reference and performance backlog

1. [ ] **Protect the reference in synthetic CI.** Generate small golden
   vectors from the pinned fork with documented synthetic inputs and
   provenance. Cover IMU bias passes, heading and FPV, seam spot placement,
   ties and history, MAX face and cell boundaries, X4 lens reduction and
   shutter/source selection. Run without reference executables or camera
   recordings in CTest on the existing manual toolchain matrix. Verify
   contraction controls on reference code with clang-cl and NVCC. Add
   threshold sweeps before replacing platform math functions or changing
   floating-point compiler flags.
   - [x] Run fork-generated [orientation and seam vectors](../../../tests/reference/reframe360-9695556.md#regenerate-the-synthetic-golden-vectors)
     in CTest. Compare 180 orientation rows and 240 seam bins, keeping
     every discrete seam choice exact. The seam strips isolate matching
     and history from camera geometry.
   - [x] Compare exact MAX faces and float coordinates against 96
     fork-generated rays at face ties, corners and interiors.
   - [x] Check exact double-precision gyro integration for a synthetic
     two-sample rotation that exposed platform trig rounding on Windows.
   - [x] Run [fork-generated shutter and lens size controls](../../../tests/reference/reframe360-9695556.md#regenerate-the-synthetic-golden-vectors)
     in the existing reference plan CTest. Compare 544 ordered source
     choices across 40 output pictures and 36 lens size decisions. The
     [half-frame start experiment](../../improvement-candidates.md#source-selection-at-a-full-shutter)
     reproduced the reference's mix of single and paired source frames
     without a backward step in the three 360° shutter controls.
   - [x] Check [synthetic seam placement and projection cells](../../../tests/reference/reframe360-9695556.md#regenerate-the-synthetic-golden-vectors).
     Compare the sampled addresses in 120 strips covering 34,080 lens
     pairs and all 38 RGB48 rows of two partial-cell images. CPU and
     CUDA use the same expected checksums. The optional GPU tests
     exercise fresh and preinitialized contexts on Windows and WSL2.
   - [x] Reproduce the [clang-cl AVX2 contraction failures](../../validation.md#synthetic-projection-and-shutter-rounding)
     in both projection and source selection. Apply the Clang rounding
     rule to the same four files for the MSVC-style compiler driver.
     Verify the portable and AVX2 controls and the NVCC reference flag.
   - [x] Add [MAX cell boundary controls](../../../tests/reference/grid_golden.blood)
     at all 12 edges and four horizontal face centres. Exercise partial
     cells and the small-view path with 32 fork-generated checksums.
   - [x] [Verify projection geometry before float rounding](../../validation.md#x4-single-view-rgb48-rounding)
     against the fork with 10,280 rays, 4,100 focal lengths and eight
     mounting matrices. Repeat the ray checks on the GPU.
   - [ ] Repeat the local matrix in the manual CI workflow. The new
     tests run in the exposure, orientation and reference plan executables,
     with device checks in the optional GPU contract.
2. [x] **Reuse decoder progress.** Preserve the repeated-picture hold and
   adjacent-frame read already used by Shot. Reuse an exact held pair for
   repeated `seek_pts` requests and advance across bounded forward skips
   in Source and Shot when that costs less than seeking. Decode intervening
   dependent pictures once and update the seam only for the pictures the
   request observes. Keep backwards seeks, VFR floor selection, gaps and
   two-track error handling correct. Assert seek, decode and seam-update
   counts for the same PTS, the following PTS and a 2× shot inside a GOP.
   Report preroll separately from selected frames. Retain the existing
   correctness regressions for backwards seeks.
   - [x] Reuse an exact held Source picture pair and read Shot advances of
     up to four source pictures without reseeking. The MAX two-track GOP
     test checks seek and decode counts, identical pictures and backward
     recovery. The X4 seam test checks an exact repeat and next picture
     with no redundant decode or seam work.
   - [x] Reuse bounded Source advances at exact instants on the validated
     MAX clock. Retain regular seeks for fractional instants and other
     Source timelines. Check that seeking can recover at a clean keyframe
     beyond a damaged picture.
   - [x] Reuse short exact advances in X4 selected still batches.
     Measure dense and sparse intervals and check the same fork stills.
   - [x] Measure [forward Source access](../../validation.md#forward-seeks-with-timeline-seam-history)
     on an X4 original and a synthetic VFR input. Continue from the
     current decoder position only when it matches the selected seam
     checkpoint. Verify floor selection, resets and buffered pictures.
3. [ ] **Separate measured costs on the exact presets.** Measure direct
   analysis views and interactive preview first. Extend the diagnostic
   [preview timing](../../validation.md#first-matched-timing-of-the-reference-preview-path)
   to fine stills and longer encoded preview and original-only export.
   Count probes, seeks, decoded pictures, seam work, CUDA allocations,
   transfers and waits. The current 1× preview already reads consecutive
   frames. Measure the effect of decoder reuse on retimed forward reading
   separately. Use the same input, render settings and delivery settings
   for matched timing. Monitor load and repeat under comparable load.
   Use the measured costs to prioritize persistent CUDA scratch storage
   and seam data, recording metadata reuse, or per-view scheduling.
   Include [GPU-resident YUV delivery](../../improvement-candidates.md#gpu-resident-yuv-output-for-video)
   when measuring the render-to-encoder path.
   - [x] Repeat the [preview timing at 2×](../../validation.md#matched-2-h264-preview-timing).
     Confirm output parity and count preroll and seam updates. Measure
     draw and RGB packing separately before optimizing delivery.
   - [x] Compare an [original-only 2160p retime](../../validation.md#matched-2-2160p-export-timing)
     with exact H.264 output against both software and NVDEC reference
     decoding. Use the NVDEC reference for the 2160p performance gate.
     Profile projection and RGB packing separately before selecting
     an optimization at this size.
   - [x] Feed packed BGR16 directly to FFmpeg and compare exact
     [device and host output](../../validation.md#host-and-device-output-for-the-same-2160p-shot)
     through the installed C++ library.
   - [x] [Split draw time](../../validation.md#timed-stages-within-a-reference-draw)
     into decode, X4 reduction, seam estimation and exposure. Exposure
     accounted for about 90% of the 2160p CUDA draw.
   - [x] [Separate CUDA kernel and delivery time](../../validation.md#cuda-kernel-and-delivery-within-an-exposure).
     The kernel accounted for about 95% of 2160p exposure time.
   - [x] [Share adjacent X4 CUDA corners](../../validation.md#shared-corners-in-single-sample-x4-projection)
     in single-sample projection. Exact results hold and kernel time
     improved by 1.3% at 2160p and 1.8% in the measured LRV preview.
   - [x] [Remove the per-thread launch parameter copy](../../validation.md#one-read-only-job-per-cuda-grid)
     from single-sample CUDA reference projection. Verify exact pixels and
     compare the original-only export and LRV preview to the NVDEC fork.
   - [x] Add an [eight-route 4K matrix](../../../tests/reference/reframe360-9695556.md#moving-4k-export-matrix)
     with software decode plus CUDA as a separate shot option. Verify
     timestamps and decoded images by encoder group. Distinguish renderer
     output from encoder effects with streaming RGB48 checksums.
   - [x] Publish [1,350-picture X4 timings](../../validation.md#sustained-4k-x4-export) in the README. Check
     the first long x264 mismatch at index 109 against raw RGB48 and
     repeat the software encoder controls. Retain the pinned unmodified
     binaries for timing and isolate instrumentation from measured runs.
   - [x] [Compare every encoded 4K picture](../../validation.md#encoded-image-quality-on-the-4k-matrix)
     against one fork-checked RGB48 sequence. Record bitrate, pooled
     PSNR, mean and minimum luma SSIM for each distinct output.
   - [x] [Separate decode, seam work, full-image transfers and encoder waits](../../validation.md#decode-transfers-and-encoding-on-the-moving-4k-matrix)
     on the 4K NVENC paths. Confirm traffic with Nsight Systems, test a
     staged writer and isolate [x264 repeatability](../../validation.md#rgb48-and-x264-repeatability-on-the-long-x4-export).
   - [x] [Reuse the CUDA seam grid](../../validation.md#reusing-cuda-seam-storage) and sample area per reader.
     Measure allocations, transfer counts, waits, exact checksums and
     throughput against the direct, prefetch and host controls.
   - [x] [Separate API wait from actual copy time](../../validation.md#host-waits-and-video-api-timing)
     using correlated device and runtime intervals. Add separate optional
     aggregate video decoder and encoder utilization to `--host-load`.
   - [x] [Reuse bounded exposure storage](../../validation.md#bounded-cuda-exposure-storage)
     and measure active and retained allocations, repeated long exports
     and exact output. Keep caller and per-picture state independent.
   - [x] [Profile corner projection and sampling](../../validation.md#projection-kernel-profile)
     with hardware counters and identify register use and cache traffic.
   - [x] [Isolate 1,350 GPU draws and writer submissions](../../validation.md#isolating-the-native-4k-writer).
     Check the shared image prefix, exact clocks, repeated files and
     measured NVDEC and NVENC activity.
   - [x] [Measure NVDEC plane copies and video clocks](../../validation.md#nvdec-plane-copies-and-video-clocks).
     Compare the private direct-surface experiment with copied decoder
     output. Keep ordinary FFmpeg ownership on both production routes.
   - [x] [Compare 0° and 180° shutters on the same camera move](../../validation.md#one-or-two-shutter-samples-in-the-same-4k-move)
     and separate kernel time, host copy and usable frame latency.
   - [x] [Overlap exact RGB48 checks and reuse verification of unchanged MP4s](../../validation.md#reusing-4k-verification)
     during local iterations. Keep the serial path and independent qualification.
   - [x] [Compare new, reused and pinned host arrays](../../validation.md#reusing-the-host-image-for-cuda-output)
     at both bit depths and check all 180 P6 outputs with each method.
   - [x] [Reuse shot storage at 0° shutter and on single-view endpoints](../../validation.md#reusing-cuda-storage-for-single-view-shots).
     Verify the cap, real RGB48 sweep and GPU transfer trace.
   - [x] [Recover and fix the two 0° shutter differences](../../validation.md#x4-single-view-rgb48-rounding).
     Verify all 1,350 uncompressed pictures on four routes at both
     shutter angles and invalidate image caches from earlier revisions.
   - [ ] Repeat matched timings for four analysis views, fine stills and
     longer previews and exports. Measure scheduling and kernel layout
     before choosing the next optimization.
4. [x] **Fix isolated correctness issues with regressions.** Preserve a
   second lens failure even when the first reaches EOF. Keep exact PTS
   and the documented recovery contract. Make automatic decoder selection
   fall back to software for unavailable hardware codec support and keep
   explicit CUDA/NVDEC requests strict. Match the fork's manual lens
   rejection for MAX shots and verify its required GYRO/ACCL streams
   before accepting a MAX input on the reference path. Investigate the rare
   invalid X4 cell corner against the fork before changing its fallback.
   Document the existing timestamp and motion-coverage rejections
   with negative tests.
   - [x] Check both lens results at EOF, preserving the other lens's
     decode error. Select CPU automatically when FFmpeg has no NVDEC
     configuration for the codec. Require the auto lens profile for a
     MAX Shot. Each case has a synthetic regression.
   - [x] Require GYRO and ACCL streams for MAX reference motion and
     validate the accelerometer axes, counters, rate and video coverage.
     Exercise synthetic failures and three original MAX recordings.
   - [x] Reproduce [initial NVDEC format rejection](../../validation.md#initial-nvdec-format-rejection)
     on real hardware with synthetic High 10 H.264. Retry both tracks on
     CPU in automatic mode only when the initial format negotiation
     fails. Keep forced backends strict and preserve packet errors.
   - [x] Reproduce the [singular lens corner](../../improvement-candidates.md#singular-lens-grid-vertices)
     in a 17 × 17 synthetic view. Both wide axis cases trap in the fork.
     Retain Sisu360's fallback and check six neighbouring or narrower
     views against generated reference pixels. Revisit the fallback as
     a separate image change if camera evidence warrants it.
   - [x] [Document the X4 input limits](../../support.md#x4-motion-input-limits)
     and exercise duplicate IMU stamps, the 50 ms gap boundary, excessive
     duration, both ends of readout and missing exposure times on the
     reference path. Keep the existing rejections and the fork control.
   - [x] Check the decoded picture count before sampling, transfer and
     reduction. Test missing and extra pictures, an audio-only input
     and three video streams. Check the first CUDA context before
     comparing the second, and validate the shot plan before use.
     Both public file rejections predate the internal checks.
5. [x] **Port I-Log to Rec.709.** Preserve the I-Log curve and gamut
   through decoding, projection and lens blending. Match the fork's
   [range and matrix normalization](../../validation.md#synthetic-input-matrix-check-for-i-log)
   before measuring the look-up table. Port the fork's
   [65 × 65 × 65 RGB lookup table](https://github.com/rippe77/reframe360/blob/969555648c4b95d203faa097dd96c83dc4bc9333/src/grade.blood)
   and trilinear interpolation. Convert each blended YUV sample to RGB,
   then apply the table before clipping, shutter accumulation and the
   still reduction. Share the reference computation across CPU and CUDA.
   Keep OpenCV optional and use it for independent comparison or
   post-processing of an adequately precise ungraded single sample.
   Check neutral and saturated ramps,
   cube boundaries, mixed shutter samples and output color metadata
   against the fork. Retain the ungraded path and the existing Rec.709
   regressions. Use approved native I-Log samples to qualify each claimed
   camera mode. [Insta360's I-Log mode list](https://onlinemanual.insta360.com/x5/en-us/operating_tutorials/capture-preview/shooting-function/i-log)
   covers X5 and X6. [X4 and X4 Air](https://onlinemanual.insta360.com/x6/en-us/specs/color-chroma)
   have no Log mode. Qualifying I-Log from an original therefore also
   requires a qualified X5 or X6 input profile and sensor clock.
   - [x] Check [synthetic rendering](../../validation.md#synthetic-i-log-rendering)
     against the fork on CPU and CUDA. Keep the grade optional. Verify
     matrix normalization, metadata, retained frames and the ungraded path.
   - [x] [Inspect one public X5 original](../../validation.md#x5-inspection-with-stream-discovery)
     without enabling rendering. Verify full-stream color discovery on both
     platforms. This file uses the standard curve and has no confirmed cover.
   - [x] [Compare unprojected X6 I-Log samples](../../validation.md#native-x6-i-log-samples)
     with the fork on CPU and CUDA on both platforms. Include the
     standard-color header control. Keep the camera gate independent.
   - [x] [Audit both native packet clocks and the sensor timeline](../../validation.md#native-x5-and-x6-sensor-clocks)
     on one X5 and four X6 originals. Keep zero-lag coverage separate
     from physical synchronization and motion correctness.
   - [x] [Compare every code in selected native planes](../../validation.md#complete-native-plane-checks)
     at three instants on both lenses of all five recordings. Keep
     [missing gyro records](../../improvement-candidates.md#missing-raw-gyro-records)
     separate from camera flags and display color.
   - [x] [Compare the reference grade with the manufacturer's SDR tables](../../validation.md#i-log-display-tables-and-the-reference-look).
     Check grid order and interpolation independently with FFmpeg on
     both platforms. Keep camera-specific grading a separate decision.
   - [ ] Qualify X5 and X6 separately on native recordings with confirmed
     lens profiles, pairs of source and proxy tracks where available,
     original I-Log metadata and a standard-color control. Verify sensor
     clocks, optics and normalized planes before comparing raw RGB48,
     BGR8, encoded tags and a moving exposure. Leave camera rendering
     disabled until the corresponding input profile is qualified.

## Reference behavior for this phase

- Match the fork's seam lifetime. Start fresh for each independent still
  request or batch. For a batch, apply one-frame seam settling to the
  selected pictures in request order. For moving shots, start fresh at the first
  selected picture, including a clipped preview, and carry the corrections
  forward in presentation order. Keep the existing seek correctness.
  Revisit sparse checkpoints and backwards scrubbing if a workload calls
  for them after reference parity.
- Qualify each in-process capability in the standalone library first.
  Add it to the opt-in SisuCutAI adapter when its quality and performance
  gates pass. Keep the established
  native projector for existing generic inputs and as a diagnostic control.
  Focus camera-specific production qualification on the reference port.
  Schedule separate experiments with the native camera algorithms when
  measured results justify the work.

## Follow after the current work

`Track` already deletes its copy constructor and copy assignment. Preserve
that ownership and use named initializers when changing the reader or
bindings. Verify the stability of timing and color fields
between `inspect` and `open` on complete and incomplete headers before
reducing stream probes. Specify error recovery,
key-list assignment and buffer ownership before changing caller-visible
binding or decoder behavior.

Keep the review's wider API and implementation proposals available for
measured follow-up. This includes the recording/picture/view data split,
shared sensor readers, geometry caches, GPU streams and batching, Vulkan
readiness, and native-solver research. Treat pixel-changing portability
work as a verified change. Schedule new shot parameters, VFI, extra camera
modes and broad binding changes when a supported workload needs them.
