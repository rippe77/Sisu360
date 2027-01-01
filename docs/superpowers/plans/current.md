# Sisu360 worklist

The target is a drop-in rendering candidate for SisuCutAI that matches the
MAX-capable reframe360 fork at `9695556` and is clearly faster on the same
workload. See the [execution plan](2026-12-31-sisu360.md), the
[January 1 review](../../review-2027-01-01.md) and the separate
[validation log](../../validation.md).

## What closes C6 for the first consumer preset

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
- The [Windows matrix](../../validation.md#repeatable-shot-parity-matrix)
  matched all 40 rows across CPU and CUDA. WSL2 passed independent preview
  and delivery subsets. Record the remaining cross-platform rows before
  qualifying the whole matrix. Codec and audio verification for the
  integrated workflow belong to SisuCutAI.

## Ready to work

1. [ ] **Protect the reference in synthetic CI.** Generate small golden
   vectors from the pinned fork with documented synthetic inputs and
   provenance. Cover IMU bias passes, heading and FPV, seam spot placement,
   ties and history, MAX face and cell boundaries, X4 lens reduction and
   shutter/source selection. Run without reference executables or camera
   recordings in CTest on the existing manual toolchain matrix. Verify
   contraction controls on reference code with clang-cl and NVCC. Add
   threshold sweeps before replacing platform math functions or changing
   floating-point compiler flags.
2. [ ] **Reuse decoder progress.** Preserve the repeated-picture hold and
   adjacent-frame read already used by Shot. Reuse an exact held pair for
   repeated `seek_pts` requests and advance across bounded forward skips
   in Source and Shot when that costs less than seeking. Decode intervening
   dependent pictures once and update the seam only for the pictures the
   request observes. Keep backwards seeks, VFR floor selection, gaps and
   two-track error handling correct. Assert seek, decode and seam-update
   counts for the same PTS, the following PTS, a 2× shot inside a GOP and
   a backwards seek. Report preroll separately from selected frames.
3. [ ] **Separate measured costs on the exact presets.** Extend the
   [first preview timing](../../validation.md#first-matched-timing-of-the-reference-preview-path)
   to analysis views, fine stills, moving preview and original-only export.
   Count probes, seeks, decoded pictures, seam work, CUDA allocations,
   transfers and waits. The current 1× preview already reads consecutive
   frames. Measure the effect of decoder reuse on retiming and scrubbing
   separately. Compare the same encoder and sound work for both renderers
   at the consumer boundary, monitor load and repeat under comparable load.
   Use the measured costs to prioritize persistent CUDA scratch storage
   and seam data, recording metadata reuse, or per-view scheduling.
4. [ ] **Fix isolated correctness issues with regressions.** Preserve a
   second lens failure even when the first reaches EOF. Keep exact PTS
   and the documented recovery contract. Make automatic decoder selection
   fall back to software for unavailable hardware codec support and keep
   explicit CUDA/NVDEC requests strict. Match the fork's manual lens
   rejection for MAX shots and verify its required GYRO/ACCL streams
   before accepting a MAX input on the reference path. Reproduce the rare
   invalid X4 cell corner before switching its fallback to the reference
   sampler. Document the existing timestamp and motion-coverage rejections
   with negative tests.
5. [ ] **Exercise the opt-in consumer workflow.** Use the separate
   `sisu360-integration` branch and the same installed wheel. Start with
   the four analysis views and fine stills. Then compare a moving preview
   with clip sound, an original-only export and rollback using a disposable
   mixed-input cut with audible markers. Check projects with and without
   the wheel. Require a clear, repeatable speedup at the same quality for
   each configuration before requesting promotion.

## Decisions for the owner

- **Seam history.** Use a fresh seam at the selected picture for independent
  stills and analysis. Keep ordered history for Shot, including its selected
  preview range. Preserve continuous Source history where callers use it.
  Use sparse anchors and recent entries for continuous replay after the API
  choice is approved. Verify a 300-picture run and backward requests at
  positions 150 and 149 without evicting newly captured replay state.
- **Default and native path.** Offer an explicit reference preset for
  integration and validate its options at open. Determine the lens divisor
  from the actual output geometry. Use the native path as a maintained
  control. A library or SisuCutAI default change needs approval after
  the measured quality, timing and rollback gates.
- **I-Log.** Start the consumer pilot with confirmed Rec.709. Retain the
  reference workflow for log recordings while collecting approved native
  log pairs. If exact log rendering is required, the application should
  select the transform and the renderer should apply it to each shutter
  sample. The fork applies its LUT before squaring and accumulating light.

## Follow after the current work

Make demuxer ownership noncopyable and use named initializers when changing
the reader or bindings. Verify the stability of timing and color fields
between `inspect` and `open` on complete and incomplete headers before
reducing stream probes. Reproduce the proposed half-frame and 360° shutter
edge case with a synthetic fork comparison. Specify error recovery,
key-list assignment and buffer ownership before changing caller-visible
binding or decoder behavior.

Keep the review's wider API and implementation proposals available for
measured follow-up. This includes the recording/picture/view data split,
shared sensor readers, geometry caches, GPU streams and batching, Vulkan
readiness, and native-solver research. Treat pixel-changing portability
work as a verified change. Schedule new shot parameters, VFI, extra camera
modes and broad binding changes when a supported workload needs them.
