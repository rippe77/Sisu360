# Offline consumer experiments

Install Sisu360 as a wheel. Keep the two checkouts separate and use a temporary environment with the host application's development dependencies, FFmpeg and FFprobe on PATH. The manual checks below require the optional SisuCutAI inventory adapter and use generated clips and disposable catalogues. They never select a new renderer. The standalone library, examples and regular test suite have no SisuCutAI dependency.

## Reusing frames

[The preview example](../examples/preview.py) separates a single random sample from a contiguous cut. Load it from the examples directory. Obtain exact absolute PTS from the selected input stream's frame table before calling `frames_at`. Each cut gets its own iterator. Supply the PTS more than once for an intentional hold. A backward jump seeks again. Forward playback decodes through the requested frame. An absent PTS fails even if the native seek would yield a previous frame.

```python
import sisu360 as s
from preview import frames_at, views_at

def sample_and_play(source, pts, timeline, deliver):
    poses = [dict(yaw=yaw, pitch=-5, fov=110) for yaw in (0, 90, 180, -90)]
    images = views_at(source, s, pts, poses, (640, 360))
    for frame in frames_at(source, timeline):
        deliver(frame.pts, frame.render(s.View(1920, 1080)))
    return images
```

Keep one reader per source and consume the iterator before issuing another seek. The application owns interpolation, cut boundaries, audio and output cadence. Arrays are BGR. Convert to RGB only at an interface requiring it.

SisuCutAI's stitched projection uses a Y-up convention. Apply `from_y_up(pose)` only to these stitched keys. It negates roll and keeps yaw, pitch and horizontal field of view. Native X4 and MAX keys already have the correct roll sign. The synthetic comparison at ±23° roll, yaw 179°, pitch 15° and 110° FOV covered four projections. The largest grayscale difference fell from 136 to one code after conversion. For native sources, keep the supplied sign. Six frames per direction at yaw 0°, 90° and 179°, pitch 15° and roll 23° gave MAE 1.84–3.39 against the encoded legacy reference. Reversing roll gave 15.42–68.64. This is a sign check on one X4 and one MAX original.

## Reproducing the Windows checks

Use a separate test environment. Set `SISUCUTAI_SOURCE` to the consumer checkout, `FFMPEG_ROOT` to the matching development distribution, and run from the Sisu360 checkout. The synthetic native fixture needs libx265 or libkvazaar, and libx264 or libopenh264. Check for skipped tests.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = "$env:SISUCUTAI_SOURCE\src;$PWD\tests;$PWD\examples"
$env:PATH = "$env:FFMPEG_ROOT\bin;$env:PATH"
python tests/sphere.py
python -m pytest -q -rs tests/test_preview.py tests/test_time.py
python -m pytest -q -rs tests/check_consumer_inspection.py tests/check_preview_consumer.py
```

`check_consumer_inspection.py` imports a synthetic X4 with aligned seeded audio, verifies the lens question and checks that a mismatched proxy preserves the prior manifest. `check_preview_consumer.py` exercises the application's presentation table and interpolation through ±180°, still and moving views, original and proxy decode counts, and the stitched roll comparison. The production renderer, preview cache and export path are unchanged.

## Mixed cut and audio

Run `python -m pytest -q tests/test_mixed.py` with FFmpeg and FFprobe available. The test trims three artificial source files and projects the middle ten pictures across ±180°. It combines five flat, ten spherical and five flat frames at 30000/1001 with the source PCM. Guard impulses sit just outside the half-open cuts. Verify every decoded timestamp and source ID, the lossless BGR result and the 32,032-sample mono audio timeline at 48 kHz. A Windows trial placed the two impulses at samples 8,008 and 24,024 exactly. The seven cases passed on Windows and Linux including injected missing or duplicate pictures, timestamp faults, a lost impulse and an excessive delay.

A second case joins three seven-picture clips at the same rate. The
cumulative output clock places the cuts at samples 11,211 and 22,422
and ends at 33,634 samples. Rounding each clip in isolation would end
one sample early. Both cuts must preserve their marker exactly, and
the checker rejects a one-sample delay. All 14 cases pass on Windows
and WSL2 Linux with pixel revision 15.

The fixture uses external FFmpeg, FFV1, PCM and NUT. Production encoder integration, original-only delivery and audio behavior after lossy compression remain open.

### Continuous NVENC writer across two cuts

The [native export proof](opencv-cuda.md#in-memory-native-export-proof)
also runs a mixed 1080p timeline at 30000/1001 fps. One OpenCV NVENC
writer receives seven flat grey test images, seven 180° shutter images
from an approved bare X4 original and seven more flat images. Each
flat image encodes its output index. At 48 kHz the original stereo
interval occupies samples [11,211, 22,422) in the 33,634-sample track.
Test impulses immediately outside the interval and at the last sample
detect drift. The checker supplies the PCM and compares every sample
after lossless ALAC decoding.

Windows and WSL2 Linux each stopped before the fourth X4 image without
publishing a movie or leaving a staging folder. Fresh writers then
completed the timeline with and without prefetch. Both produced the same
H.264 bytes and packet information on each platform. Both preserved the
exact PCM. The checker verified all 21 video timestamps, packet durations,
limited-range BT.709 metadata and decoded pictures. The largest per-frame
mean absolute error after H.264 compression was 2.22 BGR codes in the
prefetched output. The callback held at most 134,212 of 312,748 bytes.

This covers cancellation between frame requests in a standalone consumer.
Cancellation inside a draw and publication of a complete project remain open.

### Consumer camera keys and original audio

`tests/check_consumer_export.py` imports the integration branch's
`camera.shot_spec` and `finish.mix` (tested at `46b924a`). It creates a
temporary catalogue, a silent music bed and a single cut. Each cut starts
one interval into the recording, turns from 68° to 100° in World mode and
uses a 110° stereographic view at 1920 × 1080 with zero shutter. The
consumer mixes the original stereo audio, including its filtering, levels
and fades. A second test uses synthetic stereo impulses with guard samples
either side of the edit.

| Original rate | Pictures | Interval | 48 kHz samples per channel | Left and right peaks |
| --- | ---: | ---: | ---: | --- |
| 30000/1001 | 30 | 1001 ms | 48,048 | 16,016 and 32,032 |
| 24/1 | 24 | 1000 ms | 48,000 | 16,000 and 32,000 |

Both rates passed on Windows and WSL2 Linux. With a 16-bit pipe and the
same FFmpeg NVENC P6 settings, the elementary H.264 payload matched the
Windows fork byte for byte, including after muxing the mix. The separate
direct CUDA route uses OpenCV NVENC P5 and 8-bit input. Its mean absolute
BGR errors against the CPU shot after compression were 1.77 and 1.68 codes
respectively. The highest single-picture mean was 1.83 codes or less.
Both routes preserved every PCM sample through ALAC, exact picture times
and durations, and limited-range BT.709 tags. These single-cut controls do
not exercise the application's full export command.

Use the installed CUDA wheel, the consumer's Python dependencies and
`PYTHONPATH` including the consumer's `src`, this checkout's `tests` and
`examples`. Set `FFMPEG` and `FFPROBE` for the synthetic check. For recording
checks also set `SISU360_ORIGINAL` to an approved bare X4 and
`SISU360_EXPORT` to the [native writer](opencv-cuda.md). Set
`SISU360_FORK` to the unmodified fork on the machine that creates a
control. Use a separate new file per original and keep it private.

```sh
python tests/check_consumer_export.py
python tests/check_consumer_export.py --original --write-control "$PRIVATE_CONTROL"
# On another installation with the same original
python tests/check_consumer_export.py --original --read-control "$PRIVATE_CONTROL"
```

## Inspection checkpoint

[SisuCutAI revision fb62de6](https://github.com/rippe77/sisucutai/commit/fb62de6) adds the optional top-level setting `native_inspector = "sisu360"`. It probes an X4 original and companion and preserves the existing alignment check, asset ID and lens question. On failure it reports the issue. It retains a previously accepted inventory if an existing native entry would be rejected. On the consumer main branch MAX still needs the legacy inspector to determine the oriented tail. Remove the setting or use `"legacy"` for rollback. Neither setting changes the renderer.

On Windows the upstream baseline passed 675 tests. The adapter passed 702 tests and both offline acceptance checks with and without Sisu360 0.1.0. Keep the consumer's FFmpeg with libx264 first on PATH for its CLI rehearsal. Point `FFMPEG_ROOT` to the matching Sisu360 runtime for extension loading. The LGPL development FFmpeg lacked libx264 and failed fixture generation when first on PATH.

The 27 adapter tests and four manual checks passed on Windows and in a Debian 13 test container using the consumer source, templates, example configuration and package manifests. The Windows test also exercised `inspect_pair` against the confirmed bare X4 pair with separate FFprobe clocks. No existing project was opened. Full consumer platform compatibility and actual renderer replacement are outside these tests.

On Linux use a disposable environment with both packages' test dependencies. From the Sisu360 checkout run

```sh
export PYTHONPATH="$SISUCUTAI_SOURCE/src:$PWD/tests:$PWD/examples"
python -m pytest -q -rs tests/check_consumer_inspection.py tests/check_preview_consumer.py \
    "$SISUCUTAI_SOURCE/tests/test_sisu360_adapter.py"
```

## Integration branch

Use the separate SisuCutAI `sisu360-integration` worktree. The everyday checkout stays on `main`. [The frame helpers](https://github.com/rippe77/sisucutai/commit/01df86a) share a single selected picture across analysis views and advance a bounded reader for exact PTS on cuts. They are isolated from the default renderer. [The MAX inventory change](https://github.com/rippe77/sisucutai/commit/d2b4f0d) accepts the original layout only after cross-checking motion coverage against both FFprobe clocks. No legacy probe or timing cache is substituted. Leave `native_inspector` unset for the existing behavior.

Use an installed wheel from Sisu360 `402e791` or later with the new motion fields. Alongside the manual checks above, run these from the Sisu360 root using the branch's development dependencies and the same environment variables. Use FFmpeg 9.1 command-line tools with libx264 and libx265 for all consumer tests. On Windows point `FFMPEG_ROOT` at the matching shared developer package for the wheel.

```powershell
python -m pytest -q tests/check_max_consumer.py tests/check_consumer_inspection.py tests/check_preview_consumer.py
python -m pytest -q "$env:SISUCUTAI_SOURCE/tests/test_sisu360_adapter.py" "$env:SISUCUTAI_SOURCE/tests/test_sisu360_render.py"
```

```sh
python -m pytest -q tests/check_max_consumer.py tests/check_consumer_inspection.py tests/check_preview_consumer.py
python -m pytest -q "$SISUCUTAI_SOURCE/tests/test_sisu360_adapter.py" "$SISUCUTAI_SOURCE/tests/test_sisu360_render.py"
```

The MAX fixture uses two synthetic HEVC strips and GPMF metadata. It tests full coverage, two different valid tail counters and a repeat scan that must retain the previous manifest after invalid sensor evidence. The 76 adapter tests and seven cross-project checks passed on Windows and Debian 13. Windows also passed the full consumer suite and both offline acceptance commands with the wheel (751 passed) and without it (746 passed and five optional skips). These tests use disposable data.

On Windows the three approved MAX originals matched legacy inspection on paired picture count, duration in milliseconds, first PTS, time base, frame rate, second video index, gravity track, projection mapping and omitted tail count. The comparison used dedicated temporary configuration and checked original sizes and modification times. It does not qualify stabilization, replacement rendering, real project migration or proxy playback.

### Opt-in X4 pilot analysis

[SisuCutAI revision 309b8ea](https://github.com/rippe77/sisucutai/commit/309b8ea747d702c0933c589881d3559613540e56)
adds the private `sisu360_bare_x4_analysis` list on the integration branch.
Use confirmed bare-lens X4 asset IDs from a pilot, an aligned LRV, and an
installed CUDA wheel at pixel revision 14 or newer. The adapter opens one
selected-history capture per group, seeks each exact proxy PTS once and
renders the four World stereographic views at the legacy sheet's tile size.
It assembles the existing RGB sheets in memory. Stable grouping preserves
tile dimensions and selected-picture seam history when only part of a group
misses the cache. Use an empty list to restore the prior pilot path.

On Windows, separate temporary pilots scanned one approved bare X4
original and proxy at 24/1 and one at 30000/1001. Each generated 12
four-view sheets with the offline mock. Repeating the opt-in analysis
reused all 12 observations. Clearing the setting reused all 12 legacy
observations. The 29.97 fps proxy also matched all 48 corresponding
BGR8 and RGB48 reference stills before JPEG compression. The two
one-off analysis times, after import and starting
with empty observation caches, were 5.29 s versus 0.92 s and 4.91 s
versus 0.76 s respectively. These include the mock and catalogue work.
Use the [repeated pinned-fork measurements](validation.md#untagged-x4-24-fps-color-normalization)
for the performance comparison.

The same opt-in pilot produced and reused all 12 observations on WSL2
Linux for each pair. The Linux tests used the experimental native
inspector. [SisuCutAI revision 0713abc](https://github.com/rippe77/sisucutai/commit/0713abc79fc85e967a57240e3110bf62781aeb83)
permits metadata inspection for the exact 24 fps X4 lens and LRV rasters.
The inventory still checks the pair's exact clocks and alignment. The
separate analysis opt-in requires confirmed bare lenses and the native
motion clock. All 116 adapter tests passed with the installed wheel on
each platform. Windows also passed the full suite with Sisu360 imports
disabled (748 passed, five optional skips), and the offline CLI rehearsal
passed with the default configuration.

### Opt-in X4 film review sheets

[SisuCutAI revision 32602a6](https://github.com/rippe77/sisucutai/commit/32602a6b83b6e19d0cefd527f34f76727c74eb06)
lets the host prepare a film review sheet from an approved bare X4 LRV
using `sisu360_bare_x4_preview`. Select one-speed World stereographic
shots. The adapter opens an exact native shot, uses the film's existing
camera keys and delivers the selected BGR8 images to the sheet in memory.
The report records the shots using Sisu360. Clearing the setting returns
the shots to the legacy renderer.

The normal film preview command produced a review sheet without an
intermediate video on Windows at 30000/1001 fps and WSL2 Linux at 24/1
fps. The Windows rollback produced a review sheet and an ordinary legacy
clip. The five pre-encoder views on each of the two X4 pairs matched the
fork bit for bit at the preview size, including a smooth turn across
the ±180° yaw boundary. These tests cover the review-sheet path.

#### Time to a usable X4 review sheet

On Windows, run the integration branch at `32602a6` with the installed
Sisu360 CUDA wheel from `6119012` and the plain pinned fork. Use a
private mock catalogue for one approved bare X4 pair at a time. Time
`film --stage preview` from process creation through JSON response,
including planning, five thumbnails and writing a landscape sheet.
Check the image and clip cache outside the timer. The inputs are a
two-second and a five-second World stereographic turn starting at
second one, yaw 170° to −160°, pitch −5° to 5° and FOV 110° to 90°.
Use three fresh projects for each duration and rate and alternate
renderer order. Repeat the identical revision immediately for each
renderer. Cold and warm refer to the application's clip cache. File
pages may already be resident in both cases.

| X4 LRV | Duration | Fork cold s | Sisu360 cold s | Fork warm s | Sisu360 warm s |
|---|---:|---:|---:|---:|---:|
| 24 | 2 s | 2.695 | 1.311 | 1.396 | 1.275 |
| 30000/1001 | 2 s | 2.792 | 1.371 | 1.417 | 1.334 |
| 24 | 5 s | 3.280 | 1.468 | 1.445 | 1.465 |
| 30000/1001 | 5 s | 3.359 | 1.559 | 1.444 | 1.576 |

Values are medians. Aggregate CPU usage spanned 14–32%. Every cold
fork invocation wrote a clip. Every warm fork invocation reused it.
Sisu360 wrote no intermediate video and rendered again on every call.
All 48 CLI runs returned a valid sheet. The cut tuple gives start and
duration. Earlier labels interpreted the duration as the end time.
The times above are unchanged. The original separate one- and
four-second raw controls matched, including a 10° roll change in the
short control. A repeat with the measured durations matched all five
selected BGR8 images before the fork's encoder for each of the 48-,
60-, 120- and 150-picture turns.
Compression can change the legacy sheet's pixels. The cold advantage
does not carry over to repeated five-second requests. Preserve rollback
and check cache invalidation before considering a consumer change.

#### Repeated X4 review with a lossless cache

[SisuCutAI revision 8db4e72](https://github.com/rippe77/sisucutai/commit/8db4e72c38b955100287325a3fd87a44324b2375)
adds an optional local cache for shots already selected for the X4
review path. Set `sisu360_preview_cache = true` in the private pilot
configuration to enable it. Disable it to return to in-memory rendering.
The key includes the verified source and proxy identity, renderer pixel
revision, camera settings and selected positions. Each frame owns a
contiguous NumPy allocation as required by `render_into`. Five 960 × 540
BGR8 images and a key-bound SHA-256 checksum take 7,776,032 bytes per
shot. A write requires at least 1 GiB of remaining free space. There is
no automatic eviction. The files are private image data.

Repeat the five-second CLI measurement above with three fresh projects
per rate, alternating which runs first, the uncached request or the
cache fill and immediate reuse. The table shows Windows medians in
seconds, including validation, labels and sheet output.

| X4 LRV | Disabled | Fill | Reuse |
|---|---:|---:|---:|
| 24 | 1.483 | 1.505 | 0.933 |
| 30000/1001 | 1.520 | 1.472 | 0.931 |

Aggregate CPU usage ranged from 13% to 26.5%. All 18 calls gave
byte-identical sheets within each project and created no video. A
single WSL2 Linux 24 fps project passed the same three checks. The
31 focused tests passed on both platforms, including damaged entries,
camera and renderer changes, portrait output and unavailable storage.
The full Windows suite passed with the installed wheel (760 tests) and
without Sisu360 (755 passed and five optional skips). The consumer's
default configuration continues to use the original renderer.

#### Mixed X4 review and rollback

On Windows, a disposable X4 project at 30000/1001 fps used three
four-second shots beginning at 1, 5 and 9 seconds. The saved plan
confirmed cuts at 4 and 8 seconds and an end at 12 seconds. The first
and third World shots used the opt-in cache. The middle Camera Heading
shot used the pinned fork. Only one intermediate clip was created.

Changing the final yaw of the third shot in a second revision reused
only the first shot and left the first revision's sheet byte-identical.
Both revisions produced the same sheet with caching enabled and disabled
within that revision. Clearing the asset opt-in rendered all three clips
through the fork. Restoring it reused the two cached World shots and
reproduced the second sheet exactly.

The [synthetic sync check](https://github.com/rippe77/sisucutai/commit/46b924a049027c42c39797db2bbb9df47a0b6a29)
also verifies that changing the event label preserves cache reuse
and updates the correct caption. Moving the event to the shot start
changes the selected frames and drops the out-of-range neighbour.
All 32 focused tests passed on Windows and WSL2 with Sisu360.
Windows without Sisu360 passed 27 and skipped five optional checks.
