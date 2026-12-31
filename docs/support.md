# Recording support and limits

This [development evidence](validation.md) applies to observed configurations only. Check `Info` for the detected layout, selected source, warnings and advertised capabilities. A successful inspection does not authorize a renderer or a particular accessory profile. Preserve original names and companion files, and use only confirmed lens profiles.

| Input | Evidence | Still required |
|---|---|---|
| Stitched 2:1 equirectangular | Synthetic projection, timing, pixel and installed-consumer tests. Select the layout explicitly for untagged media. | Broader color and metadata fixtures |
| X4 standard, bare, 30000/1001 | One original and matching LRV on Windows and Linux under WSL2, camera-relative and experimental motion. CPU and CUDA image checks. | Reference and independent quality, lag, seam movement, sustained consumer tests |
| X4 at 24 fps, accessories, HDR, LOG and other modes | Unqualified | Original pairs, mode-specific timing, optics and color tests |
| X3 paired original | Footer v3 inspection only. One real 2880 × 2880 pair with submode 12. | Mode identification, LRV, optics, clock, motion, render and quality |
| X3 packed and companion roles | Synthetic inspection only | Complete original recordings and companions |
| X4 Air, X5 and X6 | Unverified | Separate native evidence per profile |
| GoPro MAX original 5.6K | Synthetic equal-angle chart, one real pair of strips and experimental world, heading and FPV on Windows and WSL2 | Sensor lag, independent landmarks, held-out motion and seams |
| MAX LRV, MAX2 | Unsupported | Independent layout and sensor evidence |

Treat every combination absent from the table as untested. See the [migration guide](migration.md) before trying a new binary or changing a consumer environment.

## X3 inspection

Use `SISU360_X3` for the primary `VID_…_00_…insv` component, with the original `10` sibling in the same folder. Run `python -m pytest -q tests/test_legacy.py`. The reader bounds the backward descriptor chain and checks identity, creation time, dimensions, frame count, duration and initial presentation timestamps. Synthetic tests also cover the single-file form, the differing companion names and a high-rate warning. Unknown optics stay unknown. X3 open and rendering remain disabled.

The public fixture comes from Maham Riaz, Jinyue Guo and Alexander Refsum Jensenius, University of Oslo, [360-Degree Camera Comparison Dataset, AMBIENT v1](https://zenodo.org/records/21611765), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both native X3 members of the format exemplars matched the published checksum manifest. The installed Windows and Linux CPU packages identified the pair. The Windows probe reported two tracks at 30000/1001, no stream discovery calls, no advertised capability and `unverified_12`. No images or recordings are distributed with Sisu360.
