"""Measure local front-to-rear shifts on both seams of a verified bare X4.

Use SISU360_ORIGINAL and optionally SISU360_PROXY. Camera-relative strips
preserve the pixel scale of a 90 degree rectilinear 1920x1080 view. A match
can include parallax, lens errors, exposure timing and object motion. Never
interpret a low match count as good alignment. No images or paths are saved.
"""

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT, FOCAL = 192, 1080, 960
FOV = math.degrees(2 * math.atan(WIDTH / (2 * FOCAL)))
ROWS = range(72, HEIGHT - 71, 52)
RADIUS = 24
HALF = 20
Y, X = np.indices((HEIGHT, WIDTH), dtype=np.float32)
U, V = X + .5 - WIDTH / 2, Y + .5 - HEIGHT / 2
Z = U / np.sqrt(FOCAL**2 + U*U + V*V)
BAND = np.abs(Z) < .025


def peak(a, b, x, y):
    """Find a unique peak inside the search box and refine it to subpixel precision."""
    h = HALF
    r = h + RADIUS
    template = a[y-h:y+h, x-h:x+h]
    search = b[y-r:y+r, x-r:x+r]
    if not (np.isfinite(template).all() and np.isfinite(search).all()) or template.std() < 3:
        return None
    score = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (u, v) = cv2.minMaxLoc(score)
    if best < .8 or not (0 < u < 2 * RADIUS and 0 < v < 2 * RADIUS):
        return None
    patch = score[v-1:v+2, u-1:u+2].astype(float)
    score[max(v-4, 0):v+5, max(u-4, 0):u+5] = -1
    if score.max() > best - .03:
        return None
    dx = patch[1, 0] - 2*best + patch[1, 2]
    dy = patch[0, 1] - 2*best + patch[2, 1]
    if dx >= 0 or dy >= 0:
        return None
    return np.array([u - RADIUS + (patch[1, 0] - patch[1, 2]) / (2*dx),
                     v - RADIUS + (patch[0, 1] - patch[2, 1]) / (2*dy)])


def matches(front, rear):
    shifts = {}
    x = WIDTH // 2
    for y in ROWS:
        shift = peak(front, rear, x, y)
        if shift is None:
            continue
        u, v = np.rint(shift).astype(int)
        reverse = peak(rear, front, x + u, y + v)
        if reverse is not None and np.linalg.norm(shift + reverse) <= .75:
            shifts[y] = shift
    return shifts


def adjusted(front, rear, shift):
    """Split at most four pixels of front-to-rear offset equally between the lenses."""
    dx, dy = shift
    if not math.hypot(dx, dy) <= 4:
        raise ValueError("relative shift exceeds four pixels")
    # Keep the shift constant over the entire blend, then ease back to the
    # unmodified projection. Avoid inventing pixels at either end of the strip.
    t = np.minimum((72 - np.abs(U)) / 40, (HEIGHT/2 - np.abs(V) - 1) / 16).clip(0, 1)
    w = .5 * t*t * (3 - 2*t)
    return [cv2.remap(image, X + sign*dx*w, Y + sign*dy*w, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
            for image, sign in ((front, -1), (rear, 1))]


def observe(pair, side=1, shift=None):
    front, rear = (cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) * 255 for p in pair)
    a, b = np.isfinite(front), np.isfinite(rear)
    if not (a | b).all():
        raise ValueError("uncovered ray in seam strip")
    valid = a & b & BAND
    row = dict(matches=matches(front, rear), both=int((a & b).sum()),
               band=int(valid.sum()), diff=float(np.abs(front[valid] - rear[valid]).sum()))
    if shift is not None:
        f, r = adjusted(front, rear, shift)
        if not (valid[BAND].all() and np.isfinite(f[BAND]).all() and np.isfinite(r[BAND]).all()):
            raise ValueError("trial requires both lenses across the blend")
        # Positive local X faces the rear lens on the right seam.
        w = .5 - side * Z[BAND] / .05
        change = (f[BAND] - front[BAND])*w + (r[BAND] - rear[BAND])*(1-w)
        row.update(trial=matches(f, r), shift=shift,
                   adjusted_diff=float(np.abs(f[BAND] - r[BAND]).sum()),
                   change=float(np.abs(change).sum()))
    return row


def p95(shifts):
    return float(np.percentile(np.linalg.norm(shifts, axis=1), 95)) if shifts else None


def summarize(rows):
    shifts = [s for row in rows for s in row["matches"].values()]
    band = sum(row["band"] for row in rows)
    result = dict(frames=len(rows), uncovered=0,
                  frames_with_matches=sum(bool(row["matches"]) for row in rows),
                  both_valid_fraction=sum(row["both"] for row in rows) / (WIDTH * HEIGHT * len(rows)),
                  candidates=len(ROWS) * len(rows), matches=len(shifts),
                  median_xy_px=np.median(shifts, axis=0).tolist() if shifts else None,
                  band_mae=sum(row["diff"] for row in rows) / band if band else None,
                  p95_px=p95(shifts))
    if "trial" in rows[0]:
        common = [(row, y) for row in rows for y in row["matches"] if y in row["trial"]]
        result["trial"] = dict(shift_xy_px=rows[0]["shift"],
                               matches=sum(len(row["trial"]) for row in rows),
                               common_matches=len(common),
                               common_before_p95_px=p95([row["matches"][y] for row, y in common]),
                               common_after_p95_px=p95([row["trial"][y] for row, y in common]),
                               band_mae=sum(row["adjusted_diff"] for row in rows) / band,
                               blend_change_mae=sum(row["change"] for row in rows) / band)
    return result


def local_file(key):
    name = os.environ[key]
    if name.startswith(("//", "\\\\")) or "://" in name or not Path(name).is_file():
        raise ValueError("local file required")
    return name


def run(source, args):
    import sisu360 as s

    info = source.info
    if info.layout != "insta" or info.lens != "bare" or info.num <= 0 or info.fps <= 0:
        raise ValueError("expected calibrated bare lenses")
    views = {side: s.View(WIDTH, HEIGHT, yaw=yaw, fov=FOV)
             for side, yaw in (("left", -90), ("right", 90))}
    rows = {side: [] for side in views}
    first = info.start_pts if args.start_pts is None else args.start_pts
    step = info.den / (info.num * info.fps)
    if not math.isfinite(step) or step < 1 or not math.isclose(step, round(step), abs_tol=1e-8):
        raise ValueError("integral cadence required")
    for i in range(args.frames):
        frame = source.seek_pts(first) if i == 0 else source.next()
        if frame is None or frame.pts != first + i * round(step):
            raise ValueError("missing frame or unexpected timestamp")
        for side, view in views.items():
            shift = args.left_shift if side == "left" else args.right_shift
            rows[side].append(observe(frame._lens_samples(view), -1 if side == "left" else 1, shift))
    return dict(backend=info.backend, proxy=info.proxy, decoded=source.decoded,
                **{side: summarize(group) for side, group in rows.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens", choices=("bare",), required=True)
    parser.add_argument("--backend", choices=("cpu", "nvdec"), default="cpu")
    parser.add_argument("--proxy", action="store_true")
    parser.add_argument("--start-pts", type=int)
    parser.add_argument("--frames", type=int, default=12)
    for side in ("left", "right"):
        parser.add_argument(f"--{side}-shift", type=float, nargs=2, metavar=("DX", "DY"),
                            help="try a fixed front-to-rear shift of up to four pixels")
    args = parser.parse_args()
    if not 1 <= args.frames <= 2000:
        parser.error("expected 1..2000 frames")
    for shift in (args.left_shift, args.right_shift):
        if shift is not None and not math.hypot(*shift) <= 4:
            parser.error("relative shift exceeds four pixels")
    try:
        import sisu360 as s
        cv2.setNumThreads(1)
        with s.open(local_file("SISU360_ORIGINAL"), backend=args.backend, lens=args.lens,
                    proxy=local_file("SISU360_PROXY") if args.proxy else "") as source:
            print(json.dumps(run(source, args), allow_nan=False))
    except (KeyError, OSError, ImportError, RuntimeError, ValueError, cv2.error, OverflowError):
        parser.exit(2, "Seam check failed. Check source, lens coverage and timestamps.\n")


if __name__ == "__main__":
    main()
