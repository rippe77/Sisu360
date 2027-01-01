"""Compare a fixed rectilinear view with a local pre-encoder fork trace.

Set SISU360_TRACE and SISU360_ORIGINAL (also SISU360_PROXY for --proxy)
or SISU360_MAX for --layout max_eac. Supply --frames from the intended
shot. Require native CFR, zero virtual shutter and ungraded RGB48LE.
Verify the recording, lens, grade and hold independently. The trace has
no source identity or decoded PTS. Use this for diagnostics only.
"""

import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path

import numpy as np
import sisu360 as s


class Mismatch(ValueError):
    """Only these messages are safe to print for local fixtures."""


def require(ok, message):
    if not ok:
        raise Mismatch(message)


def numeric(values, shape):
    data = np.asarray(values)
    require(data.shape == shape and data.dtype.kind in "iuf" and np.isfinite(data).all(),
            "invalid or non-finite diagnostic values")
    return data.astype(np.float64, copy=False)


def rotations(values, shape):
    r = numeric(values, shape).reshape(-1, 3, 3)
    require(np.max(np.abs(r @ r.transpose(0, 2, 1) - np.eye(3))) < 1e-5
            and np.all(np.linalg.det(r) > 0), "invalid pose rotation")
    return r


def worst_angle(actual, expected):
    # atan2 remains sensitive to small errors with single-precision matrices.
    delta = rotations(actual, (2, 17, 3, 3)) @ expected.transpose(0, 2, 1)
    skew = delta - delta.transpose(0, 2, 1)
    sine = np.linalg.norm(skew[:, [2, 0, 1], [1, 2, 0]], axis=1)
    cosine = np.trace(delta, axis1=1, axis2=2) - 1
    return float(np.degrees(np.arctan2(sine, cosine)).max())


def view_key(args):
    angles = np.radians([args.yaw, args.pitch, args.roll])
    sy, sp, sr = np.sin(angles)
    cy, cp, cr = np.cos(angles)
    return (np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
            @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]))


def seam_band(args, middle, focal):
    # Reference front-lens middle row, using pixel centres and its 0.0349 rad blend.
    x = np.arange(args.width) - (args.width - 1) / 2
    y = np.arange(args.height)[:, None] - (args.height - 1) / 2
    z = middle[2, 0] * x + middle[2, 1] * y + middle[2, 2] * focal
    return np.abs(z) <= math.sin(.0349) * np.sqrt(x*x + y*y + focal*focal)


CHANNELS = ("choice", "apart", "y", "cb", "cr")


def check_trace(args, info, folder, focal, *, chart_interval=None):
    dual = args.layout == "insta"
    require(info.layout == args.layout and info.proxy == args.proxy and info.backend == args.backend,
            "source selection mismatch")
    require(info.num > 0 and info.den > 0, "missing time base")
    tick = Fraction(info.num, info.den)
    step = info.motion_step_pts
    if chart_interval is not None:
        ticks = chart_interval / tick
        require(step == 0 and args.stabilization == "camera" and ticks.denominator == 1,
                "expected an exact synthetic camera clock")
        step = ticks.numerator
    require(step > 0, "missing CFR clock")
    interval = tick * step
    require(math.isclose(float(1 / interval), info.fps), "source rate mismatch")
    key = view_key(args)
    expected = {f"pose-{i}-0.json" for i in range(args.frames)}
    expected.update(f"frame-{i}.rgb48le" for i in range(args.frames))
    require({p.name for p in folder.iterdir() if p.suffix in (".json", ".rgb48le")} == expected,
            "missing, extra or multipart trace files")
    rows = []
    for i in range(args.frames):
        path = folder / f"pose-{i}-0.json"
        rgb = folder / f"frame-{i}.rgb48le"
        require(path.stat().st_size <= 131072 and rgb.stat().st_size == args.width * args.height * 6,
                "wrong trace size or incomplete RGB frame")
        row = json.loads(path.read_text(encoding="utf-8"))
        frame = args.start_frame + i
        require(all(type(row[k]) is int for k in ("output", "source_frame", "part", "source_rate_num",
                                                   "source_rate_den", "source_lens_px", "decode_px"))
                and row["output"] == i and row["source_frame"] == frame and row["part"] == 0
                and row["last_part"] is True and row["new_source"] is True,
                "unexpected source sequence or multiple exposures")
        require(row["source_rate_num"] > 0 and row["source_rate_den"] > 0
                and interval == Fraction(row["source_rate_den"], row["source_rate_num"]),
                "reference rate mismatch")
        require(row["decode_px"] == info.height and row["source_lens_px"] >= row["decode_px"]
                and (dual or info.height == 1344), "reference decode size mismatch")
        numeric(row["sensor_s"], (2,))
        readout = numeric(row["readout_s"], ())
        require(np.all(numeric(row["exposure_s"], (2,)) >= 0) and readout >= 0,
                "invalid exposure timing")
        require(len(row["views"]) == 1, "motion blur or missing view")
        view = row["views"][0]
        require(view["projection"] == "rectilinear"
                and view["centre_x"] == (args.width - 1) / 2 and view["centre_y"] == (args.height - 1) / 2
                and math.isclose(view["focal"], focal), "view dimensions, projection or FOV mismatch")
        rotation = rotations(view["world_from_view"], (9,))[0]
        require(np.allclose(rotation, key, atol=1e-8, rtol=0), "view angle mismatch")
        poses = rotations(row["camera_from_world"], (306,)) @ rotation
        require(len(row["seam"]) == (120 if dual else 0), "unexpected seam bin count")
        bins = None
        if dual:
            bins = numeric([[b[k] for k in CHANNELS] for b in row["seam"]], (120, 5))
            require(all(type(b["choice"]) is int and 0 <= b["choice"] < 40 for b in row["seam"]),
                    "invalid seam choice")
        else:
            require(readout == 0 and np.all(poses == poses[0]), "invalid MAX centre pose")
        rows.append((info.start_pts + frame * step, rgb, poses, bins))
    return rows


def summary(histogram):
    count = int(histogram.sum())
    if not count:
        return None
    # Nearest-rank p95 over every channel value across all frames.
    return dict(samples=count, mean_abs=float(histogram @ np.arange(65536)) / count,
                p95_abs=int(histogram.cumsum().searchsorted((95 * count + 99) // 100)),
                max_abs=int(np.flatnonzero(histogram)[-1]))


def compare(args):
    dual = args.layout == "insta"
    require(1 <= args.frames <= 360 and args.start_frame >= 0, "invalid trace range")
    require(not dual or args.start_frame == 0, "dual-lens seam history requires frame zero")
    require(dual or not args.proxy, "MAX proxy comparison is unavailable")
    require(all(16 <= n <= 7680 and n % 2 == 0 for n in (args.width, args.height))
            and 5 <= args.fov <= 145 and all(math.isfinite(v) for v in (args.yaw, args.pitch, args.roll)),
            "invalid dimensions or view")
    original = os.environ["SISU360_ORIGINAL" if dual else "SISU360_MAX"]
    proxy = os.environ["SISU360_PROXY"] if args.proxy else ""
    folder = os.environ["SISU360_TRACE"]
    require(original and folder and (not args.proxy or proxy), "empty fixture variable")
    options = {} if args.stabilization == "camera" else {"orientation": args.orientation}
    with s.open(original, proxy=proxy, lens="bare" if dual else "auto", motion=True,
                seam="reframe" if dual else "fixed", backend=args.backend, **options) as src:
        return compare_sequence(args, src, Path(folder))


def compare_sequence(args, src, folder, *, chart_interval=None, observe=None):
    """Compare identical native instants. Only generated charts supply their own CFR clock."""
    dual = args.layout == "insta"
    focal = args.width / (2 * math.tan(math.radians(args.fov) / 2))
    view = s.View(args.width, args.height, yaw=args.yaw, pitch=args.pitch, roll=args.roll,
                  fov=args.fov, bits=16, interpolation=args.interpolation, stabilization=args.stabilization)
    counts, band = np.zeros((2, 65536), dtype=np.int64)
    differences = []
    frames = []
    info = src.info
    rows = check_trace(args, info, folder, focal, chart_interval=chart_interval)
    for i, (pts, rgb, poses, bins) in enumerate(rows):
        frame = src.seek_pts(pts) if i == 0 and args.start_frame else src.next()
        require(frame is not None and frame.pts == pts and frame.time_base == (info.num, info.den),
                "source PTS mismatch or premature EOF")
        angle = worst_angle(frame._poses(view), poses)
        if dual:
            differences.append(np.abs(numeric(frame._seam(), (120, 5)) - bins))
        actual = frame.render(view)
        require(actual.shape == (args.height, args.width, 3) and actual.dtype == np.uint16,
                "invalid rendered frame")
        reference = np.fromfile(rgb, dtype="<u2").reshape(actual.shape)[..., ::-1]
        if observe is not None:
            observe(actual, reference)
        diff = np.abs(actual.astype(np.int32) - reference)
        counts += np.bincount(diff.ravel(), minlength=65536)
        if dual:
            band += np.bincount(diff[seam_band(args, poses[8], focal)].ravel(), minlength=65536)
        frames.append(dict(output=i, source_frame=args.start_frame + i,
                           pose_deg=angle, mean_abs=float(diff.mean())))
    seam = None
    if dual:
        delta = np.vstack(differences)
        seam = {name: dict(mismatches=int(np.count_nonzero(values)), max_abs=float(values.max()))
                for name, values in zip(CHANNELS, delta.T, strict=True)}
    return dict(version=s.__version__, pixel_revision=s.pixel_revision, frames=len(frames),
                layout=args.layout, proxy=args.proxy, start_frame=args.start_frame,
                width=args.width, height=args.height, yaw=args.yaw, pitch=args.pitch,
                roll=args.roll, fov=args.fov,
                orientation=None if args.stabilization == "camera" else args.orientation,
                backend=args.backend, interpolation=args.interpolation,
                stabilization=args.stabilization, codes=summary(counts), seam_band=summary(band),
                seam=seam, worst_pose_deg=max(row["pose_deg"] for row in frames), per_frame=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--layout", choices=("insta", "max_eac"), default="insta")
    parser.add_argument("--proxy", action="store_true")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--interpolation", choices=("cubic", "reframe"), default="reframe")
    parser.add_argument("--orientation", choices=("native", "reframe"), default="reframe")
    parser.add_argument("--stabilization", choices=("camera", "world", "camera_heading", "fpv"),
                        default="camera")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    for name, default in (("yaw", 90), ("pitch", 0), ("roll", 0), ("fov", 50)):
        parser.add_argument("--" + name, type=float, default=default)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args), allow_nan=False))
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, OverflowError, AttributeError):
        parser.error("check fixture environment, trace format and installed diagnostic wheel")


if __name__ == "__main__":
    main()
