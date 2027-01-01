"""Compare a fixed or linearly moving view with a local pre-encoder fork trace.

Set SISU360_ORIGINAL (also SISU360_PROXY for --proxy) or SISU360_MAX for
--layout max_eac. Provide SISU360_TRACE or use --diagnostic to capture a
new trace in a temporary directory. Supply --frames from the intended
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
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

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


PROJECTIONS = {"rectilinear": 145, "panini": 175, "fisheye": 220, "stereographic": 340}


def trajectory(args):
    """Sample unwrapped Euler angles and horizontal FOV at output frame centres."""
    start = numeric([args.yaw, args.pitch, args.roll, args.fov], (4,))
    end = start if args.end_view is None else numeric(args.end_view, (4,))
    require(args.end_view is None or args.frames > 1, "moving view needs multiple frames")
    require(all(5 <= fov <= PROJECTIONS[args.projection] for fov in (start[3], end[3])),
            "FOV outside projection limits")
    aims = []
    for yaw, pitch, roll, fov in np.linspace(start, end, num=args.frames):
        half = math.radians(fov) / 2
        if args.projection == "rectilinear":
            span = math.tan(half)
        elif args.projection == "fisheye":
            span = half
        else:
            span = 2 * math.tan(half / 2)
        aims.append(SimpleNamespace(yaw=float(yaw), pitch=float(pitch), roll=float(roll),
                                    fov=float(fov), focal=args.width / (2 * span)))
    return aims


def seam_band(args, middle, focal):
    # Reference front-lens middle row, pixel centres and 0.0349 rad blend.
    # Work in strips to avoid several full-resolution floating-point maps.
    mask = np.empty((args.height, args.width), dtype=bool)
    x = (np.arange(args.width) - (args.width - 1) / 2) / focal
    for start in range(0, args.height, 64):
        rows = slice(start, min(start + 64, args.height))
        y = (np.arange(rows.start, rows.stop)[:, None] - (args.height - 1) / 2) / focal
        if args.projection == "rectilinear":
            u, v, w = x, y, 1
        elif args.projection == "fisheye":
            radius = np.hypot(x, y)
            angle = np.minimum(radius, np.pi)
            scale = np.divide(np.sin(angle), radius, out=np.ones_like(angle), where=radius > 0)
            u, v, w = x * scale, y * scale, np.cos(angle)
        else:
            u, v = x, y
            w = 1 - (x*x if args.projection == "panini" else x*x + y*y) / 4
        z = middle[2, 0] * u + middle[2, 1] * v + middle[2, 2] * w
        mask[rows] = np.abs(z) <= math.sin(.0349) * np.sqrt(u*u + v*v + w*w)
    return mask


CHANNELS = ("choice", "apart", "y", "cb", "cr")


def check_trace(args, info, folder, aims, *, chart_interval=None):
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
    expected = {f"pose-{i}-0.json" for i in range(args.frames)}
    expected.update(f"frame-{i}.rgb48le" for i in range(args.frames))
    require({p.name for p in folder.iterdir() if p.suffix in (".json", ".rgb48le")} == expected,
            "missing, extra or multipart trace files")
    rows = []
    for i, aim in enumerate(aims):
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
        require(view["projection"] == args.projection
                and view["centre_x"] == (args.width - 1) / 2 and view["centre_y"] == (args.height - 1) / 2
                and math.isclose(view["focal"], aim.focal), "view dimensions, projection or FOV mismatch")
        rotation = rotations(view["world_from_view"], (9,))[0]
        require(np.allclose(rotation, view_key(aim), atol=1e-8, rtol=0), "view angle mismatch")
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
    return dict(samples=count, mean_abs=float(histogram @ np.arange(histogram.size)) / count,
                p95_abs=int(histogram.cumsum().searchsorted((95 * count + 99) // 100)),
                max_abs=int(np.flatnonzero(histogram)[-1]))


def shot_spec(args, original, rate, aims):
    """Match one source sample per output. Key every view to avoid easing or unwrap ambiguity."""
    def key(i, value):
        return dict(frame=i, value=value, ease="linear")

    spec = dict(version=1, recording=str(original), duration_frames=args.frames, sound="none",
                width=args.width, height=args.height,
                frame_rate=dict(frames=rate.numerator, seconds=rate.denominator),
                reference_frame=args.stabilization, projection=args.projection,
                source_time_s=[key(i, float((args.start_frame+i)/rate)) for i in (0, args.frames)],
                virtual_shutter_angle_deg=[key(0, 0)])
    if args.layout == "insta":
        spec["lens_profile"] = "bare"
    for field in ("yaw", "pitch", "roll", "fov"):
        name = "horizontal_fov_deg" if field == "fov" else field + "_deg"
        spec[name] = [key(i, getattr(aim, field)) for i, aim in enumerate(aims)]
    return spec


def export_trace(args, original, info, folder, aims):
    require(info.motion_step_pts > 0 and info.num > 0 and info.den > 0, "missing CFR clock")
    rate = Fraction(info.den, info.num * info.motion_step_pts)
    spec = shot_spec(args, Path(original).resolve(strict=True), rate, aims)
    destination = folder.parent / "export.mov"
    folder.mkdir()
    env = dict(os.environ, REFRAME360_RAW_DIR=str(folder), REFRAME360_RAW_RGB="1")
    command = [args.diagnostic, "shot-preview" if args.proxy else "clip-export", "-",
               "--decoder", "software", "--color-grade", "none"]
    if not args.proxy:
        command.append("--strip-metadata")
    result = subprocess.run([*command, "-o", destination], capture_output=True, timeout=600,
                            env=env, input=json.dumps(spec, allow_nan=False).encode())
    require(result.returncode == 0 and destination.is_file(), "local diagnostic export failed")


def compare(args):
    dual = args.layout == "insta"
    require(1 <= args.frames <= 360 and args.start_frame >= 0, "invalid trace range")
    require(not args.continuous_seam or (dual and args.start_frame > 0),
            "continuous seam control requires a later dual-lens window")
    require(dual or not args.proxy, "MAX proxy comparison is unavailable")
    require(all(16 <= n <= 7680 and n % 2 == 0 for n in (args.width, args.height))
            and args.width * args.height * args.frames * 6 <= 512 * 1024**2,
            "invalid dimensions or trace larger than diagnostic budget")
    aims = trajectory(args)
    original = os.environ["SISU360_ORIGINAL" if dual else "SISU360_MAX"]
    proxy = os.environ["SISU360_PROXY"] if args.proxy else ""
    require(original and (not args.proxy or proxy), "empty fixture variable")
    options = {} if args.stabilization == "camera" else {"orientation": args.orientation}
    if dual and args.start_frame and not args.continuous_seam:
        # A fresh shot has no preceding seam estimates. Keep the original IMU
        # clock and reset the recursive colour and displacement filter only.
        info = s.inspect(original, proxy=proxy, lens="bare", motion=True)
        require(info.motion_step_pts > 0 and args.start_frame + args.frames <= info.motion_frames,
                "shot outside motion timeline")
        options["seam_reset_pts"] = info.start_pts + args.start_frame * info.motion_step_pts
    with s.open(original, proxy=proxy, lens="bare" if dual else "auto", motion=True,
                seam="reframe" if dual else "fixed", backend=args.backend, **options) as src:
        if "seam_reset_pts" in options:
            require(src.info.seam_reset_pts == src.info.start_pts + args.start_frame * src.info.motion_step_pts,
                    "shot reset PTS mismatch")
        if args.diagnostic:
            with TemporaryDirectory() as temp:
                folder = Path(temp) / "trace"
                export_trace(args, original, src.info, folder, aims)
                return compare_sequence(args, src, folder, aims)
        folder = os.environ["SISU360_TRACE"]
        require(folder, "empty trace variable")
        return compare_sequence(args, src, Path(folder), aims)


def frame_error(diff, histogram):
    """Count a pixel as equal only when all three channel codes match."""
    histogram += np.bincount(diff.ravel(), minlength=histogram.size)
    total = diff.shape[0] * diff.shape[1]
    return dict(exact_pixels=total - int(np.count_nonzero(diff.any(axis=2))),
                max_abs=int(diff.max()), mean_abs=float(diff.mean()))


def compare_sequence(args, src, folder, aims, *, chart_interval=None, observe=None):
    """Compare identical native instants. Only generated charts supply their own CFR clock."""
    dual = args.layout == "insta"
    counts, band = np.zeros((2, 65536), dtype=np.int64)
    check_8bit = getattr(args, "check_8bit", False)
    counts8 = np.zeros(256, dtype=np.int64)
    differences = []
    frames = []
    info = src.info
    rows = check_trace(args, info, folder, aims, chart_interval=chart_interval)
    for i, (pts, rgb, poses, bins) in enumerate(rows):
        frame = src.seek_pts(pts) if i == 0 and args.start_frame else src.next()
        require(frame is not None and frame.pts == pts and frame.time_base == (info.num, info.den),
                "source PTS mismatch or premature EOF")
        aim = aims[i]
        settings = dict(yaw=aim.yaw, pitch=aim.pitch, roll=aim.roll, fov=aim.fov,
                        projection=args.projection, interpolation=args.interpolation,
                        stabilization=args.stabilization)
        view = s.View(args.width, args.height, bits=16, **settings)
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
        error = frame_error(diff, counts)
        if dual:
            band += np.bincount(diff[seam_band(args, poses[8], aim.focal)].ravel(), minlength=65536)
        if check_8bit:
            # Render the public 8-bit path on the same decoded instant. Only the
            # fork's RGB48 is rounded to a byte here. Widen before adding 128.
            bgr8 = frame.render(s.View(args.width, args.height, bits=8, **settings))
            require(bgr8.shape == actual.shape and bgr8.dtype == np.uint8,
                    "invalid 8-bit rendered frame")
            ref8 = (reference.astype(np.int32) + 128) // 257
            error["bgr8"] = frame_error(np.abs(bgr8 - ref8), counts8)
        frames.append(dict(output=i, source_frame=args.start_frame + i,
                           pose_deg=angle, **error))
    total = len(frames) * args.width * args.height
    pixels = dict(total=total, exact=sum(row["exact_pixels"] for row in frames))
    bgr8_report = None
    if check_8bit:
        exact = sum(row["bgr8"]["exact_pixels"] for row in frames)
        bgr8_report = dict(codes=summary(counts8), pixels=dict(total=total, exact=exact))
    seam = None
    if dual:
        delta = np.vstack(differences)
        seam = {name: dict(mismatches=int(np.count_nonzero(values)), max_abs=float(values.max()))
                for name, values in zip(CHANNELS, delta.T, strict=True)}
    history = None
    if dual:
        history = "source" if info.seam_reset_pts is None else "shot"
    return dict(version=s.__version__, pixel_revision=s.pixel_revision, frames=len(frames),
                seam_history=history, pixels=pixels, bgr8=bgr8_report,
                layout=args.layout, proxy=args.proxy, start_frame=args.start_frame,
                width=args.width, height=args.height, yaw=args.yaw, pitch=args.pitch,
                roll=args.roll, fov=args.fov, projection=args.projection, end_view=args.end_view,
                orientation=None if args.stabilization == "camera" else args.orientation,
                backend=args.backend, interpolation=args.interpolation,
                stabilization=args.stabilization, codes=summary(counts), seam_band=summary(band),
                seam=seam, worst_pose_deg=max(row["pose_deg"] for row in frames), per_frame=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--check-8bit", action="store_true",
                        help="also test native BGR8 against rounded pre-encoder RGB48")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--continuous-seam", action="store_true",
                        help="negative control for later X4 shots, warm the seam from source start")
    parser.add_argument("--layout", choices=("insta", "max_eac"), default="insta")
    parser.add_argument("--proxy", action="store_true")
    parser.add_argument("--diagnostic", help="capture a fresh trace with this local instrumented binary")
    parser.add_argument("--projection", choices=tuple(PROJECTIONS), default="rectilinear")
    parser.add_argument("--end-view", type=float, nargs=4, metavar=("YAW", "PITCH", "ROLL", "FOV"),
                        help="last frame, linear degrees from the start, angles are unwrapped")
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
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, OverflowError, AttributeError,
            subprocess.SubprocessError):
        parser.error("check fixture environment, trace format and installed diagnostic wheel")


if __name__ == "__main__":
    main()
