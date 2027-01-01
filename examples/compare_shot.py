"""Compare a nearest-frame Sisu360 shot with a local, pinned diagnostic fork.

Authorize the recording and confirm bare X4 optics before using the respective
fixture variables. All trace and export files are temporary and stay local.
"""

import argparse
from fractions import Fraction
from itertools import groupby
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import sisu360 as s

from compare_fork import (Mismatch, PROJECTIONS, check_export, compare_prores,
                          ffmpeg, integer_fields, numeric, probe_output,
                          require, rotations, video_tool, view_key, worst_angle)


def shot_settings(args, path, source_rate, bits):
    spec = s.ShotSpec()
    spec.width, spec.height, spec.duration_frames = args.width, args.height, args.frames
    spec.bits, spec.stabilization, spec.projection = bits, args.stabilization, args.projection
    rate = args.rate or source_rate
    spec.fps_num, spec.fps_den = rate.numerator, rate.denominator
    end = args.frames - 1
    args.source_bounds = (args.start / float(source_rate),
                          (args.start + args.advance * (end - args.freeze)) / float(source_rate))
    payload = dict(version=1, recording=str(path), sound="none", duration_frames=args.frames,
                   width=args.width, height=args.height, reference_frame=args.stabilization,
                   projection=args.projection,
                   frame_rate=dict(frames=rate.numerator, seconds=rate.denominator))
    if args.layout == "insta":
        payload["lens_profile"] = "bare"
    time = [(0, args.source_bounds[0]), (end, args.source_bounds[1])]
    if args.freeze:
        time.insert(1, (args.freeze, args.source_bounds[0]))
    knots = [(0, args.yaw, args.pitch, getattr(args, "roll", 0), args.fov),
             *getattr(args, "interior_key", []),
             (end, args.end_yaw, args.end_pitch, getattr(args, "end_roll", 0), args.end_fov)]
    require(all(a[0] < b[0] for a, b in zip(knots, knots[1:])),
            "interior keys must increase between the first and last frame")
    keys = {name: [(v[0], v[i]) for v in knots]
            for i, name in enumerate(("yaw_deg", "pitch_deg", "roll_deg", "horizontal_fov_deg"), 1)}
    keys.update(source_time_s=time, virtual_shutter_angle_deg=[(0, args.shutter), (end, args.end_shutter)])
    for name, points in keys.items():
        ease = "linear" if name in ("source_time_s", "virtual_shutter_angle_deg") else args.ease
        setattr(spec, name, [s.ShotKey(i, v, ease) for i, v in points])
        payload[name] = [dict(frame=i, value=v, ease=ease) for i, v in points]
    return spec, payload


def trace_rows(folder, count):
    results = [[] for _ in range(count)]
    for path in folder.glob("pose-*.json"):
        match = re.fullmatch(r"pose-(\d+)-(\d+)\.json", path.name)
        require(match, "invalid pose trace name")
        output, index = map(int, match.groups())
        require(output < count and index < 64, "invalid pose trace number")
        results[output].append((index, path))
    for parts in results:
        parts.sort()
        require(parts and all(index == i for i, (index, _) in enumerate(parts)),
                "non-contiguous exposure trace")
    return results


def compare_images(args, folder, shot, byte_shot, observe=None):
    info = shot.info
    rate = Fraction(info.den, info.num * info.motion_step_pts)
    rows = trace_rows(folder, args.frames)
    previous = None
    samples = groups = new_sources = pixels = pixels16 = pixels8 = maximum = checked_times = 0
    worst = 0.
    replay = []
    for output, parts in enumerate(rows):
        plan = shot.samples(output)
        exposures = [(index, list(group)) for index, group in groupby(plan, key=lambda a: a.source_frame)]
        require(len(exposures) == len(parts), f"exposure count mismatch at output {output}")
        data = []
        digests = []
        for (index, path), (source, sample) in zip(parts, exposures, strict=True):
            doc = json.loads(path.read_bytes())
            require(integer_fields(doc, output=output, part=index, source_frame=source,
                                   decode_px=info.height // info.reframe_divisor,
                                   source_lens_px=info.height)
                    and doc["source_rate_num"] * rate.denominator
                    == doc["source_rate_den"] * rate.numerator
                    and doc["last_part"] is (index == len(parts) - 1)
                    and doc["new_source"] is (source != previous),
                    f"source selection mismatch at output {output}, part {index}")
            require(len(doc["views"]) == len(sample),
                    f"shutter sample count mismatch at output {output}, part {index}")
            previous = source
            new_sources += doc["new_source"]
            samples += len(sample)
            camera = rotations(doc["camera_from_world"], (306,)).reshape(2, 17, 3, 3)
            poses = []
            for view, selected in zip(doc["views"], sample, strict=True):
                v = selected.view
                half = math.radians(v.fov) / 2
                span = (math.tan(half) if v.projection == "rectilinear" else half
                        if v.projection == "fisheye" else 2 * math.tan(half / 2))
                require(view["projection"] == v.projection
                        and view["centre_x"] == (v.width - 1) / 2
                        and view["centre_y"] == (v.height - 1) / 2
                        and math.isclose(view["focal"], v.width / (2 * span), rel_tol=1e-12),
                        f"projection or field of view mismatch at output {output}, part {index}")
                rotation = rotations(view["world_from_view"], (9,))[0]
                require(np.allclose(rotation, view_key(v), atol=1e-12, rtol=0),
                        f"aim mismatch at output {output}, part {index}")
                poses.append(camera @ rotation)
            data.append((source, doc, poses))
            digest = (folder / f"source-{output}-{index}.sha256").read_text(encoding="ascii").strip()
            require(bool(re.fullmatch(r"[a-fA-F0-9]{64}", digest)), "invalid source digest")
            digests.append(bytes.fromhex(digest))
        actual, trace = shot._verify(output, digests)
        groups += len(trace)
        for part, (source, doc, poses) in zip(trace, data, strict=True):
            require(part["pts"] == info.start_pts + source * info.motion_step_pts,
                    f"source PTS mismatch at output {output}")
            if info.layout == "insta":
                for field, shape in (("sensor_s", (2,)), ("exposure_s", (2,)), ("readout_s", ())):
                    require(np.allclose(numeric(part[field], shape), numeric(doc[field], shape),
                                        atol=1e-9, rtol=0),
                            f"X4 {field} mismatch at output {output}")
                bins = [[b[k] for k in ("choice", "apart", "y", "cb", "cr")] for b in doc["seam"]]
                require(np.array_equal(numeric(part["seam"], (600,)).reshape(120, 5),
                                       numeric(bins, (120, 5))),
                        f"seam mismatch at output {output}")
                checked_times += 1
            actual_poses = numeric(part["poses"], (len(poses) * 306,)).reshape(-1, 2, 17, 3, 3)
            error = max(worst_angle(actual_pose, expected_pose.reshape(34, 3, 3))
                        for actual_pose, expected_pose in zip(actual_poses, poses, strict=True))
            require(error <= 1e-7, f"pose mismatch at output {output}")
            worst = max(worst, error)
        rgb = (folder / f"frame-{output}.rgb48le").read_bytes()
        shape = (args.height, args.width, 3)
        require(len(rgb) == args.height * args.width * 6, "invalid RGB48 trace size")
        expected = np.frombuffer(rgb, "<u2").reshape(shape)[..., ::-1]
        pixels += args.height * args.width
        pixels16 += int(np.count_nonzero(np.any(actual != expected, axis=-1)))
        expected8 = (expected.astype(np.uint32) + 128) // 257
        pixels8 += int(np.count_nonzero(np.any(byte_shot.render(output) != expected8, axis=-1)))
        maximum = max(maximum, int(np.abs(actual.astype(np.int32) - expected).max()))
        if args.replay and output in {0, args.frames // 2, args.frames - 1}:
            replay.append((output, actual))
        if observe:
            observe(actual, None)
    for index, expected in reversed(replay):
        require(np.array_equal(shot.render(index), expected), f"out-of-order mismatch at output {index}")
    return dict(frames=args.frames, samples=samples, exposure_groups=groups, new_sources=new_sources,
                x4_clock_checks=checked_times, max_pose_deg=worst, pixels=pixels,
                differing_rgb48=pixels16, differing_bgr8=pixels8, max_rgb48_code=maximum,
                replayed=len(replay))


def compare(args):
    require(2 <= args.frames <= 360 and 0 <= args.freeze < args.frames - 1
            and 16 <= args.width <= 7680 and 16 <= args.height <= 7680
            and args.width % 2 == args.height % 2 == 0
            and args.frames * args.width * args.height * 6 <= 512 * 1024**2,
            "invalid shot dimensions or diagnostic budget")
    require(not args.proxy or args.layout == "insta" and max(args.width, args.height) <= 960,
            "shot-preview requires X4 and limits the longer side to 960 pixels")
    require(math.isfinite(args.start) and args.start >= 0
            and math.isfinite(args.advance) and args.advance >= 0,
            "invalid source time or advance")
    original = os.environ.get("SISU360_ORIGINAL" if args.layout == "insta" else "SISU360_MAX")
    proxy = os.environ.get("SISU360_PROXY") if args.proxy else ""
    require(original and (not args.proxy or proxy), "missing authorized fixture")
    original = Path(original).resolve(strict=True)
    source = Path(proxy).resolve(strict=True) if proxy else original
    require(not proxy or not source.samefile(original), "preview requires a distinct companion")
    lens = "bare" if args.layout == "insta" else "auto"
    info = s.inspect(original, lens=lens, proxy=proxy, motion=True, orientation="reframe")
    require(info.motion_step_pts > 0, "missing source clock")
    source_rate = Fraction(info.den, info.num * info.motion_step_pts)
    rate = args.rate or source_rate
    spec, payload = shot_settings(args, original, source_rate, 16)
    shot = s.open_shot(original, spec, backend=args.backend, lens=lens, proxy=proxy)
    spec.bits = 8
    byte_shot = s.open_shot(original, spec, backend=args.backend, lens=lens, proxy=proxy)
    with TemporaryDirectory() as root:
        dest = Path(root) / "export.mov"
        folder = Path(root) / "trace"
        folder.mkdir()
        env = dict(os.environ, REFRAME360_RAW_DIR=str(folder), REFRAME360_RAW_RGB="1",
                   REFRAME360_RAW_SOURCE="1")
        env.pop("REFRAME360_INTERPOLATOR", None)
        env.pop("DEVENV_STATE", None)
        binary = shutil.which(video_tool(args, "ffmpeg"))
        require(binary, "cannot find FFmpeg")
        env["FFMPEG"] = str(Path(binary).absolute())
        cmd = [args.diagnostic, "shot-preview" if args.proxy else "clip-export", "-",
               "--decoder", "software", "--color-grade", "none", "-o", str(dest)]
        if not args.proxy:
            cmd.append("--strip-metadata")
        run = subprocess.run(cmd, input=json.dumps(payload, allow_nan=False).encode(), env=env,
                             capture_output=True, timeout=600)
        require(run.returncode == 0 and dest.is_file(), "local diagnostic export failed")
        args.allow_vfi_fallback = True
        color = check_export(args, run.stdout, source, dest, rate)
        if args.check_export:
            version = ffmpeg(env["FFMPEG"], "version", "-version").split()
            require(len(version) >= 3 and version[:2] == [b"ffmpeg", b"version"]
                    and version[2].removeprefix(b"n").split(b"-")[0].split(b".")[:2] == [b"9", b"1"],
                    "export comparison requires FFmpeg 9.1")
            tags = {"Rec.709": ("bt709", "bt709"), "HLG": ("bt2020", "arib-std-b67"),
                    "I-Log": (None, None), "X3 LOG": (None, None)}.get(color)
            require(tags is not None, "unknown reference recording color")
            tick = probe_output(args, dest, rate, tags=tags)
            export = SimpleNamespace(tool=env["FFMPEG"], rate=rate, path=dest, tick=tick, tags=tags)
            return compare_prores(args, folder, export,
                                  lambda sink: compare_images(args, folder, shot, byte_shot, sink))
        probe_output(args, dest, rate)
        return compare_images(args, folder, shot, byte_shot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", required=True)
    parser.add_argument("--layout", choices=("insta", "max_eac"), default="insta")
    parser.add_argument("--backend", choices=("cpu", "cuda", "nvdec"), default="cpu")
    parser.add_argument("--proxy", action="store_true")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=144)
    parser.add_argument("--start", type=float, default=7.5, help="first source frame position")
    parser.add_argument("--advance", type=float, default=1, help="source frames per output frame")
    parser.add_argument("--freeze", type=int, default=0, help="frames to hold before advancing")
    parser.add_argument("--rate", type=Fraction, help="override output frame rate")
    parser.add_argument("--stabilization", choices=("camera", "world", "camera_heading", "fpv"),
                        default="camera_heading")
    parser.add_argument("--projection", choices=PROJECTIONS, default="rectilinear")
    parser.add_argument("--ease", choices=("linear", "smooth"), default="linear")
    parser.add_argument("--interior-key", type=float, nargs=5, action="append", default=[],
                        metavar=("FRAME", "YAW", "PITCH", "ROLL", "FOV"))
    for option, default in (("fov", 75), ("end-fov", 90), ("yaw", 68), ("end-yaw", 116),
                            ("pitch", -3), ("end-pitch", 7), ("roll", 0), ("end-roll", 0),
                            ("shutter", 180), ("end-shutter", 180)):
        parser.add_argument(f"--{option}", type=float, default=default)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--check-export", action="store_true")
    try:
        args = parser.parse_args()
        report = compare(args)
        print(json.dumps(report, allow_nan=False))
        return int(bool(report["differing_rgb48"] or report["differing_bgr8"]
                        or "export" in report and report["export"]["exact"] != args.frames))
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError):
        parser.error("check fixture environment, shot settings, installed wheel and diagnostic build")


if __name__ == "__main__":
    raise SystemExit(main())
