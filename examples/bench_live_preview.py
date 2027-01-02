"""Time delivery of a moving X4 or MAX preview to a host image consumer."""

import argparse
from contextlib import nullcontext
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2 as cv
import numpy as np
import sisu360 as s

from compare_fork import Mismatch, require, same_file
from compare_shot import shot_settings
from host_load import measure
from shot_cache import checksum, save_reference


def reference(args, env, payload, source, output, *, diagnostic=False):
    tool = args.diagnostic if diagnostic else args.reference
    cmd = [tool, "shot-preview", "-", "--decoder", "nvdec", "--encoder", "nvenc",
           "--color-grade", "rec709", "-o", str(output)]
    if not args.proxy:
        cmd.append("--original")
    start = perf_counter()
    run = subprocess.run(cmd, input=payload, env=env, capture_output=True, timeout=120)
    require(run.returncode == 0 and output.is_file(), "pinned preview failed")
    result = json.loads(run.stdout)
    require(same_file(source, result.get("rendered_from")) and result["is_preview"]
            and result["source_quality"] == ("proxy" if args.proxy else "original")
            and result["validation"]["valid"]
            and result["width"] == args.width and result["height"] == args.height
            and result["validation"]["recorded_colour"] == "Rec.709",
            "pinned preview selected different material or colour")
    require(result.get("decoder") == "nvdec" and result.get("encoder") == "h264_nvenc",
            "pinned preview selected different codecs")
    if diagnostic:
        return
    player = cv.VideoCapture(str(output))
    try:
        require(player.isOpened(), "OpenCV could not open the preview")
        for index in range(args.frames):
            ok, image = player.read()
            require(ok and image.shape == (args.height, args.width, 3), "incomplete encoded preview")
            if not index:
                first = perf_counter() - start
    finally:
        player.release()
    return dict(first_s=first, total_s=perf_counter() - start)


def steady_latency(latencies, interval):
    # Opening and the first seek have a separate time-to-first-image metric.
    frames = latencies[1:]
    p50, p95, p99 = np.percentile(frames, [50, 95, 99])
    return dict(p50_s=float(p50), p95_s=float(p95), p99_s=float(p99), max_s=max(frames),
                frame_interval_s=interval, frames=len(frames),
                over_interval=sum(t > interval for t in frames))


def preview_entry(root, payload, original, source, kind):
    # A local read-only mount may change paths, timestamps and file IDs.
    # Select a candidate by settings and file samples. Check every rendered
    # pixel separately before timing the capture loop.
    def fingerprint(path):
        size = path.stat().st_size
        with path.open("rb") as stream:
            head = stream.read(65536)
            stream.seek(max(0, size - 65536))
            return size, hashlib.sha256(head + stream.read(65536)).hexdigest()

    key = ["preview-v1", "9695556", kind, dict(payload, recording=None),
           fingerprint(original), fingerprint(source) if original != source else None]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return root / (digest + ".sisu360-reference")


def preview_row(index, wide, narrow, shape):
    require(isinstance(wide, np.ndarray) and isinstance(narrow, np.ndarray)
            and wide.shape == narrow.shape == shape and wide.dtype == "<u2" and narrow.dtype == "u1",
            "wrong preview size or depth")
    return dict(source=index, bgr16=checksum(wide), bgr8=checksum(narrow))


def capture(args, original, options, start_pts, step, *, trace=None, rows=None):
    start = perf_counter()
    view = s.View(args.width, args.height, pitch=args.pitch, fov=args.fov,
                  projection=args.projection, stabilization=args.stabilization,
                  interpolation="reframe")
    latencies = []
    differing_rgb48 = 0
    with s.VideoCapture(original, backend=args.backend, view=view, **options) as camera:
        for index in range(args.frames):
            before = perf_counter()
            pts = start_pts + step * index
            ready = camera.grab() if index else camera.seek_pts(pts)
            require(ready and camera.pts == pts, "in-process preview selected a different PTS")
            yaw = args.yaw + index * 2
            if trace is None and rows is None:
                ok, image = camera.retrieve(yaw=yaw)
                require(ok and image.shape == (args.height, args.width, 3), "missing live image")
                after = perf_counter()
                if not index:
                    first = after - start
                latencies.append(after - before)
            elif trace is None:
                wide = camera.retrieve(yaw=yaw, bits=16)[1]
                narrow = camera.retrieve(yaw=yaw)[1]
                actual = preview_row(args.start + index, wide, narrow, (args.height, args.width, 3))
                require(actual == rows[index], f"preview checksum differs at output {index}")
            else:
                meta = json.loads((trace / f"pose-{index}-0.json").read_bytes())
                require(meta["source_frame"] == args.start + index and meta["last_part"],
                        "pinned preview selected different input timing")
                raw = np.fromfile(trace / f"frame-{index}.rgb48le", dtype="<u2")
                expected = raw.reshape(args.height, args.width, 3)[..., ::-1]
                high = camera.retrieve(yaw=yaw, bits=16)[1]
                changed = np.count_nonzero(np.any(high != expected, axis=-1))
                differing_rgb48 += int(changed)
                require(args.bgr8_only or not changed,
                        f"live RGB48 preview differs at output {index} (differing pixels = {changed})")
                expected8 = ((expected.astype(np.uint32) + 128) // 257).astype("u1")
                image = camera.retrieve(yaw=yaw)[1]
                if not np.array_equal(image, expected8):
                    count = np.count_nonzero(np.any(image != expected8, axis=-1))
                    raise Mismatch(f"live BGR8 preview differs at output {index} (differing pixels = {count})")
                if rows is not None:
                    rows.append(preview_row(meta["source_frame"], expected, expected8,
                                            (args.height, args.width, 3)))
        decoded = camera.decoded
    if trace is None and rows is None:
        return dict(first_s=first, total_s=perf_counter() - start,
                    p95_frame_s=float(np.percentile(latencies, 95)), decoded_tracks=decoded,
                    steady=steady_latency(latencies, args.interval))
    return differing_rgb48


def preview_input(args):
    args.proxy = args.input == "x4-proxy"
    args.layout = "max_eac" if args.input == "max-original" else "insta"
    variable = "SISU360_MAX" if args.layout == "max_eac" else "SISU360_ORIGINAL"
    original = Path(os.environ[variable]).resolve(strict=True)
    options = dict(motion=True, orientation="reframe")
    if args.layout == "insta":
        options.update(lens="bare", seam="reframe")
    if args.proxy:
        proxy = Path(os.environ["SISU360_PROXY"]).resolve(strict=True)
        require(not original.samefile(proxy), "expected a matching distinct LRV")
        options.update(proxy=proxy)
    return original, options


def fork_environment():
    decoder = shutil.which(os.environ.get("FFMPEG", "ffmpeg"))
    require(decoder, "cannot find FFmpeg")
    env = dict(os.environ, FFMPEG=str(Path(decoder).resolve()))
    for key in ("REFRAME360_RAW_DIR", "REFRAME360_RAW_RGB", "REFRAME360_RAW_SOURCE",
                "REFRAME360_INTERPOLATOR", "DEVENV_STATE"):
        env.pop(key, None)
    return env


def raw_preview(args, env, document, source, folder):
    trace = folder / "trace"
    trace.mkdir()
    reference(args, dict(env, REFRAME360_RAW_DIR=str(trace), REFRAME360_RAW_RGB="1"),
              document, source, folder / "check.mp4", diagnostic=True)
    return trace


def check_cached_preview(args, original, options, pts, step, payload, source, entry):
    require(entry.is_dir(), "missing preview reference for this fixture and settings")
    rows = json.loads((entry / "frames.json").read_bytes())
    require(isinstance(rows, list) and len(rows) == args.frames, "invalid preview reference length")
    try:
        capture(args, original, options, pts, step, rows=rows)
        return
    except Mismatch as failure:
        reason = str(failure)

    trace = entry / "trace"
    stored = trace.is_dir()
    if not stored and not args.diagnostic:
        raise Mismatch(f"{reason}, supply --diagnostic to repeat the comparison")
    label = "stored trace" if stored else "regenerated trace"
    # Restart at the same cut with a fresh camera and seam history.
    try:
        with nullcontext() if stored else TemporaryDirectory() as work:
            if not stored:
                document = json.dumps(payload, allow_nan=False).encode()
                trace = raw_preview(args, fork_environment(), document, source, Path(work))
            capture(args, original, options, pts, step, trace=trace)
    except Mismatch as error:
        raise Mismatch(f"{reason}, {label} reported {error}") from None
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError):
        raise Mismatch(f"{reason}, could not compare the {label}") from None
    raise Mismatch(f"{reason}, {label} matched on replay")


def check_preview(args, original, options, pts, step, payload, source):
    require(not args.keep_trace or args.save_checksums, "--keep-trace requires --save-checksums")
    root = args.save_checksums or args.capture_only
    if root is not None:
        require(not args.bgr8_only, "preview checksums require exact RGB48 and BGR8")
        entry = preview_entry(root, payload, original, source, args.input)
        if args.capture_only:
            check_cached_preview(args, original, options, pts, step, payload, source, entry)
            return 0, None, None, None
        require(not entry.exists(), "preview reference already exists, use --capture-only")
    require(args.reference and args.diagnostic, "paired timing requires --reference and --diagnostic")
    document = json.dumps(payload, allow_nan=False).encode()
    env = fork_environment()
    with TemporaryDirectory() as work:
        folder = raw_preview(args, env, document, source, Path(work))
        rows = [] if args.save_checksums else None
        changed = capture(args, original, options, pts, step, trace=folder, rows=rows)
        stored = None
        if rows is not None:
            stored = save_reference(entry, rows, folder, keep_trace=args.keep_trace)
    return changed, env, document, stored


def benchmark(args):
    require(2 <= args.frames <= 120 and args.start >= 0 and args.repeat > 0, "invalid preview range")
    require(all(16 <= n <= 960 and n % 2 == 0 for n in (args.width, args.height)),
            "preview dimensions must be even and between 16 and 960")
    require(args.frames * args.width * args.height * 6 <= 512 * 1024**2,
            "diagnostic budget exceeded")
    original, options = preview_input(args)
    source = options.get("proxy", original)
    info = s.inspect(original, **options)
    require(info.layout == args.layout, "unexpected camera layout")
    step = info.motion_step_pts
    require(step > 0 and args.start + args.frames <= info.motion_frames, "missing source coverage")
    args.interval = info.num * step / info.den
    pts = info.start_pts + args.start * step
    args.end_yaw = args.yaw + 2 * (args.frames - 1)
    if args.layout == "insta":
        options.update(seam_reset_pts=pts, reframe_divisor=s.reframe_divisor(
            info.height, [s.View(args.width, args.height, fov=args.fov, projection=args.projection)]))
    _, payload = shot_settings(args, original, Fraction(info.den, info.num * step), 16)
    differing_rgb48, env, document, stored = check_preview(args, original, options, pts, step, payload, source)
    for index in range(args.repeat):
        with nullcontext() if args.capture_only else TemporaryDirectory() as work:
            jobs = [("capture", capture, (args, original, options, pts, step))]
            if not args.capture_only:
                params = args, env, document, source, Path(work) / "preview.mp4"
                jobs.insert(0, ("reference", reference, params))
            row = dict(pair=index + 1, backend=args.backend, input=args.input,
                       reference_check="checksums" if args.capture_only else "diagnostic",
                       width=args.width, height=args.height,
                       exact_frames=args.frames, differing_rgb48_pixels=differing_rgb48,
                       comparison="bgr8" if args.bgr8_only else "bgr8+rgb48")
            if stored is not None:
                row["trace_stored"] = stored
            for name, run, params in jobs if index % 2 == 0 else reversed(jobs):
                row[name] = measure(run, *params) if args.host_load else run(*params)
            print(json.dumps(row, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(width=960, height=540, pitch=-5, end_pitch=-5, fov=90,
                        end_fov=90, yaw=68, layout="insta", stabilization="world",
                        projection="stereographic", rate=None, ease="linear",
                        freeze=0, shutter=0, end_shutter=0, advance=1)
    parser.add_argument("--reference", help="plain pinned reframe360 executable")
    parser.add_argument("--diagnostic", help="pinned fork with raw exposure trace")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save-checksums", type=Path, help="save a verified private preview in this directory")
    group.add_argument("--capture-only", type=Path, help="check saved preview hashes, then time only capture")
    parser.add_argument("--keep-trace", action="store_true",
                        help="also save raw preview diagnostics with --save-checksums if space allows")
    parser.add_argument("--input", choices=("x4-proxy", "x4-original", "max-original"),
                        default="x4-proxy", help="use only confirmed bare X4 optics")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda",
                        help="Sisu360 backend, the fork always uses NVDEC and NVENC")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--start", type=int, default=23, help="first source frame index")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--host-load", action="store_true")
    parser.add_argument("--bgr8-only", action="store_true",
                        help="time the delivered BGR8 preview after exact comparison, reporting RGB48 differences")
    try:
        benchmark(parser.parse_args())
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError):
        parser.error("check the authorized fixture, FFmpeg and installed renderers")


if __name__ == "__main__":
    main()
