"""Time delivery of a moving X4 or MAX preview to a host image consumer."""

import argparse
from fractions import Fraction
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


def capture(args, original, options, start_pts, step, *, trace=None):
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
            if trace is None:
                ok, image = camera.retrieve(yaw=yaw)
                require(ok and image.shape == (args.height, args.width, 3), "missing live image")
                after = perf_counter()
                if not index:
                    first = after - start
                latencies.append(after - before)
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
                        f"live RGB48 preview differs from pinned pixels at output {index}")
                require(np.array_equal(camera.retrieve(yaw=yaw)[1],
                                       (expected.astype(np.uint32) + 128) // 257),
                        f"live BGR8 preview differs from pinned pixels at output {index}")
        decoded = camera.decoded
    if trace is None:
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
    document = json.dumps(payload, allow_nan=False).encode()
    decoder = shutil.which(os.environ.get("FFMPEG", "ffmpeg"))
    require(decoder, "cannot find FFmpeg")
    env = dict(os.environ, FFMPEG=str(Path(decoder).resolve()))
    for key in ("REFRAME360_RAW_DIR", "REFRAME360_RAW_RGB", "REFRAME360_RAW_SOURCE",
                "REFRAME360_INTERPOLATOR", "DEVENV_STATE"):
        env.pop(key, None)
    with TemporaryDirectory() as work:
        folder = Path(work)
        reference(args, dict(env, REFRAME360_RAW_DIR=work, REFRAME360_RAW_RGB="1"),
                  document, source, folder / "check.mp4", diagnostic=True)
        differing_rgb48 = capture(args, original, options, pts, step, trace=folder)
    for index in range(args.repeat):
        with TemporaryDirectory() as work:
            jobs = (("reference", reference, (args, env, document, source, Path(work) / "preview.mp4")),
                    ("capture", capture, (args, original, options, pts, step)))
            row = dict(pair=index + 1, backend=args.backend, input=args.input,
                       width=args.width, height=args.height,
                       exact_frames=args.frames, differing_rgb48_pixels=differing_rgb48,
                       comparison="bgr8" if args.bgr8_only else "bgr8+rgb48")
            for name, run, params in jobs if index % 2 == 0 else reversed(jobs):
                row[name] = measure(run, *params) if args.host_load else run(*params)
            print(json.dumps(row, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(width=960, height=540, pitch=-5, end_pitch=-5, fov=90,
                        end_fov=90, yaw=68, layout="insta", stabilization="world",
                        projection="stereographic", rate=None, ease="linear",
                        freeze=0, shutter=0, end_shutter=0, advance=1)
    parser.add_argument("--reference", required=True, help="plain pinned reframe360 executable")
    parser.add_argument("--diagnostic", required=True, help="pinned fork with raw exposure trace")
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
