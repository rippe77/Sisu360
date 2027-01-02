"""Time matched X4 previews and original-only exports against the pinned fork."""

import argparse
from contextlib import contextmanager
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter

import numpy as np
import sisu360 as s

from compare_fork import (Mismatch, check_export, decoded_hashes, delivery_options, ffmpeg,
                          probe_output, require)
from compare_shot import shot_settings
from host_load import measure

ENCODER = "h264_nvenc"
TAGS = ("bt709", "bt709")
FILTER = ("scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
          "setparams=colorspace=bt709:range=tv:color_primaries=bt709:color_trc=bt709")


def reference_delivery(args, env, payload, source, path):
    start = perf_counter()
    action = "clip-export" if args.original else "shot-preview"
    command = [args.reference, action, "-", "--decoder", args.reference_decoder,
               "--color-grade", "rec709", "--encoder", "nvenc", "-o", str(path)]
    if args.original:
        command.append("--strip-metadata")
    run = subprocess.run(command, input=json.dumps(payload, allow_nan=False).encode(),
                         env=env, capture_output=True, timeout=120)
    rendered = perf_counter()
    require(run.returncode == 0, "pinned delivery failed")
    colour = check_export(args, run.stdout, source, path, args.rate,
                          preview_start=None if args.original else 0,
                          encoder=ENCODER, decoder=args.reference_decoder)
    require(colour == "Rec.709", "timing requires a Rec.709 input")
    tick = probe_output(args, path, args.rate, tags=TAGS, encoder=ENCODER)
    return dict(total_s=perf_counter() - start, render_encode_s=rendered - start, tick=tick)


@contextmanager
def host_output(spec, mode):
    if mode == "allocate":
        yield None
        return
    target = np.empty((spec.height, spec.width, 3), dtype=np.uint16)
    if mode == "reuse":
        yield target
        return
    require(mode == "pinned", "unknown host buffer mode")
    try:
        import cv2 as cv
    except ImportError:
        raise Mismatch("pinned output requires CUDA OpenCV") from None
    try:
        cv.cuda.registerPageLocked(target)
    except (AttributeError, cv.error):
        raise Mismatch("unable to register pinned output with CUDA OpenCV") from None
    try:
        yield target
    finally:
        try:
            cv.cuda.unregisterPageLocked(target)
        except cv.error:
            raise Mismatch("unable to release pinned output with CUDA OpenCV") from None


def encode_pipe(args, env, original, proxy, spec, path, *, encoder=ENCODER, software_decode=False):
    mode = getattr(args, "host_buffer", "allocate")
    require(mode == "allocate" or not args.stage_timing, "stage timing requires allocated output")
    require(mode != "pinned" or args.backend == "cuda", "pinned output requires the CUDA renderer")
    start = perf_counter()
    shot = s.open_shot(original, spec, backend=args.backend, lens="bare",
                       proxy=proxy, preview=not args.original, prefetch=args.prefetch,
                       software_decode=software_decode)
    opened = perf_counter()
    pixel_format = "bgr48le" if args.bgr_pipe else "rgb48le"
    command = [env["FFMPEG"], "-v", "error", "-f", "rawvideo", "-pix_fmt", pixel_format,
               "-s", f"{args.width}x{args.height}", "-r", str(args.rate), "-i", "pipe:0",
               "-map", "0:v:0", "-vf", FILTER,
               *delivery_options(encoder, args.width, args.height, args.rate), str(path)]
    draw = pack = write = 0.
    stages = {}
    with host_output(spec, mode) as target, TemporaryFile(dir=path.parent) as errors, subprocess.Popen(
        command, env=env, stdin=subprocess.PIPE, stderr=errors,
    ) as process:
        try:
            for i in range(args.frames):
                before_draw = perf_counter()
                if args.stage_timing:
                    bgr, sample = shot._render_timed(i)
                    for name, seconds in sample.items():
                        stages[name] = stages.get(name, 0.) + seconds
                elif target is None:
                    bgr = shot.render(i)
                else:
                    # stdin.write consumes the entire buffer before the next draw.
                    shot.render_into(i, target)
                    bgr = target
                after_draw = perf_counter()
                pixels = np.ascontiguousarray(bgr if args.bgr_pipe else bgr[..., ::-1], dtype="<u2")
                after_pack = perf_counter()
                require(process.stdin.write(memoryview(pixels).cast("B")) == pixels.nbytes,
                        "short FFmpeg image write")
                draw += after_draw - before_draw
                pack += after_pack - after_draw
                write += perf_counter() - after_pack
            process.stdin.close()
            require(process.wait(timeout=120) == 0, "Sisu360 encode failed")
        finally:
            if process.poll() is None:
                process.kill()
    rendered = perf_counter()
    report = dict(render_encode_s=rendered - start, open_s=opened - start,
                  pipe_format=pixel_format, host_buffer=mode, draw_s=draw, pack_s=pack, write_s=write,
                  **shot._decoder_counts())
    # Faster turns can request many more views for the same shutter angle.
    counts = [len(shot.samples(i)) for i in range(args.frames)]
    report.update(shutter_samples=sum(counts), max_samples_per_frame=max(counts))
    if stages:
        report["shot_stages"] = stages
    return report


def sisu_delivery(args, env, original, proxy, spec, path):
    start = perf_counter()
    report = encode_pipe(args, env, original, proxy, spec, path)
    report["tick"] = probe_output(args, path, args.rate, tags=TAGS, encoder=ENCODER)
    report["total_s"] = perf_counter() - start
    return report


def benchmark(args):
    require(args.frames >= 2 and args.repeat > 0 and 0 <= args.shutter <= 360 and math.isfinite(args.start)
            and math.isfinite(args.advance) and args.start >= 0 and args.advance >= 0,
            "invalid shot settings")
    require(os.environ.get("SISU360_ORIGINAL"), "set SISU360_ORIGINAL")
    original = Path(os.environ["SISU360_ORIGINAL"]).resolve(strict=True)
    proxy = ""
    if not args.original:
        require(os.environ.get("SISU360_PROXY"), "set SISU360_PROXY for preview timing")
        proxy = Path(os.environ["SISU360_PROXY"]).resolve(strict=True)
        require(not original.samefile(proxy), "preview requires a distinct companion")
    info = s.inspect(original, lens="bare", proxy=proxy, motion=True, orientation="reframe")
    require(info.motion_step_pts > 0, "missing source clock")
    args.rate = Fraction(info.den, info.num * info.motion_step_pts)
    args.proxy, args.layout, args.freeze = bool(proxy), "insta", 0
    args.width, args.height = (3840, 2160) if args.original else (960, 540)
    args.projection = "stereographic"
    args.stabilization, args.ease, args.end_shutter = "world", "smooth", args.shutter
    args.yaw, args.end_yaw = 68, 116
    args.pitch, args.end_pitch = -3, 7
    args.fov, args.end_fov = 75, 90
    args.allow_vfi_fallback = True
    spec, payload = shot_settings(args, original, args.rate, 16)

    env = dict(os.environ)
    tool = shutil.which(env.get("FFMPEG", "ffmpeg"))
    require(tool is not None, "cannot find FFmpeg")
    version = ffmpeg(tool, "version", "-version").split()
    require(len(version) >= 3 and version[:2] == [b"ffmpeg", b"version"]
            and version[2].removeprefix(b"n").split(b"-")[0].split(b".")[:2] == [b"9", b"1"],
            "comparison requires FFmpeg 9.1")
    env["FFMPEG"] = str(Path(tool).resolve())
    for name in ("REFRAME360_RAW_DIR", "REFRAME360_RAW_RGB", "REFRAME360_RAW_SOURCE",
                 "REFRAME360_INTERPOLATOR", "DEVENV_STATE"):
        env.pop(name, None)
    pairs = ((reference_delivery, (args, env, payload, proxy or original)),
             (sisu_delivery, (args, env, original, proxy, spec)))

    for i in range(args.repeat):
        with TemporaryDirectory() as directory:
            paths = [Path(directory).resolve() / (name + ".mp4") for name in ("fork", "sisu")]
            results = {}
            for side in (0, 1) if i % 2 == 0 else (1, 0):
                action, inputs = pairs[side]
                run = (*inputs, paths[side])
                results[side] = measure(action, *run) if args.host_load else action(*run)
            hashes = [decoded_hashes(args, tool, path, results[side].pop("tick"), args.rate,
                                     encoder=ENCODER) for side, path in enumerate(paths)]
            require(hashes[0] == hashes[1] and len(hashes[0]) == args.frames,
                    "decoded pixels or PTS differ")
            print(json.dumps(dict(backend=args.backend, original=args.original,
                                  shutter=args.shutter, prefetch=args.prefetch,
                                  reference_decoder=args.reference_decoder,
                                  pair=i + 1, exact=args.frames,
                                  fork=results[0], sisu=results[1]), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="plain pinned reframe360 executable")
    parser.add_argument("--reference-decoder", choices=("software", "nvdec"), default="software")
    parser.add_argument("--backend", choices=("cpu", "nvdec", "cuda"), default="cpu")
    parser.add_argument("--original", action="store_true", help="time a 2160p original-only export")
    parser.add_argument("--bgr-pipe", action="store_true", help="feed Sisu360 BGR16 to FFmpeg directly")
    parser.add_argument("--host-buffer", choices=("allocate", "reuse", "pinned"), default="allocate",
                        help="allocate each BGR16 picture or reuse one normal or CUDA-pinned target")
    parser.add_argument("--stage-timing", action="store_true", help="measure stages inside each draw")
    parser.add_argument("--prefetch", action="store_true", help="overlap adjacent Sisu360 decoding")
    parser.add_argument("--shutter", type=float, default=0, help="virtual shutter angle in degrees on both sides")
    parser.add_argument("--start", type=float, default=62.75, help="source frame position")
    parser.add_argument("--advance", type=float, default=2, help="source frames per output frame")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--repeat", type=int, default=3, help="number of paired runs")
    parser.add_argument("--host-load", action="store_true", help="sample aggregate host load")
    args = parser.parse_args()
    try:
        reference = shutil.which(args.reference)
        require(reference is not None, "cannot find the pinned reframe360 executable")
        args.reference = str(Path(reference).resolve(strict=True))
        benchmark(args)
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        parser.error("check the authorized fixture, FFmpeg and the installed renderer")


if __name__ == "__main__":
    main()
