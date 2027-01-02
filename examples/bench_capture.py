"""Time four analysis views per selected instant in an authorized X4 original or LRV."""

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image
import sisu360 as s

from compare_fork import Mismatch, require, same_file, video_tool
from compare_still import still_batch_spec, still_spec
from host_load import measure


ANGLES = (0, 90, 180, -90)
WIDTH, HEIGHT = 1536, 864
ANALYSIS_SIZE = (384, 216)


def sheet_layout(count):
    for columns in range(1, count + 1):
        width = WIDTH // columns // 2 * 2
        height = width * HEIGHT // WIDTH // 2 * 2
        rows = (count + columns - 1) // columns
        if rows * (height + 20) <= 1536:
            return columns, rows, width, height
    raise Mismatch("invalid still sheet layout")


def legacy(args, env, source, rate, frame_count, layout):
    cols, rows, width, height = layout
    frames = ",".join(map(str, args.frames)) if args.frames is not None else "0"
    count = len(args.frames) if args.frames is not None else 1
    start = perf_counter()
    views = []
    with TemporaryDirectory() as work:
        for i, yaw in enumerate(ANGLES):
            path = Path(work) / f"view-{i}.jpg"
            command = [args.reference, "shot-preview", "-", "--frames", frames,
                       "--color-grade", "rec709", "-o", str(path)]
            if not args.proxy:
                command.append("--original")
            spec = (still_spec(args, source, yaw, rate) if args.frames is None
                    else still_batch_spec(args, source, yaw, rate, frame_count))
            payload = json.dumps(spec, allow_nan=False).encode()
            run = subprocess.run(command, input=payload, env=env, capture_output=True, timeout=90)
            require(run.returncode == 0, "pinned still render failed")
            facts = json.loads(run.stdout)
            require(facts["validation"]["valid"] and facts["is_preview"]
                    and facts["source_quality"] == ("proxy" if args.proxy else "original")
                    and same_file(source, facts.get("rendered_from"))
                    and facts["validation"]["recorded_colour"] == "Rec.709",
                    "reference selected different material or colour")
            with Image.open(path) as sheet:
                require(sheet.size == (cols * width, rows * (height + 20)), "unexpected legacy still size")
                for index in range(count):
                    x = (index % cols) * width
                    y = (index // cols) * (height + 20) + 20
                    views.append(sheet.crop((x, y, x + width, y + height)).resize(
                        ANALYSIS_SIZE, Image.Resampling.LANCZOS))
    return dict(total_s=perf_counter() - start, views=len(views))


def capture(args, original, options, positions, view):
    start = perf_counter()
    draw = 0.
    views = []
    with s.VideoCapture(original, backend=args.backend, view=view, **options) as camera:
        for pts in positions:
            request = perf_counter()
            require(camera.seek_pts(pts) and camera.pts == pts, "missing exact analysis picture")
            decoded = camera.decoded
            images = camera.render_views([{"yaw": yaw} for yaw in ANGLES], fine=True)
            require(camera.pts == pts and camera.decoded == decoded, "view generation decoded another picture")
            draw += perf_counter() - request
            views.extend(Image.fromarray(image[..., ::-1]).resize(ANALYSIS_SIZE, Image.Resampling.LANCZOS)
                         for image in images)
    return dict(total_s=perf_counter() - start, draw_s=draw, views=len(views), decoded_tracks=decoded)


def benchmark(args):
    indices = args.frames if args.frames is not None else [args.frame]
    require(len(indices) <= 12 and min(indices) >= 0 and args.repeat > 0,
            "invalid analysis timing settings")
    original = os.environ.get("SISU360_ORIGINAL")
    proxy = os.environ.get("SISU360_PROXY") if args.proxy else ""
    require(original and (not args.proxy or proxy), "set authorized X4 fixture variables")
    original = Path(original).resolve(strict=True)
    source = Path(proxy).resolve(strict=True) if proxy else original
    require(not proxy or not source.samefile(original), "preview requires a distinct companion")
    options = dict(lens="bare", proxy=proxy, motion=True, orientation="reframe", seam="reframe")
    info = s.inspect(original, **options)
    require(info.motion_step_pts > 0 and max(indices) < info.motion_frames, "missing analysis picture clock")
    rate = Fraction(info.den, info.num * info.motion_step_pts)
    positions = [info.start_pts + index * info.motion_step_pts for index in indices]
    layout = sheet_layout(len(indices))
    _, _, width, height = layout
    view = s.View(width, height, pitch=args.pitch, fov=args.fov, projection=args.projection,
                  stabilization=args.stabilization, interpolation="reframe")
    options.update(seam_history="selected", reframe_divisor=s.reframe_divisor(info.height, [view]))
    args.reference = shutil.which(args.reference)
    decoder = shutil.which(video_tool(args, "ffmpeg"))
    require(args.reference and decoder, "cannot find the pinned renderer or FFmpeg")
    env = dict(os.environ, FFMPEG=str(Path(decoder).resolve()))
    for flag in ("REFRAME360_RAW_STILL_DIR", "REFRAME360_RAW_DIR", "REFRAME360_RAW_RGB",
                 "REFRAME360_RAW_SOURCE", "REFRAME360_INTERPOLATOR", "DEVENV_STATE"):
        env.pop(flag, None)
    jobs = (("reference", legacy, (args, env, source, rate, info.motion_frames, layout)),
            ("capture", capture, (args, original, options, positions, view)))
    for i in range(args.repeat):
        result = dict(pair=i + 1, instants=len(indices), proxy=args.proxy, backend=args.backend)
        for name, run, params in jobs if i % 2 == 0 else reversed(jobs):
            result[name] = measure(run, *params) if args.host_load else run(*params)
            require(result[name]["views"] == len(ANGLES) * len(indices), "incomplete analysis views")
        print(json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(layout="insta", stabilization="world", projection="stereographic",
                        pitch=-5, fov=110)
    parser.add_argument("--reference", required=True, help="plain pinned reframe360 executable")
    parser.add_argument("--backend", choices=("cpu", "nvdec", "cuda"), default="cuda")
    parser.add_argument("--proxy", action="store_true", help="use the matching X4 LRV")
    frames = parser.add_mutually_exclusive_group()
    frames.add_argument("--frame", type=int, default=23)
    frames.add_argument("--frames", type=int, nargs="+", help="compare one batch of selected source frames")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--host-load", action="store_true")
    try:
        benchmark(parser.parse_args())
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError):
        parser.error("check the authorized fixture, FFmpeg and the installed renderers")


if __name__ == "__main__":
    main()
