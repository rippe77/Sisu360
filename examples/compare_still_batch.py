"""Check a batch of selected X4 analysis instants against the pinned fork."""

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import sisu360 as s

from compare_fork import Mismatch, require, same_file
from compare_still import still_spec


def compare(args):
    keys = args.frames
    require(2 <= len(keys) <= 12 and min(keys) >= 0, "expected two to twelve source frame indices")
    original = Path(os.environ["SISU360_ORIGINAL"]).resolve(strict=True)
    proxy = Path(os.environ["SISU360_PROXY"]).resolve(strict=True)
    require(not original.samefile(proxy), "expected a matching distinct LRV")
    options = dict(lens="bare", proxy=proxy, motion=True, orientation="reframe", seam="reframe")
    info = s.inspect(original, **options)
    step = info.motion_step_pts
    require(step > 0 and max(keys) < info.motion_frames, "missing source coverage")
    rate = Fraction(info.den, info.num * step)
    payload = still_spec(args, proxy, args.yaw, rate)
    payload.update(duration_frames=info.motion_frames, source_time_s=[
        dict(frame=0, value=0, ease="linear"),
        dict(frame=info.motion_frames - 1, value=(info.motion_frames - 1) / float(rate), ease="linear"),
    ])
    decoder = shutil.which(os.environ.get("FFMPEG", "ffmpeg"))
    require(decoder, "cannot find FFmpeg")
    with TemporaryDirectory() as work:
        env = dict(os.environ, FFMPEG=str(Path(decoder).resolve()), REFRAME360_RAW_STILL_DIR=work)
        env.pop("REFRAME360_INTERPOLATOR", None)
        env.pop("DEVENV_STATE", None)
        folder = Path(work)
        run = subprocess.run([args.diagnostic, "shot-preview", "-", "--frames",
                              ",".join(map(str, keys)), "--color-grade", "rec709",
                              "-o", str(folder / "sheet.jpg")],
                             input=json.dumps(payload, allow_nan=False).encode(), env=env,
                             capture_output=True, timeout=120)
        require(run.returncode == 0, "pinned still batch failed")
        result = json.loads(run.stdout)
        require(same_file(proxy, result.get("rendered_from")) and result["is_preview"]
                and result["source_quality"] == "proxy" and result["validation"]["valid"]
                and result["validation"]["recorded_colour"] == "Rec.709",
                "pinned still batch selected different material or colour")
        first = json.loads((folder / "pose-0-0.json").read_bytes())["views"][0]
        width, height = (round(first[key] * 2 + 1) for key in ("centre_x", "centre_y"))
        view = s.View(width, height, yaw=args.yaw, pitch=args.pitch, fov=args.fov,
                      projection=args.projection, stabilization=args.stabilization,
                      interpolation="reframe")
        options["reframe_divisor"] = s.reframe_divisor(info.height, [view])
        if args.history == "timeline":
            options["seam_reset_pts"] = info.start_pts + min(keys) * step
        else:
            options["seam_history"] = args.history
        errors16, errors8 = [], []
        with s.VideoCapture(original, backend=args.backend, view=view, **options) as camera:
            for index in range(len(keys)):
                meta = json.loads((folder / f"pose-{index}-0.json").read_bytes())
                pts = info.start_pts + meta["source_frame"] * step
                require(meta["source_frame"] == keys[index] and camera.seek_pts(pts)
                        and camera.pts == pts, "selected still timing differed")
                raw = np.fromfile(folder / f"frame-{index}.rgb48le", dtype="<u2")
                expected = raw.reshape(height, width, 3)[..., ::-1]
                errors16.append(int(np.count_nonzero(np.any(
                    camera.retrieve(bits=16, fine=True)[1] != expected, axis=-1))))
                expected8 = (expected.astype(np.uint32) + 128) // 257
                errors8.append(int(np.count_nonzero(np.any(
                    camera.retrieve(fine=True)[1] != expected8, axis=-1))))
        print(json.dumps(dict(history=args.history, differing_rgb48=errors16,
                              differing_bgr8=errors8)), flush=True)
        require(not any(errors16) and not any(errors8), "still batch pixels differed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(layout="insta", frame=0, pitch=-5, fov=110,
                        projection="stereographic", stabilization="world")
    parser.add_argument("--diagnostic", required=True, help="pinned fork with raw still trace")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--history", choices=("selected", "timeline"), default="selected")
    parser.add_argument("--frames", type=int, nargs="+", default=[23, 31, 44])
    parser.add_argument("--yaw", type=float, default=90)
    try:
        compare(parser.parse_args())
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError):
        parser.error("check the authorized fixture, FFmpeg and installed renderers")


if __name__ == "__main__":
    main()
