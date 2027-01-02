"""Compare fine reference stills from the same authorized decoded picture."""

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

from compare_fork import (Mismatch, PROJECTIONS, integer_fields, numeric,
                          require, rotations, same_file, video_tool, worst_angle)


def still_spec(args, source, yaw, rate):
    def key(value):
        return [dict(frame=0, value=value, ease="linear")]

    return dict(version=1, recording=str(source), width=640, height=360, duration_frames=1,
                reference_frame=args.stabilization, projection=args.projection,
                lens_profile="bare" if args.layout == "insta" else "auto",
                frame_rate=dict(frames=rate.numerator, seconds=rate.denominator),
                source_time_s=key(args.frame / float(rate)), yaw_deg=key(yaw),
                pitch_deg=key(args.pitch), horizontal_fov_deg=key(args.fov),
                virtual_shutter_angle_deg=key(0), sound="none")


def still_batch_spec(args, source, yaw, rate, count):
    payload = still_spec(args, source, yaw, rate)
    payload.update(duration_frames=count, source_time_s=[
        dict(frame=0, value=0, ease="linear"),
        dict(frame=count - 1, value=(count - 1) / float(rate), ease="linear"),
    ])
    return payload


def reference(args, source, yaw, rate, folder):
    trace = folder / "trace"
    trace.mkdir()
    decoder = shutil.which(video_tool(args, "ffmpeg"))
    require(decoder, "cannot find FFmpeg")
    env = dict(os.environ, REFRAME360_RAW_STILL_DIR=str(trace), FFMPEG=str(Path(decoder).absolute()))
    # Two equal source indices make the sheet use smaller cells at 16:9.
    # Compare one copy and require that the reference repeated it exactly.
    spec = still_spec(args, source, yaw, rate)
    frames = "0" if args.single_tile else "0,0"
    cmd = [args.diagnostic, "shot-preview", "-", "--frames", frames,
           "--color-grade", "rec709", "-o", str(folder / "sheet.jpg")]
    if not args.proxy:
        cmd.append("--original")
    run = subprocess.run(cmd, env=env, input=json.dumps(spec, allow_nan=False).encode(),
                         capture_output=True, timeout=300)
    require(run.returncode == 0, "local still diagnostic failed")
    facts = json.loads(run.stdout)
    require(same_file(source, facts.get("rendered_from")) and facts["is_preview"] is True
            and facts["source_quality"] == ("proxy" if args.proxy else "original"),
            "still diagnostic selected a different recording or source quality")
    require(facts["validation"]["recorded_colour"] == "Rec.709",
            "ungraded Rec.709 still required")
    meta = json.loads((trace / "pose-0-0.json").read_bytes())
    media = (trace / "frame-0.rgb48le").read_bytes()
    if not args.single_tile:
        require(media == (trace / "frame-1.rgb48le").read_bytes(), "reference copies differ")
    digest = bytes.fromhex((trace / "source-0-0.sha256").read_text(encoding="ascii").strip())
    require(len(digest) == 32, "invalid source hash")
    require(integer_fields(meta, output=0, part=0, source_frame=args.frame)
            and meta["last_part"] is True and len(meta["views"]) == 1, "invalid still trace")
    view = meta["views"][0]
    width, height = (int(2 * view[k] + 1) for k in ("centre_x", "centre_y"))
    require(0 < width <= 1536 and 0 < height <= 1536 and len(media) == width * height * 6,
            "invalid still dimensions")
    require(view["projection"] == args.projection, "projection mismatch")
    pixels = np.frombuffer(media, "<u2").reshape(height, width, 3)[..., ::-1]
    return meta, digest, width, height, pixels


def compare(args):
    require(args.frame >= 0 and (not args.proxy or args.layout == "insta"), "invalid still request")
    original = os.environ.get("SISU360_ORIGINAL" if args.layout == "insta" else "SISU360_MAX")
    proxy = os.environ.get("SISU360_PROXY") if args.proxy else ""
    require(original and (not args.proxy or proxy), "missing authorized fixture")
    original = Path(original).resolve(strict=True)
    source = Path(proxy).resolve(strict=True) if proxy else original
    require(not proxy or not source.samefile(original), "preview requires a distinct companion")
    angles = (0, 90, 180, -90) if args.yaw is None else (args.yaw,)
    options = dict(lens="bare" if args.layout == "insta" else "auto", proxy=proxy, motion=True,
                   orientation="reframe", seam="reframe" if args.layout == "insta" else "fixed")
    info = s.inspect(original, **options)
    require(info.motion_step_pts > 0 and args.frame < info.motion_frames, "still outside motion coverage")
    pts = info.start_pts + args.frame * info.motion_step_pts
    decoded = None
    samples = bits16 = bits8 = maximum = pixels = 0
    worst = 0.
    with TemporaryDirectory() as root:
        src = None
        try:
            for i, yaw in enumerate(angles):
                folder = Path(root) / str(i)
                folder.mkdir()
                rate = Fraction(info.den, info.num * info.motion_step_pts)
                meta, digest, w, h, expected = reference(args, source, yaw, rate, folder)
                pose = rotations(meta["camera_from_world"], (306,)) @ rotations(
                    meta["views"][0]["world_from_view"], (9,))[0]
                view = s.View(w, h, yaw=yaw, pitch=args.pitch, fov=args.fov,
                              stabilization=args.stabilization, projection=args.projection,
                              bits=16, interpolation="reframe")
                if src is None:
                    if args.layout == "insta":
                        options["reframe_divisor"] = s.reframe_divisor(info.height, [view])
                        options["seam_reset_pts"] = pts
                    src = s.open(original, backend=args.backend, **options)
                    frame = src.seek_pts(pts)
                    require(frame is not None and frame.pts == pts, "could not read exact source picture")
                    decoded = src.decoded
                require(integer_fields(meta, source_lens_px=src.info.height,
                                       decode_px=src.info.height // src.info.reframe_divisor),
                        "still decode size mismatch")
                require(frame._matches_source(digest), "still source digest mismatch")
                if args.layout == "insta":
                    points = [[b[k] for k in ("choice", "apart", "y", "cb", "cr")]
                              for b in meta["seam"]]
                    require(np.array_equal(numeric(points, (120, 5)), frame._seam()), "still seam mismatch")
                angle = worst_angle(frame._poses(view), pose)
                require(angle <= 1e-7, "still pose mismatch")
                worst = max(worst, angle)
                actual = frame.render_still([view])
                bits16 += int(np.count_nonzero(np.any(actual != expected, axis=-1)))
                maximum = max(maximum, int(np.abs(actual.astype(np.int32) - expected).max()))
                byte = s.View(w, h, yaw=yaw, pitch=args.pitch, fov=args.fov,
                              stabilization=args.stabilization, projection=args.projection,
                              bits=8, interpolation="reframe")
                bits8 += int(np.count_nonzero(np.any(
                    frame.render_still([byte]) != (expected.astype(np.uint32) + 128) // 257, axis=-1)))
                require(src.decoded == decoded, "still repeated decoding")
                samples += 1
                pixels += w * h
        finally:
            if src is not None:
                src.close()
    return dict(stills=samples, pixels=pixels, differing_rgb48=bits16, differing_bgr8=bits8,
                max_rgb48_code=maximum, max_pose_deg=worst, decoded_tracks=decoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", required=True)
    parser.add_argument("--layout", choices=("insta", "max_eac"), default="insta")
    parser.add_argument("--backend", choices=("cpu", "cuda", "nvdec"), default="cpu")
    parser.add_argument("--proxy", action="store_true")
    parser.add_argument("--frame", type=int, default=23)
    parser.add_argument("--single-tile", action="store_true", help="use the single-instant sheet size")
    parser.add_argument("--yaw", type=float, help="override the four analysis directions")
    parser.add_argument("--pitch", type=float, default=-5)
    parser.add_argument("--fov", type=float, default=110)
    parser.add_argument("--projection", choices=PROJECTIONS, default="stereographic")
    parser.add_argument("--stabilization", choices=("camera", "world", "camera_heading", "fpv"),
                        default="world")
    try:
        report = compare(parser.parse_args())
        print(json.dumps(report, allow_nan=False))
        return int(bool(report["differing_rgb48"] or report["differing_bgr8"]))
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError):
        parser.error("check fixture environment, still settings, installed wheel and diagnostic build")


if __name__ == "__main__":
    raise SystemExit(main())
