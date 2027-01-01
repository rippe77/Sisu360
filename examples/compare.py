"""Compare a BGR8 render with a matched reference clip.

Set SISU360_ORIGINAL and SISU360_REFERENCE. With --proxy, also set
SISU360_PROXY to the verified companion used for the reference. Example:

  python examples/compare.py --lens bare --start-pts 0 --frames 12

The default view is 640x360, rectilinear, 90 degrees horizontal FOV.
For a moving camera set SISU360_VIEWS to a JSON file with one object per
frame, each containing integer pts in the source time base and numeric
yaw, pitch, roll, fov in degrees. Pass --moving instead of fixed angles.

The caller must confirm the same recording, profile, proxy, pose, transfer,
first source PTS and view settings. The clip must preserve native cadence
and have one unrotated square-pixel video track. Use local short clips only.
Encoded references include compression, chroma and decoder differences.
Temporal errors compare consecutive changes at the same output pixels.
The first frame has no predecessor and a single frame has no temporal mean.
This measures disagreement. It cannot certify quality or compare speed.
"""

import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import sisu360 as s


class Mismatch(ValueError):
    """Report only controlled diagnostics. Keep media paths and metadata local."""


def require(condition, message):
    if not condition:
        raise Mismatch(message)


def probe(reference, args):
    entries = ("stream=codec_name,time_base,width,height,sample_aspect_ratio,pix_fmt,"
               "color_range,color_space,color_transfer,color_primaries:"
               "stream_side_data=rotation:frame=pts,width,height")
    scan = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", entries,
         "-of", "json", reference], capture_output=True, timeout=300,
    )
    # Reject even recoverable decode errors without exposing private diagnostics.
    require(scan.returncode == 0 and not scan.stderr.strip(), "reference video probe failed")
    result = json.loads(scan.stdout)
    require(len(result["streams"]) == 1, "expected exactly one reference video track")
    stream = result["streams"][0]
    require(stream.get("sample_aspect_ratio", "1:1") == "1:1", "non-square reference pixels")
    require(not any(d.get("rotation") for d in stream.get("side_data_list", ())),
            "rotated reference")
    require(stream.get("color_space", "bt709") in ("bt709", "gbr"), "unexpected reference matrix")
    frames = result["frames"]
    require(len(frames) == args.frames, "reference frame count mismatch")
    require(all((f["width"], f["height"]) == (args.width, args.height) for f in frames),
            "reference dimensions mismatch")
    require(all("pts" in f for f in frames), "missing reference PTS")
    base = Fraction(stream["time_base"])
    require(base > 0, "invalid reference time base")
    elapsed = [(f["pts"] - frames[0]["pts"]) * base for f in frames]
    require(all(a < b for a, b in zip(elapsed, elapsed[1:])), "non-increasing reference PTS")
    return stream, elapsed


def views(args):
    fixed = dict(yaw=args.yaw, pitch=args.pitch, roll=args.roll, fov=args.fov)
    if args.moving:
        require(all(v is None for v in fixed.values()), "fixed angles conflict with --moving")
        rows = json.loads(Path(os.environ["SISU360_VIEWS"]).read_text(encoding="utf-8"))
        require(isinstance(rows, list) and len(rows) == args.frames, "view count mismatch")
        for row in rows:
            require(isinstance(row, dict) and set(row) == {*fixed, "pts"}
                    and type(row["pts"]) is int, "invalid per-frame view")
    else:
        defaults = dict(yaw=0, pitch=0, roll=0, fov=90)
        defaults.update({k: v for k, v in fixed.items() if v is not None})
        rows = [defaults] * args.frames
    options = {"interpolation": args.interpolation} if args.interpolation != "bilinear" else {}
    for row in rows:
        angles = {k: row[k] for k in fixed}
        require(all(type(v) in (float, int) and math.isfinite(v) for v in angles.values()),
                "invalid angle")
        yield row.get("pts"), s.View(args.width, args.height, projection=args.projection,
                                       stabilization=args.stabilization, **angles, **options)


def summarize_error(diff):
    tiles = [[float(tile.mean()) for tile in np.array_split(row, 4, axis=1)]
             for row in np.array_split(diff, 4, axis=0)]
    return dict(mae=float(diff.mean()), p95_abs=float(np.percentile(diff, 95)),
                max_abs=int(diff.max()), tile_mae_4x4=tiles)


def difference(actual, reference, previous):
    residual = actual.astype(np.int16) - reference
    diff = np.abs(residual)
    corr = None
    if np.ptp(actual) and np.ptp(reference):
        corr = float(np.corrcoef(actual.ravel(), reference.ravel())[0, 1])
    # A steady color offset cancels. Temporal disagreements can also come
    # from compression, a pose mismatch or timing, even without flicker.
    change = None if previous is None else summarize_error(np.abs(residual - previous))
    return dict(mae_bgr=diff.mean(axis=(0, 1)).tolist(), correlation=corr,
                temporal=change, **summarize_error(diff)), residual


def compare(args):
    original = os.environ["SISU360_ORIGINAL"]
    reference = os.environ["SISU360_REFERENCE"]
    proxy = os.environ["SISU360_PROXY"] if args.proxy else ""
    require(args.frames > 0 and min(args.width, args.height) >= 4, "invalid count or size")
    require(args.layout != "equirect" or not args.proxy, "equirect input cannot use a proxy")
    require(args.layout != "insta" or args.lens, "supply the verified lens profile")
    stream, elapsed = probe(reference, args)
    command = ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-noautorotate", "-i", reference,
               "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "bgr24",
               "-f", "rawvideo", "pipe:1"]
    # Keep untagged YUV in the same BT.709 convention as the camera renderer.
    if "color_space" not in stream and stream["pix_fmt"].startswith("yuv"):
        command[-3:-3] = ["-vf", "scale=in_color_matrix=bt709"]
    metrics = []
    previous = None
    with s.open(original, layout=args.layout, proxy=proxy, lens=args.lens or "auto",
                backend=args.backend, motion=args.stabilization != "camera") as source:
        info = source.info
        require(info.proxy == args.proxy, "source selection mismatch")
        for field in ("transfer", "primaries"):
            require(stream.get("color_" + field, "bt709") == "bt709", "unexpected reference " + field)
            require(getattr(info, field, "unknown") in ("unknown", "bt709"),
                    "unexpected source " + field)
        base = Fraction(info.num, info.den)
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as decoder:
            for i, (pts, view) in enumerate(views(args)):
                frame = source.seek_pts(args.start_pts) if i == 0 else source.next()
                require(frame is not None, f"source ended at frame {i}")
                require((frame.pts - args.start_pts) * base == elapsed[i],
                        f"source/reference PTS mismatch at frame {i}")
                require(pts is None or pts == frame.pts, f"view PTS mismatch at frame {i}")
                actual = frame.render(view)
                buf = decoder.stdout.read(actual.nbytes)
                require(len(buf) == actual.nbytes, f"short reference read at frame {i}")
                ref = np.frombuffer(buf, np.uint8).reshape(actual.shape)
                row, previous = difference(actual, ref, previous)
                metrics.append(row)
            require(not decoder.stdout.read(1), "extra decoded reference data")
            require(decoder.wait() == 0, "reference decoding failed")
    return dict(
        scope="BGR8 diagnostic only. Encoded reference differences include codec and color conversion.",
        color="Assumes BT.709 for missing tags. No grading or log-to-display conversion.",
        alignment="Declared first source PTS and settings. Exact relative frame timestamps checked.",
        sisu360=s.__version__, backend=info.backend, layout=args.layout, proxy=args.proxy,
        width=args.width, height=args.height, projection=args.projection, moving=args.moving,
        stabilization=args.stabilization,
        pixel_revision=getattr(s, "pixel_revision", None), interpolation=args.interpolation,
        reference_codec=stream["codec_name"], reference_format=stream["pix_fmt"],
        temporal_mae=(float(np.mean([m["temporal"]["mae"] for m in metrics[1:]]))
                      if len(metrics) > 1 else None),
        frames=len(metrics), mae=float(np.mean([m["mae"] for m in metrics])), per_frame=metrics,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", choices=("insta", "equirect", "max_eac"), default="insta")
    parser.add_argument("--lens", choices=("bare", "guard", "nd"))
    parser.add_argument("--proxy", action="store_true")
    parser.add_argument("--backend", choices=("cpu", "nvdec", "cuda"), default="cpu")
    parser.add_argument("--start-pts", type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--stabilization", default="camera", choices=("camera", "world", "camera_heading", "fpv"))
    parser.add_argument("--moving", action="store_true")
    parser.add_argument("--interpolation", choices=("bilinear", "cubic", "bilinear_2x2"), default="bilinear")
    parser.add_argument("--projection", default="rectilinear",
                        choices=("rectilinear", "panini", "fisheye", "stereographic"))
    for name in ("yaw", "pitch", "roll", "fov"):
        parser.add_argument("--" + name, type=float)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args), allow_nan=False))
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, KeyError, RuntimeError, TypeError, ValueError, OverflowError, subprocess.SubprocessError):
        parser.error("check fixture environment variables, settings, codecs and ffmpeg/ffprobe")


if __name__ == "__main__":
    main()
