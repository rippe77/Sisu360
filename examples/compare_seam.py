"""Compare synthetic seam views to a midpoint camera from a source checkout.

python examples/compare_seam.py --case pole
python examples/compare_seam.py --case all --seam reframe --interpolation reframe --reference reframe360

Native uses the installed CPU library and packed Y4M. The optional CLI path
also needs FFmpeg and FFprobe on PATH or in FFMPEG and FFPROBE. It compares
two decoded ProRes HQ exports to the original ideal, separately from raw
results. All files are generated in a temporary directory. No media inputs.
"""

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import sisu360 as s

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import seam_scene as scene
from fixtures_camera import fields, metadata, trailer


class Mismatch(ValueError):
    """Only print controlled diagnostics, never process output or local paths."""


def require(condition, message):
    if not condition:
        raise Mismatch(message)


def score(case, direction, truth, actual):
    n = scene.CASES[case]
    require(len(truth) == len(actual) == n, "frame count mismatch")
    band = [scene.band_ssim(ref, img) for ref, img in zip(truth, actual, strict=True)]
    residual = actual.astype(np.int16) - truth
    center = residual[:, 5:355, 296:344]
    result = dict(frames=n, band_ssim=float(np.mean(band)), worst_band_ssim=min(band),
                  mae=float(np.abs(residual).mean()), band_mae=float(np.abs(center).mean()),
                  temporal_band_mae=float(np.abs(np.diff(center, axis=0)).mean()))
    if case == "pole":
        rows = [scene.pole_metrics(im, i, direction=direction) for i, im in enumerate(actual)]
        expected = [scene.pole_metrics(im, i, direction=direction) for i, im in enumerate(truth)]
        errors = [r["position_error"] for r in rows if r["runs"] == 1]
        widths = [abs(a["width"] - b["width"]) for a, b in zip(rows, expected, strict=True)]
        losses = [b["peak"] - a["peak"] for a, b in zip(rows, expected, strict=True)]
        result["pole"] = dict(single_runs=len(errors), dropped=sum(r["dropped"] for r in rows),
                              double_edges=sum(r["double_edge"] for r in rows),
                              max_position_error=max(errors, default=None),
                              max_width_error=max(widths), max_peak_loss=max(losses),
                              midpoint_peak=rows[10]["peak"], midpoint_width=rows[10]["width"])
    return result


def native(path, n, args):
    options = {} if args.seam == "fixed" else {"seam": args.seam}
    view = s.View(scene.WIDTH, scene.HEIGHT, yaw=args.yaw, fov=scene.FOV,
                  interpolation=args.interpolation)
    images = []
    try:
        source = s.open(path, lens="bare", backend="cpu", **options)
    except TypeError as exc:
        raise Mismatch("installed native package lacks the requested seam option") from exc
    with source:
        for i in range(n):
            frame = source.next()
            require(frame is not None, "native frame count mismatch")
            require(frame.pts * Fraction(*frame.time_base) == Fraction(i, scene.FPS),
                    "native timestamp mismatch")
            try:
                image = frame.render(view)
            except ValueError as exc:
                if "uncovered ray" not in str(exc):
                    raise
                continue
            require(image.shape == (scene.HEIGHT, scene.WIDTH, 3) and image.dtype == np.uint8
                    and np.max(np.ptp(image, axis=-1)) <= 1, "unexpected native output")
            images.append(image[..., 0].copy())
        # The synthetic calibration follows the last Y4M frame. Parsing it as
        # a frame is invalid. input_hashes checks this boundary independently.
        require(source.decoded == n, "native frame count mismatch")
    return np.asarray(images)


def run(label, *command, data=None, env=None):
    task = subprocess.run(command, input=data, capture_output=True, timeout=300, env=env)
    require(task.returncode == 0, label + " failed")
    if label == "probe":
        require(not task.stderr.strip(), "FFprobe reported a media error")
    return task.stdout


def check_video(report, n, *, sensors=False):
    tracks = report["streams"]
    require(len(tracks) == (2 if sensors else 1), "unexpected track count")
    size = (scene.SIZE, scene.SIZE) if sensors else (scene.WIDTH, scene.HEIGHT)
    for stream in tracks:
        require(stream.get("sample_aspect_ratio", "1:1") == "1:1" and
                not any(d.get("rotation") for d in stream.get("side_data_list", ())),
                "unexpected pixel aspect or rotation")
        if sensors:
            require(stream["codec_name"] == "png" and stream["pix_fmt"] == "rgb24"
                    and stream["color_range"] == "pc",
                    "unexpected sensor codec")
        else:
            require((stream["codec_name"], stream["profile"], stream["pix_fmt"]) ==
                    ("prores", "HQ", "yuv422p10le"), "expected ProRes 422 HQ")
            require(stream["color_range"] == "tv" and stream["color_space"] == "bt709"
                    and stream.get("color_primaries", "bt709") == "bt709"
                    and stream.get("color_transfer", "bt709") == "bt709", "unexpected output color")
        frames = [f for f in report["frames"] if f["stream_index"] == stream["index"]]
        require(len(frames) == n, "encoded frame count mismatch")
        require(all((f["width"], f["height"]) == size for f in frames), "wrong dimensions")
        base = Fraction(stream["time_base"])
        require(all(f["pts"] * base == Fraction(i, scene.FPS) for i, f in enumerate(frames)),
                "encoded timestamp mismatch")


def probe(args, path, n, *, sensors=False):
    streams = ("stream=index,time_base,codec_name,profile,pix_fmt,color_range,color_space,"
               "color_transfer,color_primaries,sample_aspect_ratio:stream_side_data=rotation:"
               "frame=stream_index,pts,width,height")
    result = run("probe", args.ffprobe, "-v", "error", "-threads", "1", "-select_streams", "v",
                 "-of", "json", "-show_entries", streams, path)
    check_video(json.loads(result), n, sensors=sensors)


def recording_metadata(n, *, packed=False):
    # The reference reader requires synthetic timing records even in camera hold.
    options = scene.calibration(packed=packed)
    options.update({24: 2_000_000, 62: 1, 65: fields({1: 16, 2: 2000})})
    imu = b"".join(struct.pack("<Q6H", 1_000_000 + i*1000, 30720, *([32768]*5))
                   for i in range(2500 + n*34))
    shutter = b"".join(struct.pack("<Qd", 2_000_000 + round(i*1_000_000/scene.FPS), .001)
                       for i in range(n))
    body = bytearray()
    directory = bytearray()
    for kind, blob in ((1, metadata(options, scene.SIZE)), (3, imu), (4, shutter), (12, shutter)):
        directory += struct.pack("<BxII", kind, len(blob), len(body))
        body += blob
    footer = bytearray(78)
    struct.pack_into("<I", footer, 2, len(directory))
    struct.pack_into("<I", footer, 38, len(body) + len(directory) + len(footer))
    footer[46:] = b"8db42d694ccc418790edff439fe026bf"
    return body + directory + footer


def input_hashes(path, n, seam):
    hashes = [hashlib.sha256(), hashlib.sha256()]
    side = scene.SIZE
    chroma = bytes([128]) * side**2
    with path.open("rb") as file:
        file.readline()
        for _ in range(n):
            require(file.readline() == b"FRAME\n", "bad packed input")
            y = np.frombuffer(file.read(2*side**2), np.uint8).reshape(side, 2*side)
            pair = np.hsplit(y, 2)
            scene.check_order(*pair, seam=seam)
            for digest, lens in zip(hashes, pair, strict=True):
                digest.update(lens.tobytes())
            require(file.read(side**2) == chroma, "non-neutral packed input")
        require(file.read() == trailer(metadata(scene.calibration(packed=True), side)),
                "packed frame count or calibration mismatch")
    return [digest.hexdigest() for digest in hashes]


def make_recording(args, packed, n, hashes):
    path = packed.with_name("VID_20260101_120000_00_001.insv")
    size = scene.SIZE
    split = (f"[0:v]extractplanes=y,split=2[a][b];[a]crop={size}:{size}:0:0[f];"
             f"[b]crop={size}:{size}:{size}:0[r]")
    run("sensor encode", args.ffmpeg, "-v", "error", "-nostdin", "-threads", "1", "-i", packed,
        "-filter_complex_threads", "1", "-filter_complex", split, "-map", "[f]", "-map", "[r]",
        "-frames:v", str(n), "-c:v", "png", "-threads:v", "1", "-pix_fmt", "rgb24", "-color_range", "pc",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-f", "mov", path)
    with path.open("ab") as file:
        file.write(recording_metadata(n))
    probe(args, path, n, sensors=True)
    for index, digest in enumerate(hashes):
        value = run("sensor check", args.ffmpeg, "-v", "error", "-xerror", "-threads", "1",
                    "-i", path, "-map", f"0:v:{index}", "-filter_threads", "1", "-pix_fmt", "gray",
                    "-fps_mode", "passthrough", "-f", "hash", "-hash", "sha256", "-")
        require(value.strip() == f"SHA256={digest}".encode(), "sensor samples or order differ")
    return path


def shot(recording, n, yaw):
    def key(value, frame=0):
        return dict(frame=frame, value=value, ease="linear")

    return dict(version=1, recording=str(recording), duration_frames=n, sound="none",
                width=scene.WIDTH, height=scene.HEIGHT, frame_rate=dict(frames=scene.FPS, seconds=1),
                reference_frame="camera", lens_profile="bare", projection="rectilinear",
                source_time_s=[key(0), key(n/scene.FPS, n)], horizontal_fov_deg=[key(scene.FOV)],
                yaw_deg=[key(yaw)], pitch_deg=[key(0)], roll_deg=[key(0)],
                virtual_shutter_angle_deg=[key(0)])


def decode(args, path, n):
    probe(args, path, n)
    result = run("ProRes decode", args.ffmpeg, "-v", "error", "-xerror", "-threads", "1",
                 "-i", path, "-map", "0:v:0", "-filter_threads", "1", "-fps_mode", "passthrough",
                 "-sws_flags", "accurate_rnd+bitexact", "-f", "rawvideo", "-pix_fmt", "gray", "-")
    require(len(result) == n*scene.HEIGHT*scene.WIDTH, "decoded output count mismatch")
    return np.frombuffer(result, np.uint8).reshape(n, scene.HEIGHT, scene.WIDTH)


def encoded(args, packed, actual, hashes):
    n = len(actual)
    recording = make_recording(args, packed, n, hashes)
    native_mov = packed.with_name("native.mov")
    reference_mov = packed.with_name("reference.mov")
    run("native ProRes", args.ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{scene.WIDTH}x{scene.HEIGHT}", "-framerate", str(scene.FPS), "-i", "-",
        "-filter_threads", "1",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0", "-threads", "1",
        "-pix_fmt", "yuv422p10le", native_mov, data=np.repeat(actual[..., None], 3, axis=3).tobytes())
    env = dict(os.environ, FFMPEG=args.ffmpeg, FFPROBE=args.ffprobe,
               REFRAME360_RAW_DIR="", REFRAME360_RAW_RGB="")
    run("reference export", args.reference, "clip-export", "-", "--decoder", "software",
        "--color-grade", "rec709", "-o", reference_mov,
        data=json.dumps(shot(recording, n, args.yaw)).encode(), env=env)
    return decode(args, native_mov, n), decode(args, reference_mov, n)


def compare(args, case):
    n, seam = scene.CASES[case], args.yaw // 90
    with TemporaryDirectory() as root:
        path = scene.write_y4m(Path(root)/"chart.y4m", case, seam=seam, direction=args.direction)
        hashes = input_hashes(path, n, seam)
        actual = native(path, n, args)
        result = dict(scene=case, front_sha256=hashes[0], rear_sha256=hashes[1],
                      expected_frames=n, uncovered_frames=n-len(actual))
        if len(actual) != n:
            return result
        truth = np.stack([scene.ideal(case, i, direction=args.direction) for i in range(n)])
        result["native_raw"] = score(case, args.direction, truth, actual)
        if args.reference:
            local, ref = encoded(args, path, actual, hashes)
            result["native_prores"] = score(case, args.direction, truth, local)
            result["reference_prores"] = score(case, args.direction, truth, ref)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=["all", *scene.CASES], default="zero")
    parser.add_argument("--yaw", type=int, choices=(-90, 90), default=90)
    parser.add_argument("--direction", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--seam", choices=("fixed", "reframe"), default="fixed")
    parser.add_argument("--interpolation", choices=("cubic", "reframe"), default="cubic")
    parser.add_argument("--reference", help="optional deployed reframe360 executable")
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
    parser.add_argument("--ffprobe", default=os.environ.get("FFPROBE", "ffprobe"))
    args = parser.parse_args()
    if args.interpolation == "reframe" and args.seam != "reframe":
        parser.error("--interpolation reframe requires --seam reframe")
    try:
        cases = scene.CASES if args.case == "all" else [args.case]
        result = dict(sisu360=s.__version__, pixel_revision=s.pixel_revision, backend="cpu",
                      seam=args.seam, interpolation=args.interpolation, yaw=args.yaw,
                      direction=args.direction,
                      fps=scene.FPS, fov=scene.FOV, stabilization="camera", lens="bare")
        result["native_sha256"] = hashlib.sha256(Path(s._sisu360.__file__).read_bytes()).hexdigest()
        if args.reference:
            binary = shutil.which(args.reference)
            require(binary, "reference executable unavailable")
            args.ffmpeg, args.ffprobe = shutil.which(args.ffmpeg), shutil.which(args.ffprobe)
            require(args.ffmpeg and args.ffprobe, "FFmpeg and FFprobe required for reference")
            args.reference = binary
            result["reference_sha256"] = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
            result["reference_version"] = run("version", binary, "--version").decode().strip()
            result["ffmpeg"] = run("ffmpeg", args.ffmpeg, "-version").decode().split()[2]
        result["cases"] = [compare(args, case) for case in cases]
        print(json.dumps(result, allow_nan=False))
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, KeyError, TypeError, RuntimeError, ValueError, subprocess.SubprocessError):
        parser.error("check installed package, seam support and optional tool configuration")


if __name__ == "__main__":
    main()
