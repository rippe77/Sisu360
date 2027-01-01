"""Generate a packed chart and compare the pinned pre-encoder output and seam.

python examples/trace_seam.py --diagnostic reframe360-diagnostic --case all
python examples/trace_seam.py --diagnostic reframe360-diagnostic --case pole --yaw -90 --direction -1

The diagnostic executable must implement tests/reference/reframe360-9695556.patch.
Use FFmpeg with libkvazaar or libx265. All generated files are temporary.
"""

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import sisu360 as s

import compare_fork as fork
from compare_seam import Mismatch, recording_metadata, require, run, scene, score, shot
from fixtures_camera import lossless_hevc


def write_input(path, case, seam, direction):
    """Quantize to limited range once, before either decoder reads the chart."""
    level = (16 + np.rint(np.arange(256) * 219 / 255)).astype(np.uint8)
    chroma = bytes([128]) * scene.SIZE**2
    digest = hashlib.sha256()
    with path.open("xb") as file:
        for i in range(scene.CASES[case]):
            pair = scene.lenses(case, i, seam=seam, direction=direction)
            scene.check_order(*pair, seam=seam)
            for plane in (level[np.hstack(pair)].tobytes(), chroma):
                file.write(plane)
                digest.update(plane)
    return digest.hexdigest()


def recording(args, root, case):
    n = scene.CASES[case]
    path = root / "VID_20260101_120000_00_001.insv"
    raw = root / "pair.yuv"
    digest = write_input(raw, case, args.yaw // 90, args.direction)
    size = f"{2*scene.SIZE}x{scene.SIZE}"
    color = ["-colorspace", "bt709", "-color_primaries", "bt709",
             "-color_trc", "bt709", "-color_range", "tv"]
    run("sensor encode", args.ffmpeg, "-nostdin", "-v", "error", "-f", "rawvideo",
        "-pixel_format", "yuv420p", "-video_size", size, "-framerate", str(scene.FPS),
        *color, "-i", raw, *args.encoder, *color, "-f", "mov", path)
    with path.open("ab") as file:
        file.write(recording_metadata(n, packed=True))
    probe = run("probe", args.ffprobe, "-v", "error", "-threads", "1", "-of", "json",
                "-show_entries", "stream=codec_name,pix_fmt,color_range,color_space,color_transfer,"
                "color_primaries,time_base:frame=pts,width,height", path)
    report = json.loads(probe)
    require(len(report["streams"]) == 1, "unexpected synthetic tracks")
    track = report["streams"][0]
    require(track["codec_name"] == "hevc" and track["pix_fmt"] == "yuv420p"
            and track["color_range"] == "tv" and all(track[k] == "bt709" for k in
            ("color_space", "color_transfer", "color_primaries")), "unexpected sensor color")
    require(len(report["frames"]) == n and all(
        frame["width"] == 2*scene.SIZE and frame["height"] == scene.SIZE
        and frame["pts"] * Fraction(track["time_base"]) == Fraction(i, scene.FPS)
        for i, frame in enumerate(report["frames"])), "unexpected synthetic timeline")
    value = run("verify samples", args.ffmpeg, "-v", "error", "-xerror", "-threads", "1",
                "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "hash",
                "-hash", "sha256", "-")
    require(value.strip() == f"SHA256={digest}".encode(), "sensor samples or order differ")
    return path, digest


def gray(image):
    require(np.max(np.ptp(image, axis=-1)) <= 1, "unexpected chart color")
    return ((image[..., 0].astype(np.uint32) + 128) // 257).astype(np.uint8)


def compare(args, case):
    n = scene.CASES[case]
    with TemporaryDirectory() as temp:
        root = Path(temp)
        path, digest = recording(args, root, case)
        folder = root / "trace"
        folder.mkdir()
        env = dict(os.environ, FFMPEG=args.ffmpeg, FFPROBE=args.ffprobe,
                   REFRAME360_RAW_DIR=str(folder), REFRAME360_RAW_RGB="1")
        run("diagnostic export", args.diagnostic, "clip-export", "-", "--decoder", "software",
            "--color-grade", "none", "--strip-metadata", "-o", root / "export.mov",
            data=json.dumps(shot(path, n, args.yaw)).encode(), env=env)
        cfg = SimpleNamespace(layout="insta", proxy=False, backend=args.backend, frames=n,
                              start_frame=0, width=scene.WIDTH, height=scene.HEIGHT,
                              yaw=args.yaw, pitch=0, roll=0, fov=scene.FOV,
                              stabilization="camera", interpolation="reframe",
                              projection="rectilinear", end_view=None)
        native, reference = [], []

        def observe(actual, expected):
            native.append(gray(actual))
            reference.append(gray(expected))

        with s.open(path, lens="bare", backend=args.backend, seam="reframe") as src:
            require(src.info.start_pts == 0, "unexpected chart origin")
            comparison = fork.compare_sequence(cfg, src, folder, fork.trajectory(cfg),
                                               chart_interval=Fraction(1, scene.FPS), observe=observe)
            require(src.seam_updates == n and src.next() is None, "unexpected seam or frame count")
        truth = np.stack([scene.ideal(case, i, direction=args.direction) for i in range(n)])
        return dict(scene=case, sensor_sha256=digest, comparison=comparison,
                    native_raw=score(case, args.direction, truth, np.stack(native)),
                    reference_raw=score(case, args.direction, truth, np.stack(reference)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--diagnostic", required=True, help="instrumented pin, separate from the deployed CLI")
    parser.add_argument("--case", choices=["all", *scene.CASES], default="zero")
    parser.add_argument("--yaw", type=int, choices=(-90, 90), default=90)
    parser.add_argument("--direction", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    try:
        args.ffmpeg = shutil.which(os.environ.get("FFMPEG", "ffmpeg"))
        args.ffprobe = shutil.which(os.environ.get("FFPROBE", "ffprobe"))
        args.diagnostic = shutil.which(args.diagnostic)
        require(args.ffmpeg and args.ffprobe and args.diagnostic, "missing FFmpeg, FFprobe or diagnostic")
        args.encoder = lossless_hevc(run("encoders", args.ffmpeg, "-v", "error", "-encoders"))
        require(args.encoder, "FFmpeg needs libkvazaar or libx265")
        cases = scene.CASES if args.case == "all" else [args.case]
        result = dict(encoder=args.encoder[1], direction=args.direction,
                      diagnostic_sha256=hashlib.sha256(Path(args.diagnostic).read_bytes()).hexdigest(),
                      native_sha256=hashlib.sha256(Path(s._sisu360.__file__).read_bytes()).hexdigest(),
                      ffmpeg=run("version", args.ffmpeg, "-version").decode().split()[2],
                      cases=[compare(args, case) for case in cases])
        print(json.dumps(result, allow_nan=False))
    except (Mismatch, fork.Mismatch) as error:
        parser.error(str(error))
    except (OSError, KeyError, TypeError, RuntimeError, ValueError, subprocess.SubprocessError):
        parser.error("check the installed wheel and local diagnostic tools")


if __name__ == "__main__":
    main()
