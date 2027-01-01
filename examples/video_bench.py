"""Measure original-only video through an external FFmpeg encoder and verify all PTS.

Use SISU360_ORIGINAL. Output is temporary. No audio, display transform, consumer
timeline, proxy substitution or support inference. Use only confirmed profiles.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter as clock

import numpy as np
import sisu360 as s
from bench import peak_rss_bytes, run_diagnostic, summarize


class Mismatch(Exception):
    pass


def require(condition, message):
    if not condition:
        raise Mismatch(message)


def verify(path, args):
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,codec_name,time_base,width,height,pix_fmt,color_space,color_range,"
        "color_primaries,color_transfer,sample_aspect_ratio:frame=pts,width,height:stream_side_data=rotation",
        "-of", "json", str(path),
    ], capture_output=True, timeout=300)
    # A concealed frame can still have a valid PTS and a successful exit code.
    require(probe.returncode == 0 and not probe.stderr.strip(), "encoded video probe failed")
    result = json.loads(probe.stdout)
    stream, = result["streams"]
    require(stream["codec_name"] == "h264" and stream["codec_type"] == "video"
            and stream["pix_fmt"] == "yuv420p" and stream["color_space"] == "bt709"
            and (stream["width"], stream["height"]) == (args.width, args.height),
            "unexpected encoded format")
    require(stream.get("sample_aspect_ratio", "1:1") == "1:1"
            and not any(d.get("rotation") for d in stream.get("side_data_list", ())),
            "unexpected display geometry")
    require(stream.get("color_range", "tv") == "tv" and all(
        stream.get(label, "bt709") == "bt709" for label in ("color_primaries", "color_transfer")
    ), "unexpected encoded color information")
    frames = result["frames"]
    base = Fraction(stream["time_base"])
    require(len(frames) == args.frames and all(
        frame["pts"] * base == i / args.rate and (frame["width"], frame["height"]) ==
        (args.width, args.height) for i, frame in enumerate(frames)
    ), "encoded timestamp or count mismatch")


def encoded_difference(path, reference, args):
    """Compare corresponding decoded pixels after timing both encoding and verification."""
    verify(reference, args)

    def decode(clip):
        return subprocess.Popen([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(clip), "-map", "0:v:0",
            "-fps_mode", "passthrough", "-vf", "scale=in_color_matrix=bt709",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "-",
        ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    total = np.zeros(256, dtype=np.int64)
    worst_p95 = 0
    size = args.width * args.height * 3
    with decode(path) as a, decode(reference) as b:
        for _ in range(args.frames):
            first = np.frombuffer(a.stdout.read(size), np.uint8)
            second = np.frombuffer(b.stdout.read(size), np.uint8)
            require(first.size == second.size == size, "short encoded video")
            error = np.abs(first.astype(np.int16) - second)
            bins = np.bincount(error, minlength=256)
            total += bins
            worst_p95 = max(worst_p95, int(np.searchsorted(bins.cumsum(), 0.95 * size)))
        for decoder in (a, b):
            require(not decoder.stdout.read(1) and decoder.wait(timeout=60) == 0,
                    "unexpected decoder result")
    levels = np.arange(256, dtype=float)
    mse = np.average(levels ** 2, weights=total)
    return dict(mae=float(np.average(levels, weights=total)), worst_frame_p95=worst_p95,
                maximum=int(np.flatnonzero(total)[-1]), identical=bool(mse == 0),
                psnr_db=float(10 * np.log10(255 ** 2 / mse)) if mse else None)


def command(path, args):
    hardware = args.encoder == "h264_nvenc"
    limit = int(args.width * args.height * args.rate * (48 if hardware else 35) / 100)
    if hardware:
        tuning = ["-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", "18", "-b:v", "0"]
    elif args.encoder == "libopenh264":
        # OpenH264 has no CRF mode. Keep every input instant even under rate pressure.
        tuning = ["-profile:v", "high", "-rc_mode", "bitrate", "-b:v", str(limit),
                  "-allow_skip_frames", "0"]
    else:
        tuning = ["-preset", "fast", "-crf", "18", "-bufsize", str(2 * limit)]
    return [
        "ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "bgr48le",
        "-s", f"{args.width}x{args.height}", "-r", str(args.rate), "-i", "pipe:0",
        "-map", "0:v:0", "-vf", "scale=out_color_matrix=bt709:out_range=tv:"
        "flags=accurate_rnd+full_chroma_int,setparams=colorspace=bt709:range=tv:"
        "color_primaries=bt709:color_trc=bt709",
        "-c:v", args.encoder, *tuning, "-maxrate", str(limit),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(path),
    ]


def run(args, path):
    start = clock()
    timings = []
    prefetch = getattr(args, "prefetch", False)
    image = None
    interpolation = getattr(args, "interpolation", "bilinear")
    options = {"interpolation": interpolation} if interpolation != "bilinear" else {}
    with s.open(os.environ["SISU360_ORIGINAL"], backend=args.backend, layout=args.layout,
                lens=args.lens or "auto", motion=args.stabilization != "camera") as source:
        info = source.info
        require(not info.proxy and abs(info.fps - float(args.rate)) < 1e-6,
                "expected original at declared frame rate")
        require(all(getattr(info, field) in ("bt709", "unknown")
                    for field in ("matrix", "transfer", "primaries")), "expected BT.709 input")
        base = Fraction(info.num, info.den)
        # Join the sole reader before closing the source, also on an encoder failure.
        reader = ThreadPoolExecutor(max_workers=1) if prefetch else nullcontext()
        pending = None
        with reader as worker, subprocess.Popen(command(path, args), stdin=subprocess.PIPE,
                                                stderr=subprocess.DEVNULL) as encoder:
            try:
                for i in range(args.frames):
                    view = s.View(args.width, args.height, bits=16, yaw=args.yaw + args.step * i,
                                  fov=args.fov, projection=args.projection,
                                  stabilization=args.stabilization, **options)
                    a = clock()
                    if i == 0:
                        frame = source.seek_pts(args.start_pts)
                    else:
                        frame = pending.result() if pending is not None else source.next()
                    require(frame is not None, "source ended early")
                    require((frame.pts - args.start_pts) * base == i / args.rate,
                            "source timestamp mismatch")
                    if worker is not None and i + 1 < args.frames:
                        pending = worker.submit(source.next)
                    b = clock()
                    # Buffered writes have consumed or copied the previous image before reuse.
                    if args.reuse_output and image is not None:
                        frame.render_into(view, image)
                    else:
                        image = frame.render(view)
                    c = clock()
                    data = image.astype("<u2", copy=False)
                    require(encoder.stdin.write(memoryview(data).cast("B")) == data.nbytes,
                            "short encoder write")
                    timings.append((b - a, c - b, clock() - c))
                encoder.stdin.close()
                require(encoder.wait(timeout=300) == 0, "encoder failed")
            except BaseException:
                if encoder.poll() is None:
                    encoder.kill()
                raise
        decoded, downloads = source.decoded, source.downloads
        del frame, image, data, pending
    encoded = clock()
    verify(path, args)
    end = clock()
    decode, render, write = np.asarray(timings).T * 1000
    return dict(sisu360=s.__version__, platform=sys.platform, encoder=args.encoder,
                backend=info.backend, layout=info.layout, frames=args.frames, rate=str(args.rate),
                start_pts=args.start_pts, width=args.width, height=args.height,
                projection=args.projection, stabilization=args.stabilization, fov=args.fov,
                yaw=args.yaw, step=args.step, video_only=True, decoded=decoded, downloads=downloads,
                pixel_revision=getattr(s, "pixel_revision", None), interpolation=interpolation,
                reuse_output=args.reuse_output,
                prefetch=prefetch, render=summarize(render), write=summarize(write),
                **{"decode_wait" if prefetch else "decode": summarize(decode)},
                input_latency=summarize(decode + render + write), output_bytes=path.stat().st_size,
                parent_peak_rss_bytes=peak_rss_bytes(), encoded_s=encoded-start,
                verified_s=end-start, verified_fps=args.frames/(end-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("insta", "equirect", "max_eac"), default="insta")
    parser.add_argument("--lens", choices=("bare", "guard", "nd"))
    parser.add_argument("--backend", choices=("cpu", "nvdec", "cuda"), default="cpu")
    parser.add_argument("--encoder", choices=("libx264", "libopenh264", "h264_nvenc"),
                        default="libx264")
    parser.add_argument("--rate", type=Fraction, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--start-pts", type=int, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--yaw", type=float, default=0)
    parser.add_argument("--step", type=float, default=0)
    parser.add_argument("--fov", type=float, default=90)
    parser.add_argument("--interpolation", choices=("bilinear", "cubic", "bilinear_2x2"), default="bilinear")
    parser.add_argument("--projection", default="stereographic")
    parser.add_argument("--stabilization", default="camera")
    parser.add_argument("--prefetch", action="store_true",
                        help="overlap one next() with delivery and report wait instead of decode time")
    parser.add_argument("--reuse-output", action="store_true",
                        help="reuse the BGR16 array after each complete encoder write")
    parser.add_argument("--compare", action="store_true",
                        help="After timing, compare with a matched MP4 in SISU360_REFERENCE")
    parser.add_argument("--host-load", action="store_true",
                        help="sample aggregate machine load through verification (requires psutil)")
    args = parser.parse_args()
    require(not args.reuse_output or hasattr(s.Frame, "render_into"),
            "output reuse requires Frame.render_into")
    require(args.layout != "insta" or args.lens, "supply the verified lens profile")
    require(0 < args.frames <= 300000 and 0 < args.rate <= 240, "invalid count or rate")
    require(all(0 < d <= 16384 and d % 2 == 0 for d in (args.width, args.height)),
            "expected even video dimensions")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "clip.mp4"
        report = run_diagnostic(run, args, path)
        if args.compare:
            report["difference"] = encoded_difference(path, os.environ["SISU360_REFERENCE"], args)
        print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Keep local paths, private metadata and subprocess arguments out of reports.
        message = str(error) if isinstance(error, Mismatch) else type(error).__name__
        sys.exit(f"Video diagnostic failed ({message})")
