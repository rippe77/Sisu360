"""Time a private moving 4K X4 shot. Only aggregate measurements go to stdout."""

import argparse
from fractions import Fraction
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import sisu360 as s

from bench_reference_shot import encode_pipe
from compare_fork import (Mismatch, check_export, decoded_hashes, ffmpeg, probe_output,
                          require)
from compare_shot import shot_settings
from host_load import measure
from shot_cache import identity, save_reference


RATE = Fraction(30000, 1001)
FRAMES = 1350
CASES = ("upstream", "fork", "cpu", "upload", "pipe", "roundtrip", "device", "prefetch")
GROUPS = {"upstream": "x264", "cpu": "x264", "upload": "x264",
          "fork": "nvenc", "pipe": "nvenc",
          "roundtrip": "opencv", "device": "opencv", "prefetch": "opencv"}


def settings(count, *, shutter=None):
    require(2 <= count <= FRAMES, "expected 2 to 1350 frames")
    # Cache keys include the serialized shot. Preserve the original integer
    # default, normalize signed zero and keep fractional CLI values exact.
    if shutter is None or shutter == 180:
        shutter = 180
    else:
        shutter = float(shutter) if shutter else 0.0
    require(0 <= shutter <= 360, "shutter must be in [0, 360]")
    # The last sample is one frame before the end of one full revolution.
    return SimpleNamespace(width=3840, height=2160, frames=count, rate=RATE, layout="insta",
                           proxy=False, original=True, start=30, advance=1, freeze=0,
                           projection="stereographic", stabilization="world", ease="linear",
                           yaw=68, end_yaw=68 + 360 * (count - 1) / FRAMES,
                           pitch=-5, end_pitch=-5, fov=110, end_fov=110, shutter=shutter,
                           end_shutter=shutter, allow_vfi_fallback=True)


def reference(case, args, env, original, payload, movie):
    upstream = case == "upstream"
    executable = env["SISU360_JOSH" if upstream else "SISU360_FORK"]
    command = [executable, "clip-export", "-", "--strip-metadata", "--color-grade", "rec709",
               "-o", str(movie)]
    if not upstream:
        command.extend(["--decoder", "nvdec", "--encoder", "nvenc"])
    job = json.dumps(payload, allow_nan=False).encode()
    start = perf_counter()
    run = subprocess.run(command, env=env, input=job, capture_output=True, timeout=3600)
    elapsed = perf_counter() - start
    require(run.returncode == 0, "reference export failed")
    encoder = "libx264" if upstream else "h264_nvenc"
    decoder = "software" if upstream else "nvdec"
    # The upstream 0.6.8 CLI predates the fork's codec selection fields.
    colour = check_export(args, run.stdout, original, movie, RATE, encoder=encoder,
                          decoder=decoder, upstream=upstream)
    require(colour == "Rec.709", "benchmark requires Rec.709")
    return dict(seconds=elapsed)


def native(case, args, env, original, movie):
    command = [env["SISU360_EXPORT"], "--benchmark", str(original), str(movie),
               str(args.frames), case]
    start = perf_counter()
    run = subprocess.run(command, env=env, capture_output=True, timeout=3600)
    elapsed = perf_counter() - start
    require(run.returncode == 0, "native in-memory export failed")
    values = run.stdout.split()
    staged = case in ("prepared", "replay")
    require(len(values) == (7 if staged else 6), "unexpected writer diagnostics")
    peak, total, render, upload, writer, flush = values[:6]
    selected = {"prepared_writer_s": float(values[-1])} if staged else {}
    return dict(seconds=elapsed, peak_packet_bytes=int(peak), payload_bytes=int(total),
                draw_s=float(render), upload_s=float(upload), write_s=float(writer),
                flush_s=float(flush), **selected)


def sisu(case, args, env, original, spec, movie):
    if GROUPS[case] == "opencv":
        return native(case, args, env, original, movie)
    run = SimpleNamespace(**vars(args), backend="cpu" if case == "cpu" else "cuda",
                          bgr_pipe=True, prefetch=getattr(args, "pipe_prefetch", False), stage_timing=False)
    encoder = "h264_nvenc" if case == "pipe" else "libx264"
    report = encode_pipe(run, env, original, "", spec, movie, encoder=encoder,
                         software_decode=case == "upload")
    report["seconds"] = report.pop("render_encode_s")
    if run.prefetch:
        report["prefetch"] = True
    return report


def verify(args, env, movie):
    # All groups produce 8-bit 4:2:0 H.264. Verify timing and all decoded
    # planes with a software decoder, outside the measured export window.
    tick = probe_output(args, movie, RATE, tags=("bt709", "bt709"), encoder="libx264")
    return decoded_hashes(args, env["FFMPEG"], movie, tick, RATE, encoder="libx264")


def movie_digest(movie):
    checksum = hashlib.sha256()
    with movie.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            checksum.update(chunk)
    return checksum.digest()


def verify_once(args, env, movie, checked, cache=None):
    """Reuse a full verification only for a byte-identical MP4 on the same contract."""
    digest = movie_digest(movie)
    if digest in checked:
        return checked[digest]
    if cache is None:
        checked[digest] = verify(args, env, movie)
        return checked[digest]

    # Bump the contract when changing the stream, timestamp or hash checks.
    contract = ["export-yuv-v1", args.width, args.height, args.frames, str(RATE),
                identity(env["FFMPEG"]), identity(env["FFPROBE"])]
    key = hashlib.sha256(digest + json.dumps(contract).encode()).digest()
    entry = cache / (key.hex() + ".sisu360-export")
    if entry.exists():
        manifest = entry / "frames.json"
        require(manifest.stat().st_size <= 100 * (args.frames + 1), "oversized export cache")
        rows = json.loads(manifest.read_bytes())
        require(isinstance(rows, list) and len(rows) == args.frames + 1
                and all(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) for s in rows),
                "invalid export cache")
        hashes = [value.encode("ascii") for value in rows[1:]]
        require(rows[0] == hashlib.sha256(key + b"".join(hashes)).hexdigest(),
                "export cache checksum mismatch")
    else:
        hashes = verify(args, env, movie)
        seal = hashlib.sha256(key + b"".join(hashes)).hexdigest()
        save_reference(entry, [seal] + [value.decode("ascii") for value in hashes], None, False)
    checked[digest] = hashes
    return hashes


def inputs(args):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("REFRAME360_RAW_") or key in ("REFRAME360_INTERPOLATOR", "DEVENV_STATE"):
            env.pop(key)
    for key in ("FFMPEG", "FFPROBE"):
        binary = shutil.which(env.get(key, key.lower()))
        require(binary, f"missing {key}")
        env[key] = str(Path(binary).resolve())
        version = ffmpeg(binary, "version", "-version").split()
        require(len(version) >= 3 and version[:2] == [key.lower().encode(), b"version"]
                and version[2].removeprefix(b"n").split(b"-")[0].split(b".")[:2] == [b"9", b"1"],
                "benchmark requires FFmpeg 9.1")
    original = Path(env["SISU360_ORIGINAL"]).resolve(strict=True)
    # inspect() may skip the HEVC probe which supplies the range and matrix.
    with s.open(original, lens="bare", motion=True, orientation="reframe") as source:
        info = source.info
    require(info.model == "Insta360 X4" and info.tracks == 2 and not info.proxy
            and info.motion_step_pts > 0 and Fraction(info.den, info.num * info.motion_step_pts) == RATE
            and info.motion_frames >= args.start + args.frames
            and info.matrix == "bt709" and info.range in ("tv", "pc"),
            "expected a long enough tagged bare X4 original at 30000/1001 fps")
    return env, original


def benchmark(opts):
    args = settings(opts.frames)
    cases = opts.case or CASES
    args.host_buffer = getattr(opts, "host_buffer", "allocate")
    require(args.host_buffer != "pinned" or "cpu" not in cases,
            "select CUDA pipe or upload cases to measure pinned output")
    args.pipe_prefetch = getattr(opts, "pipe_prefetch", False)
    if args.host_buffer != "allocate" or args.pipe_prefetch:
        require(any(c in ("cpu", "pipe", "upload") for c in cases), "select a Sisu360 pipe case")
    require(opts.repeat > 0 and len(set(cases)) == len(cases), "invalid case list or repeat count")
    retained = getattr(opts, "keep_first", None)
    if retained is not None:
        # Private recordings and even derived examples must stay out of version control.
        require(not retained.exists(), "choose a new private output directory")
    env, original = inputs(args)
    spec, payload = shot_settings(args, original, RATE, 16)
    if retained is not None:
        retained.mkdir()
    reference_pixels = {}
    checked = {}
    failed = False
    with TemporaryDirectory(dir=opts.work) as temp:
        for iteration in range(opts.repeat):
            for case in (cases if iteration % 2 == 0 else reversed(cases)):
                movie = Path(temp).resolve() / f"{iteration}-{case}.mp4"
                if case in ("upstream", "fork"):
                    job = (reference, case, args, env, original, payload, movie)
                else:
                    job = (sisu, case, args, env, original, spec, movie)
                result = measure(*job) if opts.host_load else job[0](*job[1:])
                hashes = verify_once(args, env, movie, checked, getattr(opts, "verification_cache", None))
                if retained is not None and iteration == 0:
                    shutil.copyfile(movie, retained / f"{case}.mp4")
                group = GROUPS[case]
                baseline, expected = reference_pixels.setdefault(group, (case, hashes))
                changed = [i for i, (x, y) in enumerate(zip(expected, hashes, strict=True)) if x != y]
                failed |= bool(changed)
                print(json.dumps(dict(case=case, run=iteration + 1, frames=args.frames,
                                      fps=args.frames / result["seconds"], bytes=movie.stat().st_size,
                                      compared_with=baseline, different_yuv_frames=len(changed),
                                      first_different_frame=changed[0] if changed else None,
                                      **result), allow_nan=False), flush=True)
                movie.unlink()
    # Report every requested route even if one encoder group disagrees.
    require(not failed, "decoded images differ within the same encoder group")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--pipe-prefetch", action="store_true", help="decode one ahead in Sisu360 pipe cases")
    parser.add_argument("--host-buffer", choices=("allocate", "reuse", "pinned"), default="allocate",
                        help="select BGR16 allocation for Sisu360 pipe cases only")
    parser.add_argument("--host-load", action="store_true")
    parser.add_argument("--work", type=Path, help="existing local directory for temporary exports")
    parser.add_argument("--verification-cache", type=Path, help="private verified MP4 checksum directory")
    parser.add_argument("--keep-first", type=Path,
                        help="new private directory to retain first-pass movies for quality checks")
    opts = parser.parse_args()
    try:
        benchmark(opts)
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError):
        parser.error("check the authorized input, benchmark executables, SDKs and local space")


if __name__ == "__main__":
    main()
