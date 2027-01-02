"""Separate X4 shot stages and measure the GPU writer with pre-rendered pictures."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import sisu360 as s

from bench_export_matrix import RATE, inputs, native, settings, verify_once
from compare_fork import Mismatch, require
from compare_shot import shot_settings
from host_load import measure

ROUTES = ("cpu", "upload", "cuda", "prefetch")
WRITERS = ("device", "prepared")
ISOLATED = ("draw", "prefetch", "replay")
REPLAY_PICTURES = 30


def distribution(samples):
    ordered = sorted(x * 1000 for x in samples)
    require(ordered and all(math.isfinite(x) and x >= 0 for x in ordered), "invalid stage times")
    return dict(mean=fmean(ordered), p50=median(ordered), p95=ordered[math.ceil(.95 * len(ordered)) - 1])


def stages(route, args, original, spec, warmup):
    start = perf_counter()
    shot = s.open_shot(original, spec, lens="bare", backend="cpu" if route == "cpu" else "cuda",
                       prefetch=route == "prefetch", software_decode=route == "upload")
    opened = perf_counter()
    samples = []
    for index in range(args.frames):
        before = perf_counter()
        image, data = shot._render_timed(index)
        data["wall_s"] = perf_counter() - before
        require(image.shape == (args.height, args.width, 3) and image.itemsize == spec.bits // 8,
                "unexpected output image")
        del image
        if not index:
            first = data["wall_s"]
        if index >= warmup:
            samples.append(data)
    # Prefetch measures the next selected picture while projecting the
    # current one. GPU event times are nested in exposure wall time.
    times = {key: distribution(row[key] for row in samples)
             for key in samples[0] if key.endswith("_s")}
    totals = {key: sum(row[key] for row in samples)
              for key in samples[0] if not key.endswith("_s") and "peak" not in key}
    peak = max(row["cuda_workspace_peak_bytes"] for row in samples)
    return dict(open_s=opened - start, first_s=first, warmup=warmup, steady=len(samples),
                bits=spec.bits, ms=times, steady_totals=totals, workspace_peak_bytes=peak,
                probes=shot.info.stream_probes, **shot._decoder_counts())


def draw_only(args, env, original):
    """Time the same synchronous prefetched GPU draws without creating a writer."""
    start = perf_counter()
    run = subprocess.run([env["SISU360_EXPORT"], "--draw", str(original), str(args.frames)],
                         env=env, capture_output=True, timeout=3600)
    elapsed = perf_counter() - start
    fields = run.stdout.split()
    require(run.returncode == 0 and len(fields) == 2 and int(fields[0]) == args.frames,
            "incomplete native draw control")
    seconds = float(fields[1])
    require(math.isfinite(seconds) and 0 < seconds <= elapsed, "invalid draw time")
    return dict(seconds=elapsed, draw_s=seconds)


def run(opts):
    args = settings(opts.frames)
    shutter = getattr(opts, "shutter", None)
    if shutter is not None:
        require(not (opts.writer or opts.isolate), "writer controls use a fixed shutter")
        require(0 <= shutter <= 360, "shutter must be in [0, 360]")
        args.shutter = args.end_shutter = shutter
    require(opts.repeat > 0, "positive repeat count required")
    if opts.writer:
        require(args.frames <= 36, "writer control accepts at most 36 pictures")
        routes = WRITERS
    elif opts.isolate:
        require(args.frames > REPLAY_PICTURES, "isolation requires more than 30 pictures")
        routes = ISOLATED
    else:
        require(0 <= opts.warmup < args.frames, "warmup must leave at least one measured frame")
        routes = opts.route or ROUTES
    env, original = inputs(args)
    spec, _ = shot_settings(args, original, RATE, opts.bits)
    checked = {}
    prefixes = {}
    with TemporaryDirectory(dir=opts.work) as folder:
        for iteration in range(opts.repeat):
            for route in (routes if iteration % 2 == 0 else reversed(routes)):
                movie = None
                if route == "draw":
                    job = (draw_only, args, env, original)
                elif opts.writer or opts.isolate:
                    movie = Path(folder).resolve() / f"{iteration}-{route}.mp4"
                    job = (native, route, args, env, original, movie)
                else:
                    job = (stages, route, args, original, spec, opts.warmup)
                row = measure(*job) if opts.host_load else job[0](*job[1:])
                if movie is not None:
                    # Each control must be repeatable. Replay has a different timeline
                    # after its 30 unique frames so only its prefix matches prefetch.
                    group = "matched" if opts.writer else route
                    cache = checked.setdefault(group, {})
                    hashes = verify_once(args, env, movie, cache, getattr(opts, "verification_cache", None))
                    require(len(cache) == 1, "writer controls produced different MP4 bytes")
                    if opts.writer:
                        row.update(identical_mp4=True)
                    else:
                        prefixes[group] = hashes[:REPLAY_PICTURES]
                        require(all(p == prefixes[group] for p in prefixes.values()),
                                "writer replay prefix mismatch")
                        if route == "replay":
                            row.update(replayed_pictures=REPLAY_PICTURES)
                    row.update(bytes=movie.stat().st_size)
                    movie.unlink()
                print(json.dumps(dict(route=route, frames=args.frames, shutter=args.shutter,
                                      run=iteration + 1, **row),
                                 allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--route", choices=ROUTES, action="append")
    mode.add_argument("--writer", action="store_true", help="compare direct and staged 4K BGR8 input")
    mode.add_argument("--isolate", action="store_true",
                      help="compare prefetch with no writer and a writer cycling 30 prepared pictures")
    parser.add_argument("--frames", type=int, default=36)
    parser.add_argument("--shutter", type=float, help="constant shutter in degrees for host draws")
    parser.add_argument("--warmup", type=int, help="exclude the first N draws from the stage distribution")
    parser.add_argument("--bits", type=int, choices=(8, 16))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--host-load", action="store_true")
    parser.add_argument("--verification-cache", type=Path, help="private verified MP4 checksum directory")
    parser.add_argument("--work", type=Path)
    opts = parser.parse_args()
    if (opts.writer or opts.isolate) and (opts.warmup is not None or opts.bits is not None):
        parser.error("writer diagnostics always use every picture at 8 bits")
    opts.warmup = 4 if opts.warmup is None else opts.warmup
    opts.bits = opts.bits or 8
    try:
        run(opts)
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError):
        parser.error("check the authorized input, installed library and benchmark programs")


if __name__ == "__main__":
    main()
