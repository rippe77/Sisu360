"""Time synchronous decoding and delivery of host views. NVDEC includes download.

The default reproduces the original one-frame seek/warmup and 30 sequential
requests. Cold seeks reopen the source each time without clearing OS caches.
Use --compare-seeks to replay those requests on one source and check every
selected PTS and image. Hashing and closing the source are outside the timers.
Run one configuration per process for an independent peak working set.
Use --backend cuda --gpu-profile for CUDA events per view set. This adds
overhead, including synchronization. Re-run without profiling for throughput.
Pool peaks cover that CUDA pool's lifetime (including warmup and other users),
exclude non-pool allocations such as NVDEC surfaces and can be unavailable.
Workspace peak is the largest individual projector allocation request.
"""
import argparse
import hashlib
import json
import math
import random
import sys
from time import perf_counter as clock

import numpy as np
import sisu360 as s

FOV_SWEEP_PERIOD = 60


def peak_rss_bytes():
    if sys.platform == "win32":
        import ctypes as c

        class Counters(c.Structure):
            # PROCESS_MEMORY_COUNTERS from psapi.h
            _fields_ = [("cb", c.c_uint32), ("faults", c.c_uint32),
                        ("peak", c.c_size_t), ("other", c.c_size_t * 7)]

        stats = Counters(c.sizeof(Counters))
        get_stats = c.windll.kernel32.K32GetProcessMemoryInfo
        get_stats.argtypes = [c.c_void_p, c.POINTER(Counters), c.c_uint32]
        if not get_stats(c.c_void_p(-1), c.byref(stats), stats.cb):
            raise c.WinError()
        return stats.peak

    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def summarize(samples_ms):
    p50, p95 = np.percentile(samples_ms, (50, 95))
    return dict(mean_ms=float(np.mean(samples_ms)), p50_ms=float(p50), p95_ms=float(p95))


def views_at(args, index):
    offset = index if args.pattern == "moving" else 0
    fov = args.fov
    if getattr(args, "fov_sweep", None):
        # Use the same request index for warmup, timed views and exact replay.
        low, high = args.fov_sweep
        half = FOV_SWEEP_PERIOD // 2
        step = half - abs(index % FOV_SWEEP_PERIOD - half)
        fov = ((half - step) * low + step * high) / half
    interpolation = getattr(args, "interpolation", "bilinear")
    options = {"interpolation": interpolation} if interpolation != "bilinear" else {}
    return [s.View(args.width, args.height, yaw=yaw + offset, pitch=args.pitch,
                   fov=fov, projection=args.projection, stabilization=args.stabilization,
                   bits=args.bits, **options)
            for yaw in args.yaw]


def gpu_summary(samples):
    if not samples:
        return {}
    profile = {stage: summarize([item[stage + "_ms"] for item in samples])
               for stage in ("kernel", "lens_flag", "output")}
    for key in ("output_bytes", "lens_flag_bytes"):
        profile[key] = sum(item[key] for item in samples)
    if all("optics_bytes" in item for item in samples):
        profile["optics_bytes"] = sum(item["optics_bytes"] for item in samples)
        profile["optics"] = summarize([item["optics_ms"] for item in samples])
    for key in ("workspace_peak_bytes", "pool_used_peak_bytes", "pool_reserved_peak_bytes"):
        profile[key] = max((item[key] for item in samples if key in item), default=None)
    return dict(gpu_profile=profile)


def sample(src, views, target=None, gpu_samples=None, outputs=None, signatures=None,
           *, skip=0, exact=False, retained=None):
    start = clock()
    if retained is not None:
        frame = retained
    elif target is None:
        for _ in range(skip):
            if src.next() is None:
                return None
        frame = src.next()
    else:
        frame = src.seek_pts(target) if exact else src.seek(target)
    selected = clock() if retained is None else start
    if frame is None:
        return None
    count = src.decoded
    if gpu_samples is not None:
        images, gpu = (frame._profile_views(views, outputs) if outputs
                       else frame._profile_views(views))
    elif outputs:
        for view, out in zip(views, outputs, strict=True):
            frame.render_into(view, out)
        images = outputs
    else:
        images = frame.render_views(views)
    delivered = clock()
    if outputs is not None and not outputs:
        # Keep one distinct owning array per view. This caller never exports
        # any image. Reuse starts at the second successful frame.
        outputs.extend(images)
    if gpu_samples is not None:
        gpu_samples.append(gpu)
    render_decodes = src.decoded - count
    if render_decodes:
        raise RuntimeError("rendering triggered another decode")
    if len(images) != len(views):
        raise RuntimeError("incomplete set of output views")
    if signatures is not None:
        # Check before reuse. Only compact signatures survive the call, never the pictures.
        signatures.append((frame.pts, tuple(hashlib.sha256(image).digest() for image in images)))
    return (selected - start) * 1000, (delivered - selected) * 1000, render_decodes


def open_source(args):
    options = {"motion": True} if args.stabilization != "camera" else {}
    return s.open(args.original, proxy=args.proxy, lens=args.lens,
                  backend=args.backend, layout=args.layout, **options)


def demux_reads(src, opened, warmed=None):
    """Split cumulative AVIO bytes at the same boundaries as the wall timers."""
    if opened is None:  # Older wheels lack this counter.
        return None
    ready = opened if warmed is None else warmed
    total = src.demux_bytes
    return dict(open=opened, warmup=ready - opened, timed=total - ready, total=total)


def retained_seeks(args, requests, outputs, *, ordered=False, mark=None):
    warmup = args.warmup if ordered else 0
    warmup_decoded = 0
    times = []
    gpu_samples = [] if args.gpu_profile else None
    start = clock()
    with open_source(args) as src:
        opened = (clock() - start) * 1000
        initial = getattr(src, "demux_bytes", None)
        warmed = None
        for i, (target, expected) in enumerate(requests):
            if mark and i == warmup:
                mark("ordered_seeks" if ordered else "retained_seeks")
            actual = []
            timing = sample(src, views_at(args, i), target,
                            gpu_samples if i >= warmup else None, outputs, actual, exact=ordered)
            if timing is None or actual[0] != expected:
                raise ValueError(f"retained seek {i} returned a different timestamp or image")
            if i < warmup:
                warmup_decoded = src.decoded
                if i + 1 == warmup:
                    warmed = getattr(src, "demux_bytes", None)
            else:
                times.append(timing)
        if mark:
            mark()
        decoded = src.decoded
        downloads = getattr(src, "downloads", None)
        reads = demux_reads(src, initial, warmed)
    sought, rendered, render_decodes = np.array(times).T
    total = summarize(sought + rendered)
    return dict(matched=len(times), open_ms=opened, decoded=decoded, warmup_decoded=warmup_decoded,
                demux_bytes=reads,
                decoded_frame_downloads=downloads, render_decodes=int(render_decodes.sum()),
                seek=summarize(sought), render=summarize(rendered), total=total,
                including_open_mean_ms=total["mean_ms"] + opened / len(times),
                **gpu_summary(gpu_samples))


def cold_seeks(args, duration, outputs=None, *, mark=None):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("random seeks require known source duration")
    rng = random.Random(args.seek_seed)
    times = []
    signatures = [] if args.compare_seeks else None
    targets = [rng.random() * duration for _ in range(args.seeks)]
    gpu_samples = [] if args.gpu_profile else None
    decoded = 0
    downloads = 0
    reads = None
    if mark:
        mark("cold_seeks")
    for i, target in enumerate(targets):
        views = views_at(args, i)
        start = clock()
        with open_source(args) as src:
            opened = (clock() - start) * 1000
            initial = getattr(src, "demux_bytes", None)
            timing = sample(src, views, target, gpu_samples, outputs, signatures)
            if timing is None:
                raise ValueError("random seek returned no frame within source duration")
            times.append((opened, *timing))
            decoded += src.decoded
            current = demux_reads(src, initial)
            if current is not None:
                reads = current if reads is None else {k: reads[k] + v for k, v in current.items()}
            transferred = getattr(src, "downloads", None)
            if downloads is None or transferred is None:
                downloads = None
            else:
                downloads += transferred
    if mark:
        mark()
    opened, sought, rendered, render_decodes = np.array(times).T
    result = dict(count=len(times), seed=args.seek_seed, decoded=decoded, demux_bytes=reads,
                  decoded_frame_downloads=downloads, render_decodes=int(render_decodes.sum()),
                  open=summarize(opened), seek=summarize(sought), render=summarize(rendered),
                  total=summarize(opened + sought + rendered), **gpu_summary(gpu_samples))
    if signatures is not None:
        result["retained"] = retained_seeks(args, zip(targets, signatures, strict=True), outputs,
                                            mark=mark)
    return result


def benchmark(args, *, mark=None):
    signatures = [] if args.compare_stride else None
    start = clock()
    with open_source(args) as src:
        opened = (clock() - start) * 1000
        info = src.info
        initial = getattr(src, "demux_bytes", None)
        warmed = None
        times = []
        gpu_samples = [] if args.gpu_profile else None
        outputs = [] if args.reuse_output else None
        first_seek = None
        warmup_decoded = 0
        retained = None
        if args.retain_first:
            start = clock()
            retained = src.seek(0)
            first_seek = (clock() - start) * 1000
            if retained is None:
                raise ValueError("no picture at the start of the source")
            warmup_decoded = src.decoded
            warmed = getattr(src, "demux_bytes", None)
        for i in range(args.warmup + args.frames):
            if mark and i == args.warmup:
                mark("retained_frame" if retained is not None else "sequential")
            # Prepare the request before timing either fixed or moving views.
            seek_first = i == 0 and args.warmup and retained is None
            timing = sample(src, views_at(args, i), 0 if seek_first else None,
                            gpu_samples if i >= args.warmup else None, outputs, signatures,
                            retained=retained,
                            skip=args.compare_stride - 1 if i and args.compare_stride else 0)
            if timing is None:
                break
            if i < args.warmup:
                if seek_first:
                    first_seek = timing[0]
                warmup_decoded = src.decoded
                if i + 1 == args.warmup:
                    warmed = getattr(src, "demux_bytes", None)
            else:
                times.append(timing)
        if not times:
            raise ValueError("no frames to measure after warmup")
        if mark:
            mark()
        decoded = src.decoded
        downloads = getattr(src, "downloads", None)
        reads = demux_reads(src, initial, warmed)
        if retained is not None and (decoded != warmup_decoded or (reads and reads["timed"])):
            raise RuntimeError("retained projection advanced the input")
    ordered = None
    if signatures is not None:
        # Replay the actual absolute PTS, including warmup and nonuniform intervals.
        requests = ((record[0], record) for record in signatures)
        ordered = retained_seeks(args, requests, outputs, ordered=True, mark=mark)
        ordered["stride"] = args.compare_stride
    seeks = cold_seeks(args, info.duration, outputs, mark=mark) if args.seek_seed is not None else None
    peak = peak_rss_bytes()
    decode, render, render_decodes = np.array(times).T
    total = summarize(decode + render)
    # Whitelist fields. Never include command lines, filenames or raw metadata.
    return dict(
        platform=sys.platform, python=sys.version.split()[0], sisu360=s.__version__,
        numpy=np.__version__, model=info.model, layout=info.layout, proxy=info.proxy,
        tracks=info.tracks, source_width=info.width, source_height=info.height,
        source_fps=info.fps, lens=info.lens, backend=info.backend, fallback=info.fallback,
        decoded_frame_downloads=downloads, demux_bytes=reads,
        expected_host_output_downloads=(len(times) + args.warmup) * len(args.yaw) if info.backend == "cuda" else 0,
        width=args.width, height=args.height, bits=args.bits, views=len(args.yaw),
        stabilization=args.stabilization, pattern=args.pattern, yaw=args.yaw, pitch=args.pitch, fov=args.fov,
        pixel_revision=getattr(s, "pixel_revision", None), interpolation=args.interpolation,
        projection=args.projection, output_bytes_per_frame=(
            args.width * args.height * 3 * len(args.yaw) * (args.bits // 8)),
        requested_frames=args.frames, frames=len(times), complete=len(times) == args.frames,
        retain_first=args.retain_first,
        warmup=args.warmup, warmup_decoded=warmup_decoded, decoded=decoded,
        render_decodes=int(render_decodes.sum()), open_ms=opened, seek0_ms=first_seek,
        decode=summarize(decode), render=summarize(render), **total,
        fps=1000 / total["mean_ms"], peak_rss_bytes=peak, seeks=seeks,
        **({"fov_sweep": dict(low=args.fov_sweep[0], high=args.fov_sweep[1],
                              waveform="triangle", period_requests=FOV_SWEEP_PERIOD)}
           if args.fov_sweep else {}),
        **({"ordered_seeks": ordered} if ordered else {}),
        **gpu_summary(gpu_samples),
        **({"reuse_output": True} if args.reuse_output else {}),
    )


def run_diagnostic(action, args, *extra, track_passes=False):
    if args.host_load:
        from host_load import measure
        return measure(action, args, *extra, track_passes=track_passes)
    return action(args, *extra)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original")
    p.add_argument("--proxy", default="")
    p.add_argument("--lens", default="auto")
    p.add_argument("--backend", default="cpu")
    p.add_argument("--reuse-output", action="store_true",
                   help="write into the first set of host arrays on subsequent frames")
    p.add_argument("--gpu-profile", action="store_true",
                   help="collect event timings, projector bytes and memory pool peaks")
    p.add_argument("--layout", default="auto")
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--width", type=int, default=1920, help="16:9 output width")
    p.add_argument("--bits", type=int, choices=(8, 16), default=8)
    p.add_argument("--interpolation", choices=("bilinear", "cubic", "bilinear_2x2"), default="bilinear")
    p.add_argument("--projection", default="rectilinear")
    p.add_argument("--stabilization", default="camera", choices=("camera", "world", "camera_heading", "fpv"))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--views", type=int, default=1)
    group.add_argument("--analysis", action="store_true",
                       help="four cardinal views at pitch -5 and horizontal FOV 110")
    p.add_argument("--warmup", type=int, default=1,
                   help="discard initial frames including seek(0), or 0 to start with next()")
    p.add_argument("--retain-first", action="store_true",
                   help="seek once before warmup and time only delivery from the first picture")
    p.add_argument("--pattern", choices=("fixed", "moving"), default="fixed",
                   help="moving adds one degree of yaw per request")
    p.add_argument("--fov-sweep", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="vary horizontal FOV linearly from LOW to HIGH and back every "
                        f"{FOV_SWEEP_PERIOD} requests including warmup, independently of yaw")
    p.add_argument("--seek-seed", type=int, help="also measure seeded cold random seeks")
    p.add_argument("--compare-seeks", action="store_true",
                   help="repeat the same seeks on one open source and verify timestamps and images")
    p.add_argument("--compare-stride", type=int, metavar="N",
                   help="render every Nth decoded instant and compare with ordered exact PTS seeks")
    p.add_argument("--seeks", type=int, help="cold seeks per run (default 30 with --seek-seed)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--host-load", action="store_true",
                   help="sample aggregate machine load during this run (requires psutil)")
    args = p.parse_args()
    if args.reuse_output and not hasattr(s.Frame, "render_into"):
        p.error("--reuse-output requires a package with Frame.render_into")
    if args.gpu_profile and args.backend != "cuda":
        p.error("--gpu-profile requires --backend cuda")
    if args.gpu_profile and not hasattr(s.Frame, "_profile_views"):
        p.error("--gpu-profile requires a CUDA-enabled package with profiling support")
    if args.frames < 1 or args.views < 1 or args.width < 2 or args.warmup < 0:
        p.error("frames and views must be positive, width >= 2 and warmup >= 0")
    if args.retain_first and (args.compare_stride is not None or args.seek_seed is not None):
        p.error("--retain-first cannot be combined with seeking benchmarks")
    if args.compare_seeks and args.seek_seed is None:
        p.error("--compare-seeks requires --seek-seed")
    if args.compare_stride is not None and args.compare_stride < 1:
        p.error("--compare-stride requires a positive interval")
    if args.seeks is not None and (args.seek_seed is None or args.seeks < 1):
        p.error("--seeks requires --seek-seed and a positive count")
    args.seeks = args.seeks or 30
    args.height = args.width * 9 // 16
    args.yaw = [0, 90, 180, -90] if args.analysis else [90 * i for i in range(args.views)]
    args.pitch, args.fov = (-5, 110) if args.analysis else (0, 90)
    if args.fov_sweep:
        if args.analysis:
            p.error("--fov-sweep cannot be combined with --analysis")
        # Validate both extrema even if the run ends before reaching HIGH.
        limits = {"rectilinear": 145, "panini": 175, "fisheye": 220, "stereographic": 340}
        if args.projection not in limits:
            p.error("--fov-sweep requires a known projection")
        low, high = args.fov_sweep
        if not 5 <= low < high <= limits[args.projection]:
            p.error(f"--fov-sweep requires 5 <= LOW < HIGH <= {limits[args.projection]}")
        args.fov = low
    try:
        result = run_diagnostic(benchmark, args, track_passes=True)
    except (ValueError, RuntimeError) as error:
        p.error(str(error))
    if args.json:
        print(json.dumps(result, allow_nan=False))
        return
    print(result["model"], result["backend"], "proxy", result["proxy"],
          "open_ms", round(result["open_ms"], 2), "seek0_ms", result["seek0_ms"])
    print("frames", result["frames"], "views", result["views"], "width", args.width,
          "decoded", result["decoded"], "fps", round(result["fps"], 2))
    if args.retain_first:
        print("Retained first picture. Throughput measures view sets per second without decoding.")
    if args.fov_sweep:
        print("Horizontal FOV sweep", result["fov_sweep"])
    if not result["complete"]:
        print("short input, requested", args.frames, "measured", result["frames"])
    print("p50/p95 ms for decode, render+deliver, total")
    stages = (result["decode"], result["render"], result)
    print(np.round([[stage[key] for stage in stages] for key in ("p50_ms", "p95_ms")], 2))
    print("peak_rss_bytes", result["peak_rss_bytes"])
    if args.host_load:
        print("Host load", result["host_load"])
    if args.reuse_output:
        print("Host arrays set for reuse after the first frame")
    if args.gpu_profile:
        print("GPU profile", result["gpu_profile"])
    if result["seeks"]:
        print("cold seeks", result["seeks"])
    if args.compare_stride:
        print("ordered seeks", result["ordered_seeks"])


if __name__ == "__main__":
    main()
