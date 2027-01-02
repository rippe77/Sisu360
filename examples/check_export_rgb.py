"""Check RGB48 before H.264 conversion on the moving 4K X4 export benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import sisu360 as s

from bench_export_matrix import FRAMES, RATE, inputs, reference, settings
from compare_fork import Mismatch, require
from compare_shot import shot_settings
from host_load import measure
from shot_cache import cache_path, save_reference


def frame_hashes(args, text):
    lines = text.splitlines()
    require("#hash: SHA256" in lines and f"#tb 0: {1/RATE}" in lines
            and "#codec_id 0: rawvideo" in lines
            and f"#dimensions 0: {args.width}x{args.height}" in lines,
            "unexpected RGB48 hash or clock")
    rows = []
    for line in lines:
        if not line or line.startswith("#"):
            continue
        fields = [part.strip() for part in line.split(",")]
        require(len(fields) == 6 and all(item.isdigit() for item in fields[:5])
                and re.fullmatch("[0-9a-f]{64}", fields[5]), "invalid RGB48 framehash")
        index = len(rows)
        require(tuple(map(int, fields[:5])) == (0, index, index, 1, args.width * args.height * 6),
                "unexpected RGB48 clock or packet size")
        rows.append(fields[5])
    require(len(rows) == args.frames, "incomplete RGB48 framehash")
    return rows


def control(opts, args, env, original, payload):
    diagnostic = str(opts.diagnostic.resolve(strict=True))
    entry = None
    if opts.reference_cache:
        entry = cache_path(opts.reference_cache, payload, original, diagnostic, env["FFMPEG"],
                           ["raw-rgb48-v1", opts.reference])
        if entry.exists():
            rows = json.loads((entry / "frames.json").read_bytes())
            require(isinstance(rows, list) and len(rows) == args.frames
                    and all(isinstance(row, str) and re.fullmatch("[0-9a-f]{64}", row)
                            for row in rows), "invalid private RGB48 cache")
            return rows, True
    env["SISU360_JOSH" if opts.reference == "upstream" else "SISU360_FORK"] = diagnostic
    env["REFRAME360_RAW_FRAMEHASH"] = "1"
    with TemporaryDirectory(dir=opts.work) as temp:
        movie = Path(temp).resolve() / "clip.mp4"
        reference(opts.reference, args, env, original, payload, movie)
        # clip-export stages the MP4 under a process-specific name.
        traces = list(movie.parent.glob("clip.mp4*.rgb48.framehash"))
        require(len(traces) == 1, "expected one framehash, check the diagnostic patch")
        rows = frame_hashes(args, traces[0].read_text(encoding="ascii"))
        if entry:
            save_reference(entry, rows, Path(temp), False)
    return rows, False


def compare_frames(shot, args, hashes, mode):
    """Compare complete RGB48LE frames, with at most one pending checksum."""
    require(len(hashes) == args.frames and args.frames > 0, "unexpected reference hash count")
    if mode == "opencv":
        try:
            import cv2 as cv
        except ImportError:
            raise Mismatch("OpenCV is required for --hash-mode opencv") from None
    shape = (args.height, args.width, 3)
    target = np.empty(shape, dtype="<u2") if mode != "serial" else None
    changed = []

    def matches(bgr, expected):
        if mode == "serial":
            rgb = np.ascontiguousarray(bgr[..., ::-1], dtype="<u2")
        else:
            rgb = target
            if mode == "opencv":
                rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB, dst=target)
            else:
                for i in range(3):
                    rgb[..., i] = bgr[..., 2 - i]
        return hashlib.sha256(rgb).hexdigest() == expected

    start = perf_counter()
    # render() returns a new NumPy-owned array. Finish comparing picture
    # i-1 before submitting i, so a slow hash cannot queue an entire shot.
    pool = ThreadPoolExecutor(max_workers=1) if mode != "serial" else nullcontext()
    with pool as worker:
        pending = None
        for i, expected in enumerate(hashes):
            bgr = shot.render(i)
            require(bgr.shape == shape and bgr.dtype == np.uint16, "invalid BGR16 output")
            if worker is None:
                if not matches(bgr, expected):
                    changed.append(i)
                continue
            if pending is not None and not pending.result():
                changed.append(i - 1)
            pending = worker.submit(matches, bgr, expected)
        if pending is not None and not pending.result():
            changed.append(args.frames - 1)
    return dict(different_rgb48_frames=len(changed), first_difference=changed[0] if changed else None,
                hash_mode=mode, compare_s=perf_counter() - start)


def compare(opts):
    args = settings(opts.frames)
    env, original = inputs(args)
    spec, payload = shot_settings(args, original, RATE, 16)
    hashes, cached = control(opts, args, env, original, payload)
    failed = False
    for route in opts.route or ("cpu", "upload", "cuda", "prefetch"):
        shot = s.open_shot(original, spec, backend="cpu" if route == "cpu" else "cuda",
                           lens="bare", software_decode=route == "upload", prefetch=route == "prefetch")
        arguments = (shot, args, hashes, opts.hash_mode)
        result = measure(compare_frames, *arguments) if opts.host_load else compare_frames(*arguments)
        failed |= result["different_rgb48_frames"] > 0
        print(json.dumps(dict(reference=opts.reference, route=route, cached=cached,
                              frames=args.frames, **result)), flush=True)
        del shot
    require(not failed, "RGB48 differs before encoding")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--reference", choices=("upstream", "fork"), required=True)
    parser.add_argument("--route", choices=("cpu", "upload", "cuda", "prefetch"), action="append")
    parser.add_argument("--reference-cache", type=Path, help="private directory of RGB48 checksums")
    parser.add_argument("--work", type=Path, help="existing local directory for temporary exports")
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--hash-mode", choices=("serial", "overlap", "opencv"), default="overlap",
                        help="compare serially or overlap one NumPy or OpenCV channel swap and SHA-256")
    parser.add_argument("--host-load", action="store_true")
    try:
        compare(parser.parse_args())
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError):
        parser.error("check the authorized input, diagnostic build, SDKs and local space")


if __name__ == "__main__":
    main()
