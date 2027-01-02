"""Isolate x264 repeatability from rendering with one identical synthetic input."""

import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from bench_export_matrix import RATE
from compare_fork import delivery_options, require


def compare(work, encoder):
    size = "960x540"
    frames = 210
    source = work / "source.yuv"
    tool = [encoder, "-v", "error", "-filter_threads", "1"]
    subprocess.run(tool + ["-f", "lavfi", "-i", f"testsrc2=size={size}:rate={RATE}",
                           "-vf", "noise=alls=24:all_seed=812:allf=t+u",
                           "-frames:v", str(frames), "-pix_fmt", "yuv420p",
                           "-f", "rawvideo", source], check=True)
    require(source.stat().st_size == 960 * 540 * frames * 3 // 2, "wrong synthetic input size")
    for threads, vbv in ((0, True), (1, True), (0, False)):
        options = delivery_options("libx264", 960, 540, RATE)
        if not vbv:
            del options[options.index("-maxrate"):options.index("-bufsize") + 2]
        outputs = []
        for iteration in range(3):
            movie = work / f"{threads}-{vbv}-{iteration}.mp4"
            subprocess.run(tool + ["-f", "rawvideo", "-s", size, "-pix_fmt", "yuv420p",
                                   "-r", str(RATE), "-i", source, "-threads:v", str(threads),
                                   *options, movie], check=True)
            data = subprocess.check_output(tool + ["-threads", "2", "-i", movie,
                                                   "-f", "framehash", "-hash", "sha256", "pipe:1"])
            rows = [line for line in data.splitlines() if not line.startswith(b"#")]
            require(len(rows) == frames, "incomplete software decode")
            outputs.append(rows)
        counts = [sum(x != y for x, y in zip(a, b, strict=True))
                  for a, b in combinations(outputs, 2)]
        yield dict(frames=frames, threads=threads or "auto", vbv=vbv, pairwise_differences=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.work) as temporary:
        for report in compare(Path(temporary), os.getenv("FFMPEG", "ffmpeg")):
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
