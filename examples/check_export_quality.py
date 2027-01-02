"""Compare retained 4K exports with the same uncompressed, fork-checked RGB frames."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import sisu360 as s

from bench_export_matrix import CASES, FRAMES, RATE, inputs, movie_digest, settings
from bench_reference_shot import FILTER, TAGS
from check_export_rgb import control
from compare_fork import Mismatch, probe_output, require
from compare_shot import shot_settings


def scores(text, frames):
    """Report PSNR from pooled error, never the average of decibels."""
    rows = []
    for line in text.splitlines():
        if line.startswith("frame:"):
            index = line.split()[0].removeprefix("frame:")
            require(index == str(len(rows)), "nonsequential metric record")
            rows.append({})
        elif line.startswith("lavfi."):
            name, value = line.split("=", 1)
            require(rows and name not in rows[-1], "ambiguous metric record")
            rows[-1][name] = float(value)
    require(len(rows) == frames and frames > 0, "missing metric pictures")

    def values(key, minimum, maximum):
        result = [row.get(key, math.nan) for row in rows]
        require(all(minimum <= x <= maximum for x in result), "missing or invalid metric")
        return result

    def psnr(key):
        error = fmean(values(key, 0, 255**2))
        return 10 * math.log10(255**2 / error) if error else None

    luma = values("lavfi.ssim.Y", -1, 1)
    return dict(y_psnr_db=psnr("lavfi.psnr.mse.y"), yuv_psnr_db=psnr("lavfi.psnr.mse_avg"),
                y_ssim=fmean(luma), worst_y_ssim=min(luma), worst_index=luma.index(min(luma)))


def compare_streams(tool, args, movies, pictures, folder):
    # The reference conversion follows the fork's FFmpeg RGB delivery.
    # Sub-sampling, quantization and compression all contribute to the difference.
    count = len(movies)
    require(1 <= count <= len(CASES), "expected at least one video per comparison")
    command = [tool, "-v", "error", "-xerror", "-filter_complex_threads", "3",
               "-f", "rawvideo", "-pix_fmt", "bgr48le", "-video_size", f"{args.width}x{args.height}",
               "-framerate", str(RATE), "-i", "pipe:0"]
    outputs = []
    # probe_output has already verified every packet's exact rational clock.
    # An intermediate microsecond time base can round adjacent ticks differently.
    clock = f"settb=expr={1/RATE},setpts=N"
    references = "".join(f"[r{i}][s{i}]" for i in range(count))
    filters = [f"[0:v]{clock},{FILTER},format=yuv420p,split={2*count}{references}"]
    for i, movie in enumerate(movies):
        command.extend(["-threads", "2", "-i", str(movie.resolve(strict=True))])
        filters.extend([f"[{i+1}:v]{clock}[d{i}]",
                        f"[d{i}][r{i}]psnr=shortest=1[p{i}]",
                        f"[p{i}][s{i}]ssim=shortest=1,metadata=mode=print:file={i}.txt[out{i}]"])
        outputs.extend(["-map", f"[out{i}]"])
    command.extend(["-filter_complex", ";".join(filters), *outputs, "-fps_mode", "passthrough",
                    "-f", "null", "-"])
    with subprocess.Popen(command, cwd=folder, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL) as process:
        try:
            sent = 0
            for picture in pictures:
                require(picture.shape == (args.height, args.width, 3) and picture.dtype == "<u2"
                        and picture.flags.c_contiguous, "expected contiguous BGR48LE")
                process.stdin.write(memoryview(picture).cast("B"))
                sent += 1
            require(sent == args.frames, "wrong reference length")
            process.stdin.close()
            require(process.wait(timeout=120) == 0, "FFmpeg measurement failed")
        finally:
            if process.poll() is None:
                process.kill()
    return [scores((folder / f"{i}.txt").read_text(encoding="ascii"), args.frames)
            for i in range(count)]


def distinct_movies(folder, cases):
    # Different paths can deliver identical MP4 files. Probe and decode each
    # complete bitstream once, keeping the caller's requested result order.
    by_digest = {}
    movies = []
    indices = []
    for case in cases:
        movie = folder / f"{case}.mp4"
        index = by_digest.setdefault(movie_digest(movie), len(movies))
        if index == len(movies):
            movies.append(movie)
        indices.append(index)
    return movies, indices


def compare(opts):
    args = settings(opts.frames)
    env, original = inputs(args)
    cases = opts.case or CASES
    require(len(set(cases)) == len(cases), "duplicate export")
    movies, indices = distinct_movies(opts.movies, cases)
    for movie in movies:
        probe_output(args, movie, RATE, tags=TAGS, encoder="libx264")
    spec, payload = shot_settings(args, original, RATE, 16)
    hashes, cached = control(opts, args, env, original, payload)

    def pictures():
        shot = s.open_shot(original, spec, backend=opts.backend, lens="bare")
        # A blocking write consumes the image before the next iteration.
        output = np.empty((args.height, args.width, 3), dtype="<u2")
        for index, digest in enumerate(hashes):
            shot.render_into(index, output)
            rgb = np.ascontiguousarray(output[..., ::-1])
            require(hashlib.sha256(rgb).hexdigest() == digest, "RGB48 differs before encoding")
            yield output

    with TemporaryDirectory(dir=opts.work) as work:
        reports = compare_streams(env["FFMPEG"], args, movies, pictures(), Path(work))
    for case, index in zip(cases, indices, strict=True):
        row = dict(case=case, frames=args.frames, cached=cached, measured_as=movies[index].stem,
                   **reports[index])
        print(json.dumps(row, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movies", type=Path, required=True, help="directory made by --keep-first")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--reference", choices=("upstream", "fork"), required=True)
    parser.add_argument("--reference-cache", type=Path)
    parser.add_argument("--work", type=Path)
    try:
        compare(parser.parse_args())
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError):
        parser.error("check the authorized media, SDKs and local space")


if __name__ == "__main__":
    main()
