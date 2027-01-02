"""Compare the pinned I-Log display fit with a separately obtained Rec.709 cube."""

import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from compare_fork import Mismatch, require


SIDE = 65


def cube_rows(stream, side):
    try:
        table = np.loadtxt(stream, dtype=np.float32, max_rows=side ** 3 + 1)
    except ValueError:
        raise Mismatch("invalid color table rows") from None
    require(table.shape == (side ** 3, 3) and np.all((table >= 0) & (table <= 1)),
            "expected complete normalized RGB table")
    # Red advances first in both files.
    return table.reshape(side, side, side, 3)


def read_cube(path, side=SIDE):
    """Only accept the unit-domain 3D format used by the two SDR controls."""
    require(path.is_file() and 0 < path.stat().st_size <= 16 << 20, "invalid cube size")
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            item = line.partition("#")[0].strip()
            if not item or item.startswith('TITLE "'):
                continue
            require(item.split() == ["LUT_3D_SIZE", str(side)], "unexpected LUT type, domain or size")
            return cube_rows(file, side)
    raise Mismatch("missing LUT size")


def decoded_rgb(codes):
    require(not np.any(codes & 63), "expected aligned P010 codes")
    y, cb, cr = codes.astype(np.float32).T
    y = (y - 4096) / 56064
    cb = (cb - 32768) / 57344
    cr = (cr - 32768) / 57344
    return np.stack((y + 1.5748 * cr, y - .187324 * cb - .468124 * cr, y + 1.8556 * cb), axis=-1)


def lookup(table, rgb):
    """Match the renderer's trilinear order, including the last cell at white."""
    top = len(table) - 1
    pos = np.clip(rgb, 0, 1) * top
    index = np.minimum(pos.astype(np.int32), top - 1)
    r, g, b = index.T
    x, y, z = (pos - index.astype(np.float32)).T[..., None]

    def mix(a, b, weight):
        return a + (b - a) * weight

    def plane(layer):
        lower = mix(table[layer, g, r], table[layer, g, r + 1], x)
        upper = mix(table[layer, g + 1, r], table[layer, g + 1, r + 1], x)
        return mix(lower, upper, y)

    return mix(plane(b), plane(b + 1), z)


def replay(folder, renderer, vendor):
    source, expected = folder / "samples.p010", folder / "graded.f32"
    size = source.stat().st_size
    require(0 < size <= 4 << 20 and size % 6 == 0 and expected.stat().st_size == 2 * size,
            "invalid private control size")
    rgb = decoded_rgb(np.fromfile(source, "<u2").reshape(-1, 3))
    control = np.fromfile(expected, "<f4").reshape(-1, 3)
    current = lookup(renderer, rgb)
    require(np.array_equal(current.view("<u4"), control.view("<u4")),
            "local interpolation differs from fork control")
    return current, lookup(vendor, rgb)


def ffmpeg_check(path, table):
    """Check order and off-grid interpolation against FFmpeg's float RGB filter."""
    program = shutil.which(os.environ.get("FFMPEG", "ffmpeg"))
    require(program is not None, "set FFMPEG to the FFmpeg executable")
    side = len(table)
    grid = np.indices((side, side, side), dtype=np.float32)[::-1].reshape(3, -1).T / (side - 1)
    random = np.random.default_rng(42).random(grid.shape, dtype=np.float32)
    rgb = np.concatenate((grid, random))
    # A fixed name avoids passing user paths through the filter expression parser.
    with tempfile.TemporaryDirectory() as work:
        shutil.copyfile(path, Path(work) / "check.cube")
        argv = [str(Path(program).resolve()), "-v", "error", "-nostdin",
                "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-s", f"{side}x{side ** 2}",
                "-i", "pipe:0", "-vf", "lut3d=file=check.cube:interp=trilinear",
                "-pix_fmt", "gbrpf32le", "-threads", "1", "-f", "rawvideo", "pipe:1"]
        frames = rgb.reshape(2, -1, 3)[:, :, [1, 2, 0]].transpose(0, 2, 1)
        result = subprocess.run(argv, cwd=work, input=frames.astype("<f4").tobytes(),
                                check=True, capture_output=True, timeout=60)
    require(len(result.stdout) == rgb.size * 4, "incomplete FFmpeg LUT check")
    planes = np.frombuffer(result.stdout, "<f4").reshape(2, 3, -1)
    expected = planes[:, [2, 0, 1]].transpose(0, 2, 1).reshape(-1, 3)
    peak = float(np.max(np.abs(expected - lookup(table, rgb))))
    require(peak <= 1e-6, "FFmpeg and local trilinear lookup disagree")
    return dict(sites=len(rgb), peak_normalized=peak)


def errors(current, vendor):
    """Absolute per-channel errors in continuous 0–255 display units."""
    diff = np.abs(current.astype(np.float64) - vendor) * 255
    p95, p99 = np.quantile(diff, [.95, .99], method="inverted_cdf")
    return dict(sites=int(diff.size // 3), mean=float(diff.mean()), p95=float(p95),
                p99=float(p99), peak=float(diff.max()), channels_over_32=int(np.count_nonzero(diff > 32)))


def compare(controls, verify_ffmpeg=False):
    probe = Path(os.environ["SISU360_GRADE_PROBE"]).resolve(strict=True)
    path = Path(os.environ["SISU360_ILOG_LUT"])
    vendor = read_cube(path)
    output = subprocess.run([probe, "cube"], check=True, capture_output=True, timeout=60)
    renderer = cube_rows(io.BytesIO(output.stdout), SIDE)
    neutral = np.arange(SIDE)
    axis = (neutral, neutral, neutral)
    report = dict(grid=errors(renderer, vendor), neutral=errors(renderer[axis], vendor[axis]))
    if verify_ffmpeg:
        report["ffmpeg"] = ffmpeg_check(path, vendor)
    if controls:
        report["controls"] = [errors(*replay(folder, renderer, vendor)) for folder in controls]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, action="append",
                        help="verified check_ilog_samples.py directory for this camera, repeatable")
    parser.add_argument("--verify-ffmpeg", action="store_true",
                        help="cross-check cube order and interpolation with FFmpeg using synthetic colors")
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.control, args.verify_ffmpeg), allow_nan=False))
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        parser.error("check SISU360_GRADE_PROBE, SISU360_ILOG_LUT, private controls and optional FFmpeg")


if __name__ == "__main__":
    main()
