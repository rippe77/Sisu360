"""Audit every sampled X5/X6 Y, Cb and Cr plane code before projection or grading."""

import argparse
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from check_ilog_samples import extract, recording, tool
from compare_fork import Mismatch, require


def tables(probe, value_range):
    """Use the production full- to limited-range arithmetic for every ten-bit code."""
    values = subprocess.check_output([probe, "range", value_range], stderr=subprocess.DEVNULL, timeout=30)
    words = values.split()
    require(len(words) == 2048 and all(w.isdigit() and int(w) <= 1023 for w in words),
            "invalid normalization table")
    return np.asarray(words, dtype="<u2").reshape(2, 1024)


def digest(data, width, height, bits, normalized, *, nvdec=False, mapping=None):
    """Hash planar Y, Cb, Cr in row order as ten-bit codes, independent of surface layout."""
    area = width * height
    packed = normalized or nvdec
    words = np.frombuffer(data, dtype="<u2" if normalized or bits == 10 else "u1")
    require(words.size == area * 3 // 2, "wrong decoded plane size")
    uv = words[area:]
    chroma = (uv[0::2], uv[1::2]) if packed else np.split(uv, 2)
    result = sha256()
    for channel, plane in enumerate((words[:area], *chroma)):
        if normalized or (nvdec and bits == 10):
            require(not np.any(plane & 63), "unexpected P010 alignment")
            codes = plane >> 6
        else:
            require(plane.max() < (1 << bits), "unexpected input depth")
            codes = plane.astype("<u2") << (10 - bits)
        if mapping is not None:
            codes = mapping[int(channel > 0), codes]
        result.update(np.ascontiguousarray(codes, dtype="<u2"))
    return result.digest()


def audit(original, probe, cuda):
    info, track = recording(original, allow_standard=True)
    ffmpeg = tool("FFMPEG")
    lut = tables(probe, info.range)
    for stream in range(2):
        read = partial(extract, ffmpeg, original, info, track, stream)
        # Reuse the same decoder pass for both the raw and normalized input.
        raw = []

        def collect(data, *args, **kwargs):
            if cuda:
                raw.append(digest(data, *args, **kwargs))
            return digest(data, *args, mapping=lut, **kwargs)

        expected = read(False, collect=collect)
        if cuda:
            require(b"".join(raw) == read(False, nvdec=True, collect=digest),
                    "software and NVDEC planes differ")
        require(expected == read(True, collect=digest), "limited-range planes differ from FFmpeg")
    return dict(model=info.model, bits=info.source_bits, mode=info.color, range=info.range,
                frames_per_track=3, tracks=2, values=6 * info.width * info.height * 3 // 2,
                software=True, nvdec=cuda, normalized=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="also check hardware decoding")
    args = parser.parse_args()
    try:
        path = Path(os.environ["SISU360_TIMING_SAMPLE"]).resolve(strict=True)
        probe = Path(os.environ["SISU360_GRADE_PROBE"]).resolve(strict=True)
        print(json.dumps(audit(path, probe, args.cuda)))
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError):
        parser.error("check the authorized original, grade probe and FFmpeg programs")


if __name__ == "__main__":
    main()
