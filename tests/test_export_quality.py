"""Synthetic output checks without cameras or the reference executable."""

import math
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def quality(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import check_export_quality

    return check_export_quality


def record(index, error, similarity):
    return (f"frame:{index} pts:{index}\nlavfi.psnr.mse.y={error}\n"
            f"lavfi.psnr.mse_avg={error}\nlavfi.ssim.Y={similarity}\n")


def test_psnr_pools_squared_errors_and_detects_missing_frames(quality):
    rows = record(0, 0, 1) + record(1, 200, .75)
    result = quality.scores(rows, 2)
    assert result["y_psnr_db"] == pytest.approx(10 * math.log10(255**2 / 100))
    assert result["y_ssim"] == .875 and result["worst_index"] == 1
    assert quality.scores(record(0, 0, 1), 1)["y_psnr_db"] is None
    for invalid in [rows.replace("frame:1", "frame:0"), rows.replace(".75", ".nan"),
                    rows + "lavfi.ssim.Y=1\n", record(0, 0, 1)]:
        with pytest.raises((quality.Mismatch, ValueError)):
            quality.scores(invalid, 2)


def test_only_identical_movies_share_metrics(quality, tmp_path):
    cases = ["fork", "device", "pipe", "cpu", "prefetch"]
    for case, data in zip(cases, (b"aaa", b"bbb", b"aaa", b"aab", b"bbb"), strict=True):
        (tmp_path / f"{case}.mp4").write_bytes(data)
    paths, indices = quality.distinct_movies(tmp_path, cases)
    assert [path.stem for path in paths] == ["fork", "device", "cpu"]
    assert indices == [0, 1, 0, 2, 1]
    (tmp_path / "pipe.mp4").write_bytes(b"aaa\0")
    assert quality.distinct_movies(tmp_path, cases)[1] == [0, 1, 2, 3, 1]


def test_comparison_uses_one_lossless_reference_for_multiple_streams(quality, tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg CLI needed for quality filters")
    movies = []
    for color in ("black", "red"):
        movie = tmp_path / (color + ".mkv")
        subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i",
                        f"color={color}:s=64x64:r={quality.RATE}", "-frames:v", "3",
                        "-c:v", "ffv1", "-threads", "1", movie], check=True)
        movies.append(movie)
    args = SimpleNamespace(frames=3, width=64, height=64)
    zero = np.zeros((64, 64, 3), dtype="<u2")
    same, different = quality.compare_streams(ffmpeg, args, movies, [zero] * 3, tmp_path)
    assert same["y_ssim"] == 1 and same["yuv_psnr_db"] is None
    assert different["y_ssim"] < .5 and different["y_psnr_db"] < 15
