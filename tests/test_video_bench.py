"""Exercise an installed wheel with a temporary video-only encoder output."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from sphere import sphere


def diagnostic(tmp_path, *extra):
    clip = tmp_path / "private-name.y4m"
    sphere(clip)
    program = Path(__file__).resolve().parents[1] / "examples" / "video_bench.py"
    result = subprocess.run(
        [sys.executable, str(program), "--layout", "equirect", "--width", "256",
         "--height", "144", "--frames", "4", "--step", "1", "--rate", "25",
         "--start-pts", "1", *extra], cwd=tmp_path,
        env=dict(os.environ, SISU360_ORIGINAL=str(clip), TMPDIR=str(tmp_path), TEMP=str(tmp_path)),
        text=True, capture_output=True, timeout=60,
    )
    assert "private-name" not in result.stdout + result.stderr
    assert str(tmp_path) not in result.stdout + result.stderr
    assert list(tmp_path.iterdir()) == [clip]
    return result


@pytest.mark.parametrize("extra,expected", [
    (["--rate", "24"], "declared frame rate"),
    (["--height", "97"], "even video dimensions"),
    (["--layout", "insta"], "verified lens profile"),
    (["--frames", "0"], "count or rate"),
])
def test_video_rejected(tmp_path, extra, expected):
    result = diagnostic(tmp_path, *extra)
    assert result.returncode and expected in result.stderr and not result.stdout


def encoder():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Video diagnostic needs FFmpeg tools")
    if os.environ.get("SISU360_TEST_NVENC") == "1":
        return "h264_nvenc"
    if b"libx264" not in subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"]):
        pytest.skip("Software H.264 diagnostic needs libx264")
    return "libx264"


@pytest.mark.parametrize("reuse", [False, True])
def test_video_full_count(tmp_path, reuse):
    codec = encoder()
    flags = ["--reuse-output", "--interpolation", "cubic"] if reuse else []
    result = diagnostic(tmp_path, "--encoder", codec, *flags)
    assert result.returncode == 0, result.stderr
    stats = json.loads(result.stdout)
    assert stats.get("reuse_output", False) is reuse
    assert stats["interpolation"] == ("cubic" if reuse else "bilinear") and stats["pixel_revision"] > 0
    assert stats["video_only"] and stats["frames"] == 4 and stats["decoded"] == 5
    assert stats["verified_s"] >= stats["encoded_s"] > 0
    assert stats["output_bytes"] > 0 and stats["encoder"] == codec
    assert stats["verified_fps"] == pytest.approx(4 / stats["verified_s"])


def test_video_short_input(tmp_path):
    result = diagnostic(tmp_path, "--encoder", encoder(), "--frames", "6")
    assert result.returncode and "ended early" in result.stderr and not result.stdout


def test_encoded_difference(tmp_path, monkeypatch):
    from fractions import Fraction
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import video_bench as video

    options = SimpleNamespace(encoder=encoder(), frames=4, width=256, height=144, rate=Fraction(25))
    dark, light = tmp_path / "dark.mp4", tmp_path / "light.mp4"
    for path, code in ((dark, 0), (light, 255)):
        subprocess.run(video.command(path, options), check=True,
                       input=bytes([code]) * 6 * options.frames * options.width * options.height)
    same = video.encoded_difference(dark, dark, options)
    assert same["identical"] and same["psnr_db"] is None and same["mae"] == 0
    different = video.encoded_difference(dark, light, options)
    assert different["worst_frame_p95"] >= 250 and different["psnr_db"] < 1
    options.rate = Fraction(24)
    with pytest.raises(video.Mismatch, match="timestamp"):
        video.encoded_difference(dark, light, options)


def test_video_reuse_pixels(tmp_path, monkeypatch):
    from fractions import Fraction
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import video_bench as video

    clip = tmp_path / "changing.y4m"
    sphere(clip)
    monkeypatch.setenv("SISU360_ORIGINAL", str(clip))
    options = SimpleNamespace(encoder=encoder(), frames=5, width=256, height=144, rate=Fraction(25),
                              backend="cpu", layout="equirect", lens=None, stabilization="camera",
                              projection="stereographic", start_pts=0, step=73, yaw=0, fov=90)
    paths = [tmp_path / name for name in ("fresh.mp4", "reused.mp4")]
    for path, reuse in zip(paths, (False, True), strict=True):
        options.reuse_output = reuse
        report = video.run(options, path)
        assert report["decoded"] == 5
    assert video.encoded_difference(*paths, options)["identical"]
