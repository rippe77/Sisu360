"""Black-box comparisons against known synthetic, lossless BGR references."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from sphere import sphere


pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg and ffprobe"
)
SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "compare.py"


def reference(directory, levels, rate=25, blemish=False, boundary=False):
    # A 5 degree central view fits inside one constant Y sector of the chart.
    # Convert that sector's limited-range luma to full-range BGR independently.
    values = np.rint((np.asarray(levels) - 16) * 255 / 219).astype(np.uint8)
    clip = np.broadcast_to(values[:, None, None, None], (len(levels), 8, 16, 3)).copy()
    if blemish:
        clip[0, :2, :4, 0] += 12
    if boundary:
        clip[:, :, 8:] = np.rint((np.asarray(levels) + 45 - 16) * 255 / 219)[:, None, None, None]
    path = directory / "private_reference.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
         "-video_size", "16x8", "-framerate", str(rate), "-i", "pipe:0",
         "-c:v", "ffv1", "-pix_fmt", "bgr0", str(path)],
        input=clip.tobytes(), check=True,
    )


def run(directory, *options, error=None):
    original = directory / "private_source.y4m"
    sphere(original)
    env = dict(os.environ, SISU360_ORIGINAL=str(original),
               SISU360_REFERENCE=str(directory / "private_reference.mkv"),
               SISU360_VIEWS=str(directory / "private_views.json"))
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--layout", "equirect", "--width", "16",
         "--height", "8", "--start-pts", "1", "--frames", "3", *options],
        env=env, text=True, capture_output=True, timeout=30,
    )
    assert "private_" not in result.stderr + result.stdout
    assert str(directory) not in result.stderr + result.stdout
    if error:
        assert result.returncode != 0 and error in result.stderr and not result.stdout
        return
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("mode", ["cubic", "bilinear_2x2"])
def test_filter_selection(tmp_path, mode):
    reference(tmp_path, [46, 47, 48])
    result = run(tmp_path, "--fov", "5", "--interpolation", mode)
    assert result["interpolation"] == mode and result["pixel_revision"] > 0
    assert result["mae"] == 0


def test_fixed_view_and_local_difference(tmp_path):
    reference(tmp_path, [46, 47, 48], blemish=True)
    stats = run(tmp_path, "--fov", "5")
    assert stats["frames"] == 3 and not stats["moving"]
    first = stats["per_frame"][0]
    assert first["mae_bgr"] == [0.75, 0, 0]
    assert first["max_abs"] == 12 and first["correlation"] is None
    assert first["tile_mae_4x4"][0] == [4, 0, 0, 0]
    assert stats["mae"] == pytest.approx(0.25 / 3)


def test_moving_views(tmp_path):
    reference(tmp_path, [46, 92, 138])
    views = [dict(pts=i+1, yaw=i*90, pitch=0, roll=0, fov=5) for i in range(3)]
    path = tmp_path / "private_views.json"
    path.write_text(json.dumps(views), encoding="utf-8")
    stats = run(tmp_path, "--moving")
    assert stats["moving"] and stats["mae"] == 0
    views[-1]["pts"] += 1
    path.write_text(json.dumps(views), encoding="utf-8")
    run(tmp_path, "--moving", error="view PTS mismatch")
    run(tmp_path, "--moving", "--yaw", "12", error="fixed angles conflict")


def test_correlated_sectors(tmp_path):
    reference(tmp_path, [46, 47, 48], boundary=True)
    stats = run(tmp_path, "--yaw", "45", "--fov", "20")
    assert stats["mae"] == 0
    assert all(f["correlation"] == pytest.approx(1) for f in stats["per_frame"])


def test_reject_count_geometry_and_timing(tmp_path):
    reference(tmp_path, [46, 47, 48], rate=20)
    run(tmp_path, "--frames", "2", error="frame count mismatch")
    run(tmp_path, "--width", "24", error="dimensions mismatch")
    run(tmp_path, error="source/reference PTS mismatch")


def test_temporal_change_across_matched_instants(tmp_path):
    reference(tmp_path, [46, 47, 48], blemish=True)
    stats = run(tmp_path, "--fov", "5")
    first, second, third = stats["per_frame"]
    assert first["temporal"] is None
    assert second["temporal"]["tile_mae_4x4"][0] == [4, 0, 0, 0]
    assert second["temporal"]["max_abs"] == 12
    assert second["temporal"]["mae"] == pytest.approx(.25)
    assert third["temporal"]["max_abs"] == 0
    assert stats["temporal_mae"] == pytest.approx(.125)

    # A persistent offset has spatial error but no flicker.
    tmp_path = tmp_path / "steady"
    tmp_path.mkdir()
    reference(tmp_path, [47, 48, 49])
    stats = run(tmp_path, "--fov", "5")
    assert stats["mae"] > 0
    assert stats["temporal_mae"] == 0
