"""Verify the offline matcher against known displacements in 1080p coordinates."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from test_seam import calibrated, chart

cv2 = pytest.importorskip("cv2")
script = Path(__file__).resolve().parents[1] / "examples" / "seam_alignment.py"
spec = importlib.util.spec_from_file_location("seam_alignment", script)
seam = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seam)


def texture(dx, dy):
    a = np.random.default_rng(42).normal(110, 50, (1080, 192)).astype(np.float32)
    a = cv2.GaussianBlur(a, (7, 7), 1.3)
    b = cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), (192, 1080))
    return a, b * 1.12 + 6


@pytest.mark.parametrize("delta", [(0, 0), (1.25, -2.5), (-6.5, 3.75), (20, 0)])
def test_known_shift(delta):
    matches = seam.matches(*texture(*delta))
    assert len(matches) == len(seam.ROWS)
    np.testing.assert_allclose(list(matches.values()), np.tile(delta, (len(matches), 1)), atol=.15)


def test_no_claim_without_unique_detail():
    a = np.ones((1080, 192), np.float32)
    assert not seam.matches(a, a)
    a *= np.arange(192) % 12 * 10
    assert not seam.matches(a, a)
    assert not seam.matches(*texture(24, 0))  # Search limit.
    a, b = texture(3, 0)
    b[:, 95:97] = np.nan
    assert not seam.matches(a, b)


def test_gap_and_black_are_distinct():
    pair = np.zeros((2, 1080, 192, 3), np.float32)
    row = seam.summarize([seam.observe(pair)])
    assert row["uncovered"] == 0 and row["matches"] == 0
    assert row["p95_px"] is None and row["median_xy_px"] is None
    pair[:, 500, 96] = np.nan
    with pytest.raises(ValueError, match="uncovered"):
        seam.observe(pair)


@pytest.mark.parametrize("side", [-1, 1])
def test_symmetric_trial(side):
    a, b = texture(-2, 2)
    pair = np.repeat(np.stack((a, (b - 6) / 1.12))[..., None], 3, axis=3) / 255
    before = pair.copy()
    result = seam.summarize([seam.observe(pair, side, (-2, 2))])
    trial = result["trial"]
    assert trial["common_matches"] == result["matches"] == len(seam.ROWS)
    assert trial["common_before_p95_px"] == pytest.approx(np.sqrt(8), abs=.1)
    assert trial["common_after_p95_px"] < .1
    assert trial["band_mae"] < result["band_mae"] * .05
    assert trial["blend_change_mae"] > 0
    np.testing.assert_array_equal(pair, before)
    for bad in ((4, 1), (0, np.nan)):
        with pytest.raises(ValueError):
            seam.observe(pair, side, bad)


def test_cli_sanitizes_input_errors(tmp_path):
    private = tmp_path / "private-name.mp4"
    private.write_bytes(b"invalid")
    for extra in ([], ["--frames", "0"], ["--left-shift", "5", "0"]):
        run = subprocess.run([sys.executable, script, "--lens", "bare", *extra],
                             capture_output=True, text=True,
                             env=dict(os.environ, SISU360_ORIGINAL=str(private)))
        assert run.returncode and not run.stdout
        assert "private-name" not in run.stderr and str(tmp_path) not in run.stderr


def test_cli_seams_and_exact_pts(tmp_path, chart):
    import sisu360 as s

    source = calibrated(shutil.copyfile(chart, tmp_path / "private-name.y4m"))
    command = [sys.executable, script, "--lens", "bare", "--start-pts", "1",
               "--left-shift", "0", "0", "--frames", "2"]
    env = dict(os.environ, SISU360_ORIGINAL=str(source))
    run = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    assert "private-name" not in run.stdout + run.stderr
    result = json.loads(run.stdout)
    with s.open(source, lens="bare") as src:
        # A seek can decode earlier pictures before returning the requested PTS.
        assert src.seek_pts(1).pts == 1 and src.next().pts == 2
        assert result["backend"] == "cpu" and result["decoded"] == src.decoded
    assert result["left"]["frames"] == result["right"]["frames"] == 2
    assert result["left"]["trial"]["blend_change_mae"] == 0
    assert result["left"]["trial"]["shift_xy_px"] == [0, 0]
    assert "trial" not in result["right"]
    run = subprocess.run([*command, "--frames", "13"], env=env, capture_output=True, text=True)
    assert run.returncode and not run.stdout and "private-name" not in run.stderr
