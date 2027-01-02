"""Bounded RGB48 checks must see every pixel in the correct channel and byte order."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import check_export_rgb

    return check_export_rgb


@pytest.mark.parametrize("mode", ["serial", "overlap", "opencv"])
@pytest.mark.parametrize("different", [(), (0,), (1, 2, 4), (5,)])
def test_exact_rgb48_with_optional_overlap(check, mode, different):
    if mode == "opencv":
        pytest.importorskip("cv2")
    rgb = np.arange(6 * 5 * 9 * 3, dtype="<u2").reshape(6, 5, 9, 3) * 67
    hashes = [hashlib.sha256(image).hexdigest() for image in rgb]
    bgr = np.zeros((6, 5, 12, 3), dtype=np.uint16)
    bgr[:, :, :9] = rgb[..., ::-1]
    for i in different:
        bgr[i, -1, 8, i % 3] ^= 1
    visited = []

    def render(index):
        visited.append(index)
        return bgr[index, :, :9]

    args = SimpleNamespace(frames=len(rgb), width=9, height=5)
    result = check.compare_frames(SimpleNamespace(render=render), args, hashes, mode)
    assert result["different_rgb48_frames"] == len(different)
    assert result["first_difference"] == (different[0] if different else None)
    assert visited == list(range(6))


def test_reject_incomplete_and_incorrect_rgb_frames(check):
    args = SimpleNamespace(frames=2, width=9, height=5)
    shot = SimpleNamespace(render=lambda index: np.zeros((5, 9, 3), dtype=np.uint8))
    with pytest.raises(check.Mismatch, match="hash count"):
        check.compare_frames(shot, args, ["a" * 64], "overlap")
    with pytest.raises(check.Mismatch, match="BGR16"):
        check.compare_frames(shot, args, ["a" * 64] * 2, "overlap")
