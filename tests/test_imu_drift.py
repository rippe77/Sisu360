"""Known synthetic translations and rotations. All imagery stays in memory."""

import importlib.util
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
script = Path(__file__).resolve().parents[1] / "examples" / "imu_drift.py"
spec = importlib.util.spec_from_file_location("imu_drift", script)
drift = importlib.util.module_from_spec(spec)
spec.loader.exec_module(drift)


def rotation(x=0, y=0, z=0):
    return cv2.Rodrigues(np.radians([x, y, z]))[0]


def landmarks(pose, *, translation=(0, 0, 0), foreground=0):
    # Independent pinhole projection of fixed stars onto four virtual sensors.
    rng = np.random.default_rng(42)
    points = rng.normal(size=(5200, 3))
    points *= rng.uniform(2, 20, (len(points), 1)) / np.linalg.norm(points, axis=1)[:, None]
    intensity = rng.integers(100, 256, size=len(points))
    images = []
    for index in range(4):
        # A nearby moving screen can obscure one or more complete views.
        view = (rotation(y=-1.7) if index < foreground else pose) @ rotation(y=90 * index)
        x, y, z = ((points - translation) @ view).T
        use = (z > 0) & (np.abs(x) < z) & (np.abs(y) < z * 2 / 3)
        xy = np.stack((x[use], y[use]), axis=1) / z[use, None]
        pixels = np.rint((xy * 240 + [239.5, 159.5]) * 16).astype(int)
        image = np.zeros((320, 480), np.uint8)
        for point, level in zip(pixels, intensity[use]):
            cv2.circle(image, tuple(point), 40, int(level), -1, cv2.LINE_AA, shift=4)
        images.append(image)
    return images


def test_spherical_drift():
    # The final pose is yaw right, pitch up, then clockwise roll in image axes.
    frames = ((n * .25, landmarks(rotation(y=n * .36) @ rotation(x=n * .12) @ rotation(z=-n * .18)))
              for n in range(6))
    result = drift.measure(frames)
    assert result["coverage"] == 1 and result["duration_s"] == 1.25
    assert result["net"]["yaw_deg"] == pytest.approx(1.8, abs=.04)
    tilt = math.degrees(math.acos(math.cos(math.radians(.6)) * math.cos(math.radians(.9))))
    assert result["net"]["horizon_deg"] == pytest.approx(tilt, abs=.04)
    assert result["step_p95"]["yaw_deg"] == pytest.approx(.36, abs=.04)
    assert result["closure_deg"] < .05


def test_reject_foreground_and_parallax():
    first = landmarks(np.eye(3))
    one = landmarks(rotation(y=.45), foreground=1)
    result = drift.measure([(0, first), (1, one)])
    assert result["net"]["yaw_deg"] == pytest.approx(.45, abs=.04)
    assert result["pairs"][0]["views"] == 3
    for conflict in (landmarks(rotation(y=.45), foreground=2), landmarks(rotation(y=12)),
                     landmarks(np.eye(3), translation=(.25, 0, .2))):
        result = drift.measure([(0, first), (1, conflict)])
        assert result["coverage"] == 0 and result["net"] is None
        assert result["pairs"][0]["reason"]


def test_missing_support_breaks_accumulation():
    first = landmarks(np.eye(3))
    blank = [np.zeros_like(first[0])] * 4
    result = drift.measure([(0, first), (1, first), (2, blank), (3, first)])
    assert result["coverage"] == pytest.approx(1 / 3)
    assert result["net"] is None and result["closure_deg"] is None
    result = drift.measure([(0, first), (1, blank)])
    assert result["step_p95"] is None
    with pytest.raises(ValueError):
        drift.measure([(0, first), (0, first)])
    with pytest.raises(ValueError):
        drift.measure([(0, first), (1, first[:3])])


def test_clockwise_and_counterclockwise():
    first = landmarks(np.eye(3))
    frames = [(0, first), (1, landmarks(rotation(y=-.75))), (2, first)]
    stats = drift.measure(frames)
    assert stats["pairs"][0]["yaw_deg"] == pytest.approx(-.75, abs=.04)
    assert stats["pairs"][1]["yaw_deg"] == pytest.approx(.75, abs=.04)
    assert abs(stats["net"]["yaw_deg"]) < .04


def test_no_path_in_errors():
    env = dict(os.environ, SISU360_ORIGINAL="private_absent_source.insv")
    result = subprocess.run([sys.executable, str(script)], env=env, text=True,
                            capture_output=True, timeout=30)
    assert result.returncode == 2 and not result.stdout
    assert "private_absent" not in result.stderr


def test_paired_solver_selection(monkeypatch, capsys, tmp_path):
    info = SimpleNamespace(layout="insta", backend="cpu", proxy=False, imu=True,
                           orientation="reframe", seam="reframe", motion_step_pts=1001,
                           num=1, den=30000, start_pts=100)
    calls = []

    def render(views):
        calls.append(views)
        return [np.zeros((drift.HEIGHT, drift.WIDTH, 3), np.uint8) for _ in views]

    frames = iter([SimpleNamespace(pts=100 + i*1001, render_views=render) for i in range(4)])
    source = SimpleNamespace(info=info, seek_pts=lambda pts: next(frames), next=lambda: next(frames))

    def opened(path, **kwargs):
        assert kwargs["orientation"] == kwargs["seam"] == "reframe"
        assert kwargs["motion"] and kwargs["lens"] == "bare"
        return nullcontext(source)

    fake = tmp_path / "synthetic.insv"
    fake.touch()
    monkeypatch.setenv("SISU360_ORIGINAL", str(fake))
    monkeypatch.setattr("sisu360.open", opened)
    monkeypatch.setattr("sisu360.View", lambda *args, **kwargs: kwargs)
    monkeypatch.setattr(sys, "argv", [str(script), "--lens", "bare", "--frames", "2",
                                     "--stride", "3", "--orientation", "reframe",
                                     "--seam", "reframe", "--interpolation", "reframe"])
    drift.main()
    result = json.loads(capsys.readouterr().out)
    assert result["duration_s"] == pytest.approx(.1001)
    assert result["orientation"] == result["seam"] == result["interpolation"] == "reframe"
    assert result["coverage"] == 0 and result["net"] is None
    assert len(calls) == 2
    for views in calls:
        assert tuple(v["yaw"] for v in views) == drift.YAWS
        assert all(v["interpolation"] == "reframe" and v["stabilization"] == "world"
                   for v in views)
