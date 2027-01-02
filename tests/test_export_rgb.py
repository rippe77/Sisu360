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

@pytest.mark.parametrize("mode", ["serial", "overlap", "opencv"])
def test_failed_rgb48_control_replayed_once_and_still_rejected(
        check, mode, tmp_path, monkeypatch, capsys):
    import json
    if mode == "opencv":
        pytest.importorskip("cv2")
    diagnostic = tmp_path / "trace"
    diagnostic.touch()
    opts = SimpleNamespace(frames=401, shutter=0, route=["cpu", "prefetch"], reference="fork",
                           hash_mode=mode, host_load=False, trace_diagnostic=diagnostic, work=tmp_path)
    args = SimpleNamespace(frames=401, width=3, height=2, shutter=0)
    rgb = np.arange(18, dtype="<u2").reshape(2, 3, 3)
    rgb[-1, -1] = [65535, 128, 0]
    hashes = [hashlib.sha256(rgb).hexdigest()] * args.frames
    env = {"SISU360_FORK": "plain", "REFRAME360_RAW_FRAMEHASH": "1"}
    monkeypatch.setattr(check, "settings", lambda *a, **k: args)
    monkeypatch.setattr(check, "inputs", lambda *a: (env, None))
    monkeypatch.setattr(check, "shot_settings", lambda *a: (None, {}))
    monkeypatch.setattr(check, "control", lambda *a: (hashes, True))
    calls = []

    def replay(reference, settings, diagnostic_env, original, payload, movie):
        assert reference == "fork"
        assert diagnostic_env["SISU360_FORK"] == str(diagnostic)
        assert "REFRAME360_RAW_FRAMEHASH" not in diagnostic_env
        assert diagnostic_env["REFRAME360_RAW_RGB"] == "1"
        assert diagnostic_env["REFRAME360_RAW_OUTPUTS"] == "400"
        folder = Path(diagnostic_env["REFRAME360_RAW_DIR"])
        calls.append(folder)
        rgb.tofile(folder / "frame-400.rgb48le")

    def render(index):
        bgr = np.array(rgb[..., ::-1], copy=True)
        if index == 400:
            bgr[-1, -1, 0] = 1
            bgr[-1, -1, 1] = 129
        return bgr

    monkeypatch.setattr(check, "reference", replay)
    monkeypatch.setattr(check.s, "open_shot", lambda *a, **k: SimpleNamespace(render=render))
    with pytest.raises(check.Mismatch, match="RGB48 differs"):
        check.compare(opts)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(calls) == 1 and not calls[0].exists()
    assert env == {"SISU360_FORK": "plain", "REFRAME360_RAW_FRAMEHASH": "1"}
    assert lines[0]["first_difference"] == lines[1]["first_difference"] == 400
    assert lines[2:] == [dict(route=route, replay_frame=400, different_pixels=1,
                              different_channels=2, peak_rgb48=1, different_rgb8_channels=1)
                         for route in opts.route]
    assert str(tmp_path) not in str(lines)

    monkeypatch.setattr(check.s, "open_shot",
                        lambda *a, **k: SimpleNamespace(render=lambda i: rgb[..., ::-1]))
    check.compare(opts)
    assert len(calls) == 1


@pytest.mark.parametrize("fault", ["wrong", "short", "missing", "extra", None])
def test_replay_is_bounded_and_validates_recovered_reference(
        check, tmp_path, monkeypatch, fault, capsys):
    diagnostic = tmp_path / "trace"
    diagnostic.touch()
    opts = SimpleNamespace(frames=10, shutter=0, route=["cpu"], reference="fork",
                           hash_mode="overlap", host_load=False, trace_diagnostic=diagnostic,
                           work=tmp_path)
    args = SimpleNamespace(frames=10, width=2, height=1, shutter=0)
    rgb = np.array([[[0, 0, 0], [1, 2, 3]]], dtype="<u2")
    hashes = [hashlib.sha256(rgb).hexdigest()] * args.frames
    monkeypatch.setattr(check, "settings", lambda *a, **k: args)
    monkeypatch.setattr(check, "inputs", lambda *a: ({}, None))
    monkeypatch.setattr(check, "shot_settings", lambda *a: (None, {}))
    monkeypatch.setattr(check, "control", lambda *a: (hashes, True))
    monkeypatch.setattr(check.s, "open_shot",
                        lambda *a, **k: SimpleNamespace(render=lambda i: rgb))

    def replay(reference, settings, env, original, payload, movie):
        folder = Path(env["REFRAME360_RAW_DIR"])
        assert env["REFRAME360_RAW_OUTPUTS"] == "0,1,2,3,4,5,6,7"
        for index in range(7 if fault == "missing" else 9 if fault == "extra" else 8):
            value = rgb.tobytes()
            if index == 7 and fault in ("wrong", "short"):
                value = value[:-1] + (b"\x01" if fault == "wrong" else b"")
            (folder / f"frame-{index}.rgb48le").write_bytes(value)

    monkeypatch.setattr(check, "reference", replay)
    with pytest.raises(check.Mismatch, match="replay" if fault else "RGB48 differs"):
        check.compare(opts)
    text = capsys.readouterr().out
    assert text.count("replay_frame") == (0 if fault else 8)
    assert list(tmp_path.iterdir()) == [diagnostic]
    opts.reference = "upstream"
    with pytest.raises(check.Mismatch, match="fork"):
        check.compare(opts)
