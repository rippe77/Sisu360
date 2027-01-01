"""Synthetic arrays only. No FFmpeg, camera files or GPU are needed."""

from contextlib import nullcontext
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "compare_fork.py"
YAW = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float)
SIZE = (16, 32, 3)


@pytest.fixture
def trace(tmp_path, monkeypatch, capsys):
    for name in ("ORIGINAL", "MAX", "PROXY"):
        monkeypatch.setenv("SISU360_" + name, "private_" + name)
    monkeypatch.setenv("SISU360_TRACE", str(tmp_path))
    info = SimpleNamespace(layout="insta", backend="cpu", proxy=False, height=832,
                           start_pts=13, num=1, den=90000, motion_step_pts=3003, fps=30000/1001,
                           motion_frames=12, seam_reset_pts=None)
    source = SimpleNamespace(info=info)
    rows, frames = [], []
    for i in range(2):
        rgb = np.full(SIZE, [65535, 3, 7], np.uint16)
        rgb.astype("<u2").tofile(tmp_path / f"frame-{i}.rgb48le")
        pose = np.tile(np.eye(3), (2, 17, 1, 1))
        pose[1, 16] = np.diag([1, -1, -1])
        camera = dict(world_from_view=YAW.ravel().tolist(), projection="rectilinear",
                      centre_x=15.5, centre_y=7.5, focal=16 / np.tan(np.radians(25)))
        bins = [dict(choice=3, apart=0, y=0, cb=0, cr=0) for _ in range(120)]
        rows.append(dict(output=i, source_frame=i, part=0, last_part=True, new_source=True,
                         source_rate_num=30000, source_rate_den=1001, decode_px=832,
                         source_lens_px=832, exposure_s=[.001]*2, sensor_s=[i/30]*2,
                         readout_s=.015, views=[camera], seam=bins,
                         camera_from_world=pose.ravel().tolist()))
        frames.append(SimpleNamespace(pts=13 + 3003*i, time_base=(1, 90000),
                                      _poses=lambda view, p=pose: p @ YAW,
                                      _seam=lambda: np.tile([3., 0, 0, 0, 0], (120, 1)),
                                      render=lambda view, image=rgb: image[..., ::-1]))

    def open_source(path, **options):
        source.path, source.options = path, options
        info.seam_reset_pts = options.get("seam_reset_pts")
        iterator = iter(frames)
        source.next = lambda: next(iterator, None)
        source.seek_pts = lambda pts: next(iterator)
        return nullcontext(source)

    monkeypatch.setattr("sisu360.open", open_source)
    monkeypatch.setattr("sisu360.inspect", lambda *a, **k: info)

    def run(*options, error=None):
        for i, row in enumerate(rows):
            (tmp_path / f"pose-{i}-0.json").write_text(json.dumps(row), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--width", "32", "--height", "16",
                                          "--frames", "2", *options])
        main = runpy.run_path(str(SCRIPT))["main"]
        if error:
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 2
        else:
            main()
        out, err = capsys.readouterr()
        assert "private_" not in out + err and str(tmp_path) not in out + err
        if error:
            assert not out and error in err and "Traceback" not in err
        else:
            assert not err
            return json.loads(out)

    return SimpleNamespace(rows=rows, frames=frames, src=source, run=run)


def test_matched_rgb_poses_and_seam(trace):
    row = trace.run()
    assert row["codes"] == dict(samples=3072, mean_abs=0, p95_abs=0, max_abs=0)
    assert row["pixels"] == dict(total=1024, exact=1024)
    assert row["bgr8"] is None
    assert row["seam_band"]["samples"] == 192 and row["seam_band"]["max_abs"] == 0
    assert row["worst_pose_deg"] == 0 and row["seam"]["choice"]["mismatches"] == 0
    assert trace.src.options["seam"] == "reframe" and "orientation" not in trace.src.options
    assert [r["source_frame"] for r in row["per_frame"]] == [0, 1]
    assert row["interpolation"] == "reframe" and row["orientation"] is None


def test_native_bgr8_and_exact_pixels(trace, tmp_path, monkeypatch):
    # One 16-bit pixel has two differing channels. The 8-bit view
    # has its own single-channel defect on a different frame.
    monkeypatch.setattr("sisu360.View", lambda w, h, **kw: SimpleNamespace(**kw))
    for i, frame in enumerate(trace.frames):
        rgb = np.full(SIZE, [65535, 128, 129], np.uint16)
        rgb.astype("<u2").tofile(tmp_path / f"frame-{i}.rgb48le")
        raw = rgb[..., ::-1].copy()
        small = np.full(SIZE, [1, 0, 255], np.uint8)
        if i == 0:
            raw[0, 0, 1:] = [129, 65533]
        else:
            small[2, 1, 2] = 0
        frame.render = lambda view, images={8: small, 16: raw}: images[view.bits]
    row = trace.run("--check-8bit")
    assert row["pixels"] == dict(total=1024, exact=1023)
    assert row["codes"]["max_abs"] == 2
    assert row["bgr8"]["pixels"] == row["pixels"]
    assert row["bgr8"]["codes"] == dict(samples=3072, mean_abs=255/3072, p95_abs=0, max_abs=255)
    first, last = row["per_frame"]
    assert first["exact_pixels"] == 511 and last["exact_pixels"] == 512
    assert first["max_abs"] == 2 and last["max_abs"] == 0
    assert first["bgr8"] == dict(exact_pixels=512, max_abs=0, mean_abs=0)
    assert last["bgr8"] == dict(exact_pixels=511, max_abs=255, mean_abs=255/1536)


def test_reject_16bit_substitution_for_native_8bit(trace):
    trace.run("--check-8bit", error="invalid 8-bit rendered frame")


def test_native_motion_control(trace):
    row = trace.run("--stabilization", "fpv", "--orientation", "native")
    assert trace.src.options["orientation"] == row["orientation"] == "native"
    assert row["stabilization"] == "fpv"


@pytest.mark.parametrize("projection", ["rectilinear", "panini", "fisheye", "stereographic"])
def test_moving_reference(trace, projection, monkeypatch):
    monkeypatch.setattr("sisu360.View", lambda w, h, **kw: SimpleNamespace(**kw))
    seen = []
    for i, (row, frame) in enumerate(zip(trace.rows, trace.frames, strict=True)):
        half = np.radians(25 + 25 * i)
        if projection == "rectilinear":
            span = np.tan(half)
        elif projection == "fisheye":
            span = half
        else:
            span = 2*np.sin(half)/(1+np.cos(half))
        rotation = YAW if i == 0 else YAW @ YAW
        row["views"][0].update(projection=projection, focal=16 / span,
                               world_from_view=rotation.ravel().tolist())
        poses = np.asarray(row["camera_from_world"]).reshape(2, 17, 3, 3)
        frame._poses = lambda view, p=poses, r=rotation: p @ r
        render = frame.render

        def capture(view, inner=render):
            seen.append((view.yaw, view.fov, view.projection))
            return inner(view)

        frame.render = capture
    result = trace.run("--projection", projection, "--end-view", "180", "0", "0", "100")
    assert result["projection"] == projection and result["end_view"] == [180, 0, 0, 100]
    assert seen == [(90, 50, projection), (180, 100, projection)]
    assert result["worst_pose_deg"] == 0 and result["codes"]["max_abs"] == 0
    trace.run("--projection", projection, "--end-view", "179", "0", "0", "100",
              error="view angle mismatch")


def test_reject_incompatible_sweep_and_oversize_trace(trace):
    trace.run("--frames", "1", "--end-view", "91", "0", "0", "60", error="multiple frames")
    trace.run("--end-view", "90", "0", "0", "146", error="projection limits")
    trace.run("--projection", "fisheye", "--fov", "221", error="projection limits")
    trace.run("--width", "7680", "--height", "7680", error="diagnostic budget")
    trace.run("--end-view", "90", "nan", "0", "45", error="non-finite")


@pytest.mark.parametrize("projection", ["rectilinear", "panini", "fisheye", "stereographic"])
def test_seam_band_against_spherical_rays(projection):
    module = runpy.run_path(str(SCRIPT))
    args = SimpleNamespace(projection=projection, width=129, height=83, frames=5,
                           yaw=70, pitch=-20, roll=-15, fov=90, end_view=[290, 24, 15, 130])
    aims = module["trajectory"](args)
    assert [a.yaw for a in aims] == [70, 125, 180, 235, 290]
    assert (aims[2].pitch, aims[2].roll, aims[2].fov) == (2, 0, 110)
    aim = aims[0]
    rotation = module["view_key"](aim)
    y, x = np.indices((args.height, args.width))
    x, y = x - 64, y - 41
    r = np.hypot(x, y)
    if projection == "panini":
        yaw = 2*np.arctan2(x, 2*aim.focal)
        tilt = np.arctan2(y*(1 + np.cos(yaw)), 2*aim.focal)
        rays = [np.sin(yaw)*np.cos(tilt), np.sin(tilt), np.cos(yaw)*np.cos(tilt)]
    else:
        angle = {"rectilinear": np.arctan2(r, aim.focal),
                 "stereographic": 2*np.arctan2(r, 2*aim.focal),
                 "fisheye": np.minimum(np.pi, r/aim.focal)}[projection]
        azimuth = np.arctan2(y, x)
        rays = [np.sin(angle)*np.cos(azimuth), np.sin(angle)*np.sin(azimuth), np.cos(angle)]
    expected = np.abs(np.einsum("i,ihw->hw", rotation[2], rays)) <= np.sin(.0349)
    assert expected.any() and not expected.all()
    np.testing.assert_array_equal(module["seam_band"](args, rotation, aim.focal), expected)


def test_capture_temporary_trace_and_remove_private_outputs(trace, tmp_path, monkeypatch):
    original = tmp_path / "private_original"
    original.touch()
    monkeypatch.setenv("SISU360_ORIGINAL", str(original))
    monkeypatch.delenv("SISU360_TRACE")
    seen = []

    def export(command, *, input, env, capture_output, timeout):
        assert command[1:3] == ["clip-export", "-"]
        assert command[3:-1] == ["--decoder", "software", "--color-grade", "none",
                                "--strip-metadata", "-o"]
        assert capture_output and timeout > 0 and env["REFRAME360_RAW_RGB"] == "1"
        assert str(original) not in command
        spec = json.loads(input)
        assert Path(spec["recording"]) == original.resolve()
        assert spec["frame_rate"] == {"frames": 30000, "seconds": 1001}
        assert spec["source_time_s"][-1]["value"] == pytest.approx(2002 / 30000)
        assert spec["lens_profile"] == "bare" and spec["virtual_shutter_angle_deg"][0]["value"] == 0
        folder = Path(env["REFRAME360_RAW_DIR"])
        assert not any(folder.iterdir())
        seen.append(folder)
        for path in tmp_path.glob("*.*"):
            (folder/path.name).write_bytes(path.read_bytes())
        Path(command[-1]).touch()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", export)
    assert trace.run("--diagnostic", "test_cli")["codes"]["max_abs"] == 0
    assert not seen[0].parent.exists()
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    trace.run("--diagnostic", "test_cli", error="diagnostic export failed")


def test_distinct_angular_bin_and_seam_band_residuals(trace):
    trace.src.info.proxy = True
    second = trace.frames[1]
    image = second.render(None).copy()
    image[:, 15:17, 2] = 0
    second.render = lambda view: image
    poses = second._poses(None)
    poses[1, 15] = np.eye(3)
    second._poses = lambda view: poses
    trace.rows[1]["seam"][11].update(choice=4, apart=.0024, cb=-256)
    row = trace.run("--proxy", "--stabilization", "world", "--interpolation", "reframe")
    assert trace.src.options["proxy"] == "private_PROXY" and trace.src.options["orientation"] == "reframe"
    assert row["codes"]["max_abs"] == 65535 and row["codes"]["p95_abs"] == 0
    assert row["codes"]["mean_abs"] == pytest.approx(65535 / 96)
    assert row["seam_band"]["p95_abs"] == 65535
    assert row["seam"]["choice"] == dict(mismatches=1, max_abs=1)
    assert row["seam"]["apart"] == dict(mismatches=1, max_abs=.0024)
    assert row["seam"]["cb"] == dict(mismatches=1, max_abs=256)
    assert row["worst_pose_deg"] == 90


def test_max_offset_has_no_adaptive_seam(trace):
    trace.src.info.layout = "max_eac"
    trace.src.info.height = 1344
    for i, (row, frame) in enumerate(zip(trace.rows, trace.frames, strict=True)):
        row.update(source_frame=i + 2, source_lens_px=1344, decode_px=1344, seam=[],
                   readout_s=0, camera_from_world=np.tile(np.eye(3), (34, 1, 1)).ravel().tolist())
        frame.pts += 6006
        frame._poses = lambda view: np.tile(YAW, (2, 17, 1, 1))
        del frame._seam
    row = trace.run("--layout", "max_eac", "--start-frame", "2", "--stabilization", "world")
    assert row["seam"] is row["seam_band"] is None
    assert trace.src.path == "private_MAX" and trace.src.options["seam"] == "fixed"
    assert trace.src.options["orientation"] == "reframe"
    assert row["per_frame"][0]["source_frame"] == 2
    trace.rows[1]["readout_s"] = .01
    trace.run("--layout", "max_eac", "--start-frame", "2", error="MAX centre pose")


@pytest.mark.parametrize("change,error", [
    (dict(new_source=False), "sequence"), (dict(output=0), "sequence"),
    (dict(source_frame=0), "sequence"), (dict(part=1), "multiple exposures"),
    (dict(last_part=False), "multiple exposures"), (dict(source_rate_den=1000), "rate mismatch"),
    (dict(decode_px=416), "decode size"), (dict(views=[{}, {}]), "motion blur"),
    (dict(sensor_s=[0, float("inf")]), "non-finite"), (dict(seam=[]), "bin count"),
    (dict(camera_from_world=[0]*306), "rotation"),
])
def test_bad_trace(trace, change, error):
    trace.rows[1].update(change)
    trace.run(error=error)


def test_fresh_shot_and_continuous_history_control(trace):
    for i, (row, frame) in enumerate(zip(trace.rows, trace.frames, strict=True)):
        row["source_frame"] = 4 + i
        frame.pts += 4 * 3003
    assert trace.run("--start-frame", "4")["seam_history"] == "shot"
    assert trace.src.options["seam_reset_pts"] == 13 + 4*3003
    assert trace.run("--start-frame", "4", "--continuous-seam")["seam_history"] == "source"
    assert "seam_reset_pts" not in trace.src.options
    trace.run("--continuous-seam", error="requires a later")
    trace.run("--start-frame", "11", error="outside motion timeline")


def test_wrong_view_or_time(trace):
    trace.run("--start-frame", "1", error="source sequence")
    trace.run("--yaw", "91", error="angle mismatch")
    trace.run("--fov", "51", error="FOV mismatch")
    trace.frames[1].pts += 1
    trace.run(error="PTS mismatch")


def test_real_recordings_require_verified_clock(trace):
    trace.src.info.motion_step_pts = 0
    trace.run(error="missing CFR clock")


def test_missing_or_clipped_rgb(trace, tmp_path):
    trace.run("--frames", "3", error="missing")
    (tmp_path / "frame-1.rgb48le").write_bytes(b"short")
    trace.run(error="incomplete RGB")
