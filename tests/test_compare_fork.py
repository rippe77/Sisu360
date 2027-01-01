"""Synthetic inputs. Only the tiny ProRes control needs FFmpeg tools."""

from contextlib import nullcontext
from fractions import Fraction
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "compare_fork.py"
YAW = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float)
SIZE = (16, 32, 3)


def x4_clock(index):
    offset = (index * 100100 // 3) / 1e6
    return dict(source_frame=index, sensor_s=[.0965 + offset, .0956 + offset],
                exposure_s=[.010, .012], readout_s=.016)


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
        rows.append(dict(output=i, **x4_clock(i), part=0, last_part=True, new_source=True,
                         source_rate_num=30000, source_rate_den=1001, decode_px=832,
                         source_lens_px=832, views=[camera], seam=bins,
                         camera_from_world=pose.ravel().tolist()))
        frames.append(SimpleNamespace(pts=13 + 3003*i, time_base=(1, 90000),
                                      _sensor_times=lambda n=i: x4_clock(n),
                                      _poses=lambda view, p=pose: p @ YAW,
                                      _seam=lambda: np.tile([3., 0, 0, 0, 0], (120, 1)),
                                      render=lambda view, image=rgb: image[..., ::-1]))

    def open_source(path, **options):
        source.path, source.options = path, options
        info.seam_reset_pts = options.get("seam_reset_pts")
        info.reframe_divisor = options.get("reframe_divisor", 1)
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
    assert row["verified_x4_timings"] == 2 and "sensor_s" not in json.dumps(row)
    assert row["codes"] == dict(samples=3072, mean_abs=0, p95_abs=0, max_abs=0)
    assert row["pixels"] == dict(total=1024, exact=1024)
    assert row["bgr8"] is None and "export" not in row
    assert row["seam_band"]["samples"] == 192 and row["seam_band"]["max_abs"] == 0
    assert row["worst_pose_deg"] == 0 and row["seam"]["choice"]["mismatches"] == 0
    assert trace.src.options["seam"] == "reframe" and "orientation" not in trace.src.options
    assert [r["source_frame"] for r in row["per_frame"]] == [0, 1]
    assert row["interpolation"] == "reframe" and row["orientation"] is None


def test_reduced_x4_decode_needs_explicit_matching_scale(trace):
    for row in trace.rows:
        row["decode_px"] = 208
    trace.run(error="decode size")
    report = trace.run("--match-decode")
    assert report["reframe_divisor"] == trace.src.options["reframe_divisor"] == 4
    assert report["pixels"] == dict(total=1024, exact=1024)
    trace.rows[1]["decode_px"] = 416
    trace.run("--match-decode", error="decode size")
    trace.rows[1]["source_lens_px"] = 1664
    trace.run("--match-decode", error="decode size")
    trace.run("--match-decode", "--layout", "max_eac", error="requires X4")


@pytest.mark.parametrize("field,side", [("sensor_s", 0), ("sensor_s", 1),
                                        ("exposure_s", 0), ("exposure_s", 1),
                                        ("readout_s", None)])
def test_x4_sensor_mismatch(trace, field, side):
    if side is None:
        trace.rows[1][field] += 1e-6
    else:
        trace.rows[1][field][side] += 1e-6
    trace.run(error=f"X4 {field} mismatch")


def test_x4_sensor_index_and_missing_diagnostic(trace):
    trace.frames[1]._sensor_times = lambda: dict(x4_clock(1), source_frame=0)
    trace.run(error="X4 sensor index mismatch")
    del trace.frames[1]._sensor_times
    trace.run(error="X4 sensor timing")


def test_chart_without_imu_uses_only_synthetic_clock(trace, tmp_path):
    trace.run()
    trace.src.info.motion_step_pts = 0
    for i, frame in enumerate(trace.frames):
        del frame._sensor_times
        trace.rows[i].update(sensor_s=[0, 0], exposure_s=[0, 0], readout_s=0)
        (tmp_path / f"pose-{i}-0.json").write_text(json.dumps(trace.rows[i]), encoding="utf-8")
    trace.src.next = iter(trace.frames).__next__
    api = runpy.run_path(str(SCRIPT))
    args = SimpleNamespace(layout="insta", backend="cpu", proxy=False, width=32, height=16,
                           frames=2, start_frame=0, stabilization="camera", interpolation="reframe",
                           yaw=90, pitch=0, roll=0, fov=50, end_view=None, projection="rectilinear")
    report = api["compare_sequence"](args, trace.src, tmp_path, api["trajectory"](args),
                                     chart_interval=Fraction(1001, 30000))
    assert report["verified_x4_timings"] == 0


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


def test_source_checks_reject_missing_shifted_and_malformed_inputs(trace, tmp_path):
    source = [tmp_path / f"source-{i}-0.sha256" for i in range(2)]
    for i, frame in enumerate(trace.frames):
        frame._matches_source = lambda value, byte=i: value == bytes([byte])*32
    trace.run("--check-source", error="source digests")
    for i, path in enumerate(source):
        path.write_text(f"{i:02x}" * 32 + "\n", encoding="ascii", newline="")
    report = trace.run("--check-source")
    assert report["verified_inputs"] == 2 and report["diagnostic_downloads"] == 0
    assert "01010101" not in json.dumps(report)
    source[1].write_bytes(source[0].read_bytes())
    trace.run("--check-source", error="decoded source mismatch")
    source[1].write_bytes(b"private_" * 8 + b"\n")
    trace.run("--check-source", error="invalid source digest")
    source[1].write_bytes(b"0" * 1000)
    trace.run("--check-source", error="invalid source digest")
    assert trace.run()["verified_inputs"] == 0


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


@pytest.fixture
def capture(trace, tmp_path, monkeypatch):
    original, lrv = tmp_path / "private_original", tmp_path / "private_proxy"
    original.touch()
    lrv.touch()
    monkeypatch.setenv("SISU360_ORIGINAL", str(original))
    monkeypatch.setenv("SISU360_PROXY", str(lrv))
    monkeypatch.delenv("SISU360_TRACE")
    monkeypatch.setenv("FFPROBE", "private_probe")
    calls = []
    real_run = subprocess.run

    def run(proxy=False, *, start=0, change=lambda facts, probe: None, error=None,
            bad_json=False, probe_error=False, delivery=False):
        trace.src.info.proxy = proxy
        for i, (row, frame) in enumerate(zip(trace.rows, trace.frames, strict=True)):
            row.update(x4_clock(start + i))
            frame._sensor_times = lambda n=start + i: x4_clock(n)
            frame.pts = 13 + (start + i) * 3003
        selected = str(lrv if proxy else original)
        validation = dict(valid=True, recording=selected, projection="rectilinear",
                          duration_frames=2, duration_s=.07, frames_per_second=29.97,
                          source_start_s=round(start * 1001/30000, 2),
                          source_end_s=round((start + 1) * 1001/30000, 2))
        facts = dict(rendered_from=selected, decoder="software", encoder="prores_ks",
                     interpolated_frames=0, validation=validation)
        if proxy:
            facts.update(is_preview=True, source_quality="proxy", width=32, height=16,
                         start_frame=0, end_frame=2, duration_s=.07)
        else:
            facts.update(metadata_stripped=True,
                         verification=dict(verified=True, frame_count=2, width=32, height=16,
                                           video_duration_s=.07, frames_per_second=29.97,
                                           has_audio=False, codec="prores", pix_fmt="yuv422p10le",
                                           unexpected_repeated_frames=0))
        probe = dict(streams=[dict(codec_type="video", codec_name="prores", profile="HQ",
                                   pix_fmt="yuv422p10le", width=32, height=16,
                                   time_base="1/30000", duration_ts=2002)],
                     frames=[dict(width=32, height=16, pts=i*1001) for i in range(2)])

        def command(argv, *, capture_output, timeout, input=None, env=None, **options):
            if delivery and argv[0] != "test_cli":
                return real_run(argv, capture_output=capture_output, timeout=timeout, input=input,
                                env=env, **options)
            if delivery:
                assert Path(env["FFMPEG"]).is_absolute()
                assert Path(env["FFMPEG"]).samefile(shutil.which("ffmpeg"))
            assert capture_output and timeout > 0
            calls.append(argv[0])
            if argv[0] == "private_probe":
                assert "-show_entries" in argv and "pts" in argv[argv.index("-show_entries") + 1]
                assert Path(argv[-1]).samefile(facts["output_path"])
                return SimpleNamespace(returncode=0, stdout=json.dumps(probe).encode(),
                                       stderr=b"private_corrupt" if probe_error else b"")
            assert argv[:3] == ["test_cli", "shot-preview" if proxy else "clip-export", "-"]
            flags = [] if proxy else ["--strip-metadata"]
            assert argv[3:-1] == ["--decoder", "software", "--color-grade", "none", *flags, "-o"]
            assert env["REFRAME360_RAW_RGB"] == "1" and str(original) not in argv
            spec = json.loads(input)
            assert Path(spec["recording"]) == original.resolve()
            assert spec["frame_rate"] == {"frames": 30000, "seconds": 1001}
            assert spec["source_time_s"][-1]["value"] == pytest.approx((start+2)*1001/30000)
            assert spec["lens_profile"] == "bare" and spec["virtual_shutter_angle_deg"][0]["value"] == 0
            folder = Path(env["REFRAME360_RAW_DIR"])
            assert not any(folder.iterdir())
            for path in tmp_path.glob("*.*"):
                (folder/path.name).write_bytes(path.read_bytes())
            facts["output_path"] = str(argv[-1])
            Path(argv[-1]).write_bytes(b"synthetic stub")
            change(facts, probe)
            stdout = b"private_invalid" if bad_json else json.dumps(facts).encode()
            return SimpleNamespace(returncode=0, stdout=stdout)

        monkeypatch.setattr(subprocess, "run", command)
        flags = ["--proxy"] if proxy else []
        if delivery:
            monkeypatch.delenv("FFPROBE")
            flags.append("--check-export")
        calls.clear()
        report = trace.run("--diagnostic", "test_cli", "--start-frame", str(start), *flags, error=error)
        if delivery:
            return report
        if not error:
            assert calls == ["test_cli", "private_probe"]
            assert report["codes"]["max_abs"] == 0
            assert report["capture"] == "live"
            assert report["verified_inputs"] == 0
        return calls

    return run


def test_export_requires_a_live_reference(trace):
    trace.run("--check-export", error="requires --diagnostic")


@pytest.mark.parametrize("version,err", [
    (b"ffmpeg version 9.10", b""), (b"ffmpeg version 9.1", b"private_diagnostic")
])
def test_export_requires_clean_ffmpeg_91(trace, monkeypatch, tmp_path, version, err):
    source = tmp_path / "private_original"
    source.touch()
    monkeypatch.setenv("SISU360_ORIGINAL", str(source))
    monkeypatch.setenv("FFMPEG", sys.executable)

    def fake_version(command, **kw):
        assert command[1:] == ["-version"]
        return SimpleNamespace(returncode=0, stdout=version, stderr=err)

    monkeypatch.setattr(subprocess, "run", fake_version)
    trace.run("--diagnostic", "test_cli", "--check-export",
              error="FFmpeg version failed" if err else "requires FFmpeg 9.1")


@pytest.mark.parametrize("proxy,colour,suffix,fault", [
    (False, "Rec.709", ":color_primaries=bt709:color_trc=bt709", None),
    (True, "HLG", ":color_primaries=bt2020:color_trc=arib-std-b67", "native"),
    (False, "I-Log", "", "reference"),
    (False, "I-Log", "", "quantized"),
    (True, "Rec.709", "", "tag"),
])
def test_decoded_prores(capture, trace, tmp_path, monkeypatch, proxy, colour, suffix, fault):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("ProRes comparison needs FFmpeg tools")
    monkeypatch.setenv("FFMPEG", ffmpeg)
    rgb = np.arange(2*16*32*3, dtype="<u2").reshape(2, *SIZE) * 19
    if fault == "quantized":
        rgb[0].fill(0)
    for i, frame in enumerate(trace.frames):
        rgb[i].tofile(tmp_path / f"frame-{i}.rgb48le")
        actual = rgb[i, ..., ::-1].copy()
        if fault == "quantized" and i == 0:
            actual[0, 0, 0] = 1  # Lost in 10-bit quantization. RGB48 still differs.
        if fault == "native" and i == 1:
            actual.fill(0)
        frame.render = lambda view, image=actual: image

    def make_reference(facts, _):
        # The instrumented fork is simulated. Both video paths use real FFmpeg.
        facts["validation"]["recorded_colour"] = colour
        if fault == "reference":
            rgb[0].fill(0)
        vf = ("scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
              "setparams=colorspace=bt709:range=tv" + suffix)
        subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le",
                        "-s", "32x16", "-r", "30000/1001", "-i", "pipe:0", "-map", "0:v:0",
                        "-vf", vf, "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0",
                        "-pix_fmt", "yuv422p10le", "-movflags", "+write_colr", "-f", "mov",
                        facts["output_path"]], input=rgb.tobytes(), check=True, capture_output=True,
                       timeout=30)

    error = {"reference": "reference replay mismatch at output 0", "tag": "color mismatch"}.get(fault)
    result = capture(proxy, start=10, change=make_reference, delivery=True, error=error)
    if not error:
        export = result["export"]
        assert export["frames"] == export["reference_replay_exact"] == 2
        assert export["exact"] == (1 if fault == "native" else 2)
        assert export["first_mismatch_output"] == (1 if fault == "native" else None)
        assert export["pixel_format"] == "yuv422p10le"
        assert result["pixels"]["exact"] == {"native": 512, "quantized": 1023}.get(fault, 1024)


def test_decoded_hashes_reject_partial_or_mistimed_frames(monkeypatch):
    module = runpy.run_path(str(SCRIPT))
    args = SimpleNamespace(width=32, height=16, frames=2)
    digest = b"d"*64
    header = b"#hash: SHA256\n#tb 0: 1/30000\n0,0,0,1001,2048," + digest + b"\n"
    last = b"0,1001,1001,1001,2048," + digest
    for bad in (b"", last[:-1], last.replace(b"1001", b"1002"), last.replace(b"2048", b"1024")):
        result = SimpleNamespace(returncode=0, stdout=header + bad, stderr=b"")
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: result)
        with pytest.raises(module["Mismatch"], match="framehash"):
            module["decoded_hashes"](args, "ffmpeg", "private_output", Fraction(1, 30000),
                                     Fraction(30000, 1001))


def test_decoded_software_h264(tmp_path):
    module = runpy.run_path(str(SCRIPT))
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("H.264 comparison needs FFmpeg tools")
    encoders = subprocess.check_output([ffmpeg, "-hide_banner", "-encoders"], timeout=30)
    if b" libx264 " not in encoders:
        pytest.skip("optional libx264 encoder")

    rate = Fraction(25)
    args = SimpleNamespace(width=128, height=72, frames=4)
    shape = (args.frames, args.height, args.width, 3)
    rgb = np.arange(np.prod(shape), dtype=np.uint32).reshape(shape).astype("<u2")
    folder = tmp_path / "trace"
    folder.mkdir()
    for i, image in enumerate(rgb):
        image.tofile(folder / f"frame-{i}.rgb48le")
    path = tmp_path / "reference.mp4"
    tags = ("bt709", "bt709")
    vf = ("scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
          "setparams=colorspace=bt709:range=tv:color_primaries=bt709:color_trc=bt709")
    subprocess.run([ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s",
                    "128x72", "-r", "25/1", "-i", "pipe:0", "-map", "0:v:0", "-vf", vf,
                    "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-maxrate", "80640",
                    "-bufsize", "161280", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    "-f", "mp4", path], input=rgb.tobytes(), check=True, capture_output=True,
                   timeout=30)
    encoder = "libx264"
    tick = module["probe_output"](args, path, rate, tags=tags, encoder=encoder)
    ref = SimpleNamespace(tool=ffmpeg, rate=rate, tick=tick, path=path, tags=tags)

    def render(sink):
        for image in rgb:
            sink(image[..., ::-1], None)
        return {}

    comparison = module["compare_encoded"](args, folder, ref, render, encoder=encoder)
    assert comparison["export"]["exact"] == comparison["export"]["reference_replay_exact"] == 4
    assert comparison["export"]["pixel_format"] == "yuv420p"


def test_h264_edit_duration_uses_millisecond_movie_clock(monkeypatch):
    module = runpy.run_path(str(SCRIPT))
    monkeypatch.delenv("FFPROBE", raising=False)
    args = SimpleNamespace(width=128, height=72, frames=10)
    stream = dict(width=128, height=72, codec_type="video", codec_name="h264",
                  pix_fmt="yuv420p", time_base="1/15360", duration_ts=5115)
    frames = [dict(width=128, height=72, pts=512 * i, duration=512) for i in range(10)]
    report = dict(streams=[stream], frames=frames)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=json.dumps(report).encode(), stderr=b""))
    probe = module["probe_output"]
    assert probe(args, "private_output", Fraction(30), encoder="libx264") == Fraction(1, 15360)
    frames[-1]["duration"] = 507
    with pytest.raises(module["Mismatch"], match="frame duration"):
        probe(args, "private_output", Fraction(30), encoder="libx264")
    frames[-1]["duration"] = 512
    stream["duration_ts"] = 5114
    with pytest.raises(module["Mismatch"], match="diagnostic duration"):
        probe(args, "private_output", Fraction(30), encoder="libx264")


@pytest.mark.parametrize("proxy", [False, True])
def test_capture_temporary_trace_and_remove_private_outputs(capture, proxy):
    targets = []
    capture(proxy, start=10, change=lambda f, p: targets.append(Path(f["output_path"])))
    assert not targets[0].parent.exists()
    capture(proxy, bad_json=True, error="diagnostic JSON")
    capture(proxy, probe_error=True, error="ffprobe failed")


def test_failed_capture(trace, tmp_path, monkeypatch):
    original = tmp_path / "private_original"
    original.touch()
    monkeypatch.setenv("SISU360_ORIGINAL", str(original))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    trace.run("--diagnostic", "test_cli", error="diagnostic export failed")

    def missing(*a, **k):
        raise FileNotFoundError("private_missing")

    monkeypatch.setattr(subprocess, "run", missing)
    trace.run("--diagnostic", "test_cli", error="cannot run diagnostic")


@pytest.mark.parametrize("proxy", [False, True])
def test_capture_checks_file_identity(capture, tmp_path, proxy):
    expected = tmp_path / ("private_proxy" if proxy else "private_original")
    other = tmp_path / ("private_original" if proxy else "private_proxy")
    alias = tmp_path / "private_alias"
    alias.hardlink_to(expected)
    capture(proxy, change=lambda f, p: f.update(rendered_from=str(alias)))
    for path in [other, tmp_path / "private_missing"]:
        capture(proxy, change=lambda f, p: f.update(rendered_from=str(path)), error="rendered_from")
    capture(proxy, change=lambda f, p: f["validation"].update(recording=str(other)), error="recording")
    capture(proxy, change=lambda f, p: f.update(output_path=str(other)), error="output path")


@pytest.mark.parametrize("proxy,change,error", [
    (True, lambda f: f.update(source_quality="original"), "preview"),
    (True, lambda f: f.update(start_frame=1), "preview"),
    (True, lambda f: f.update(start_frame=False), "preview"),
    (True, lambda f: f.update(end_frame=2.0), "preview"),
    (True, lambda f: f.update(width=30), "preview"),
    (True, lambda f: f.update(decoder="nvdec"), "decoder"),
    (True, lambda f: f.update(vfi_warning="private_fallback"), "interpolation"),
    (False, lambda f: f.update(interpolated_frames=1), "interpolation"),
    (False, lambda f: f.update(interpolated_frames=False), "interpolation"),
    (False, lambda f: f.update(metadata_stripped=False), "verification"),
    (False, lambda f: f["verification"].update(verified=1), "verification"),
    (False, lambda f: f["verification"].update(frame_count=1), "verification"),
    (False, lambda f: f["verification"].update(unexpected_repeated_frames=False), "verification"),
    (False, lambda f: f["verification"].update(height=18), "verification"),
    (False, lambda f: f["validation"].update(source_end_s=.07), "timing"),
    (True, lambda f: f["validation"].update(frames_per_second=30), "timing"),
])
def test_capture_rejects_mismatched_facts(capture, proxy, change, error):
    assert capture(proxy, change=lambda facts, _: change(facts), error=error) == ["test_cli"]


@pytest.mark.parametrize("proxy", [False, True])
@pytest.mark.parametrize("change,error", [
    (lambda p: p["streams"].append(dict(codec_type="audio")), "stream"),
    (lambda p: p["streams"][0].update(width=30), "stream"),
    (lambda p: p["streams"][0].update(time_base="1/0"), "time base"),
    (lambda p: p["streams"][0].update(duration_ts=2003), "duration"),
    (lambda p: p["frames"].pop(), "frame count"),
    (lambda p: p["frames"][0].update(pts=1), "PTS"),
    (lambda p: p["frames"][1].update(pts=1000), "PTS"),
    (lambda p: p["frames"][1].update(height=8), "dimensions"),
])
def test_capture_rejects_mismatched_frames(capture, proxy, change, error):
    capture(proxy, change=lambda _, probe: change(probe), error=error)


def test_empty_output_is_not_verified(capture):
    capture(change=lambda f, p: Path(f["output_path"]).write_bytes(b""), error="diagnostic export failed")


def test_preview_cannot_resize_the_requested_view(trace, monkeypatch):
    trace.src.info.proxy = True
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("unexpected export"))
    trace.run("--proxy", "--diagnostic", "test_cli", "--width", "962", error="960")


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
                   sensor_s=[(i + 2)*1001/30000]*2,
                   exposure_s=[.01]*2, readout_s=0,
                   camera_from_world=np.tile(np.eye(3), (34, 1, 1)).ravel().tolist())
        frame.pts += 6006
        frame._poses = lambda view: np.tile(YAW, (2, 17, 1, 1))
        del frame._seam, frame._sensor_times
    row = trace.run("--layout", "max_eac", "--start-frame", "2", "--stabilization", "world")
    assert row["verified_x4_timings"] == 0
    assert row["seam"] is row["seam_band"] is None
    assert trace.src.path == "private_MAX" and trace.src.options["seam"] == "fixed"
    assert trace.src.options["orientation"] == "reframe"
    assert row["per_frame"][0]["source_frame"] == 2
    for field, value, error in [
        ("readout_s", .01, "MAX centre pose"),
        ("sensor_s", [0.0, 0.0], "MAX clock"),
        ("sensor_s", [3*1001/30000, 3*1001/30000 + 1e-5], "MAX clock"),
        ("exposure_s", [.01, .02], "MAX clock"),
        ("exposure_s", [0, 0], "MAX clock"),
    ]:
        old = trace.rows[1][field]
        trace.rows[1][field] = value
        trace.run("--layout", "max_eac", "--start-frame", "2", error=error)
        trace.rows[1][field] = old
    trace.src.info.height = 672
    trace.rows[0].update(source_lens_px=672, decode_px=672)
    trace.run("--layout", "max_eac", "--start-frame", "2", error="decode size")


@pytest.mark.parametrize("change,error", [
    (dict(new_source=False), "sequence"), (dict(output=0), "sequence"),
    (dict(source_frame=0), "sequence"), (dict(part=1), "multiple exposures"),
    (dict(last_part=False), "multiple exposures"), (dict(source_rate_den=1000), "rate mismatch"),
    (dict(source_lens_px=1664), "decode size"),
    (dict(decode_px=416), "decode size"), (dict(views=[{}, {}]), "motion blur"),
    (dict(sensor_s=[0, float("inf")]), "non-finite"), (dict(seam=[]), "bin count"),
    (dict(camera_from_world=[0]*306), "rotation"),
])
def test_bad_trace(trace, change, error):
    trace.rows[1].update(change)
    trace.run(error=error)


def test_fresh_shot_and_continuous_history_control(trace):
    for i, (row, frame) in enumerate(zip(trace.rows, trace.frames, strict=True)):
        row.update(x4_clock(4 + i))
        frame._sensor_times = lambda n=4 + i: x4_clock(n)
        frame.pts += 4 * 3003
    assert trace.run("--start-frame", "4")["seam_history"] == "shot"
    assert trace.src.options["seam_reset_pts"] == 13 + 4*3003
    assert trace.run("--start-frame", "4", "--continuous-seam")["seam_history"] == "source"
    assert "seam_reset_pts" not in trace.src.options
    trace.run("--continuous-seam", error="requires a later")
    trace.run("--start-frame", "11", error="outside motion timeline")
    # A late shot still uses the first IMU sample as its epoch.
    trace.rows[0]["sensor_s"] = x4_clock(0)["sensor_s"]
    trace.run("--start-frame", "4", error="X4 sensor_s mismatch")


def test_all_windows_need_complete_motion_coverage(trace):
    trace.run("--start-frame", "11", "--continuous-seam", error="outside motion timeline")
    trace.src.info.motion_frames = 1
    trace.run(error="outside motion timeline")
    trace.src.info.layout = "max_eac"
    trace.run("--layout", "max_eac", error="outside motion timeline")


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
