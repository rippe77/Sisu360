"""Exercise the installed package through the standalone benchmark CLI."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

from fixtures_camera import append_camera
from fixtures_h264 import fixture_encoder
from sphere import sphere

BENCH = Path(__file__).resolve().parents[1] / "examples" / "bench.py"


def test_preview_latency_excludes_first_seek(monkeypatch):
    pytest.importorskip("cv2")
    monkeypatch.syspath_prepend(str(BENCH.parent))
    from bench_live_preview import steady_latency

    sample = steady_latency([1., .01, .02, .03, .04, .05], .04)
    assert sample["frames"] == 5 and sample["over_interval"] == 1
    assert sample["p50_s"] == .03 and sample["max_s"] == .05
    assert sample["p95_s"] == pytest.approx(.048)
    assert sample["p99_s"] == pytest.approx(.0496)
    assert steady_latency([1., .01], .04)["p99_s"] == .01


@pytest.mark.parametrize("kind", ["x4-proxy", "x4-original", "max-original"])
def test_preview_fixture_selection(tmp_path, monkeypatch, kind):
    pytest.importorskip("cv2")
    monkeypatch.syspath_prepend(str(BENCH.parent))
    from bench_live_preview import preview_input

    for key in ("MAX", "ORIGINAL", "PROXY"):
        path = tmp_path / key
        path.touch()
        monkeypatch.setenv("SISU360_" + key, str(path))
    args = SimpleNamespace(input=kind)
    original, options = preview_input(args)
    assert original == tmp_path / ("MAX" if kind == "max-original" else "ORIGINAL")
    assert options["motion"] and options["orientation"] == "reframe"
    if kind == "max-original":
        assert args.layout == "max_eac" and "lens" not in options and "seam" not in options
    else:
        assert args.layout == "insta" and options["lens"] == "bare" and options["seam"] == "reframe"
    assert args.proxy == ("proxy" in options) == (kind == "x4-proxy")


@pytest.mark.parametrize("shutter,prefetch", [(0, False), (180, True)])
def test_matched_shot_settings(tmp_path, monkeypatch, capsys, shutter, prefetch):
    monkeypatch.syspath_prepend(str(BENCH.parent))
    import bench_reference_shot as bench

    original = tmp_path / "synthetic.insv"
    original.touch()
    monkeypatch.setenv("SISU360_ORIGINAL", str(original))
    monkeypatch.setenv("FFMPEG", sys.executable)
    monkeypatch.setattr(bench.s, "inspect", lambda *a, **kw: SimpleNamespace(
        num=1, den=30000, motion_step_pts=1001))
    monkeypatch.setattr(bench, "ffmpeg", lambda *a: b"ffmpeg version 9.1")
    monkeypatch.setattr(bench, "decoded_hashes", lambda *a, **kw: [b"a", b"b"])
    calls = []

    def reference(args, env, payload, source, path):
        assert [x["value"] for x in payload["virtual_shutter_angle_deg"]] == [shutter]*2
        calls.append("fork")
        return dict(tick=1)

    def delivery(args, env, source, proxy, spec, path):
        assert [x.value for x in spec.virtual_shutter_angle_deg] == [shutter]*2
        assert args.prefetch == prefetch
        calls.append("sisu")
        return dict(tick=1)

    monkeypatch.setattr(bench, "reference_delivery", reference)
    monkeypatch.setattr(bench, "sisu_delivery", delivery)
    argv = ["bench", "--original", "--reference", sys.executable, "--frames", "2", "--repeat", "2"]
    if prefetch:
        argv.extend(["--prefetch", "--shutter", str(shutter)])
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()
    assert calls == ["fork", "sisu", "sisu", "fork"]
    for row in map(json.loads, capsys.readouterr().out.splitlines()):
        assert row["exact"] == 2 and row["shutter"] == shutter and row["prefetch"] == prefetch
    for angle in ("-1", "361", "nan"):
        monkeypatch.setattr(sys, "argv", [*argv, "--shutter", angle])
        with pytest.raises(SystemExit, match="2"):
            bench.main()


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("bits", [8, 16])
def test_preview_reference_across_mounts(tmp_path, monkeypatch, bits, keep):
    pytest.importorskip("cv2")
    monkeypatch.syspath_prepend(str(BENCH.parent))
    import bench_live_preview as preview
    import numpy as np

    original = tmp_path / "private.insv"
    original.write_bytes(b"fixture")
    root = tmp_path / "checksums"
    args = SimpleNamespace(input="x4-original", width=32, height=16, frames=2, start=23,
                           pitch=-5, yaw=68, fov=90, stabilization="world", backend="cuda",
                           projection="stereographic", save_checksums=root, capture_only=None,
                           diagnostic="fork", reference="plain", bgr8_only=False, keep_trace=keep)
    wide = np.full((16, 32, 3), [257, 129, 128], dtype="<u2")

    class Camera:
        decoded = 2
        changed = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def seek_pts(self, pts):
            self.pts = pts
            return True

        def grab(self):
            return self.seek_pts(self.pts + 10)

        def retrieve(self, *, yaw, bits=8):
            frame = wide.copy() if bits == 16 else ((wide.astype("u4") + 128) // 257).astype("u1")
            if self.changed == bits and yaw == 70:
                frame[0, 0, 2] ^= 1
            return True, frame

    calls = []

    def diagnostic(settings, env, document, source, output, *, diagnostic):
        assert diagnostic
        calls.append(diagnostic)
        folder = Path(env["REFRAME360_RAW_DIR"])
        output.write_bytes(b"encoded")
        for i in range(2):
            wide[..., ::-1].tofile(folder / f"frame-{i}.rgb48le")
            (folder / f"pose-{i}-0.json").write_text(
                json.dumps(dict(source_frame=i + 23, last_part=True)), encoding="ascii")

    def check():
        return preview.check_preview(args, original, {}, 230, 10,
                                     dict(recording=str(original), width=args.width), original)

    monkeypatch.setattr(preview.s, "VideoCapture", lambda *a, **kw: Camera())
    monkeypatch.setattr(preview, "reference", diagnostic)
    monkeypatch.setenv("FFMPEG", sys.executable)
    monkeypatch.setattr(preview.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**31))
    changed, _, _, stored = check()
    assert changed == 0 and stored == keep
    assert not list(root.rglob("*.mp4"))
    with pytest.raises(preview.Mismatch, match="already exists"):
        check()
    manifest, = root.glob("*/frames.json")
    saved = manifest.read_bytes()
    assert b"private" not in saved
    original = original.rename(tmp_path / "renamed.insv")
    args.backend = "cpu"
    args.capture_only, args.save_checksums = root, None
    args.keep_trace = True
    with pytest.raises(preview.Mismatch, match="requires --save-checksums"):
        check()
    args.keep_trace = False
    assert check() == (0, None, None, None)
    assert len(calls) == 1
    Camera.changed = bits
    label = "stored trace" if keep else "regenerated trace"
    depth = "BGR8" if bits == 8 else "RGB48"
    with pytest.raises(preview.Mismatch, match=f"output 1.*{label}.*{depth}.*pixels = 1"):
        check()
    assert len(calls) == (1 if keep else 2)
    assert manifest.read_bytes() == saved
    Camera.changed = None
    rows = json.loads(saved)
    rows[1]["bgr16"] = "0"*64
    manifest.write_text(json.dumps(rows), encoding="ascii")
    with pytest.raises(preview.Mismatch, match="output 1.*matched on replay"):
        check()
    args.diagnostic = None
    with pytest.raises(preview.Mismatch, match="stored trace" if keep else "supply --diagnostic"):
        check()
    args.width = 64
    with pytest.raises(preview.Mismatch, match="missing preview"):
        check()
    args.width = 32
    original.write_bytes(b"changed")
    with pytest.raises(preview.Mismatch, match="missing preview"):
        check()


@pytest.fixture
def command(tmp_path):
    clip = tmp_path / "private-name.y4m"
    sphere(clip)
    return [sys.executable, str(BENCH), str(clip), "--layout", "equirect", "--width", "96"]


def stats(command, *args):
    raw = subprocess.check_output([*command, *args, "--json"], text=True)
    assert "private-name" not in raw
    result = json.loads(raw)
    assert result["p95_ms"] >= result["p50_ms"] > 0
    assert result["fps"] == pytest.approx(1000 / result["mean_ms"])
    assert result["render_decodes"] == 0
    return result


@pytest.mark.parametrize("mode", ["cubic", "bilinear_2x2"])
def test_filter_selection(command, mode):
    result = stats(command, "--interpolation", mode, "--frames", "2")
    assert result["interpolation"] == mode and result["pixel_revision"] > 0


def test_native_read_bytes(command):
    import sisu360 as s

    path = Path(command[2])
    with s.open(path, layout="equirect") as source:
        opened = source.demux_bytes
        assert opened > 0
        for i in range(5):
            frame = source.next()
            before = source.demux_bytes
            assert before >= opened and frame.pts == i
            frame.render_views([s.View(96, 54, yaw=yaw) for yaw in (0, 90)])
            assert source.demux_bytes == before
        assert before >= path.stat().st_size
        assert source.seek_pts(0).pts == 0
        assert source.demux_bytes > before
    with pytest.raises(ValueError, match="closed"):
        _ = source.demux_bytes


@pytest.mark.parametrize("warmup", [0, 2])
def test_retained_projection(command, warmup):
    # Seven sets from one instant of a five-picture file, including two views per set.
    row = stats(command, "--retain-first", "--warmup", str(warmup), "--frames", "7",
                "--views", "2", "--pattern", "moving", "--reuse-output")
    assert row["retain_first"] and row["complete"] and row["frames"] == 7
    assert row["seek0_ms"] > 0 and row["decoded"] == row["warmup_decoded"] == 1
    assert row["demux_bytes"]["timed"] == 0
    assert row["decode"] == dict(mean_ms=0, p50_ms=0, p95_ms=0)
    assert row["mean_ms"] == row["render"]["mean_ms"]


@pytest.mark.parametrize("flag", ["--compare-stride", "--seek-seed"])
def test_retained_projection_rejects_seek_comparison(command, flag):
    run = subprocess.run([*command, "--retain-first", flag, "1"], text=True, capture_output=True)
    assert run.returncode and not run.stdout and "--retain-first cannot be combined" in run.stderr


def test_stages_and_warmup(command):
    result = stats(command, "--frames", "3", "--warmup", "2", "--views", "2")
    assert result["complete"] and result["frames"] == 3
    assert result["decoded"] == 5 and result["warmup_decoded"] == 2
    reads = result["demux_bytes"]
    assert reads["open"] > 0 and reads["timed"] > 0 and reads["warmup"] >= 0
    assert reads["total"] == reads["open"] + reads["warmup"] + reads["timed"]
    assert result["backend"] == "cpu" and result["layout"] == "equirect"
    assert result["decoded_frame_downloads"] == result["expected_host_output_downloads"] == 0
    assert result["pattern"] == "fixed" and result["views"] == 2
    assert result["fov"] == 90 and "fov_sweep" not in result
    assert result["open_ms"] > 0 and result["seek0_ms"] > 0
    assert result["peak_rss_bytes"] > 0
    assert result["seeks"] is None and "gpu_profile" not in result
    for stage in ("decode", "render"):
        assert result[stage]["p95_ms"] >= result[stage]["p50_ms"] > 0
    assert result["mean_ms"] == pytest.approx(
        result["decode"]["mean_ms"] + result["render"]["mean_ms"]
    )


def test_moving_and_cold_seeks(command):
    result = stats(command, "--frames", "5", "--warmup", "0", "--pattern", "moving",
                   "--seek-seed", "0", "--seeks", "4", "--views", "2")
    assert result["frames"] == result["decoded"] == 5
    assert result["pattern"] == "moving" and result["warmup_decoded"] == 0
    seeks = result["seeks"]
    assert seeks["seed"] == 0 and seeks["count"] == 4
    assert seeks["decoded"] >= 4 and seeks["render_decodes"] == 0
    for stage in ("open", "seek", "render", "total"):
        assert seeks[stage]["p95_ms"] >= seeks[stage]["p50_ms"] > 0


@pytest.mark.parametrize("pattern", ["fixed", "moving"])
def test_fov_sweep_tracks_request_index(monkeypatch, pattern):
    monkeypatch.setattr("sisu360.View", lambda *args, **kwargs: kwargs)
    args = SimpleNamespace(pattern=pattern, width=96, height=54, yaw=[0, 90], pitch=0,
                           fov=80, fov_sweep=(80, 140), bits=8, projection="fisheye",
                           stabilization="camera")
    views_at = runpy.run_path(str(BENCH))["views_at"]
    for i, fov in [(0, 80), (1, 82), (29, 138), (30, 140), (31, 138), (60, 80), (1, 82)]:
        views = views_at(args, i)
        offset = i if pattern == "moving" else 0
        assert [v["yaw"] for v in views] == [offset, 90 + offset]
        assert [v["fov"] for v in views] == [fov, fov]


def test_fov_sweep_replay_and_retention(command):
    options = ["--projection", "fisheye", "--fov-sweep", "90", "220", "--pattern", "moving",
               "--views", "2", "--reuse-output", "--warmup", "1"]
    row = stats(command, *options, "--frames", "2", "--compare-stride", "2",
                "--seek-seed", "42", "--seeks", "3", "--compare-seeks")
    assert row["fov"] == 90 and row["fov_sweep"] == dict(
        low=90, high=220, waveform="triangle", period_requests=60)
    assert row["ordered_seeks"]["matched"] == 2 and row["seeks"]["retained"]["matched"] == 3
    kept = stats(command, *options, "--frames", "61", "--retain-first")
    assert kept["complete"] and kept["decoded"] == 1 and kept["demux_bytes"]["timed"] == 0


@pytest.mark.parametrize("bounds", [
    ["90", "90"], ["110", "90"], ["4", "90"], ["90", "146"], ["nan", "90"], ["90", "inf"],
    ["90", "221", "--projection", "fisheye"], ["90", "120", "--analysis"],
])
def test_invalid_fov_sweep(monkeypatch, capsys, bounds):
    monkeypatch.setattr(sys, "argv", [str(BENCH), "unused", "--fov-sweep", *bounds])
    with pytest.raises(SystemExit) as failure:
        runpy.run_path(str(BENCH))["main"]()
    assert failure.value.code == 2 and "error: --fov-sweep" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [[], ["--reuse-output", "--bits", "16"]])
def test_compare_seeks(command, extra):
    results = stats(command, "--analysis", "--frames", "2", "--seek-seed", "43",
                    "--seeks", "8", "--compare-seeks", *extra)
    cold = results["seeks"]
    kept = cold["retained"]
    assert kept["matched"] == cold["count"] == 8
    assert cold["demux_bytes"]["open"] == 8 * kept["demux_bytes"]["open"] > 0
    for stats_ in (cold, kept):
        reads = stats_["demux_bytes"]
        assert reads["warmup"] == 0 and reads["total"] == reads["open"] + reads["timed"]
    assert kept["open_ms"] > 0 and kept["decoded"] == cold["decoded"]
    assert kept["render_decodes"] == kept["decoded_frame_downloads"] == 0
    assert kept["total"]["mean_ms"] == pytest.approx(
        kept["seek"]["mean_ms"] + kept["render"]["mean_ms"])
    assert kept["including_open_mean_ms"] == pytest.approx(
        kept["total"]["mean_ms"] + kept["open_ms"] / 8)


@pytest.mark.parametrize("mismatch", ["pts", "pixels"])
def test_seek_comparison_rejects_mismatches(monkeypatch, mismatch):
    import numpy as np
    from contextlib import nullcontext

    calls = []

    def open_source(*args, **kwargs):
        requests = []
        calls.append(requests)

        def seek(t):
            requests.append(t)
            changed = len(requests) > 1
            image = np.zeros((1, 1, 3), dtype=np.uint8)
            return SimpleNamespace(
                pts=int(changed and mismatch == "pts"),
                render_views=lambda views: [image, image + int(changed and mismatch == "pixels")],
            )

        return nullcontext(SimpleNamespace(seek=seek, decoded=0, downloads=0))

    monkeypatch.setattr("sisu360.open", open_source)
    args = SimpleNamespace(backend="cpu", original="", proxy="", layout="auto", lens="auto",
                           seek_seed=3, seeks=2, pattern="fixed", width=1, height=1,
                           yaw=[0, 90], fov=90, pitch=0, projection="rectilinear",
                           stabilization="camera", bits=8, gpu_profile=False, compare_seeks=True)
    with pytest.raises(ValueError, match="retained seek"):
        runpy.run_path(str(BENCH))["cold_seeks"](args, 1)
    assert len(calls) == 3 and calls[-1] == calls[0] + calls[1]


@pytest.mark.parametrize("warmup,wanted,complete", [(0, 3, True), (1, 2, False)])
def test_compare_stride(command, warmup, wanted, complete):
    import sisu360 as s

    result = stats(command, "--analysis", "--pattern", "moving", "--compare-stride", "2",
                   "--frames", "3", "--warmup", str(warmup), "--reuse-output", "--bits", "16")
    assert result["complete"] is complete and result["frames"] == wanted
    assert result["decoded"] == 5 and result["warmup_decoded"] == warmup
    replay = result["ordered_seeks"]
    assert replay["stride"] == 2 and replay["matched"] == wanted
    assert replay["warmup_decoded"] == warmup
    # A seek can decode earlier pictures, even with an intra-only fixture.
    with s.open(command[2], layout="equirect") as source:
        assert [source.seek_pts(t).pts for t in (0, 2, 4)] == [0, 2, 4]
        assert replay["decoded"] == source.decoded
        assert replay["demux_bytes"]["total"] == source.demux_bytes
    assert replay["render_decodes"] == 0
    assert replay["total"]["p95_ms"] >= replay["total"]["p50_ms"] > 0
    assert result["seeks"] is None


def test_stride_replays_actual_vfr_timestamps(command):
    from test_time import encode

    path = Path(command[2])
    command[2] = str(encode(
        path, "vfr.mp4", "-r", 5, "-i", path, "-vf",
        "settb=1/25,setpts='11+3*eq(N,1)+7*eq(N,2)+8*eq(N,3)'",
        "-fps_mode", "passthrough", "-enc_time_base", "1:25", "-frames:v", 4,
        "-video_track_timescale", 25, "-bf", 0, "-c:v", "mpeg4", "-bsf:v", "setts=duration=5",
    ))
    result = stats(command, "--warmup", "1", "--frames", "1", "--compare-stride", "3")
    assert result["decoded"] == 4 and result["ordered_seeks"]["matched"] == 1


def test_analysis_and_partial_sample(command):
    result = stats(command, "--analysis", "--frames", "10")
    assert result["views"] == 4 and result["frames"] == 4
    assert result["decoded"] == 5 and result["warmup_decoded"] == 1
    assert result["yaw"] == [0, 90, 180, -90]
    assert result["pitch"] == -5 and result["fov"] == 110
    assert not result["complete"] and result["requested_frames"] == 10
    assert result["output_bytes_per_frame"] == 4 * 96 * 54 * 3


def test_reuse_output(command):
    result = stats(command, "--warmup", "0", "--frames", "4", "--analysis", "--bits", "16",
                   "--pattern", "moving", "--reuse-output", "--seek-seed", "0", "--seeks", "3")
    assert result["reuse_output"] is True and result["decoded"] == 4
    assert result["seeks"]["render_decodes"] == 0


def test_reuse_one_array_per_view():
    sample = runpy.run_path(str(BENCH))["sample"]
    first = [object(), object()]
    writes = []
    frame = SimpleNamespace(render_views=lambda views: first,
                            render_into=lambda view, out: writes.append((view, out)))
    src = SimpleNamespace(decoded=1, next=lambda: frame)
    outputs = []
    sample(src, [0, 90], outputs=outputs)
    sample(src, [1, 91], outputs=outputs)
    assert writes == [(1, first[0]), (91, first[1])]


def test_gpu_profile_requires_cuda(command):
    run = subprocess.run([*command, "--gpu-profile", "--json"], capture_output=True, text=True)
    assert run.returncode and not run.stdout
    assert "--gpu-profile requires --backend cuda" in run.stderr


def test_gpu_summary_without_pool():
    summarize = runpy.run_path(str(BENCH))["gpu_summary"]
    sample = dict(output_bytes=123, lens_flag_bytes=0, kernel_ms=1, lens_flag_ms=0,
                  output_ms=2, workspace_peak_bytes=124)
    profile = summarize([sample, dict(sample, kernel_ms=3)])["gpu_profile"]
    assert profile["kernel"]["p50_ms"] == 2 and profile["output_bytes"] == 246
    assert profile["workspace_peak_bytes"] == 124
    assert profile["pool_used_peak_bytes"] is profile["pool_reserved_peak_bytes"] is None
    assert "optics_bytes" not in profile
    profiled = dict(sample, optics_ms=.25, optics_bytes=3840)
    stats = summarize([profiled, dict(profiled, optics_ms=.75)])["gpu_profile"]
    assert stats["optics_bytes"] == 7680 and stats["optics"]["p50_ms"] == .5


@pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")
@pytest.mark.parametrize("dual", [False, True])
def test_gpu_profile(tmp_path, dual):
    import numpy as np
    import sisu360 as s

    clip = tmp_path / "private-name.mp4"
    encoder = fixture_encoder()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=256x128:r=25",
                    "-frames:v", "24", "-c:v", encoder, "-pix_fmt", "yuv420p", str(clip)],
                   check=True)
    if dual:
        lens = [1, 48, 48, 64, 64, 0, 0, 90] + [0] * 8 + [256, 128, 0]
        append_camera(clip, {54: "_".join(map(str, [2] + lens * 2))}, side=128)
    layout, lens_name = ("auto", "bare") if dual else ("equirect", "auto")
    with s.open(clip, layout=layout, lens=lens_name, backend="cuda") as src:
        frame = src.next()
        views = [s.View(99, 55, yaw=90, bits=depth) for depth in (8, 16)]
        images, _ = frame._profile_views(views)
        for actual, expected in zip(images, frame.render_views(views), strict=True):
            np.testing.assert_array_equal(actual, expected)
        assert src.downloads == 0 and src.decoded == 1

    targets = [np.empty_like(image) for image in images]
    for view, out, expected in zip(views, targets, images, strict=True):
        frame.render_into(view, out)
        np.testing.assert_array_equal(out, expected)
        out.fill(0)
    reused, _ = frame._profile_views(views, targets)
    for actual, out, expected in zip(reused, targets, images, strict=True):
        assert actual is out
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="distinct"):
        frame._profile_views([views[0]] * 2, [targets[0]] * 2)

    cmd = [sys.executable, str(BENCH), str(clip), "--layout", layout, "--lens", lens_name]
    if dual:
        cmd.append("--reuse-output")
    result = stats(cmd, "--gpu-profile", "--backend", "cuda", "--frames", "3", "--warmup", "1",
                   "--analysis", "--pattern", "moving", "--width", "99", "--bits", "16",
                   "--seek-seed", "77", "--seeks", "2", "--compare-seeks")
    assert result["decoded_frame_downloads"] == 0
    kept = result["seeks"]["retained"]
    assert kept["matched"] == 2 and kept["decoded_frame_downloads"] == 0
    for series, count in ((result, 3), (result["seeks"], 2), (kept, 2)):
        p = series["gpu_profile"]
        assert p["kernel"]["p50_ms"] > 0 and p["output"]["p50_ms"] > 0
        assert (p["lens_flag"]["p50_ms"] > 0) == dual
        assert p["output_bytes"] == count * result["output_bytes_per_frame"]
        assert p["lens_flag_bytes"] == count * 4 * (4 if dual else 0)
        assert p["optics_bytes"] == 0
        assert p["workspace_peak_bytes"] == (99 * 55 * 6 + 3) // 4 * 4 + (4 if dual else 0)
        if p["pool_used_peak_bytes"] is not None:
            assert p["pool_reserved_peak_bytes"] >= p["pool_used_peak_bytes"] >= p["workspace_peak_bytes"]


def test_legacy_text_output(command):
    output = subprocess.check_output([*command, "--frames", "2"], text=True)
    assert "frames 2 views 1 width 96 decoded 3 fps" in output
    assert "p50/p95" in output


@pytest.mark.parametrize("hold", ["world", "camera_heading", "fpv"])
def test_requested_hold_reaches_every_view(monkeypatch, hold):
    monkeypatch.setattr("sisu360.View", lambda *args, **kwargs: kwargs)
    args = SimpleNamespace(pattern="moving", width=96, height=54, yaw=[0, 90], pitch=0,
                           fov=90, bits=8, projection="rectilinear", stabilization=hold)
    views = runpy.run_path(str(BENCH))["views_at"](args, 3)
    assert [v.get("stabilization") for v in views] == [hold, hold]


def test_rejects_repeated_decoding():
    sample = runpy.run_path(str(BENCH))["sample"]

    def render(views):
        source.decoded += 1
        return views

    source = SimpleNamespace(decoded=1, next=lambda: SimpleNamespace(render_views=render))
    with pytest.raises(RuntimeError, match="another decode"):
        sample(source, [0, 90])


@pytest.mark.parametrize("option", [("--warmup", "5"), ("--frames", "0"), ("--views", "0"),
                                     ("--compare-seeks",), ("--compare-stride", "0")])
def test_empty_measurement_rejected(command, option):
    run = subprocess.run([*command, *option, "--json"], capture_output=True, text=True)
    assert run.returncode != 0 and not run.stdout
    assert "error:" in run.stderr and "Traceback" not in run.stderr
