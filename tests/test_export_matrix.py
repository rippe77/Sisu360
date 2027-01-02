"""Verify benchmark controls without camera files, NVENC or external renderers."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def matrix(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import bench_export_matrix as bench

    original = tmp_path / "synthetic.insv"
    original.touch()
    monkeypatch.setenv("SISU360_ORIGINAL", str(original))
    for key in ("FFMPEG", "FFPROBE"):
        monkeypatch.setenv(key, sys.executable)
    versions = iter((b"ffmpeg version 9.1", b"ffprobe version 9.1"))
    monkeypatch.setattr(bench, "ffmpeg", lambda *args: next(versions))
    info = SimpleNamespace(
        model="Insta360 X4", tracks=2, proxy=False, num=1, den=30000, motion_step_pts=1001,
        motion_frames=1380, matrix="bt709", range="pc")
    monkeypatch.setattr(bench.s, "open", lambda *a, **kw: nullcontext(SimpleNamespace(info=info)))
    return bench


@pytest.mark.parametrize("retain", [False, True])
def test_export_comparisons_and_verification_cache(matrix, tmp_path, monkeypatch, capsys, retain):
    calls = []
    checked = []

    def run(case, args, env, original, spec, movie):
        assert args.start == 30 and args.frames == 1350 and args.shutter == 180
        assert args.host_buffer == "allocate" and not args.pipe_prefetch
        assert args.width == 3840 and args.height == 2160
        assert args.end_yaw == 68 + 360 * 1349 / 1350
        if case in ("upstream", "fork"):
            assert spec["sound"] == "none"
        else:
            assert spec.bits == 16 and spec.duration_frames == args.frames
        calls.append(case)
        movie.write_bytes(matrix.GROUPS[case].encode())
        return dict(seconds=45)

    def verify(args, env, movie):
        checked.append(movie.read_bytes())
        return [checked[-1]] * args.frames

    monkeypatch.setattr(matrix, "reference", run)
    monkeypatch.setattr(matrix, "sisu", run)
    monkeypatch.setattr(matrix, "verify", verify)
    opts = SimpleNamespace(frames=1350, case=None, repeat=2, host_load=False, work=tmp_path,
                           keep_first=tmp_path / "private" if retain else None)
    matrix.benchmark(opts)
    assert calls == list(matrix.CASES) + list(reversed(matrix.CASES))
    assert checked == [b"x264", b"nvenc", b"opencv"]
    rows = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert all(row["different_yuv_frames"] == 0 and row["fps"] == 30 for row in rows)
    assert {row["case"]: row["compared_with"] for row in rows} == {
        "upstream": "upstream", "cpu": "upstream", "upload": "upstream", "fork": "fork",
        "pipe": "fork", "roundtrip": "roundtrip", "device": "roundtrip", "prefetch": "roundtrip"}
    if retain:
        assert {file.stem: file.read_text() for file in opts.keep_first.glob("*.mp4")} == matrix.GROUPS
        assert all(file.parent == opts.keep_first for file in tmp_path.rglob("*.mp4"))
        with pytest.raises(matrix.Mismatch, match="new private output directory"):
            matrix.benchmark(opts)
        assert len(calls) == 2 * len(matrix.CASES)
    else:
        assert not list(tmp_path.rglob("*.mp4"))


def test_changed_export_requires_another_decode(matrix, tmp_path, monkeypatch):
    def run(case, args, env, original, spec, movie):
        movie.write_bytes(case.encode())
        return dict(seconds=1)

    monkeypatch.setattr(matrix, "sisu", run)
    monkeypatch.setattr(matrix, "verify", lambda args, env, movie: [b"same", movie.read_bytes()])
    with pytest.raises(matrix.Mismatch, match="decoded images differ"):
        matrix.benchmark(SimpleNamespace(frames=2, case=["device", "prefetch"], repeat=1,
                                         host_load=False, work=tmp_path))
    assert not list(tmp_path.rglob("*.mp4"))


@pytest.mark.parametrize("case,backend,upload,encoder", [
    ("cpu", "cpu", False, "libx264"), ("upload", "cuda", True, "libx264"),
    ("pipe", "cuda", False, "h264_nvenc")])
def test_named_codec_routes(matrix, monkeypatch, case, backend, upload, encoder):
    def encode(args, *rest, **options):
        assert args.backend == backend and args.bgr_pipe and not args.prefetch
        assert options == {"encoder": encoder, "software_decode": upload}
        return dict(render_encode_s=12.)

    monkeypatch.setattr(matrix, "encode_pipe", encode)
    assert matrix.sisu(case, matrix.settings(13), {}, None, None, None) == dict(seconds=12.)


def test_rgb48_packet_identity(matrix):
    from check_export_rgb import frame_hashes

    args = matrix.settings(2)
    header = ("#hash: SHA256\n#tb 0: 1001/30000\n#codec_id 0: rawvideo\n"
              "#dimensions 0: 3840x2160\n")
    first = "0, 0, 0, 1, 49766400, " + "a" * 64 + "\n"
    last = "0, 1, 1, 1, 49766400, " + "b" * 64 + "\n"
    assert frame_hashes(args, header + first + last) == ["a" * 64, "b" * 64]
    for invalid in (first, last + first, first + first, first + last.replace("49766400", "24883200"),
                    first + last[:-2], first + last + last):
        with pytest.raises(matrix.Mismatch):
            frame_hashes(args, header + invalid)
    with pytest.raises(matrix.Mismatch):
        frame_hashes(args, header.replace("1001/30000", "30000/1001") + first + last)


def test_matrix_rejects_short_input(matrix, monkeypatch, tmp_path):
    info = SimpleNamespace(model="Insta360 X4", tracks=2, proxy=False, num=1, den=30000,
                           motion_step_pts=1001, motion_frames=1379, matrix="bt709", range="pc")
    monkeypatch.setattr(matrix.s, "open", lambda *a, **kw: nullcontext(SimpleNamespace(info=info)))
    with pytest.raises(matrix.Mismatch, match="long enough"):
        matrix.benchmark(SimpleNamespace(frames=1350, case=None, repeat=1, host_load=False, work=tmp_path))

@pytest.mark.parametrize("route", ["cpu", "upload", "cuda", "prefetch"])
def test_profile_ignores_warmup_and_keeps_overlapping_times(matrix, route, monkeypatch):
    import profile_export as profile

    class Shot:
        info = SimpleNamespace(stream_probes=2)

        def __init__(self, path, spec, **options):
            assert options["backend"] == ("cpu" if route == "cpu" else "cuda")
            assert options["prefetch"] == (route == "prefetch")
            assert options["software_decode"] == (route == "upload")

        def _render_timed(self, index):
            image = SimpleNamespace(shape=(2160, 3840, 3), itemsize=2)
            elapsed = (.1, .001, .003)[index]
            return image, dict(decode_s=elapsed, exposure_s=elapsed * 2,
                               cuda_output_bytes=100, cuda_workspace_peak_bytes=10 - index)

        def _decoder_counts(self):
            return dict(decoded=6, seeks=1, seam_updates=3)

    monkeypatch.setattr(profile.s, "open_shot", Shot)
    result = profile.stages(route, matrix.settings(3), None, SimpleNamespace(bits=16), 1)
    assert result["steady"] == 2 and result["decoded"] == 6 and result["seam_updates"] == 3
    assert result["ms"]["decode_s"] == dict(mean=2, p50=2, p95=3)
    assert result["ms"]["exposure_s"] == dict(mean=4, p50=4, p95=6)
    assert result["workspace_peak_bytes"] == 9
    assert result["steady_totals"] == {"cuda_output_bytes": 200}


@pytest.mark.parametrize("changed", [False, True])
def test_prepared_writer_requires_identical_files(matrix, tmp_path, monkeypatch, capsys, changed):
    import profile_export as profile

    monkeypatch.setenv("SISU360_EXPORT", "test")
    args = SimpleNamespace(frames=36, writer=True, isolate=False, repeat=2, bits=8, host_load=False, work=tmp_path)
    calls = []

    def export(command, **kwargs):
        case = command[-1]
        calls.append(case)
        Path(command[-3]).write_bytes(case.encode() if changed else b"video")
        extra = b" 0.6" if case == "prepared" else b""
        return SimpleNamespace(returncode=0, stdout=b"100 1000 2 0 0.5 0.01" + extra)

    monkeypatch.setattr(matrix.subprocess, "run", export)
    monkeypatch.setattr(matrix, "verify", lambda *a: [b"yuv"] * 36)
    if changed:
        with pytest.raises(profile.Mismatch, match="different MP4 bytes"):
            profile.run(args)
        return
    profile.run(args)
    rows = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert calls == ["device", "prepared", "prepared", "device"]
    assert all(row["identical_mp4"] for row in rows)
    assert "prepared_writer_s" not in rows[0] and rows[1]["prepared_writer_s"] == 0.6
    args.frames = 37
    with pytest.raises(profile.Mismatch, match="36 pictures"):
        profile.run(args)


@pytest.mark.parametrize("fault", [None, "prefix", "repeat", "draw"])
def test_isolated_export_checks_only_matching_inputs(matrix, tmp_path, monkeypatch, capsys, fault):
    import profile_export as profile

    monkeypatch.setenv("SISU360_EXPORT", "test")
    clock = iter(range(12))
    monkeypatch.setattr(profile, "perf_counter", lambda: next(clock))
    opts = SimpleNamespace(frames=90, writer=False, isolate=True, repeat=2, bits=8,
                           work=tmp_path, host_load=False)
    calls = []

    def export(command, **kwargs):
        if command[1] == "--draw":
            calls.append("draw")
            return SimpleNamespace(returncode=0, stdout=b"89 0.9" if fault == "draw" else b"90 0.9")
        case = command[-1]
        different = fault == "repeat" and case in calls
        calls.append(case)
        Path(command[-3]).write_bytes(case.encode() + (b"!" if different else b""))
        return SimpleNamespace(returncode=0, stdout=b"100 1000 2 0 0.5 0.01"
                               + (b" 0.6" if case == "replay" else b""))

    def verify(args, env, movie):
        same = 29 if fault == "prefix" else 30
        return [b"yuv"] * same + [movie.read_bytes()] * (90 - same)

    monkeypatch.setattr(matrix.subprocess, "run", export)
    monkeypatch.setattr(matrix, "verify", verify)
    if fault:
        with pytest.raises(profile.Mismatch, match={"prefix": "prefix", "repeat": "MP4", "draw": "draw"}[fault]):
            profile.run(opts)
        return
    profile.run(opts)
    rows = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert calls == ["draw", "prefetch", "replay", "replay", "prefetch", "draw"]
    assert rows[0]["draw_s"] == .9 and "bytes" not in rows[0]
    assert rows[2]["replayed_pictures"] == 30 and rows[2]["prepared_writer_s"] == .6
    assert all("identical_mp4" not in row for row in rows)
    opts.frames = 30
    with pytest.raises(profile.Mismatch, match="more than 30"):
        profile.run(opts)


def test_persistent_verification_binds_all_media_bytes_settings_and_tools(matrix, tmp_path, monkeypatch):
    movie = tmp_path / "trial.mp4"
    binary = tmp_path / "ffmpeg"
    probe = tmp_path / "ffprobe"
    movie.write_bytes(b"first")
    binary.write_bytes(b"codec")
    probe.write_bytes(b"probe")
    env = {"FFMPEG": binary, "FFPROBE": probe}
    args = matrix.settings(2)
    root = tmp_path / "private"
    checked = []
    hashes = [b"a" * 64, b"b" * 64]

    def verify(*a):
        checked.append(1)
        return hashes

    def run():
        return matrix.verify_once(args, env, movie, {}, root)

    monkeypatch.setattr(matrix, "verify", verify)
    assert run() == run() == hashes and len(checked) == 1
    movie.rename(tmp_path / "old.mp4")
    movie.write_bytes(b"first")
    assert run() == hashes and len(checked) == 1
    movie.write_bytes(b"f1rst")
    assert run() == hashes and len(checked) == 2
    args.width = 1920
    assert run() == hashes and len(checked) == 3
    binary.write_bytes(b"codec updated")
    assert run() == hashes and len(checked) == 4
    probe.write_bytes(b"probe updated")
    assert run() == hashes and len(checked) == 5
    for manifest in root.glob("*/frames.json"):
        assert str(movie).encode() not in manifest.read_bytes()
        manifest.write_bytes(manifest.read_bytes().replace(b"a" * 64, b"0" * 64))
    with pytest.raises(matrix.Mismatch, match="cache"):
        run()
    assert len(checked) == 5


def test_failed_export_verification_does_not_create_cache(matrix, tmp_path, monkeypatch):
    movie = tmp_path / "trial.mp4"
    movie.write_bytes(b"uncertain")
    env = dict(FFMPEG=sys.executable, FFPROBE=sys.executable)
    root = tmp_path / "private"

    def failure(*a):
        raise matrix.Mismatch("failed probe")

    monkeypatch.setattr(matrix, "verify", failure)
    with pytest.raises(matrix.Mismatch, match="failed probe"):
        matrix.verify_once(matrix.settings(2), env, movie, {}, root)
    assert not root.exists()


def test_profile_sets_both_shutter_keys_without_changing_the_move(matrix, monkeypatch, capsys, tmp_path):
    import profile_export as profile

    opts = SimpleNamespace(frames=120, bits=8, repeat=1, warmup=10, shutter=0,
                           isolate=False, writer=False, route=["cuda"], host_load=False, work=tmp_path)
    monkeypatch.setattr(profile, "inputs", lambda _: ({}, "test.insv"))

    def stage(route, args, source, spec, warmup):
        assert [k.value for k in spec.virtual_shutter_angle_deg] == [0, 0]
        assert [k.value for k in spec.yaw_deg] == [68, 68 + 360 * 119 / 1350]
        return {}

    monkeypatch.setattr(profile, "stages", stage)
    profile.run(opts)
    assert json.loads(capsys.readouterr().out)["shutter"] == 0
    opts.shutter = float("nan")
    with pytest.raises(matrix.Mismatch, match="shutter"):
        profile.run(opts)
    opts.isolate = True
    opts.shutter = 0
    with pytest.raises(matrix.Mismatch, match="fixed shutter"):
        profile.run(opts)


@pytest.mark.parametrize("mode", ["allocate", "reuse", "pinned"])
@pytest.mark.parametrize("failure", [None, "broken", "short"])
def test_bgr16_pipe_buffer_lifetime(matrix, monkeypatch, tmp_path, failure, mode):
    import bench_reference_shot as pipe
    import numpy as np

    events = []
    arrays = []
    data = []

    def register(buffer):
        assert buffer.flags.owndata and buffer.flags.c_contiguous
        events.append(("register", id(buffer)))

    def unregister(buffer):
        events.append(("unregister", id(buffer)))

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(
        cuda=SimpleNamespace(registerPageLocked=register, unregisterPageLocked=unregister)))
    shape = 4, 6, 3

    class Shot:
        def render(self, i):
            assert mode == "allocate"
            return np.full(shape, 256 + i, np.uint16)

        def render_into(self, i, out):
            arrays.append(id(out))
            assert mode != "allocate" and out.dtype == np.uint16 and out.shape == shape
            if mode == "pinned":
                assert events == [("register", id(out))]
            out.fill(256 + i)

        def samples(self, i):
            return [i]

        def _decoder_counts(self):
            return {}

    class Stdin:
        def write(self, pixels):
            if failure and data:
                if failure == "short":
                    return len(pixels) - 1
                raise BrokenPipeError()
            data.append(bytes(pixels))
            return len(pixels)

        def close(self):
            pass

    command = SimpleNamespace(stdin=Stdin(), wait=lambda **kw: 0, poll=lambda: 0)
    monkeypatch.setattr(pipe.subprocess, "Popen", lambda *a, **k: nullcontext(command))
    monkeypatch.setattr(pipe.s, "open_shot", lambda *a, **k: Shot())
    args = SimpleNamespace(host_buffer=mode, stage_timing=False, backend="cuda", original=True,
                           prefetch=True, bgr_pipe=True, width=6, height=4, frames=3, rate=matrix.RATE)
    run = (args, dict(FFMPEG="ffmpeg"), "source", "", args, tmp_path/"clip.mp4")
    if failure:
        with pytest.raises(BrokenPipeError if failure == "broken" else pipe.Mismatch):
            pipe.encode_pipe(*run)
    else:
        assert pipe.encode_pipe(*run)["host_buffer"] == mode
    assert data == [np.full(shape, 256 + i, "<u2").tobytes() for i in range(1 if failure else 3)]
    assert len(set(arrays)) == (0 if mode == "allocate" else 1)
    assert events == ([("register", arrays[0]), ("unregister", arrays[0])] if mode == "pinned" else [])


def test_pipe_buffer_rejects_unsupported_controls(matrix, tmp_path):
    import bench_reference_shot as pipe
    args = SimpleNamespace(host_buffer="pinned", stage_timing=False, backend="cpu")
    with pytest.raises(matrix.Mismatch, match="CUDA"):
        pipe.encode_pipe(args, {}, "", "", args, tmp_path/"x")
    args.host_buffer, args.stage_timing = "reuse", True
    with pytest.raises(matrix.Mismatch, match="stage timing"):
        pipe.encode_pipe(args, {}, "", "", args, tmp_path/"x")


@pytest.mark.parametrize("case", ["cpu", "upload", "pipe"])
def test_pipe_prefetch_and_reuse_are_explicit(matrix, monkeypatch, case):
    args = matrix.settings(120)
    args.pipe_prefetch, args.host_buffer = True, "reuse"

    def run(selected, *a, **kw):
        assert selected.prefetch and selected.host_buffer == "reuse"
        assert selected.backend == ("cpu" if case == "cpu" else "cuda")
        assert kw["software_decode"] == (case == "upload")
        return {"render_encode_s": 1}

    monkeypatch.setattr(matrix, "encode_pipe", run)
    assert matrix.sisu(case, args, {}, None, None, None) == dict(seconds=1, prefetch=True)


@pytest.mark.parametrize("angle", [None, 0, 37.5, 360])
def test_rgb48_shutter_reaches_both_camera_paths(matrix, monkeypatch, capsys, angle):
    import check_export_rgb as check

    expected = 180 if angle is None else angle
    opts = SimpleNamespace(frames=36, shutter=angle, route=["cuda"], reference="fork",
                           trace_diagnostic=None,
                           hash_mode="overlap", host_load=False)

    def control(opts, args, env, source, payload):
        assert [p["value"] for p in payload["virtual_shutter_angle_deg"]] == [expected] * 2
        return ["a" * 64] * args.frames, False

    def open_shot(source, spec, **kwargs):
        assert [k.value for k in spec.virtual_shutter_angle_deg] == [expected] * 2
        assert [k.value for k in spec.yaw_deg] == [68, 68 + 360 * 35 / 1350]
        return object()

    monkeypatch.setattr(check, "control", control)
    monkeypatch.setattr(check.s, "open_shot", open_shot)
    monkeypatch.setattr(check, "compare_frames", lambda *a: dict(different_rgb48_frames=0))
    check.compare(opts)
    assert json.loads(capsys.readouterr().out)["shutter"] == expected
    for invalid in [float("nan"), -1, 361]:
        opts.shutter = invalid
        with pytest.raises(matrix.Mismatch, match="shutter"):
            check.compare(opts)


def test_equivalent_shutters_share_a_reference_key(matrix, tmp_path):
    from shot_cache import cache_path

    env, source = matrix.inputs(matrix.settings(36))

    def key(angle):
        args = matrix.settings(36, shutter=angle)
        _, payload = matrix.shot_settings(args, source, matrix.RATE, 16)
        return cache_path(tmp_path, payload, source, sys.executable, env["FFMPEG"],
                          ["raw-rgb48-v1", "fork"])

    assert key(None) == key(180) == key(180.0)
    assert key(0) == key(0.0) == key(-0.0)
    assert len({key(None), key(0), key(179.999), key(180.001)}) == 4
