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


def test_export_comparisons_and_verification_cache(matrix, tmp_path, monkeypatch, capsys):
    calls = []
    checked = []

    def run(case, args, env, original, spec, movie):
        assert args.start == 30 and args.frames == 1350 and args.shutter == 180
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
    matrix.benchmark(SimpleNamespace(frames=1350, case=None, repeat=2, host_load=False, work=tmp_path))
    assert calls == list(matrix.CASES) + list(reversed(matrix.CASES))
    assert checked == [b"x264", b"nvenc", b"opencv"]
    rows = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert all(row["different_yuv_frames"] == 0 and row["fps"] == 30 for row in rows)
    assert {row["case"]: row["compared_with"] for row in rows} == {
        "upstream": "upstream", "cpu": "upstream", "upload": "upstream", "fork": "fork",
        "pipe": "fork", "roundtrip": "roundtrip", "device": "roundtrip", "prefetch": "roundtrip"}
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
