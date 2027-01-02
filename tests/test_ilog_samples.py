"""Sample layout, timing and negative controls for the optional fork comparison."""

import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import check_ilog_samples

    return check_ilog_samples


@pytest.mark.parametrize("bits", [8, 10])
def test_raw_planes_keep_uv_order_and_last_pair(check, bits):
    raw = np.arange(24, dtype="<u2" if bits == 10 else "u1")
    shift = 16 - bits
    expected = np.array([[0, 16, 20], [3, 17, 21], [12, 18, 22], [15, 19, 23]], dtype="<u2") << shift
    assert check.samples(raw, 4, 4, bits, False, 2) == expected.tobytes()
    packed = np.concatenate((raw[:16], np.stack((raw[16:20], raw[20:]), axis=1).flatten()))
    p010 = packed.astype("<u2") << shift
    assert check.samples(p010, 4, 4, bits, True, 2) == expected.tobytes()
    device = p010 if bits == 10 else packed
    assert check.samples(device, 4, 4, bits, False, 2, nvdec=True) == expected.tobytes()
    p010[0] |= 1
    with pytest.raises(check.Mismatch, match="alignment"):
        check.samples(p010, 4, 4, bits, True, 2)
    with pytest.raises(check.Mismatch, match="incomplete"):
        check.samples(p010[:-1], 4, 4, bits, True, 2)


def test_selects_both_tracks_and_all_three_instants(check, tmp_path):
    ffmpeg = shutil.which(os.environ.get("FFMPEG", "ffmpeg"))
    if not ffmpeg:
        pytest.skip("optional FFmpeg CLI required")
    movie = tmp_path / "synthetic.mkv"
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x128:r=24:d=0.2",
                    "-f", "lavfi", "-i", "color=black:s=128x128:r=24:d=0.2", "-map", "0:v", "-map", "1:v",
                    "-frames:v", "5", "-pix_fmt", "yuv420p10le", "-threads", "1", "-c:v", "ffv1",
                    "-colorspace", "bt709", "-color_range", "tv", movie], check=True)
    metadata = SimpleNamespace(width=128, height=128, source_bits=10, range="tv")
    track = dict(nb_frames="5", pix_fmt="yuv420p10le")
    front, back = [check.extract(ffmpeg, movie, metadata, track, i, False) for i in range(2)]
    assert front == check.extract(ffmpeg, movie, metadata, track, 0, True)
    assert back == check.extract(ffmpeg, movie, metadata, track, 1, True)
    assert front != back
    size = 128 * 128 * 6
    assert len(front) == len(back) == 3 * size
    assert len({front[i:i + size] for i in range(0, len(front), size)}) == 3
    assert back[:size] == back[size:2 * size] == back[2 * size:]


def test_requires_native_log_mode(check, monkeypatch):
    info = SimpleNamespace(model="Insta360 X6", proxy=False, color="standard", tracks=2)
    monkeypatch.setattr(check.s, "inspect", lambda *a, **k: info)
    with pytest.raises(check.Mismatch, match="I-Log original"):
        check.recording("control.insv")


@pytest.mark.parametrize("changed", [False, True])
def test_binary_comparison_never_reuses_output(check, monkeypatch, tmp_path, changed):
    (tmp_path / "samples.p010").write_bytes(bytes(60))
    calls = []

    def diagnostic(args, cwd, **kwargs):
        calls.append(args)
        if args == ["fork"]:
            (cwd / "graded.f32").write_bytes(bytes(120))
        elif args[1] == "cpu" or not changed:
            return SimpleNamespace(returncode=0, stdout=f"{args[1]} 10 exact".encode())
        else:
            return SimpleNamespace(returncode=1, stdout=b"")

    monkeypatch.setattr(check.subprocess, "run", diagnostic)
    args = (tmp_path, "fork", "probe", ("cpu", "cuda"), "pc")
    if changed:
        with pytest.raises(check.Mismatch, match="cuda"):
            check.verify(*args)
    else:
        assert check.verify(*args) == 10
    assert calls == [["fork"], ["probe", "cpu", "pc"], ["probe", "cuda", "pc"]]
    with pytest.raises(check.Mismatch, match="stale"):
        check.verify(*args)


def test_cross_platform_control_checks_both_inputs_and_the_output(check, monkeypatch, tmp_path):
    saved = tmp_path / "verified"
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    data = {"input.p010": bytes(60), "samples.p010": bytes([64]) * 60, "graded.f32": bytes(120)}
    calls = []

    def diagnostic(args, cwd, **kwargs):
        calls.append(args[0])
        if args == ["fork"]:
            (cwd / "graded.f32").write_bytes(data["graded.f32"])
        else:
            assert (cwd / "graded.f32").read_bytes() == data["graded.f32"]
            return SimpleNamespace(returncode=0, stdout=b"cpu 10 exact")

    monkeypatch.setattr(check.subprocess, "run", diagnostic)
    for name in ("input.p010", "samples.p010"):
        (fresh / name).write_bytes(data[name])
    assert check.verify(fresh, "fork", "probe", ("cpu",), "pc", write_control=saved) == 10
    assert {file.name: file.read_bytes() for file in saved.iterdir()} == data
    with pytest.raises(check.Mismatch, match="new private"):
        check.compare(tmp_path, False, write_control=saved)
    for changed in ("input.p010", "samples.p010", "graded.f32", None):
        work = tmp_path / str(changed)
        work.mkdir()
        for name in ("input.p010", "samples.p010"):
            (work / name).write_bytes(data[name])
        if changed:
            (saved / changed).write_bytes(data[changed][:-1])
            with pytest.raises(check.Mismatch, match="cached"):
                check.verify(work, None, "probe", ("cpu",), "pc", read_control=saved)
            (saved / changed).write_bytes(data[changed])
        else:
            assert check.verify(work, None, "probe", ("cpu",), "pc", read_control=saved) == 10
    assert calls == ["fork", "probe", "probe"]


@pytest.mark.parametrize("bits", [8, 10])
def test_every_plane_code_is_checked(check, bits):
    from check_insta_planes import digest

    dtype = "u1" if bits == 8 else "<u2"
    source = np.arange(24, dtype=dtype)
    packed = np.concatenate((source[:16], np.stack((source[16:20], source[20:]), axis=1).flatten()))
    p010 = packed.astype("<u2") << (16 - bits)
    device = p010 if bits == 10 else packed
    control = digest(source, 4, 4, bits, False)
    assert control == digest(device, 4, 4, bits, False, nvdec=True)
    assert control == digest(p010, 4, 4, bits, True)
    for index in range(len(p010)):
        changed = source.copy()
        changed[index] ^= 1
        assert digest(changed, 4, 4, bits, False) != control
        changed = p010.copy()
        changed[index] ^= 64
        assert digest(changed, 4, 4, bits, True) != control
    for bad in (1, 16, 23):
        changed = p010.copy()
        changed[bad] |= 1
        with pytest.raises(check.Mismatch, match="alignment"):
            digest(changed, 4, 4, bits, True)
    mapping = np.tile(np.arange(1024, dtype="<u2"), (2, 1))
    mapping[1] += 1
    p010[16:] += 64
    assert digest(source, 4, 4, bits, False, mapping=mapping) == digest(p010, 4, 4, bits, True)
    with pytest.raises(check.Mismatch, match="plane size"):
        digest(source[:-1], 4, 4, bits, False)


def test_validate_range_table(check, monkeypatch):
    from check_insta_planes import tables

    for result in (b"0 " * 2047, b"0 " * 2047 + b"1024", b"-1 " * 2048):
        monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: result)
        with pytest.raises(check.Mismatch, match="normalization table"):
            tables("probe", "tv")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: b"0 " * 1024 + b"1 " * 1024)
    table = tables("probe", "tv")
    assert table.shape == (2, 1024) and not table[0].any() and table[1].all()
