"""Use synthetic shots to exercise checksum hits and full diagnostic recovery."""

import errno
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("dtype", ["<u2", "u1"])
def test_full_trace_pixel_errors(monkeypatch, dtype):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from compare_shot import Mismatch, pixel_errors

    expected = np.arange(30, dtype=dtype).reshape(2, 5, 3)
    actual = np.zeros((2, 8, 3), dtype=dtype)[:, :5]
    actual[:] = expected
    assert pixel_errors(actual, expected) == (0, 0)
    actual[-1, -1, -1] ^= 1
    assert pixel_errors(actual, expected) == (1, 1)
    maximum = np.iinfo(dtype).max
    actual[0, 0, :2] = maximum
    assert pixel_errors(actual, expected) == (2, maximum)
    assert pixel_errors(expected, actual) == (2, maximum)
    with pytest.raises(Mismatch, match="size or depth"):
        pixel_errors(actual[:1], expected)
    with pytest.raises(Mismatch, match="size or depth"):
        pixel_errors(actual.astype("u4"), expected)


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import compare_shot as compare
    import shot_cache

    recording = tmp_path / "private.insv"
    recording.write_bytes(b"fixture")
    cache = tmp_path / "cache"
    monkeypatch.setenv("SISU360_ORIGINAL", str(recording))
    monkeypatch.setenv("FFMPEG", sys.executable)
    state = SimpleNamespace(commands=0, traces=0, changed=None, opens=0)

    def image(index):
        return np.full((16, 32, 3), [257 * index, 129, 128], dtype="<u2")

    class Shot:
        frame_count = 2

        def __init__(self, path, spec, **options):
            self.bits = spec.bits
            state.grade = options["color_grade"]
            self.info = SimpleNamespace(ilog_to_rec709=getattr(state, "convert", False),
                                        output_color="Rec.709")
            state.opens += 1

        def samples(self, index):
            return [SimpleNamespace(source_frame=index)]

        def render(self, index):
            frame = image(index)
            if self.bits == 8:
                frame = ((frame.astype("u4") + 128) // 257).astype("u1")
            if (index, self.bits) == state.changed:
                frame[0, 0, 1] ^= 1
            return frame

    def diagnostic(cmd, **kwargs):
        state.commands += 1
        state.large = kwargs["env"].get("REFRAME360_RAW_LARGE")
        Path(cmd[cmd.index("-o") + 1]).touch()
        folder = Path(kwargs["env"]["REFRAME360_RAW_DIR"])
        state.volume = folder.parent.parent
        (folder / "trace").write_bytes(b"synthetic")
        if state.large == "1" and not getattr(state, "old_binary", False):
            (folder / "frame-1.rgb48le").touch()
        return SimpleNamespace(returncode=0, stdout=b"")

    def trace(args, folder, wide, byte, *, reference=None):
        state.traces += 1
        assert (folder / "trace").read_bytes() == b"synthetic"
        if reference is not None:
            for i in range(2):
                doc = {"source_frame": i, "views": [{}]}
                narrow = ((image(i).astype("u4") + 128) // 257).astype("u1")
                reference.append(shot_cache.reference_row([(i, doc, None)], image(i), narrow))
        return dict(differing_rgb48=int(state.changed == (0, 16)),
                    differing_bgr8=int(state.changed == (1, 8)))

    monkeypatch.setattr(compare.s, "open_shot", Shot)
    monkeypatch.setattr(compare.s, "inspect", lambda *a, **k:
                        SimpleNamespace(den=24, num=1, motion_step_pts=1))
    monkeypatch.setattr(compare.subprocess, "run", diagnostic)
    monkeypatch.setattr(compare, "compare_images", trace)
    monkeypatch.setattr(compare, "check_export", lambda *a, **k: getattr(state, "color", "Rec.709"))
    monkeypatch.setattr(compare, "probe_output", lambda *a, **k: None)
    args = SimpleNamespace(diagnostic=sys.executable, frames=2, width=32, height=16, freeze=0,
                           layout="insta", proxy=False, rate=None, advance=1, yaw=0, end_yaw=1,
                           pitch=0, end_pitch=0, fov=90, end_fov=90, ease="linear", start=0,
                           shutter=180, end_shutter=180, stabilization="world", backend="cpu",
                           projection="rectilinear", replay=True, reference_cache=cache,
                           keep_trace=False, check_export=False)
    return SimpleNamespace(run=lambda: compare.compare(args), args=args, state=state,
                           recording=recording, cache=cache, error=compare.Mismatch)


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("changed", [(0, 16), (1, 8)])
def test_cache_hit_and_single_bit_failure(case, keep, changed):
    case.args.keep_trace = keep
    assert case.run()["trace_stored"] == keep
    manifest, = case.cache.glob("*/frames.json")
    baseline = manifest.read_bytes()
    assert b"private" not in baseline and len(json.loads(baseline)) == 2
    case.args.backend = "cuda"
    hit = case.run()
    assert hit["reference"] == "checksums" and hit["replayed"] == 2
    assert case.state.commands == case.state.traces == 1
    case.state.changed = changed
    failed = case.run()
    assert failed["failed_checksum_frame"] == changed[0]
    assert failed["reference"] == ("stored-trace" if keep else "regenerated")
    assert case.state.commands == (1 if keep else 2)
    assert case.state.traces == 2 and case.state.opens == 8
    assert manifest.read_bytes() == baseline


def test_cache_identity_and_low_space(case, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=100))
    case.args.keep_trace = True
    assert not case.run()["trace_stored"]
    case.args.end_yaw = 30
    assert case.run()["reference"] == "created"
    case.recording.write_bytes(b"new recording")
    assert case.run()["reference"] == "created"
    assert case.state.commands == 3
    case.args.check_export = True
    with pytest.raises(case.error, match="fresh reference"):
        case.run()


def test_failed_baseline_and_incomplete_manifest(case):
    case.state.changed = (0, 16)
    assert case.run()["differing_rgb48"] == 1 and not case.cache.exists()
    case.state.changed = None
    case.run()
    manifest, = case.cache.glob("*/frames.json")
    manifest.write_text("[]", encoding="ascii")
    with pytest.raises(case.error, match="cache length"):
        case.run()


def test_large_trace_is_explicit_and_checks_the_destination(case, monkeypatch):
    case.args.width = case.args.height = 7680
    with pytest.raises(case.error, match="diagnostic budget"):
        case.run()
    case.args.large_trace = True
    required = 7680**2 * 6 * 2 + 1024**3
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=required - 1))
    with pytest.raises(case.error, match="free space"):
        case.run()
    assert case.state.commands == 0
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=required))
    case.state.old_binary = True
    with pytest.raises(case.error, match="large trace"):
        case.run()
    assert not list(case.cache.glob("*/frames.json"))
    case.state.old_binary = False
    assert case.run()["reference"] == "created"
    assert case.state.volume == case.cache and case.state.large == "1"
    case.args.frames = 19
    with pytest.raises(case.error, match="diagnostic budget"):
        case.run()


def test_small_trace_ignores_inherited_large_setting(case, monkeypatch):
    monkeypatch.setenv("REFRAME360_RAW_LARGE", "1")
    assert case.run()["reference"] == "created"
    assert case.state.large != "1"


def test_trace_on_same_volume_needs_no_second_copy(case, monkeypatch):
    case.args.keep_trace = True
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=1024**3))
    monkeypatch.setattr(shutil, "copytree", lambda *a, **k: pytest.fail("unexpected copy"))
    assert case.run()["trace_stored"]
    assert case.run()["reference"] == "checksums"


def test_cross_volume_disk_full_preserves_only_checksums(case, monkeypatch):
    case.args.keep_trace = True
    rename = Path.rename

    def cross_volume(path, dest):
        if path.name == "trace":
            raise OSError(errno.EXDEV, "different device")
        return rename(path, dest)

    def incomplete_copy(src, dest):
        dest.mkdir()
        (dest / "partial").touch()
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(Path, "rename", cross_volume)
    monkeypatch.setattr(shutil, "copytree", incomplete_copy)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * 1024**3))
    assert not case.run()["trace_stored"]
    entry, = case.cache.iterdir()
    assert list(entry.iterdir()) == [entry / "frames.json"]
    assert case.run()["reference"] == "checksums"
    case.state.changed = (1, 8)
    assert case.run()["reference"] == "regenerated"


@pytest.mark.parametrize("recorded,convert", [("Rec.709", False), ("I-Log", True)])
def test_comparison_forwards_and_checks_grade(case, recorded, convert):
    case.args.color_grade = "rec709"
    case.state.color = recorded
    case.state.convert = not convert
    with pytest.raises(case.error, match="grade disagree"):
        case.run()
    case.state.convert = convert
    case.run()
    assert case.state.grade == "rec709"
    assert case.run()["reference"] == "checksums"
    case.args.color_grade = "none"
    case.run()
    assert case.state.grade == "none"
    assert case.state.commands == 3
