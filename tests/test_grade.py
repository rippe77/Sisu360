"""Synthetic I-Log metadata and color paths. These are not camera qualifications."""

import hashlib
import os

import numpy as np
import pytest
import sisu360 as s

from fixtures_camera import append_camera
from fixtures_h264 import fixture_encoder
from test_time import encode


def tagged_lenses(path, color):
    lens = [1, 48, 48, 64, 64, 0, 0, 90] + [0] * 8 + [256, 128, 0]
    return append_camera(path, {22: color, 54: "_".join(map(str, [2] + lens * 2)), 80: 1}, side=128)


def chart(tmp_path, color, *, codec="ffv1", transfer="bt709"):
    path = encode(tmp_path / "test", "chart.mkv", "-f", "lavfi", "-i",
                  "testsrc2=s=256x128:r=24:d=0.25",
                  "-vf", f"setparams=colorspace=bt709:range=tv:color_trc={transfer}:color_primaries=bt709",
                  "-c:v", codec, "-threads", "1")
    return tagged_lenses(path, color)


def test_grade_is_explicit_and_preserves_input_tags(tmp_path):
    path = chart(tmp_path, "I_Log")
    view = s.View(37, 19, yaw=90, pitch=3, roll=5, fov=50, bits=16, interpolation="reframe")
    with s.open(path, seam="reframe", lens="bare") as raw:
        assert raw.info.output_color == "I-Log"
        assert not raw.info.ilog_to_rec709
        assert raw.info.output_primaries == raw.info.output_transfer == ""
        before = raw.next()
    with s.open(path, seam="reframe", lens="bare", color_grade="rec709") as graded:
        assert graded.info.color == "I_Log"
        assert graded.info.transfer == "bt709"
        assert graded.info.output_color == "Rec.709"
        assert graded.info.ilog_to_rec709
        assert graded.info.output_transfer == graded.info.output_primaries == "bt709"
        after = graded.next()
    # The grade belongs to the retained frame. The seam sees the same YUV codes.
    np.testing.assert_array_equal(before._seam(), after._seam())
    assert np.any(before.render(view) != after.render(view))
    with pytest.raises(ValueError, match="reframe interpolation"):
        after.render(s.View(37, 19))
    with pytest.raises(ValueError, match="reference seam"):
        s.open(path, lens="bare", color_grade="rec709")
    with pytest.raises(ValueError, match="unknown color grade"):
        s.inspect(path, lens="bare", color_grade="unsupported")
    with s.VideoCapture(path, lens="bare", seam="reframe", view=view, color_grade="rec709") as cap:
        ok, actual = cap.read()
        assert ok
        np.testing.assert_array_equal(actual, after.render(view))


def test_rec709_input_is_not_graded_again(tmp_path):
    path = chart(tmp_path, "standard")
    view = s.View(37, 19, yaw=90, fov=50, bits=16, interpolation="reframe")
    with s.open(path, seam="reframe", lens="bare") as raw:
        expected = raw.next().render(view)
    with s.open(path, lens="bare", seam="reframe", color_grade="rec709") as src:
        assert not src.info.ilog_to_rec709 and src.info.output_color == "Rec.709"
        np.testing.assert_array_equal(src.next().render(view), expected)


@pytest.mark.parametrize("color,transfer,reported", [
    ("log", "bt709", "X3 LOG"), ("standard", "arib-std-b67", "HLG")])
def test_other_curves_are_not_relabelled(tmp_path, color, transfer, reported):
    path = chart(tmp_path, color, transfer=transfer)
    with s.open(path, seam="reframe", lens="bare") as src:
        assert src.info.output_color == reported
        assert src.info.output_transfer != "bt709"
    with pytest.raises(ValueError, match="conversion is unavailable"):
        s.open(path, seam="reframe", lens="bare", color_grade="rec709")


@pytest.mark.parametrize("codes,normalized", [
    ((512, 512, 512), (512, 512, 512)),
    ((512, 360, 688), (493, 368, 689)),
    ((700, 750, 250), (715, 638, 257)),
])
def test_10bit_normalization_precedes_grade(tmp_path, codes, normalized):
    source = tmp_path / "levels.yuv"
    source.write_bytes(b"".join(np.full(n, value, dtype="<u2").tobytes()
                                 for n, value in zip([256*128, 128*64, 128*64], codes, strict=True)))
    path = encode(source, "levels.mkv", "-f", "rawvideo", "-pixel_format", "yuv420p10le",
                  "-video_size", "256x128", "-i", source,
                  "-vf", "setparams=colorspace=bt2020nc:range=tv:color_trc=bt709:color_primaries=bt2020",
                  "-c:v", "ffv1", "-threads", "1")
    tagged_lenses(path, "I_Log")
    y, u, v = normalized
    codes = np.vstack((np.full((128, 256), y), np.tile([u, v], (64, 128))))
    digest = hashlib.sha256((codes << 6).astype("<u2")).digest()
    for grade in ("none", "rec709"):
        with s.open(path, lens="bare", seam="reframe", color_grade=grade) as src:
            assert src.info.matrix == "bt2020nc" and src.info.source_bits == 10
            assert src.info.primaries == "bt2020" and src.info.transfer == "bt709"
            assert src.next()._matches_source(digest)


@pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")
def test_cuda_retains_graded_frames_after_close(tmp_path):
    path = chart(tmp_path, "I_Log", codec=fixture_encoder())
    options = dict(lens="bare", seam="reframe", color_grade="rec709")
    with s.open(path, **options) as cpu:
        host = cpu.next()
    with s.open(path, backend="cuda", **options) as cuda:
        device = cuda.next()
        assert cuda.downloads == 0
    for bits in (8, 16):
        for yaw in (0, 90, 180):
            view = s.View(101, 63, yaw=yaw, pitch=3, fov=87, bits=bits, interpolation="reframe")
            np.testing.assert_array_equal(device.render(view), host.render(view))


def test_bt709_transfer_alone_cannot_replace_bt2020_primaries(tmp_path):
    path = encode(tmp_path / "test", "wide.mkv", "-f", "lavfi", "-i",
                  "testsrc2=s=256x128:r=24:d=0.25",
                  "-vf", "setparams=colorspace=bt709:range=tv:color_trc=bt709:color_primaries=bt2020",
                  "-c:v", "ffv1", "-threads", "1")
    tagged_lenses(path, "standard")
    with s.open(path, seam="reframe", lens="bare") as raw:
        assert raw.info.primaries == "bt2020"
        assert raw.info.output_color == "unknown" and not raw.info.output_primaries
    with pytest.raises(ValueError, match="cannot establish Rec.709"):
        s.open(path, seam="reframe", lens="bare", color_grade="rec709")
