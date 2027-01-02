"""Cross-model checks through the installed API. No commercial camera fixtures required."""
import os
import wave

import numpy as np
import pytest
import sisu360 as s

from fixtures_camera import append_camera, fields, metadata, trailer
from sphere import sphere
from test_time import encode


@pytest.fixture
def native_video(tmp_path):
    path = tmp_path / "sphere.y4m"
    sphere(path)
    return encode(path, "native.mp4", "-i", path, "-map", "0:v", "-map", "0:v",
                  "-filter:v:0", "crop=180:180:0:0", "-filter:v:1", "crop=180:180:180:0",
                  "-c:v", "mpeg4", "-bf", 0)


def test_second_model():
    first = os.getenv("SISU360_ORIGINAL")
    other = os.getenv("SISU360_SECOND")
    if not first or not other:
        pytest.skip("local originals unavailable")
    assert s.inspect(first, lens="bare").model == "Insta360 X4"
    info = s.inspect(other)
    assert info.model and info.model != "Insta360 X4"
    if info.model == "Insta360 X3":
        assert not info.capabilities
        with pytest.raises(ValueError, match="inspection-only"):
            s.open(other)
        return
    assert info.model == "GoPro MAX"  # No other physical profile confirmed yet.
    with s.open(other) as c:
        f = c.seek_pts(info.start_pts)
        assert f.pts == info.start_pts
        assert f.render(s.View(160, 90)).shape == (90, 160, 3)


@pytest.mark.parametrize("operation", [s.inspect, s.open])
def test_three_lenses_are_rejected_before_rendering(native_video, operation):
    # The reader holds up to two independently decoded pictures.
    video = encode(native_video, "extra.mp4", "-i", native_video, "-map", "0:v",
                   "-map", "0:v:0", "-c", "copy")
    append_camera(video)
    with pytest.raises(ValueError, match="unknown native lens layout"):
        operation(video, lens="bare")


@pytest.mark.parametrize("operation", [s.inspect, s.open])
def test_audio_only_cannot_supply_a_picture(tmp_path, operation):
    audio = tmp_path / "audio.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(4800 * 4))
    with pytest.raises(ValueError, match="missing video track"):
        operation(audio)


def test_track_order(native_video):
    video = native_video.read_bytes()
    views = [s.View(1, 1, yaw=yaw) for yaw in (0, 180)]
    pairs = []
    for order in (1, 2):
        native_video.write_bytes(video + trailer(metadata({80: order})))
        if order == 2:
            with pytest.raises(ValueError, match="unverified.*profile"):
                s.open(native_video)
        with s.open(native_video, lens="bare") as c:
            pairs.append(c.next().render_views(views))
    np.testing.assert_array_equal(pairs[0], pairs[1][::-1])
    assert not np.array_equal(*pairs[0])
    native_video.write_bytes(video + trailer(metadata({80: 2**64 - 1})))
    with pytest.raises(ValueError, match="order"):
        s.inspect(native_video)


@pytest.mark.parametrize("model", ["Insta360 X4 Air", "Insta360 X5", "Insta360 X6"])
def test_other_modern_models_need_their_own_evidence(native_video, model):
    video = native_video.read_bytes()
    append_camera(native_video, {2: model})
    info = s.inspect(native_video)
    assert info.model == model and not info.capabilities and info.warnings
    with pytest.raises(ValueError, match="unverified.*profile"):
        s.open(native_video, lens="bare")
    with pytest.raises(ValueError, match="motion"):
        s.open(native_video, lens="bare", motion=True)
    native_video.write_bytes(video + trailer(metadata({2: model, 54: None})))
    with pytest.raises(ValueError, match="calibration"):
        s.open(native_video)


def test_ambiguous_identity(native_video):
    video = native_video.read_bytes()
    for change in ({2: "Insta360 X6"}, {24: 1}, {80: 1}, {54: "invalid"}, {104: 1},
                   {26: fields({1: 1})}):
        native_video.write_bytes(video + trailer(fields(change) + metadata()))
        with pytest.raises(ValueError, match="ambiguous"):
            s.inspect(native_video)


def test_physical_cover_override(native_video):
    append_camera(native_video, {104: 1})
    auto = s.inspect(native_video)
    bare = s.inspect(native_video, lens="bare")
    assert auto.lens == "covered" and bare.lens == "bare"
    assert auto.calibration_id != bare.calibration_id
    assert any("override" in warning for warning in bare.warnings)
    with s.open(native_video, lens="bare") as src:
        assert src.info.lens == "bare" and src.next() is not None
    for profile in ("auto", "guard", "nd"):
        assert not s.inspect(native_video, lens=profile).capabilities
        with pytest.raises(ValueError, match="unverified.*profile"):
            s.open(native_video, lens=profile)


@pytest.mark.parametrize("profile", ["guard", "nd"])
def test_accessory_cannot_enable_rendering(native_video, profile):
    append_camera(native_video)
    info = s.inspect(native_video, lens=profile)
    assert info.lens == "covered" and not info.capabilities
    assert any("override" in warning for warning in info.warnings)
    with pytest.raises(ValueError, match="unverified.*profile"):
        s.open(native_video, lens=profile)


@pytest.mark.parametrize("flags", [{68: 999}, {104: 999}, {68: None}, {104: None}, {68: 0, 104: 0}])
def test_unknown_accessory_is_not_bare(native_video, flags):
    append_camera(native_video, flags)
    info = s.inspect(native_video)
    assert info.lens == "unknown" and not info.capabilities
    with pytest.raises(ValueError, match="unverified.*profile"):
        s.open(native_video)
    with s.open(native_video, lens="bare") as src:
        assert src.info.lens == "bare"
        assert any("override" in warning for warning in src.info.warnings)

def test_explicit_stream_probe_preserves_camera_identity(native_video):
    append_camera(native_video, {2: "Insta360 X5", 22: "I_Log"})
    quick = s.inspect(native_video)
    full = s.inspect(native_video, probe_streams=True)
    assert full.stream_probes == full.tracks == 2
    assert (full.model, full.color, full.calibration_id, full.duration) == (
        quick.model, quick.color, quick.calibration_id, quick.duration)
    assert full.source_bits == 8 and full.output_color == "I-Log"
    assert not full.capabilities and not full.imu and not full.ilog_to_rec709
    with pytest.raises(ValueError, match="unverified"):
        s.open(native_video)


def test_x5_standard_probe():
    source = os.environ.get("SISU360_X5_STANDARD_25")
    if not source:
        pytest.skip("optional X5 standard-color 25 fps sample")
    quick = s.inspect(source)
    full = s.inspect(source, probe_streams=True)
    assert quick.model == full.model == "Insta360 X5"
    assert full.stream_probes == full.tracks == 2
    assert (full.width, full.height, full.fps) == (3840, 3840, 25)
    assert full.color == "standard" and full.calibration == "factory27"
    assert full.source_bits == 8 and full.range == "pc"
    assert full.transfer == full.primaries == full.matrix == "bt709"
    assert full.output_color == "Rec.709" and not full.ilog_to_rec709
    assert not full.capabilities and not full.imu
    with pytest.raises(ValueError, match="unverified"):
        s.open(source)


@pytest.mark.parametrize("variable, mode, description, rate", [
    ("SISU360_X6_ILOG_FIRST", "I_Log", "I-Log", 30000 / 1001),
    ("SISU360_X6_ILOG_SECOND", "I_Log", "I-Log", 30000 / 1001),
    ("SISU360_X6_STANDARD", "standard", "Rec.709", 30000 / 1001),
    ("SISU360_X6_ILOG_FAST", "I_Log", "I-Log", 50),
])
def test_x6_color_inspection(variable, mode, description, rate):
    source = os.environ.get(variable)
    if not source:
        pytest.skip("optional X6 original")
    info = s.inspect(source, probe_streams=True)
    assert info.model == "Insta360 X6" and not info.proxy
    assert info.stream_probes == info.tracks == 2
    assert (info.width, info.height) == (3840, 3840) and info.fps == pytest.approx(rate)
    assert info.color == mode and info.output_color == description and not info.ilog_to_rec709
    assert info.calibration == "factory27" and info.lens == "unknown"
    assert info.source_bits == 10 and info.range == "tv"
    assert info.transfer == info.primaries == info.matrix == "bt709"
    assert not info.capabilities and not info.imu
    with pytest.raises(ValueError, match="unverified"):
        s.open(source)
