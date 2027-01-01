"""Cross-model checks through the installed API. No commercial camera fixtures required."""
import os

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
