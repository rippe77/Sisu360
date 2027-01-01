"""Synthetic reference shots with sampled source clocks and camera holds."""

import hashlib
import os

import numpy as np
import pytest
import sisu360 as s

from test_max import moving_chart, strip, strips  # noqa: F401


def key(frame, value):
    return s.ShotKey(frame, value, "linear")


def spec(start=0, shutter=0):
    value = s.ShotSpec()
    value.width, value.height, value.duration_frames = 64, 32, 3
    value.source_time_s = [key(i, (start + i) / 25) for i in (0, 3)]
    value.virtual_shutter_angle_deg = [key(0, shutter)]
    value.yaw_deg = [key(0, 10), key(2, 145)]
    value.stabilization = "camera_heading"
    return value


def digest():
    value = hashlib.sha256()
    area = 1344 * 4096
    planes = [np.frombuffer(strip(k), np.uint8) for k in range(2)]
    for data in planes:
        value.update(data[:area].astype("<u2") << 8)
    for data in planes:
        uv = data[area:].reshape(2, -1).T
        value.update(np.ascontiguousarray(uv, dtype="<u2") << 8)
    return value.digest()


@pytest.mark.parametrize("backend", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")),
])
def test_fractional_start_and_random_access(tmp_path, strips, backend):
    path = moving_chart(tmp_path, strips, "")
    request = spec(1.5)
    shot = s.open_shot(path, request, backend=backend)
    with s.open(path, motion=True, orientation="reframe", backend=backend) as source:
        for i in (2, 0, 1, 0):
            sample, = shot.samples(i)
            assert sample.source_frame == 2 + i
            pts = source.info.start_pts + sample.source_frame * source.info.motion_step_pts
            expected = source.seek_pts(pts).render(sample.view)
            actual, trace = shot._verify(i, [digest()])
            assert trace[0]["pts"] == pts
            np.testing.assert_array_equal(actual, expected)
            target = np.empty_like(expected)
            shot.render_into(i, target)
            np.testing.assert_array_equal(target, expected)
        assert not np.array_equal(shot.render(0), shot.render(2))
    for index in (-1, 3):
        with pytest.raises(ValueError, match="output index"):
            shot.render(index)
    with pytest.raises(ValueError, match="digest"):
        shot._verify(0, [bytes(32)])
    np.testing.assert_array_equal(shot.render(0), actual)


@pytest.mark.parametrize("backend", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")),
])
def test_shot_combines_selected_source_groups(tmp_path, strips, backend):
    path = moving_chart(tmp_path, strips, "tail")
    request = spec(1, 360)
    request.source_time_s = [key(0, .04), key(2, .28)]
    request.stabilization = "world"
    shot = s.open_shot(path, request, backend=backend)
    ids = [sample.source_frame for sample in shot.samples(1)]
    groups = list(dict.fromkeys(ids))
    assert len(groups) > 1 and ids == sorted(ids)
    assert 2 <= len(ids) <= 64
    pixels, trace = shot._verify(1, [digest()] * len(groups))
    assert [part["pts"] // 3600 for part in trace] == groups
    assert pixels.shape == (32, 64, 3) and pixels.dtype == np.uint16
    assert (shot.render(2) != pixels).any()
    np.testing.assert_array_equal(shot.render(1), pixels)
    request.heading_smoothing_s = 2.
    request.stabilization = "camera_heading"
    with pytest.raises(ValueError, match="1.2 seconds"):
        s.open_shot(path, request)
