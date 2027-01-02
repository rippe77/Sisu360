"""Synthetic reference shots with sampled source clocks and camera holds."""

import hashlib
import os

import numpy as np
import pytest
import sisu360 as s

from test_max import moving_chart, strip, strips  # noqa: F401
from test_time import inspect_frames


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


@pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")
@pytest.mark.parametrize("size", [(320, 180), (4096, 2752)])
@pytest.mark.parametrize("shutter", [0, 180])
def test_shot_reuses_only_bounded_cuda_scratch(tmp_path, strips, size, shutter):
    path = moving_chart(tmp_path, strips, "tail")
    request = spec(1, shutter)
    request.stabilization = "world"
    request.width, request.height = size
    request.yaw_deg = [key(0, 0), key(2, 4000 / size[0])]
    shot = s.open_shot(path, request, backend="cuda", prefetch=True)
    views = shot.samples(1)
    assert (len(views) > 1) == bool(shutter)
    assert len({sample.source_frame for sample in views}) == 1
    control, first = shot._render_timed(1)
    assert first["cuda_exposure_allocations"] == 1
    assert (first["cuda_descriptor_bytes"] > 0) == bool(shutter)
    if not shutter:
        assert first["cuda_descriptors_s"] == 0
    # MAX uses no lens grid. All samples reference one frame, so no accumulator is needed.
    assert first["cuda_workspace_peak_bytes"] == control.nbytes + first["cuda_descriptor_bytes"]
    retained = control.nbytes < 64 << 20
    for _ in range(2):
        pixels, again = shot._render_timed(1)
        assert again["cuda_exposure_allocations"] == int(not retained)
        assert again["cuda_workspace_peak_bytes"] == first["cuda_workspace_peak_bytes"]
        np.testing.assert_array_equal(pixels, control)


def test_software_upload_requires_cuda(tmp_path):
    with pytest.raises(ValueError, match="software_decode requires CUDA"):
        s.open_shot(tmp_path / "unused", spec(), software_decode=True)


@pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1", reason="optional CUDA")
def test_software_upload_preserves_two_tracks_and_history(tmp_path, strips):
    path = moving_chart(tmp_path, strips, "")
    request = spec(1.5)
    control = s.open_shot(path, request)
    shot = s.open_shot(path, request, backend="cuda", software_decode=True)
    assert shot.info.backend == "cuda"
    first, timing = shot._render_timed(0)
    assert timing["upload_s"] > 0
    np.testing.assert_array_equal(first, control.render(0))
    repeated, timing = shot._render_timed(0)
    assert timing["upload_s"] == 0
    np.testing.assert_array_equal(repeated, first)
    for i in (1, 2, 0):
        np.testing.assert_array_equal(shot.render(i), control.render(i))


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
    timed, stats = shot._render_timed(1)
    np.testing.assert_array_equal(timed, pixels)
    if backend == "cuda":
        assert stats["cuda_views"] == len(ids)
        assert stats["cuda_kernel_s"] > 0
        assert stats["cuda_descriptor_bytes"] > 0
        assert stats["cuda_descriptors_s"] >= 0
        assert stats["cuda_output_bytes"] == pixels.nbytes
        assert stats["cuda_workspace_peak_bytes"] >= pixels.nbytes + pixels.size * 4
        assert stats["cuda_exposure_allocations"] == 0
        assert stats["cuda_optics_bytes"] == stats["cuda_status_bytes"] == 0
    else:
        assert all(value == 0 for name, value in stats.items() if name.startswith("cuda_"))
    request.heading_smoothing_s = 2.
    request.stabilization = "camera_heading"
    with pytest.raises(ValueError, match="1.2 seconds"):
        s.open_shot(path, request)


@pytest.mark.parametrize("backend", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")),
])
def test_short_forward_retime_decodes_one_gop_once(tmp_path, strips, backend):
    path = moving_chart(tmp_path, strips, "tail", inter_frames=True)
    frames = inspect_frames(path)["frames"]
    assert [frame["pict_type"] for frame in frames].count("I") == 2  # one per lens
    request = spec(1)
    request.source_time_s = [key(0, 1 / 25), key(2, 5 / 25)]
    shot = s.open_shot(path, request, backend=backend)
    selections = [shot.samples(i)[0].source_frame for i in range(3)]
    assert selections == [1, 3, 5]
    with s.open(path, motion=True, orientation="reframe", backend=backend) as source:
        for i, index in enumerate(selections):
            sample, = shot.samples(i)
            actual, timing = shot._render_timed(i)
            assert timing["decode_s"] > 0
            if backend == "cuda":
                assert timing["cuda_views"] == 1
                assert timing["cuda_kernel_s"] > 0
                assert timing["cuda_output_bytes"] == actual.nbytes
            else:
                assert timing["cuda_views"] == timing["cuda_output_bytes"] == 0
            assert shot._decoder_counts() == {
                "seeks": 2, "decoded": 2 * (index + 1), "seam_updates": 0,
            }
            repeated, timing = shot._render_timed(i)
            np.testing.assert_array_equal(repeated, actual)
            assert all(timing[stage] == 0 for stage in (
                "decode_s", "reduction_s", "seam_gather_s", "seam_solve_s",
            ))
            assert timing["exposure_s"] >= 0
            assert shot._decoder_counts()["decoded"] == 2 * (index + 1)
            pts = source.info.start_pts + index * source.info.motion_step_pts
            np.testing.assert_array_equal(actual, source.seek_pts(pts).render(sample.view))
            assert source.seeks == 2 and source.decoded == 2 * (index + 1)
        stride = source.info.motion_step_pts
        back = source.seek_pts(source.info.start_pts + 2 * stride - 1)
        assert back.pts == source.info.start_pts + stride
        assert source.seeks == 4 and source.next().pts == back.pts + stride
    np.testing.assert_array_equal(shot.render(0), s.open_shot(path, request, backend=backend).render(0))
    assert shot._decoder_counts()["seeks"] == 4


@pytest.mark.parametrize("backend", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")),
])
def test_prefetch_stops_at_cut_and_recovers_from_seeks(tmp_path, strips, backend):
    path = moving_chart(tmp_path, strips, "tail", inter_frames=True)
    request = spec()
    control = s.open_shot(path, request, backend=backend)
    expected = [control.render(i) for i in range(3)]
    del control
    shot = s.open_shot(path, request, backend=backend, prefetch=True)
    np.testing.assert_array_equal(shot.render(0), expected[0])
    assert shot._decoder_counts()["decoded"] == 4  # Two pairs including lookahead.
    np.testing.assert_array_equal(shot.render(0), expected[0])
    assert shot._decoder_counts()["decoded"] == 4
    for i in (1, 2):
        np.testing.assert_array_equal(shot.render(i), expected[i])
        assert shot._decoder_counts()["decoded"] == 6
    for i in (0, 2, 1, 0, 1, 2):
        np.testing.assert_array_equal(shot.render(i), expected[i])
    cut = s.open_shot(path, request, backend=backend, prefetch=True, end_frame=1)
    np.testing.assert_array_equal(cut.render(0), expected[0])
    assert cut._decoder_counts()["decoded"] == 2
    del cut, shot
    # Stop between requests, leaving an unused picture in the future.
    # A new edit must start with independent decoder state.
    for stop in (1, 2, 1, 3):
        edit = s.open_shot(path, request, backend=backend, prefetch=True)
        for i in range(stop):
            np.testing.assert_array_equal(edit.render(i), expected[i])
        assert edit._decoder_counts()["decoded"] == 2 * min(stop + 1, 3)
        del edit


def test_max_shot_rejects_manual_lens_profile(tmp_path, strips):
    path = moving_chart(tmp_path, strips, "")
    assert s.open_shot(path, spec()).frame_count == 3
    for lens in ("bare", "guard", "nd"):
        with pytest.raises(ValueError, match="GoPro MAX requires the auto lens profile"):
            s.open_shot(path, spec(), lens=lens)


@pytest.mark.parametrize("backend", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")),
])
def test_preview_window_uses_full_shot_timeline(tmp_path, strips, backend):
    path = moving_chart(tmp_path, strips, "tail")
    request = spec(1.5, 180)
    request.width, request.height = 1920, 1002
    window = s.open_shot(path, request, backend=backend, preview=True, start_frame=1, end_frame=2)
    assert window.frame_count == 1

    request.width, request.height = 960, 500
    full = s.open_shot(path, request, backend=backend)
    assert full.frame_count == 3
    inside = window.samples(0)
    expected = full.samples(1)
    assert len(inside) == len(expected) > 1
    assert min(sample.view.yaw for sample in inside) < max(sample.view.yaw for sample in inside)
    for a, b in zip(inside, expected):
        assert a.source_frame == b.source_frame
        assert a.view.yaw == b.view.yaw
        assert (a.view.width, a.view.height) == (960, 500)
    pixels = window.render(0)
    assert pixels.shape == (500, 960, 3)
    np.testing.assert_array_equal(pixels, full.render(1))
    with pytest.raises(ValueError, match="output index"):
        window.render(1)

    for start, end in [(-1, None), (1, 1), (2, 1), (0, 0), (0, 4), (3, None)]:
        with pytest.raises(ValueError, match="shot output range"):
            s.open_shot(path, request, start_frame=start, end_frame=end)
