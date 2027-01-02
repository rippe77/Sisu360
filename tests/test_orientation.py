"""Synthetic sensor records and opt-in X4 integration through the installed wheel."""

import hashlib
import os
import shutil
import struct
import subprocess

import numpy as np
import pytest
import sisu360 as s

from fixtures_camera import append_camera, fields, metadata, varint
from fixtures_h264 import software_encoder
from sphere import sphere
from test_time import encode

HOLDS = ("camera", "world", "camera_heading", "fpv")


def test_requires_motion_data(tmp_path):
    p = tmp_path / "sphere.y4m"
    sphere(p)
    for action in (s.inspect, s.open):
        with pytest.raises(ValueError, match="motion"):
            action(p, layout="equirect", motion=True)
        with pytest.raises(ValueError, match="unknown orientation"):
            action(p, layout="equirect", orientation="unknown")
        with pytest.raises(ValueError, match="requires motion"):
            action(p, layout="equirect", orientation="reframe")
    with s.open(p, layout="equirect") as source:
        assert source.info.orientation == "native"
        frame = source.next()
        with pytest.raises(ValueError, match="size"):
            frame._poses(s.View(0, 1))
        with pytest.raises(ValueError, match="motion"):
            frame._poses(s.View(31, 17, stabilization="world"))
        with pytest.raises(ValueError, match="X4"):
            frame._sensor_times()


def native_video(tmp_path_factory, rate, timescale):
    if not shutil.which("ffmpeg"):
        pytest.skip("Synthetic native test requires FFmpeg")
    encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"])
    if b"libx265" in encoders:
        codec = ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params",
                 "pools=2:bframes=0:log-level=error"]
    elif b"libkvazaar" in encoders:
        codec = ["-c:v", "libkvazaar", "-kvazaar-params", "preset=ultrafast,threads=2,gop=0"]
    else:
        pytest.skip("Synthetic native test requires libx265 or libkvazaar")
    root = tmp_path_factory.mktemp("motion")
    track = encode(root / "test", "one.mp4", "-f", "lavfi", "-i",
                   f"color=gray:size=3840x3840:rate={rate}", "-frames:v", 3, *codec)
    return encode(track, "both.mp4", "-i", track, "-map", "0:v", "-map", "0:v",
                  "-c", "copy", "-video_track_timescale", timescale).read_bytes()


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    return native_video(tmp_path_factory, "30000/1001", 30000)


@pytest.fixture(scope="module")
def video24(tmp_path_factory):
    return native_video(tmp_path_factory, "24", 24000)


def trailer(change, *, fps24=False, covered=False, order=1):
    def fixed(k, v):
        return varint(k * 8 + 1) + struct.pack("<d", v)

    start = 1_000_000
    header = metadata({24: start + 100_000, 62: int(change != "encoded"),
                       65: fields({1: 32, 2: 2000}), 80: order, 104: 4 if covered else 3}, side=3840)
    header += fixed(25, 16.)
    if change != "delay":
        header += fixed(28, 2.)
    imu = b"".join(struct.pack("<Q6H", start + i * 1000, 31744, 32768, 32768, 34816, 32768, 32768)
                   for i in range(310))

    period = 125000 if fps24 else 100100  # One third of this many microseconds per frame.

    def shutter(side):
        return b"".join(struct.pack("<Qd", start + 100_000 + period*n//3 + side*100,
                                    .01 + .002*side + .004*(n % 2)) for n in range(-2, 3))

    parts = [(3, imu), (1, header), (4, shutter(0)), (12, shutter(1))]
    if change == "one_table":
        parts.pop()
    if change == "missing":
        parts.pop(2)
    if change == "missing_imu":
        parts.pop(0)
    if change == "duplicate":
        parts.append((4, shutter(0)))
    body = b""
    directory = b""
    for kind, blob in parts:
        size, offset = len(blob), len(body)
        if kind == 12:
            if change == "overlap":
                offset = len(imu)
            if change == "shared":
                offset -= size
            if change == "beyond":
                offset = 0xffffffff
            if change == "partial":
                size -= 1
            if change == "underflow":
                size -= 16
        directory += struct.pack("<BxII", kind, size, offset)
        body += blob
    footer = bytearray(78)
    struct.pack_into("<I", footer, 2, len(directory))
    struct.pack_into("<I", footer, 38, len(body) + len(directory) + len(footer))
    footer[46:] = b"8db42d694ccc418790edff439fe026bf"
    return body + directory + footer


def check_holds(path, proxy=""):
    views = [s.View(96, 54, yaw=179, stabilization=k) for k in HOLDS]
    checked = s.inspect(path, proxy=proxy, backend="cuda", lens="bare", motion=True)
    assert checked.imu and not checked.backend and "world" not in checked.capabilities
    with s.open(path, proxy=proxy, lens="bare", motion=True) as source:
        assert source.info.imu and source.decoded == 0
        ticks = round(source.info.den / source.info.num / source.info.fps)
        assert source.info.motion_step_pts == checked.motion_step_pts == ticks
        assert source.info.motion_frames == checked.motion_frames > 0
        assert checked.motion_frames * ticks * checked.num / checked.den == pytest.approx(checked.duration)
        frame = source.seek_pts(source.info.start_pts + ticks)
        assert frame.pts == source.info.start_pts + ticks
        count = source.decoded
        assert frame._sensor_times()["source_frame"] == 1
        images = frame.render_views(views)
        assert count == source.decoded and len(images) == 4
        warnings = source.info.warnings
    for image, held in zip(images, frame.render_views(views)):
        np.testing.assert_array_equal(image, held)
    return warnings


@pytest.mark.parametrize("change", ["ok", "one_table", "overlap", "shared", "beyond",
                                    "partial", "underflow", "missing", "missing_imu", "duplicate", "delay", "encoded"])
def test_motion_records(tmp_path, video, change):
    path = tmp_path / "artificial.mp4"
    path.write_bytes(video + trailer(change))
    with s.open(path, lens="bare") as source:
        assert not source.info.imu
    if change in ("ok", "one_table"):
        warnings = check_holds(path)
        assert any("common shutter" in w for w in warnings) == (change == "one_table")
    else:
        for action in (s.inspect, s.open):
            with pytest.raises(ValueError):
                action(path, lens="bare", motion=True)


def test_selected_x4_stills_reuse_exact_forward_progress(tmp_path, video):
    path = tmp_path / "selected.mp4"
    path.write_bytes(video + trailer("ok"))
    with s.open(path, lens="bare", motion=True, seam="reframe", seam_history="selected") as source:
        start, step = source.info.start_pts, source.info.motion_step_pts
        assert source.seek_pts(start).pts == start
        seeks, decoded = source.seeks, source.decoded
        assert source.seek_pts(start + 2 * step).pts == start + 2 * step
        assert source.seeks == seeks and source.decoded == decoded + 4
        assert source.seam_updates == 2
        assert source.seek_pts(start + step // 2).pts == start
        assert source.seeks == seeks + 2 and source.seam_updates == 3


@pytest.mark.parametrize("change", ["ok", "one_table"])
def test_reference_rows(tmp_path, video, change):
    path = tmp_path / "synthetic.mp4"
    path.write_bytes(video + trailer(change))
    for action in (s.inspect, s.open):
        with pytest.raises(ValueError, match="explicit"):
            action(path, motion=True, orientation="reframe")
    options = dict(lens="bare", motion=True, orientation="reframe", seam="reframe")
    info = s.inspect(path, **options)
    assert info.orientation == "reframe" and info.motion_frames == 3
    view = s.View(65, 37, yaw=12, stabilization="world", interpolation="reframe")
    with s.open(path, **options) as src:
        assert src.info.orientation == "reframe"
        for i in (0, 2, 1):
            held = src.seek_pts(i * info.motion_step_pts)
            before = src.decoded, src.seam_updates
            pose = held._poses(view)
            assert pose.shape == (2, 17, 3, 3)
            # Constant 125 deg/s yaw. Odd frames have 4 ms more exposure,
            # and the second sensor's midpoint leads by 900 microseconds.
            times = (i * 100100 // 3) * 1e-6 - (i % 2)*.002 + np.arange(-8, 9)*.001
            rear = times if change == "one_table" else times - .0009
            clock = held._sensor_times()
            assert clock["source_frame"] == i and clock["readout_s"] == .016
            # The first front midpoint is 100 + 2 - 0.5 - 10/2 ms from the first IMU sample.
            np.testing.assert_allclose(clock["sensor_s"], [.0965 + times[8], .0965 + rear[8]],
                                       atol=1e-14, rtol=0)
            duration = .010 + (i % 2)*.004
            second = duration if change == "one_table" else duration + .002
            np.testing.assert_allclose(clock["exposure_s"], [duration, second], atol=1e-14, rtol=0)
            expected = 12 - 125*np.stack([times, rear])
            angle = np.degrees(np.arctan2(pose[..., 0, 2], pose[..., 2, 2]))
            np.testing.assert_allclose(angle, expected, rtol=0, atol=1e-5)
            np.testing.assert_allclose(np.linalg.det(pose), 1, atol=2e-14, rtol=0)
            np.testing.assert_array_equal(held._poses(s.View(1, 1))[1, 12], np.eye(3))
            render = held.render(view)
            assert (src.decoded, src.seam_updates) == before
    pose.fill(0)
    assert held._sensor_times() == clock
    clock["sensor_s"][0] = 0
    assert held._sensor_times()["sensor_s"][0] > 0
    assert held._poses(view)[0, 0, 1, 1] == pytest.approx(1)
    np.testing.assert_array_equal(render, held.render(view))


def test_reversed_order_does_not_grant_native_capabilities(tmp_path, video):
    path = tmp_path / "reversed.mp4"
    path.write_bytes(video + trailer("ok", order=2))
    info = s.inspect(path, lens="bare")
    assert not info.capabilities and info.warnings
    with pytest.raises(ValueError, match="motion"):
        s.open(path, lens="bare", motion=True)


@pytest.mark.parametrize("covered", [False, True])
def test_experimental_24(tmp_path, video24, covered):
    path = tmp_path / "synthetic.mp4"
    path.write_bytes(video24 + trailer("one_table", fps24=True, covered=covered))
    info = s.inspect(path)
    assert (info.num, info.den, info.fps) == (1, 24000, 24)
    assert info.lens == ("covered" if covered else "bare")
    assert not info.capabilities and not info.imu
    with pytest.raises(ValueError, match="motion"):
        s.open(path, motion=True)
    warnings = check_holds(path)
    assert any("24 fps" in w for w in warnings)
    assert any("common shutter" in w for w in warnings)
    path.write_bytes(video24 + trailer("ok"))
    with pytest.raises(ValueError, match="cadence"):
        s.open(path, lens="bare", motion=True)


def test_reject_23976(tmp_path, tmp_path_factory):
    path = tmp_path / "unsupported.mp4"
    video = native_video(tmp_path_factory, "24000/1001", 24000)
    path.write_bytes(video + trailer("ok", fps24=True))
    with pytest.raises(ValueError, match="motion"):
        s.open(path, lens="bare", motion=True)


def test_experimental_24_proxy(tmp_path, video24):
    encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"])
    if b"libx264" in encoders:
        codec = ["-c:v", "libx264", "-preset", "ultrafast"]
    elif b"libopenh264" in encoders:
        codec = ["-c:v", "libopenh264"]
    else:
        pytest.skip("Synthetic native proxy test requires libx264 or libopenh264")
    path = tmp_path / "synthetic.mp4"
    path.write_bytes(video24 + trailer("ok", fps24=True))
    for frames in (3, 4):
        proxy = encode(path, f"packed{frames}.mp4", "-f", "lavfi", "-i",
                       "color=gray:size=1664x832:rate=24", "-frames:v", frames, *codec,
                       "-video_track_timescale", 24000)
        append_camera(proxy, {24: 1_100_000, 80: None}, side=3840)
        if frames == 3:
            assert any("24 fps" in w for w in check_holds(path, proxy))
            options = dict(lens="bare", motion=True, orientation="reframe")
            with s.open(path, **options) as original, s.open(path, proxy=proxy, **options) as lrv:
                for i in (1, 2, 0):
                    a, b = original.seek_pts(i*1000), lrv.seek_pts(i*1000)
                    assert a.pts == b.pts == i*1000
                    assert a._sensor_times() == b._sensor_times()
                    assert b._sensor_times()["source_frame"] == i
                    for hold in HOLDS:
                        view = s.View(31, 17, yaw=-23, pitch=5, roll=-19, stabilization=hold)
                        np.testing.assert_array_equal(a._poses(view), b._poses(view))
        else:
            with pytest.raises(ValueError, match="proxy timeline mismatch"):
                s.open(path, proxy=proxy, lens="bare", motion=True)


@pytest.mark.parametrize("divisor", [1, 2])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA"))])
def test_untagged_x4_reference_decoder(tmp_path, video24, divisor, backend):
    original = tmp_path / "x4.mp4"
    original.write_bytes(video24 + trailer("ok", fps24=True))
    proxy = encode(original, "proxy.mp4", "-f", "lavfi", "-i", "testsrc2=s=1664x832:r=24",
                   "-frames:v", 3, "-c:v", software_encoder(), "-g", 1, "-pix_fmt", "yuv420p",
                   "-video_track_timescale", 24000)
    append_camera(proxy, {24: 1_100_000, 80: None}, side=3840)
    filters = ["scale=832:416:flags=area"] if divisor == 2 else []
    filters += ["scale=out_range=tv:out_color_matrix=bt709", "format=p010le"]
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", proxy, "-filter_threads", "1", "-vf", ",".join(filters),
        "-f", "rawvideo", "-threads", "1", "pipe:1",
    ])
    size = 1664 * 832 * 3 // (divisor * divisor)
    assert len(raw) == 3 * size
    with s.open(original, proxy=proxy, backend=backend, lens="bare", motion=True,
                orientation="reframe", seam="reframe", seam_history="selected",
                reframe_divisor=divisor) as source:
        assert source.info.matrix == "unknown" and source.info.range == "unknown"
        for index in (2, 0, 1):
            frame = source.seek_pts(index * 1000)
            assert frame.pts == index * 1000
            expected = hashlib.sha256(raw[index * size:(index + 1) * size]).digest()
            assert frame._matches_source(expected)
        assert source.downloads == (3 if backend == "cuda" else 0)


def test_local_motion():
    a, b = os.getenv("SISU360_ORIGINAL"), os.getenv("SISU360_PROXY")
    if not a or not b:
        pytest.skip("local confirmed X4 pair unavailable")
    check_holds(a)
    check_holds(a, b)
