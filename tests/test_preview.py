"""Offline selection and shared-view contracts. These fixtures do not qualify a camera."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import sisu360 as s

from fixtures_camera import append_camera
from sphere import sphere
from test_time import encode, inspect_frames


@pytest.fixture
def preview(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import preview
    return preview


@pytest.fixture
def chart(tmp_path):
    path = tmp_path / "cardinals.y4m"
    sphere(path)
    return path


def test_shared_instant(preview):
    calls = []

    def seek(pts):
        calls.append(pts)
        return SimpleNamespace(render_views=lambda views: views)

    source = SimpleNamespace(seek_pts=seek)
    module = SimpleNamespace(View=lambda **kw: kw)
    images = preview.views_at(source, module, 123, [{"yaw": 0}, {"yaw": 90}], (640, 360),
                              "stereographic", "world")
    assert calls == [123] and [v["yaw"] for v in images] == [0, 90]
    assert all(v["width"] == 640 and v["height"] == 360 and v["projection"] == "stereographic"
               and v["stabilization"] == "world" for v in images)


@pytest.mark.parametrize("projection", ["rectilinear", "stereographic", "panini", "fisheye"])
def test_scout(preview, chart, projection):
    angles = [dict(yaw=yaw, pitch=-5, roll=0, fov=110) for yaw in (0, 90, 180, -90)]
    with s.open(chart, layout="equirect") as source:
        images = preview.views_at(source, s, 0, angles, (31, 17), projection, "camera")
        assert source.decoded == 1
        assert source.next().pts == 1
    assert len(images) == 4
    for image, level in zip(images, (45, 90, 135, 180), strict=True):
        assert image.shape == (17, 31, 3) and image.dtype == np.uint8
        assert image[8, 15, 0] == pytest.approx((level-16)*255/219, abs=1)


def test_positive_roll_from_a_y_up_stitched_camera(preview, chart):
    key = dict(t=0, ease="linear", yaw=0, pitch=0, roll=90, fov=140)
    pose = preview.from_y_up(key)
    assert pose == dict(yaw=0, pitch=0, roll=-90, fov=140) and key["roll"] == 90
    with s.open(chart, layout="equirect") as source:
        image = source.next().render(s.View(61, 61, **pose))
    # In a Y-up basis, positive 90 degrees maps the top ray to the left sector.
    assert image[0, 30, 0] == pytest.approx((180-16)*255/219, abs=1)
    assert image[-1, 30, 0] == pytest.approx((90-16)*255/219, abs=1)


def test_one_seek_for_30_b_frames(preview, chart):
    path = encode(chart, "reordered.mp4", "-stream_loop", 5, "-i", chart,
                  "-vf", "setpts=PTS+11", "-bf", 2, "-g", 60, "-c:v", "mpeg4",
                  "-sc_threshold", 1000000000, "-video_track_timescale", 25)
    frames = inspect_frames(path)["frames"]
    assert any(frame["pict_type"] == "B" for frame in frames)
    times = [frame["pts"] for frame in frames]
    assert times == list(range(11, 41))
    requests = [t for t in times for _ in range(2)]
    with s.open(path, layout="equirect") as source:
        count = 0
        for i, frame in enumerate(preview.frames_at(source, requests)):
            assert frame.pts == requests[i]
            assert source.decoded == i//2 + 1
            if i % 2:
                assert prior is frame
            prior = frame
            frame.render(s.View(13, 7, yaw=i, fov=100, projection="stereographic"))
            count += 1
        assert count == 60 and source.decoded == 30
        assert source.next() is None


def test_cuts_skips_and_reverse(preview):
    seeks, advances = [], []
    ticks = iter(())

    def decode():
        t = next(ticks, None)
        if t is not None:
            advances.append(t)
            return SimpleNamespace(pts=t)

    def seek(t):
        nonlocal ticks
        seeks.append(t)
        ticks = iter(range(t, 1000))
        return decode()

    source = SimpleNamespace(seek_pts=seek, next=decode)
    for segment in ([11, 11, 13, 12, 12], [950, 951]):
        assert [f.pts for f in preview.frames_at(source, segment)] == segment
    assert seeks == [11, 12, 950] and advances == [11, 12, 13, 12, 950, 951]


def test_vfr_and_explicit_holds(preview, chart):
    path = encode(chart, "variable.mp4", "-r", 5, "-i", chart,
                  "-vf", "settb=1/25,setpts='11+3*eq(N,1)+7*eq(N,2)+8*eq(N,3)'",
                  "-fps_mode", "passthrough", "-enc_time_base", "1:25", "-frames:v", 4,
                  "-video_track_timescale", 25, "-bf", 0, "-c:v", "mpeg4", "-bsf:v", "setts=duration=5")
    requested = [11, 11, 11, 14, 14, 18, 19, 19]
    with s.open(path, layout="equirect") as source:
        assert [f.pts for f in preview.frames_at(source, requested)] == requested
        assert source.decoded == 4
        for invalid in ([10], [11, 12], [18, 19, 24], [15]):
            with pytest.raises(ValueError):
                list(preview.frames_at(source, invalid))


def test_dual_tracks_and_packed_proxy(preview, chart):
    original = encode(chart, "main.mp4", "-i", chart, "-map", "0:v", "-map", "0:v",
                      "-filter:v:0", "crop=180:180:0:0", "-filter:v:1", "crop=180:180:180:0",
                      "-c:v", "mpeg4", "-bf", 0, "-video_track_timescale", 25)
    proxy = encode(chart, "small.mp4", "-i", chart, "-c:v", "mpeg4", "-bf", 0,
                   "-video_track_timescale", 25)
    # Give the synthetic sensors overlap at both cardinal seams.
    lens = [1, 67.5, 67.5, 90, 90, 0, 0, 90] + [0] * 8 + [360, 180, 0]
    calibration = "_".join(map(str, [2] + lens * 2))
    for path in (original, proxy):
        append_camera(path, {54: calibration})
    requested = [0, 0, 1, 2, 2, 3, 4]
    for companion, tracks in (("", 2), (proxy, 1)):
        with s.open(original, proxy=companion, lens="bare") as source:
            assert source.info.tracks == tracks
            for i, frame in enumerate(preview.frames_at(source, requested)):
                assert frame.pts == requested[i]
                images = frame.render_views([s.View(13, 7, yaw=yaw) for yaw in (0, 90, 180, -90)])
                assert len(images) == 4
                assert source.decoded == (frame.pts + 1) * tracks


@pytest.mark.parametrize("bad", [True, 1.5, None, "1", -(2**63), 2**63])
def test_bad_timestamps(preview, chart, bad):
    with s.open(chart, layout="equirect") as source:
        with pytest.raises(ValueError):
            next(preview.frames_at(source, [bad]))
        with pytest.raises(ValueError):
            preview.views_at(source, s, bad, [{"yaw": 0}], (13, 7), "stereographic", "camera")
        assert source.decoded == 0


def test_rejection(preview, chart):
    with s.open(chart, layout="equirect") as source:
        for tick, angles, size, hold in (
            (5, [{"yaw": 0}], (13, 7), "camera"),
            (0, [], (13, 7), "camera"),
            (0, [{"yaw": 0}], (0, 4), "camera"),
            (0, [{"yaw": 0}], (13, 7), "world"),
            (0, [{"yaw": float("nan")}], (13, 7), "camera"),
        ):
            with pytest.raises(ValueError):
                preview.views_at(source, s, tick, angles, size, "stereographic", hold)


def test_non_increasing_decoder(preview):
    frame = SimpleNamespace(pts=0)
    source = SimpleNamespace(seek_pts=lambda t: frame, next=lambda: frame)
    with pytest.raises(ValueError):
        list(preview.frames_at(source, [0, 1]))
