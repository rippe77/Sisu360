"""Manual synthetic test with the separate consumer checkout and native-shaped fixture."""
from fractions import Fraction

import numpy as np
import pytest
import sisu360 as s

from check_consumer_inspection import original_and_proxy
from fixtures_camera import append_camera
from preview import frames_at, from_y_up, views_at
from sisucutai import camera, equirect, inventory
from sisucutai.core import Catalog, Config
from sphere import sphere
from test_time import encode


def config(tmp_path, monkeypatch):
    file = tmp_path / "test.toml"
    file.write_text("data_root = 'data'\nnative_inspector = 'sisu360'\n[vision]\nbackend = 'mock'\n",
                    encoding="utf-8")
    cfg = Config(file)
    cfg.tools["reframe360"] = None
    monkeypatch.setattr(cfg, "native_tool", lambda *args: pytest.fail("unexpected legacy tool"))
    return cfg


def shot(kind, start=0, duration=400, ease="smooth"):
    return dict(kind=kind, source_in_ms=start, source_out_ms=start+duration, ease=ease, keyframes=[
        dict(offset_ms=0, yaw=179, pitch=-5, roll=-3, fov=110),
        dict(offset_ms=duration, yaw=-179, pitch=5, roll=3, fov=80),
    ])


def check_pose(keys, instant, smooth):
    pose = equirect.aim(keys, instant)
    f = (instant-keys[0]["t"]) / (keys[-1]["t"]-keys[0]["t"])
    if smooth:
        f = 3*f*f - 2*f**3
    assert pose["yaw"] == pytest.approx((359 + 2*f) % 360 - 180)
    assert pose["pitch"] == pytest.approx(-5 + 10*f)
    assert pose["roll"] == pytest.approx(-3 + 6*f)
    assert pose["fov"] == pytest.approx(110 - 30*f)
    return pose


def test_native_shot_and_scout(tmp_path, monkeypatch):
    cfg = config(tmp_path, monkeypatch)
    original, proxy = original_and_proxy(tmp_path)
    append_camera(proxy, side=3840)
    cat = Catalog(cfg)
    try:
        manifest = inventory.scan(cat, "p", roots=[original.parent])
        asset, = manifest["assets"].values()
        assert asset["camera_model"] == "Insta360 X4" and asset["mapping"]["verified"]
        stamps = camera.presentation(cat, asset)
        assert camera.probe_frames(cfg, asset, *asset["range"]) == stamps
    finally:
        cat.db.close()
    assert [t for _, t in stamps] == [3003*i for i in range(12)]
    keys = camera.recording_times(shot("x4"))
    size = 64, 36
    for companion, tracks in ((proxy, 1), ("", 2)):
        spec = camera.shot_spec(asset, keys, size, not companion, lens_profile="bare", reference_frame="camera")
        assert spec["duration_frames"] == len(stamps) and spec["projection"] == "stereographic"
        assert all(k["ease"] == "linear" for k in spec["source_time_s"])
        rate = Fraction(asset["nominal_rate"])
        assert rate == Fraction(30000, 1001)
        with s.open(original, proxy=companion, lens="bare", backend="cpu") as source:
            assert source.info.tracks == tracks and source.info.proxy == bool(companion)
            assert source.info.capabilities == ["camera"]
            images = views_at(source, s, stamps[0][1], camera.VIEWS.values(), size)
            assert len(images) == 4 and source.decoded == tracks
            before = source.decoded
            count = 0
            for i, frame in enumerate(frames_at(source, (t for _, t in stamps))):
                assert frame.pts == i*3003 and frame.time_base == (1, 90000)
                assert frame.seconds == pytest.approx(i/float(rate))
                pose = check_pose(keys, keys[0]["t"] + i/float(rate), True)
                views = [s.View(*size, **pose, projection=p) for p in camera.FOV_LIMITS]
                images = frame.render_views(views)
                assert all(image.shape == (36, 64, 3) for image in images)
                assert source.decoded == before + (i+1)*tracks
                count += 1
            assert count == len(stamps)
            assert source.next() is None


def test_stitched_window_and_moving_frames(tmp_path, monkeypatch):
    cfg = config(tmp_path, monkeypatch)
    chart = tmp_path / "chart.y4m"
    sphere(chart)
    path = encode(chart, "reordered.mp4", "-stream_loop", 5, "-i", chart,
                  "-vf", "setpts=PTS+11", "-bf", 2, "-g", 60, "-c:v", "mpeg4",
                  "-sc_threshold", 1000000000, "-video_track_timescale", 25)
    asset = inventory.inspect(cfg, path)
    asset.update(kind="equirect", sha256=inventory.file_hash(path))
    keys = camera.recording_times(shot("equirect", start=40, duration=200, ease="linear"))
    frames, first, stop = equirect.frame_window(cfg, asset, keys)
    stamps = [pts for _, pts in frames[first:stop]]
    assert stamps == [12, 13, 14, 15, 16]
    rate = Fraction(asset["nominal_rate"])
    with s.open(path, layout="equirect") as source:
        for i, frame in enumerate(frames_at(source, stamps)):
            assert equirect.output_index(asset, stamps[0], frame.pts) == i
            pose = from_y_up(check_pose(keys, keys[0]["t"] + i/float(rate), False))
            image = frame.render(s.View(64, 36, **pose, projection=camera.DEFAULT_PROJECTION))
            if i == 2:
                held = image.copy(), pose
        image, pose = held
        still, = views_at(source, s, stamps[2], [pose], (64, 36))
        np.testing.assert_array_equal(still, image)


def test_stitched_roll_reference(tmp_path):
    """Measure pixel errors from an independent Y-up consumer on a full-range monochrome grid."""
    import cv2

    y, x = np.indices((360, 720))
    gray = np.uint8(np.rint(128 + 54*np.sin(x*np.pi/120) + 41*np.cos(y*np.pi/72)
                           + 19*np.cos((x+4*y)*np.pi/180)))
    path = tmp_path / "angles.y4m"
    path.write_bytes(b"YUV4MPEG2 W720 H360 F25:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\nFRAME\n"
                     + gray.tobytes() + bytes([128]) * (720*180))
    size = 161, 91
    with s.open(path, layout="equirect") as source:
        frame = source.next()
        for projection in camera.FOV_LIMITS:
            directions = equirect.rays(size, 110, projection)
            for roll in (-23, 23):
                pose = dict(yaw=179, pitch=15, roll=roll, fov=110)
                maps = equirect.projection_map(directions, pose, 720, 360)
                expected = cv2.remap(gray, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
                errors = []
                for candidate in (pose, from_y_up(pose)):
                    actual = frame.render(s.View(*size, **candidate, projection=projection))[:, :, 0]
                    errors.append(cv2.absdiff(expected, actual))
                assert errors[0].mean() > 40 and errors[1].mean() < 0.1 and errors[1].max() <= 1
