"""In-process camera reads through the installed Python package."""

import numpy as np
import pytest
import sisu360 as s

from sphere import sphere
from test_exposure import colour_bars


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "sphere.y4m"
    sphere(path)
    return path


def test_capture_reuses_one_picture(recording):
    with s.open(recording, layout="equirect") as source:
        frame = source.next()
        expected = frame.render_views([s.View(101, 57, yaw=yaw) for yaw in (0, 90, 180, -90)])
    with s.VideoCapture(recording, layout="equirect") as camera:
        camera.set_resolution(101, 57)
        assert camera.retrieve() == (False, None)
        assert camera.grab() and camera.pts == 0 and camera.time_base == (1, 25)
        result = camera.render_views([{"yaw": yaw} for yaw in (0, 90, 180, -90)])
        for image, reference in zip(result, expected, strict=True):
            np.testing.assert_array_equal(image, reference)
        camera.set_view(yaw=90)
        np.testing.assert_array_equal(camera.retrieve()[1], expected[1])
        np.testing.assert_array_equal(camera.retrieve(yaw=-90)[1], expected[3])
        out = np.empty_like(expected[0])
        assert camera.retrieve_into(out)
        np.testing.assert_array_equal(out, expected[1])
        assert camera.decoded == 1 and camera.pts == 0
        assert camera.read_into(out) and camera.pts == 1 and camera.decoded == 2
        camera.set_projection("panini")
        ok, image = camera.retrieve()
        assert ok and image.shape == out.shape
        assert image.dtype == np.uint8 and image.flags.owndata
    np.testing.assert_array_equal(result[0], expected[0])


def test_capture_eof_seek_and_close(recording):
    camera = s.VideoCapture(recording, layout="equirect", view=s.View(21, 13))
    with pytest.raises(RuntimeError, match="Sisu360 backend"):
        camera.read_cuda()
    assert camera.decoded == 0
    for pts in range(5):
        ok, image = camera.read()
        assert ok and image.shape == (13, 21, 3) and camera.pts == pts
    assert camera.read() == camera.retrieve() == (False, None)
    assert camera.pts is None and not camera.grab()
    assert camera.seek_pts(2) and camera.pts == 2 and camera.retrieve()[0]
    assert camera.read()[0] and camera.pts == 3
    assert not camera.seek_pts(20) and camera.pts is None
    camera.release()
    camera.release()
    with pytest.raises(ValueError, match="closed"):
        camera.grab()
    recording.write_bytes(b"not a recording")
    with pytest.raises((ValueError, RuntimeError)):
        s.VideoCapture(recording, layout="equirect")


def test_capture_fine_analysis_keeps_the_same_picture(tmp_path):
    path = colour_bars(tmp_path / "colours.y4m")
    poses = [{"yaw": angle} for angle in (0, 90, 180, -90)]
    settings = dict(width=51, height=29, fov=110, interpolation="reframe")
    with s.open(path, lens="bare", seam="reframe") as source:
        frame = source.next()
        expected = [frame.render_still([s.View(**settings, **pose)]) for pose in poses]
    with s.VideoCapture(path, lens="bare", seam="reframe", view=s.View(**settings)) as camera:
        assert camera.grab()
        actual = camera.render_views(poses, fine=True)
        assert camera.decoded == 1 and camera.pts == 0
    for image, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(image, reference)


def test_capture_opencv_export(recording, tmp_path):
    cv2 = pytest.importorskip("cv2")
    if not hasattr(cv2, "VideoWriter"):
        pytest.skip("OpenCV built without videoio")
    output = str(tmp_path / "view.avi")
    writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 54))
    assert writer.isOpened()
    try:
        with s.VideoCapture(recording, layout="equirect", view=s.View(96, 54)) as camera:
            for _ in range(5):
                ok, image = camera.read()
                assert ok
                writer.write(image)
    finally:
        writer.release()
    result = cv2.VideoCapture(output)
    try:
        assert result.isOpened() and result.get(cv2.CAP_PROP_FPS) == pytest.approx(25)
        for _ in range(5):
            ok, image = result.read()
            assert ok and image.shape == (54, 96, 3)
        assert not result.read()[0]
    finally:
        result.release()
