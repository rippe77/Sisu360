"""Installed wheel interop with a separately built CUDA-enabled OpenCV."""

import os

import numpy as np
import pytest
import sisu360 as s

from test_decode_gpu import make_pair
from test_shot import key, moving_chart, spec, strips  # noqa: F401


pytestmark = pytest.mark.skipif(
    os.getenv("SISU360_TEST_CUDA_OPENCV") != "1", reason="optional CUDA OpenCV"
)


@pytest.mark.parametrize("bits", [8, 16])
def test_capture_opencv_cuda(tmp_path, bits):
    import cv2 as cv

    assert cv.cuda.getCudaEnabledDeviceCount() > 0
    path = make_pair(tmp_path / "pair.mp4")
    view = s.View(95, 55, bits=bits)
    with s.VideoCapture(path, backend="cuda", lens="bare", view=view) as camera:
        stream = cv.cuda.Stream()
        ok, image = camera.read_cuda(stream=stream)
        assert ok and camera.pts == 0 and camera.decoded == 2
        first = camera.retrieve()[1]
        np.testing.assert_array_equal(image.download(), first)

        target = cv.cuda.GpuMat(view.height, view.width, image.type())
        address = target.cudaPtr()
        assert camera.retrieve_into(target, stream=stream, yaw=180)
        assert camera.retrieve_into(target, stream=stream, yaw=0)
        assert target.cudaPtr() == address and camera.decoded == 2
        np.testing.assert_array_equal(target.download(), first)
        gray = cv.cuda.cvtColor(target, cv.COLOR_BGR2GRAY)
        np.testing.assert_array_equal(gray.download(), cv.cvtColor(first, cv.COLOR_BGR2GRAY))

        wrong_size = cv.cuda.GpuMat(view.height, view.width + 1, image.type())
        with pytest.raises(ValueError, match="matching size"):
            camera.retrieve_into(wrong_size)
        assert camera.read_into(target, stream=stream) and camera.pts == 4
        np.testing.assert_array_equal(target.download(), camera.retrieve()[1])
        assert camera.seek_pts(96)
        assert camera.read_cuda() == (False, None)

    np.testing.assert_array_equal(image.download(), first)


@pytest.mark.parametrize("bits", [8, 16])
def test_fine_still_opencv_cuda(tmp_path, bits):
    import cv2 as cv

    path = make_pair(tmp_path / "pair.mp4")
    width, height = 95, 55
    options = dict(lens="bare", backend="cuda", seam="reframe")
    settings = dict(yaw=90, pitch=-5, fov=110, projection="stereographic",
                    interpolation="reframe")
    view = s.View(width, height, bits=bits, **settings)
    with s.open(path, **options) as source:
        high = source.next().render(s.View(2 * width, 2 * height, bits=16, **settings))
    expected = high.astype(np.uint32).reshape(height, 2, width, 2, 3).sum(axis=(1, 3)) // 4
    if bits == 8:
        expected = ((expected + 128) // 257).astype(np.uint8)
    else:
        expected = expected.astype(np.uint16)

    with s.VideoCapture(path, view=view, **options) as camera:
        assert camera.grab() and camera.decoded == 2
        host = np.empty_like(expected)
        assert camera.retrieve_into(host, fine=True)
        np.testing.assert_array_equal(host, expected)

        pixel_type = cv.CV_8UC3 if bits == 8 else cv.CV_16UC3
        storage = cv.cuda.GpuMat(height, width + 2, pixel_type)
        storage.setTo((31, 31, 31))
        target = storage.colRange(1, width + 1)
        stream = cv.cuda.Stream()
        assert camera.retrieve_into(target, stream=stream, fine=True)
        pixels = storage.download()
        np.testing.assert_array_equal(pixels[:, 1:-1], expected)
        assert np.all(pixels[:, [0, -1]] == 31)
        assert camera.pts == 0 and camera.decoded == 2


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("prefetch", [False, True])
def test_shot_opencv_cuda_delivers_multiframe_exposure(tmp_path, strips, bits, prefetch):
    import cv2 as cv

    path = moving_chart(tmp_path, strips, "tail")
    request = spec(1, 360)
    request.width, request.height, request.bits = 96, 54, bits
    request.source_time_s = [key(0, .04), key(2, .28)]
    request.stabilization = "world"
    shot = s.open_shot(path, request, backend="cuda", prefetch=prefetch)
    host = s.open_shot(path, request, backend="cuda")
    assert len({sample.source_frame for sample in shot.samples(1)}) > 1
    stream = cv.cuda.Stream()
    owned = s.render_shot_cuda(shot, 1, stream=stream)
    np.testing.assert_array_equal(owned.download(), host.render(1))

    storage = cv.cuda.GpuMat(54, 100, owned.type())
    storage.setTo((31, 31, 31))
    target = storage.colRange(2, 98)
    ptr = target.cudaPtr()
    for index in (2, 0, 1):
        assert s.render_shot_cuda(shot, index, target, stream=stream) is target
        assert target.cudaPtr() == ptr
        pixels = storage.download()
        # Reuse the same Shot across pitched device and larger host scratch.
        reference = host.render(index)
        np.testing.assert_array_equal(pixels[:, 2:98], reference)
        np.testing.assert_array_equal(shot.render(index), reference)
        assert np.all(pixels[:, [0, 1, 98, 99]] == 31)

    with pytest.raises(ValueError, match="matching size"):
        s.render_shot_cuda(shot, 0, storage)
    with pytest.raises(RuntimeError, match="CUDA-enabled Sisu360 backend"):
        s.render_shot_cuda(s.open_shot(path, request), 0)
