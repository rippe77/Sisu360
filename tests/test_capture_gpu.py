"""Installed wheel interop with a separately built CUDA-enabled OpenCV."""

import os

import numpy as np
import pytest
import sisu360 as s

from test_decode_gpu import make_pair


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
