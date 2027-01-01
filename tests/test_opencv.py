"""Use the installed binding with OpenCV after dropping the decoder and frame."""

import gc

import cv2
import numpy as np
import pytest
import sisu360 as s

from sphere import sphere


def test_opencv_version():
    assert (5, 1) <= tuple(map(int, cv2.__version__.split(".")[:2])) < (6, 0)


@pytest.mark.parametrize("bits,dtype", [(8, np.uint8), (16, np.uint16)])
def test_independent_images(tmp_path, bits, dtype):
    path = tmp_path / "sphere.y4m"
    sphere(path)
    with s.open(path, layout="equirect") as source:
        frame = source.next()
        a, b = frame.render_views([s.View(101, 57, bits=bits)] * 2)
        assert source.decoded == 1
    del frame, source
    gc.collect()

    assert a.dtype == b.dtype == dtype
    assert a.flags.owndata and b.flags.owndata
    assert a.flags.c_contiguous and not np.shares_memory(a, b)
    np.testing.assert_array_equal(a, b)
    a[:] = 0
    gray = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    assert gray.shape == (57, 101)
    assert abs(int(gray[28, 50]) - (45 - 16) * np.iinfo(dtype).max / 219) < 1


def test_validate_before_numpy_allocation(tmp_path):
    path = tmp_path / "sphere.y4m"
    sphere(path)
    with s.open(path, layout="equirect") as source:
        frame = source.next()
        for view in (s.View(-1, 1), s.View(1, 0), s.View(16385, 1), s.View(1, 16385),
                     s.View(13, 9, bits=10)):
            with pytest.raises(ValueError, match="invalid output size or depth"):
                frame.render(view)
        assert frame.render(s.View(13, 9)).shape == (9, 13, 3)
        assert source.decoded == 1
