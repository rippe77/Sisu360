"""Analytic luma reconstruction and sampling boundaries."""
import os

import numpy as np
import pytest
import sisu360 as s

from test_lens import lens, packed
from test_pixels import y4m


@pytest.mark.parametrize("depth", [8, 10])
@pytest.mark.parametrize("bits", [8, 16])
def test_half_pixel_weights(tmp_path, depth, bits):
    # At (63.5, 31.5), the two 1D kernels have weights [-1,9,9,-1]/16.
    y = np.full((64, 128), (1 << depth) // 2, dtype=int)
    block = np.array([[10, 70, 50, 180], [150, 210, 170, 140],
                      [30, 200, 220, 30], [20, 50, 10, 20]])
    y[30:34, 62:66] = block * (1 << (depth - 8)) + (depth == 10)
    frame = y4m(tmp_path / "impulse.y4m", [y], bits=depth)
    scale = ((1 << bits) - 1) / ((1 << depth) - 1)
    weights = np.array([-1, 9, 9, -1]) / 16
    expected = weights @ y[30:34, 62:66] @ weights
    default = frame.render(s.View(1, 1, bits=bits))
    linear = frame.render(s.View(1, 1, bits=bits, interpolation="bilinear"))
    cubic = frame.render(s.View(1, 1, bits=bits, interpolation="cubic"))
    np.testing.assert_array_equal(default, linear)
    np.testing.assert_allclose(linear, scale * y[31:33, 63:65].mean(), atol=.51, rtol=0)
    np.testing.assert_allclose(cubic, scale * expected, atol=.51, rtol=0)
    with pytest.raises(ValueError, match="interpolation"):
        frame.render(s.View(1, 1, interpolation="unsupported"))


def test_cubic_wrap_and_clip(tmp_path):
    y = np.full((64, 128), 37)
    y[:, [-2, -1, 0, 1]] = [20, 100, 220, 60]
    frame = y4m(tmp_path / "wrap.y4m", [y], bits=8)
    for yaw in (-180, 180, 540):
        result = frame.render(s.View(1, 1, yaw=yaw, interpolation="cubic"))
        np.testing.assert_array_equal(result, 175)
    for value in (0, 255):
        y[:, [62, 63, 64, 65]] = [255-value, value, value, 255-value]
        frame = y4m(tmp_path / f"clip{value}.y4m", [y], bits=8)
        np.testing.assert_array_equal(frame.render(s.View(1, 1, interpolation="cubic")), value)


def test_packed_filter_does_not_cross_sensors(tmp_path):
    # A tap across the split would borrow an outer sample from the opposite lens.
    frame = packed(tmp_path, lens(cx=126.5), lens(cx=.5))
    for yaw, value in ((0, 0), (180, 200)):
        image = frame.render(s.View(1, 1, yaw=yaw, interpolation="cubic"))
        np.testing.assert_array_equal(image, value)


def test_smooth_detail(tmp_path):
    # Band-limited signal at known longitudes, independent of the interpolation rule.
    x = np.arange(256)
    def luminance(u):
        return 512 + 340 * np.sin(2 * np.pi * 33 * u / 256)
    frame = y4m(tmp_path / "detail.y4m", [np.tile(np.rint(luminance(x)), (128, 1))])
    pos = x + .5
    yaw = 360 * (pos + .5) / 256 - 180
    errors = []
    for mode in ("bilinear", "cubic"):
        views = [s.View(1, 1, bits=16, interpolation=mode, yaw=angle) for angle in yaw]
        result = np.stack(frame.render_views(views))[:, 0, 0, 0] * (1023 / 65535)
        errors.append(np.mean(np.abs(result - luminance(pos))))
    assert errors[1] < errors[0]


@pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")
def test_cubic_device_parity(tmp_path):
    from test_decode_gpu import make_pair
    path = make_pair(tmp_path / "color.mp4")
    with s.open(path, lens="bare", backend="nvdec") as cpu, s.open(path, lens="bare", backend="cuda") as gpu:
        first, second = cpu.next(), gpu.next()
        for bits in (8, 16):
            for yaw in (0, -90, 90, 179):
                view = s.View(129, 83, yaw=yaw, pitch=12, bits=bits, interpolation="cubic")
                expected = first.render(view)
                actual = np.empty_like(expected)
                second.render_into(view, actual)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1 if bits == 8 else 257)
        assert gpu.downloads == 0 and gpu.decoded == 2
