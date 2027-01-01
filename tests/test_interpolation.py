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


def test_step_ringing(tmp_path):
    # Keep both plateaus away from black and white so final clipping cannot
    # hide ringing. The Catmull-Rom side lobe peaks 1/3 pixel from a knot.
    lo, hi = 128, 896
    y = np.tile(np.where(np.arange(128) < 64, lo, hi), (64, 1))
    frame = y4m(tmp_path / "step.y4m", [y])
    x = np.arange(62 * 12, 65 * 12 + 1) / 12
    for mode, overshoot in (("bilinear", 0), ("cubic", (hi - lo) * 2 / 27)):
        views = [s.View(1, 1, bits=16, yaw=(u - 63.5) * 360 / 128, interpolation=mode)
                 for u in x]
        luma = np.stack(frame.render_views(views))[:, 0, 0, 0] * (1023 / 65535)
        np.testing.assert_allclose([lo - luma.min(), luma.max() - hi], overshoot, atol=.05)


def test_downsampling_alias(tmp_path):
    # The equidistant center row spans exactly 256 input samples. Each of
    # its 64 outputs covers one complete period, independent of pan phase.
    # An area filter would yield 512 at every phase. Current point filters
    # interpolate near the center and can turn fine detail into flicker.
    y = np.tile([272, 752, 752, 272], (512, 256))
    frame = y4m(tmp_path / "period.y4m", [y])
    for mode, amplitude in (("bilinear", 240), ("cubic", 300), ("bilinear_2x2", 0)):
        def scan(width):
            views = [s.View(width, 1, bits=16, fov=90, yaw=i * 360 / (4 * 1024),
                            projection="fisheye", interpolation=mode) for i in range(16)]
            return np.stack(frame.render_views(views))[:, 0, :, 0] * (1023 / 65535)

        luma = scan(64)
        np.testing.assert_allclose(luma.mean(axis=0), 512, atol=.05)
        np.testing.assert_allclose(np.max(np.abs(luma - 512), axis=0), amplitude, atol=.05)
        # Control using four subpixel samples per output. This chart has no
        # vertical variation, so a horizontal box covers the complete period.
        box = scan(256).reshape(16, 64, 4).mean(axis=-1)
        np.testing.assert_allclose(box, 512, atol=.05)


@pytest.mark.parametrize("projection", ["rectilinear", "stereographic", "fisheye", "panini"])
def test_subpixel_box(tmp_path, projection):
    # Include out-of-gamut colors so clamping after combining rays would fail.
    rng = np.random.default_rng(42)
    planes = [rng.integers(0, 1024, size=shape) for shape in ((96, 192), (48, 96), (48, 96))]
    frame = y4m(tmp_path / "noise.y4m", planes)
    opts = dict(yaw=177, pitch=33, roll=-7, projection=projection, fov=119)
    large = frame.render(s.View(130, 74, bits=16, **opts))
    expected = large.reshape(37, 2, 65, 2, 3).mean(axis=(1, 3))
    for bits, scale in ((8, 257), (16, 1)):
        small = frame.render(s.View(65, 37, bits=bits, interpolation="bilinear_2x2", **opts))
        np.testing.assert_allclose(small, expected / scale, rtol=0, atol=1)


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
