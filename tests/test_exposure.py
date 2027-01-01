"""Ordered shutter samples from one source picture, before quantization."""

import numpy as np
import pytest
import sisu360 as s

from test_lens import lens, packed
from test_reference_seam import calibrated, clip


def colour_bars(path):
    # The green channel differs by one code if each view is rounded
    # before exposure. Blue and red exercise both clipping limits.
    path.write_bytes(b"YUV4MPEG2 W256 H128 F24:1 Ip A1:1 C420mpeg2 XCOLORRANGE=LIMITED\nFRAME\n"
                     + (bytes([81])*128 + bytes([203])*128)*128
                     + (bytes([208])*64 + bytes([210])*64)*64
                     + (bytes([31])*64 + bytes([25])*64)*64)
    return calibrated(path)


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("count", [1, 2, 3, 7, 64])
def test_expose_before_quantization(tmp_path, count, bits):
    with s.open(colour_bars(tmp_path / "colours.y4m"), lens="bare", seam="reframe") as src:
        frame = src.next()
        assert src.seam_updates == 1
    # The single output pixel coincides with a cell vertex in the centre
    # of each lens. The seam has no influence on these two directions.
    sides = ([0, 0, 1] + [1, 0, 1]*21)[:count]
    views = [s.View(1, 1, yaw=180*k, bits=bits, interpolation="reframe") for k in sides]
    y = (np.array([81, 203], np.float32) - 16) / 219
    b = (np.array([208, 210], np.float32) - 128) / 224
    r = (np.array([31, 25], np.float32) - 128) / 224
    values = np.stack([y + 1.8556*b, y - .187324*b - .468124*r, y + 1.5748*r], axis=-1)
    levels = np.zeros(3, dtype=np.float32)
    for k in sides:
        value = values[k].clip(0, 1)
        levels += value * value
    expected = (np.sqrt(levels * np.float32(1/count))*65535 + .5).astype(np.uint16)
    if count == 3:
        assert expected.tolist() == [63779, 44356, 4909]
    if bits == 8:
        expected = ((expected.astype(np.uint32) + 128) // 257).astype(np.uint8)
    actual = frame.render_exposure(views)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected[None, None, :])
    target = np.empty_like(actual)
    assert frame.render_exposure_into(views, target) is None
    np.testing.assert_array_equal(target, actual)
    if count == 1:
        np.testing.assert_array_equal(actual, frame.render(views[0]))


def test_exposure_contract(tmp_path):
    path, _ = clip(tmp_path)
    with s.open(path, lens="bare", seam="reframe") as src:
        frame = src.next()
    ref = s.View(9, 7, interpolation="reframe")
    for views in ([], [ref]*65, [s.View(9, 7)]):
        with pytest.raises(ValueError):
            frame.render_exposure(views)
    for values in (dict(width=10), dict(height=8), dict(bits=16), dict(fov=170),
                   dict(stabilization="fpv"), dict(interpolation="bilinear"),
                   dict(projection="fisheye"), dict(roll=float("nan"))):
        cfg = dict(width=9, height=7, interpolation="reframe")
        with pytest.raises(ValueError):
            frame.render_exposure([ref, s.View(**(cfg | values))])
    out = np.zeros((7, 9, 3), np.uint8)
    for invalid in [out[:, ::-1], out.astype(np.uint16), out.copy()[:6]]:
        with pytest.raises(ValueError):
            frame.render_exposure_into([ref, ref], invalid)
    out.setflags(write=False)
    with pytest.raises(ValueError):
        frame.render_exposure_into([ref, ref], out)


def test_one_missing_ray_fails_the_exposure(tmp_path):
    packed(tmp_path, lens(72), lens(72))
    with s.open(tmp_path / "packed.y4m", lens="bare", seam="reframe") as src:
        frame = src.next()
    a, b = [s.View(83, 13, yaw=yaw, fov=40, interpolation="reframe") for yaw in (0, 90)]
    for views in ([a, b], [b, a]):
        with pytest.raises(ValueError, match="uncovered ray"):
            frame.render_exposure(views)
    np.testing.assert_array_equal(frame.render_exposure([a, a]), frame.render(a))
