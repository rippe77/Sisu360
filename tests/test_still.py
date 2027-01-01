import numpy as np
import pytest
import sisu360 as s

from test_exposure import colour_bars


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("projection", ["rectilinear", "panini", "fisheye", "stereographic"])
def test_still_averages_developed_codes(tmp_path, bits, projection):
    path = colour_bars(tmp_path / "colours.y4m")
    with s.open(path, lens="bare", seam="reframe") as source:
        frame = source.next()
    def views(width, height, depth):
        return [s.View(width, height, yaw=yaw, pitch=7, roll=-16, fov=82, bits=depth,
                       interpolation="reframe", projection=projection) for yaw in (84, 92, 99)]
    args = views(37, 19, bits)
    fine = frame.render_exposure(views(74, 38, 16)).astype(np.uint32)
    raw = fine.reshape(19, 2, 37, 2, 3).sum(axis=(1, 3))
    assert np.any(raw % 4)
    expected = raw // 4
    if bits == 8:
        expected = ((expected + 128) // 257).astype(np.uint8)
    else:
        expected = expected.astype(np.uint16)
    actual = frame.render_still(args)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    target = np.empty_like(expected)
    frame.render_still_into(args, target)
    np.testing.assert_array_equal(target, expected)
    assert np.any(actual != frame.render_exposure(args))


def test_still_rejects_bad_views(tmp_path):
    with s.open(colour_bars(tmp_path / "colours.y4m"), lens="bare", seam="reframe") as source:
        frame = source.next()
    expected = s.View(9, 7, interpolation="reframe")
    for args in ([], [expected] * 65, [expected, s.View(9, 7, bits=16, interpolation="reframe")],
                 [s.View(10_000, 1, interpolation="reframe")], [s.View(9, 7)]):
        with pytest.raises(ValueError):
            frame.render_still(args)
