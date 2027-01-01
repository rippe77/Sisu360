"""Local parity check for a confirmed bare X4 pair or an original MAX."""

from fractions import Fraction
import os

import numpy as np
import pytest
import sisu360 as s


@pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1", reason="optional GPU fixture tests")
@pytest.mark.parametrize("role", ["original", "proxy", "max", "original_24", "proxy_24"])
def test_local_camera_gpu(role):
    is_max = role == "max"
    suffix = "_24" if role.endswith("_24") else ""
    rate = Fraction(24) if suffix else Fraction(30000, 1001)
    use_proxy = role.startswith("proxy")
    path = os.getenv("SISU360_MAX" if is_max else "SISU360_ORIGINAL" + suffix)
    proxy = os.getenv("SISU360_PROXY" + suffix) if use_proxy else ""
    if not path or proxy is None:
        pytest.skip("local camera fixture unavailable")
    options = dict(lens="auto" if is_max else "bare", motion=True, proxy=proxy)
    holds = ("camera", "world", "camera_heading", "fpv")
    directions = ((0, 0), (90, 0), (-90, 0), (180, 0), (0, 90), (0, -90), (90, -5), (-90, -5))
    views = [s.View(320, 180, yaw=yaw, pitch=pitch, stabilization=hold,
                    projection="stereographic" if pitch else "rectilinear",
                    fov=110 if pitch else 90)
             for hold in holds for yaw, pitch in directions]
    views.extend(s.View(320, 180, yaw=yaw, pitch=-5, fov=110, projection="stereographic",
                        stabilization="world", interpolation="bilinear_2x2")
                 for yaw in (0, 90, 180, -90))
    with s.open(path, backend="nvdec", **options) as host, s.open(path, backend="cuda", **options) as gpu:
        info = host.info
        assert info.fps == pytest.approx(float(rate))
        assert info.model == ("GoPro MAX" if is_max else "Insta360 X4")
        assert info.duration == gpu.info.duration
        assert info.proxy == gpu.info.proxy == use_proxy
        frames = round(info.duration * info.fps)
        ticks, remainder = divmod(info.den * rate.denominator, info.num * rate.numerator)
        assert ticks and not remainder and frames > 2
        for index in (0, frames // 2, frames - 1):
            pts = info.start_pts + index * ticks
            first, second = host.seek_pts(pts), gpu.seek_pts(pts)
            assert first.pts == second.pts == pts
            count = host.decoded, gpu.decoded
            for view in views:
                a, b = first.render(view), second.render(view)
                assert a.shape == b.shape == (180, 320, 3)
                assert a.dtype == b.dtype == np.uint8
                delta = np.abs(a.astype(np.int16) - b)
                assert delta.max() <= 1
            assert (host.decoded, gpu.decoded) == count
        assert host.downloads == host.decoded > 0
        assert gpu.downloads == 0
        assert host.next() is gpu.next() is None
    np.testing.assert_array_equal(second.render(views[-1]), b)
