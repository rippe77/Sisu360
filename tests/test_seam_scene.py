"""Analytic seam controls. No camera media or external renderers are required."""

import numpy as np
import pytest
import sisu360 as s

import seam_scene as scene


# Fixed samples from the exploratory right seam, away from moving boundaries.
# Three midpoint rays, then two front/rear pairs, including off-axis rays.
SAMPLES = {
    "zero":   (104, 148, 104, 138, 102, 103, 141),
    "far":    (104, 148, 104, 143, 107, 90, 116),
    "plane":  (104, 148, 104, 168, 94, 106, 92),
    "near":   (104, 148, 104, 108, 157, 140, 130),
    "layers": (104, 148, 167, 137, 103, 99, 130),
    "wide":   (112, 165, 144, 165, 172, 92, 139),
    "pole":   (112, 220, 144, 220, 220, 92, 139),
    "gain":   (104, 148, 104, 152, 98, 99, 107),
    "tilt":   (104, 148, 104, 164, 94, 110, 96),
}


@pytest.mark.parametrize("case", SAMPLES)
def test_chart_samples(case):
    n = 21 if case in ("wide", "pole") else 10
    assert scene.CASES[case] == n
    frame = (n-1)//2
    ideal = scene.ideal(case, frame)
    front, rear = scene.lenses(case, frame)
    assert ideal.shape == (360, 640) and ideal.dtype == np.uint8
    scene.check_order(front, rear)
    samples = (ideal[82, 121], ideal[180, 319], ideal[244, 411],
               front[768, 1431], rear[768, 105], front[661, 1339], rear[841, 190])
    assert samples == SAMPLES[case]
    np.testing.assert_array_equal(scene.ideal(case, 1, direction=-1), scene.ideal(case, n-2))
    with pytest.raises(ValueError):
        scene.ideal(case, n)


@pytest.mark.parametrize("seam", [-1, 1])
@pytest.mark.parametrize("direction", [-1, 1])
def test_track_order_and_pole_rays(seam, direction):
    front, rear = scene.lenses("pole", 12, seam=seam, direction=direction)
    scene.check_order(front, rear, seam=seam)
    with pytest.raises(ValueError, match="order"):
        scene.check_order(rear, front, seam=seam)

    # Project each edge onto the equator using the lens half-angle. The rays
    # depend on both the seam direction and the lens center's physical offset.
    f = 320 / np.tan(np.radians(25))
    for sign, image in ((1, front), (-1, rear)):
        u = 21*direction + sign*seam*.0165*f/.70 + np.array([-5, 5])
        angle = sign*seam*np.pi/2 + np.arctan(u/f)
        a, b = np.ceil(768 + 648*np.tan(angle/2)).astype(int)
        assert np.all(image[768, a:b] == 220)
        assert np.all(image[768, [a-1, b]] != 220)


@pytest.mark.parametrize("direction", [-1, 1])
def test_pole_path(direction):
    for frame in range(21):
        image = scene.ideal("pole", frame, direction=direction)
        stats = scene.pole_metrics(image, frame, direction=direction)
        assert stats["runs"] == 1 and stats["peak"] == 220
        # The strict open interval excludes both edge samples at half-pixel offsets.
        assert stats["width"] == 10 - frame % 2
        assert stats["center"] == 319.5 + direction*10.5*(frame-10)
        assert stats["position_error"] == 0


def test_pole_negative_controls():
    image = scene.ideal("pole", 10)
    dropped = image.copy()
    dropped[:, 315:325] = 105
    assert scene.pole_metrics(dropped, 10)["dropped"]

    twin = dropped.copy()
    twin[:, 303:313] = twin[:, 327:337] = 220
    stats = scene.pole_metrics(twin, 10)
    assert stats["double_edge"] and stats["runs"] == 2

    displaced = np.roll(image, 2, axis=1)
    assert scene.pole_metrics(displaced, 10)["position_error"] == 2

    shifted = scene.ideal("pole", 11)
    assert scene.pole_metrics(shifted, 10)["position_error"] == 10.5
    assert scene.band_ssim(image, shifted) < scene.band_ssim(image, image) == 1


def test_ssim_band_and_constants():
    # The band has an extra five pixels of Gaussian support on each side.
    dark = np.full((360, 640), 40, np.uint8)
    bright = np.full_like(dark, 200)
    bright[:, :291] = bright[:, 349:] = 0
    c = (.01*255)**2
    assert scene.band_ssim(dark, bright) == pytest.approx((2*40*200 + c)/(40**2 + 200**2 + c))
    # For one vertical stripe the local brightness is a two-point distribution.
    stripe = dark.copy()
    stripe[:, 320] = 200
    p = np.exp(-np.arange(-5, 6)**2 / (2*1.5**2))
    p /= p.sum()
    mean, variance = 40 + 160*p, 160**2*p*(1-p)
    c2 = (.03*255)**2
    scores = (80*mean + c)/(40**2 + mean**2 + c) * c2/(variance + c2)
    assert scene.band_ssim(dark, stripe) == pytest.approx((37 + scores.sum())/48)
    with pytest.raises(ValueError):
        scene.band_ssim(dark, bright[:-1])


def test_packed_fixture(tmp_path):
    path = scene.write_y4m(tmp_path / "chart.y4m", "pole", frames=[10])
    with path.open("rb") as f:
        assert f.readline() == b"YUV4MPEG2 W3072 H1536 F30:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n"
        assert f.readline() == b"FRAME\n"
        y = np.frombuffer(f.read(3072*1536), np.uint8).reshape(1536, 3072)
        scene.check_order(*np.hsplit(y, 2))
        assert f.read(1536**2) == bytes([128]) * 1536**2
        assert f.read().endswith(b"8db42d694ccc418790edff439fe026bf")
    assert scene.calibration()[80] == 2
    assert scene.calibration(packed=True)[80] == 1


@pytest.mark.parametrize("seam", [-1, 1])
def test_fixed_control(tmp_path, seam):
    """Distinguish a projection error from the known parallax failure."""
    view = s.View(640, 360, yaw=90*seam, fov=50, interpolation="cubic")

    def render(case, index):
        path = scene.write_y4m(tmp_path / f"{case}.y4m", case, seam=seam, frames=[index])
        with s.open(path, lens="bare") as src:
            frame = src.next()
            assert frame.pts == 0
        image = frame.render(view)
        np.testing.assert_array_equal(image[..., 0], image[..., 2])
        return image[..., 0]

    assert scene.band_ssim(scene.ideal("zero", 4), render("zero", 4)) > .99
    assert scene.band_ssim(scene.ideal("near", 4), render("near", 4)) < .4
    assert scene.pole_metrics(render("pole", 10), 10)["dropped"]
