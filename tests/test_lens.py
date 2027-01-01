"""Synthetic packed lens geometry, independent of any camera recording."""
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess

import numpy as np
import pytest
import sisu360 as s

from fixtures_camera import append_camera
from fixtures_h264 import fixture_encoder


def lens(focal=48, mirror=1, cx=64, cy=64):
    # Identity alignment. The renderer rotates the second lens by 180 degrees.
    return [mirror, focal, focal, cx, cy, 0, 0, 90] + [0] * 8 + [256, 128, 0]


def packed(tmp_path, front, rear):
    # Full range gray levels identify the selected lens. Black is a valid sample.
    path = tmp_path / "packed.y4m"
    y = np.repeat(np.array([[0, 200]], dtype=np.uint8), 128, axis=1)
    path.write_bytes(b"YUV4MPEG2 W256 H128 F25:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\nFRAME\n"
                     + y.tobytes() * 128 + bytes([128]) * (128 * 128))
    calibration = "_".join(map(str, [2] + front + rear))
    append_camera(path, {54: calibration}, side=128)
    with s.open(path, lens="bare") as source:
        return source.next()


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("front,rear", [(48, 48), (71, 48), (48, 71)])
def test_normalized_seam(tmp_path, side, front, rear):
    frame = packed(tmp_path, lens(front), lens(rear))
    w, h = 321, 71
    view = s.View(w, h, yaw=90 * side, fov=20, bits=16)
    image = frame.render(view)
    # Invert the horizontal view at each seam for two stereographic sensors.
    v, u = np.indices((h, w))
    u = np.tan(np.radians(10)) * (2 * u + 1 - w) / w
    v = np.tan(np.radians(10)) * (2 * v + 1 - h) / w
    z = -side * u / np.sqrt(1 + u*u + v*v)

    def valid(focal, sign):
        scale = focal / (np.sqrt(1 + u*u + v*v) - sign * side * u)
        col, row = 64 + sign * side * scale, 64 + v * scale
        return (col >= 0) & (col < 128) & (row >= 0) & (row < 128)

    a, b = valid(front, 1), valid(rear, -1)
    samples = frame._lens_samples(view)
    assert samples.shape == (2, h, w, 3) and samples.dtype == np.float32
    for channel, mask, code in zip(samples, (a, b), (0, 200), strict=True):
        np.testing.assert_array_equal(np.isfinite(channel).all(axis=2), mask)
        assert np.isnan(channel[~mask]).all()
        np.testing.assert_allclose(channel[mask] * 255, code, atol=1e-4)
    weight = (0.5 + z / .05).clip(0, 1)
    wa = np.where(a, np.where(b, weight, 1), 0)
    wb = np.where(b, np.where(a, 1 - weight, 1), 0)
    assert np.all(wa + wb > 0)
    expected = 200 * 257 * wb / (wa + wb)
    np.testing.assert_allclose(image[..., 0], np.rint(expected), atol=1, rtol=0)


def test_unblended_inputs(tmp_path):
    frame = packed(tmp_path, lens(71), lens(71))
    assert np.isnan(frame._lens_samples(s.View(1, 1, yaw=90))).all()
    with pytest.raises(ValueError, match="single"):
        frame._lens_samples(s.View(8, 8, interpolation="bilinear_2x2"))
    with pytest.raises(ValueError, match="size"):
        frame._lens_samples(s.View(-1, 4))
    from sphere import sphere
    path = tmp_path / "sphere.y4m"
    sphere(path)
    with s.open(path, layout="equirect") as source:
        with pytest.raises(ValueError, match="dual"):
            source.next()._lens_samples(s.View(4, 4))


@pytest.mark.parametrize("mirror", [.5, 1, 2])
def test_optical_branch(tmp_path, mirror):
    # A ray behind the rear lens can project back inside the sensor bounds.
    # It must not be used to replace a front ray outside its decoded square.
    frame = packed(tmp_path, lens(cx=-2), lens(mirror=mirror))
    with pytest.raises(ValueError, match="uncovered ray"):
        frame.render(s.View(1, 1))
    assert frame.render(s.View(1, 1, yaw=180))[0, 0, 0] == 200


@pytest.mark.parametrize("mirror", [.5, 2])
def test_tangent_limit(tmp_path, mirror):
    # Both mirror values give a 120 degree half-angle. The rear sensor
    # receives the 61 degree ray, but the 59 degree ray is outside its domain.
    frame = packed(tmp_path, lens(cx=-100), lens(.5, mirror))
    assert frame.render(s.View(1, 1, yaw=61))[0, 0, 0] == 200
    with pytest.raises(ValueError, match="uncovered ray"):
        frame.render(s.View(1, 1, yaw=59))


def test_uncovered_subpixel(tmp_path):
    # The center lies inside the front lens. Two of its four subpixel
    # positions fall off the sensor and have no valid rear projection.
    frame = packed(tmp_path, lens(cx=.1), lens())
    np.testing.assert_array_equal(frame.render(s.View(1, 1)), 0)
    with pytest.raises(ValueError, match="uncovered ray"):
        frame.render(s.View(1, 1, interpolation="bilinear_2x2"))


@pytest.mark.parametrize("pitch", [-90, 90])
def test_pole_and_missing_rows(tmp_path, pitch):
    frame = packed(tmp_path, lens(), lens(72))
    assert frame.render(s.View(1, 1, pitch=pitch))[0, 0, 0] == 0
    missing = packed(tmp_path, lens(72), lens(72))
    with pytest.raises(ValueError, match="uncovered ray"):
        missing.render(s.View(321, 207, pitch=pitch))


@pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")
def test_concurrent_cuda_coverage(tmp_path):
    path = tmp_path / "synthetic.mp4"
    encoder = fixture_encoder()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=256x128:r=25",
                    "-frames:v", "3", "-c:v", encoder, "-pix_fmt", "yuv420p", str(path)],
                   check=True)
    # Front is uncovered, rear is usable. Alternate failed and valid odd-width outputs.
    append_camera(path, {54: "_".join(map(str, [2] + lens(cx=-2) + lens()))}, side=128)
    with s.open(path, lens="bare", backend="nvdec") as cpu:
        host = cpu.next()
    with s.open(path, lens="bare", backend="cuda") as gpu:
        held = gpu.next()
        assert gpu.downloads == 0
        with pytest.raises(ValueError, match="host"):
            held._lens_samples(s.View(4, 4))
        assert gpu.downloads == 0
    assert host._lens_samples(s.View(4, 4)).shape == (2, 4, 4, 3)
    views = [s.View(101, 57, yaw=180, bits=depth) for depth in (8, 16)]
    expected = host.render_views(views)

    def verify(i):
        with pytest.raises(ValueError, match="uncovered ray"):
            held.render(s.View(13, 9))
        image = held.render(views[i % 2])
        assert image.flags.owndata
        np.testing.assert_allclose(image, expected[i % 2], rtol=0, atol=1 if i % 2 == 0 else 4)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(verify, range(24)))
