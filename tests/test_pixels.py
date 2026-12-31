"""Independent synthetic tests for camera-relative projection and YUV conversion.

An equirectangular chart cannot establish native lens calibration, physical
seam quality, stabilization or I-Log display behavior.
"""

import numpy as np
import pytest
import sisu360 as s


PROJECTIONS = {"rectilinear": 145, "panini": 175, "fisheye": 220, "stereographic": 340}


def y4m(path, planes, bits=10, full=True):
    """Write one lossless 4:2:0 frame with explicit range and neutral default chroma."""
    y, *uv = planes
    height, width = y.shape
    if not uv:
        uv = [np.full((height // 2, width // 2), 1 << (bits - 1))] * 2
    fmt = "420jpeg" if bits == 8 else "420p10"
    levels = "FULL" if full else "LIMITED"
    with path.open("wb") as file:
        file.write(
            f"YUV4MPEG2 W{width} H{height} F25:1 Ip A1:1 C{fmt} XCOLORRANGE={levels}\nFRAME\n".encode()
        )
        for plane in [y, *uv]:
            file.write(plane.astype("u1" if bits == 8 else "<u2").tobytes())
    with s.open(path, layout="equirect") as source:
        return source.next()


@pytest.mark.parametrize("bits", [8, 10])
@pytest.mark.parametrize("full", [False, True])
def test_color_ramps(tmp_path, bits, full):
    # Include adjacent 10-bit codes to detect truncation to 8 bits. Each strip
    # spans four luma samples, so its center is clear of neighboring chroma.
    count = 32
    scale = 1 << (bits - 8)
    peak = (1 << bits) - 1
    black, white = (0, peak) if full else (16 * scale, 235 * scale)
    low, high = (0, peak) if full else (16 * scale, 240 * scale)
    neutral = 128 * scale
    y = np.rint(np.linspace(black, white, count))
    y[8:12] = neutral + np.arange(4)
    chroma = np.rint(np.linspace(low, high, count))
    gray = np.full(count, neutral)
    samples = np.stack([
        np.concatenate([y, gray, gray]),
        np.concatenate([gray, chroma, gray]),
        np.concatenate([gray, gray, chroma]),
    ])
    height = 2 * samples.shape[1]
    planes = [np.tile(row.repeat(2 * factor), (height * factor // 2, 1))
              for row, factor in zip(samples, [2, 1, 1])]
    frame = y4m(tmp_path / "ramp.y4m", planes, bits, full)

    # Invert the BT.709 RGB-to-Y'CbCr matrix independently of the BGR renderer.
    rgb_to_yuv = np.array([
        [0.2126, 0.7152, 0.0722],
        [-0.114572, -0.385428, 0.5],
        [0.5, -0.454153, -0.045847],
    ])
    normalized = (samples.T - [black, neutral, neutral]) / [white - black, high - low, high - low]
    bgr = np.linalg.solve(rgb_to_yuv, normalized.T).T[:, ::-1].clip(0, 1)
    yaws = (np.arange(len(bgr)) + 0.5) * 360 / len(bgr) - 180
    for depth in (8, 16):
        views = [s.View(1, 1, yaw=yaw, bits=depth) for yaw in yaws]
        result = np.stack(frame.render_views(views))[:, 0, 0]
        np.testing.assert_allclose(result, np.rint(bgr * (2**depth - 1)), atol=1, rtol=0)


@pytest.fixture
def coordinates(tmp_path):
    # Store source pixel indices directly as luma to measure subpixel error
    # after interpolation. Longitude runs left-to-right, latitude top-to-bottom.
    rows, cols = np.indices((360, 720))
    return [y4m(tmp_path / name, [plane]) for name, plane in (("x.y4m", cols), ("y.y4m", rows))]


def expected_coordinates(projection, fov, width, height):
    y, x = np.indices((height, width))
    u = (x + 0.5 - width / 2) / (width / 2)
    v = (y + 0.5 - height / 2) / (width / 2)
    half = np.radians(fov / 2)
    if projection == "panini":
        # Cylindrical Panini with unit projection distance.
        lon = 2 * np.arctan(u * np.tan(half / 2))
        down = np.arctan(v * np.tan(half / 2) * (1 + np.cos(lon)))
    else:
        radius = np.hypot(u, v)
        azimuth = np.arctan2(v, u)
        if projection == "rectilinear":
            angle = np.arctan(radius * np.tan(half))
        elif projection == "stereographic":
            angle = 2 * np.arctan(radius * np.tan(half / 2))
        else:
            angle = radius * half
        lon = np.arctan2(np.sin(angle) * np.cos(azimuth), np.cos(angle))
        down = np.arcsin(np.sin(angle) * np.sin(azimuth))
    # Backward rays on the center column can cross the ramp discontinuity
    # at ±180 degrees. The stored luma blends columns 719 and 0 there.
    longitude = np.interp(359.5 + 2 * np.degrees(lon), [-0.5, 0, 719, 719.5], [359.5, 0, 719, 359.5])
    return np.stack([longitude, (179.5 + 2 * np.degrees(down)).clip(0, 359)])


@pytest.mark.parametrize("projection,limit", PROJECTIONS.items())
def test_reprojection(coordinates, projection, limit):
    width, height = 83, 45
    for fov in (5, 90, limit):
        view = s.View(width, height, fov=fov, projection=projection, bits=16)
        actual = np.stack([frame.render(view)[..., 0] for frame in coordinates]) * (1023 / 65535)
        expected = expected_coordinates(projection, fov, width, height)
        errors = np.linalg.norm(actual - expected, axis=0)
        assert np.percentile(errors, 95) <= 0.5
        assert errors.max() <= 1
    for invalid in (4.99, limit + 0.01):
        with pytest.raises(ValueError):
            coordinates[0].render(s.View(11, 7, fov=invalid, projection=projection))


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_numbered_sphere_and_roll(tmp_path, projection):
    # Encode 36 longitude sectors and 18 latitude bands as unique 10-bit IDs.
    ids = np.arange(36 * 18).reshape(18, 36)
    ids[0, :] = 700
    ids[-1, :] = 701
    chart = ids.repeat(20, axis=0).repeat(20, axis=1)
    frame = y4m(tmp_path / "labels.y4m", [chart])
    for yaw in range(-175, 180, 10):
        for pitch, row in ((90, 0), (25, 6), (-35, 12), (-90, 17)):
            image = frame.render(s.View(1, 1, yaw=yaw, pitch=pitch, projection=projection, bits=16))
            assert round(float(image[0, 0, 0]) * 1023 / 65535) == ids[row, (yaw + 180) // 10]
    # At zero pitch/yaw a positive roll makes the camera's right point down.
    for roll, row in ((90, 12), (-90, 5)):
        image = frame.render(s.View(3, 3, fov=96, yaw=5, roll=roll, projection=projection, bits=16))
        assert round(float(image[1, 2, 0]) * 1023 / 65535) == ids[row, 18]


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_longitude_wrap(coordinates, projection):
    frame = coordinates[0]
    views = [s.View(101, 51, yaw=yaw, projection=projection, bits=16) for yaw in (-180, 180)]
    left, right = frame.render_views(views)
    # Halfway across the wrap, bilinear filtering averages columns 719 and 0.
    assert abs(float(left[25, 50, 0]) * 1023 / 65535 - 359.5) < 0.5
    np.testing.assert_array_equal(left, right)
