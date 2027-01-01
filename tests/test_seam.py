"""Known synthetic geometry at both lens seams. No physical camera qualification."""

import os
import shutil
import subprocess

import numpy as np
import pytest
import sisu360 as s

from fixtures_camera import append_camera


SIZE = 512
FOCAL = 960  # A 1920x1080 rectilinear view at 90 degrees horizontal FOV.
# fx, fy, principal point, rotation about the optical axis, radial distortion.
LENSES = [(186, 190, 252.25, 257.5, 2, .035), (195, 188, 258.5, 253.75, -3, .017)]
SLOPE = .42
POSITIONS = range(-40, 41, 10)


def calibration(fx, fy, cx, cy, roll, radial):
    return [1, fx, fy, cx, cy, 0, 0, 90-roll, 0, 0, 0, radial, 0, 0, 0, 0, 2*SIZE, SIZE, 0]


def chart_coordinates(sign, fx, fy, cx, cy, roll, radial):
    # Trace rays from sensor pixels. Invert r_d = r + k*r^3 and undo sensor roll.
    row, col = np.indices((SIZE, SIZE))
    u, v = (col - cx) / fx, (row - cy) / fy
    rd = r = np.hypot(u, v)
    for _ in range(5):
        r = r - (r + radial*r**3 - rd) / (1 + 3*radial*r**2)
    a = np.radians(roll)
    x = (u*np.cos(a) + v*np.sin(a)) / (1 + radial*r**2)
    y = (v*np.cos(a) - u*np.sin(a)) / (1 + radial*r**2)
    # Inverse stereographic rays. Rear faces backwards. Intersect each ray with
    # a plane perpendicular to +X or -X, then express its coordinates in pixels.
    right, down, forward = sign*2*x, 2*y, sign*(1 - r*r)
    side = np.sign(right)
    scale = FOCAL / np.maximum(np.abs(right), 1e-12)
    return -side*forward*scale, down*scale, side


@pytest.fixture(scope="module")
def chart(tmp_path_factory):
    path = tmp_path_factory.mktemp("seams") / "chart.y4m"
    sensors = [chart_coordinates(sign, *lens) for sign, lens in zip((1, -1), LENSES)]
    with path.open("wb") as file:
        file.write(f"YUV4MPEG2 W{2*SIZE} H{SIZE} F25:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n".encode())

        def write(images):
            y = np.rint(32 + 180*np.hstack(images)).astype(np.uint8)
            file.write(b"FRAME\n" + y.tobytes() + bytes([128]) * SIZE**2)

        # Distant lines have opposite slopes in the two views.
        write([np.exp(-.5*((y - side*SLOPE*x)/14)**2) for x, y, side in sensors])
        for pos in POSITIONS:
            write([np.exp(-.5*((x - side*pos)**2 + (y - pos/4)**2)/8**2)
                   for x, y, side in sensors])
        # The near target has 20 px of horizontal disparity between lens centers.
        # Illuminate one lens at a time to measure each line through the blend.
        for index, (x, y, side) in enumerate(sensors):
            shift = 10 if index == 0 else -10
            images = [np.zeros_like(x), np.zeros_like(x)]
            images[index] = np.exp(-.5*((y - SLOPE*(side*x - shift))/8)**2)
            write(images)

    return path


def calibrated(path):
    front, rear = (calibration(*lens) for lens in LENSES)
    return append_camera(path, {54: "_".join(map(str, [2] + front + rear))}, side=SIZE)


@pytest.fixture(scope="module")
def frames(chart):
    path = calibrated(shutil.copyfile(chart, chart.with_name("calibrated.y4m")))
    with s.open(path, lens="bare", backend="cpu") as source:
        count = 1 + len(POSITIONS) + 2
        decoded = [source.next() for _ in range(count)]
        assert [f.pts for f in decoded] == list(range(count))
        assert source.decoded == count
    return decoded


def render_pair(frame, mode, width, height):
    # Small moving crops retain exactly the same focal length as the full view.
    fov = np.degrees(2*np.arctan(width / (2*FOCAL)))
    views = [s.View(width, height, yaw=90*side, fov=fov, bits=16, interpolation=mode)
             for side in (-1, 1)]
    images = frame.render_views(views)
    assert [im.shape for im in images] == [(height, width, 3)] * 2
    return images


def coordinates(n):
    # The view center falls between the two middle pixels.
    return np.arange(n) + .5 - n/2


def centroid(profile):
    mass = profile.sum(axis=0)
    assert np.all(mass > 0)
    return coordinates(len(profile)) @ profile / mass


def weights(image):
    assert image.min() > 0  # The entire chart, including the background, is lit.
    return np.maximum(image[..., 0].astype(float)/257 - 32, 0)


@pytest.mark.parametrize("mode", ["bilinear", "cubic", "bilinear_2x2"])
def test_distant_line(frames, mode):
    images = render_pair(frames[0], mode, 1920, 1080)
    x = coordinates(1920)
    for side, image in zip((-1, 1), images):
        residual = centroid(weights(image)) - side*SLOPE*x
        assert np.percentile(np.abs(residual), 95) <= .5
        # Remove the known slope before measuring the largest vertical shift
        # between any two columns in the central 10% of the view.
        assert np.ptp(residual[np.abs(x) < 96]) <= 2


@pytest.mark.parametrize("mode", ["bilinear", "cubic", "bilinear_2x2"])
def test_moving_target(frames, mode):
    for frame, pos in zip(frames[1:-2], POSITIONS, strict=True):
        for side, image in zip((-1, 1), render_pair(frame, mode, 192, 112)):
            w = weights(image)
            profiles = (w.sum(axis=0), w.sum(axis=1))
            point = np.array([centroid(p) for p in profiles])
            assert np.linalg.norm(point - [side*pos, pos/4]) <= .5
            # A symmetric double image could preserve the centroid. Check the
            # second moment about the measured center along each axis as well.
            for profile, center in zip(profiles, point):
                offset = coordinates(len(profile)) - center
                sigma = np.sqrt(np.average(offset**2, weights=profile))
                assert abs(sigma - 8) <= .5


@pytest.mark.parametrize("mode", ["bilinear", "cubic", "bilinear_2x2"])
def test_known_parallax(frames, mode):
    # A horizontal shift of 20 px on these slanted lines produces 8.4 px of
    # vertical separation. Measure both signals in the central four columns.
    centers = []
    for frame in frames[-2:]:
        pair = render_pair(frame, mode, 192, 112)
        centers.append([centroid(weights(im)[:, 94:98]) for im in pair])
    disparity = (np.array(centers[1]) - centers[0]) / SLOPE
    np.testing.assert_allclose(disparity, 20, atol=.5, rtol=0)


@pytest.fixture(scope="module")
def hevc_chart(chart):
    # NVDEC needs a compressed input. Keep the CPU oracle on the original Y4M.
    encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"])
    if b"libx265 " in encoders:
        codec = ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params",
                 "lossless=1:pools=2:bframes=0:log-level=error"]
    elif b"libkvazaar " in encoders:
        codec = ["-c:v", "libkvazaar", "-kvazaar-params",
                 "preset=ultrafast,lossless=1,threads=2,gop=0"]
    else:
        pytest.skip("Synthetic CUDA seam check needs a lossless HEVC encoder")
    path = chart.with_suffix(".mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", chart, "-frames:v",
                    str(len(POSITIONS) + 3), *codec, "-color_range", "pc", "-bsf:v",
                    "hevc_metadata=video_full_range_flag=1", "-video_track_timescale", "25", path],
                   check=True)
    return calibrated(path)


@pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")
@pytest.mark.parametrize("mode", ["bilinear", "cubic", "bilinear_2x2"])
def test_cuda_matches_chart(hevc_chart, frames, mode):
    with s.open(hevc_chart, lens="bare", backend="cuda") as source:
        for i, cpu_frame in enumerate(frames):
            device_frame = source.next()
            assert device_frame.pts == cpu_frame.pts
            size = (1920, 1080) if i == 0 else (192, 112)
            expected = render_pair(cpu_frame, mode, *size)
            actual = render_pair(device_frame, mode, *size)
            for image, reference in zip(actual, expected, strict=True):
                # An 8-bit source code spans 257 levels in the 16-bit output.
                assert image.min() > 0
                error = np.abs(image.astype(np.int32) - reference)
                assert error.max() <= 257
                assert np.percentile(error, 99) <= 1
        assert source.next() is None
        assert source.decoded == len(frames) and source.downloads == 0
