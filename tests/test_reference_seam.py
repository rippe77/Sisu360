"""The experimental seam belongs to a source picture, independent of the view."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import subprocess

import numpy as np
import pytest
import sisu360 as s

from fixtures_camera import append_camera
from fixtures_h264 import fixture_encoder
import seam_scene as scene
from sphere import sphere
from test_lens import lens, packed
from test_time import encode, inspect_frames


def calibrated(path, order=1, focal=48):
    lens = [1, focal, focal, 64, 64, 0, 0, 90] + [0] * 8 + [256, 128, 0]
    return append_camera(path, {54: "_".join(map(str, [2] + lens * 2)), 80: order}, side=128)


def clip(tmp_path, count=18, *, focal=48, indices=None, fps=24):
    # The geometry is constant. A step change in the two lens levels exposes
    # the complete temporal history on either side of the centre pixel.
    path = tmp_path / "history.y4m"
    side = 128
    with path.open("wb") as file:
        file.write(f"YUV4MPEG2 W256 H128 F{fps}:1 Ip A1:1 C420mpeg2 XCOLORRANGE=LIMITED\n".encode())
        for i in range(count) if indices is None else indices:
            y = [80, 160] if i < 2 else [160, 80] if i < 12 else [96, 128]
            row = bytes([y[0]]) * side + bytes([y[1]]) * side
            file.write(b"FRAME\n" + row * side + bytes([128]) * side**2)
    return calibrated(path, focal=focal), fps


def test_selected_seam_history_uses_request_order(tmp_path):
    indices = [0, 8, 2, 12, 12]
    path, _ = clip(tmp_path)
    control = tmp_path / "control"
    control.mkdir()
    # Playback at four FPS uses the same one-frame settling as the fork's stills.
    selected, _ = clip(control, indices=indices, fps=4)
    options = dict(lens="bare", seam="reframe")
    with s.open(selected, **options) as source:
        expected = [source.next()._seam() for _ in indices]
    with s.open(path, seam_history="selected", **options) as source:
        assert source.info.seam_history == "selected"
        for index, (pts, seam) in enumerate(zip(indices, expected, strict=True)):
            frame = source.seek_pts(pts)
            assert frame.pts == pts and source.seam_updates == index + 1
            np.testing.assert_array_equal(frame._seam(), seam)
    assert not np.array_equal(expected[0], expected[1])
    with pytest.raises(ValueError, match="selected seam history"):
        s.open(path, seam_history="selected", seam_reset_pts=0, **options)
    with pytest.raises(ValueError, match="selected seam history"):
        s.open(path, seam_history="selected")


@pytest.mark.parametrize("depth", [8, 10])
def test_source_digest_uses_both_lenses_and_interleaved_chroma(tmp_path, depth):
    path = tmp_path / "ramp.y4m"
    y = (np.arange(256*128).reshape(128, 256) * 13 + 19) % (1 << depth)
    cb, cr = y[1::2, ::2], y[::2, 1::2]
    chroma = "420p10" if depth == 10 else "420mpeg2"
    dtype = "<u2" if depth == 10 else "u1"
    path.write_bytes(f"YUV4MPEG2 W256 H128 F24:1 Ip A1:1 C{chroma} XCOLORRANGE=LIMITED\nFRAME\n".encode()
                     + b"".join(p.astype(dtype).tobytes() for p in (y, cb, cr)))
    with s.open(calibrated(path), lens="bare") as src:
        frame = src.next()

    def digest(y, u, v):
        pairs = np.stack([u, v], axis=-1).reshape(64, 256)
        p010 = (np.vstack([y, pairs]) << (16 - depth)).astype("<u2")
        return hashlib.sha256(p010).digest()

    assert frame._matches_source(digest(y, cb, cr))
    assert not frame._matches_source(digest(y, cr, cb))
    for column in (0, 255):
        changed = y.copy()
        changed[-1, column] ^= 1
        assert not frame._matches_source(digest(changed, cb, cr))
    with pytest.raises(ValueError, match="digest"):
        frame._matches_source(b"short")


@pytest.mark.parametrize("order", [1, 2])
def test_source_digest_uses_logical_lens_order(tmp_path, order):
    path = encode(tmp_path / "input", "two.mp4",
                  "-f", "lavfi", "-i", "color=black:s=128x128:r=24:d=0.1",
                  "-f", "lavfi", "-i", "color=white:s=128x128:r=24:d=0.1",
                  "-map", "0:v", "-map", "1:v", "-c:v", "mpeg4")
    with s.open(calibrated(path, order), lens="bare") as src:
        frame = src.next()
    levels = [235, 16] if order == 1 else [16, 235]
    packed_y = np.tile(np.repeat(levels, 128), (128, 1))
    uv = np.full((64, 256), 128)
    for data, match in [(packed_y, True), (packed_y[:, ::-1], False)]:
        digest = hashlib.sha256((np.vstack([data, uv]) << 8).astype("<u2")).digest()
        assert frame._matches_source(digest) == match


def test_source_digest_converts_full_range(tmp_path):
    frame = packed(tmp_path, lens(48), lens(48))
    # FFmpeg's full-to-TV 8-bit to 10-bit ramp maps 0 to 64 and 200 to 749.
    y = np.tile(np.repeat([64, 749], 128), (128, 1))
    uv = np.full((64, 256), 512)
    digest = hashlib.sha256((np.vstack([y, uv]) << 6).astype("<u2")).digest()
    assert frame._matches_source(digest)


def test_history_and_retention(tmp_path):
    path, fps = clip(tmp_path)
    view = s.View(81, 11, yaw=90, fov=40, bits=16)
    options = dict(lens="bare", seam="reframe")
    assert s.inspect(path, **options).seam == "reframe"
    with s.open(path, **options) as src:
        frames = [src.next() for _ in range(18)]
        assert src.decoded == 18
        expected = [frame.render(view) for frame in frames]
        assert src.decoded == 18
        assert src.seam_updates == 18
        first = frames[0]._seam()
        assert first.shape == (120, 5)
        np.testing.assert_array_equal(first[:, 0], 3)
        np.testing.assert_array_equal(first[:, 2], -80 * 256)
        np.testing.assert_allclose(frames[2]._seam()[:, 2], (-80 + 160/6) * 256, atol=.002)
        first.fill(0)
        np.testing.assert_array_equal(frames[0]._seam()[:, 2], -80 * 256)
        assert src.info.seam == "reframe"
        # All first-frame brightness corrections are equal. A new picture,
        # including one with identical content, contributes exactly once.
        np.testing.assert_array_equal(expected[0], expected[1])
        assert np.all(np.diff([int(image[5, 35, 0]) for image in expected[2:12]]) < 0)
        for i in [3, 10, 4, 4, 2, 0, 16, 5]:
            frame = src.seek_pts(i)
            assert frame.pts == i
            np.testing.assert_array_equal(frame.render(view), expected[i])
            np.testing.assert_array_equal(src.seek((i + .5)/fps).render(view), expected[i])
            np.testing.assert_array_equal(src.next().render(view), expected[i+1])
        assert src.seam_updates == 18
        # The trailer is outside the Y4M video. A failed read must not leave
        # either a half-updated seam or a partially usable picture.
        assert src.seek_pts(17).pts == 17
        with pytest.raises(RuntimeError):
            src.next()
        assert src.next() is None
        np.testing.assert_array_equal(src.seek_pts(10).render(view), expected[10])
    with s.open(path, **options) as fresh:
        np.testing.assert_array_equal(fresh.seek_pts(15).render(view), expected[15])
    with s.open(path, **options) as fresh:
        held = fresh.seek_pts(0)
        assert (fresh.seeks, fresh.decoded, fresh.seam_updates) == (1, 1, 1)
        np.testing.assert_array_equal(fresh.seek_pts(held.pts).render(view), expected[0])
        assert (fresh.seeks, fresh.decoded, fresh.seam_updates) == (1, 1, 1)
        np.testing.assert_array_equal(fresh.next().render(view), expected[1])
        assert (fresh.seeks, fresh.decoded, fresh.seam_updates) == (1, 2, 2)
    views = [s.View(128, 96, yaw=yaw) for yaw in (0, 90, 180, -90)]
    saved = frames[2].render_views(views)
    with ThreadPoolExecutor(4) as pool:
        for k, image in enumerate(pool.map(frames[2].render, list(reversed(views)) * 2)):
            np.testing.assert_array_equal(image, saved[3 - k % 4])
    np.testing.assert_array_equal(frames[2].render(view), expected[2])


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("mode", ["cubic", "reframe"])
def test_corrected_plane(tmp_path, side, mode):
    path = scene.write_y4m(tmp_path / "near.y4m", "near", seam=side, frames=[4])
    view = s.View(640, 360, yaw=90 * side, fov=50, interpolation=mode)
    with s.open(path, lens="bare", seam="reframe") as src:
        frame = src.next()
        result = frame.render(view)
    assert scene.band_ssim(scene.ideal("near", 4), result[..., 0]) > .97
    # A corrected view should leave the unblended diagnostic available.
    with s.open(path, lens="bare") as src:
        fixed = src.next()
    if mode == "cubic":
        np.testing.assert_array_equal(fixed._lens_samples(view), frame._lens_samples(view))
    else:
        with pytest.raises(ValueError, match="single-ray"):
            frame._lens_samples(view)
        with pytest.raises(ValueError, match="requires"):
            fixed.render(view)


def test_cell_corner_coordinates_and_camera_aim(tmp_path):
    # The visible lens sees a striped sensor. At selected grid corners a
    # float-only projection chooses a different subpixel phase. Neither the
    # seam nor the row poses contribute to these camera-relative rays.
    path = tmp_path / "stripes.y4m"
    y = np.tile([16, 235], (128, 128)).astype(np.uint8)
    path.write_bytes(b"YUV4MPEG2 W256 H128 F24:1 Ip A1:1 C420mpeg2 XCOLORRANGE=LIMITED\nFRAME\n"
                     + y.tobytes() + bytes([128]) * 128**2)
    focal = 58.9120732
    with s.open(calibrated(path, focal=focal), lens="bare", seam="reframe") as src:
        frame = src.next()
    width = 369
    yaw, fov = 357.67349, 274.321
    view = s.View(width, 17, yaw=yaw, fov=fov, projection="stereographic",
                  interpolation="reframe", bits=16)
    image = frame.render(view)
    x = np.arange(144, 225, 8)
    theta = np.radians(yaw) + 2*np.arctan(2*(x - (width-1)/2)*np.tan(np.radians(fov/4))/width)
    assert np.abs(theta - 2*np.pi).max() < np.pi/2 - .4363
    col = (64 + focal*np.tan(theta/2)).astype(np.float32).astype(np.float64)
    phase = col % 1
    level = phase**2 * (3 - 2*phase)
    expected = 65535 * np.where((col // 1) % 2, 1 - level, level)
    np.testing.assert_allclose(image[8, x, 0], expected, atol=.53, rtol=0)
    angle = np.radians(yaw)
    turn = [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
    np.testing.assert_allclose(frame._poses(view), np.broadcast_to(turn, (2, 17, 3, 3)),
                               atol=2e-14, rtol=0)


@pytest.mark.parametrize("full", [False, True])
def test_planar_byte_filter_matches_expanded_levels(tmp_path, full):
    # Compare every pixel of partial cells, including the seam and both
    # single-lens paths, against the general 10-bit sampling path.
    y, x = np.indices((128, 256))
    planes = [(x * 19 + y * 31 + 17) % 256, (x[::2, ::2] + y[::2, ::2] * 17) % 256,
              (x[::2, ::2] * 43 + y[::2, ::2] + 77) % 256]
    expanded = [p * 4 for p in planes]
    if full:
        expanded = [64 + (p * slope + bias) // 8192 for p, slope, bias in
                    zip(expanded, (7015, 7175, 7175), (4064, 4228, 4228), strict=True)]

    def picture(values, depth, range_name):
        path = tmp_path / f"ramp-{depth}.y4m"
        chroma, dtype = ("420mpeg2", "u1") if depth == 8 else ("420p10", "<u2")
        header = f"YUV4MPEG2 W256 H128 F24:1 Ip A1:1 C{chroma} XCOLORRANGE={range_name}\nFRAME\n"
        path.write_bytes(header.encode() + b"".join(p.astype(dtype).tobytes() for p in values))
        with s.open(calibrated(path), lens="bare", seam="reframe") as source:
            return source.next()

    byte = picture(planes, 8, "FULL" if full else "LIMITED")
    wide = picture(expanded, 10, "LIMITED")
    for bits in (8, 16):
        views = [s.View(269, 113, yaw=yaw, pitch=5, fov=125, bits=bits,
                        interpolation="reframe") for yaw in (70, 89, 107)]
        np.testing.assert_array_equal(byte.render(views[1]), wide.render(views[1]))
        np.testing.assert_array_equal(byte.render_exposure(views), wide.render_exposure(views))


def test_reference_p010_filter_and_channel_rounding(tmp_path):
    # At cell vertices the exact lens position is known independently.
    # Restrict the FOV to the front lens, outside the seam fade.
    y, x = np.indices((128, 256))
    luma = (64 + (x*29 + y*432 + x*y*17) % 876).astype("<u2")
    cb = (64 + (x[::2, ::2]*131 + y[::2, ::2]*89) % 896).astype("<u2")
    cr = (64 + (x[::2, ::2]*71 + y[::2, ::2]*217) % 896).astype("<u2")
    path = tmp_path / "colours.y4m"
    path.write_bytes(b"YUV4MPEG2 W256 H128 F24:1 Ip A1:1 C420p10 XCOLORRANGE=LIMITED\nFRAME\n"
                     + luma.tobytes() + cb.tobytes() + cr.tobytes())
    with s.open(calibrated(path, focal=58), lens="bare", seam="reframe") as source:
        frame = source.next()
    w = 257
    py, px = np.mgrid[-128:129:8, -128:129:8]
    focal = (w / 2) / np.tan(np.radians(28))
    scale = 58 / (np.sqrt(px**2 + py**2 + focal**2) + focal)
    u, v = [(64 + t * scale).astype(np.float32) for t in (px, py)]

    # Reference Catmull-Rom weights. Sample columns vertically before reducing across.
    def taps(a):
        t = a - np.trunc(a)
        return (((1 - .5*t)*t - .5)*t, (1.5*t - 2.5)*t*t + 1,
                ((2 - 1.5*t)*t + .5)*t, (.5*t - .5)*t*t)

    col, row = u.astype(int), v.astype(int)
    a, b = taps(u), taps(v)
    y = luma.astype(np.float32)*64
    light = sum(a[i] * sum(b[k] * y[row+k-1, col+i-1] for k in range(4)) for i in range(4))

    def chroma(plane):
        xx, yy = u * .5, v * .5 - .25
        ix, iy = xx.astype(int), yy.astype(int)
        data = plane.astype(np.float32)*64

        def at(x):
            return data[iy, x] + (data[iy+1, x] - data[iy, x]) * (yy - np.trunc(yy))
        return at(ix) + (at(ix+1) - at(ix)) * (xx - np.trunc(xx))

    y = (light - 4096) / 56064
    b = (chroma(cb) - 32768) / 57344
    r = (chroma(cr) - 32768) / 57344
    channels = [y + 1.8556*b, y - .187324*b - .468124*r, y + 1.5748*r]
    rgb = np.stack(channels, axis=-1).clip(0, 1)
    expected = (rgb * 65535 + .5).astype(np.uint16)
    for bits in (8, 16):
        view = s.View(w, w, fov=56, interpolation="reframe", bits=bits)
        codes = expected
        if bits == 8:
            codes = ((expected.astype(np.uint32) + 128) // 257).astype(np.uint8)
        np.testing.assert_array_equal(frame.render(view)[::8, ::8], codes)


def test_cell_interpolation(tmp_path):
    # Interpolate weight and colour separately between corners. The last
    # partial cell must use the next grid point outside the picture.
    path, _ = clip(tmp_path)
    with s.open(path, lens="bare", seam="reframe") as src:
        frame = src.seek_pts(2)
    view = s.View(83, 13, yaw=90, fov=40, bits=16, interpolation="reframe")
    image = frame.render(view)

    def smooth(x):
        x = np.clip(x, 0, 1)
        return x*x*(3-2*x)

    y, x = np.mgrid[:17:8, :89:8]
    scale = np.tan(np.deg2rad(20)) / 41.5
    right, down = (x - 41)*scale, (y - 6)*scale
    angle = np.arcsin(-right / np.sqrt(1 + right**2 + down**2))
    yy, xx = np.mgrid[:13, :83] / 8
    a, b = yy.astype(int), xx.astype(int)
    fy, fx = yy - a, xx - b

    def sample(z):
        return ((1-fx) * ((1-fy)*z[a, b] + fy*z[a+1, b]) +
                fx * ((1-fy)*z[a, b+1] + fy*z[a+1, b+1]))

    front = sample(smooth((angle + .0349)/.0698))
    shift = sample((80 - 160/6)*.5*(1-smooth(abs(angle)/.4363)))
    expected = ((160 + shift)*front + (80 - shift)*(1-front) - 16) * 65535 / 219
    np.testing.assert_allclose(image[..., 0], expected, atol=.6, rtol=0)
    np.testing.assert_array_equal(image[..., 0], image[..., 2])
    assert not np.array_equal(image, frame.render(s.View(83, 13, yaw=90, fov=40, bits=16,
                                                          interpolation="cubic")))
    np.testing.assert_array_equal(image, frame.render(view))


@pytest.mark.parametrize("side", [-1, 1])
def test_zero_weight_corner_outside_sensor(tmp_path, side):
    # One equatorial cell starts at 90 degrees. Its far front-lens
    # coordinate is outside the sensor and has zero weight. The first
    # three inner samples still fall on both sensors. The other four
    # blend a clamped front sample with a covered rear sample.
    path, _ = clip(tmp_path, count=3, focal=60)
    with s.open(path, lens="bare", seam="reframe") as src:
        frame = src.seek_pts(2)
    view = s.View(641, 33, yaw=90*side, fov=260, projection="stereographic",
                  interpolation="reframe", bits=16)
    strip = frame.render(view)[16, 320 + side*np.arange(8), 0]
    theta = 2*np.arctan(2*np.arange(9)*np.tan(np.deg2rad(65))/641)
    distance = 60*np.tan(np.pi/4 + theta/2)
    assert distance[3] < 64 < distance[5] < distance[8]
    t = np.arange(8) / 8
    front = .5*(1-t)
    fade = theta[8] / .4363
    shift = (80 - 160/6)*.5*(1 - t*fade**2*(3 - 2*fade))
    expected = ((160 + shift)*front + (80 - shift)*(1-front) - 16)*65535/219
    np.testing.assert_allclose(strip, expected, atol=.6, rtol=0)


@pytest.mark.parametrize("mirror", [.5, 2.])
def test_zero_weight_corner_beyond_tangent(tmp_path, mirror):
    # The grid point at x=40 is more than 120 degrees from the front
    # axis. Its zero weight and finite position both enter interpolation.
    # The rear sensor covers the strip, even past the front tangent.
    packed(tmp_path, lens(20, mirror), lens(20, mirror))
    with s.open(tmp_path / "packed.y4m", lens="bare", seam="reframe") as src:
        frame = src.next()
    view = s.View(65, 17, yaw=90, fov=260, projection="stereographic",
                  interpolation="reframe", bits=16)
    strip = frame.render(view)[8, 32:40, 0]
    theta = 2*np.arctan(16*np.tan(np.deg2rad(65))/65)
    assert theta > np.pi/6
    # Full-range 0 and 200 map to limited 64 and 749. The seam's colour
    # shift fades from half the difference at x=32 to zero at x=40.
    t = np.arange(8)/8
    front = .5*(1-t)
    shift = (749-64)*front
    expected = (shift*front + (749-64-shift)*(1-front))*65535/876
    np.testing.assert_allclose(strip, expected, atol=.6, rtol=0)


def test_incomplete_cell_coverage(tmp_path):
    packed(tmp_path, lens(72), lens(72))
    with s.open(tmp_path / "packed.y4m", lens="bare", seam="reframe") as src:
        frame = src.next()
    with pytest.raises(ValueError, match="uncovered ray"):
        frame.render(s.View(83, 13, yaw=90, fov=40, interpolation="reframe"))
    assert frame.render(s.View(1, 1, interpolation="reframe")).shape == (1, 1, 3)


def test_seam_rejections(tmp_path):
    path, _ = clip(tmp_path)
    other = tmp_path / "sphere.y4m"
    sphere(other)
    for action in (s.open, s.inspect):
        with pytest.raises(ValueError, match="seam"):
            action(path, lens="bare", seam="unknown")
        with pytest.raises(ValueError, match="explicit"):
            action(path, seam="reframe")
        with pytest.raises(ValueError, match="seam"):
            action(other, layout="equirect", seam="reframe", lens="bare")
    with s.open(path) as src:
        assert src.info.seam == "fixed"
        with pytest.raises(ValueError, match="no reference seam"):
            src.next()._seam()
        assert src.seam_updates == 0


@pytest.mark.parametrize("fifth_radial", [0., .008])
def test_factory_grid_and_chroma(tmp_path, fifth_radial):
    # Flat luma forces zero disparity. The two independent chroma ramps
    # reveal which UV pair the solver read for each 2x2 luma block.
    path = tmp_path / "geometry.y4m"
    y, x = np.indices((64, 128))
    cb = (20 + (31*x + 7*y) % 211).astype(np.uint8)
    cr = (24 + (3*x + 13*y) % 205).astype(np.uint8)
    path.write_bytes(b"YUV4MPEG2 W256 H128 F24:1 Ip A1:1 C420mpeg2 XCOLORRANGE=LIMITED\nFRAME\n"
                     + bytes([128]) * 256*128 + cb.tobytes() + cr.tobytes())
    d = [.015, -.002, .004, .001, fifth_radial, .007, -.006, .002, .003,
         -.003, .002, .005, -.004]
    front = [1.01, 124, 126, 202.32, 196.87, .3, -.7, 89.2, 0, 0, 0, *d, 800, 390, 0]
    rear = [1.04, 127, 123, 598.67, 193.27, -.5, .2, 91.2, 0, 0, 0, *d, 800, 390, 0]
    append_camera(path, {54: None, 111: "_".join(map(str, [2, *front, *rear]))}, side=360)

    angle = ((np.arange(480) + .5)/4 - .5) * np.pi/60
    elevation = np.arange(-14, 15)[:, None] * .0024
    a = np.cos(elevation) * np.cos(angle)
    b = np.cos(elevation) * np.sin(angle)
    c = np.sin(elevation)
    difference = np.zeros((2, 120))
    for k, lens in enumerate((front, rear)):
        pitch, yaw, roll = np.radians([lens[5], lens[6] + 180*k, 90 - lens[7]])
        u, v, w = np.cos(yaw)*a + np.sin(yaw)*c, b, np.cos(yaw)*c - np.sin(yaw)*a
        v, w = np.cos(pitch)*v - np.sin(pitch)*w, np.sin(pitch)*v + np.cos(pitch)*w
        u, v = np.cos(roll)*u - np.sin(roll)*v, np.sin(roll)*u + np.cos(roll)*v
        u, v = u / (w + lens[0]), v / (w + lens[0])
        r = u*u + v*v
        factor = 1 + sum(coef*r**(i+1) for i, coef in enumerate(d[:5]))
        tx, ty = d[5] + d[7]*r, d[6] + d[8]*r
        pu = factor*u + (r + 2*u*u)*tx + 2*u*v*ty + d[9]*r + d[11]*r*r
        pv = factor*v + (r + 2*v*v)*ty + 2*u*v*tx + d[10]*r + d[12]*r*r
        px = (pu*lens[1] + lens[3] % 400 - 20) * 128/360
        py = (pv*lens[2] + lens[4] - 15) * 128/360
        ix, iy = [(q.astype(np.float32) + .5).clip(0, 127).astype(int)//2 for q in (px, py)]
        for i, plane in enumerate((cb, cr)):
            values = plane[iy, ix + k*64].reshape(29, 120, 4)
            difference[i] += (1-2*k) * values.mean(axis=(0, 2)) * 256
    expected = sum(np.roll(difference, j, axis=1)*(4-abs(j))/16 for j in range(-3, 4))
    with s.open(path, lens="bare", seam="reframe") as src:
        bins = src.next()._seam()
    np.testing.assert_array_equal(bins[:, 0], 3)
    np.testing.assert_allclose(bins[:, 3:], expected.T, atol=.002)


def test_clip_reset_matches_a_fresh_history_and_preserves_earlier_frames(tmp_path):
    path, fps = clip(tmp_path, count=141)
    options = dict(lens="bare", seam="reframe")
    view = s.View(81, 11, yaw=90, fov=40, bits=16, interpolation="reframe")
    with s.open(path, **options) as stream:
        before = [stream.next() for _ in range(3)]
        assert stream.info.seam_reset_pts is None
    with s.open(path, seam_reset_pts=2, **options) as src:
        assert src.info.seam_reset_pts == s.inspect(path, seam_reset_pts=2, **options).seam_reset_pts == 2
        reset = src.seek_pts(2)
        assert reset.pts == 2 and src.seam_updates == 1
        np.testing.assert_array_equal(reset._seam()[:, 2], 80 * 256)
        assert not np.array_equal(reset._seam(), before[2]._seam())
        first = reset.render(view)
        for i in range(3, 12):
            np.testing.assert_array_equal(src.next().render(view), first)
        # A new exposure step after the reset must still have recursive history.
        following = src.next()._seam()
        np.testing.assert_allclose(following[:, 2], (80 - 112/6) * 256, atol=.002)
        last = src.seek_pts(140)._seam()
        assert src.seam_updates == 139
        # After eviction, replay starts at the reset, even after a backward seek.
        np.testing.assert_array_equal(src.seek_pts(1)._seam(), before[1]._seam())
        np.testing.assert_array_equal(src.next().render(view), first)
        updates = src.seam_updates
        np.testing.assert_array_equal(src.seek(12.5/fps)._seam(), following)
        assert 10 <= src.seam_updates - updates <= 11
        np.testing.assert_array_equal(src.seek_pts(140)._seam(), last)
    np.testing.assert_array_equal(reset.render(view), first)
    with s.open(path, seam_reset_pts=2, **options) as src:
        np.testing.assert_array_equal(src.next()._seam(), before[0]._seam())
        np.testing.assert_array_equal(src.next()._seam(), before[1]._seam())
        np.testing.assert_array_equal(src.next().render(view), first)
        np.testing.assert_array_equal(src.seek_pts(12)._seam(), following)


def test_invalid_resets(tmp_path):
    path, _ = clip(tmp_path)
    for fn in s.inspect, s.open:
        with pytest.raises(ValueError, match="requires"):
            fn(path, lens="bare", seam_reset_pts=0)
        with pytest.raises(ValueError, match="outside"):
            fn(path, lens="bare", seam="reframe", seam_reset_pts=-1)


def test_eviction(tmp_path):
    path, _ = clip(tmp_path, count=134)
    with s.open(path, lens="bare", seam="reframe") as src:
        early = src.seek_pts(2)
        expected = early._seam()
        last = src.seek_pts(133)._seam()
        assert src.seam_updates == 134
        np.testing.assert_array_equal(src.seek_pts(2)._seam(), expected)
        assert src.seam_updates > 134
        np.testing.assert_array_equal(src.seek_pts(133)._seam(), last)
    np.testing.assert_array_equal(early._seam(), expected)


def test_variable_rate_lookahead(tmp_path):
    path = encode(tmp_path / "input", "clock.mp4", "-f", "lavfi", "-i",
                  "testsrc2=s=256x128:r=25:d=1", "-vf", r"select=not(eq(mod(n\,4)\,2))",
                  "-fps_mode", "vfr", "-c:v", "mpeg4", "-bf", 2, "-g", 6,
                  "-video_track_timescale", 1000)
    pts = [row["pts"] for row in inspect_frames(path)["frames"]]
    assert len(set(np.diff(pts))) > 1
    calibrated(path)
    options = dict(lens="bare", seam="reframe")
    with s.open(path, **options) as stream:
        expected = [stream.next()._seam() for _ in pts]
    with s.open(path, **options) as src:
        # No retained frames. The last seam and the buffered next picture
        # suffice to continue the timeline across exact and in-between ticks.
        assert src.seek_pts(pts[0]).pts == pts[0]
        for i in (2, 4, 7, 9):
            held = src.seek_pts(pts[i+1]-1)
            assert held.pts == pts[i]
            np.testing.assert_array_equal(held._seam(), expected[i])
            del held
            assert (src.seeks, src.decoded, src.seam_updates) == (1, i+2, i+1)
        following = src.seek_pts(pts[10])
        np.testing.assert_array_equal(following._seam(), expected[10])
        assert (src.seeks, src.decoded, src.seam_updates) == (1, 11, 11)
        # Another tick in the same picture still has to select the floor.
        assert src.seek_pts(pts[10]+1).pts == pts[10]
        np.testing.assert_array_equal(src.next()._seam(), expected[11])
        np.testing.assert_array_equal(src.seek_pts(pts[1])._seam(), expected[1])
    with s.open(path, **options) as src:
        for i in (9, 2, 12, 0, 8, 1, 9):
            held = src.seek_pts(pts[i+1]-1)
            assert held.pts == pts[i]
            np.testing.assert_array_equal(held._seam(), expected[i])
            following = src.next()
            assert following.pts == pts[i+1]
            np.testing.assert_array_equal(following._seam(), expected[i+1])

    with s.open(path, seam_reset_pts=pts[7], **options) as src:
        assert src.seek_pts(pts[8]-1).pts == pts[7]
        assert src.seam_updates == 1 and src.next().pts == pts[8]
        np.testing.assert_array_equal(src.seek_pts(pts[7]-1)._seam(), expected[6])
        assert src.next().pts == pts[7]
    with s.open(path, seam_reset_pts=pts[7]+1, **options) as src:
        # Covering an arbitrary tick is not proof of an exact clip origin.
        with pytest.raises(ValueError, match="exact"):
            src.seek_pts(pts[9])
        assert src.next() is None
        assert src.seek_pts(pts[7]).pts == pts[7]
        with pytest.raises(ValueError, match="exact"):
            src.next()
        assert src.next() is None
        np.testing.assert_array_equal(src.seek_pts(pts[5])._seam(), expected[5])
    with pytest.raises(ValueError, match="outside"):
        s.open(path, seam_reset_pts=pts[-1]+1000, **options)


@pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")
def test_cuda_overlap(tmp_path):
    path = tmp_path / "overlap.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                    "testsrc2=s=256x128:r=25", "-frames:v", "6", "-c:v", fixture_encoder(),
                    "-pix_fmt", "yuv420p", "-video_track_timescale", "1000", path], check=True)
    calibrated(path)
    options = dict(lens="bare", seam="reframe")
    views = [(mode, s.View(160, 90, yaw=yaw, interpolation=mode, bits=depth))
             for yaw in (-90, 90) for mode in ("bilinear", "cubic", "bilinear_2x2", "reframe")
             for depth in (8, 16)]
    with (s.open(path, backend="nvdec", **options) as host,
          s.open(path, backend="cuda", **options) as device):
        for tick in (80, 40, 199, 0, 200):
            a, b = host.seek_pts(tick), device.seek_pts(tick)
            assert a.pts == b.pts == tick//40*40
            np.testing.assert_array_equal(a._seam(), b._seam())
            for mode, view in views:
                expected, actual = a.render(view), b.render(view)
                assert expected.dtype == actual.dtype
                if mode == "reframe":
                    np.testing.assert_array_equal(actual, expected)
                delta = np.abs(expected.astype(np.int32) - actual)
                assert delta.max() <= (1 if expected.dtype == np.uint8 else 257)
                assert np.percentile(delta, 99) <= 1
        assert host.seam_updates == device.seam_updates == 6
        # Partial cells at both depths. The larger grid also crosses the
        # 16 MiB strip boundary while accumulating all 64 shutter samples.
        for width, height, bits in ((87, 19, 8), (641, 571, 16)):
            samples = [s.View(width, height, yaw=60 + i, pitch=i/4, roll=-i/3, fov=50 + i,
                              interpolation="reframe", bits=bits) for i in range(64)]
            np.testing.assert_array_equal(a.render_exposure(samples), b.render_exposure(samples))
        assert host.seam_updates == device.seam_updates == 6
        # A non-aligned row exercises the padding before the double-precision
        # cell table. The status word remains separate from the table upload.
        profiled = s.View(161, 91, yaw=90, fov=260, projection="stereographic",
                          interpolation="reframe")
        images, stats = b._profile_views([profiled])
        np.testing.assert_array_equal(images[0], b.render(profiled))
        assert stats["optics_bytes"] == 3840 and stats["optics_ms"] >= 0
        assert stats["lens_flag_bytes"] == 4
        corners = ((161 + 7)//8 + 1) * ((91 + 7)//8 + 1)
        assert stats["workspace_peak_bytes"] == (161*91*3 + 7)//8*8 + 3840 + 4 + corners*48
        _, direct = b._profile_views([s.View(161, 91)])
        assert direct["optics_bytes"] == 0
        assert device.downloads == 0
        assert host.downloads == host.decoded
    np.testing.assert_array_equal(a._seam(), b._seam())
    with (s.open(path, backend="cpu", seam_reset_pts=120, **options) as cpu,
          s.open(path, backend="cuda", seam_reset_pts=120, **options) as device):
        for tick in (200, 80, 120, 40, 160):
            np.testing.assert_array_equal(cpu.seek_pts(tick)._seam(), device.seek_pts(tick)._seam())
        assert cpu.seam_updates == device.seam_updates == 6 and device.downloads == 0


@pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")
def test_concurrent_sources_keep_separate_cuda_overlap_grids(tmp_path):
    original = encode(tmp_path / "source", "original.mp4", "-f", "lavfi", "-i",
                      "testsrc2=s=256x128:r=25", "-frames:v", "6", "-c:v", fixture_encoder(),
                      "-pix_fmt", "yuv420p", "-video_track_timescale", "1000")
    alternate = tmp_path / "alternate.mp4"
    alternate.write_bytes(original.read_bytes())
    calibrated(original, focal=48)
    calibrated(alternate, focal=42)
    options = dict(lens="bare", seam="reframe")
    order = [0, 40, 80, 200, 40, 160]

    def read(source):
        return [source.seek_pts(tick) for tick in order]

    def expected(path):
        with s.open(path, **options) as source:
            return [frame._seam() for frame in read(source)]

    controls = [expected(path) for path in (original, alternate)]
    assert not np.array_equal(*controls)
    with (s.open(original, backend="cuda", **options) as first,
          s.open(alternate, backend="cuda", **options) as second,
          ThreadPoolExecutor(max_workers=2) as workers):
        sequences = list(workers.map(read, (first, second)))
        assert first.downloads == second.downloads == 0
    # Retained corrections must not alias either reader's reusable scratch.
    for frames, expected_bins in zip(sequences, controls, strict=True):
        np.testing.assert_array_equal([frame._seam() for frame in frames], expected_bins)
