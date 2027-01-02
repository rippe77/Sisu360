"""Synthetic GoPro MAX EAC packing only. No real model, pose or LRV evidence."""

from itertools import product
import hashlib
import json
import os
import shutil
import struct
import subprocess

import numpy as np
import pytest
import sisu360 as s

from fixtures_camera import lossless_hevc


# Forward, right and down axes in camera coordinates for each printed face.
# The lower strip is sideways. Order is physical, independent of ray routing.
RIGHT, DOWN, FRONT = np.eye(3)
FACES = [
    (-RIGHT, FRONT, DOWN), (FRONT, RIGHT, DOWN), (RIGHT, -FRONT, DOWN),
    (DOWN, -FRONT, -RIGHT), (-FRONT, -DOWN, -RIGHT), (-DOWN, FRONT, -RIGHT),
]


def strip(track):
    """Y identifies each face and half. Chroma identifies local axes."""
    def markers(x, width):
        return np.select([x < 0.28 * width, x >= 0.72 * width], [-1, 1])

    y = np.empty((1344, 4096), np.uint8)
    cb = np.empty((672, 2048), np.uint8)
    cr = np.empty_like(cb)
    for index, offset in enumerate((0, 1376, 2720)):
        label = 59 + 26 * (3 * track + index)
        if index == 1:
            y[:, offset:offset+1344] = label
            x = np.arange(672)
            span = 672
        else:
            # Contrasting copies expose even an off-by-one in the 64-column blend.
            y[:, offset:offset+688] = label - 27
            y[:, offset+688:offset+1376] = label + 27
            x = np.r_[0:344, 312:656]
            span = 656
        start = offset // 2
        cb[:, start:start+len(x)] = 128 + 10 * markers(x + 0.5, span)
        cr[:, start:start+len(x)] = 128 + 12 * markers(np.arange(672) + 0.5, 672)[:, None]
    return y.tobytes() + cb.tobytes() + cr.tobytes()


def ffmpeg(*args, data=None):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *args], input=data, check=True)


@pytest.fixture(scope="module")
def strips(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("Synthetic EAC test requires FFmpeg")
    encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"])
    encoder = lossless_hevc(encoders)
    if not encoder:
        pytest.skip("Synthetic EAC test requires libx265 or libkvazaar")
    root = tmp_path_factory.mktemp("strips")
    paths = [root / "upper.mp4", root / "lower.mp4"]
    # Set both sides. Otherwise FFmpeg can convert the raw input from BT.601.
    color = ["-colorspace", "bt709", "-color_primaries", "bt709",
             "-color_trc", "bt709", "-color_range", "tv"]
    # The unpaired final picture of the first strip must be inaccessible.
    for track, path in enumerate(paths):
        ffmpeg("-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size", "4096x1344",
               "-framerate", "25", *color, "-i", "-", *encoder, *color, path,
               data=strip(track) * (2 - track))
    return paths


def field(key, kind, value, size=1):
    return (struct.pack(">4scBH", key, kind, size, len(value) // size)
            + value + bytes(-len(value) % 4))


def telemetry(change):
    def channel(key, *values):
        clock = field(b"STMP", b"J", struct.pack(">Q", 1000000), 8)
        divisor = 0 if change == "zero-scale" else 1000
        scale = field(b"SCAL", b"s", struct.pack(">h", divisor), 2)
        row = struct.pack(f">{len(values)}h", *values)
        return field(b"STRM", b"\0", clock + scale + field(key, b"s", row, len(row)))

    model = {"max2": b"GoPro Max2", "unknown-model": b"Other"}.get(change, b"GoPro Max")
    name = field(b"DVNM", b"c", model)
    if change == "duplicate-name":
        name += field(b"DVNM", b"c", b"GoPro Max2")
    streams = channel(b"CORI", 1000, 0, 0, 0) + channel(b"GRAV", 0, 1000, 0)
    packet = field(b"DEVC", b"\0", name if change == "name-only" else name + streams)
    if change == "bad-width":
        return packet.replace(b"CORIs\x08", b"CORIs\x06")
    if change == "overrun":
        return packet.replace(b"STRM\0\1", b"STRM\0\xff")
    return packet[:-4] if change == "truncated" else packet


def mux(root, strips, change=""):
    path = root / "chart.360"
    inputs = ["-stream_loop", "1"] if change == "long-tail" else []
    inputs.extend(["-i", strips[0]])
    if change == "shifted":
        inputs.extend(["-itsoffset", "0.04"])
    if change == "rotated":
        inputs.extend(["-display_rotation", "90"])
    inputs.extend(["-i", strips[1]])
    maps = ["-map", "0:v", "-map", "1:v"]
    if change != "missing":
        packet = root / "device.bin"
        packet.write_bytes(telemetry(change))
        inputs.extend(["-f", "data", "-i", packet])
        if change == "duplicate-data":
            maps.extend(["-map", "2:0"])
        pts = 3600 if change == "late-data" else 0
        maps.extend(["-map", "2:0", "-tag:d", "gpmd", "-bsf:d",
                     f"setts=pts={pts}:dts={pts}:duration=3600"])
    if change in ("mixed-range", "full"):
        maps.extend(["-bsf:v:1" if change == "mixed-range" else "-bsf:v",
                     "hevc_metadata=video_full_range_flag=1"])
    ffmpeg(*inputs, *maps, "-c", "copy", "-metadata:s:v", "handler_name=GoPro H.265",
           "-video_track_timescale", "90000", "-movflags", "write_colr", "-f", "mov", path)
    return path


def probe(face, across, down, full, interpolation="bilinear"):
    """Invert an equal-angle face at fractional coordinates, then aim a central ray."""
    normal, right, bottom = FACES[face]
    u, v = np.tan((np.array([across, down]) - 0.5) * np.pi / 2)
    x, y, z = normal + u * right + v * bottom
    view = s.View(1, 1, interpolation=interpolation, yaw=np.degrees(np.arctan2(x, z)),
                  pitch=np.degrees(np.arctan2(-y, np.hypot(x, z))))
    level = 59 + 26 * face
    if face % 3 != 1:
        weight = np.clip((1312 * across - 0.5 - 624) / 63, 0, 1)
        level += 27 * (2 * weight - 1)
    # BT.709 to BGR. Each probe is clear of the chroma transitions.
    cb = 10 if across > 0.72 else -10 if across < 0.28 else 0
    cr = 12 if down > 0.72 else -12 if down < 0.28 else 0
    bgr = np.array([1.8556 * cb, -0.187324 * cb - 0.468124 * cr, 1.5748 * cr])
    expected = level + bgr if full else 255 * ((level - 16) / 219 + bgr / 224)
    return view, np.clip(expected, 0, 255)


@pytest.mark.parametrize("backend", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")),
])
def test_source_digest_stacks_the_two_strips(tmp_path, strips, backend):
    # The reference stacks both luma planes, then the two interleaved UV planes.
    planes = [np.frombuffer(strip(k), np.uint8) for k in range(2)]
    area = 1344 * 4096
    digest = hashlib.sha256()
    for data in planes:
        digest.update(data[:area].astype("<u2") << 8)
    for data in planes:
        uv = data[area:].reshape(2, -1).T
        digest.update(np.ascontiguousarray(uv, dtype="<u2") << 8)
    with s.open(mux(tmp_path, strips), backend=backend) as source:
        frame = source.next()
        assert frame._matches_source(digest.digest())
        assert not frame._matches_source(bytes(32))


@pytest.mark.parametrize("backend", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")),
])
def test_reframe_cells(tmp_path, strips, backend):
    path = mux(tmp_path, strips)
    with s.open(path, backend=backend) as source:
        frame = source.next()
        if backend == "cuda":
            # Compare identical NVDEC input through both projectors. Exercise
            # the small-view fallback and interpolation across the split face.
            with s.open(path, backend="nvdec") as cpu:
                host = cpu.next()
            for width in (251, 641):
                view = s.View(width, 93, yaw=89, pitch=3, roll=5, fov=50,
                              interpolation="reframe", bits=16)
                np.testing.assert_array_equal(frame.render(view), host.render(view))
            # Cross the small-view threshold inside one virtual shutter.
            for bits in (8, 16):
                samples = [s.View(641, 93, yaw=72 + i, pitch=-17, fov=fov,
                                  projection="panini", interpolation="reframe", bits=bits)
                           for i, fov in enumerate((135, 32, 87, 160, 97))]
                np.testing.assert_array_equal(frame.render_exposure(samples),
                                              host.render_exposure(samples))
        # A cell straddles the boundary between the front and right
        # faces. Their chroma markers must stay distinct right up to the join.
        edge = s.View(642, 83, yaw=45, fov=50, interpolation="reframe")
        image = frame.render(edge)
        for col in range(317, 325):
            _, expected = probe(1, .999, .5, False) if col < 321 else probe(2, .001, .5, False)
            np.testing.assert_allclose(image[41, col], expected, atol=.51, rtol=0)

        # Rounding an angle to float before choosing the face can swap one
        # isolated sample onto the adjacent sensor. These rays differ by
        # less than a float ULP at the 45 degree boundary.
        for side in (-1, 1):
            view = s.View(1, 1, yaw=45 + side*1.e-7, interpolation="reframe")
            _, expected = probe(1, .999, .5, False) if side < 0 else probe(2, .001, .5, False)
            np.testing.assert_allclose(frame.render(view)[0, 0], expected, atol=.51, rtol=0)

        # These cameras place samples on an EAC edge. The pinned fork
        # preserves written turns and evaluates the quaternion at that
        # angle. Reducing the angle modulo 360 swaps the face at the tie.
        for yaw, face, across in ((45, 2, .001), (405, 1, .999)):
            view = s.View(32, 32, yaw=yaw, roll=45, fov=90, interpolation="reframe")
            _, expected = probe(face, across, .5, False)
            image = frame.render(view)
            np.testing.assert_allclose(image[15, 15], expected, atol=.51, rtol=0)
        edge = s.View(32, 32, yaw=180, fov=91.81876089839828, interpolation="reframe")
        _, expected = probe(2, .999, .5, False)
        np.testing.assert_allclose(frame.render(edge)[15, 0], expected, atol=.51, rtol=0)

        # The diagnostic fork reaches exactly five pixels per degree
        # here. The threshold itself uses cells, the wider view does not.
        def panini(fov):
            return frame.render(s.View(720, 360, yaw=70, pitch=14, roll=-31, fov=fov,
                                       projection="panini", interpolation="reframe", bits=16))

        threshold = 128.56763054136823
        at_limit = panini(threshold)
        np.testing.assert_array_equal(at_limit, panini(threshold - 1.e-10))
        assert not np.array_equal(at_limit, panini(threshold + 1.e-10))

        # At this pole a diagonal coincides with the right/back edge.
        # Even a one-bit difference in the angular functions can swap faces.
        pole = frame.render(s.View(710, 438, yaw=-135, pitch=-90, roll=45, fov=168,
                                   projection="panini", interpolation="reframe"))
        for y, x in [(385, 188), (397, 176), (382, 191)]:
            _, expected = probe(4, .001, .001, False)
            np.testing.assert_allclose(pole[y, x], expected, atol=.51, rtol=0)

        # Across the duplicated 64 columns, interpolate the unsplit local
        # coordinate first, then mix the two copies using that coordinate.
        for width in (251, 511):
            view = s.View(width, 17, yaw=90, fov=50, bits=16, interpolation="reframe")
            row = frame.render(view)[8, :, 0]
            x = np.arange(width)
            scale = np.tan(np.deg2rad(25)) * 2 / width

            def u(column):
                angle = np.arctan((column - (width - 1)/2) * scale)
                return (.5 + 2/np.pi * angle)*1312 - .5

            if width == 251:  # Fewer than five pixels per degree.
                coords = u(x)
            else:
                coords = u(x//8 * 8) * (1 - x%8/8) + u(x//8 * 8 + 8) * (x%8/8)
            blend = np.clip((coords - 624)/63, 0, 1)
            expected = (111 + 27*(2*blend - 1) - 16) * 65535 / 219
            middle = abs(x - width//2) <= width//12
            np.testing.assert_allclose(row[middle], expected[middle], atol=.64, rtol=0)
        assert source.downloads == 0


@pytest.mark.parametrize("full", [False, True])
def test_eac_chart(tmp_path, strips, full):
    path = mux(tmp_path, strips, "full" if full else "")
    inspected = s.inspect(path)
    assert inspected.layout == "max_eac" and inspected.tracks == 2
    assert inspected.model == "GoPro MAX"
    assert inspected.warnings and not inspected.capabilities and not inspected.imu
    with s.open(path, backend="cpu") as source:
        info = source.info
        for metadata in (inspected, info):
            assert (metadata.matrix, metadata.transfer, metadata.source_bits) == ("bt709", "bt709", 8)
            assert metadata.range == ("pc" if full else "tv")
        frame = source.next()
        assert frame.pts == 0 and source.decoded == 2
        for face in range(6):
            # Approach all 12 edges and 8 corners from every adjoining face.
            # Stay within half a pixel of the border without exact ray ties.
            points = list(product((0.0001, 0.5, 0.9999), repeat=2))
            # At 22.5 degrees planar mapping would miss both color markers.
            points.extend(product((0.25, 0.75), repeat=2))
            if face % 3 != 1:
                points.extend(((x + 0.5) / 1312, 0.5) for x in (623, 624, 625, 640, 671, 686, 687, 688))
            modes = ("bilinear", "cubic") if full else ("bilinear", "cubic", "reframe")
            for (u, v), mode in product(points, modes):
                view, expected = probe(face, u, v, full, mode)
                np.testing.assert_allclose(frame.render(view)[0, 0], expected, atol=0.51, rtol=0,
                                           err_msg=f"face {face} at {u}, {v}")
        # A reduced view can straddle several projected cube faces.
        pose = dict(yaw=45, pitch=35, fov=110, bits=16)
        chart = frame.render(s.View(130, 74, **pose))
        reduced = frame.render(s.View(65, 37, interpolation="bilinear_2x2", **pose))
        expected = chart.reshape(37, 2, 65, 2, 3).mean(axis=(1, 3))
        np.testing.assert_allclose(reduced, expected, rtol=0, atol=1)
        assert source.decoded == 2
        with pytest.raises(ValueError):
            frame.render(s.View(1, 1, stabilization="world"))
        assert info.duration == pytest.approx(1 / 25)
        assert source.next() is None
        assert source.seek_pts(3600) is None
        assert source.seek_pts(3599).pts == 0


@pytest.mark.parametrize("change", [
    "missing", "unknown", "shifted", "wrong-layout", "long-tail", "rotated", "mixed-range",
    "duplicate-data", "late-data", "name-only", "duplicate-name", "max2", "unknown-model",
    "truncated", "zero-scale", "bad-width", "overrun",
])
def test_invalid_eac(tmp_path, strips, change):
    path = mux(tmp_path, strips, change)
    if change == "unknown":
        data = path.read_bytes()
        assert b"gpmd" in data
        path.write_bytes(data.replace(b"gpmd", b"test"))
    for action in (s.inspect, s.open):
        with pytest.raises(ValueError):
            action(path, layout="equirect" if change == "wrong-layout" else "auto")


@pytest.mark.parametrize("index", [0, 1])
def test_unset_auxiliary_matrix(tmp_path, strips, index):
    path = mux(tmp_path, strips)
    data = bytearray(path.read_bytes())
    # tkhd version 0, after the fixed fields and volume.
    at = data.index(b"tkhd")
    if index:
        at = data.index(b"tkhd", at + 4)
    start = at + 44
    assert data[start:start + 36] == struct.pack(">9I", 65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
    data[start:start + 36] = bytes(36)
    path.write_bytes(data)
    if index:
        assert s.inspect(path).layout == "max_eac"
    else:
        with pytest.raises(ValueError):
            s.inspect(path)


@pytest.mark.skipif("SISU360_MAX" not in os.environ, reason="optional original MAX fixture")
def test_local_max():
    path = os.environ["SISU360_MAX"]
    info = s.inspect(path)
    assert info.layout == "max_eac" and info.model == "GoPro MAX"
    assert not info.capabilities
    motion = s.inspect(path, backend="cuda", motion=True)
    assert motion.imu and not motion.backend and not motion.capabilities
    assert motion.motion_frames > 0 and motion.motion_step_pts > 0
    end = motion.start_pts + motion.motion_frames * motion.motion_step_pts
    with s.open(path) as source:
        for t in (0, info.duration / 2, info.duration - 0.001):
            frame = source.seek(t)
            assert frame is not None
            before = source.decoded
            for yaw, pitch in ((0, 0), (90, 0), (180, 0), (-90, 0), (0, 90), (0, -90)):
                assert frame.render(s.View(160, 90, yaw=yaw, pitch=pitch)).shape == (90, 160, 3)
            assert source.decoded == before
    with s.open(path, motion=True) as source:
        assert source.info.imu and not source.info.capabilities
        assert motion.duration == source.info.duration
        assert source.seek_pts(end - 1).pts == end - motion.motion_step_pts
        assert source.seek_pts(end) is None
        assert source.seek(source.info.duration) is None
        for t in (0, source.info.duration / 2, source.info.duration - 0.001):
            frame = source.seek(t)
            assert frame is not None
            before = source.decoded
            world = frame.render(s.View(160, 90, stabilization="world"))
            assert world.shape == (90, 160, 3) and source.decoded == before
        assert source.next() is None


def gyro_packet(offset, change):
    # 95 samples in 120 ms. The raw clock starts 0.5 ms after CORI.
    stamp = 1000500 + offset * 40000
    if change == "gyro-shift":
        stamp += 41000
    if offset and change in ("gyro-rate", "gyro-short", "gyro-backwards"):
        stamp -= {"gyro-rate": 80000, "gyro-short": 60000, "gyro-backwards": 120001}[change]
    total = 10000 + (1 + offset // 3) * 95 + int(bool(offset) and change == "gyro-count")
    clock = field(b"STMP", b"J", struct.pack(">Q", stamp), 8)
    clock += field(b"TSMP", b"L", struct.pack(">I", total), 4)
    axes = np.eye(3)
    if change == "gyro-mirror":
        axes[0, 0] = -1
    if change == "gyro-nan":
        axes[2, 1] = np.nan
    scale = field(b"SCAL", b"s", struct.pack(">h", 1000), 2)
    matrix = field(b"MTRX", b"f", axes.astype(">f4").tobytes(), 36)
    samples = np.zeros((95, 3), dtype=">i2")
    if offset and change == "gyro-burst":
        # At 120/160/200 ms the last readings at or before each exposure,
        # corrected for the 10 ms lag, are indices 7, 39 and 70.
        samples[[7, 39, 70], 1] = 4000
    if change == "gyro-busy":
        samples[:, 1] = 8000
    key = b"JUNK" if offset and change == "gyro-missing" else b"GYRO"
    return field(b"STRM", b"\0", clock + scale + matrix + field(key, b"s", samples.tobytes(), 6))


def accel_packet(offset, change):
    rows = 1 if offset and change == "accel-short" else 24
    stamp = 1010000 + offset * 40000
    if change == "accel-shift":
        stamp += 40001
    if offset and change == "accel-rate":
        stamp += 180000
    total = 10000 + (offset // 3) * 24 + rows + int(bool(offset) and change == "accel-count")
    clock = field(b"STMP", b"J", struct.pack(">Q", stamp), 8)
    clock += field(b"TSMP", b"L", struct.pack(">I", total), 4)
    scale = field(b"SCAL", b"s", struct.pack(">h", 1000), 2)
    axes = np.eye(3, dtype=">f4")
    if change == "accel-matrix":
        axes[-1, -1] = 0
    matrix = field(b"MTRX", b"f", axes.tobytes(), 36)
    data = struct.pack(">3h", 0, -9807, 0) * rows
    return field(b"STRM", b"\0", clock + scale + matrix + field(b"ACCL", b"s", data, 6))


def motion_packet(offset, change):
    # CORI transforms a fixed heading to the moving camera. Include quaternion
    # sign changes and both poles. GRAV expresses down in that same camera.
    h = 7071
    one = (10000, 0, 0, 0)
    down = (0, 10000, 0)
    rotations = [one, (-h, 0, -h, 0), (0, 0, 10000, 0), (h, 0, -h, 0),
                 (h, h, 0, 0), (-h, h, 0, 0)]
    gravity = [down] * 4 + [(0, 0, 10000), (0, 0, -10000)]
    if change.startswith("tail"):
        rotations += [one] * 3
        gravity += [down] * 3
    if change in ("inverted", "image-roll", "initial-yaw", "vertical"):
        rotations = [rotations[1] if change == "initial-yaw" else one] * 6
        axis = {"inverted": (0, -10000, 0), "vertical": (0, 0, 10000)}.get(change, down)
        gravity = [axis] * 6
    if change == "null-rotation":
        rotations[4] = (0, 0, 0, 0)
    if change == "null-gravity":
        gravity[4] = (0, 0, 0)
    if change.startswith("gyro-"):
        rotations = [one] * 6
        gravity = [down] * 3 + [(0, 9397, 3420)] * 3

    def channel(key, rows):
        delay = 1001 if offset and change == "drift" and key == b"GRAV" else 0
        count = 900 + offset + 3 + int(bool(offset) and change == "lost-sample")
        count += int(change == "shifted-counter" and key == b"GRAV")
        clock = field(b"STMP", b"J", struct.pack(">Q", 1000000 + offset * 40000 + delay), 8)
        clock += field(b"TSMP", b"L", struct.pack(">I", count), 4)
        divisor = field(b"SCAL", b"s", struct.pack(">h", 10000), 2)
        packed = b"".join(struct.pack(f">{len(r)}h", *r) for r in rows[offset:offset+3])
        return field(b"STRM", b"\0", clock + divisor + field(key, b"s", packed, len(packed)//3))

    name = b"Other Max" if offset and change == "switched" else b"GoPro Max"
    payload = b"" if change.startswith("split-shutter") else field(b"DVNM", b"c", name)
    payload += channel(b"CORI", rotations) + channel(b"GRAV", gravity)
    if change != "absent-gyro":
        payload += gyro_packet(offset, change)
    if change != "absent-accel":
        payload += accel_packet(offset, change)
    if change in ("image-roll", "image-pitch"):
        turn = (9962, 0, 0, 872) if change == "image-roll" else (9962, 872, 0, 0)
        payload += channel(b"IORI", [one] * 3 + [turn] * 3)
    if change.startswith("tail") or change.startswith("split-shutter"):
        if change.startswith("tail") and change != "tail-no-image":
            payload += channel(b"IORI", [one] * 9)
        # A counted final exposure may lack a corresponding attitude sample.
        n = 4 if offset == 6 and change != "tail-closed" else 3
        delay = 7300 if change.startswith("tail") and offset == 3 else 0
        if change == "tail-late" and offset == 6:
            delay = 1001
        start = 901 if change == "tail-misaligned" else 900
        split = change == "tail-split" or change.startswith("split-shutter")
        for first, rows in ((0, 1), (1, n - 1)) if split else ((0, n),):
            stamp = offset if change == "split-shutter-overlap" else offset + first
            clock = field(b"STMP", b"J", struct.pack(">Q", 1000000 + stamp * 40000 + delay), 8)
            clock += field(b"TSMP", b"L", struct.pack(">I", start + offset + first + rows), 4)
            shutter = field(b"SHUT", b"f", struct.pack(">f", .004) * rows, 4)
            payload += field(b"STRM", b"\0", clock + shutter)
    # Keep the raw demuxer packet size fixed even if the last sensor
    # group contains a different number of rows.
    payload += field(b"JUNK", b"c", bytes(1536 - len(payload)))
    return field(b"DEVC", b"\0", payload)


def moving_chart(root, strips, change, *, inter_frames=False):
    packet = root / "attitude.bin"
    frames = 10 if change.startswith("tail") else 6
    packets = [motion_packet(k, change) for k in range(0, frames - 1, 3)]
    assert len({len(p) for p in packets}) == 1
    packet.write_bytes(packets[0] if change == "short" else b"".join(packets))
    path = root / "moving.360"
    codec = ["-c:v", "copy"]
    if inter_frames:
        encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"])
        codec = lossless_hevc(encoders) + ["-g", "60", "-threads", "2"]
    ffmpeg("-stream_loop", str(frames // 2 - 1), "-i", strips[0],
           "-stream_loop", str(frames - 1), "-i", strips[1],
           "-f", "data", "-raw_packet_size", str(len(packets[0])), "-i", packet,
           "-map", "0:v", "-map", "1:v", "-map", "2:0", *codec, "-c:d", "copy", "-tag:d", "gpmd",
           "-bsf:d", "setts=pts=N*10800:dts=N*10800:duration=10800",
           "-video_track_timescale", "90000", "-movflags", "write_colr", "-f", "mov", path)
    return path


@pytest.mark.parametrize("solver", ["native", "reframe"])
def test_max_attitude(tmp_path, strips, solver):
    path = moving_chart(tmp_path, strips, "")
    world = s.View(1, 1, stabilization="world")
    initial = s.inspect(path)
    assert not initial.imu and initial.motion_frames == initial.motion_step_pts == 0
    checked = s.inspect(path, backend="cuda", motion=True, orientation=solver)
    assert checked.imu and not checked.backend and not checked.capabilities
    assert (checked.motion_frames, checked.motion_step_pts) == (6, 3600)
    with s.open(path, motion=True, orientation=solver) as source:
        assert source.info.orientation == checked.orientation == solver
        assert source.info.imu and source.decoded == 0
        assert (source.info.motion_frames, source.info.motion_step_pts) == (6, 3600)
        for i, face in enumerate((1, 2, 4, 0, 5, 3)):
            frame = source.next()
            assert frame.pts == i * 3600 and source.decoded == 2 * (i + 1)
            _, expected = probe(face, 0.5, 0.5, False)
            pose = frame._poses(world)
            np.testing.assert_array_equal(pose, np.broadcast_to(pose[0, 8], pose.shape))
            np.testing.assert_allclose(pose[0, 8, :, 2], FACES[face][0], atol=2e-5, rtol=0)
            np.testing.assert_allclose(frame.render(world)[0, 0], expected, atol=0.51, rtol=0)
        assert source.next() is None
        # A seek between pictures uses the selected frame's own attitude.
        held = source.seek_pts(7199)
        assert held.pts == 3600
        assert source.seek_pts(0).pts == 0
        with pytest.raises(ValueError):
            held.render(s.View(1, 1, stabilization="unknown"))
        views = [s.View(47, 31, stabilization=hold) for hold in ("camera_heading", "fpv")]
        before = source.decoded
        images = held.render_views(views)
        assert source.decoded == before
    for image, view in zip(images, views):
        np.testing.assert_array_equal(image, held.render(view))
    np.testing.assert_array_equal(held.render(world), held.render(s.View(1, 1, yaw=90)))


@pytest.mark.parametrize("change,pitch,roll", [
    ("inverted", 0, 180), ("image-roll", 0, np.degrees(2 * np.arctan2(872, 9962))),
    ("initial-yaw", 0, 0), ("vertical", 90, 0),
])
def test_max_reference_basis(tmp_path, strips, change, pitch, roll):
    path = moving_chart(tmp_path, strips, change)
    with s.open(path, motion=True) as source:
        frame = source.seek_pts(14400)
        world = frame.render(s.View(47, 31, stabilization="world"))
        camera = frame.render(s.View(47, 31, pitch=pitch, roll=roll))
        np.testing.assert_allclose(world, camera, atol=1, rtol=0)
        heading = frame.render(s.View(47, 31, stabilization="camera_heading"))
        np.testing.assert_allclose(heading, world, atol=1, rtol=0)
        if change != "image-roll":
            fpv = frame.render(s.View(47, 31, stabilization="fpv"))
            np.testing.assert_allclose(fpv, frame.render(s.View(47, 31)), atol=1, rtol=0)


@pytest.mark.parametrize("change", [
    "switched", "drift", "lost-sample", "short", "null-rotation", "null-gravity", "image-pitch",
    "tail-late", "tail-misaligned", "tail-no-image", "tail-split", "split-shutter-overlap",
    "shifted-counter",
    "gyro-shift", "gyro-rate", "gyro-backwards", "gyro-short", "gyro-count", "gyro-missing",
    "gyro-mirror", "gyro-nan",
])
def test_invalid_motion(tmp_path, strips, change):
    path = moving_chart(tmp_path, strips, change)
    with s.open(path) as source:
        assert not source.info.imu
    for action in (s.inspect, s.open):
        with pytest.raises(ValueError, match="MAX|GPMF"):
            action(path, motion=True)


@pytest.mark.parametrize("change,message", [
    ("absent-gyro", "GYRO stream"),
    ("absent-accel", "ACCL stream"),
    ("accel-shift", "ACCL start"),
    ("accel-rate", "ACCL rate"),
    ("accel-count", "ACCL counter"),
    ("accel-short", "ACCL coverage"),
    ("accel-matrix", "MAX IMU axes"),
])
def test_reference_max_validates_raw_imu(tmp_path, strips, change, message):
    path = moving_chart(tmp_path, strips, change)
    assert s.inspect(path, motion=True).imu
    for read in (s.inspect, s.open):
        with pytest.raises(ValueError, match=message):
            read(path, motion=True, orientation="reframe")


@pytest.mark.parametrize("track", [0, 1])
def test_max_forward_seek_recovers_after_a_damaged_intermediate_picture(tmp_path, strips, track):
    if not shutil.which("ffprobe"):
        pytest.skip("Synthetic bitstream test needs ffprobe")
    path = moving_chart(tmp_path, strips, "tail")
    packets = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", f"v:{track}", "-show_entries",
        "packet=pos,size,pts,flags", "-of", "json", path,
    ]))["packets"]
    first, damaged, recovery = packets[:3]
    assert [int(packet["pts"]) for packet in (first, damaged, recovery)] == [0, 3600, 7200]
    assert "K" in first["flags"] and "K" in recovery["flags"]
    pos, length = int(damaged["pos"]), int(damaged["size"])
    data = bytearray(path.read_bytes())
    data[pos:pos + length] = bytes(length)
    path.write_bytes(data)
    with s.open(path, motion=True, orientation="reframe") as source:
        assert source.seek_pts(0).pts == 0
        assert source.seek_pts(7200).pts == 7200
        assert source.seeks == 4  # one pair of seeks for each clean keyframe
        with pytest.raises((ValueError, RuntimeError), match="corrupt|decode|submit"):
            source.seek_pts(3600)
        assert source.next() is None
        assert source.seek_pts(7200).pts == 7200

    spec = s.ShotSpec()
    spec.width, spec.height, spec.duration_frames = 64, 32, 3
    spec.source_time_s = [s.ShotKey(0, 0, "linear"), s.ShotKey(2, .08, "linear")]
    spec.virtual_shutter_angle_deg = [s.ShotKey(0, 0)]
    shot = s.open_shot(path, spec, prefetch=True)
    # A speculative failure belongs to the damaged picture. It cannot
    # invalidate a completed output or prevent a later clean seek.
    first = shot.render(0)
    np.testing.assert_array_equal(shot.render(0), first)
    with pytest.raises((ValueError, RuntimeError), match="corrupt|decode|submit"):
        shot.render(1)
    expected = s.open_shot(path, spec).render(2)
    np.testing.assert_array_equal(shot.render(2), expected)
    np.testing.assert_array_equal(shot.render(0), first)
    np.testing.assert_array_equal(shot.render(2), expected)


def test_split_shutter_groups(tmp_path, strips):
    path = moving_chart(tmp_path, strips, "split-shutter")
    with s.open(path, motion=True, orientation="reframe") as source:
        assert source.info.motion_frames == 6
        assert source.seek_pts(5 * source.info.motion_step_pts).pts == 5 * source.info.motion_step_pts


@pytest.mark.parametrize("change", ["tail", "tail-closed"])
def test_unoriented_tail(tmp_path, strips, change):
    path = moving_chart(tmp_path, strips, change)
    checked = s.inspect(path, motion=True)
    assert (checked.motion_frames, checked.motion_step_pts) == (9, 3600)
    assert checked.duration == pytest.approx(9 / 25) and not checked.capabilities
    assert any("omitted" in msg for msg in checked.warnings)
    with s.open(path) as source:
        assert source.info.motion_frames == source.info.motion_step_pts == 0
        assert source.info.duration == pytest.approx(10 / 25)
        assert source.seek_pts(9 * 3600).pts == 9 * 3600
    with s.open(path, motion=True) as source:
        assert source.info.duration == pytest.approx(9 / 25)
        assert any("omitted" in msg for msg in source.info.warnings)
        assert [source.next().pts for _ in range(9)] == [k * 3600 for k in range(9)]
        assert source.next() is None and source.decoded == 18
        assert source.seek_pts(9 * 3600) is None
        assert source.seek(source.info.duration) is None
        assert source.seek_pts(9 * 3600 - 1).pts == 8 * 3600
        assert source.next() is None


@pytest.mark.parametrize("pulse", [1119, 1120])
def test_reference_gyro_boundary(tmp_path, strips, pulse):
    # At picture 35 the fork samples 35 / 25, strictly before 1120 * (1 / 800).
    # Multiplying by the frame period instead would accept row 1120.
    frames = 36
    matrix = np.array([[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]], dtype=">f4")
    gyro = np.zeros((frames * 32, 3), dtype=">i2")
    gyro[pulse] = (3001, -174, 681)
    accel = np.zeros((frames * 8, 3), dtype=">i2")
    accel[:, 1] = -9807

    def stream(key, samples):
        raw = key in (b"GYRO", b"ACCL")
        timestamp = 1010000 if raw else 1000000
        body = field(b"STMP", b"J", struct.pack(">Q", timestamp), 8)
        body += field(b"TSMP", b"L", struct.pack(">I", len(samples)), 4)
        if key != b"SHUT":
            body += field(b"SCAL", b"s", struct.pack(">h", 1000 if raw else 10000), 2)
        if raw:
            body += field(b"MTRX", b"f", matrix.tobytes(), 36)
        data = samples.tobytes()
        body += field(key, b"f" if key == b"SHUT" else b"s", data, len(data) // len(samples))
        return field(b"STRM", b"\0", body)

    # Roll already present in the image must not change the gravity weights.
    cori = np.array([[10000, 0, 0, 0]] * frames, dtype=">i2")
    iori = np.array([[9962, 0, 0, 872]] * frames, dtype=">i2")
    gravity = np.array([[0, 10000, 0]] * frames, dtype=">i2")
    gravity[-3:] = (0, 9397, 3420)
    cori[-1] = (0, 0, 10000, 0)
    gravity[-1, 2] *= -1
    packet = field(b"DVNM", b"c", b"GoPro Max")
    for key, rows in [(b"CORI", cori), (b"IORI", iori), (b"GRAV", gravity),
                      (b"SHUT", np.full(frames, .004, dtype=">f4")),
                      (b"GYRO", gyro), (b"ACCL", accel)]:
        packet += stream(key, rows)
    data = tmp_path / "gyro.bin"
    data.write_bytes(field(b"DEVC", b"\0", packet))
    path = tmp_path / "boundary.360"
    ffmpeg("-stream_loop", str(frames // 2 - 1), "-i", strips[0],
           "-stream_loop", str(frames - 1), "-i", strips[1],
           "-f", "data", "-raw_packet_size", str(data.stat().st_size), "-i", data,
           "-map", "0:v", "-map", "1:v", "-map", "2:0", "-c", "copy", "-tag:d", "gpmd",
           "-bsf:d", f"setts=pts=0:dts=0:duration={frames*3600}",
           "-metadata:s:v", "handler_name=GoPro H.265", "-video_track_timescale", "90000",
           "-movflags", "write_colr", "-f", "mov", path)

    # Fourteen in-bounds gravity buckets, only the last is tilted. A pulse
    # at row 1119 contributes one third of its rate to that bucket.
    weights = np.exp(-.5 * (np.arange(14) / 150) ** 2)
    if pulse == 1119:
        rate = matrix.astype(float) @ (gyro[pulse].astype(float) / 1000)
        weights[-1] *= np.exp(-np.dot(rate, rate) / (3 * .61)**2)
    y, z = np.array([9397, 3420]) / np.hypot(9397, 3420)
    pitch = np.arctan2(weights[-1] * z, weights[:-1].sum() + weights[-1] * y)
    roll = 2 * np.arctan2(872, 9962)
    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    expected = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    with s.open(path, motion=True, orientation="reframe") as source:
        view = s.View(1, 1, stabilization="world", interpolation="reframe")
        actual = source.next()._poses(view)
        np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape),
                                   rtol=0, atol=2e-13)


@pytest.mark.parametrize("change", ["gyro-still", "gyro-burst", "gyro-busy"])
def test_gyro_weights_gravity(tmp_path, strips, change):
    path = moving_chart(tmp_path, strips, change)
    with s.open(path, motion=True) as source:
        frame = source.next()
        camera = frame.render(s.View(47, 31))
        world = frame.render(s.View(47, 31, stabilization="world"))
        fpv = frame.render(s.View(47, 31, stabilization="fpv"))
        np.testing.assert_allclose(fpv, camera, atol=1, rtol=0)
        if change == "gyro-burst":
            # Only the tilted observations coincide with rapid turns.
            np.testing.assert_allclose(world, camera, atol=1, rtol=0)
        else:
            # Equal reliability throughout, including the low-trust fallback.
            assert np.mean(np.abs(camera.astype(float) - world)) > 1
