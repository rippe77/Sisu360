"""Synthetic GoPro MAX EAC packing only. No real model, pose or LRV evidence."""

from itertools import product
import os
import shutil
import struct
import subprocess

import numpy as np
import pytest
import sisu360 as s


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
    if b"libx265" in encoders:
        encoder = ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params",
                   "lossless=1:pools=2:bframes=0:log-level=error"]
    elif b"libkvazaar" in encoders:
        encoder = ["-c:v", "libkvazaar", "-kvazaar-params",
                   "preset=ultrafast,lossless=1,threads=2,gop=0,transfer=bt709,"
                   "colorprim=bt709,colormatrix=bt709"]
    else:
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


def telemetry(change):
    def field(key, kind, value, size=1):
        return (struct.pack(">4scBH", key, kind, size, len(value) // size)
                + value + bytes(-len(value) % 4))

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


def probe(face, across, down, full):
    """Invert an equal-angle face at fractional coordinates, then aim a central ray."""
    normal, right, bottom = FACES[face]
    u, v = np.tan((np.array([across, down]) - 0.5) * np.pi / 2)
    x, y, z = normal + u * right + v * bottom
    view = s.View(1, 1, yaw=np.degrees(np.arctan2(x, z)),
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
            for u, v in points:
                view, expected = probe(face, u, v, full)
                np.testing.assert_allclose(frame.render(view)[0, 0], expected, atol=0.51, rtol=0,
                                           err_msg=f"face {face} at {u}, {v}")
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
    with s.open(path) as source:
        for t in (0, info.duration / 2, info.duration - 0.001):
            frame = source.seek(t)
            assert frame is not None
            before = source.decoded
            for yaw, pitch in ((0, 0), (90, 0), (180, 0), (-90, 0), (0, 90), (0, -90)):
                assert frame.render(s.View(160, 90, yaw=yaw, pitch=pitch)).shape == (90, 160, 3)
            assert source.decoded == before
