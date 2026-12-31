"""Synthetic sensor records and opt-in X4 integration through the installed wheel."""

import os
import shutil
import struct
import subprocess

import numpy as np
import pytest
import sisu360 as s

from fixtures_camera import fields, metadata, varint
from sphere import sphere
from test_time import encode

HOLDS = ("camera", "world", "camera_heading", "fpv")


def test_requires_motion_data(tmp_path):
    p = tmp_path / "sphere.y4m"
    sphere(p)
    with pytest.raises(ValueError, match="motion"):
        s.open(p, layout="equirect", motion=True)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("Synthetic native test requires FFmpeg")
    encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"])
    if b"libx265" in encoders:
        codec = ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params",
                 "pools=2:bframes=0:log-level=error"]
    elif b"libkvazaar" in encoders:
        codec = ["-c:v", "libkvazaar", "-kvazaar-params", "preset=ultrafast,threads=2,gop=0"]
    else:
        pytest.skip("Synthetic native test requires libx265 or libkvazaar")
    root = tmp_path_factory.mktemp("motion")
    track = encode(root / "test", "one.mp4", "-f", "lavfi", "-i",
                   "color=gray:size=3840x3840:rate=30000/1001", "-frames:v", 3, *codec)
    return encode(track, "both.mp4", "-i", track, "-map", "0:v", "-map", "0:v",
                  "-c", "copy").read_bytes()


def trailer(change):
    def fixed(k, v):
        return varint(k * 8 + 1) + struct.pack("<d", v)

    start = 1_000_000
    header = metadata({24: start + 100_000, 62: int(change != "encoded"),
                       65: fields({1: 32, 2: 2000})}, side=3840)
    header += fixed(25, 16.)
    if change != "delay":
        header += fixed(28, 2.)
    imu = b"".join(struct.pack("<Q6H", start + i * 1000, 31744, 32768, 32768, 34816, 32768, 32768)
                   for i in range(310))

    def shutter(side):
        return b"".join(struct.pack("<Qd", start + 100_000 + 100100*n//3 + side*100,
                                    .01 + .002*side + .004*(n % 2)) for n in range(-2, 3))

    parts = [(3, imu), (1, header), (4, shutter(0)), (12, shutter(1))]
    if change == "one_table":
        parts.pop()
    if change == "missing":
        parts.pop(2)
    if change == "duplicate":
        parts.append((4, shutter(0)))
    body = b""
    directory = b""
    for kind, blob in parts:
        size, offset = len(blob), len(body)
        if kind == 12:
            if change == "overlap":
                offset = len(imu)
            if change == "shared":
                offset -= size
            if change == "beyond":
                offset = 0xffffffff
            if change == "partial":
                size -= 1
            if change == "underflow":
                size -= 16
        directory += struct.pack("<BxII", kind, size, offset)
        body += blob
    footer = bytearray(78)
    struct.pack_into("<I", footer, 2, len(directory))
    struct.pack_into("<I", footer, 38, len(body) + len(directory) + len(footer))
    footer[46:] = b"8db42d694ccc418790edff439fe026bf"
    return body + directory + footer


def check_holds(path, proxy=""):
    views = [s.View(96, 54, yaw=179, stabilization=k) for k in HOLDS]
    with s.open(path, proxy=proxy, lens="bare", motion=True) as source:
        assert source.info.imu and source.decoded == 0
        frame = source.seek_pts(source.info.start_pts + 1001)
        count = source.decoded
        images = frame.render_views(views)
        assert count == source.decoded and len(images) == 4
        warnings = source.info.warnings
    for image, held in zip(images, frame.render_views(views)):
        np.testing.assert_array_equal(image, held)
    return warnings


@pytest.mark.parametrize("change", ["ok", "one_table", "overlap", "shared", "beyond",
                                    "partial", "underflow", "missing", "duplicate", "delay", "encoded"])
def test_motion_records(tmp_path, video, change):
    path = tmp_path / "artificial.mp4"
    path.write_bytes(video + trailer(change))
    with s.open(path, lens="bare") as source:
        assert not source.info.imu
    if change in ("ok", "one_table"):
        warnings = check_holds(path)
        assert any("common shutter" in w for w in warnings) == (change == "one_table")
    else:
        with pytest.raises(ValueError):
            s.open(path, lens="bare", motion=True)


def test_local_motion():
    a, b = os.getenv("SISU360_ORIGINAL"), os.getenv("SISU360_PROXY")
    if not a or not b:
        pytest.skip("local confirmed X4 pair unavailable")
    check_holds(a)
    check_holds(a, b)
