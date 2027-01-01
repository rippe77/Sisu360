"""Two independent decoders must finish the same request before advancing."""

import json
import os
import subprocess

import numpy as np
import pytest
import sisu360 as s

from fixtures_camera import append_camera
from fixtures_h264 import fixture_encoder


pytestmark = pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")


def make_pair(path, shifted=False):
    encoder = fixture_encoder()
    rear = "crop=256:256:256:0"
    if shifted:
        rear += ",setpts='PTS+gte(N,2)'"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=512x256:r=25:d=1",
        "-map", "0:v", "-map", "0:v", "-filter:v:0", "crop=256:256:0:0", "-filter:v:1", rear,
        "-c:v", encoder, "-bf", "0", "-g", "8", "-pix_fmt", "yuv420p",
        "-fps_mode", "passthrough", "-video_track_timescale", "100", path,
    ], check=True)
    lens = [1, 96, 96, 128, 128, 0, 0, 90] + [0] * 8 + [512, 256, 0]
    return append_camera(path, {54: "_".join(map(str, [2] + lens * 2))}, side=256)


def test_paired_decode_seek_and_reuse(tmp_path):
    path = make_pair(tmp_path / "pair.mp4")
    views = [s.View(95, 55, yaw=yaw) for yaw in (0, 180)]
    with s.open(path, backend="nvdec", lens="bare") as host:
        expected = [host.next().render_views(views) for _ in range(25)]
        assert host.next() is None and host.decoded == host.downloads == 50
    with s.open(path, backend="cuda", lens="bare") as source:
        for i in range(25):
            frame = source.next()
            assert frame.pts == 4*i
            np.testing.assert_allclose(frame.render_views(views), expected[i], rtol=0, atol=1)
            assert source.decoded == 2*(i+1)
        assert source.next() is None
        for i in (0, 21, 3, 8, 24, 12, 1):
            frame = source.seek_pts(4*i + 1)
            assert frame.pts == 4*i
            before = source.decoded
            np.testing.assert_allclose(frame.render_views(views), expected[i], rtol=0, atol=1)
            assert source.decoded == before and not source.downloads
            following = source.next()
            if i == 24:
                assert following is None
            else:
                assert following.pts == 4*(i+1)
    np.testing.assert_allclose(frame.render_views(views), expected[1], rtol=0, atol=1)


def test_paired_error_then_seek(tmp_path):
    path = make_pair(tmp_path / "shift.mp4", shifted=True)
    with s.open(path, backend="cuda", lens="bare") as source:
        held = source.next()
        assert source.next().pts == 4
        with pytest.raises(ValueError, match="timestamp mismatch"):
            source.next()
        assert source.next() is None
        assert source.decoded == 6 and not source.downloads
        first = source.seek_pts(0)
        assert first.pts == held.pts
        view = s.View(65, 33)
        np.testing.assert_array_equal(first.render(view), held.render(view))


@pytest.mark.parametrize("backend", ["nvdec", "cuda"])
def test_failed_packet_recovery(tmp_path, backend):
    path = make_pair(tmp_path / "damage.mp4")
    packets = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:1",
        "-show_entries", "packet=pos,size,pts", "-of", "json", path,
    ]))["packets"]
    packet = packets[-1]
    assert int(packet["size"]) > 4 and int(packet["pts"]) == 96
    # Invalidate only the second track's final length-prefixed H.264 packet.
    data = bytearray(path.read_bytes())
    pos = int(packet["pos"])
    data[pos:pos + 4] = b"\xff" * 4
    path.write_bytes(data)
    view = s.View(65, 33, yaw=180)
    with s.open(path, backend=backend, lens="bare") as source:
        held = source.next()
        expected = held.render(view)
        for _ in range(2):
            with pytest.raises((ValueError, RuntimeError), match="corrupt|decode|submit"):
                source.seek_pts(96)
            assert source.next() is None
            first = source.seek_pts(0)
            assert first.pts == 0 and source.next().pts == 4
            np.testing.assert_array_equal(first.render(view), expected)
    np.testing.assert_array_equal(held.render(view), expected)
