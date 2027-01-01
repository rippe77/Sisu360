"""Synthetic presentation-time contracts for the installed package."""

from bisect import bisect_right
import json
import math
import random
import shutil
import struct
import subprocess

import numpy as np
import pytest
import sisu360 as s

from fixtures_camera import append_camera
from sphere import sphere


@pytest.fixture
def sphere_path(tmp_path):
    path = tmp_path / "time.y4m"
    sphere(path)
    return path


def encode(source, name, *options):
    if not shutil.which("ffmpeg"):
        pytest.skip("Synthetic compressed fixtures require ffmpeg")
    path = source.with_name(name)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", *[str(arg) for arg in options], str(path)],
        check=True,
    )
    return path


def inspect_frames(path):
    if not shutil.which("ffprobe"):
        pytest.skip("Independent presentation timestamp oracle requires ffprobe")
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "frame=pts,pict_type:stream=start_pts,time_base,duration_ts", "-of", "json", str(path),
    ]))


def test_pts(sphere_path):
    with s.open(sphere_path, layout="equirect") as c:
        held = c.seek_pts(3)
        assert [c.seek_pts(t).pts for t in (1, 4, 0, 3)] == [1, 4, 0, 3]
        image = held.render(s.View(13, 7))
        for t in (5, 2**63 - 1, -1, -(2**63)):
            assert c.seek_pts(t) is None
            assert c.next() is None
            assert c.seek_pts(0).pts == 0
    assert held.pts == 3
    np.testing.assert_array_equal(image, held.render(s.View(13, 7)))
    with pytest.raises(ValueError):
        c.seek_pts(0)


def test_seconds_do_not_round_up(sphere_path):
    with s.open(sphere_path, layout="equirect") as c:
        for i in range(1, 6):
            assert c.seek(math.nextafter(i / 25, 0)).pts == i - 1
            if i < 5:
                assert c.seek(i / 25).pts == i
        assert c.seek(0.2) is None
        for invalid in (-0.1, math.inf, math.nan):
            with pytest.raises(ValueError):
                c.seek(invalid)


def test_vfr_lookahead(sphere_path):
    path = encode(
        sphere_path, "vfr.mp4", "-r", 5, "-i", sphere_path,
        "-vf", "settb=1/25,setpts='11+3*eq(N,1)+7*eq(N,2)+8*eq(N,3)'",
        "-fps_mode", "passthrough", "-enc_time_base", "1:25", "-frames:v", 4,
        "-video_track_timescale", 25, "-bf", 0, "-c:v", "mpeg4",
        "-bsf:v", "setts=duration=5",
    )
    probe = inspect_frames(path)
    ticks = [f["pts"] for f in probe["frames"]]
    stream = probe["streams"][0]
    end = stream["start_pts"] + stream["duration_ts"]
    assert ticks == [11, 14, 18, 19] and end == 24
    with s.open(path, layout="equirect") as c:
        assert c.info.start_pts == 11 and c.seek(0).seconds == 0
        for t in range(10, end + 1):
            frame = c.seek_pts(t)
            if t < ticks[0] or t >= end:
                assert frame is None and c.next() is None
                continue
            index = bisect_right(ticks, t)
            assert frame.pts == ticks[index - 1]
            assert frame.time_base == (1, 25)
            count = c.decoded
            following = c.next()
            if index < len(ticks):
                assert following.pts == ticks[index]
                if t != frame.pts:
                    assert c.decoded == count
            else:
                assert following is None
        assert c.seek_pts(12).pts == 11
        assert c.seek_pts(end) is None and c.next() is None


@pytest.mark.parametrize("gop", [9, 60])
def test_b_frame_selection(sphere_path, gop):
    path = encode(
        sphere_path, "bframes.mp4", "-stream_loop", 5, "-i", sphere_path,
        "-vf", "setpts=PTS+11", "-bf", 2, "-g", gop, "-c:v", "mpeg4",
        "-sc_threshold", 1000000000, "-video_track_timescale", 25,
    )
    frames = inspect_frames(path)["frames"]
    assert any(frame["pict_type"] == "B" for frame in frames)
    assert [frame["pts"] for frame in frames] == list(range(11, 41))
    view = s.View(9, 5)
    with s.open(path, layout="equirect") as c:
        decoded = list(iter(c.next, None))
        assert [f.pts for f in decoded] == list(range(11, 41))
        assert c.decoded == 30
        rng = random.Random(360)
        for i in [*range(30), *rng.choices(range(30), k=100)]:
            selected = c.seek_pts(11 + i)
            assert selected.pts == decoded[i].pts
            assert selected.seconds == i / 25
            count = c.decoded
            np.testing.assert_array_equal(selected.render(view), decoded[i].render(view))
            assert c.decoded == count
        assert c.seek_pts(41) is None


def test_unknown_duration_stops_at_last_frame_end(sphere_path):
    path = encode(sphere_path, "short.mkv", "-i", sphere_path, "-c:v", "ffv1")
    assert "duration_ts" not in inspect_frames(path)["streams"][0]
    with s.open(path, layout="equirect") as c:
        assert c.seek(0.199).pts == 160
        for seconds in (0.2, 1.0):
            assert c.seek(seconds) is None
            assert c.next() is None
        assert c.seek(0).pts == 0


def test_auto_decoder_uses_software_for_a_codec_without_nvdec(sphere_path):
    path = encode(sphere_path, "software.mkv", "-i", sphere_path, "-c:v", "ffv1")
    view = s.View(13, 7)
    with s.open(path, layout="equirect") as source:
        expected = source.next().render(view)
    with s.open(path, layout="equirect", backend="auto") as source:
        assert source.info.backend == "cpu"
        assert source.info.fallback == "NVDEC unavailable for video codec"
        np.testing.assert_array_equal(source.next().render(view), expected)
    with pytest.raises(ValueError, match="NVDEC unavailable for video codec"):
        s.open(path, layout="equirect", backend="nvdec")


def test_gap_and_duplicate_timestamps(sphere_path):
    gap = encode(
        sphere_path, "gap.mkv", "-i", sphere_path, "-c:v", "ffv1",
        "-bsf:v", "setts=pts=2*PTS:dts=2*DTS",
    )
    with s.open(gap, layout="equirect") as c:
        with pytest.raises(ValueError, match="gap"):
            c.seek_pts(50)
        assert c.next() is None
        assert c.seek_pts(80).pts == 80
    duplicate = encode(
        sphere_path, "duplicate.mkv", "-i", sphere_path, "-vf", "setpts=trunc(N/2)",
        "-fps_mode", "passthrough", "-c:v", "ffv1",
    )
    with s.open(duplicate, layout="equirect") as c:
        assert c.next().pts == 0
        with pytest.raises(ValueError, match="non-increasing"):
            c.next()


def test_shorter_lens_with_different_time_base(sphere_path):
    path = encode(
        sphere_path, "pair.mp4", "-i", sphere_path, "-map", "0:v", "-map", "0:v",
        "-filter:v:0", "crop=180:180:0:0", "-filter:v:1", "crop=180:180:180:0,trim=end_frame=3",
        "-c:v", "mpeg4", "-bf", 0, "-video_track_timescale", 25,
    )
    # MP4 muxing uses one timescale for all video tracks. Double the second
    # track's media clock and sample deltas, preserving presentation times.
    data = bytearray(path.read_bytes())
    header = data.rindex(b"mdhd")
    deltas = data.rindex(b"stts")
    assert struct.unpack_from(">II", data, header + 16) == (25, 3)
    assert struct.unpack_from(">III", data, deltas + 8) == (1, 3, 1)
    struct.pack_into(">II", data, header + 16, 50, 6)
    struct.pack_into(">I", data, deltas + 16, 2)
    path.write_bytes(data)
    assert [v["time_base"] for v in inspect_frames(path)["streams"]] == ["1/25", "1/50"]
    append_camera(path)
    with s.open(path, lens="bare") as c:
        assert c.info.duration == pytest.approx(3 / 25)
        assert [f.pts for f in iter(c.next, None)] == [0, 1, 2]
        assert c.seek_pts(1).pts == 1
        assert c.next().pts == 2
        assert c.next() is None
        assert c.seek_pts(3) is None and c.next() is None
        assert c.seek(2 / 25).pts == 2


def test_first_lens_eof_preserves_second_lens_error(sphere_path):
    if not shutil.which("ffprobe"):
        pytest.skip("Synthetic bitstream test needs ffprobe")
    path = encode(
        sphere_path, "broken-pair.mp4", "-i", sphere_path, "-map", "0:v", "-map", "0:v",
        "-filter:v:0", "crop=180:180:0:0,trim=end_frame=3", "-filter:v:1", "crop=180:180:180:0",
        "-c:v", "mpeg4", "-g", 1, "-bf", 0, "-video_track_timescale", 25,
    )
    packets = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:1", "-show_entries",
        "packet=pos,size,pts", "-of", "json", path,
    ]))["packets"]
    assert [int(packet["pts"]) for packet in packets] == list(range(5))
    append_camera(path)
    with s.open(path, lens="bare") as source:
        assert [frame.pts for frame in iter(source.next, None)] == [0, 1, 2]

    packet = packets[3]
    pos, length = int(packet["pos"]), int(packet["size"])
    data = bytearray(path.read_bytes())
    data[pos + length // 2:pos + length] = bytes(length - length // 2)
    path.write_bytes(data)
    with s.open(path, lens="bare") as source:
        assert [source.next().pts for _ in range(3)] == [0, 1, 2]
        with pytest.raises((ValueError, RuntimeError), match="corrupt|decode|submit"):
            source.next()
        assert source.next() is None
        assert source.seek_pts(0).pts == 0


def test_reject_concealed_frame(sphere_path):
    if not shutil.which("ffprobe"):
        pytest.skip("Synthetic bitstream test needs ffprobe")
    clip = encode(sphere_path, "tail.mp4", "-i", sphere_path, "-c:v", "mpeg4",
                  "-g", 1, "-bf", 0, "-video_track_timescale", 25)
    packets = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "packet=pos,size,pts", "-of", "json", clip,
    ]))["packets"]
    assert [int(p["pts"]) for p in packets] == list(range(5))
    with s.open(clip, layout="equirect") as source:
        expected = source.next().render(s.View(65, 33))
        assert source.seek_pts(4).pts == 4

    # Keep the container, packet sizes, timestamps and picture header intact.
    # A permissive software decoder can conceal the broken macroblocks.
    packet = packets[-1]
    pos, length = int(packet["pos"]), int(packet["size"])
    data = bytearray(clip.read_bytes())
    data[pos + length // 2:pos + length] = bytes(length - length // 2)
    clip.write_bytes(data)
    with s.open(clip, layout="equirect") as source:
        held = source.next()
        with pytest.raises((ValueError, RuntimeError), match="corrupt|decode|submit"):
            while source.next() is not None:
                pass
        assert source.next() is None
        np.testing.assert_array_equal(held.render(s.View(65, 33)), expected)
        np.testing.assert_array_equal(source.seek_pts(0).render(s.View(65, 33)), expected)

@pytest.mark.parametrize("gop", [1, 10])
def test_missing_indexed_tail(sphere_path, gop):
    if not shutil.which("ffprobe"):
        pytest.skip("Synthetic packet boundaries require ffprobe")
    clip = encode(sphere_path, "short.mp4", "-i", sphere_path, "-c:v", "mpeg4",
                  "-g", gop, "-bf", 0, "-video_track_timescale", 100, "-movflags", "+faststart")
    packets = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "packet=pos,pts", "-of", "json", clip,
    ]))["packets"]
    assert [int(p["pts"]) for p in packets] == [0, 4, 8, 12, 16]
    with s.open(clip, layout="equirect") as source:
        assert source.seek_pts(19).pts == 16
        assert source.next() is None

    # Leave a complete front index but remove both final packets exactly at
    # a packet boundary. There is no partial packet for the decoder to reject.
    clip.write_bytes(clip.read_bytes()[:int(packets[3]["pos"])])
    with s.open(clip, layout="equirect") as source:
        assert [source.next().pts for _ in range(3)] == [0, 4, 8]
        with pytest.raises((ValueError, RuntimeError), match="truncated|read packet"):
            source.next()
        assert source.next() is None
        for t in (12, 16, 19):
            with pytest.raises((ValueError, RuntimeError), match="truncated|read packet"):
                source.seek_pts(t)
            assert source.next() is None
            assert source.seek_pts(0).pts == 0
        assert source.seek_pts(11).pts == 8
        with pytest.raises((ValueError, RuntimeError), match="truncated|read packet"):
            source.next()
        assert source.seek_pts(20) is None
