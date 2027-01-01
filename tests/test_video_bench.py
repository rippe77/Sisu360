"""Exercise an installed wheel with a temporary video-only encoder output."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from fixtures_h264 import software_encoder
from sphere import sphere


def diagnostic(tmp_path, *extra):
    clip = tmp_path / "private-name.y4m"
    sphere(clip)
    program = Path(__file__).resolve().parents[1] / "examples" / "video_bench.py"
    result = subprocess.run(
        [sys.executable, str(program), "--layout", "equirect", "--width", "256",
         "--height", "144", "--frames", "4", "--step", "1", "--rate", "25",
         "--start-pts", "1", *extra], cwd=tmp_path,
        env=dict(os.environ, SISU360_ORIGINAL=str(clip), TMPDIR=str(tmp_path), TEMP=str(tmp_path)),
        text=True, capture_output=True, timeout=60,
    )
    assert "private-name" not in result.stdout + result.stderr
    assert str(tmp_path) not in result.stdout + result.stderr
    assert list(tmp_path.iterdir()) == [clip]
    return result


@pytest.mark.parametrize("extra,expected", [
    (["--rate", "24"], "declared frame rate"),
    (["--height", "97"], "even video dimensions"),
    (["--layout", "insta"], "verified lens profile"),
    (["--frames", "0"], "count or rate"),
])
def test_video_rejected(tmp_path, extra, expected):
    result = diagnostic(tmp_path, *extra)
    assert result.returncode and expected in result.stderr and not result.stdout


def encoder():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Video diagnostic needs FFmpeg tools")
    if os.environ.get("SISU360_TEST_NVENC") == "1":
        return "h264_nvenc"
    return software_encoder()


def test_openh264_command(tmp_path, monkeypatch):
    from fractions import Fraction
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import video_bench as video

    args = SimpleNamespace(encoder="libopenh264", width=1920, height=1080,
                           rate=Fraction(30000, 1001))
    command = video.command(tmp_path / "clip.mp4", args)
    assert "-crf" not in command and "-preset" not in command
    assert command[command.index("-allow_skip_frames") + 1] == "0"
    assert command[command.index("-rc_mode") + 1] == "bitrate"
    assert int(command[command.index("-b:v") + 1]) > 0


def test_reject_concealed_output(tmp_path, monkeypatch):
    """A decoder may conceal damage, return success and report every expected PTS."""
    from fractions import Fraction
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import compare
    import video_bench as video

    clip = tmp_path / "private-output.mp4"
    args = SimpleNamespace(frames=4, width=256, height=144, rate=Fraction(25))
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=256x144:r=25",
        "-frames:v", "4", "-g", "1", "-c:v", encoder(), "-colorspace", "bt709",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", clip,
    ], check=True)
    video.verify(clip, args)
    compare.probe(clip, args)
    packet = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "packet=pos,size", "-of", "json", clip,
    ]))["packets"][-1]
    # Keep the container index, timestamps and picture header intact.
    pos, size = int(packet["pos"]), int(packet["size"])
    data = bytearray(clip.read_bytes())
    data[pos + size // 2:pos + size] = bytes(size - size // 2)
    clip.write_bytes(data)

    for probe, error in ((video.verify, video.Mismatch), (compare.probe, compare.Mismatch)):
        with pytest.raises(error, match="probe") as failure:
            probe(clip, args)
        assert "private" not in str(failure.value) and str(tmp_path) not in str(failure.value)


@pytest.mark.parametrize("reuse,prefetch,mode", [
    (False, False, "bilinear"), (True, False, "cubic"), (True, True, "cubic"),
    (True, True, "bilinear_2x2"),
])
def test_video_full_count(tmp_path, reuse, prefetch, mode):
    codec = encoder()
    flags = ["--reuse-output", "--interpolation", mode] if reuse else []
    if prefetch:
        flags.append("--prefetch")
    result = diagnostic(tmp_path, "--encoder", codec, *flags)
    assert result.returncode == 0, result.stderr
    stats = json.loads(result.stdout)
    assert stats.get("reuse_output", False) is reuse
    assert stats.get("prefetch", False) is prefetch
    assert ("decode_wait" in stats) is prefetch and ("decode" in stats) is not prefetch
    assert stats["interpolation"] == mode and stats["pixel_revision"] > 0
    assert stats["video_only"] and stats["frames"] == 4 and stats["decoded"] == 5
    assert stats["verified_s"] >= stats["encoded_s"] > 0
    assert stats["output_bytes"] > 0 and stats["encoder"] == codec
    assert stats["verified_fps"] == pytest.approx(4 / stats["verified_s"])


@pytest.mark.parametrize("flags", [[], ["--prefetch"]])
def test_video_short_input(tmp_path, flags):
    result = diagnostic(tmp_path, "--encoder", encoder(), "--frames", "6", *flags)
    assert result.returncode and "ended early" in result.stderr and not result.stdout


def test_encoded_difference(tmp_path, monkeypatch):
    from fractions import Fraction
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import video_bench as video

    options = SimpleNamespace(encoder=encoder(), frames=4, width=256, height=144, rate=Fraction(25))
    dark, light = tmp_path / "dark.mp4", tmp_path / "light.mp4"
    for path, code in ((dark, 0), (light, 255)):
        subprocess.run(video.command(path, options), check=True,
                       input=bytes([code]) * 6 * options.frames * options.width * options.height)
    same = video.encoded_difference(dark, dark, options)
    assert same["identical"] and same["psnr_db"] is None and same["mae"] == 0
    different = video.encoded_difference(dark, light, options)
    assert different["worst_frame_p95"] >= 250 and different["psnr_db"] < 1
    options.rate = Fraction(24)
    with pytest.raises(video.Mismatch, match="timestamp"):
        video.encoded_difference(dark, light, options)


def test_video_reuse_pixels(tmp_path, monkeypatch):
    from fractions import Fraction
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import video_bench as video

    clip = tmp_path / "changing.y4m"
    sphere(clip)
    monkeypatch.setenv("SISU360_ORIGINAL", str(clip))
    options = SimpleNamespace(encoder=encoder(), frames=5, width=256, height=144, rate=Fraction(25),
                              backend="cpu", layout="equirect", lens=None, stabilization="camera",
                              projection="stereographic", start_pts=0, step=73, yaw=0, fov=90)
    paths = [tmp_path / name for name in ("fresh.mp4", "reused.mp4")]
    for path, reuse in zip(paths, (False, True), strict=True):
        options.reuse_output = reuse
        report = video.run(options, path)
        assert report["decoded"] == 5
    assert video.encoded_difference(*paths, options)["identical"]
    options.prefetch = True
    prefetched = tmp_path / "prefetched.mp4"
    report = video.run(options, prefetched)
    assert report["decoded"] == 5 and report["prefetch"]
    assert video.encoded_difference(paths[0], prefetched, options)["identical"]


@pytest.mark.parametrize("failure", ["decode", "render"])
def test_prefetch_failure_joins_reader(tmp_path, monkeypatch, failure):
    from fractions import Fraction
    from threading import Event
    from types import SimpleNamespace
    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import video_bench as video

    started, release, finished = Event(), Event(), Event()
    reads = []

    class First:
        pts = 0

        def render(self, view):
            try:
                assert started.wait(5)
                if failure == "render":
                    raise RuntimeError("failed render")
                return np.zeros((144, 256, 3), dtype=np.uint16)
            finally:
                release.set()

    class Source:
        info = SimpleNamespace(transfer="bt709", primaries="bt709", matrix="bt709",
                               fps=25, num=1, den=25, proxy=False)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            assert finished.is_set()

        def seek_pts(self, pts):
            assert pts == 0
            return First()

        def next(self):
            reads.append(1)
            started.set()
            try:
                assert release.wait(5)
                raise RuntimeError("failed decode")
            finally:
                finished.set()

    monkeypatch.setenv("SISU360_ORIGINAL", "synthetic")
    monkeypatch.setattr(video.s, "open", lambda *args, **kw: Source())
    args = SimpleNamespace(encoder=encoder(), frames=3, width=256, height=144, rate=Fraction(25),
                           backend="cpu", layout="equirect", lens=None, stabilization="camera",
                           projection="stereographic", start_pts=0, step=73, yaw=0, fov=90,
                           prefetch=True, reuse_output=False)
    with pytest.raises(RuntimeError, match=f"failed {failure}"):
        video.run(args, tmp_path / "aborted.mp4")
    assert reads == [1]
