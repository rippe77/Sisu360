"""Synthetic flat / moving 360 / flat cut with original PCM and lossless FFmpeg output."""
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import sisu360 as s


FPS = Fraction(30000, 1001)
HZ = 48000
WIDTH, HEIGHT = 96, 54
# All cuts are exact audio samples even though each frame is 1601.6 samples.
LEAD, FIRST, SECOND, END = 5, 5, 15, 20


def samples(frame):
    exact = frame * HZ / FPS
    assert exact.denominator == 1
    return int(exact)


def ffmpeg(*args, data=b""):
    return subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-xerror", "-filter_threads", "1",
        "-filter_complex_threads", "1", *args,
    ], input=data, stdout=subprocess.PIPE, check=True, timeout=30).stdout


def raw(size, pixel_format):
    return ["-f", "rawvideo", "-pixel_format", pixel_format, "-video_size", size,
            "-framerate", str(FPS), "-i", "pipe:0"]


def recording(folder, start, stop, click):
    """Burn the global frame number into the original luma, including the spherical seam."""
    spherical = start == FIRST
    w, h = (192, 96) if spherical else (WIDTH, HEIGHT)
    count = 2*LEAD + stop-start
    levels = np.full(count, 230, dtype=np.uint8)
    levels[LEAD:-LEAD] = 24 + 10*np.arange(start, stop)
    y, x = np.indices((h, w))
    # A visible grid moves with the camera. Leave a quiet band for the source ID.
    outside = np.minimum(x, w-1-x) > 8 if spherical else np.abs(x-w//2) > 8
    grid = np.uint8(12 * (((x//8 + y//8) % 2) * outside))
    planes = levels[:, None, None] + grid
    chroma = bytes([128]) * (w*h//2)
    video = b"".join(frame.tobytes() + chroma for frame in planes)

    # Guard clicks just outside the half-open trim must never reach the output.
    sound = np.zeros(samples(count), dtype="<i2")
    sound[samples(LEAD)-1] = sound[samples(count-LEAD)] = 30000
    sound[samples(LEAD)] = click
    pcm = folder / f"{start}.pcm"
    pcm.write_bytes(sound.tobytes())
    clip = folder / f"{start}.nut"
    ffmpeg(*raw(f"{w}x{h}", "yuv420p"), "-f", "s16le", "-ar", str(HZ), "-ac", "1", "-i", pcm,
           "-c:v", "ffv1", "-threads:v", "1", "-c:a", "pcm_s16le", clip, data=video)
    return clip


def moving_preview(path):
    from preview import frames_at, from_y_up

    images = []
    with s.open(path, layout="equirect", backend="cpu") as source:
        ticks = Fraction(source.info.den, source.info.num) / FPS
        assert ticks.denominator == 1
        count = SECOND-FIRST
        times = [source.info.start_pts + (LEAD+i)*int(ticks) for i in range(count)]
        for i, frame in enumerate(frames_at(source, times)):
            assert frame.pts == times[i]
            t = i/(count-1)
            smooth = t*t*(3-2*t)
            pose = from_y_up(dict(yaw=(359 + 2*smooth) % 360 - 180, pitch=-5 + 10*smooth,
                                  roll=-12 + 24*smooth, fov=110 - 25*smooth))
            images.append(frame.render(s.View(WIDTH, HEIGHT, projection="stereographic", **pose)))
    assert len(images) == count
    return np.stack(images)


def assemble(folder):
    left = recording(folder, 0, FIRST, 0)
    middle = recording(folder, FIRST, SECOND, 10000)
    right = recording(folder, SECOND, END, -10000)
    projected = moving_preview(middle)
    graph = []
    for i, length in enumerate((FIRST, SECOND-FIRST, END-SECOND)):
        if i != 1:
            graph.append(f"[{i}:v]trim=start_frame={LEAD}:end_frame={LEAD+length},"
                         f"setpts=PTS-STARTPTS,format=bgr24[v{i}]")
        graph.append(f"[{i}:a]atrim=start_sample={samples(LEAD)}:end_sample={samples(LEAD+length)},"
                     f"asetpts=PTS-STARTPTS[a{i}]")
    graph.extend(["[v0][3:v][v2]concat=n=3:v=1:a=0[v]", "[a0][a1][a2]concat=n=3:v=0:a=1[a]"])
    output = folder / "mixed.nut"
    ffmpeg("-i", left, "-i", middle, "-i", right, *raw(f"{WIDTH}x{HEIGHT}", "bgr24"),
           "-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]",
           "-c:v", "ffv1", "-threads:v", "1", "-pix_fmt", "bgr0", "-fps_mode", "passthrough",
           "-enc_time_base:v", "1:30000", "-c:a", "pcm_s16le", output, data=projected.tobytes())
    return output, projected


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Synthetic cut requires FFmpeg and FFprobe")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
        output, projected = assemble(tmp_path_factory.mktemp("mixed"))
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,time_base,sample_rate:frame=media_type,pts,nb_samples",
        "-of", "json", output,
    ], timeout=30))
    video = ffmpeg("-i", output, "-map", "0:v", "-fps_mode", "passthrough",
                   "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1")
    sound = ffmpeg("-i", output, "-map", "0:a", "-f", "s16le", "pipe:1")
    pictures = np.frombuffer(video, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
    np.testing.assert_array_equal(pictures[FIRST:SECOND], projected)
    return probe, pictures, np.frombuffer(sound, "<i2")


def verify(probe, pictures, audio):
    video, sound = probe["streams"]
    assert video["codec_type"] == "video" and sound["codec_type"] == "audio"
    assert int(sound["sample_rate"]) == HZ
    frames = [f for f in probe["frames"] if f["media_type"] == "video"]
    assert len(frames) == len(pictures) == END
    for i, frame in enumerate(frames):
        assert frame["pts"] * Fraction(video["time_base"]) == i / FPS
        # The source ID detects duplicated or dropped pictures even on a fresh output clock.
        expected = (24 + 10*i - 16)*255/219
        assert abs(float(pictures[i, HEIGHT//2, WIDTH//2, 0]) - expected) < 3
    cursor = 0
    for frame in probe["frames"]:
        if frame["media_type"] == "audio":
            assert frame["pts"] * Fraction(sound["time_base"]) == Fraction(cursor, HZ)
            cursor += frame["nb_samples"]
    assert cursor == len(audio) == samples(END)
    hits = np.flatnonzero(audio)
    assert audio[hits].tolist() == [10000, -10000]
    for sample, cut in zip(hits, (FIRST, SECOND), strict=True):
        assert abs(int(sample) - samples(cut)) <= HZ / FPS


def test_timeline(mixed):
    verify(*mixed)


@pytest.mark.parametrize("fault", ["short", "duplicate", "video_pts", "audio_pts", "late", "missing"])
def test_failed_checks(mixed, fault):
    metadata, pictures, audio = mixed
    probe = json.loads(json.dumps(metadata))
    broken = pictures.copy()
    sound = audio.copy()
    if fault == "short":
        broken = broken[:-1]
    elif fault == "duplicate":
        broken[SECOND] = broken[SECOND-1]
    elif fault.endswith("_pts"):
        kind = fault.split("_")[0]
        next(f for f in probe["frames"] if f["media_type"] == kind)["pts"] += 1
    elif fault == "late":
        sound = np.roll(sound, 1602)
    else:
        sound[samples(FIRST)] = 0
    with pytest.raises(AssertionError):
        verify(probe, broken, sound)
