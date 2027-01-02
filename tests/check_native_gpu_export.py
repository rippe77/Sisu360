"""Verify the in-memory OpenCV NVENC test on an approved bare X4 original."""

from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import sisu360 as s


RATE = Fraction(30000, 1001)
WIDTH, HEIGHT, FIRST = 1920, 1080, 30
FFMPEG = ["ffmpeg", "-v", "error", "-nostdin"]


def command(*args):
    p = subprocess.run(list(map(str, args)), capture_output=True, timeout=120)
    if p.returncode:
        raise RuntimeError(f"{Path(args[0]).name} failed ({p.returncode})")
    return p.stdout


def probe(path, *args):
    return json.loads(command("ffprobe", "-v", "error", *args, "-of", "json", path))


def shot_spec(count):
    spec = s.ShotSpec()
    spec.width, spec.height, spec.duration_frames, spec.bits = WIDTH, HEIGHT, count, 8
    spec.fps_num, spec.fps_den, spec.projection = RATE.numerator, RATE.denominator, "stereographic"

    def key(index, value):
        return s.ShotKey(index, value, "linear")

    spec.source_time_s = [key(i, float((FIRST+i) / RATE)) for i in (0, count)]
    spec.yaw_deg = [key(0, 68), key(count, 100)]
    spec.pitch_deg = [key(0, -5)]
    spec.horizontal_fov_deg = [key(0, 110)]
    spec.virtual_shutter_angle_deg = [key(0, 180)]
    return spec


def mixed_control(executable, original, sound_path, output, channels, count):
    """Cancel in the middle clip, then compare the drained streams from two fresh writers."""
    args = [str(x) for x in (executable, original, sound_path, output, channels, count)]
    cancelled = subprocess.run([*args, "cancel-prefetch"], capture_output=True, timeout=120)
    assert cancelled.returncode and b"cancelled during shot" in cancelled.stderr
    assert not output.exists() and not output.with_suffix(".mp4.mux-work").exists()
    control = output.with_name("sequential.mp4")
    command(executable, original, sound_path, control, channels, count, "mixed")
    encoded = command(*args, "mixed-prefetch")

    def payload(path):
        return command(*FFMPEG, "-i", path, "-map", "0:v:0", "-c", "copy", "-f", "h264", "pipe:1")

    assert payload(output) == payload(control)
    assert probe(output, "-show_packets")["packets"] == probe(control, "-show_packets")["packets"]
    assert command(*FFMPEG, "-i", control, "-map", "0:a:0", "-f", "s16le", "pipe:1") == sound_path.read_bytes()
    return encoded


def check(original, executable, count, *, mixed=False):
    before = original.stat()
    evidence = s.inspect(original, lens="bare", motion=True, orientation="reframe")
    assert evidence.model == "Insta360 X4" and evidence.mode == "standard"
    assert Fraction(evidence.den, evidence.num * evidence.motion_step_pts) == RATE
    audio = next(stream for stream in probe(original, "-show_streams")["streams"]
                 if stream["codec_type"] == "audio")
    channels, hz = audio["channels"], int(audio["sample_rate"])
    assert hz == 48000 and Fraction(audio["start_time"]) == 0
    start = FIRST * hz / RATE
    assert start.denominator == 1
    stop = int(start + count * hz / RATE + Fraction(1, 2))
    pcm = command(*FFMPEG, "-i", original, "-map", "0:a:0",
                  "-af", f"atrim=start_sample={start}:end_sample={stop}", "-f", "s16le", "pipe:1")
    assert len(pcm) == (stop - start) * channels * 2
    total = 3 * count if mixed else count
    offset = count if mixed else 0
    if mixed:
        # Round cumulative boundaries. Three separately rounded clips lose a sample.
        boundaries = [int(i * hz / RATE + Fraction(1, 2)) for i in (count, 2 * count, total)]
        assert boundaries == [11211, 22422, 33634]
        first, second, end = boundaries
        track = np.zeros((end, channels), dtype="<i2")
        track[first:second] = np.frombuffer(pcm, "<i2").reshape(-1, channels)
        track[first - 1], track[second], track[-1] = 12000, -12000, 7000
        pcm = track.tobytes()
    with TemporaryDirectory() as directory:
        directory = Path(directory)
        sound_path, output = directory / "source.pcm", directory / "export.mp4"
        sound_path.write_bytes(pcm)
        if mixed:
            encoded = mixed_control(executable, original, sound_path, output, channels, count)
        else:
            encoded = command(executable, original, sound_path, output, channels, count)
        peak_bytes, total_bytes = map(int, encoded.split())
        assert 0 < peak_bytes < total_bytes, "exporter buffered the entire encoded shot"
        expected = {sound_path.name, output.name}
        if mixed:
            expected.add("sequential.mp4")
        assert {file.name for file in directory.iterdir()} == expected

        info = probe(output, "-show_streams", "-show_packets")
        video, sound = info["streams"]
        ticks = [packet for packet in info["packets"] if packet["codec_type"] == "video"]
        assert [int(packet["pts"]) for packet in ticks] == [RATE.denominator*i for i in range(total)]
        assert all(packet["pts"] == packet["dts"] for packet in ticks)
        assert all(int(packet["duration"]) == RATE.denominator for packet in ticks)
        assert Fraction(video["time_base"]) == Fraction(1, RATE.numerator)
        assert Fraction(video["avg_frame_rate"]) == RATE
        assert video["color_range"] == "tv"
        assert {video[key] for key in ("color_space", "color_primaries", "color_transfer")} == {"bt709"}
        assert Fraction(sound["start_time"]) == 0
        assert int(sound["duration_ts"]) * Fraction(sound["time_base"]) == Fraction(len(pcm), 2*channels*hz)
        assert command(*FFMPEG, "-i", output, "-map", "0:a:0", "-f", "s16le", "pipe:1") == pcm
        decoded = command(*FFMPEG, "-i", output, "-map", "0:v:0",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1")
        pictures = np.frombuffer(decoded, np.uint8).reshape((total, HEIGHT, WIDTH, 3))
        shot = s.open_shot(original, shot_spec(count), lens="bare")
        errors = []
        for i, picture in enumerate(pictures):
            reference = shot.render(i-offset) if offset <= i < offset+count else 20 + 10*i
            errors.append(float(np.mean(np.abs(picture.astype(np.int16) - reference))))
        assert max(errors) < 4, "encoded picture differs from its reference render"
    after = original.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    return dict(width=WIDTH, height=HEIGHT, exact_rate=str(RATE), video_frames=total,
                mixed_prefetch=mixed,
                audio_samples_per_channel=len(pcm) // (2*channels), audio_channels=channels,
                mean_bgr_error=float(np.mean(errors)), max_frame_bgr_error=max(errors),
                peak_callback_bytes=peak_bytes, encoded_bytes=total_bytes)


def main():
    try:
        original = Path(os.environ["SISU360_ORIGINAL"])
        executable = Path(os.environ["SISU360_NATIVE_GPU_EXPORT"])
        results = [check(original, executable, count) for count in (7, 10)]
        results.append(check(original, executable, 7, mixed=True))
    except (OSError, RuntimeError, ValueError, KeyError, AssertionError, StopIteration, subprocess.SubprocessError) as error:
        print(f"Native GPU export check failed ({type(error).__name__}).")
        return 1
    print(json.dumps(results, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
