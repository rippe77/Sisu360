"""Private cross-project check of X4 camera keys, consumer audio and NVENC delivery."""

import argparse
from fractions import Fraction
import hashlib
import json
from math import lcm
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import wave

import numpy as np
import sisu360 as s
from sisucutai import camera, finish
from sisucutai.core import Catalog, Config

from bench_reference_shot import reference_delivery, sisu_delivery
from compare_fork import Mismatch, require

HZ = 48000
SIZE = 1920, 1080
RATES = {Fraction(30000, 1001): 30, Fraction(24): 24}


def command(*args):
    run = subprocess.run(list(map(str, args)), capture_output=True, timeout=180)
    require(run.returncode == 0, "external media check failed")
    return run.stdout


def audio_mix(folder, original, length_ms):
    """Use only the original camera track with normal consumer filtering and fades."""
    settings = folder / "test.toml"
    settings.write_text("data_root = 'data'\n[vision]\nbackend = 'mock'\n", encoding="utf-8")
    config = Config(settings)
    config.tools.update(ffmpeg=os.environ["FFMPEG"], ffprobe=os.environ["FFPROBE"])
    catalog = Catalog(config)
    try:
        finish.write_wave(config.root / "silent.wav", np.zeros((length_ms * 48, 2), np.float32))
        asset = dict(kind="x4", path=str(original), audio=True, start_s=0, format_start=0)
        catalog.put("manifest", "check", dict(id="check", assets=dict(camera=asset)))
        script = dict(manifest="check", music="silent.wav", credit="Silent bed", cues=[],
                      natural_db=[[0, 0]], music_db=[[0, 0]])
        shot = dict(shot_id="first", asset_id="camera", source_in_ms=length_ms,
                    source_out_ms=2 * length_ms, timeline_in_ms=0, timeline_out_ms=length_ms)
        data = dict(project="check", script=script, shots=[shot])
        mixed = finish.mix(catalog, data, folder)
    finally:
        catalog.db.close()
    with wave.open(str(mixed), "rb") as track:
        require((track.getnchannels(), track.getframerate(), track.getsampwidth()) == (2, HZ, 2),
                "expected 48 kHz stereo S16LE mix")
        pcm = track.readframes(track.getnframes())
    require(len(pcm) == length_ms * 48 * 4 and any(pcm), "silent or truncated mix")
    return mixed, pcm


def check_impulses(folder, length_ms):
    """An off-by-one sample or a millisecond slip must fail, including the fractional rate."""
    frames = length_ms * 48
    source = np.zeros((3 * frames, 2), np.float32)
    offsets = (frames // 3, 2 * frames // 3)
    source[frames - 1] = source[2 * frames] = .8
    for channel, index in enumerate(offsets):
        source[frames + index, channel] = .08
    sound = folder / "control.wav"
    finish.write_wave(sound, source)
    _, pcm = audio_mix(folder, sound, length_ms)
    samples = np.frombuffer(pcm, "<i2").reshape(-1, 2)
    require(tuple(np.argmax(np.abs(samples.astype(np.int32)), axis=0)) == offsets,
            "consumer mix shifted a stereo marker")
    return dict(samples=frames, stereo_peaks=offsets)


def consumer_keys(original, rate):
    count = RATES[rate]
    seconds = float(count / rate)
    media = dict(path=str(original), nominal_rate=str(rate))
    keys = [dict(t=i * seconds, yaw=yaw, pitch=-5, fov=110, ease="linear")
            for i, yaw in ((1, 68), (2, 100))]
    payload = camera.shot_spec(media, keys, SIZE, True, lens_profile="bare",
                               projection="stereographic", reference_frame="world")
    require((payload["width"], payload["height"]) == SIZE and payload["lens_profile"] == "bare"
            and payload["duration_frames"] == count and payload["sound"] == "none"
            and payload["frame_rate"] == dict(frames=rate.numerator, seconds=rate.denominator),
            "unexpected consumer camera clock")
    spec = s.ShotSpec()
    spec.fps_num, spec.fps_den, spec.duration_frames = rate.numerator, rate.denominator, count
    spec.width, spec.height = SIZE
    spec.bits = 16
    spec.projection, spec.stabilization = payload["projection"], payload["reference_frame"]
    for field in ("yaw_deg", "pitch_deg", "roll_deg", "horizontal_fov_deg",
                  "virtual_shutter_angle_deg", "source_time_s"):
        setattr(spec, field, [s.ShotKey(k["frame"], k["value"], k["ease"]) for k in payload[field]])
    return spec, payload


def check_movie(movie, rate, pcm, *, reordered):
    count = RATES[rate]
    info = json.loads(command(os.environ["FFPROBE"], "-v", "error", "-show_streams",
                              "-show_packets", "-of", "json", movie))
    video, sound = info["streams"]
    require(video["codec_name"] == "h264" and video["pix_fmt"] == "yuv420p"
            and (video["width"], video["height"]) == SIZE and Fraction(video["avg_frame_rate"]) == rate
            and video["color_range"] == "tv" and all(video[k] == "bt709" for k in
                ("color_space", "color_transfer", "color_primaries")), "video format mismatch")
    packets = [p for p in info["packets"] if p["codec_type"] == "video"]
    tick = Fraction(video["time_base"])
    require(sorted(p["pts"] * tick for p in packets) == [i / rate for i in range(count)]
            and all(p["duration"] * tick == 1 / rate for p in packets)
            and all(a["dts"] < b["dts"] for a, b in zip(packets, packets[1:]))
            and (reordered or all(p["pts"] == p["dts"] for p in packets)),
            "wrong presentation order or picture duration")
    require(sound["codec_name"] == "alac" and int(sound["sample_rate"]) == HZ and sound["channels"] == 2
            and Fraction(sound["start_time"]) == 0
            and sound["duration_ts"] * Fraction(sound["time_base"]) == count / rate,
            "wrong audio clock")
    restored = command(os.environ["FFMPEG"], "-v", "error", "-nostdin", "-xerror", "-i", movie,
                       "-map", "0:a", "-f", "s16le", "pipe:1")
    require(restored == pcm, "decoded sound differs from consumer mix")


def elementary(path):
    return command(os.environ["FFMPEG"], "-v", "error", "-nostdin", "-i", path, "-map", "0:v",
                   "-c:v", "copy", "-f", "h264", "pipe:1")


def signature(recording, payload, movie):
    """Match the full recording, portable consumer request and encoded H.264 payload."""
    request = payload.copy()
    del request["recording"]
    video = elementary(movie)
    require(video, "no encoded video")
    return dict(recording=recording, request=request, video=hashlib.sha256(video).hexdigest())


def check_original(folder, *, read_control=None, write_control=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("REFRAME360_RAW_")
           and k not in ("REFRAME360_INTERPOLATOR", "DEVENV_STATE")}
    original = Path(env["SISU360_ORIGINAL"]).resolve(strict=True)
    before = original.stat()
    info = s.inspect(original, lens="bare", motion=True, orientation="reframe")
    require(info.model == "Insta360 X4" and not info.proxy and info.mode == "standard"
            and info.motion_step_pts > 0, "expected standard bare X4 original")
    rate = Fraction(info.den, info.num * info.motion_step_pts)
    require(rate in RATES, "unexpected X4 rate")
    tracks = json.loads(command(env["FFPROBE"], "-v", "error", "-select_streams", "a:0", "-show_entries",
                                "stream=start_time,sample_rate:format=start_time", "-of", "json", original))
    track, = tracks["streams"]
    require(int(track["sample_rate"]) == HZ and Fraction(track["start_time"]) == 0
            and Fraction(tracks["format"]["start_time"]) == 0, "expected zero-based source audio")
    count = RATES[rate]
    length = count * 1000 / rate
    require(length.denominator == 1, "consumer requires integral milliseconds")
    mix, pcm = audio_mix(folder, original, int(length))
    spec, payload = consumer_keys(original, rate)
    args = SimpleNamespace(rate=rate, start_frame=count, frames=count, width=SIZE[0], height=SIZE[1],
                           projection=spec.projection, reference=env.get("SISU360_FORK"), original=True,
                           reference_decoder="nvdec", allow_vfi_fallback=True, backend="cuda", proxy=False,
                           bgr_pipe=True, stage_timing=False, prefetch=True)
    reference, port = folder / "fork.mp4", folder / "port.mp4"
    with original.open("rb") as source:
        recording = hashlib.file_digest(source, "sha256").hexdigest()
    if read_control is None:
        reference_delivery(args, env, payload, original, reference)
        control = signature(recording, payload, reference)
    else:
        control = json.loads(read_control.read_text(encoding="utf-8"))
    sisu_delivery(args, env, original, "", spec, port)
    require(signature(recording, payload, port) == control, "recording, camera keys or NVENC payload differ")
    combined = folder / "matched.mp4"
    command(env["FFMPEG"], "-v", "error", "-nostdin", "-xerror", "-i", port, "-i", mix,
            "-map", "0:v", "-map", "1:a", "-map_metadata", "-1", "-c:v", "copy", "-c:a", "alac",
            "-video_track_timescale", rate.numerator, "-movie_timescale", lcm(rate.numerator, HZ), combined)
    check_movie(combined, rate, pcm, reordered=True)
    require(hashlib.sha256(elementary(combined)).hexdigest() == control["video"],
            "mux changed the matched video")
    audio = folder / "mixed.pcm"
    audio.write_bytes(pcm)
    direct = folder / "direct.mp4"
    diag = command(env["SISU360_EXPORT"], original, audio, direct, 2, count, "consumer")
    peak, total = map(int, diag.split())
    require(0 < peak < total, "writer buffered the entire clip")
    check_movie(direct, rate, pcm, reordered=False)
    spec.bits = 8
    shot = s.open_shot(original, spec, lens="bare")
    pixels = command(env["FFMPEG"], "-v", "error", "-nostdin", "-xerror", "-i", direct,
                     "-map", "0:v", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1")
    pictures = np.frombuffer(pixels, np.uint8).reshape((count, SIZE[1], SIZE[0], 3))
    errors = [float(np.mean(np.abs(image.astype(np.int16) - shot.render(index))))
              for index, image in enumerate(pictures)]
    require(max(errors) < 4, "direct writer image differs from the CPU shot")
    after = original.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            "source size or modification time changed")
    if write_control is not None:
        with write_control.open("x", encoding="utf-8") as file:
            json.dump(control, file, allow_nan=False)
    return dict(rate=str(rate), frames=count, samples=len(pcm) // 4, matched_h264=True,
                replay=read_control is not None,
                direct_mean_bgr_error=float(np.mean(errors)), direct_max_bgr_error=max(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", action="store_true", help="also check a confirmed bare X4 original")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--write-control", type=Path, help="save a new private fork control")
    controls.add_argument("--read-control", type=Path, help="compare another installation to that control")
    opts = parser.parse_args()
    if (opts.write_control or opts.read_control) and not opts.original:
        parser.error("controls require --original")
    try:
        for rate, count in RATES.items():
            with TemporaryDirectory() as work:
                spec, _ = consumer_keys(Path(work) / "control.insv", rate)
                require(spec.duration_frames == count and spec.virtual_shutter_angle_deg[0].value == 0,
                        "unexpected consumer shutter or duration")
                print(json.dumps(check_impulses(Path(work), int(count * 1000 / rate))))
        if opts.original:
            with TemporaryDirectory() as work:
                print(json.dumps(check_original(Path(work), read_control=opts.read_control,
                                                write_control=opts.write_control)))
    except Mismatch as error:
        parser.error(str(error))
    except Exception:
        parser.error("check the local consumer, fixtures, GPU writer and FFmpeg programs")


if __name__ == "__main__":
    main()
