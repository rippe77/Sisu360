"""Verify video-only NVENC output from the installed wheel and OpenCV SDK."""

import json
import os
import subprocess
from fractions import Fraction
from math import lcm

import numpy as np
import pytest
import sisu360 as s

from test_decode_gpu import make_pair


@pytest.mark.skipif(os.getenv("SISU360_TEST_NVENC") != "1", reason="optional OpenCV NVENC")
def test_capture_opencv_nvenc(tmp_path):
    import cv2 as cv

    path = make_pair(tmp_path / "pair.mp4")
    output = str(tmp_path / "preview.h264")
    width, height, count, rate = 320, 180, 8, 30
    target = cv.cuda.GpuMat(height, width, cv.CV_8UC3)
    params = cv.cudacodec.EncoderParams()
    # OpenCV's raw sink cannot accept the DTS delay of reordered pictures.
    params.tuningInfo = cv.cudacodec.ENC_TUNING_INFO_LOW_LATENCY
    writer = cv.cudacodec.createVideoWriter(output, (width, height), cv.cudacodec.H264, rate,
                                           cv.cudacodec.BGR, params)
    expected = []
    try:
        with s.VideoCapture(path, backend="cuda", lens="bare",
                            view=s.View(width, height)) as camera:
            for index in range(count):
                assert camera.grab() and camera.pts == 4 * index
                assert camera.retrieve_into(target, yaw=6 * index)
                writer.write(target)
                expected.append(camera.retrieve(yaw=6 * index)[1])
            assert camera.decoded == 2 * count
    finally:
        writer.release()

    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-f", "h264", "-count_frames", "-show_entries",
        "stream=codec_name,width,height,time_base,nb_read_frames:packet=duration",
        "-show_packets", "-of", "json", output,
    ]))
    stream, = probe["streams"]
    tick = Fraction(stream.pop("time_base"))
    assert stream == dict(codec_name="h264", width=width, height=height, nb_read_frames=str(count))
    durations = [int(packet["duration"]) * tick for packet in probe["packets"]]
    assert durations == [Fraction(1, rate)] * count
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "h264", "-i", output, "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ])
    images = np.frombuffer(data, np.uint8).reshape(count, height, width, 3)
    # Disk output is lossy. Compare every frame to its own virtual view so a
    # stale GPU surface, missing colour conversion or repeated frame fails.
    delta = images.astype(np.float32) - np.asarray(expected)
    assert np.max(np.mean(delta ** 2, axis=(1, 2, 3))) < 330


@pytest.mark.skipif(os.getenv("SISU360_TEST_NVENC") != "1", reason="optional OpenCV NVENC")
@pytest.mark.parametrize(("rate", "count"), [
    (Fraction(30000, 1001), 10),
    (Fraction(30000, 1001), 7),
    (Fraction(30000, 1001), 8),
    (Fraction(24), 7),
])
def test_nvenc_stream_preserves_exact_video_and_nearest_audio_boundary(tmp_path, rate, count):
    import cv2 as cv

    raw = tmp_path / "nv12.h264"
    movie = tmp_path / "fractional.mp4"
    width, height = 320, 180
    target = cv.cuda.GpuMat(height * 3 // 2, width, cv.CV_8UC1)
    chart = np.empty((height * 3 // 2, width), np.uint8)
    chart[:height, width//2:] = 195
    chart[height:, 0::2], chart[height:, 1::2] = 100, 145
    params = cv.cudacodec.EncoderParams()
    params.tuningInfo = cv.cudacodec.ENC_TUNING_INFO_LOW_LATENCY
    writer = cv.cudacodec.createVideoWriter(str(raw), (width, height), cv.cudacodec.H264, float(rate),
                                           cv.cudacodec.NV_NV12, params)
    expected = []
    try:
        for i in range(count):
            chart[:height, :width//2] = 32 + 15*i
            target.upload(chart)
            writer.write(target)
            expected.append(chart.copy())
    finally:
        writer.release()

    probe_args = ["ffprobe", "-v", "error", "-show_streams", "-show_packets", "-of", "json"]
    raw_probe = json.loads(subprocess.check_output([*probe_args, "-f", "h264", raw]))
    raw_duration = 1 / (rate * Fraction(raw_probe["streams"][0]["time_base"]))
    assert raw_duration.denominator == 1
    sample_rate = 48000
    endpoint = count * sample_rate / rate
    sample_count = int(endpoint + Fraction(1, 2))
    audio = np.zeros(sample_count, dtype="<i2")
    audio[[sample_count // 2, -1]] = [12000, -12000]

    # This fixture supplies limited-range BT.709 NV12 directly. Assign its
    # known color metadata and reconstruct the exact packet clock at muxing.
    ffmpeg = ["ffmpeg", "-v", "error", "-nostdin"]
    if native_mux := os.getenv("SISU360_TEST_NATIVE_MUX"):
        mux_options = ["1", str(rate.numerator), str(rate.denominator)]
        pcm = tmp_path / "source.pcm"
        pcm.write_bytes(audio.tobytes())
        subprocess.run([native_mux, raw, pcm, movie, *mux_options], check=True)
        pcm.write_bytes(audio[:-1].tobytes())
        partial = tmp_path / "incomplete.mp4"
        failed = subprocess.run([native_mux, raw, pcm, partial, *mux_options], capture_output=True)
        assert failed.returncode and b"video and audio coverage differ" in failed.stderr
        assert not partial.exists() and not partial.with_suffix(".mp4.mux-work").exists()
    else:
        h264 = (f"h264_metadata=tick_rate={2*rate.numerator}/{rate.denominator}:fixed_frame_rate_flag=1:"
                "colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0")
        timing = f"setts=pts=N*{raw_duration}:dts=N*{raw_duration}:duration={raw_duration}"
        subprocess.run([
            *ffmpeg, "-f", "h264", "-i", raw, "-f", "s16le", "-ar", str(sample_rate), "-ac", "1",
            "-i", "pipe:0", "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "alac",
            "-bsf:v", f"{h264},{timing}", "-video_track_timescale", str(rate.numerator),
            "-movie_timescale", str(lcm(rate.numerator, sample_rate)), movie,
        ], input=audio.tobytes(), check=True)
    probe = json.loads(subprocess.check_output([*probe_args, movie]))
    video, sound = probe["streams"]
    assert Fraction(video["time_base"]) == 1 / Fraction(rate.numerator)
    assert Fraction(video["avg_frame_rate"]) == rate
    assert video["color_range"] == "tv"
    assert {video[key] for key in ("color_space", "color_primaries", "color_transfer")} == {"bt709"}
    assert int(sound["sample_rate"]) == sample_rate
    assert int(sound["duration_ts"]) * Fraction(sound["time_base"]) == Fraction(sample_count, sample_rate)
    pictures = [packet for packet in probe["packets"] if packet["codec_type"] == "video"]
    assert [int(packet["pts"]) for packet in pictures] == [i * rate.denominator for i in range(count)]
    assert [int(packet["duration"]) for packet in pictures] == [rate.denominator] * count
    encoded = subprocess.check_output([
        *ffmpeg, "-i", movie, "-map", "0:v:0", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1",
    ])
    actual = np.frombuffer(encoded, np.uint8).reshape((count, *chart.shape))
    assert np.max(np.mean((actual.astype(np.float32) - expected) ** 2, axis=(1, 2))) < 4
    decoded_audio = subprocess.check_output([
        *ffmpeg, "-i", movie, "-map", "0:a:0", "-f", "s16le", "pipe:1",
    ])
    assert decoded_audio == audio.tobytes()


@pytest.mark.skipif(os.getenv("SISU360_TEST_NVENC") != "1", reason="optional OpenCV NVENC")
@pytest.mark.parametrize(("width", "height", "red_luma_chroma"), [
    (320, 180, (81, 90, 240)),
    (1920, 1080, (63, 102, 240)),
    (3840, 2160, (63, 102, 240)),
])
def test_opencv_bgr_nvenc_checks_the_color_codes_at_each_size(tmp_path, width, height, red_luma_chroma):
    import cv2 as cv

    output = tmp_path / "red.h264"
    target = cv.cuda.GpuMat(height, width, cv.CV_8UC3)
    target.upload(np.full((height, width, 3), (0, 0, 255), np.uint8))
    params = cv.cudacodec.EncoderParams()
    params.tuningInfo = cv.cudacodec.ENC_TUNING_INFO_LOW_LATENCY
    writer = cv.cudacodec.createVideoWriter(str(output), (width, height), cv.cudacodec.H264, 30,
                                           cv.cudacodec.BGR, params)
    try:
        writer.write(target)
    finally:
        writer.release()

    # A red patch distinguishes BT.601 from BT.709 by code value even
    # when the encoded elementary stream lacks usable color tags.
    decoded = subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "h264", "-i", output, "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1",
    ])
    yuv = np.frombuffer(decoded, np.uint8).reshape((height * 3 // 2, width))
    red = (yuv[height//2, width//2], *yuv[height + height//4, width//2:width//2+2])
    np.testing.assert_allclose(red, red_luma_chroma, rtol=0, atol=2)
