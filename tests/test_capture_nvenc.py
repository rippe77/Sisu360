"""Verify video-only NVENC output from the installed wheel and OpenCV SDK."""

import json
import os
import subprocess
from fractions import Fraction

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
