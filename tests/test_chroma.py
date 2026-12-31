"""Synthetic per-frame chroma siting on a packed dual-fisheye source."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest
import sisu360 as s

from fixtures_camera import append_camera


def sensor(path):
    # The front axis hits luma (64, 64) in the left half, without distortion.
    lens = [1, 48, 48, 64, 64, 0, 0, 90] + [0] * 8 + [256, 128, 0]
    append_camera(path, {54: "_".join(map(str, [2] + lens * 2))}, side=128)


def stripes():
    y = np.full((128, 256), 128, dtype=np.uint8)
    row, col = np.indices((64, 128), dtype=np.uint8)
    return y, 96 + 64*(col % 2), 96 + 64*(row % 2)


def center_bgr(planes, dx, dy):
    # First chroma sample at luma (dx, dy). Independently interpolate the four neighbours.
    y, *uv = planes
    vx = np.array([dx/2, 1-dx/2])
    vy = np.array([dy/2, 1-dy/2])
    cb, cr = (vy @ plane[31:33, 31:33] @ vx - 128 for plane in uv)
    bgr = (float(y[64, 64])-16)/219 + np.array(
        [1.8556*cb, -.187324*cb-.468124*cr, 1.5748*cr]) / 224
    return np.rint(255*bgr)


@pytest.mark.parametrize("fmt,dx", [("420jpeg", .5), ("420mpeg2", 0), ("420p10", .5)])
def test_y4m_location(tmp_path, fmt, dx):
    path = tmp_path / "chart.y4m"
    ten = fmt == "420p10"
    with path.open("wb") as file:
        file.write(f"YUV4MPEG2 W256 H128 F25:1 Ip A1:1 C{fmt} XCOLORRANGE=LIMITED\nFRAME\n".encode())
        for plane in stripes():
            file.write((plane.astype("<u2")*4 if ten else plane).tobytes())
    sensor(path)
    with s.open(path, lens="bare") as source:
        actual = source.next().render(s.View(1, 1))[0, 0]
    np.testing.assert_allclose(actual, center_bgr(stripes(), dx, .5), rtol=0, atol=1)


@pytest.fixture(scope="module")
def encoded(tmp_path_factory):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Synthetic H.264 requires FFmpeg and FFprobe")
    encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"])
    codec = os.getenv("SISU360_TEST_ENCODER") or ("libx264" if b"libx264 " in encoders else "libopenh264")
    if codec.encode() not in encoders:
        pytest.skip("Synthetic chroma test needs a software H.264 encoder")
    path = tmp_path_factory.mktemp("chroma") / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                    "-video_size", "256x128", "-i", "-", "-frames:v", "1",
                    "-c:v", codec, "-bf", "0", "-threads", "1", path], input=b"".join(p.tobytes() for p in stripes()),
                   check=True)
    # Use the decoded samples so encoder quantization does not enter the expected value.
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo",
                                    "-pix_fmt", "yuv420p", "-"])
    planes = np.frombuffer(data, np.uint8)
    return path, (planes[:32768].reshape(128, 256), *planes[32768:].reshape(2, 64, 128))


@pytest.mark.parametrize("code,label,dx,dy", [
    (0, "left", 0, .5), (1, "center", .5, .5), (2, "topleft", 0, 0),
    (3, "top", .5, 0), (4, "bottomleft", 0, 1), (5, "bottom", .5, 1),
])
def test_signaled_h264(tmp_path, encoded, code, label, dx, dy):
    path, planes = encoded
    target = tmp_path / "tagged.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-c:v", "copy", "-bsf:v",
                    f"h264_metadata=chroma_sample_loc_type={code}", target], check=True)
    probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-of", "json",
                                                 "-show_entries", "frame=chroma_location", target]))
    assert probe["frames"][0]["chroma_location"] == label
    sensor(target)
    backends = ("cpu", "nvdec", "cuda") if os.getenv("SISU360_TEST_CUDA") == "1" else ("cpu",)
    for backend in backends:
        with s.open(target, lens="bare", backend=backend) as source:
            actual = source.next().render(s.View(1, 1))[0, 0]
        np.testing.assert_allclose(actual, center_bgr(planes, dx, dy), rtol=0, atol=1)


def test_frame_overrides_stream(tmp_path, encoded):
    # Each IDR has a fresh sequence header. Keep the stream default at center.
    path, planes = encoded
    cases = [(1, "center", .5, .5), (0, "left", 0, .5), (5, "bottom", .5, 1)]
    raw = b"".join(subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", path, "-c:v", "copy", "-bsf:v",
        f"h264_mp4toannexb,h264_metadata=chroma_sample_loc_type={code}", "-f", "h264", "-",
    ]) for code, *_ in cases)
    target = tmp_path / "changing.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "h264", "-r", "25", "-i", "-",
                    "-c:v", "copy", target], input=raw, check=True)
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-of", "json", "-show_entries",
        "stream=chroma_location:frame=chroma_location", target,
    ]))
    assert probe["streams"][0]["chroma_location"] == "center"
    assert [f["chroma_location"] for f in probe["frames"]] == [row[1] for row in cases]
    sensor(target)
    backends = ("cpu", "nvdec", "cuda") if os.getenv("SISU360_TEST_CUDA") == "1" else ("cpu",)
    for backend in backends:
        with s.open(target, lens="bare", backend=backend) as source:
            for _, _, dx, dy in cases:
                actual = source.next().render(s.View(1, 1))[0, 0]
                np.testing.assert_allclose(actual, center_bgr(planes, dx, dy), rtol=0, atol=1)
            assert source.next() is None


@pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1" or os.getenv("SISU360_TEST_NVENC") != "1",
                    reason="requires HEVC Main10 NVENC and NVDEC")
def test_main10_locations(tmp_path):
    # This NVDEC hardware requires HEVC height >=144. Repeat the 256x128 chart.
    path = tmp_path / "source.mp4"
    raw = b"".join((np.tile(p, (2, 2)).astype("<u2") * 4 + 1).tobytes() for p in stripes())
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p10le",
        "-video_size", "512x256", "-i", "-", "-frames:v", "1", "-c:v", "hevc_nvenc",
        "-pix_fmt", "p010le", "-profile:v", "main10", "-threads", "1", path,
    ], input=raw, check=True)
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo",
                                    "-pix_fmt", "yuv420p10le", "-"])
    decoded = np.frombuffer(data, np.dtype("<u2")) / 4
    y = decoded[:131072].reshape(256, 512)
    u, v = decoded[131072:].reshape(2, 128, 256)
    # Recenter the independent oracle's 256x128 window around the front lens.
    planes = y[64:, 64:], u[32:, 32:], v[32:, 32:]
    lens = [1, 96, 96, 128, 128, 0, 0, 90] + [0] * 8 + [512, 256, 0]
    positions = [("left", 0, .5), ("center", .5, .5), ("topleft", 0, 0),
                 ("top", .5, 0), ("bottomleft", 0, 1), ("bottom", .5, 1)]
    for code, (label, dx, dy) in enumerate(positions):
        target = tmp_path / f"tagged-{label}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-c:v", "copy", "-bsf:v",
                        f"hevc_metadata=chroma_sample_loc_type={code}", target], check=True)
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-of", "json", "-show_entries",
            "frame=chroma_location,pix_fmt", target,
        ]))
        assert probe["frames"][0]["pix_fmt"] == "yuv420p10le"
        assert probe["frames"][0]["chroma_location"] == label
        append_camera(target, {54: "_".join(map(str, [2] + lens * 2))}, side=256)
        for backend in ("cpu", "nvdec", "cuda"):
            with s.open(target, lens="bare", backend=backend) as source:
                actual = source.next().render(s.View(1, 1))[0, 0]
            np.testing.assert_allclose(actual, center_bgr(planes, dx, dy), rtol=0, atol=1)
