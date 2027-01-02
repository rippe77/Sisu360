"""One decode size for every view sharing the same reference seam."""
import hashlib
import os
import shutil
import subprocess

import numpy as np
import pytest
import sisu360 as s

from fixtures_camera import append_camera
from test_reference_seam import calibrated, clip
from test_time import encode


def test_reframe_divisor():
    standard = [s.View(640, 360, fov=f) for f in (50, 90, 130)]
    assert [s.reframe_divisor(3840, [v]) for v in standard] == [1, 2, 4]
    assert s.reframe_divisor(3840, standard) == 1
    assert s.reframe_divisor(3840, standard[::-1]) == 1
    assert s.reframe_divisor(3840, standard[1:]) == 2
    assert s.reframe_divisor(832, standard[1:]) == 1
    for side, expected in ((3840, 16), (2880, 4), (832, 4)):
        assert s.reframe_divisor(side, [s.View(32, 32, fov=145)]) == expected
    for mode in ("rectilinear", "panini", "fisheye", "stereographic"):
        for fov in (10, 70, 130):
            view = s.View(640, 312, fov=fov, projection=mode)
            a = np.radians(fov / 2)
            half = {"rectilinear": np.tan(a), "fisheye": a,
                    "panini": 2*np.sin(a)/(1+np.cos(a)), "stereographic": 2*np.tan(a/2)}[mode]
            needed = 300 * np.radians(320 / half)
            lens = 3840
            while lens % 32 == 0 and lens//2 >= needed:
                lens //= 2
            assert s.reframe_divisor(3840, [view]) == 3840 // lens
    for side, views in [(0, standard), (3840, []), (3840, [s.View(0, 3)]),
                        (3840, [s.View(fov=float("nan"))]), (3840, [s.View(projection="bad")])]:
        with pytest.raises(ValueError):
            s.reframe_divisor(side, views)


def test_source_scale_is_explicit_and_bounded(tmp_path):
    path, _ = clip(tmp_path, count=2)
    assert s.inspect(path, lens="bare").reframe_divisor == 1
    with pytest.raises(ValueError, match="reframe"):
        s.open(path, lens="bare", reframe_divisor=2)
    options = dict(lens="bare", seam="reframe")
    for d in (-4, 0, 3, 16, 512):
        with pytest.raises(ValueError, match="divisor"):
            s.inspect(path, **options, reframe_divisor=d)
    tagged = encode(tmp_path / "input", "tagged.mkv", "-f", "lavfi", "-i",
                    "testsrc2=s=256x128:r=24:d=0.1", "-c:v", "ffv1",
                    "-colorspace", "bt709", "-color_range", "tv")
    with s.open(calibrated(tagged), **options, reframe_divisor=2) as src:
        assert (src.info.reframe_divisor, src.info.width, src.info.height) == (2, 256, 128)
        a = src.next()
        b = src.next()
        assert a.pts < b.pts and src.seam_updates == 2
        view = s.View(41, 27, interpolation="reframe", yaw=90)
        first = a.render(view)
        np.testing.assert_array_equal(src.seek_pts(a.pts).render(view), first)
        assert src.seam_updates == 2
    np.testing.assert_array_equal(a.render(view), first)


def tagged_clip(tmp_path, data, full, chroma):
    if not shutil.which("ffmpeg"):
        pytest.skip("Synthetic area comparison requires FFmpeg")
    path = tmp_path / "lossless.mkv"
    location = "left" if chroma == "420mpeg2" else "center"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "yuv4mpegpipe", "-i", "pipe:0",
                    "-vf", "setparams=colorspace=bt709",
                    "-c:v", "ffv1", "-threads", "1", "-colorspace", "bt709",
                    "-color_range", "pc" if full else "tv", "-chroma_sample_location", location,
                    path], input=data, check=True)
    return path


def filter_reference(path, side, full):
    graph = f"scale={2*side}:{side}:flags=area"
    if full:
        graph += ",scale=out_range=tv:out_color_matrix=bt709"
    return subprocess.check_output(
        ["ffmpeg", "-v", "error", "-filter_threads", "1", "-threads", "1",
         "-i", path, "-vf", graph + ",format=p010le", "-frames:v", "1", "-f", "rawvideo", "pipe:1"])


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("chroma", ["420mpeg2", "420jpeg", "420p10"])
@pytest.mark.parametrize("divisor", [2, 4, 8])
def test_decoded_picture_matches_ffmpeg_area(tmp_path, divisor, chroma, full):
    depth = 10 if chroma.endswith("p10") else 8
    rng = np.random.default_rng(2027)
    values = rng.integers(0, 1 << depth, size=256*128*3//2, dtype="<u2" if depth == 10 else "u1")
    levels = "FULL" if full else "LIMITED"
    data = (f"YUV4MPEG2 W256 H128 F24:1 Ip A1:1 C{chroma} XCOLORRANGE={levels}\nFRAME\n".encode()
            + values.tobytes())
    path = tagged_clip(tmp_path, data, full, chroma)
    expected = filter_reference(path, 128//divisor, full)
    with s.open(calibrated(path), lens="bare", seam="reframe", reframe_divisor=divisor) as src:
        frame = src.next()
        assert frame._matches_source(hashlib.sha256(expected).digest())
        assert not frame._matches_source(hashlib.sha256(data).digest())
        assert src.downloads == 0


@pytest.mark.parametrize("matrix", ["unknown", "smpte240m", "bt2020c"])
def test_reject_ambiguous_or_incompatible_reduction(tmp_path, matrix):
    path = encode(tmp_path / "input", "unsupported.mkv", "-f", "lavfi", "-i",
                  "testsrc2=s=256x128:r=24:d=0.1", "-c:v", "ffv1",
                  "-vf", f"setparams=colorspace={matrix}:range=tv",
                  "-colorspace", matrix, "-color_range", "tv")
    calibrated(path)
    with s.open(path, lens="bare") as src:
        assert src.info.matrix == matrix
    with pytest.raises(ValueError, match="BT.709"):
        with s.open(path, lens="bare", seam="reframe", reframe_divisor=2) as src:
            src.next()


@pytest.mark.parametrize("divisor", [16, 32, 64, 128])
def test_large_full_range_reduction_matches_reference_rounding(tmp_path, divisor):
    side = 16*divisor
    row = bytes(side) + np.linspace(0, 255, side).astype(np.uint8).tobytes()
    data = (f"YUV4MPEG2 W{2*side} H{side} F24:1 Ip A1:1 C420mpeg2 XCOLORRANGE=FULL\nFRAME\n".encode()
            + row * side + bytes([128]) * side**2)
    path = tagged_clip(tmp_path, data, True, "420mpeg2")
    expected = filter_reference(path, 16, True)
    levels = np.frombuffer(expected, "<u2").reshape(-1, 32) >> 6
    # The reference's vector and scalar rows round differently even on black.
    assert levels[0, 0] > levels[15, 0] == 64
    with s.open(append_camera(path, side=side), lens="bare",
                seam="reframe", reframe_divisor=divisor) as src:
        assert src.next()._matches_source(hashlib.sha256(expected).digest())


@pytest.mark.parametrize("axis", [0, 1])
def test_reduction_preserves_factory_centre(tmp_path, axis):
    ramp = np.tile(np.arange(128, dtype=np.uint8)+32, (128, 1))
    y = np.hstack([ramp if axis else ramp.T]*2)
    data = (b"YUV4MPEG2 W256 H128 F24:1 Ip A1:1 C420mpeg2 XCOLORRANGE=LIMITED\nFRAME\n"
            + y.tobytes() + bytes([128]) * 128**2)
    path = tagged_clip(tmp_path, data, False, "420mpeg2")
    levels = np.frombuffer(filter_reference(path, 64, False), "<u2").reshape(-1, 128)
    line = levels[32, :] if axis else levels[:, 32]
    np.testing.assert_array_equal(line[30:34] >> 6, [370, 378, 386, 394])
    with s.open(calibrated(path), lens="bare", seam="reframe", reframe_divisor=2) as src:
        image = src.next().render(s.View(17, 17, interpolation="reframe", bits=16))
    # Original sensor coordinate 64 becomes 31.75. The area filter samples
    # the linear ramp at 2*x + .5. The centre thus keeps luma code 96.
    np.testing.assert_allclose(image[8, 8], (96-16)*65535/219, atol=.6, rtol=0)


@pytest.mark.parametrize("order", [1, 2])
def test_join_tracks_before_reducing_chroma(tmp_path, order):
    # Saturated and dissimilar edge colours make it observable whether the
    # first rear chroma footprint included the last front column.
    path = encode(tmp_path / "input", "two.mkv",
                  "-f", "lavfi", "-i", "color=red:s=128x128:r=24:d=0.1",
                  "-f", "lavfi", "-i", "color=blue:s=128x128:r=24:d=0.1",
                  "-map", "0:v", "-map", "1:v", "-c:v", "ffv1", "-chroma_sample_location", "left",
                  "-colorspace", "bt709", "-color_range", "tv")
    front = int(order == 1)
    graph = f"[0:v:{front}][0:v:{1-front}]hstack,scale=64:32:flags=area,format=p010le"
    expected = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-filter_complex_threads", "1", "-i", path,
         "-filter_complex", graph, "-frames:v", "1", "-f", "rawvideo", "pipe:1"])
    cb = np.frombuffer(expected, "<u2").reshape(-1, 64)[32, ::2]
    assert cb[15] != cb[16] != cb[17]
    with s.open(calibrated(path, order), lens="bare", seam="reframe", reframe_divisor=4) as src:
        assert src.next()._matches_source(hashlib.sha256(expected).digest())


@pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")
def test_reduced_nvdec_and_cuda(tmp_path):
    from fixtures_h264 import fixture_encoder
    path = tmp_path / "dual.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                    "testsrc2=s=256x128:r=25", "-frames:v", "6", "-c:v", fixture_encoder(),
                    "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "tv",
                    "-video_track_timescale", "1000", path], check=True)
    digest = hashlib.sha256(filter_reference(path, 64, False)).digest()
    calibrated(path)
    options = dict(lens="bare", seam="reframe", reframe_divisor=2, seam_reset_pts=80)
    view = s.View(101, 57, yaw=90, bits=16, interpolation="reframe")
    with s.open(path, backend="cpu", **options) as stream:
        expected = [stream.next().render(view) for _ in range(6)]
    with s.open(path, backend="cuda", **options) as device:
        # A reset is a new origin. Later timeline seeks continue from it,
        # including a fractional seek that leaves a raw surface pending.
        for tick in (0, 80, 159, 200):
            np.testing.assert_array_equal(device.seek_pts(tick).render(view), expected[tick//40])
        assert (device.seeks, device.seam_updates, device.downloads) == (2, 5, 0)
    with (s.open(path, backend="cpu", **options) as cpu,
          s.open(path, backend="nvdec", **options) as host,
          s.open(path, backend="cuda", **options) as device):
        for tick in (80, 119, 160, 0, 40, 200):
            a, b = host.seek_pts(tick), device.seek_pts(tick)
            assert a.pts == b.pts == tick//40*40
            np.testing.assert_array_equal(a._seam(), b._seam())
            np.testing.assert_array_equal(a.render(view), b.render(view))
            c = cpu.seek_pts(tick)
            np.testing.assert_array_equal(c.render(view), b.render(view))
            if tick == 0:
                assert all(frame._matches_source(digest) for frame in (a, b, c))
        assert device.downloads == 0
        assert host.downloads == host.decoded
        assert host.seam_updates == device.seam_updates == 6
    np.testing.assert_array_equal(a.render(view), b.render(view))


@pytest.mark.skipif(os.getenv("SISU360_TEST_CUDA") != "1", reason="optional NVDEC and CUDA")
@pytest.mark.parametrize("depth", [8, 10])
def test_dual_reduction_matches_software_draw_buffer(tmp_path, depth):
    from fixtures_h264 import fixture_encoder
    if depth == 10 and os.getenv("SISU360_TEST_NVENC") != "1":
        pytest.skip("Optional 10-bit HEVC synthetic encoder")
    codec, fmt = ("hevc_nvenc", "p010le") if depth == 10 else (fixture_encoder(), "yuv420p")
    path = encode(tmp_path / "input", "two.mp4",
                  "-f", "lavfi", "-i", "testsrc2=s=256x256:r=24:d=0.25",
                  "-f", "lavfi", "-i", "smptehdbars=s=256x256:r=24:d=0.25",
                  "-map", "0:v", "-map", "1:v", "-c:v", codec, "-pix_fmt", fmt,
                  "-colorspace", "bt709", "-color_range", "tv", "-video_track_timescale", "24000")
    graph = "[0:v:1][0:v:0]hstack,scale=128:64:flags=area,format=p010le"
    expected = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-filter_complex_threads", "1", "-i", path,
         "-filter_complex", graph, "-frames:v", "1", "-f", "rawvideo", "pipe:1"])
    lens = [1, 96, 96, 128, 128, 0, 0, 90] + [0]*8 + [512, 256, 0]
    append_camera(path, {54: "_".join(map(str, [2] + lens*2)), 80: 1}, side=256)
    view = s.View(113, 49, yaw=90, bits=16, interpolation="reframe")
    images, states = [], []
    for backend in ("cpu", "nvdec", "cuda"):
        with s.open(path, lens="bare", seam="reframe", backend=backend, reframe_divisor=4) as src:
            assert src.info.source_bits == depth and src.info.tracks == 2
            frame = src.next()
            images.append(frame.render(view))
            states.append(frame._seam())
            assert src.downloads == (2 if backend == "nvdec" else 0)
            assert frame._matches_source(hashlib.sha256(expected).digest())
    for i in (1, 2):
        np.testing.assert_array_equal(images[0], images[i])
        np.testing.assert_array_equal(states[0], states[i])
