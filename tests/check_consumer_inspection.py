"""Manual cross-project test. Use a disposable SisuCutAI checkout and an installed Sisu360 wheel."""
import shutil
import subprocess

import pytest

from fixtures_camera import append_camera


def encode(path, size, codec):
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", f"color=size={size}:rate=30000/1001",
        "-frames:v", "12", "-threads", "2", *codec, "-bf", "0", "-video_track_timescale", "90000", path,
    ], check=True)


def original_and_proxy(folder):
    encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"])
    if b"libx265" in encoders:
        hevc = ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "pools=2:log-level=error"]
    elif b"libkvazaar" in encoders:
        hevc = ["-c:v", "libkvazaar", "-kvazaar-params", "preset=ultrafast,threads=2,gop=0"]
    else:
        pytest.skip("Synthetic native test requires libx265 or libkvazaar")
    if b"libx264" in encoders:
        h264 = ["-c:v", "libx264", "-preset", "ultrafast"]
    elif b"libopenh264" in encoders:
        h264 = ["-c:v", "libopenh264", "-b:v", "2M"]
    else:
        pytest.skip("Synthetic native test requires libx264 or libopenh264")

    card = folder / "card"
    card.mkdir()
    original = card / "VID_20260101_120000_00_001.insv"
    proxy = card / "LRV_20260101_120000_01_001.lrv"
    lens = folder / "lens.mp4"
    small = folder / "small.mp4"
    encode(lens, "3840x3840", hevc)
    encode(small, "1664x832", h264)
    # Identical seeded audio gives three independent anchors in the existing alignment check.
    for source, target in ((lens, original), (small, proxy)):
        extra = ["-map", "0:v"] if source == lens else []
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-i", source, "-f", "lavfi", "-i",
            "anoisesrc=seed=42:duration=0.4:sample_rate=8000", "-map", "0:v", *extra, "-map", "1:a",
            "-c:v", "copy", "-c:a", "pcm_s16le", "-video_track_timescale", "90000", "-f", "mov", target,
        ], check=True)
    append_camera(original, side=3840)
    return original, proxy


def test_installed_consumer_preflight(tmp_path, monkeypatch):
    from sisucutai import inventory
    from sisucutai.core import Catalog, Config, ScoutError

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Synthetic integration requires FFmpeg and FFprobe")
    settings = tmp_path / "test.toml"
    settings.write_text("data_root = 'data'\nnative_inspector = 'sisu360'\n[vision]\nbackend = 'mock'\n",
                        encoding="utf-8")
    config = Config(settings)
    config.tools["reframe360"] = None
    monkeypatch.setattr(config, "native_tool", lambda *args: pytest.fail("unexpected legacy tool"))
    original, proxy = original_and_proxy(tmp_path)
    packed = proxy.read_bytes()
    append_camera(proxy, side=3840)
    cat = Catalog(config)
    try:
        first = inventory.scan(cat, "p", roots=[original.parent])
        assert not first["summary"]["unresolved"]
        asset, = first["assets"].values()
        assert asset["asset_id"] == "x4-" + inventory.file_hash(original)[:20]
        assert asset["camera_model"] == "Insta360 X4"
        assert asset["mapping"]["verified"] and len(asset["mapping"]["anchors"]) == 3
        assert asset["mapping"]["offset_ms"] == 0
        assert inventory.import_questions(first["assets"], {})["x4_lens_question"]
        cat.put("manifest", "p", first)
        proxy.write_bytes(packed)
        append_camera(proxy, {24: 123457}, side=3840)
        with pytest.raises(ScoutError, match="Previous inventory retained"):
            inventory.scan(cat, "p", roots=[original.parent])
        assert cat.get("manifest", "p")["id"] == first["id"]
    finally:
        cat.db.close()
