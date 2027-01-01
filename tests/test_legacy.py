"""Synthetic footer-v3 inspection. No lens or stabilization capability is inferred."""

import os
import shutil
import struct
import subprocess

import pytest
import sisu360 as s

from fixtures_camera import fields


def identity(mode=12, crop=(5760, 5760), stamp=123456, model="Insta360 X3"):
    return fields({
        2: model, 22: "log", 24: stamp, 26: fields({1: mode}),
        27: fields({3: crop[0], 4: crop[1]}),
    })


def record(kind, payload, fmt=0):
    return payload + struct.pack("<BBI", fmt, kind, len(payload))


def trailer(data=None, *, extra=b"", version=3, adjust=0, fmt=1):
    if data is None:
        data = identity()
    body = (extra + record(10, b"") + record(9, b"other") + record(5, b"") +
            record(4, bytes(32)) + record(3, bytes(40)) + record(2, b"skip") +
            record(1, data, fmt))
    return (body + bytes(32) + struct.pack("<II", len(body) + 72 + adjust, version)
            + b"8db42d694ccc418790edff439fe026bf")


def video(path, size="128x128", *, frames=9, created="2024-01-01T12:00:00Z",
          rate="30000/1001", extra=()):
    if not shutil.which("ffmpeg"):
        pytest.skip("Synthetic camera containers require ffmpeg")
    command = ["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
               f"testsrc2=size={size}:rate={rate}", "-frames:v", str(frames),
               "-c:v", "mpeg4", "-bf", "0", "-threads", "1",
               "-video_track_timescale", "30000"]
    if created:
        command.extend(["-metadata", "creation_time=" + created])
    subprocess.run([*command, *extra, "-f", "mp4", str(path)], check=True)
    return path


def append(path, body):
    with path.open("ab") as out:
        out.write(body)
    return path


@pytest.fixture
def primary(tmp_path):
    return video(tmp_path / "VID_20240101_120000_00_001.insv")


def paired(primary):
    return primary.with_name("VID_20240101_120000_10_001.insv")


def check_inspection(info, mode, tracks):
    assert (info.model, info.layout, info.mode, info.color) == ("Insta360 X3", "insta", mode, "log")
    assert info.tracks == tracks and info.lens == "unknown"
    assert not (info.imu or info.capabilities or info.calibration or info.calibration_id)
    assert info.backend == "" and info.warnings


def test_x3_pair(primary):
    append(primary, trailer())
    video(paired(primary))
    check_inspection(s.inspect(primary), "unverified_12", 2)
    with pytest.raises(ValueError, match="motion"):
        s.inspect(primary, motion=True)
    with pytest.raises(ValueError):
        s.open(primary)
    with pytest.raises(ValueError):
        s.inspect(paired(primary))
    with pytest.raises(ValueError):
        s.inspect(primary, layout="equirect")


@pytest.mark.parametrize("split", [True, False])
def test_x3_explicit_proxy(tmp_path, split):
    original = video(tmp_path / "VID_20240101_120000_00_001.insv",
                     "128x128" if split else "256x128")
    append(original, trailer(identity(mode=0)))
    if split:
        video(paired(original))
    role = "11" if split else "01"
    proxy = video(tmp_path / f"LRV_20240101_120000_{role}_001.lrv", "128x64")
    base = proxy.read_bytes()
    append(proxy, trailer(identity(mode=0)))
    info = s.inspect(original, proxy=proxy)
    check_inspection(info, "standard", 1)
    assert info.proxy and (info.width, info.height) == (128, 64)
    with pytest.raises(ValueError):
        s.open(original, proxy=proxy)
    for wrong in ("LRV_20240101_120000_11_002.lrv", "LRV_20240102_120000_11_001.lrv",
                  "LRV_20240101_120000_" + ("01" if split else "11") + "_001.lrv"):
        other = proxy.with_name(wrong)
        other.write_bytes(proxy.read_bytes())
        with pytest.raises(ValueError):
            s.inspect(original, proxy=other)
    for bad in (b"", trailer(identity(mode=0, stamp=456)), trailer(identity(mode=6)),
                trailer(identity(mode=0, model="Insta360 X5"))):
        proxy.write_bytes(base + bad)
        with pytest.raises(ValueError):
            s.inspect(original, proxy=proxy)


def test_x3_3k_warning(tmp_path):
    path = video(tmp_path / "VID_20240101_120000_00_001.insv",
                 "2944x1472", frames=1, rate="100")
    append(path, trailer(identity(mode=0, crop=(5888, 5888))))
    info = s.inspect(path)
    check_inspection(info, "standard", 1)
    assert any("3K" in warning and "lag" in warning for warning in info.warnings)


def test_x3_invalid_records(primary):
    base = primary.read_bytes()
    video(paired(primary))
    bad = [
        trailer(version=2), trailer(adjust=-1), trailer(adjust=1),
        trailer(adjust=len(base)+1), trailer(fmt=0), trailer(b""),
        trailer(extra=record(1, identity(), 1)),
        trailer(extra=struct.pack("<BBI", 0, 9, 0xffffffff)),
        trailer(extra=record(7, b"") * 4097), trailer(b"0" * (1024*1024+1)),
        trailer(identity() + fields({24: 123})), trailer(identity(stamp=0)),
        trailer(identity(model="Insta360 ONE X2")), trailer(identity(crop=(5760, 2880))),
        trailer(identity(crop=(0, 0))), trailer(identity(mode=None)), trailer(b"\x80" * 11),
        *[trailer(identity(mode=k)) for k in (1, 2, 9, 999)],
    ]
    for body in bad:
        primary.write_bytes(base + body)
        with pytest.raises(ValueError):
            s.inspect(primary)
    primary.write_bytes(base + trailer(identity(mode=6), extra=record(12, b"")))
    check_inspection(s.inspect(primary), "active_hdr", 2)


@pytest.mark.parametrize("wrong", [
    {"size": "132x132"}, {"frames": 8}, {"rate": "24"}, {"created": None},
    {"created": "2024-01-01T12:00:01Z"},
    {"extra": ["-vf", "settb=1/30000,setpts='PTS+100*eq(N,1)'",
               "-fps_mode", "passthrough", "-enc_time_base", "1:30000"]},
])
def test_x3_lens_clock_and_shape(primary, wrong):
    append(primary, trailer())
    video(paired(primary), **wrong)
    with pytest.raises(ValueError):
        s.inspect(primary)


def test_x3_missing_or_ambiguous_pair(primary):
    append(primary, trailer())
    with pytest.raises(ValueError):
        s.inspect(primary)
    other = paired(primary)
    video(other)
    append(other, trailer())
    with pytest.raises(ValueError):
        s.inspect(primary)
    renamed = primary.with_name("VID_not_a_date_00_001.insv")
    renamed.write_bytes(primary.read_bytes())
    with pytest.raises(ValueError, match="expected original legacy"):
        s.inspect(renamed)


@pytest.mark.skipif("SISU360_X3" not in os.environ, reason="optional original X3 pair")
def test_local_x3_inspection():
    path = os.environ["SISU360_X3"]
    info = s.inspect(path)
    assert info.model == "Insta360 X3" and info.layout == "insta"
    assert info.tracks == 2 and info.width == info.height
    assert info.lens == "unknown" and not info.capabilities
    assert info.warnings and not info.proxy and not info.imu
    with pytest.raises(ValueError, match="inspection-only"):
        s.open(path)
