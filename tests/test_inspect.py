"""Inspection works without a Source decoder or GPU context."""

import os
import struct
from pathlib import Path

import pytest
import sisu360 as s

from fixtures_camera import append_camera, fields, metadata, trailer
from sphere import sphere
from test_time import encode


def test_inspect_sphere(tmp_path):
    path = tmp_path / "sphere.y4m"
    sphere(path)
    with pytest.raises(ValueError):
        s.inspect(path)
    info = s.inspect(path, layout="equirect", backend="nvdec")
    assert info.backend == "" and info.capabilities == ["camera"]
    assert (info.width, info.height, info.num, info.den) == (360, 180, 1, 25)
    assert info.source_bits == 8 and info.transfer == "unknown"
    assert not info.proxy and not info.imu


@pytest.mark.parametrize("projection", [b"equi", b"cbmp"])
def test_spherical_tag(tmp_path, projection):
    src = tmp_path / "sphere.y4m"
    sphere(src)
    path = encode(src, "tagged.mp4", "-i", src, "-c:v", "mpeg4")

    def box(kind, data):
        return struct.pack(">I", len(data) + 8) + kind + data

    # Insert an ISO spherical mapping box into the synthetic MP4 sample entry.
    # The moov atom follows mdat, so the media offsets are unchanged.
    header = box(b"svhd", bytes(4) + b"synthetic\0")
    geometry = box(projection, bytes(20 if projection == b"equi" else 12))
    tag = box(b"sv3d", header + box(b"proj", box(b"prhd", bytes(16)) + geometry))
    data = bytearray(path.read_bytes())
    start = 0
    for atom in (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"mp4v"):
        start = data.index(atom, start) - 4
        size = struct.unpack_from(">I", data, start)[0]
        struct.pack_into(">I", data, start, size + len(tag))
    data[start+size:start+size] = tag
    path.write_bytes(data)
    if projection == b"equi":
        assert s.inspect(path).layout == "equirect"
        with s.open(path) as c:
            assert c.info.layout == "equirect"
    else:
        for action in (s.inspect, s.open):
            for layout in ("auto", "equirect"):
                with pytest.raises(ValueError, match="projection"):
                    action(path, layout=layout)


@pytest.fixture
def pair(tmp_path):
    src = tmp_path / "sphere.y4m"
    sphere(src)
    original = encode(src, "main.mp4", "-i", src, "-map", "0:v", "-map", "0:v",
                      "-filter:v:0", "crop=180:180:0:0", "-filter:v:1", "crop=180:180:180:0",
                      "-c:v", "mpeg4", "-bf", 0)
    proxy = encode(src, "preview.mp4", "-i", src, "-c:v", "mpeg4", "-bf", 0)
    return original, proxy


def test_inspect_pair(pair):
    original, proxy = pair
    append_camera(original)
    append_camera(proxy)
    x = s.inspect(original)
    y = s.inspect(original, proxy=proxy)
    assert x.tracks == 2 and y.tracks == 1 and y.proxy
    assert x.calibration_id and x.calibration_id == y.calibration_id
    assert x.mode == "standard" and x.model == y.model == "Insta360 X4"
    assert "world" not in x.capabilities
    assert x.warnings  # Artificial dimensions cannot establish native support.
    # Both MP4 fixtures fit in a single AVIO read. Account for each independent
    # lens reader and for the temporary original reader during proxy validation.
    with s.open(original) as c:
        assert c.demux_bytes >= 2 * original.stat().st_size
    with s.open(original, proxy=proxy) as c:
        assert c.info.calibration_id == x.calibration_id and c.decoded == 0
        assert c.demux_bytes >= original.stat().st_size + proxy.stat().st_size


def test_calibration_identity(pair):
    original, _ = pair
    base = original.read_bytes()
    ids = set()
    for change in ({}, {80: 2}, {27: fields({3: 178})}):
        original.write_bytes(base + trailer(metadata(change)))
        ids.add(s.inspect(original).calibration_id)
    assert len(ids) == 3


def test_bad_companion(pair):
    original, proxy = pair
    append_camera(original)
    base = proxy.read_bytes()
    for change in ({24: 123457}, {2: "Insta360 X5"}, {24: None}, {26: fields({1: 2})}):
        proxy.write_bytes(base + trailer(metadata(change)))
        for action in (s.inspect, s.open):
            with pytest.raises(ValueError, match="proxy"):
                action(original, proxy=proxy)


def test_ambiguous_x4_lens_flags(pair):
    original, proxy = pair
    for path in pair:
        append_camera(path, {68: 6, 104: 3})
    for companion in ("", proxy):
        inferred = s.inspect(original, proxy=companion)
        explicit = s.inspect(original, proxy=companion, lens="bare")
        assert inferred.lens == explicit.lens == "bare"
        assert not inferred.lens_explicit and explicit.lens_explicit
        assert any("inferred" in warning for warning in inferred.warnings)
        assert not any("inferred" in warning for warning in explicit.warnings)
        # The same optical mapping must retain the same calibration identity.
        assert inferred.calibration_id == explicit.calibration_id
    with s.open(original) as src:
        assert not src.info.lens_explicit
    with s.open(original, lens="bare") as src:
        assert src.info.lens_explicit


def test_mismatched_optics(pair):
    original, proxy = pair
    append_camera(original)
    packed = proxy.read_bytes()
    # Real X4 LRVs omit the original track-order tag. The original sensor
    # crop and factory calibration remain identical even for scaled video.
    proxy.write_bytes(packed + trailer(metadata({80: None})))
    assert s.inspect(original, proxy=proxy).proxy
    for changes in ({54: None}, {54: "2_bad"}, {27: fields({3: 178})},
                    {68: 4}, {104: 1}, {80: 2}, {111: "unexpected"}):
        proxy.write_bytes(packed + trailer(metadata(changes)))
        for action in (s.inspect, s.open):
            with pytest.raises(ValueError, match="proxy"):
                action(original, proxy=proxy, lens="bare")
    for changes in ({80: "invalid"}, {111: 0}):
        proxy.write_bytes(packed + trailer(metadata(changes)))
        with pytest.raises(ValueError, match="type"):
            s.inspect(original, proxy=proxy)
    proxy.write_bytes(packed + trailer(fields({54: "duplicate"}) + metadata()))
    with pytest.raises(ValueError, match="ambiguous"):
        s.inspect(original, proxy=proxy)


def test_reversed_proxy_order_needs_evidence(pair):
    original, proxy = pair
    append_camera(original, {80: 2})
    append_camera(proxy, {80: None})
    assert not s.inspect(original, proxy=proxy, lens="bare").capabilities
    with pytest.raises(ValueError, match="unverified.*profile"):
        s.open(original, proxy=proxy, lens="bare")


def test_duplicate_header(pair):
    original, proxy = pair
    single = trailer(metadata())
    body, entry, footer = single[:-88], single[-88:-78], bytearray(single[-78:])
    struct.pack_into("<I", footer, 2, 2 * len(entry))
    struct.pack_into("<I", footer, 38, len(single) + len(entry))
    duplicate = body + entry + entry + footer
    base = original.read_bytes()
    original.write_bytes(base + duplicate)
    for action in (s.inspect, s.open):
        with pytest.raises(ValueError, match="duplicate camera record"):
            action(original)
    original.write_bytes(base + single)
    proxy.write_bytes(proxy.read_bytes() + duplicate)
    with pytest.raises(ValueError, match="duplicate camera record"):
        s.inspect(original, proxy=proxy)


def test_factory_flag_and_proxy_mode(pair):
    original, proxy = pair
    compact = "_".join(map(str, [2] + ([1, 90, 90, 90, 90] + [0] * 11 + [360, 180, 0]) * 2))
    base = original.read_bytes()
    packed = proxy.read_bytes()
    for key, text in [(54, compact), (111, "_".join(map(str, [2] + (
            [1, 90, 90, 90, 90] + [0] * 19 + [360, 180, 0]) * 2)))]:
        for tail in ("", "_123456"):
            original.write_bytes(base + trailer(metadata({key: text + tail, 26: fields({1: 0, 2: 12})})))
            proxy.write_bytes(packed + trailer(metadata({key: text + tail, 26: fields({1: 0, 2: 99})})))
            assert s.inspect(original).calibration == ("factory19" if key == 54 else "factory27")
            assert s.inspect(original, proxy=proxy).proxy
        for bad in (text + "_1_2", text.replace("_90", "_bad", 1), text + "_nan", text + "_"):
            original.write_bytes(base + trailer(metadata({key: bad})))
            with pytest.raises(ValueError):
                s.inspect(original)


def test_invalid_metadata(pair):
    original, _ = pair
    base = original.read_bytes()
    cases = [
        {80: 0}, {80: 3}, {80: None}, {111: 1}, {104: "invalid"}, {2: "Unknown"}, {54: None},
        {26: fields({1: 2})}, {54: "2_nan_0"}, {54: "2_1_invalid"},
    ]
    broken = [trailer(metadata(case)) for case in cases]
    broken += [
        trailer(b"\x80" * 10 + b"\x00"),
        trailer(b"\x08" + b"\x80" * 9 + b"\x02" + metadata()),
        trailer(b"\x0a\xff\x7f"),
        trailer(metadata())[:-40] + b"\xff" * 4 + trailer(metadata())[-36:],
    ]
    for data in broken:
        original.write_bytes(base + data)
        for action in (s.inspect, s.open):
            with pytest.raises(ValueError):
                action(original)


def test_local_camera_pair():
    a, b = os.getenv("SISU360_ORIGINAL"), os.getenv("SISU360_PROXY")
    if not (a and b):
        pytest.skip("local confirmed X4 pair unavailable")
    x, y = s.inspect(Path(a)), s.inspect(Path(a), proxy=Path(b))
    assert x.model == y.model and x.calibration_id == y.calibration_id
    assert (x.num, x.den, x.start_pts) == (y.num, y.den, y.start_pts)
    assert x.tracks == 2 and y.tracks == 1 and y.proxy
    assert "camera" in x.capabilities
