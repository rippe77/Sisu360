"""Synthetic checks of the independent, aggregate camera clock diagnostic."""

from fractions import Fraction
from pathlib import Path
import shutil
import struct

import pytest

from test_orientation import native_video, trailer


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import check_insta_clock

    return check_insta_clock


def test_packet_clock_accepts_reordering_and_different_time_bases(clock):
    streams = [dict(index=i, time_base=f"1/{30000 * (i + 1)}", nb_frames="3",
                    avg_frame_rate="30000/1001", start_pts=10 * (i + 1)) for i in range(2)]
    packets = [dict(stream_index=i, pts=(n * 1001 + 10) * (i + 1), duration=1001 * (i + 1))
               for n in (0, 2, 1) for i in range(2)]
    report = dict(streams=streams, packets=packets)
    assert clock.video_clock(report) == (3, Fraction(30000, 1001))
    packets[-1]["pts"] += 1
    with pytest.raises(clock.Mismatch, match="packet timeline"):
        clock.video_clock(report)
    streams[1]["start_pts"] += 1
    with pytest.raises(clock.Mismatch, match="lens clocks"):
        clock.video_clock(report)


def test_end_to_end_packet_check(clock, tmp_path, tmp_path_factory):
    if not shutil.which(clock.video_tool(None, "ffprobe")):
        pytest.skip("optional FFprobe CLI required")
    path = tmp_path / "synthetic.insv"
    mock = native_video(tmp_path_factory, "30000/1001", 30000)
    path.write_bytes(mock + trailer("two_tables"))
    report = clock.inspect(path)
    assert report["model"] == "Insta360 X4"
    assert report["frames"] == 3 and report["rate"] == "30000/1001"
    assert report["max_pair_skew_us"] == 100
    path.write_bytes(mock + trailer("two_tables", fps24=True))
    with pytest.raises(clock.Mismatch, match="cadence"):
        clock.inspect(path)


@pytest.mark.parametrize("change", ["one_table", "two_tables"])
def test_sensor_preroll_and_paired_clock(clock, tmp_path, change):
    path = tmp_path / "synthetic.insv"
    path.write_bytes(trailer(change))
    result = clock.timeline(clock.records(path), 3, Fraction(30000, 1001))
    assert result["imu_samples"] == 310
    assert result["imu_min_us"] == result["imu_max_us"] == 1000
    assert result["readout_ms"] == 16 and result["delay_ms"] == 2
    assert all(part["preroll"] == 2 and part["postroll"] == 0 for part in result["exposure_clocks"])
    assert len(result["exposure_clocks"]) == (1 if change == "one_table" else 2)
    assert result["max_pair_skew_us"] == (None if change == "one_table" else 100)


@pytest.mark.parametrize("change", ["duplicate", "missing", "overlap", "shared", "beyond",
                                     "partial", "underflow", "delay", "encoded"])
def test_bad_sensor_clocks_fail_closed(clock, tmp_path, change):
    path = tmp_path / "synthetic.insv"
    path.write_bytes(trailer(change))
    with pytest.raises(clock.Mismatch):
        clock.timeline(clock.records(path), 3, Fraction(30000, 1001))


def test_metadata_cannot_substitute_for_a_missing_raw_imu_record(clock, tmp_path):
    path = tmp_path / "synthetic.insv"
    path.write_bytes(trailer("missing_imu"))
    with pytest.raises(clock.Mismatch, match="missing raw IMU"):
        clock.records(path)


def test_sensor_cadence_rejects_transient_drift_and_missing_coverage(clock, tmp_path):
    path = tmp_path / "synthetic.insv"
    path.write_bytes(trailer("one_table"))
    record = clock.records(path)
    shifted = bytearray(record[4])
    for n in (1, 2):
        pos = (2 + n) * 16
        old = struct.unpack_from("<Q", shifted, pos)[0]
        struct.pack_into("<Q", shifted, pos, old + 800 * n)
    with pytest.raises(clock.Mismatch, match="drift"):
        clock.timeline({**record, 4: shifted}, 3, Fraction(30000, 1001))
    with pytest.raises(clock.Mismatch, match="IMU coverage"):
        clock.timeline({**record, 3: record[3][:110 * 20]}, 3, Fraction(30000, 1001))
