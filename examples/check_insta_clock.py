"""Audit native Insta360 video and sensor cadence without assuming a lens or motion profile."""

import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import sisu360 as s

from compare_fork import Mismatch, require, video_tool

# Keep the raw timing reader independent of the renderer. Report only
# aggregate intervals. Absolute sensor timestamps never leave this process.
MAX_FRAMES = 300_000
TOLERANCE_US = 1000


def video_clock(report):
    tracks = report["streams"]
    require(len(tracks) == 2, "expected two lens tracks")
    require(len(report["packets"]) <= MAX_FRAMES * 2, "too many video packets")
    first = tracks[0]
    count = int(first["nb_frames"])
    rate = Fraction(first["avg_frame_rate"])
    require(2 <= count <= MAX_FRAMES and 0 < rate <= 240, "invalid video length or rate")
    origin = Fraction(first["time_base"]) * first["start_pts"]
    require(tracks[0]["index"] != tracks[1]["index"], "duplicate lens index")
    require(len(report["packets"]) == 2 * count, "unexpected packet count")
    for track in tracks:
        base = Fraction(track["time_base"])
        step = 1 / (rate * base)
        start = track["start_pts"]
        require(step > 0 and step.denominator == 1 and int(track["nb_frames"]) == count
                and Fraction(track["avg_frame_rate"]) == rate and base * start == origin,
                "different lens clocks")
        packets = sorted((p["pts"], p["duration"]) for p in report["packets"]
                         if p["stream_index"] == track["index"])
        require(len(packets) == count and all(pts == start + i * step and duration == step
                                               for i, (pts, duration) in enumerate(packets)),
                "irregular video packet timeline")
    return count, rate


def selected_fields(data, wanted):
    # Read only requested protobuf fields. No text fields are reported.
    pos = 0

    def integer():
        nonlocal pos
        value = 0
        for shift in range(0, 64, 7):
            require(pos < len(data), "truncated camera field")
            byte = data[pos]
            pos += 1
            require(shift != 63 or byte <= 1, "oversized camera integer")
            value |= (byte & 127) << shift
            if byte < 128:
                return value
        raise Mismatch("invalid camera integer")

    result = {}
    while pos < len(data):
        key, wire = divmod(integer(), 8)
        require(key and wire in (0, 1, 2, 5), "invalid camera wire type")
        if wire == 0:
            value = integer()
        else:
            size = integer() if wire == 2 else (4 if wire == 5 else 8)
            require(size <= len(data) - pos, "truncated camera data")
            value = data[pos:pos + size]
            if wire != 2:
                value = struct.unpack("<f" if wire == 5 else "<d", value)[0]
            pos += size
        if key in wanted:
            require(key not in result and isinstance(value, wanted[key]), "duplicate or mistyped field")
            result[key] = value
    require(result.keys() == wanted.keys(), "missing timing fields")
    return result


def records(source):
    with source.open("rb") as file:
        end = file.seek(0, 2)
        require(end >= 78, "missing footer")
        file.seek(end - 78)
        footer = file.read(78)
        require(footer[46:] == b"8db42d694ccc418790edff439fe026bf" and not footer[1],
                "expected a modern Insta360 trailer")
        length = struct.unpack_from("<I", footer, 2)[0]
        total = struct.unpack_from("<I", footer, 38)[0]
        require(0 < length <= 65536 and length % 10 == 0 and length + 78 < total <= end,
                "invalid record directory")
        file.seek(end - 78 - length)
        limits = {1: 1 << 20, 3: 20 * 4_000_000, 4: 16 * MAX_FRAMES, 12: 16 * MAX_FRAMES}
        slots = {}
        for kind, size, offset in struct.iter_unpack("<BxII", file.read(length)):
            if kind not in limits:
                continue
            require(kind not in slots and 0 < size <= limits[kind]
                    and offset + size <= total - length - 78, "invalid timing record")
            slots[kind] = (offset, size)
        require(3 in slots, "missing raw IMU record")
        require({1, 4} <= slots.keys(), "incomplete timing records")
        output = {}
        previous = 0
        for kind, (offset, size) in sorted(slots.items(), key=lambda item: item[1]):
            require(offset >= previous, "overlapping timing records")
            previous = offset + size
            file.seek(end - total + offset)
            output[kind] = file.read(size)
            require(len(output[kind]) == size, "truncated timing record")
    return output


def timeline(record, count, rate):
    """Test observed clocks against the X4 cadence limits without enabling motion."""
    meta = selected_fields(record[1], {24: int, 25: float, 28: float, 62: int, 65: bytes})
    require(meta[62] == 1 and selected_fields(meta[65], {1: int, 2: int}) == {1: 32, 2: 2000},
            "unknown IMU encoding or units")
    period = float(1_000_000 / rate)
    require(0 < meta[24] < 2**63 and 0 < meta[25] <= period / 1000 and abs(meta[28]) < period / 1000,
            "invalid sensor timing")
    require(len(record[3]) >= 40 and len(record[3]) % 20 == 0, "invalid IMU record length")
    imu = np.frombuffer(record[3], dtype="<i8,(6,)<u2")["f0"]
    require(imu.min() >= 0, "invalid IMU clock")
    gaps = np.diff(imu)
    require(gaps.min() > 0 and gaps.max() < 50_000, "irregular IMU cadence")
    require(int(imu[-1] - imu[0]) <= count * period + 60_000_000, "excessive IMU duration")
    shutters = []
    summary = []
    for kind in (4, 12):
        if kind not in record:
            continue
        require(len(record[kind]) % 16 == 0 and len(record[kind]) >= count * 16,
                "invalid shutter record length")
        raw = np.frombuffer(record[kind], dtype="<i8,<f8")
        stamps = raw["f0"]
        require(stamps.min() >= 0 and np.all(np.diff(stamps) > 0), "invalid shutter clock")
        skip = int(np.searchsorted(stamps, meta[24] - TOLERANCE_US))
        t = stamps[skip:skip + count]
        require(len(t) == count and abs(int(t[0]) - meta[24]) <= TOLERANCE_US,
                "incomplete video exposure coverage")
        require(np.max(np.abs(np.diff(t) - period)) <= TOLERANCE_US, "irregular shutter cadence")
        duration = raw["f1"][skip:skip + count] * 1_000_000
        require(duration.min() > 0 and duration.max() <= period, "invalid exposure duration")
        elapsed = np.arange(count) * period
        error = (t - t[0]) - elapsed
        late, early = error - elapsed * 1e-4, error + elapsed * 1e-4
        require((late - np.minimum.accumulate(late)).max() <= TOLERANCE_US and
                (np.maximum.accumulate(early) - early).max() <= TOLERANCE_US, "shutter drift")
        # No model-specific lag or axis convention is assumed here.
        mid = (t - imu[0]) + meta[28] * 1000 - duration / 2
        half = meta[25] * 500
        require(mid.min() >= half and mid.max() + half <= imu[-1] - imu[0],
                "incomplete IMU coverage at zero lag")
        shutters.append(t)
        summary.append(dict(preroll=skip, postroll=len(stamps) - count - skip,
                            max_error_us=round(float(np.max(np.abs(error))), 3),
                            drift_ppm=round(float(error[-1] / elapsed[-1] * 1e6), 3)))
    difference = None
    if len(shutters) == 2:
        difference = int(np.max(np.abs(shutters[0] - shutters[1])))
        require(difference <= TOLERANCE_US, "inconsistent lens clocks")
    return dict(frames=count, rate=str(rate), imu_samples=int(imu.size),
                imu_min_us=int(gaps.min()), imu_max_us=int(gaps.max()),
                readout_ms=round(meta[25], 5), delay_ms=round(meta[28], 5),
                exposure_clocks=summary, max_pair_skew_us=difference)


def inspect(path):
    info = s.inspect(path, probe_streams=True)
    require(info.model in ("Insta360 X4", "Insta360 X5", "Insta360 X6") and not info.proxy,
            "expected a modern dual-track original")
    fields = ("stream=index,avg_frame_rate,time_base,start_pts,nb_frames:"
              "packet=stream_index,pts,duration")
    report = subprocess.check_output([video_tool(None, "ffprobe"), "-v", "error", "-select_streams", "v",
                                      "-read_intervals", f"%+#{MAX_FRAMES * 2 + 1}",
                                      "-show_entries", fields, "-of", "json=compact=1", path],
                                     timeout=300, stderr=subprocess.DEVNULL)
    decoded = json.loads(report)
    count, rate = video_clock(decoded)
    track = decoded["streams"][0]
    require(info.tracks == 2 and math.isclose(info.fps, float(rate)), "different nominal rate")
    require(Fraction(info.num, info.den) * info.start_pts ==
            Fraction(track["time_base"]) * track["start_pts"],
            "different presentation origin")
    return dict(model=info.model, **timeline(records(path), count, rate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        path = Path(os.environ["SISU360_TIMING_SAMPLE"]).resolve(strict=True)
        print(json.dumps(inspect(path), allow_nan=False))
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, KeyError, TypeError, ArithmeticError, ValueError, RuntimeError,
            struct.error, subprocess.SubprocessError):
        parser.error("check the authorized original, camera timing data and FFprobe")


if __name__ == "__main__":
    main()
