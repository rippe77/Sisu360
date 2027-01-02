"""Compare a fixed or linearly moving view with a local pre-encoder fork trace.

Set SISU360_ORIGINAL (also SISU360_PROXY for --proxy) or SISU360_MAX for
--layout max_eac. Provide SISU360_TRACE or use --diagnostic to capture a
new trace in a temporary directory. Supply --frames from the intended
shot. Require native CFR, zero virtual shutter and ungraded RGB48LE.
Use --check-source to verify the decoded pictures. For a live run add
--check-export to compare decoded ProRes frames by SHA-256. A mismatch
is reported by output index starting at zero. Older saved traces
need independent recording, timing, lens, grade and hold checks.
"""

import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace

import numpy as np
import sisu360 as s


class Mismatch(ValueError):
    """Only these messages are safe to print for local fixtures."""


def require(ok, message):
    if not ok:
        raise Mismatch(message)


def numeric(values, shape):
    data = np.asarray(values)
    require(data.shape == shape and data.dtype.kind in "iuf" and np.isfinite(data).all(),
            "invalid or non-finite diagnostic values")
    return data.astype(np.float64, copy=False)


def rotations(values, shape):
    r = numeric(values, shape).reshape(-1, 3, 3)
    require(np.max(np.abs(r @ r.transpose(0, 2, 1) - np.eye(3))) < 1e-5
            and np.all(np.linalg.det(r) > 0), "invalid pose rotation")
    return r


def worst_angle(actual, expected):
    # atan2 remains sensitive to small errors with single-precision matrices.
    delta = rotations(actual, (2, 17, 3, 3)) @ expected.transpose(0, 2, 1)
    skew = delta - delta.transpose(0, 2, 1)
    sine = np.linalg.norm(skew[:, [2, 0, 1], [1, 2, 0]], axis=1)
    cosine = np.trace(delta, axis1=1, axis2=2) - 1
    return float(np.degrees(np.arctan2(sine, cosine)).max())


def view_key(args):
    angles = np.radians([args.yaw, args.pitch, args.roll])
    sy, sp, sr = np.sin(angles)
    cy, cp, cr = np.cos(angles)
    return (np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
            @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]))


PROJECTIONS = {"rectilinear": 145, "panini": 175, "fisheye": 220, "stereographic": 340}


def trajectory(args):
    """Sample unwrapped Euler angles and horizontal FOV at output frame centres."""
    start = numeric([args.yaw, args.pitch, args.roll, args.fov], (4,))
    end = start if args.end_view is None else numeric(args.end_view, (4,))
    require(args.end_view is None or args.frames > 1, "moving view needs multiple frames")
    require(all(5 <= fov <= PROJECTIONS[args.projection] for fov in (start[3], end[3])),
            "FOV outside projection limits")
    aims = []
    for yaw, pitch, roll, fov in np.linspace(start, end, num=args.frames):
        half = math.radians(fov) / 2
        if args.projection == "rectilinear":
            span = math.tan(half)
        elif args.projection == "fisheye":
            span = half
        else:
            span = 2 * math.tan(half / 2)
        aims.append(SimpleNamespace(yaw=float(yaw), pitch=float(pitch), roll=float(roll),
                                    fov=float(fov), focal=args.width / (2 * span)))
    return aims


def seam_band(args, middle, focal):
    # Reference front-lens middle row, pixel centres and 0.0349 rad blend.
    # Work in strips to avoid several full-resolution floating-point maps.
    mask = np.empty((args.height, args.width), dtype=bool)
    x = (np.arange(args.width) - (args.width - 1) / 2) / focal
    for start in range(0, args.height, 64):
        rows = slice(start, min(start + 64, args.height))
        y = (np.arange(rows.start, rows.stop)[:, None] - (args.height - 1) / 2) / focal
        if args.projection == "rectilinear":
            u, v, w = x, y, 1
        elif args.projection == "fisheye":
            radius = np.hypot(x, y)
            angle = np.minimum(radius, np.pi)
            scale = np.divide(np.sin(angle), radius, out=np.ones_like(angle), where=radius > 0)
            u, v, w = x * scale, y * scale, np.cos(angle)
        else:
            u, v = x, y
            w = 1 - (x*x if args.projection == "panini" else x*x + y*y) / 4
        z = middle[2, 0] * u + middle[2, 1] * v + middle[2, 2] * w
        mask[rows] = np.abs(z) <= math.sin(.0349) * np.sqrt(u*u + v*v + w*w)
    return mask


CHANNELS = ("choice", "apart", "y", "cb", "cr")


def check_trace(args, info, folder, aims, *, chart_interval=None):
    dual = args.layout == "insta"
    require(info.layout == args.layout and info.proxy == args.proxy and info.backend == args.backend,
            "source selection mismatch")
    require(info.num > 0 and info.den > 0, "missing time base")
    tick = Fraction(info.num, info.den)
    step = info.motion_step_pts
    if chart_interval is not None:
        ticks = chart_interval / tick
        require(step == 0 and args.stabilization == "camera" and ticks.denominator == 1,
                "expected an exact synthetic camera clock")
        step = ticks.numerator
    require(step > 0, "missing CFR clock")
    interval = tick * step
    require(math.isclose(float(1 / interval), info.fps), "source rate mismatch")
    expected = {f"pose-{i}-0.json" for i in range(args.frames)}
    expected.update(f"frame-{i}.rgb48le" for i in range(args.frames))
    require({p.name for p in folder.iterdir() if p.suffix in (".json", ".rgb48le")} == expected,
            "missing, extra or multipart trace files")
    rows = []
    for i, aim in enumerate(aims):
        path = folder / f"pose-{i}-0.json"
        rgb = folder / f"frame-{i}.rgb48le"
        require(path.stat().st_size <= 131072 and rgb.stat().st_size == args.width * args.height * 6,
                "wrong trace size or incomplete RGB frame")
        row = json.loads(path.read_text(encoding="utf-8"))
        frame = args.start_frame + i
        require(all(type(row[k]) is int for k in ("output", "source_frame", "part", "source_rate_num",
                                                   "source_rate_den", "source_lens_px", "decode_px"))
                and row["output"] == i and row["source_frame"] == frame and row["part"] == 0
                and row["last_part"] is True and row["new_source"] is True,
                "unexpected source sequence or multiple exposures")
        require(row["source_rate_num"] > 0 and row["source_rate_den"] > 0
                and interval == Fraction(row["source_rate_den"], row["source_rate_num"]),
                "reference rate mismatch")
        require(row["source_lens_px"] == info.height
                and row["decode_px"] * info.reframe_divisor == info.height
                and (dual or info.height == 1344), "reference decode size mismatch")
        sensor = numeric(row["sensor_s"], (2,))
        exposure = numeric(row["exposure_s"], (2,))
        readout = numeric(row["readout_s"], ())
        require(np.all(exposure >= 0) and readout >= 0,
                "invalid exposure timing")
        require(len(row["views"]) == 1, "motion blur or missing view")
        view = row["views"][0]
        require(view["projection"] == args.projection
                and view["centre_x"] == (args.width - 1) / 2 and view["centre_y"] == (args.height - 1) / 2
                and math.isclose(view["focal"], aim.focal), "view dimensions, projection or FOV mismatch")
        rotation = rotations(view["world_from_view"], (9,))[0]
        require(np.allclose(rotation, view_key(aim), atol=1e-8, rtol=0), "view angle mismatch")
        poses = rotations(row["camera_from_world"], (306,)) @ rotation
        require(len(row["seam"]) == (120 if dual else 0), "unexpected seam bin count")
        bins = None
        if dual:
            bins = numeric([[b[k] for k in CHANNELS] for b in row["seam"]], (120, 5))
            require(all(type(b["choice"]) is int and 0 <= b["choice"] < 40 for b in row["seam"]),
                    "invalid seam choice")
        else:
            require(np.allclose(sensor, float(frame * interval), atol=1e-9, rtol=0)
                    and 0 < exposure[0] == exposure[1] <= 1, "invalid MAX clock or exposure")
            require(readout == 0 and np.all(poses == poses[0]), "invalid MAX centre pose")
        timing = None
        if dual and chart_interval is None:
            timing = dict(sensor_s=sensor, exposure_s=exposure, readout_s=readout)
        rows.append((info.start_pts + frame * step, rgb, poses, bins, timing))
    return rows


def check_x4_timing(frame, index, timing):
    require(callable(getattr(frame, "_sensor_times", None)), "installed wheel lacks X4 sensor timing")
    actual = frame._sensor_times()
    require(type(actual["source_frame"]) is int and actual["source_frame"] == index,
            "X4 sensor index mismatch")
    # Both traces count from the first IMU sample, even for later shots.
    # Keep an absolute tolerance below the camera's microsecond timestamp tick.
    for field, expected in timing.items():
        value = numeric(actual[field], expected.shape)
        require(np.all(expected > 0) and np.all(value > 0)
                and np.allclose(value, expected, atol=1e-9, rtol=0),
                f"X4 {field} mismatch at source frame {index}")


def summary(histogram):
    count = int(histogram.sum())
    if not count:
        return None
    # Nearest-rank p95 over every channel value across all frames.
    return dict(samples=count, mean_abs=float(histogram @ np.arange(histogram.size)) / count,
                p95_abs=int(histogram.cumsum().searchsorted((95 * count + 99) // 100)),
                max_abs=int(np.flatnonzero(histogram)[-1]))


def shot_spec(args, original, rate, aims):
    """Match one source sample per output. Key every view to avoid easing or unwrap ambiguity."""
    def key(i, value):
        return dict(frame=i, value=value, ease="linear")

    spec = dict(version=1, recording=str(original), duration_frames=args.frames, sound="none",
                width=args.width, height=args.height,
                frame_rate=dict(frames=rate.numerator, seconds=rate.denominator),
                reference_frame=args.stabilization, projection=args.projection,
                source_time_s=[key(i, float((args.start_frame+i)/rate)) for i in (0, args.frames)],
                virtual_shutter_angle_deg=[key(0, 0)])
    if args.layout == "insta":
        spec["lens_profile"] = "bare"
    for field in ("yaw", "pitch", "roll", "fov"):
        name = "horizontal_fov_deg" if field == "fov" else field + "_deg"
        spec[name] = [key(i, getattr(aim, field)) for i, aim in enumerate(aims)]
    return spec


def json_object(data, message):
    try:
        value = json.loads(data)
    except (ValueError, RecursionError):
        raise Mismatch(message) from None
    require(isinstance(value, dict), message)
    return value


def same_file(path, reported):
    try:
        return isinstance(reported, str) and path.samefile(reported)
    except (OSError, ValueError):
        return False


def integer_fields(row, **expected):
    return isinstance(row, dict) and all(type(row.get(k)) is int and row[k] == value
                                         for k, value in expected.items())


def video_format(encoder):
    if encoder == "prores_ks":
        return "prores", "yuv422p10le"
    require(encoder in ("libx264", "h264_nvenc"), "unknown diagnostic encoder")
    return "h264", "yuv420p"


def check_export(args, data, source, destination, rate, *, preview_start=None, shot_frames=None,
                 encoder="prores_ks", decoder="software", upstream=False):
    """Check the fork's own selection before inspecting the encoded result."""
    facts = json_object(data, "invalid diagnostic JSON")
    require(same_file(source, facts.get("rendered_from")), "diagnostic rendered_from mismatch")
    require(same_file(destination, facts.get("output_path")), "diagnostic output path mismatch")
    if upstream:
        require("decoder" not in facts and "encoder" not in facts and encoder == "libx264"
                and decoder == "software", "unexpected upstream codec selection")
    else:
        require(facts.get("decoder") == decoder and facts.get("encoder") == encoder,
                "diagnostic decoder or encoder mismatch")
    require(integer_fields(facts, interpolated_frames=0)
            and (getattr(args, "allow_vfi_fallback", False) or facts.get("vfi_warning") is None),
            "unexpected interpolation or VFI fallback")
    valid = facts.get("validation")
    require(isinstance(valid, dict) and valid.get("valid") is True
            and valid.get("projection") == args.projection
            and same_file(source, valid.get("recording")), "diagnostic recording or validation mismatch")

    # The fork rounds these values to hundredths. Its end time is the last
    # source sample, not the exclusive endpoint in the shot specification.
    def rounded(value, expected):
        return type(value) in (float, int) and abs(value - float(expected)) <= .005001

    duration = args.frames / rate
    shot_frames = args.frames if shot_frames is None else shot_frames
    bounds = getattr(args, "source_bounds", None)
    if bounds is None:
        bounds = (args.start_frame / rate, (args.start_frame + args.frames - 1) / rate)
    require(integer_fields(valid, duration_frames=shot_frames)
            and rounded(valid.get("duration_s"), shot_frames / rate)
            and rounded(valid.get("frames_per_second"), rate)
            and rounded(valid.get("source_start_s"), bounds[0])
            and rounded(valid.get("source_end_s"), bounds[1]),
            "diagnostic shot timing mismatch")
    if args.proxy or preview_start is not None:
        start = 0 if preview_start is None else preview_start
        quality = "proxy" if args.proxy else "original"
        require(facts.get("is_preview") is True and facts.get("source_quality") == quality
                and integer_fields(facts, start_frame=start, end_frame=start + args.frames,
                                   width=args.width, height=args.height)
                and rounded(facts.get("duration_s"), duration),
                "diagnostic preview selection, dimensions or interval mismatch")
    else:
        codec, pixel_format = video_format(encoder)
        verified = facts.get("verification")
        require(facts.get("metadata_stripped") is True
                and integer_fields(verified, width=args.width, height=args.height,
                                   frame_count=args.frames, unexpected_repeated_frames=0)
                and verified.get("verified") is True and verified.get("has_audio") is False
                and verified.get("codec") == codec and verified.get("pix_fmt") == pixel_format
                and rounded(verified.get("video_duration_s"), duration)
                and rounded(verified.get("frames_per_second"), rate),
                "diagnostic export verification mismatch")
    return valid.get("recorded_colour")


def video_tool(args, name):
    """Match the fork's explicit override, portable Windows install and PATH order."""
    override = os.environ.get(name.upper())
    diagnostic = getattr(args, "diagnostic", None)
    if not override and os.name == "nt" and diagnostic and (binary := shutil.which(diagnostic)):
        local = Path(binary).with_name(name + ".exe")
        if local.is_file():
            return str(local)
    return override or name


def probe_output(args, destination, rate, *, tags=None, encoder="prores_ks"):
    """Independently decode every preview or export frame on its exact output clock."""
    probe = video_tool(args, "ffprobe")
    entries = ("stream=codec_type,codec_name,profile,pix_fmt,width,height,time_base,duration_ts,"
               "color_range,color_space,color_primaries,color_transfer:frame=width,height,pts,duration")
    try:
        result = subprocess.run([probe, "-v", "error", "-threads", "1",
                                 "-of", "json", "-show_entries", entries, destination],
                                capture_output=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        raise Mismatch("cannot run ffprobe on diagnostic output, check FFPROBE or PATH") from None
    require(result.returncode == 0 and not result.stderr.strip(), "diagnostic ffprobe failed")
    report = json_object(result.stdout, "invalid ffprobe JSON")
    streams, frames = report.get("streams"), report.get("frames")
    require(isinstance(streams, list) and len(streams) == 1, "unexpected diagnostic streams")
    stream = streams[0]
    codec, pixel_format = video_format(encoder)
    require(integer_fields(stream, width=args.width, height=args.height)
            and stream.get("codec_type") == "video"
            and stream.get("codec_name") == codec
            and (codec != "prores" or stream.get("profile") == "HQ")
            and stream.get("pix_fmt") == pixel_format, "diagnostic stream mismatch")
    if tags is not None:
        require(stream.get("color_range") == "tv" and stream.get("color_space") == "bt709"
                and (stream.get("color_primaries"), stream.get("color_transfer")) == tags,
                "diagnostic color mismatch")
    try:
        tick = Fraction(stream["time_base"])
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        raise Mismatch("invalid diagnostic time base") from None
    require(tick > 0, "invalid diagnostic time base")
    duration = args.frames / rate
    valid_durations = {duration / tick}
    if codec == "h264":
        # MP4 edits use the default 1 kHz movie clock. The frame durations
        # below still have to match the media clock exactly.
        movie_ticks = (duration * 1000 + Fraction(1, 2)) // 1
        valid_durations.add((Fraction(movie_ticks, 1000) / tick + Fraction(1, 2)) // 1)
    require(type(stream.get("duration_ts")) is int and stream["duration_ts"] in valid_durations,
            "diagnostic duration mismatch")
    require(isinstance(frames, list) and len(frames) == args.frames, "diagnostic frame count mismatch")
    for i, frame in enumerate(frames):
        require(integer_fields(frame, width=args.width, height=args.height),
                "diagnostic frame dimensions mismatch")
        require(type(frame.get("pts")) is int and frame["pts"] * tick == i / rate,
                "diagnostic output PTS mismatch")
        if codec == "h264":
            require(type(frame.get("duration")) is int and frame["duration"] * tick == 1 / rate,
                    "diagnostic frame duration mismatch")
    return tick


def ffmpeg(tool, stage, *options, stdin=None):
    try:
        run = subprocess.run([tool, *options], stdin=stdin, capture_output=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        raise Mismatch(f"cannot run FFmpeg for {stage} or timed out") from None
    require(run.returncode == 0 and not run.stderr.strip(), f"FFmpeg {stage} failed")
    return run.stdout


def decoded_hashes(args, tool, path, tick, rate, *, encoder="prores_ks"):
    """Hash the native YUV planes, preserving every decoded sample and timestamp."""
    _, pixel_format = video_format(encoder)
    area = args.width * args.height
    expected_size = 4 * area if pixel_format == "yuv422p10le" else 3 * area // 2
    lines = ffmpeg(tool, "framehash", "-v", "error", "-xerror", "-threads", "1",
                   "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough", "-enc_time_base", "demux",
                   "-c:v", "rawvideo", "-pix_fmt", "+" + pixel_format, "-threads", "1",
                   "-f", "framehash", "-hash", "sha256", "pipe:1").splitlines()
    require(b"#hash: SHA256" in lines and f"#tb 0: {tick.numerator}/{tick.denominator}".encode() in lines,
            "unexpected framehash header")
    hashes = []
    for line in lines:
        if not line or line.startswith(b"#"):
            continue
        fields = [value.strip() for value in line.split(b",")]
        require(len(fields) == 6 and all(value.isdigit() for value in fields[:5]),
                "invalid framehash record")
        stream, dts, pts, duration, size = map(int, fields[:5])
        require(stream == 0 and dts == pts and tick*pts == len(hashes)/rate
                and tick*duration == 1/rate and size == expected_size,
                "framehash timing or plane size mismatch")
        digest = fields[5]
        require(len(digest) == 64 and all(c in b"0123456789abcdef" for c in digest),
                "invalid framehash digest")
        hashes.append(digest)
    require(len(hashes) == args.frames, "framehash count mismatch")
    return hashes


def compare_exports(args, src, folder, aims, ref):
    return compare_encoded(args, folder, ref,
                           lambda sink: compare_sequence(args, src, folder, aims, observe=sink))


def delivery_options(encoder, width, height, rate):
    if encoder == "prores_ks":
        return ["-c:v", encoder, "-profile:v", "3", "-vendor", "apl0", "-pix_fmt",
                "yuv422p10le", "-movflags", "+write_colr", "-f", "mov"]
    # Match the video-only defaults in the pinned fork's ffmpeg.blood.
    peak = width * height * float(rate)
    options = ["-c:v", encoder]
    if encoder == "libx264":
        peak *= .35
        options += ["-preset", "fast", "-crf", "18", "-maxrate", str(int(peak)),
                    "-bufsize", str(int(2 * peak))]
    else:
        peak *= .48
        options += ["-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", "18",
                    "-b:v", "0", "-maxrate", str(int(peak))]
    return options + ["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4"]


def compare_encoded(args, folder, ref, compare, *, encoder="prores_ks"):
    codec, pixel_format = video_format(encoder)
    options = delivery_options(encoder, args.width, args.height, ref.rate)
    expected = decoded_hashes(args, ref.tool, ref.path, ref.tick, ref.rate, encoder=encoder)
    primaries, transfer = ref.tags
    suffix = f":color_primaries={primaries}:color_trc={transfer}" if primaries else ""
    vf = ("scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
          "setparams=colorspace=bt709:range=tv" + suffix)
    rate = f"{ref.rate.numerator}/{ref.rate.denominator}"

    def encode(raw, stage):
        require(raw.tell() == args.frames * args.width * args.height * 6, "incomplete export input")
        raw.seek(0)
        path = folder.parent / ("check.mov" if codec == "prores" else "check.mp4")
        ffmpeg(ref.tool, stage, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le",
               "-s", f"{args.width}x{args.height}", "-r", rate, "-i", "pipe:0", "-map", "0:v:0",
               "-vf", vf, *options, path, stdin=raw)
        require(path.is_file() and path.stat().st_size > 0, f"missing output for {stage}")
        try:
            tick = probe_output(args, path, ref.rate, tags=ref.tags, encoder=encoder)
            actual = decoded_hashes(args, ref.tool, path, tick, ref.rate, encoder=encoder)
        except Mismatch as error:
            raise Mismatch(f"{stage} validation failed ({error})") from None
        path.unlink()
        return [i for i in range(args.frames) if actual[i] != expected[i]]

    # One bounded temporary file lets FFmpeg read pipe:0 with a timeout.
    # Collect frames during comparison to avoid another camera decode.
    with TemporaryFile(dir=folder.parent) as raw:
        def collect(bgr, _):
            raw.write(np.ascontiguousarray(bgr[..., ::-1], dtype="<u2"))

        report = compare(collect)
        differing = encode(raw, "Sisu360 export")
        # Re-encode the validated reference RGB48 as a control for the pipeline.
        raw.seek(0)
        raw.truncate()
        for i in range(args.frames):
            with (folder / f"frame-{i}.rgb48le").open("rb") as image:
                shutil.copyfileobj(image, raw)
        replay = encode(raw, "reference replay")
        if replay:
            raise Mismatch(f"reference replay mismatch at output {replay[0]}")
    report["export"] = dict(frames=args.frames, exact=args.frames - len(differing),
                            first_mismatch_output=differing[0] if differing else None,
                            reference_replay_exact=args.frames, pixel_format=pixel_format)
    return report


def check_window(args, info):
    require(info.motion_step_pts > 0 and info.num > 0 and info.den > 0, "missing CFR clock")
    require(0 <= args.start_frame < args.start_frame + args.frames <= info.motion_frames,
            "shot outside motion timeline")


def export_trace(args, original, info, folder, aims, *, proxy=""):
    require(not args.proxy or max(args.width, args.height) <= 960,
            "shot-preview limits the longer side to 960 pixels")
    check_window(args, info)
    rate = Fraction(info.den, info.num * info.motion_step_pts)
    require(math.isclose(float(rate), info.fps), "source rate mismatch")
    original = Path(original).resolve(strict=True)
    source = Path(proxy) if args.proxy else original
    require(not args.proxy or (source.is_file() and not source.samefile(original)),
            "expected a distinct LRV for preview")
    spec = shot_spec(args, original, rate, aims)
    destination = folder.parent / "export.mov"
    folder.mkdir()
    env = dict(os.environ, REFRAME360_RAW_DIR=str(folder), REFRAME360_RAW_RGB="1",
               REFRAME360_RAW_SOURCE="1" if getattr(args, "check_source", False) else "")
    delivery = getattr(args, "check_export", False)
    if delivery:
        binary = shutil.which(video_tool(args, "ffmpeg"))
        require(binary, "cannot find FFmpeg for export comparison")
        env["FFMPEG"] = str(Path(binary).absolute())
        version = ffmpeg(env["FFMPEG"], "version", "-version").split()
        require(len(version) >= 3 and version[:2] == [b"ffmpeg", b"version"]
                and version[2].removeprefix(b"n").split(b"-")[0].split(b".")[:2] == [b"9", b"1"],
                "export comparison requires FFmpeg 9.1")
    command = [args.diagnostic, "shot-preview" if args.proxy else "clip-export", "-",
               "--decoder", "software", "--color-grade", "none"]
    if not args.proxy:
        command.append("--strip-metadata")
    try:
        result = subprocess.run([*command, "-o", destination], capture_output=True, timeout=600,
                                env=env, input=json.dumps(spec, allow_nan=False).encode())
    except (OSError, subprocess.SubprocessError):
        raise Mismatch("cannot run diagnostic or export timed out") from None
    require(result.returncode == 0 and destination.is_file() and destination.stat().st_size > 0,
            "local diagnostic export failed")
    colour = check_export(args, result.stdout, source, destination, rate)
    tags = None
    if delivery:
        tags = {"Rec.709": ("bt709", "bt709"), "HLG": ("bt2020", "arib-std-b67"),
                "I-Log": (None, None), "X3 LOG": (None, None)}.get(colour)
        require(tags is not None, "unknown reference recording color")
    tick = probe_output(args, destination, rate, tags=tags)
    if delivery:
        return SimpleNamespace(tool=env["FFMPEG"], rate=rate, path=destination, tick=tick, tags=tags)


def compare(args):
    dual = args.layout == "insta"
    require(1 <= args.frames <= 360 and args.start_frame >= 0, "invalid trace range")
    require(not args.continuous_seam or (dual and args.start_frame > 0),
            "continuous seam control requires a later dual-lens window")
    require(dual or not args.proxy, "MAX proxy comparison is unavailable")
    match_decode = getattr(args, "match_decode", False)
    require(dual or not match_decode, "--match-decode requires X4")
    require(not getattr(args, "check_export", False) or args.diagnostic, "--check-export requires --diagnostic")
    require(all(16 <= n <= 7680 and n % 2 == 0 for n in (args.width, args.height))
            and args.width * args.height * args.frames * 6 <= 512 * 1024**2,
            "invalid dimensions or trace larger than diagnostic budget")
    aims = trajectory(args)
    original = os.environ["SISU360_ORIGINAL" if dual else "SISU360_MAX"]
    proxy = os.environ["SISU360_PROXY"] if args.proxy else ""
    require(original and (not args.proxy or proxy), "empty fixture variable")
    options = {} if args.stabilization == "camera" else {"orientation": args.orientation}
    reset = dual and args.start_frame and not args.continuous_seam
    if reset or match_decode:
        info = s.inspect(original, proxy=proxy, lens="bare", motion=True, **options)
        check_window(args, info)
        if match_decode:
            views = [s.View(args.width, args.height, fov=aim.fov, projection=args.projection)
                     for aim in aims]
            options["reframe_divisor"] = s.reframe_divisor(info.height, views)
        if reset:
            # Keep the original IMU clock and reset the recursive seam filter only.
            options["seam_reset_pts"] = info.start_pts + args.start_frame * info.motion_step_pts
    with s.open(original, proxy=proxy, lens="bare" if dual else "auto", motion=True,
                seam="reframe" if dual else "fixed", backend=args.backend, **options) as src:
        require(src.info.reframe_divisor == options.get("reframe_divisor", 1), "unexpected decode divisor")
        if "seam_reset_pts" in options:
            require(src.info.seam_reset_pts == src.info.start_pts + args.start_frame * src.info.motion_step_pts,
                    "shot reset PTS mismatch")
        if args.diagnostic:
            with TemporaryDirectory() as temp:
                folder = Path(temp) / "trace"
                reference = export_trace(args, original, src.info, folder, aims, proxy=proxy)
                if reference is not None:
                    return compare_exports(args, src, folder, aims, reference)
                return compare_sequence(args, src, folder, aims)
        check_window(args, src.info)
        folder = os.environ["SISU360_TRACE"]
        require(folder, "empty trace variable")
        return compare_sequence(args, src, Path(folder), aims)


def source_digests(folder, count):
    paths = [folder / f"source-{i}-0.sha256" for i in range(count)]
    require(set(folder.glob("*.sha256")) == set(paths), "missing or extra source digests")
    digests = []
    for path in paths:
        require(path.stat().st_size == 65, "invalid source digest")
        raw = path.read_bytes()
        require(raw.endswith(b"\n") and all(c in b"0123456789abcdef" for c in raw[:-1]),
                "invalid source digest")
        digests.append(bytes.fromhex(raw[:-1].decode("ascii")))
    return digests


def frame_error(diff, histogram):
    """Count a pixel as equal only when all three channel codes match."""
    histogram += np.bincount(diff.ravel(), minlength=histogram.size)
    total = diff.shape[0] * diff.shape[1]
    return dict(exact_pixels=total - int(np.count_nonzero(diff.any(axis=2))),
                max_abs=int(diff.max()), mean_abs=float(diff.mean()))


def compare_sequence(args, src, folder, aims, *, chart_interval=None, observe=None):
    """Compare identical native instants. Only generated charts supply their own CFR clock."""
    dual = args.layout == "insta"
    counts, band = np.zeros((2, 65536), dtype=np.int64)
    check_8bit = getattr(args, "check_8bit", False)
    counts8 = np.zeros(256, dtype=np.int64)
    differences = []
    frames = []
    info = src.info
    rows = check_trace(args, info, folder, aims, chart_interval=chart_interval)
    digests = source_digests(folder, len(rows)) if getattr(args, "check_source", False) else []
    checked_times = 0
    for i, (pts, rgb, poses, bins, timing) in enumerate(rows):
        frame = src.seek_pts(pts) if i == 0 and args.start_frame else src.next()
        require(frame is not None and frame.pts == pts and frame.time_base == (info.num, info.den),
                "source PTS mismatch or premature EOF")
        if timing is not None:
            check_x4_timing(frame, args.start_frame + i, timing)
            checked_times += 1
        if digests:
            require(frame._matches_source(digests[i]), f"decoded source mismatch at output {i}")
        aim = aims[i]
        settings = dict(yaw=aim.yaw, pitch=aim.pitch, roll=aim.roll, fov=aim.fov,
                        projection=args.projection, interpolation=args.interpolation,
                        stabilization=args.stabilization)
        view = s.View(args.width, args.height, bits=16, **settings)
        angle = worst_angle(frame._poses(view), poses)
        if dual:
            differences.append(np.abs(numeric(frame._seam(), (120, 5)) - bins))
        actual = frame.render(view)
        require(actual.shape == (args.height, args.width, 3) and actual.dtype == np.uint16,
                "invalid rendered frame")
        reference = np.fromfile(rgb, dtype="<u2").reshape(actual.shape)[..., ::-1]
        if observe is not None:
            observe(actual, reference)
        diff = np.abs(actual.astype(np.int32) - reference)
        error = frame_error(diff, counts)
        if dual:
            band += np.bincount(diff[seam_band(args, poses[8], aim.focal)].ravel(), minlength=65536)
        if check_8bit:
            # Render the public 8-bit path on the same decoded instant. Only the
            # fork's RGB48 is rounded to a byte here. Widen before adding 128.
            bgr8 = frame.render(s.View(args.width, args.height, bits=8, **settings))
            require(bgr8.shape == actual.shape and bgr8.dtype == np.uint8,
                    "invalid 8-bit rendered frame")
            ref8 = (reference.astype(np.int32) + 128) // 257
            error["bgr8"] = frame_error(np.abs(bgr8 - ref8), counts8)
        frames.append(dict(output=i, source_frame=args.start_frame + i,
                           pose_deg=angle, **error))
    total = len(frames) * args.width * args.height
    pixels = dict(total=total, exact=sum(row["exact_pixels"] for row in frames))
    bgr8_report = None
    if check_8bit:
        exact = sum(row["bgr8"]["exact_pixels"] for row in frames)
        bgr8_report = dict(codes=summary(counts8), pixels=dict(total=total, exact=exact))
    seam = None
    if dual:
        delta = np.vstack(differences)
        seam = {name: dict(mismatches=int(np.count_nonzero(values)), max_abs=float(values.max()))
                for name, values in zip(CHANNELS, delta.T, strict=True)}
    history = None
    if dual:
        history = "source" if info.seam_reset_pts is None else "shot"
    return dict(version=s.__version__, pixel_revision=s.pixel_revision, frames=len(frames),
                capture="live" if getattr(args, "diagnostic", None) else "saved",
                verified_inputs=len(digests), verified_x4_timings=checked_times,
                diagnostic_downloads=len(digests)*info.tracks if digests and args.backend == "cuda" else 0,
                seam_history=history, pixels=pixels, bgr8=bgr8_report,
                reframe_divisor=info.reframe_divisor,
                layout=args.layout, proxy=args.proxy, start_frame=args.start_frame,
                width=args.width, height=args.height, yaw=args.yaw, pitch=args.pitch,
                roll=args.roll, fov=args.fov, projection=args.projection, end_view=args.end_view,
                orientation=None if args.stabilization == "camera" else args.orientation,
                backend=args.backend, interpolation=args.interpolation,
                stabilization=args.stabilization, codes=summary(counts), seam_band=summary(band),
                seam=seam, worst_pose_deg=max(row["pose_deg"] for row in frames), per_frame=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--check-8bit", action="store_true",
                        help="also test native BGR8 against rounded pre-encoder RGB48")
    parser.add_argument("--check-export", action="store_true",
                        help="compare decoded ProRes pixels from a live --diagnostic run with FFmpeg 9.1")
    parser.add_argument("--check-source", action="store_true",
                        help="check the P010LE draw buffers after any reduction, with diagnostic downloads on CUDA")
    parser.add_argument("--match-decode", action="store_true",
                        help="choose the X4 lens resolution from all requested views as in the fork")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--continuous-seam", action="store_true",
                        help="negative control for later X4 shots, warm the seam from source start")
    parser.add_argument("--layout", choices=("insta", "max_eac"), default="insta")
    parser.add_argument("--proxy", action="store_true")
    parser.add_argument("--diagnostic", help="capture a fresh trace with this local instrumented binary")
    parser.add_argument("--projection", choices=tuple(PROJECTIONS), default="rectilinear")
    parser.add_argument("--end-view", type=float, nargs=4, metavar=("YAW", "PITCH", "ROLL", "FOV"),
                        help="last frame, linear degrees from the start, angles are unwrapped")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--interpolation", choices=("cubic", "reframe"), default="reframe")
    parser.add_argument("--orientation", choices=("native", "reframe"), default="reframe")
    parser.add_argument("--stabilization", choices=("camera", "world", "camera_heading", "fpv"),
                        default="camera")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    for name, default in (("yaw", 90), ("pitch", 0), ("roll", 0), ("fov", 50)):
        parser.add_argument("--" + name, type=float, default=default)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args), allow_nan=False))
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, OverflowError, AttributeError,
            subprocess.SubprocessError):
        parser.error("check fixture environment, trace format and installed diagnostic wheel")


if __name__ == "__main__":
    main()
