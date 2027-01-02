"""Check unprojected I-Log lens samples against the pinned fork's display transform."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import sisu360 as s

from compare_fork import Mismatch, require


def tool(key):
    found = shutil.which(os.environ.get(key, key.lower()))
    require(found, f"missing {key}")
    exe = str(Path(found).resolve(strict=True))
    version = subprocess.check_output([exe, "-version"], stderr=subprocess.DEVNULL, timeout=30)
    words = version.split()
    require(len(words) > 2 and words[:2] == [key.lower().encode(), b"version"]
            and words[2].removeprefix(b"n").split(b"-")[0].split(b".")[:2] == [b"9", b"1"],
            "comparison requires FFmpeg 9.1")
    return exe


def recording(original, *, allow_standard=False):
    info = s.inspect(original, probe_streams=True)
    require(info.model in ("Insta360 X5", "Insta360 X6") and not info.proxy and info.tracks == 2,
            "expected a dual-track X5 or X6 original")
    if allow_standard:
        require(info.color in ("I_Log", "standard"), "unrecognized camera color")
    else:
        require(info.color == "I_Log", "expected an I-Log original")
    require(info.matrix == "bt709" and info.range in ("tv", "pc"), "expected tagged BT.709 input")
    fields = "codec_name,width,height,nb_frames,pix_fmt,color_range,color_space,avg_frame_rate"
    result = subprocess.check_output([tool("FFPROBE"), "-v", "error", "-select_streams", "v",
                                      "-show_entries", "stream=" + fields, "-of", "json", original],
                                     stderr=subprocess.DEVNULL, timeout=60)
    tracks = json.loads(result)["streams"]
    require(len(tracks) == 2 and tracks[0] == tracks[1], "expected two matching video tracks")
    track = tracks[0]
    depth = {"yuv420p10le": 10, "yuv420p": 8, "yuvj420p": 8}.get(track["pix_fmt"])
    require(depth and depth == info.source_bits and track["codec_name"] == "hevc"
            and track["color_range"] == info.range and track["color_space"] == info.matrix,
            "unexpected track color or format")
    require(256 <= info.width == track["width"] <= 8192 and 256 <= info.height == track["height"] <= 8192
            and info.height % 2 == info.width % 2 == 0, "unexpected lens dimensions")
    require(int(track["nb_frames"]) >= 3, "recording too short")
    return info, track


def samples(data, width, height, bits, normalized, side=128, *, nvdec=False):
    """Select a regular grid of actual luma samples with their co-sited 4:2:0 pairs."""
    dtype = "<u2" if normalized or bits == 10 else "u1"
    codes = np.frombuffer(data, dtype=dtype)
    area = width * height
    require(codes.size == area * 3 // 2, "incomplete decoded picture")
    y = np.linspace(0, height - 1, side, dtype=int)[:, None]
    x = np.linspace(0, width - 1, side, dtype=int)
    luma = codes[y * width + x]
    uv = (y // 2) * (width // 2) + (x // 2)
    if normalized or nvdec:
        u, v = codes[area + 2 * uv], codes[area + 2 * uv + 1]
    else:
        u, v = codes[area + uv], codes[area + area // 4 + uv]
    result = np.stack((luma, u, v), axis=-1).astype("<u2")
    if normalized or (nvdec and bits == 10):
        require(not np.any(result & 63), "unexpected P010 alignment")
    else:
        require(result.max() < (1 << bits), "unexpected planar code depth")
        result <<= 16 - bits
    return result.tobytes()


def extract(ffmpeg, original, info, track, stream, normalized, *, nvdec=False, collect=samples):
    n = int(track["nb_frames"])
    # Spread the comparison over three pictures. The diagnostic only reads
    # a bounded prefix of longer inputs and retains one frame at a time.
    stop = min(n - 1, 120)
    filters = [f"select=eq(n\\,0)+eq(n\\,{stop // 2})+eq(n\\,{stop})"]
    hardware = []
    if nvdec:
        require(not normalized, "compare hardware samples before normalization")
        hardware = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        filters.extend(["hwdownload", "format=" + ("p010le" if info.source_bits == 10 else "nv12")])
    elif normalized:
        if info.range != "tv":
            filters.append("scale=out_range=tv:out_color_matrix=bt709")
        filters.append("format=p010le")
    else:
        filters.append("format=" + track["pix_fmt"])
    command = [ffmpeg, "-v", "error", "-xerror", "-nostdin", "-threads", "2",
               "-filter_threads", "1", *hardware, "-noautorotate", "-i", original, "-map", f"0:v:{stream}",
               "-vf", ",".join(filters), "-frames:v", "3", "-fps_mode", "passthrough",
               "-f", "rawvideo", "-threads", "1", "pipe:1"]
    size = info.width * info.height * 3
    if not normalized and info.source_bits == 8:
        size //= 2
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        try:
            values = [collect(process.stdout.read(size), info.width, info.height,
                              info.source_bits, normalized, nvdec=nvdec) for _ in range(3)]
            require(not process.stdout.read(1) and process.wait(timeout=60) == 0,
                    "unexpected frame length or decode failure")
        finally:
            if process.poll() is None:
                process.kill()
    return b"".join(values)


def verify(folder, fork, probe, backends, value_range, read_control=None, write_control=None):
    count = (folder / "samples.p010").stat().st_size // 6
    require(count > 0 and not (folder / "graded.f32").exists(), "unexpected input or stale result")
    if read_control is None:
        subprocess.run([fork], cwd=folder, capture_output=True, timeout=60, check=True)
    else:
        for name in ("input.p010", "samples.p010"):
            stored = read_control / name
            require(stored.stat().st_size == count * 6 and stored.read_bytes() == (folder / name).read_bytes(),
                    "cached and current input samples differ")
        reference = read_control / "graded.f32"
        require(reference.stat().st_size == count * 12, "invalid cached sample count")
        shutil.copyfile(reference, folder / reference.name)
    require((folder / "graded.f32").stat().st_size == count * 12, "invalid reference sample count")
    for mode in backends:
        result = subprocess.run([probe, mode, value_range], cwd=folder, capture_output=True, timeout=60)
        require(result.returncode == 0 and result.stdout.split() == [mode.encode(), str(count).encode(), b"exact"],
                f"{mode} conversion or grade check failed")
    if write_control is not None:
        # Keep only verified samples in a new private directory.
        write_control.mkdir()
        for name in ("input.p010", "samples.p010", "graded.f32"):
            shutil.copyfile(folder / name, write_control / name)
    return count


def compare(work, cuda, read_control=None, write_control=None):
    if write_control is not None:
        require(not write_control.exists(), "choose a new private control directory")
    original = Path(os.environ["SISU360_ILOG_SAMPLE"]).resolve(strict=True)
    fork = None if read_control is not None else Path(os.environ["SISU360_ILOG_FORK"]).resolve(strict=True)
    probe = Path(os.environ["SISU360_GRADE_PROBE"]).resolve(strict=True)
    info, track = recording(original)
    ffmpeg = tool("FFMPEG")
    backends = ["cpu", "cuda"] if cuda else ["cpu"]
    with TemporaryDirectory(dir=work) as temp:
        folder = Path(temp)
        for name, normalized in (("input.p010", False), ("samples.p010", True)):
            with (folder / name).open("xb") as output:
                for index in range(2):
                    codes = extract(ffmpeg, original, info, track, index, normalized)
                    if cuda and not normalized:
                        device = extract(ffmpeg, original, info, track, index, False, nvdec=True)
                        require(device == codes, "different software and NVDEC samples")
                    output.write(codes)
        count = verify(folder, fork, probe, backends, info.range, read_control, write_control)
    return dict(model=info.model, bits=info.source_bits, range=info.range, mode=info.color,
                samples=count, tracks=2, frames_per_track=3, exact=backends, replay=read_control is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--cuda", action="store_true", help="also compare NVDEC samples and the device transform")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--read-control", type=Path, help="replay verified samples instead of running the fork")
    controls.add_argument("--write-control", type=Path, help="new private directory to retain verified samples")
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.work, args.cuda, args.read_control, args.write_control)))
    except Mismatch as error:
        parser.error(str(error))
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError):
        parser.error("check the authorized original, executables and local storage")


if __name__ == "__main__":
    main()
