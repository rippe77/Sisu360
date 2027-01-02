"""Local, opt-in regression checks for immutable camera fixtures."""

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from compare_fork import require


def cache_options(parser):
    parser.add_argument("--reference-cache", type=Path,
                        help="private directory for per-picture reference checksums")
    parser.add_argument("--keep-trace", action="store_true",
                        help="also retain raw diagnostic traces on cache creation if space allows")


def cache_path(root, payload, source, diagnostic, ffmpeg, settings):
    # Avoid reading gigabytes per case. The approved recordings are read-only.
    def identity(path):
        path = Path(path).resolve(strict=True)
        stat = path.stat()
        return str(path), stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino

    binary = shutil.which(diagnostic)
    require(binary, "cannot find diagnostic")
    key = [1, payload, settings, identity(payload["recording"]), identity(source),
           identity(binary), identity(ffmpeg)]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return root / (digest + ".sisu360-reference")


def checksum(image):
    # BGR order at both depths, no stride padding. No copy for native render buffers.
    return hashlib.sha256(np.ascontiguousarray(image)).hexdigest()


def reference_row(parts, expected, expected8):
    sources = [doc["source_frame"] for _, doc, _ in parts for _ in doc["views"]]
    return dict(sources=sources, bgr16=checksum(expected), bgr8=checksum(expected8.astype("u1")))


def retain_trace(folder, ready):
    """Keep the disposable diagnostic if possible, without risking the manifest."""
    reserve = 1024**3
    if shutil.disk_usage(ready).free < reserve:
        return
    try:
        folder.rename(ready / "trace")
        return
    except OSError:
        # A local temp directory and the cache may be on different volumes.
        pass
    size = sum(p.stat().st_size for p in folder.iterdir())
    if shutil.disk_usage(ready).free < size + reserve:
        return
    # Keep incomplete copies outside the entry, even if another process
    # consumes the free space after the check. The temporary tree owns them.
    pending = ready.parent / "copy"
    try:
        shutil.copytree(folder, pending)
        pending.rename(ready / "trace")
    except OSError:
        # Retention is optional. The caller reports trace_stored=false.
        return


def save_reference(entry, rows, folder, keep_trace):
    entry.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=entry.parent, suffix=".sisu360-reference") as temp:
        ready = Path(temp) / "ready"
        ready.mkdir()
        (ready / "frames.json").write_text(json.dumps(rows), encoding="ascii")
        if keep_trace:
            retain_trace(folder, ready)
        # Publish only a complete entry. Never replace a failed baseline.
        ready.rename(entry)
    return (entry / "trace").is_dir()


def check_reference(entry, args, shot, byte_shot):
    """Return a short success report or the first failing output to diagnose."""
    rows = json.loads((entry / "frames.json").read_bytes())
    require(isinstance(rows, list) and len(rows) == args.frames, "invalid reference cache length")
    shape = (args.height, args.width, 3)
    replay = []
    samples = 0
    for index, row in enumerate(rows):
        plan = [part.source_frame for part in shot.samples(index)]
        if plan != row["sources"]:
            return None, index
        samples += len(plan)
        for renderer, dtype, field in ((shot, "<u2", "bgr16"), (byte_shot, "u1", "bgr8")):
            image = renderer.render(index)
            if image.shape != shape or image.dtype != dtype or checksum(image) != row[field]:
                return None, index
        if args.replay and index in {0, args.frames // 2, args.frames - 1}:
            replay.append(index)
    for index in reversed(replay):
        if checksum(shot.render(index)) != rows[index]["bgr16"]:
            return None, index
    return dict(reference="checksums", frames=args.frames, samples=samples,
                pixels=args.frames * args.width * args.height, replayed=len(replay),
                differing_rgb48=0, differing_bgr8=0), None
