"""Check synthetic transfers and optionally peak live allocations in Nsight SQLite exports."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3


def check_trace(db, mode):
    # The GPU fixture is 512 x 256 NV12. Output is packed 320 x 180 BGR8.
    expected = {"nvdec": {131072: 12, 65536: 12}, "host": {172800: 12}, "device": {}}[mode]
    (kernels,) = db.execute("""
        SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id = k.shortName WHERE s.value = 'project_view'
    """).fetchone()
    if kernels != (0 if mode == "nvdec" else 12):
        raise ValueError(f"{mode}: unexpected projection count {kernels}")
    if not db.execute("SELECT id FROM ENUM_CUDA_MEMCPY_OPER WHERE name = 'CUDA_MEMCPY_KIND_DTOH'").fetchone():
        raise ValueError("unrecognized transfer direction table")
    counts = dict(db.execute("""
        SELECT m.bytes, count(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY m
        JOIN ENUM_CUDA_MEMCPY_OPER op ON op.id = m.copyKind
        WHERE op.name = 'CUDA_MEMCPY_KIND_DTOH' GROUP BY m.bytes
    """))
    if counts != expected:
        raise ValueError(f"{mode}: unexpected device-to-host copies {counts}")
    return counts


def peak_device_bytes(db):
    """Peak live CUDA device and array bytes in a complete one-GPU trace."""
    events = db.execute("""
        SELECT e.globalPid, e.deviceId, e.contextId, e.address, e.bytes, k.name, op.name
        FROM CUDA_GPU_MEMORY_USAGE_EVENTS e
        LEFT JOIN ENUM_CUDA_MEM_KIND k ON k.id = e.memKind
        LEFT JOIN ENUM_CUDA_DEV_MEM_EVENT_OPER op ON op.id = e.memoryOperationType
        ORDER BY e.start, e.rowid
    """)
    live = {}
    current = peak = 0
    device = None
    for pid, gpu, context, address, size, kind, op in events:
        if not kind or not op:
            raise ValueError("unrecognized CUDA memory event")
        if kind not in ("CUDA_MEMOPR_MEMORY_KIND_DEVICE", "CUDA_MEMOPR_MEMORY_KIND_ARRAY"):
            continue
        if device is None:
            device = gpu
        if gpu != device or gpu is None or size is None or size <= 0 or address is None:
            raise ValueError("expected valid single-device allocation data")
        key = pid, context, kind, address
        if op == "CUDA_DEV_MEM_EVENT_OPR_ALLOCATION" and key not in live:
            live[key] = size
            current += size
            peak = max(peak, current)
        elif op == "CUDA_DEV_MEM_EVENT_OPR_DEALLOCATION" and live.get(key) == size:
            del live[key]
            current -= size
        else:
            raise ValueError("inconsistent allocation or release")
    if live or not peak:
        raise ValueError("incomplete CUDA allocation trace")
    return peak


def check_export_trace(db, route, frames, grid_uploads):
    """Check the moving X4 benchmark's BGR8 transfers and bounded seam traffic."""
    if frames < 2 or not 1 <= grid_uploads <= frames:
        raise ValueError("invalid frame or grid upload count")
    rows = db.execute("""
        SELECT op.name, m.bytes, count(*), sum(m.end - m.start)
        FROM CUPTI_ACTIVITY_KIND_MEMCPY m
        LEFT JOIN ENUM_CUDA_MEMCPY_OPER op ON op.id = m.copyKind
        GROUP BY op.name, m.bytes
    """)
    copies = {}
    for kind, size, count, duration in rows:
        if kind == "CUDA_MEMCPY_KIND_DTOD":
            continue
        if kind not in ("CUDA_MEMCPY_KIND_HTOD", "CUDA_MEMCPY_KIND_DTOH"):
            raise ValueError("unexpected copy direction")
        copies[kind[-4:], size] = (count, duration)
    # A full 4K frame has no row padding. Limit every other host transfer
    # to the overlap readback, including the two source lens planes.
    full = 3840 * 2160 * 3
    expected = {("HTOD", 272640): grid_uploads, ("DTOH", 408960): frames,
                ("DTOH", 4): frames}
    if route == "roundtrip":
        expected.update({("HTOD", full): frames, ("DTOH", full): frames})
    elif route not in ("device", "prefetch"):
        raise ValueError("unsupported route")
    for key, count in expected.items():
        if copies.get(key, (0, 0))[0] != count:
            raise ValueError(f"expected {count} copies of {key}")
    for key in copies:
        if key not in expected and (key[0] == "DTOH" or key[1] > 65536):
            raise ValueError(f"unexpected host transfer {key}")
    # Bound total upload too, so another image split across small calls fails.
    other = sum(count * key[1] for key, (count, _) in copies.items() if key not in expected)
    if other > frames * 65536:
        raise ValueError("unexpected aggregate descriptor uploads")
    return {f"{kind}_{size}": {"count": count, "ms": round(duration / 1e6, 3)}
            for (kind, size), (count, duration) in sorted(copies.items())}


def covered_ns(spans):
    """Measure the union of host or device time intervals without counting overlap twice."""
    total = 0
    last = None
    for start, end in sorted(spans):
        if end < start:
            raise ValueError("invalid trace interval")
        if last is None or start >= last:
            total += end - start
        elif end > last:
            total += end - last
        last = max(end, last) if last is not None else end
    return total


def export_timing(db, frames):
    """Relate host API waits to device work in a single-process X4 export trace."""
    rows = db.execute("""
        SELECT s.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id = k.shortName
        WHERE s.value IN ('sample_exposure', 'project_corners', 'gather_overlap')
        UNION ALL
        SELECT s.value, d.start, d.end FROM NVVIDEO_DECODER_API d
        JOIN StringIds s ON s.id = d.nameId WHERE s.value LIKE 'cuvidMapVideoFrame%'
        UNION ALL
        SELECT s.value, e.start, e.end FROM NVVIDEO_ENCODER_API e
        JOIN StringIds s ON s.id = e.nameId WHERE s.value IN ('nvEncEncodePicture', 'nvEncLockBitstream')
    """)
    groups = {}
    for name, start, end in rows:
        key = "decoder_map" if name.startswith("cuvidMapVideoFrame") else name
        groups.setdefault(key, []).append((start, end))

    copies = db.execute("""
        SELECT m.bytes, a.start, a.end FROM CUPTI_ACTIVITY_KIND_MEMCPY m
        JOIN ENUM_CUDA_MEMCPY_OPER op ON op.id = m.copyKind
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME a ON a.correlationId = m.correlationId
        JOIN StringIds s ON s.id = a.nameId
        WHERE op.name = 'CUDA_MEMCPY_KIND_DTOH' AND m.bytes IN (4, 408960)
          AND s.value LIKE 'cudaMemcpy%'
    """)
    for size, start, end in copies:
        groups.setdefault("status_api" if size == 4 else "gather_api", []).append((start, end))

    # These are host waits, not PCIe transfer durations. The device timestamps
    # are reported separately by check_export_trace. Multiple strips can
    # contribute to a picture, and decode includes preroll.
    for name in ("sample_exposure", "project_corners", "gather_overlap", "status_api", "gather_api",
                 "decoder_map", "nvEncEncodePicture", "nvEncLockBitstream"):
        count = len(groups.get(name, []))
        if count < frames or (name in ("status_api", "gather_api") and count != frames):
            raise ValueError(f"incomplete or ambiguous timing for {name}")

    # The tagged X4 benchmark uses two square 3840-pixel NV12 tracks.
    # Direct decoder surfaces have no copy. The normal FFmpeg path has
    # one Y and one UV plane per mapping, including seek preroll.
    luma = 3840 * 3840
    sizes = {luma: 0, luma // 2: 0}
    surfaces = groups["decoder_plane_copies"] = []
    other = groups["other_device_copies"] = []
    for size, start, end in db.execute("""
        SELECT m.bytes, m.start, m.end FROM CUPTI_ACTIVITY_KIND_MEMCPY m
        JOIN ENUM_CUDA_MEMCPY_OPER op ON op.id = m.copyKind
        WHERE op.name = 'CUDA_MEMCPY_KIND_DTOD'
    """):
        if size in sizes:
            sizes[size] += 1
            surfaces.append((start, end))
        else:
            other.append((start, end))
    if surfaces and any(count != len(groups["decoder_map"]) for count in sizes.values()):
        raise ValueError("incomplete or ambiguous decoder plane copies")

    def overlap(a, b):
        return round((covered_ns(a) + covered_ns(b) - covered_ns(a + b)) / 1e6, 3)

    kernels = groups["project_corners"] + groups["sample_exposure"]
    report = {name: {"count": len(group), "ms": round(covered_ns(group) / 1e6, 3)}
              for name, group in sorted(groups.items())}
    report["status_api_during_kernels_ms"] = overlap(groups["status_api"], kernels)
    report["decoder_map_during_kernels_ms"] = overlap(groups["decoder_map"], kernels)
    report["decoder_copies_during_kernels_ms"] = overlap(surfaces, kernels)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="fixture directory or one SQLite export with --memory")
    parser.add_argument("--memory", action="store_true", help="require complete CUDA memory events")
    parser.add_argument("--export", choices=["device", "roundtrip", "prefetch"])
    parser.add_argument("--timing", action="store_true", help="compare host API waits with CUDA kernels")
    parser.add_argument("--frames", type=int, help="output count in a complete 4K export trace")
    parser.add_argument("--grid-uploads", type=int, help="expected seam grid transfer count")
    args = parser.parse_args()
    if args.timing and not args.export:
        parser.error("--timing requires --export")
    folder = args.path
    if args.export and not (folder.is_file() and args.frames and args.grid_uploads):
        parser.error("--export requires one SQLite trace, --frames and --grid-uploads")
    if folder.is_file():
        if not (args.memory or args.export):
            parser.error("single-trace inspection requires --memory or --export")
        with closing(sqlite3.connect(folder.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if args.export:
                print(check_export_trace(db, args.export, args.frames, args.grid_uploads))
                if args.timing:
                    print(export_timing(db, args.frames))
            if args.memory:
                print(f"peak live device and array bytes {peak_device_bytes(db)}")
        return
    for mode in ("nvdec", "host", "device"):
        path = (folder / f"{mode}.sqlite").resolve(strict=True)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            counts = check_trace(db, mode)
            print(f"{mode} D2H bytes and counts {counts}")
            if args.memory:
                print(f"{mode} peak live device and array bytes {peak_device_bytes(db)}")


if __name__ == "__main__":
    main()
