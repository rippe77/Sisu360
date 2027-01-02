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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="fixture directory or one SQLite export with --memory")
    parser.add_argument("--memory", action="store_true", help="require complete CUDA memory events")
    args = parser.parse_args()
    folder = args.path
    if folder.is_file():
        if not args.memory:
            parser.error("single-trace inspection requires --memory")
        with closing(sqlite3.connect(folder.resolve().as_uri() + "?mode=ro", uri=True)) as db:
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
