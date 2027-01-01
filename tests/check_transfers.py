"""Check synthetic host transfers using three Nsight Systems SQLite exports."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    for mode in ("nvdec", "host", "device"):
        path = (folder / f"{mode}.sqlite").resolve(strict=True)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            counts = check_trace(db, mode)
            print(f"{mode} D2H bytes and counts {counts}")


if __name__ == "__main__":
    main()
