"""Synthetic profiler checks without CUDA, Nsight or a physical GPU."""
from contextlib import closing
import sqlite3

import pytest

from check_transfers import check_trace


@pytest.mark.parametrize("mode,projection,sizes", [
    ("nvdec", 0, [512 * 256, 512 * 128]),
    ("host", 12, [320 * 180 * 3]),
    ("device", 12, []),
])
def test_transfer_counts(mode, projection, sizes):
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE StringIds(id, value);
            INSERT INTO StringIds VALUES(10, 'project_view'), (11, 'other');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(shortName);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(11);
            CREATE TABLE ENUM_CUDA_MEMCPY_OPER(id, name);
            INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES(1, 'CUDA_MEMCPY_KIND_DTOD'), (2, 'CUDA_MEMCPY_KIND_DTOH');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(copyKind, bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(1, 131072);
        """)
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?)", [(10,)] * projection)
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(2, ?)", [(n,) for n in sizes] * 12)
        assert check_trace(db, mode) == dict.fromkeys(sizes, 12)
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(2, 131072)")
        with pytest.raises(ValueError, match="device-to-host"):
            check_trace(db, mode)
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(10)")
        with pytest.raises(ValueError, match="projection"):
            check_trace(db, mode)
