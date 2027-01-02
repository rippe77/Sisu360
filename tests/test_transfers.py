"""Synthetic profiler checks without CUDA, Nsight or a physical GPU."""
from contextlib import closing
import sqlite3
import sys

import pytest

from check_transfers import (check_export_trace, check_trace, covered_ns, export_timing, main,
                             peak_device_bytes)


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


def memory_trace(db):
    db.executescript("""
        CREATE TABLE ENUM_CUDA_MEM_KIND(id, name);
        INSERT INTO ENUM_CUDA_MEM_KIND VALUES(7, 'CUDA_MEMOPR_MEMORY_KIND_DEVICE'),
            (8, 'CUDA_MEMOPR_MEMORY_KIND_ARRAY'), (9, 'CUDA_MEMOPR_MEMORY_KIND_PINNED');
        CREATE TABLE ENUM_CUDA_DEV_MEM_EVENT_OPER(id, name);
        INSERT INTO ENUM_CUDA_DEV_MEM_EVENT_OPER VALUES(1, 'CUDA_DEV_MEM_EVENT_OPR_ALLOCATION'),
            (2, 'CUDA_DEV_MEM_EVENT_OPR_DEALLOCATION');
        CREATE TABLE CUDA_GPU_MEMORY_USAGE_EVENTS(
            start, globalPid, deviceId, contextId, address, bytes, memKind, memoryOperationType
        );
        INSERT INTO CUDA_GPU_MEMORY_USAGE_EVENTS VALUES
            (1, 21, 0, 3, 5, 8000, 9, 1),
            (2, 21, 0, 3, 5, 80, 7, 1),
            (4, 21, 0, 3, 5, 80, 7, 2),
            (3, 21, 0, 3, 5, 40, 8, 1),
            (5, 21, 0, 3, 5, 40, 8, 2),
            (6, 21, 0, 3, 5, 100, 7, 1),
            (7, 21, 0, 3, 5, 100, 7, 2);
    """)


def test_device_peak_tracks_overlaps_and_reuse():
    with closing(sqlite3.connect(":memory:")) as db:
        memory_trace(db)
        assert peak_device_bytes(db) == 120


def test_peak_from_one_private_trace(tmp_path, monkeypatch, capsys):
    path = tmp_path / "private trace.sqlite"
    with closing(sqlite3.connect(path)) as db:
        memory_trace(db)
    monkeypatch.setattr(sys, "argv", ["check_transfers", "--memory", str(path)])
    main()
    assert capsys.readouterr().out.strip() == "peak live device and array bytes 120"


@pytest.mark.parametrize("change", [
    "DELETE FROM CUDA_GPU_MEMORY_USAGE_EVENTS",
    "DELETE FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE start = 2",
    "DELETE FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE start = 7",
    "UPDATE CUDA_GPU_MEMORY_USAGE_EVENTS SET bytes = 7 WHERE start = 4",
    "UPDATE CUDA_GPU_MEMORY_USAGE_EVENTS SET deviceId = 1 WHERE start = 4",
    "UPDATE CUDA_GPU_MEMORY_USAGE_EVENTS SET memoryOperationType = 3 WHERE start = 6",
    "UPDATE CUDA_GPU_MEMORY_USAGE_EVENTS SET memKind = 7 WHERE start IN (3, 5)",
    "DELETE FROM ENUM_CUDA_MEM_KIND WHERE id = 8",
])
def test_bad_memory_trace(change):
    with closing(sqlite3.connect(":memory:")) as db:
        memory_trace(db)
        db.execute(change)
        with pytest.raises(ValueError):
            peak_device_bytes(db)

@pytest.mark.parametrize("route,uploads", [("device", 1), ("roundtrip", 2), ("prefetch", 1)])
def test_moving_x4_export_rejects_unexpected_transfers(route, uploads):
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE ENUM_CUDA_MEMCPY_OPER(id, name);
            INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES(1, 'CUDA_MEMCPY_KIND_DTOD'),
                (2, 'CUDA_MEMCPY_KIND_DTOH'), (3, 'CUDA_MEMCPY_KIND_HTOD');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(copyKind, bytes, start, end);
        """)
        transfers = [(1, 14745600), (2, 408960), (2, 4), (3, 3840)]
        if route == "roundtrip":
            transfers.extend([(2, 24883200), (3, 24883200)])
        insert = "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(?, ?, 0, 100000)"
        db.executemany(insert, transfers * 2 + [(3, 272640)] * uploads)
        report = check_export_trace(db, route, 2, uploads)
        assert report["DTOH_408960"] == {"count": 2, "ms": .2}
        with pytest.raises(ValueError, match="expected .* copies"):
            check_export_trace(db, route, 2, 3 - uploads)
        db.execute(insert, (2, 14745600))
        with pytest.raises(ValueError, match="unexpected host transfer"):
            check_export_trace(db, route, 2, uploads)
        db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2 AND bytes=14745600")
        db.executemany(insert, [(3, 4096)] * 33)
        with pytest.raises(ValueError, match="aggregate"):
            check_export_trace(db, route, 2, uploads)


def test_time_union_counts_overlaps_once():
    assert covered_ns([]) == 0
    assert covered_ns([(8, 10), (3, 5), (1, 4), (5, 5), (2, 4), (9, 12)]) == 8
    with pytest.raises(ValueError, match="interval"):
        covered_ns([(1, 0)])


def test_api_overlap_and_ambiguous_copy_correlation():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE StringIds(id, value);
            INSERT INTO StringIds VALUES(1, 'sample_exposure'), (2, 'project_corners'),
                (3, 'gather_overlap'), (4, 'cuvidMapVideoFrame64'), (5, 'nvEncEncodePicture'),
                (6, 'nvEncLockBitstream'), (7, 'cudaMemcpyAsync_v3020');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(shortName, start, end);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (2, 1000000, 3000000), (1, 3000000, 7000000), (3, 0, 400000);
            CREATE TABLE NVVIDEO_DECODER_API(nameId, start, end);
            INSERT INTO NVVIDEO_DECODER_API VALUES (4, 0, 2000000), (4, 4000000, 6200000);
            CREATE TABLE NVVIDEO_ENCODER_API(nameId, start, end);
            INSERT INTO NVVIDEO_ENCODER_API VALUES (5, 9000000, 10000000), (6, 10000000, 11000000);
            CREATE TABLE ENUM_CUDA_MEMCPY_OPER(id, name);
            INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES(2, 'CUDA_MEMCPY_KIND_DTOH'),
                (3, 'CUDA_MEMCPY_KIND_DTOD');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(copyKind, bytes, correlationId, start, end);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (2, 4, 4, 0, 1), (2, 408960, 8, 0, 1);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(correlationId, start, end, nameId);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                (4, 2000000, 8000000, 7), (8, 0, 500000, 7);
        """)
        report = export_timing(db, 1)
        assert report["status_api"] == {"count": 1, "ms": 6}
        assert report["gather_api"]["ms"] == .5
        assert report["status_api_during_kernels_ms"] == 5
        assert report["decoder_map_during_kernels_ms"] == 3.2
        assert report["decoder_plane_copies"] == {"count": 0, "ms": 0}
        db.executescript("""
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                (3, 14745600, 9, 0, 2000000), (3, 7372800, 10, 1000000, 3000000),
                (3, 14745600, 11, 4000000, 6000000), (3, 7372800, 12, 6000000, 8000000),
                (3, 16, 13, 0, 10000);
        """)
        report = export_timing(db, 1)
        assert report["decoder_plane_copies"] == {"count": 4, "ms": 7}
        assert report["other_device_copies"] == {"count": 1, "ms": .01}
        assert report["decoder_copies_during_kernels_ms"] == 5
        db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE correlationId=12")
        with pytest.raises(ValueError, match="plane copies"):
            export_timing(db, 1)
        db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=3")
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (4, 1, 2, 7)")
        with pytest.raises(ValueError, match="ambiguous"):
            export_timing(db, 1)
