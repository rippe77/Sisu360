"""Concurrent use of the installed Python binding with offline synthetic media."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import subprocess
import sys
from threading import Barrier, Event, Lock, Thread
from time import monotonic

import numpy as np
import sisu360 as s

from sphere import sphere


def check_gil(operation):
    # Suppress periodic Python thread switches. The observer can only make
    # progress when the native call releases the GIL, even on a single core.
    gate = Lock()
    gate.acquire()
    ready = Event()
    observed = Event()

    def observe():
        ready.set()
        with gate:
            observed.set()

    worker = Thread(target=observe)
    worker.start()
    ready.wait()
    previous = sys.getswitchinterval()
    try:
        sys.setswitchinterval(60)
        gate.release()
        # A fixed number of next() calls can finish at EOF before a single
        # CPU gives the observer even one timeslice.
        deadline = monotonic() + 3
        while monotonic() < deadline:
            operation()
            if observed.is_set():
                return
        raise AssertionError(f"observer blocked during {operation}")
    finally:
        sys.setswitchinterval(previous)
        worker.join()


def together(pool, *operations):
    start = Barrier(len(operations))

    def run(operation):
        start.wait()
        return operation()

    return list(pool.map(run, operations))


def check_close(pool, path):
    with s.open(path, layout="equirect") as source:
        frame = source.next()
        info = source.info
        view = s.View(19, 11)
        before = frame.render(view)

        def race(operation):
            try:
                operation()
            except ValueError as exc:
                assert str(exc) == "closed source"

        operations = (source.next, partial(source.seek, 0), partial(source.seek_pts, 3),
                      lambda: source.info, lambda: source.decoded, lambda: source.downloads)
        together(pool, source.close, source.close, *(partial(race, op) for op in operations))
        for operation in operations:
            try:
                operation()
            except ValueError as exc:
                assert str(exc) == "closed source"
            else:
                raise AssertionError("closed source accepted an operation")
    assert info.width == 360
    np.testing.assert_array_equal(frame.render(view), before)


def exercise(path):
    with s.open(path, layout="equirect") as source:
        check_gil(source.next)
        check_gil(partial(source.seek, 0))
        check_gil(partial(source.seek_pts, 0))
    with ThreadPoolExecutor(max_workers=8) as pool:
        with s.open(path, layout="equirect") as source:
            frames = together(pool, *([source.next] * 8))
            assert sorted(f.pts for f in frames if f is not None) == list(range(5))
            assert source.decoded == 5
            seeks = [partial(source.seek_pts, 3), partial(source.seek, 0.04)] * 4
            assert [f.pts for f in together(pool, *seeks)] == [3, 1] * 4
        for _ in range(10):
            check_close(pool, path)


def test_source_threads(tmp_path):
    # Bound a native deadlock or crash to a single test process.
    path = tmp_path / "synthetic.y4m"
    sphere(path)
    subprocess.run([sys.executable, __file__, str(path)], check=True, timeout=60)


if __name__ == "__main__":
    exercise(Path(sys.argv[1]))
