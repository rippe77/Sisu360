"""Caller-managed host images, using only artificial files."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import sisu360 as s

from sphere import sphere


@pytest.fixture
def held(tmp_path):
    path = tmp_path / "sphere.y4m"
    sphere(path)
    with s.open(path, layout="equirect") as source:
        first = source.next()
        source.seek(.16)
    return first


@pytest.mark.parametrize("bits,dtype", [(8, np.uint8), (16, np.uint16)])
def test_render_into_held(held, bits, dtype):
    a = s.View(99, 55, bits=bits)
    b = s.View(99, 55, yaw=180, bits=bits)
    saved = held.render(a)
    out = np.empty((55, 99, 3), dtype=dtype)
    assert held.render_into(a, out) is None
    np.testing.assert_array_equal(out, saved)
    with pytest.raises(ValueError):
        held.render_into(s.View(99, 55, fov=180, bits=bits), out)
    held.render_into(b, out)
    np.testing.assert_array_equal(out, held.render(b))
    np.testing.assert_array_equal(held.render(a), saved)
    assert not np.shares_memory(out, saved)


def test_rejects_unsafe_targets(held):
    view = s.View(101, 57, bits=16)
    shape = 57, 101, 3
    readonly = np.zeros(shape, np.uint16)
    readonly.flags.writeable = False
    invalid = [readonly, np.zeros(shape, np.uint8), np.zeros(shape, np.int16),
               np.zeros(shape, ">u2"), np.zeros(shape, np.float16),
               np.zeros(shape, np.uint16, order="F"), np.zeros(shape, np.uint16).view(),
               np.zeros((57, 101), np.uint16), np.zeros((57, 101, 4), np.uint16),
               np.zeros((56, 101, 3), np.uint16), np.zeros((57, 102, 3), np.uint16)]
    for out in invalid:
        with pytest.raises(ValueError):
            held.render_into(view, out)
        assert not out.any()
    with pytest.raises(TypeError):
        held.render_into(view, [[1]])
    with pytest.raises(ValueError):
        held.render_into(s.View(-1, 0), readonly)


def test_concurrent_distinct_targets(held):
    jobs = [s.View(101, 57, yaw=i * 90) for i in range(4)]
    expected = held.render_views(jobs)

    def verify(i):
        out = np.empty((57, 101, 3), dtype=np.uint8)
        held.render_into(jobs[i % 4], out)
        np.testing.assert_array_equal(out, expected[i % 4])

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(verify, range(16)))
