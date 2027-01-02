"""Color-table checks use synthetic data only. Keep camera LUTs out of the tree."""

import os
from pathlib import Path
import shutil

import numpy as np
import pytest


@pytest.fixture
def lut(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import compare_ilog_lut

    return compare_ilog_lut


def identity():
    return np.array([[r, g, b] for b in range(2) for g in range(2) for r in range(2)], np.float32)


def test_cube_order_interpolation_and_clipped_coordinates(lut, tmp_path):
    path = tmp_path / "identity.cube"
    header = '# comment\nTITLE "test"\nLUT_3D_SIZE 2\n'
    np.savetxt(path, identity(), header=header, comments="")
    cube = lut.read_cube(path, side=2)
    assert np.array_equal(lut.lookup(cube, identity()), identity())
    rgb = np.array([[-.5, .25, 1.5], [1, .5, .25], [.875, 0, .125]], np.float32)
    assert np.array_equal(lut.lookup(cube, rgb), np.clip(rgb, 0, 1))
    # One nonzero corner reveals nearest-neighbour and tetrahedral interpolation.
    cube[:] = 0
    cube[1, 1, 1, 0] = 1
    assert np.array_equal(lut.lookup(cube, rgb[:1] * 0 + .5), [[.125, 0, 0]])


@pytest.mark.parametrize("bad", [
    "LUT_3D_SIZE 3\n", "LUT_3D_SIZE 2\nLUT_3D_SIZE 2\n",
    "LUT_1D_SIZE 2\n", "DOMAIN_MAX 2 2 2\nLUT_3D_SIZE 2\n",
    "LUT_3D_SIZE 2\n1 1 1\n", "LUT_3D_SIZE 2\nnan 0 0\n", "",
])
def test_bad_cube(lut, tmp_path, bad):
    path = tmp_path / "bad.cube"
    rows = 7 if "nan" in bad else 8
    path.write_text(bad + "0 0 0\n" * rows, encoding="ascii")
    with pytest.raises(lut.Mismatch):
        lut.read_cube(path, side=2)


def test_reference_matrix_and_errors(lut):
    codes = np.array([[64, 512, 512], [940, 512, 512], [502, 512, 624]], dtype="<u2") * 64
    result = lut.decoded_rgb(codes)
    assert result.dtype == np.float32
    assert np.array_equal(result[:2], [[0] * 3, [1] * 3])
    assert np.allclose(result[2], [.5 + 1.5748 / 8, .5 - .468124 / 8, .5])
    result[0, 0] = 1
    stats = lut.errors(result[:2], np.array([[0.] * 3, [1.] * 3]))
    assert stats["sites"] == 2 and stats["mean"] == pytest.approx(42.5)
    assert stats["peak"] == stats["p95"] == stats["p99"] == 255
    assert stats["channels_over_32"] == 1
    with pytest.raises(lut.Mismatch):
        lut.decoded_rgb(codes + 1)


def test_control_is_replayed_bit_for_bit_before_comparing_another_lut(lut, tmp_path):
    pixel = np.array([[502, 512, 512]], "<u2") * 64
    pixel.tofile(tmp_path / "samples.p010")
    grade = np.array([[.5, .5, .5]], "<f4")
    grade.tofile(tmp_path / "graded.f32")
    table = identity().reshape(2, 2, 2, 3)
    predicted, actual = lut.replay(tmp_path, table, table)
    assert np.array_equal(predicted, grade) and np.array_equal(actual, grade)
    grade.view("<u4")[0, 1] ^= 1
    grade.tofile(tmp_path / "graded.f32")
    with pytest.raises(lut.Mismatch, match="fork"):
        lut.replay(tmp_path, table, table)
    (tmp_path / "graded.f32").write_bytes(b"\x00")
    with pytest.raises(lut.Mismatch, match="size"):
        lut.replay(tmp_path, table, table)

def test_ffmpeg_cross_check_uses_float_rgb_and_detects_a_changed_table(lut, tmp_path):
    if not shutil.which(os.environ.get("FFMPEG", "ffmpeg")):
        pytest.skip("optional FFmpeg cross-check")
    path = tmp_path / "synthetic, cube.cube"
    rows = identity()
    rows[7] = [.125, .375, .75]
    np.savetxt(path, rows, header="LUT_3D_SIZE 2", comments="")
    cube = lut.read_cube(path, side=2)
    result = lut.ffmpeg_check(path, cube)
    assert result["sites"] == 16 and result["peak_normalized"] <= 1e-6
    cube[1, 1, 1] = 0
    with pytest.raises(lut.Mismatch, match="disagree"):
        lut.ffmpeg_check(path, cube)
