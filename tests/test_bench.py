"""Exercise the installed package through the standalone benchmark CLI."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

from sphere import sphere

BENCH = Path(__file__).resolve().parents[1] / "examples" / "bench.py"


@pytest.fixture
def command(tmp_path):
    clip = tmp_path / "private-name.y4m"
    sphere(clip)
    return [sys.executable, str(BENCH), str(clip), "--layout", "equirect", "--width", "96"]


def stats(command, *args):
    raw = subprocess.check_output([*command, *args, "--json"], text=True)
    assert "private-name" not in raw
    result = json.loads(raw)
    assert result["p95_ms"] >= result["p50_ms"] > 0
    assert result["fps"] == pytest.approx(1000 / result["mean_ms"])
    assert result["render_decodes"] == 0
    return result


def test_stages_and_warmup(command):
    result = stats(command, "--frames", "3", "--warmup", "2", "--views", "2")
    assert result["complete"] and result["frames"] == 3
    assert result["decoded"] == 5 and result["warmup_decoded"] == 2
    assert result["backend"] == "cpu" and result["layout"] == "equirect"
    assert result["decoded_frame_downloads"] == result["expected_host_output_downloads"] == 0
    assert result["pattern"] == "fixed" and result["views"] == 2
    assert result["open_ms"] > 0 and result["seek0_ms"] > 0
    assert result["peak_rss_bytes"] > 0
    assert result["seeks"] is None
    for stage in ("decode", "render"):
        assert result[stage]["p95_ms"] >= result[stage]["p50_ms"] > 0
    assert result["mean_ms"] == pytest.approx(
        result["decode"]["mean_ms"] + result["render"]["mean_ms"]
    )


def test_moving_and_cold_seeks(command):
    result = stats(command, "--frames", "5", "--warmup", "0", "--pattern", "moving",
                   "--seek-seed", "0", "--seeks", "4", "--views", "2")
    assert result["frames"] == result["decoded"] == 5
    assert result["pattern"] == "moving" and result["warmup_decoded"] == 0
    seeks = result["seeks"]
    assert seeks["seed"] == 0 and seeks["count"] == 4
    assert seeks["decoded"] >= 4 and seeks["render_decodes"] == 0
    for stage in ("open", "seek", "render", "total"):
        assert seeks[stage]["p95_ms"] >= seeks[stage]["p50_ms"] > 0


def test_analysis_and_partial_sample(command):
    result = stats(command, "--analysis", "--frames", "10")
    assert result["views"] == 4 and result["frames"] == 4
    assert result["decoded"] == 5 and result["warmup_decoded"] == 1
    assert result["yaw"] == [0, 90, 180, -90]
    assert result["pitch"] == -5 and result["fov"] == 110
    assert not result["complete"] and result["requested_frames"] == 10
    assert result["output_bytes_per_frame"] == 4 * 96 * 54 * 3


def test_legacy_text_output(command):
    output = subprocess.check_output([*command, "--frames", "2"], text=True)
    assert "frames 2 views 1 width 96 decoded 3 fps" in output
    assert "p50/p95" in output


@pytest.mark.parametrize("hold", ["world", "camera_heading", "fpv"])
def test_requested_hold_reaches_every_view(monkeypatch, hold):
    monkeypatch.setattr("sisu360.View", lambda *args, **kwargs: kwargs)
    args = SimpleNamespace(pattern="moving", width=96, height=54, yaw=[0, 90], pitch=0,
                           fov=90, bits=8, projection="rectilinear", stabilization=hold)
    views = runpy.run_path(str(BENCH))["views_at"](args, 3)
    assert [v.get("stabilization") for v in views] == [hold, hold]


def test_rejects_repeated_decoding():
    sample = runpy.run_path(str(BENCH))["sample"]

    def render(views):
        source.decoded += 1
        return views

    source = SimpleNamespace(decoded=1, next=lambda: SimpleNamespace(render_views=render))
    with pytest.raises(RuntimeError, match="another decode"):
        sample(source, [0, 90])


@pytest.mark.parametrize("option", [("--warmup", "5"), ("--frames", "0"), ("--views", "0")])
def test_empty_measurement_rejected(command, option):
    run = subprocess.run([*command, *option, "--json"], capture_output=True, text=True)
    assert run.returncode != 0 and not run.stdout
    assert "error:" in run.stderr and "Traceback" not in run.stderr
