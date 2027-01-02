"""Host telemetry is optional and contains only aggregate counters."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from test_bench import command, stats
from test_video_bench import diagnostic, encoder


@pytest.fixture
def host(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import host_load
    return host_load


def test_separate_parent_from_machine(host):
    # Four logical CPUs for two seconds. One CPU used by this process,
    # one by other work.
    before = host.Sample(10, 4, 20, 40, 1000, 100, 200, 30)
    after = host.Sample(12, 6, 24, 48, 800, 140, 400, 60)
    middle = host.Sample(11, 5, 23, 44, 500, 140, 320, 95)
    load = host.summarize([before, middle, after])
    assert load["elapsed_s"] == 2 and load["process_cpu_s"] == 2
    assert load["system_cpu_pct"] == 50 and load["outside_process_cpu_pct"] == 25
    assert load["outside_process_peak_pct"] == 50
    assert load["min_available_bytes"] == 500
    assert load["disk_read_bytes"] == 40 and load["disk_write_bytes"] == 200
    assert load["gpu0_peak_pct"] == 95
    assert host.cpu_load(before, host.Sample(10.03, 4, 21, 41, 500, 120, 300, 30)) == (None, None)


def test_missing_counters_and_resets(host):
    before = host.Sample(10, 4, 20, 40, 1000, 100, None, None)
    after = host.Sample(11, 5, 1, 2, 700, 10, None, None)
    result = host.summarize([before, after])
    for key in ("system_cpu_pct", "outside_process_cpu_pct", "disk_read_bytes",
                "disk_write_bytes", "gpu0_peak_pct"):
        assert result[key] is None
    json.dumps(result, allow_nan=False)


def test_cpu_fields(host):
    times = SimpleNamespace(user=2, system=3, idle=5, interrupt=1, dpc=1)
    assert host.cpu_seconds(times) == (5, 10)
    times = SimpleNamespace(user=2, system=3, idle=5, nice=1, irq=1, softirq=1,
                            guest=1, iowait=2, steal=1)
    assert host.cpu_seconds(times) == (8, 16)


def test_unavailable_optional_library(host, monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)
    with pytest.raises(RuntimeError, match="psutil"):
        host.measure(lambda: {})


def test_missing_gpu_and_cleanup_on_failure(host, monkeypatch):
    class Unavailable(Exception):
        pass

    def missing(index):
        raise Unavailable()

    events = []
    api = SimpleNamespace(nvmlInit=lambda: events.append("init"),
                          nvmlShutdown=lambda: events.append("done"),
                          nvmlDeviceGetHandleByIndex=missing, NVMLError=Unavailable)
    monkeypatch.setitem(sys.modules, "pynvml", api)
    with pytest.raises(ValueError, match="action"):
        with host.gpu_reader() as read:
            assert read() is None
            raise ValueError("action")
    assert events == ["init", "done"]


def test_video_counters_exclude_boundaries_and_keep_observed_zero(host):
    def point(t, decoder=None, encoder=None):
        return host.Sample(t, 0, t, t, 1000, 0, 0, 50, decoder, encoder)

    before, after = point(0, (99, 1)), point(4, encoder=(99, 1))
    short = host.summarize([before, after])
    assert short["gpu0_decoder"] is short["gpu0_encoder"] is None
    results = host.summarize([before, point(1, (0, 100)), point(2, (20, 200), (0, 300)),
                              point(3), after])
    assert results["gpu0_decoder"] == dict(samples=2, mean_pct=10, peak_pct=20,
                                           period_us_min=100, period_us_max=200)
    assert results["gpu0_encoder"] == dict(samples=1, mean_pct=0, peak_pct=0,
                                           period_us_min=300, period_us_max=300)


def test_gpu_counters_can_be_missing_independently(host, monkeypatch):
    class Missing(Exception):
        pass

    def missing(device):
        raise Missing()

    api = SimpleNamespace(nvmlInit=lambda: None, nvmlShutdown=lambda: None, NVMLError=Missing,
                          nvmlDeviceGetHandleByIndex=lambda index: index,
                          nvmlDeviceGetUtilizationRates=missing,
                          nvmlDeviceGetEncoderUtilization=lambda _: [55, 500000])
    monkeypatch.setitem(sys.modules, "pynvml", api)
    with host.gpu_reader() as read:
        assert read() == (None, None, (55, 500000), None, None)
        api.nvmlDeviceGetDecoderUtilization = missing
        api.nvmlDeviceGetEncoderUtilization = lambda _: [101, 500000]
        api.nvmlDeviceGetUtilizationRates = lambda _: SimpleNamespace(gpu=9)
        api.NVML_CLOCK_SM = 1
        api.NVML_CLOCK_VIDEO = 3
        api.nvmlDeviceGetClockInfo = lambda device, domain: 1800 if domain == 1 else 0
        assert read() == (9, None, None, 1800, None)
        api.nvmlDeviceGetClockInfo = lambda device, domain: missing(device) if domain == 1 else 1610
        assert read() == (9, None, None, None, 1610)


def test_gpu_clock_samples_use_only_available_interior_readings(host):
    def point(t, sm=None, video=None):
        return host.Sample(t, 0, t, t, 1000, 0, 0, 50, sm_mhz=sm, video_mhz=video)

    before, after = point(0, 100, 100), point(4, 200, 200)
    assert host.summarize([before, after])["gpu0_sm_clock"] is None
    data = host.summarize([before, point(1, 1500, 1300), point(2, 1700), point(3), after])
    assert data["gpu0_sm_clock"] == dict(samples=2, mean_mhz=1600, min_mhz=1500, max_mhz=1700)
    assert data["gpu0_video_clock"] == dict(samples=1, mean_mhz=1300, min_mhz=1300, max_mhz=1300)


def test_load_is_optional(command):
    assert "host_load" not in stats(command, "--frames", "2")
    pytest.importorskip("psutil")
    result = stats(command, "--frames", "2", "--host-load")
    assert result["frames"] == 2 and result["render_decodes"] == 0
    check_report(result["host_load"])


@pytest.mark.parametrize("warmup", [0, 1])
def test_load_per_pass(command, warmup):
    pytest.importorskip("psutil")
    result = stats(command, "--host-load", "--warmup", str(warmup), "--frames", "2",
                   "--compare-stride", "2", "--seek-seed", "43", "--seeks", "3", "--compare-seeks")
    load = result["host_load"]
    passes = load["passes"]
    assert set(passes) == {"sequential", "ordered_seeks", "cold_seeks", "retained_seeks"}
    assert sum(item["elapsed_s"] for item in passes.values()) <= load["elapsed_s"]
    assert sum(item["samples"] for item in passes.values()) + 2 <= load["samples"]
    for item in passes.values():
        check_report(item)
        assert item["min_available_bytes"] >= load["min_available_bytes"]
        if item["gpu0_peak_pct"] is not None:
            assert item["gpu0_peak_pct"] <= load["gpu0_peak_pct"]
    assert result["ordered_seeks"]["matched"] == 2 and result["seeks"]["retained"]["matched"] == 3


def test_retained_load(command):
    pytest.importorskip("psutil")
    result = stats(command, "--host-load", "--retain-first", "--frames", "7")
    assert set(result["host_load"]["passes"]) == {"retained_frame"}
    check_report(result["host_load"]["passes"]["retained_frame"])
    assert result["decoded"] == 1


def check_report(load):
    assert load["elapsed_s"] > 0 and load["samples"] >= 2
    assert load["process_cpu_s"] >= 0 and load["min_available_bytes"] >= 0
    for key in ("system_cpu_pct", "outside_process_cpu_pct", "gpu0_peak_pct"):
        assert load[key] is None or 0 <= load[key] <= 100


def test_video_host_load(tmp_path):
    pytest.importorskip("psutil")
    result = diagnostic(tmp_path, "--encoder", encoder(), "--host-load")
    assert result.returncode == 0, result.stderr
    check_report(json.loads(result.stdout)["host_load"])
