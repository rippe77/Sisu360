"""Optional aggregate load samples for the development benchmarks."""
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from threading import Event, Lock, Thread
from time import perf_counter, process_time


@dataclass(frozen=True)
class Sample:
    wall: float
    process: float
    busy: float
    total: float
    available: int
    read: int | None
    write: int | None
    gpu: int | None
    decoder: tuple[int, int] | None = None
    encoder: tuple[int, int] | None = None
    sm_mhz: int | None = None
    video_mhz: int | None = None


def cpu_seconds(times):
    # Windows system time already includes interrupts and DPCs. Linux user
    # and nice include guest time. Count each of these just once.
    busy = times.user + times.system + sum(getattr(times, name, 0)
                                          for name in ("nice", "irq", "softirq"))
    total = busy + times.idle + getattr(times, "iowait", 0) + getattr(times, "steal", 0)
    return busy, total


def cpu_load(a, b):
    busy, total = b.busy - a.busy, b.total - a.total
    if b.wall - a.wall < 0.25 or total <= 0 or not 0 <= busy <= total:
        return None, None
    outside = max(0, busy - (b.process - a.process))
    return 100 * busy / total, 100 * outside / total


def summarize(samples):
    first, last = samples[0], samples[-1]
    system, outside = cpu_load(first, last)
    intervals = (cpu_load(a, b)[1] for a, b in zip(samples, samples[1:]))

    def delta(start, end):
        if start is not None and end is not None and end >= start:
            return end - start
        return None

    def video_engine(values):
        # The endpoints can contain activity from a previous job. Report
        # only observations inside this interval, never infer missing zeros.
        available = [reading for reading in values if reading is not None]
        if not available:
            return None
        utilization, periods = zip(*available)
        return dict(samples=len(available), mean_pct=sum(utilization) / len(available),
                    peak_pct=max(utilization), period_us_min=min(periods), period_us_max=max(periods))

    def clock(values):
        available = [value for value in values if value is not None]
        if not available:
            return None
        return dict(samples=len(available), mean_mhz=sum(available) / len(available),
                    min_mhz=min(available), max_mhz=max(available))

    return dict(samples=len(samples), elapsed_s=last.wall - first.wall,
                process_cpu_s=last.process - first.process, system_cpu_pct=system,
                outside_process_cpu_pct=outside,
                outside_process_peak_pct=max((x for x in intervals if x is not None), default=None),
                min_available_bytes=min(x.available for x in samples),
                disk_read_bytes=delta(first.read, last.read),
                disk_write_bytes=delta(first.write, last.write),
                gpu0_peak_pct=max((x.gpu for x in samples if x.gpu is not None), default=None),
                gpu0_decoder=video_engine(x.decoder for x in samples[1:-1]),
                gpu0_encoder=video_engine(x.encoder for x in samples[1:-1]),
                gpu0_sm_clock=clock(x.sm_mhz for x in samples[1:-1]),
                gpu0_video_clock=clock(x.video_mhz for x in samples[1:-1]))


@contextmanager
def gpu_reader():
    try:
        import pynvml as nv
    except (ImportError, OSError):
        yield None
        return
    try:
        nv.nvmlInit()
    except nv.NVMLError:
        yield None
        return
    try:
        def read():
            try:
                device = nv.nvmlDeviceGetHandleByIndex(0)
            except nv.NVMLError:
                return None

            def engine(function):
                try:
                    value, period = getattr(nv, function)(device)
                    if 0 <= value <= 100 and period > 0:
                        return value, period
                except (AttributeError, nv.NVMLError):
                    pass
                return None

            def clock(domain):
                with suppress(AttributeError, nv.NVMLError):
                    value = nv.nvmlDeviceGetClockInfo(device, getattr(nv, domain))
                    if value > 0:
                        return value
                return None

            gpu = None
            with suppress(nv.NVMLError):
                gpu = nv.nvmlDeviceGetUtilizationRates(device).gpu
            return (gpu, engine("nvmlDeviceGetDecoderUtilization"), engine("nvmlDeviceGetEncoderUtilization"),
                    clock("NVML_CLOCK_SM"), clock("NVML_CLOCK_VIDEO"))

        yield read
    finally:
        with suppress(nv.NVMLError):
            nv.nvmlShutdown()


def measure(action, *args, track_passes=False):
    """Sample the whole diagnostic. Process CPU time covers the parent only."""
    try:
        import psutil
    except ImportError:
        raise RuntimeError("--host-load requires psutil") from None

    with gpu_reader() as gpu:
        def snapshot():
            try:
                disk = psutil.disk_io_counters(nowrap=False)
            except (OSError, RuntimeError, psutil.Error):
                disk = None
            usage = gpu() if gpu else None
            return Sample(perf_counter(), process_time(), *cpu_seconds(psutil.cpu_times()),
                          psutil.virtual_memory().available,
                          disk.read_bytes if disk else None, disk.write_bytes if disk else None,
                          *(usage or (None, None, None)))

        stop = Event()
        lock = Lock()
        samples = [snapshot()]
        boundaries = []

        def record():
            # Keep pass boundaries and periodic samples in one time order.
            with lock:
                samples.append(snapshot())
                return len(samples) - 1

        def mark(name=None):
            boundaries.append((name, record()))

        def poll():
            while not stop.wait(1):
                # A transient OS counter failure must not print a thread
                # traceback with local paths or interrupt a running encoder.
                with suppress(OSError, RuntimeError, psutil.Error):
                    record()

        worker = Thread(target=poll)
        worker.start()
        try:
            result = action(*args, mark=mark) if track_passes else action(*args)
        finally:
            stop.set()
            worker.join()
        samples.append(snapshot())
    result["host_load"] = summarize(samples)
    if boundaries:
        passes = {}
        for (name, start), (_, end) in zip(boundaries, boundaries[1:]):
            if name is not None:
                passes[name] = summarize(samples[start:end + 1])
        result["host_load"]["passes"] = passes
    return result
