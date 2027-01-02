"""Repeat the local reframe360 shot regression on approved camera files."""

import argparse
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

from shot_cache import cache_options


FIXTURES = {
    "x4-2997-original": ("SISU360_ORIGINAL", None, "30000/1001"),
    "x4-2997-proxy": ("SISU360_ORIGINAL", "SISU360_PROXY", "30000/1001"),
    "x4-24-original": ("SISU360_ORIGINAL_24", None, "24"),
    "x4-24-proxy": ("SISU360_ORIGINAL_24", "SISU360_PROXY_24", "24"),
    "max-2997-original": ("SISU360_MAX", None, "30000/1001"),
}
PROJECTIONS = ("stereographic", "rectilinear")
HOLDS = ("world", "camera_heading")


def fixture_options(label):
    original, proxy, rate = FIXTURES[label]
    required = (original, proxy) if proxy else (original,)
    missing = [variable for variable in required if not Path(os.environ.get(variable, "")).is_file()]
    if missing:
        raise ValueError(f"{label} requires " + " and ".join(missing))

    env = dict(os.environ)
    options = ["--source-rate", rate]
    if original == "SISU360_MAX":
        options += ["--layout", "max_eac"]
    else:
        env["SISU360_ORIGINAL"] = env[original]
    if proxy:
        env["SISU360_PROXY"] = env[proxy]
        options += ["--proxy", "--window", "2", "6"]
    return env, options


def check_case(label, backend, projection, hold, diagnostic, env, options, cache=None, keep=False,
               prefetch=False):
    command = [sys.executable, "-B", str(Path(__file__).with_name("compare_shot.py")),
               "--diagnostic", diagnostic, "--backend", backend, "--projection", projection,
               "--stabilization", hold, "--color-grade", "rec709", "--frames", "8",
               "--width", "256", "--height", "144", "--start", "7.5", "--yaw", "168",
               "--end-yaw", "-179", "--pitch", "-5", "--end-pitch", "6", "--fov", "88",
               "--end-fov", "105", "--ease", "smooth", "--replay", *options]
    if cache is not None:
        command.extend(["--reference-cache", str(cache)])
        if keep:
            command.append("--keep-trace")
    if prefetch:
        command.append("--prefetch")
    result = dict(fixture=label, backend=backend, projection=projection, hold=hold)
    if prefetch:
        result["prefetch"] = True
    try:
        completed = subprocess.run(command, env=env, capture_output=True, timeout=900)
        report = json.loads(completed.stdout)
        result.update(
            frames=int(report["frames"]), samples=int(report["samples"]),
            differing_rgb48=int(report["differing_rgb48"]),
            differing_bgr8=int(report["differing_bgr8"]), replayed=int(report["replayed"]),
        )
        result["passed"] = completed.returncode == 0
        for field in ("reference", "trace_stored", "failed_checksum_frame"):
            if field in report:
                result[field] = report[field]
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        # A child error may include a private path. Keep the report to case labels and counts.
        result.update(passed=False, error="No completed comparison")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", required=True, help="local pinned reframe360 test executable")
    cache_options(parser)
    parser.add_argument("--prefetch", action="store_true", help="overlap one selected source decode")
    parser.add_argument("--fixture", choices=tuple(FIXTURES), action="append",
                        help="select one or more fixture groups (default: all)")
    parser.add_argument("--backend", choices=("cpu", "cuda"), action="append",
                        help="select one or both rendering backends (default: cpu)")
    args = parser.parse_args()
    if args.keep_trace and args.reference_cache is None:
        parser.error("--keep-trace requires --reference-cache")
    fixtures = dict.fromkeys(args.fixture or FIXTURES)
    backends = dict.fromkeys(args.backend or ["cpu"])
    try:
        inputs = {label: fixture_options(label) for label in fixtures}
    except ValueError as error:
        parser.error(str(error))

    passed = failed = 0
    for label, backend, projection, hold in product(fixtures, backends, PROJECTIONS, HOLDS):
        result = check_case(label, backend, projection, hold, args.diagnostic, *inputs[label],
                            args.reference_cache, args.keep_trace, args.prefetch)
        passed += result["passed"]
        failed += not result["passed"]
        print(json.dumps(result, allow_nan=False), flush=True)
    print(json.dumps(dict(cases_passed=passed, cases_failed=failed)), flush=True)
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
