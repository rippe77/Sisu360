"""Rehearse local Sisu360 wheel installation and rollback offline in a disposable venv."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def version(wheel):
    match = re.fullmatch(r"sisu360-(\d+)\.(\d+)\.(\d+)-.+\.whl", wheel.name)
    if not match or not wheel.is_file():
        raise ValueError("Expected a local sisu360-X.Y.Z wheel")
    return tuple(map(int, match.groups()))


def check_pair(previous, candidate, install):
    before, after = version(previous), version(candidate)
    if after < before or previous.read_bytes() == candidate.read_bytes():
        raise ValueError("Supply distinct wheels in increasing version order or two rebuilds")
    install("baseline", previous)
    try:
        install("replacement" if before == after else "upgrade", candidate)
    finally:
        # A broken candidate must still exercise recovery and fail the run.
        install("rollback", previous)


def probe(wheel=None):
    """Run in a new interpreter for every step so Windows can unload the extension."""
    for package in ("sisucutai", "reframe360", "cv2"):
        if importlib.util.find_spec(package) is not None:
            raise RuntimeError(f"Unexpected optional package {package}")
    if wheel is None:
        if importlib.util.find_spec("sisu360") or list(importlib.metadata.distributions(name="sisu360")):
            raise RuntimeError("Unexpected Sisu360 files or metadata in clean environment")
        return

    import sisu360
    from sisu360 import _sisu360

    expected = Path(wheel).name.split("-")[1]
    if not (expected == importlib.metadata.version("sisu360") == sisu360.__version__ ==
            _sisu360.__version__):
        raise RuntimeError("Wheel, distribution and runtime versions disagree")
    with ZipFile(wheel) as archive:
        for module in (sisu360, _sisu360):
            path = Path(module.__file__).resolve()
            if not path.is_relative_to(Path(sys.prefix).resolve()):
                raise RuntimeError("Loaded Sisu360 outside the test environment")
            if path.read_bytes() != archive.read("sisu360/" + path.name):
                raise RuntimeError("Loaded Sisu360 files differ from the selected wheel")


def rehearse(work, numpy, candidate, previous):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("PIP_", "PYTHON", "SISU360_", "SISUCUTAI", "REFRAME360"))}
    env["PIP_CONFIG_FILE"] = os.devnull
    root = work / "venv"
    subprocess.run([sys.executable, "-I", "-m", "venv", root], cwd=work, env=env, check=True)
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env["PATH"] = str(python.parent)
    script = Path(__file__).resolve()

    def run(*args):
        subprocess.run([python, "-I", *args], cwd=work, env=env, check=True)

    def pip(*args):
        run("-m", "pip", "--isolated", "--require-virtualenv", "--disable-pip-version-check",
            "--no-cache-dir", "--no-input", "--quiet", *args)

    def install(step, wheel):
        print(step, wheel.name, "SHA256", hashlib.sha256(wheel.read_bytes()).hexdigest(), flush=True)
        flag = "--upgrade" if step == "upgrade" else "--force-reinstall"
        pip("install", "--no-index", "--no-deps", flag, wheel)
        pip("check")
        run(script, "--probe", wheel)
        run(script.with_name("sphere.py"))
        print(step, "verified", flush=True)

    def uninstall():
        pip("uninstall", "-y", "sisu360")
        run(script, "--probe")
        pip("check")
        print("uninstall verified", flush=True)

    pip("install", "--no-index", "--no-deps", numpy)
    run(script, "--probe")
    if previous:
        check_pair(previous, candidate, install)
        uninstall()
    else:
        print("No prior wheel supplied. Upgrade and rollback untested.")
    install("clean installation", candidate)
    uninstall()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--previous", type=Path, help="Local baseline Sisu360 wheel")
    parser.add_argument("--numpy", type=Path, required=True, help="Compatible local NumPy wheel")
    args = parser.parse_args()
    numpy = args.numpy.resolve()
    if not numpy.is_file() or not numpy.name.startswith("numpy-") or numpy.suffix != ".whl":
        parser.error("--numpy requires a local NumPy wheel")
    candidate = args.candidate.resolve()
    version(candidate)
    with TemporaryDirectory() as root:
        rehearse(Path(root), numpy, candidate, args.previous.resolve() if args.previous else None)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--probe"]:
        probe(*sys.argv[2:])
    else:
        main()
