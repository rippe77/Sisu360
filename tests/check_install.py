"""Exercise a Release installation from a separate CMake project."""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def check_consumer(build, work, *, required, disabled):
    examples = Path(__file__).resolve().parents[1] / "examples"
    package = build / "prefix/lib/cmake/Sisu360"
    command = [
        "cmake", "-S", examples, "-B", work, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DSisu360_DIR={package}",
        f"-DSISU360_REQUIRE_OPENCV={'ON' if required else 'OFF'}",
    ]
    if disabled:
        command.append("-DCMAKE_DISABLE_FIND_PACKAGE_OpenCV=ON")
    if required and disabled:
        probe = subprocess.run(command, capture_output=True, text=True)
        if probe.returncode == 0 or "CMAKE_DISABLE_FIND_PACKAGE_OpenCV" not in probe.stderr:
            raise RuntimeError(f"Expected disabled OpenCV failure\n{probe.stdout}{probe.stderr}")
        print("Strict consumer rejected disabled OpenCV")
        return

    subprocess.run(command, check=True)
    subprocess.run(["cmake", "--build", work], check=True)
    executable = work / ("views.exe" if os.name == "nt" else "views")
    result = subprocess.check_output(
        [executable, build / "contract-sphere.y4m", "--equirect"], text=True
    )
    print(result, end="")
    if "PTS 0 tracks decoded 1 views 2" not in result or ("gray mean " in result) != required:
        raise RuntimeError("Unexpected installed consumer output")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="Ninja Release tree after CTest and install")
    build = parser.parse_args().build.resolve()
    for path in ["prefix/lib/cmake/Sisu360/Sisu360Config.cmake", "contract-sphere.y4m"]:
        if not (build / path).is_file():
            parser.error(f"Missing {path}. Run CTest and cmake --install first.")
    source = Path(__file__).resolve().parents[1]
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        installed = build / "prefix/share/Sisu360" / name
        if not installed.is_file() or installed.read_bytes() != (source / name).read_bytes():
            parser.error(f"Missing or incorrect installed {name}")
    with TemporaryDirectory() as root:
        work = Path(root)
        check_consumer(build, work / "optional", required=False, disabled=True)
        check_consumer(build, work / "negative", required=True, disabled=True)
        check_consumer(build, work / "strict", required=True, disabled=False)


if __name__ == "__main__":
    main()
