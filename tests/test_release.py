"""Verify the installed version and the migration record in a source checkout."""

from importlib.metadata import distribution, version
from pathlib import Path
import re

import sisu360 as s


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def test_installed_version_matches_sources():
    # The extension takes its version from the C++ header. Also compare the
    # source checkout so a stale wheel cannot mask a partial version bump.
    expected = version("sisu360")
    assert s.__version__ == expected
    assert type(s.pixel_revision) is int and s.pixel_revision > 0
    assert f"int pixel_revision = {s.pixel_revision};" in read("include/sisu360/sisu360.hpp")
    assert re.search(r"^project\(Sisu360\s+VERSION\s+" + re.escape(expected) + r"\s",
                     read("CMakeLists.txt"), re.MULTILINE)
    assert f'char version[] = "{expected}";' in read("include/sisu360/sisu360.hpp")
    assert re.search(r'^version\s*=\s*"' + re.escape(expected) + r'"\s*$',
                     read("pyproject.toml"), re.MULTILINE)


def test_release_record():
    guide = read("docs/migration.md")
    assert s.__version__ in guide
    assert "legacy" in guide and "check_wheel.py" in guide
    assert "untested" in read("docs/support.md")


def test_installed_license():
    package = distribution("sisu360")
    assert package.metadata["License-Expression"] == "MIT"
    assert package.metadata.get_all("License-File") == ["LICENSE"]
    path, = [f for f in package.files if str(f).endswith(".dist-info/licenses/LICENSE")]
    assert path.read_text(encoding="utf-8") == read("LICENSE")
