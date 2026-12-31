"""Transition policy tests. These fixtures never enter an installer."""
import pytest

from check_wheel import check_pair


def artifact(folder, version, data):
    folder.mkdir()
    path = folder / f"sisu360-{version}-py3-none-any.whl"
    path.write_bytes(data)
    return path


def test_same_version_is_replacement(tmp_path):
    old = artifact(tmp_path / "old", "0.1.0", b"before")
    new = artifact(tmp_path / "new", "0.1.0", b"after")
    log = []
    check_pair(old, new, lambda step, wheel: log.append((step, wheel)))
    assert log == [("baseline", old), ("replacement", new), ("rollback", old)]


def test_failed_upgrade_restores_previous(tmp_path):
    old = artifact(tmp_path / "old", "0.1.9", b"before")
    new = artifact(tmp_path / "new", "0.1.10", b"after")
    log = []

    def install(step, wheel):
        log.append((step, wheel))
        if wheel == new:
            raise RuntimeError("broken candidate")

    with pytest.raises(RuntimeError, match="broken candidate"):
        check_pair(old, new, install)
    assert log == [("baseline", old), ("upgrade", new), ("rollback", old)]


@pytest.mark.parametrize("version, data", [("0.1.0", b"same"), ("0.0.9", b"older")])
def test_invalid_pair_does_not_install(tmp_path, version, data):
    old = artifact(tmp_path / "old", "0.1.0", b"same")
    new = artifact(tmp_path / "new", version, data)
    with pytest.raises(ValueError):
        check_pair(old, new, lambda *_: pytest.fail("unexpected installation"))
