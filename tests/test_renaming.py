"""Renaming a folder that something else has open for a moment."""

import os
import threading
from pathlib import Path

import pytest

from agentic_ml_team import renaming


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    made = tmp_path / "package.partial"
    made.mkdir()
    (made / "train.py").write_text("x = 1\n")
    return made


def refuse(monkeypatch: pytest.MonkeyPatch, times: int) -> list[Path]:
    """Refuse so many renames, as Windows does for a folder in use. Returns all that were tried."""
    tried: list[Path] = []
    real = Path.rename

    def rename(self: Path, target: Path) -> Path:
        tried.append(self)
        if len(tried) <= times:
            raise PermissionError(13, "Access is denied")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    return tried


def test_a_refused_rename_is_tried_again(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tried = refuse(monkeypatch, times=3)
    renaming.rename(folder, folder.with_name("package"))
    assert len(tried) == 4
    assert not folder.exists()
    assert (folder.with_name("package") / "train.py").read_text() == "x = 1\n"


def test_a_lock_that_stays_is_an_error(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(renaming, "WAIT_S", 0.3)
    tried = refuse(monkeypatch, times=1000)
    with pytest.raises(PermissionError, match="Access is denied"):
        renaming.rename(folder, folder.with_name("package"))
    assert len(tried) > 1
    assert (folder / "train.py").exists()


def test_another_error_is_raised_at_once(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tried = refuse(monkeypatch, times=0)
    with pytest.raises(FileNotFoundError):
        renaming.rename(folder / "missing", folder.with_name("package"))
    assert len(tried) == 1


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to rename a folder in use")
def test_a_real_lock_is_waited_for(folder: Path) -> None:
    held = (folder / "train.py").open()
    with pytest.raises(PermissionError):
        folder.rename(folder.with_name("package"))
    release = threading.Timer(0.5, held.close)
    release.start()
    renaming.rename(folder, folder.with_name("package"))
    release.join()
    assert (folder.with_name("package") / "train.py").exists()
