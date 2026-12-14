"""Tests of abrplotting.tools.clear_scratchpad: listing only, and refusing other folders.

Deleting (--yes) is not tested here, so that running the tests deletes nothing.
"""

import sys
from pathlib import Path

import pytest

from abrplotting.tools.clear_scratchpad import main


def test_lists_without_deleting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without --yes, every item is listed (folders with a slash) and nothing is deleted."""
    scratchpad: Path = tmp_path / "claude-501" / "scratchpad"
    (scratchpad / "run_results").mkdir(parents=True)
    (scratchpad / "copy.sqlite").write_text("")
    monkeypatch.setattr(sys, "argv", ["clear_scratchpad", str(scratchpad)])
    main()
    out: str = capsys.readouterr().out
    assert "would delete  copy.sqlite" in out
    assert "would delete  run_results/" in out
    assert "2 items listed" in out
    assert sorted(p.name for p in scratchpad.iterdir()) == ["copy.sqlite", "run_results"]


@pytest.mark.parametrize("parts", [("claude-501", "notes"), ("other", "scratchpad")])
def test_refuses_other_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parts: tuple[str, str]
) -> None:
    """A folder not named scratchpad, or not under a claude folder, is refused."""
    folder: Path = Path(tmp_path, *parts)
    folder.mkdir(parents=True)
    (folder / "keep.txt").write_text("")
    monkeypatch.setattr(sys, "argv", ["clear_scratchpad", str(folder)])
    with pytest.raises(SystemExit, match="not a Claude scratchpad folder"):
        main()
    assert (folder / "keep.txt").exists()
