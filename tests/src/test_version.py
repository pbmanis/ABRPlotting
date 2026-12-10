"""Tests for abrplotting.version."""

import re
import tomllib
from pathlib import Path

from abrplotting.version import get_version_string

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def test_version_matches_pyproject() -> None:
    """The reported version must be the one in pyproject.toml (the sole source of truth)."""
    with open(REPO_ROOT / "pyproject.toml", "rb") as fh:
        pyproject_version: str = tomllib.load(fh)["project"]["version"]
    assert get_version_string().split()[0] == pyproject_version


def test_version_format() -> None:
    """Version is year.month.day.patch, followed by a 7-character hash (or 'no git')."""
    assert re.fullmatch(
        r"\d{4}\.\d{1,2}\.\d{1,2}\.\d+ \(([0-9a-f]{7}|no git)\)", get_version_string()
    )
