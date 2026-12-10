"""Tests for abrplotting.catalog_abrs."""

from pathlib import Path

from abrplotting.catalog_abrs import CATALOG_FILE

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def test_catalog_file_location() -> None:
    """The catalog lives in <repo>/catalog, independent of the current working directory."""
    assert CATALOG_FILE == REPO_ROOT / "catalog" / "ABRs.xlsx"
