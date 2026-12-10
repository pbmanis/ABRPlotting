"""Tests for importing coding sheets (abrplotting.import_coding)."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from abrplotting.database import open_database
from abrplotting.import_cfg import CFG_ROOT
from abrplotting.import_coding import (
    CODING_SHEETS,
    OUTLIER_REASON,
    UNKNOWN_GROUP,
    import_coding,
    write_coding_review,
)
from abrplotting.scan_data import load_data_roots

DATASET: str = "Tessa_BNE"
SOURCE: str = "Code.xlsx:SubjectData"
# (folder, animal identifier or None, group from markers)
MEMBERS: list[tuple[str, str | None, str]] = [
    ("01-02-2019_ABR_P50_BNE10_NF107Ai32", "BNE10", "NF107Ai32"),
    ("01-09-2019_ABR_P57_BNE10_NF107Ai32", "BNE10", "NF107Ai32"),  # same animal, later
    ("01-02-2019_ABR_P50_BNE6_NF107Ai32", "BNE6", "NF107Ai32"),
    ("01-02-2019_ABR_P50_BNE7_VGAT", "bne7", "VGAT"),
    ("01-17-2019_ABR_P45_BNE14_NF107Ai32", "BNE14", "NF107Ai32"),
    ("01-17-2019_ABR_P45_M1_NF107Ai32", None, "ND"),
]
SHEET: pd.DataFrame = pd.DataFrame(
    {
        "Subject": ["BNE10", "BNE6", "BNE7", "BNE20", "BNE21", "BNE21", np.nan],
        "Group": ["AAA", "B", np.nan, "A", "A", "B", "C"],
        "SPL": [115.0, 0.0, np.nan, 109.0, 109.0, 109.0, 109.0],
        "NE_Date": ["2018.12.20", np.nan, np.nan, "2019.01.03", np.nan, np.nan, np.nan],
        "outlier": ["no", "yes", "yes", "no", "no", "no", "no"],
    }
)


@pytest.fixture
def db(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    """A dataset with the MEMBERS (one subject per folder); BNE7 is already excluded."""
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    connection.execute("INSERT INTO datasets (dataset_id, name) VALUES (1, ?)", (DATASET,))
    for i, (folder, animal_id, group) in enumerate(MEMBERS, start=1):
        connection.execute(
            "INSERT INTO subjects (subject_id, animal_identifier) VALUES (?, ?)", (i, animal_id)
        )
        connection.execute(
            "INSERT INTO sessions (session_id, subject_id, date, data_root, data_directory) "
            "VALUES (?, ?, '2019-01-02', 'root', ?)",
            (i, i, f"abr_data/{DATASET}/{folder}"),
        )
        connection.execute(
            "INSERT INTO dataset_members (dataset_id, session_id, group_name) VALUES (1, ?, ?)",
            (i, group),
        )
    connection.execute(
        "UPDATE dataset_members SET exclude = 1, exclude_reason = 'noisy' WHERE session_id = 4"
    )
    yield connection
    connection.close()


def member_table(connection: sqlite3.Connection) -> list[tuple]:
    """(session_id, group_name, exclude, exclude_reason) for every member."""
    return [
        tuple(row)
        for row in connection.execute(
            "SELECT session_id, group_name, exclude, exclude_reason FROM dataset_members "
            "ORDER BY session_id"
        )
    ]


def test_groups_and_exclusions(db: sqlite3.Connection) -> None:
    """Sheet groups replace marker groups; no Group gives "unknown"; outliers are excluded."""
    import_coding(db, DATASET, SHEET, SOURCE)
    assert member_table(db) == [
        (1, "AAA", 0, None),
        (2, "AAA", 0, None),  # both sessions of BNE10
        (3, "B", 1, OUTLIER_REASON),
        (4, UNKNOWN_GROUP, 1, "noisy"),  # an earlier exclusion keeps its reason
        (5, "NF107Ai32", 0, None),  # not in the sheet: marker group kept
        (6, "ND", 0, None),  # no identifier
    ]


def test_treatments(db: sqlite3.Connection) -> None:
    """Exposure date and level become a treatment for each subject row; SPL 0 is none.

    The two BNE10 folders are two subject rows (one per folder) until IDs are merged.
    """
    import_coding(db, DATASET, SHEET, SOURCE)
    rows: list[tuple] = [
        tuple(row) for row in db.execute("SELECT subject_id, kind, date, level_db FROM treatments")
    ]
    assert rows == [
        (1, "noise exposure", "2018-12-20", 115.0),
        (2, "noise exposure", "2018-12-20", 115.0),
    ]


def test_review_notes(db: sqlite3.Connection, tmp_path: Path) -> None:
    """Conflicting sheet groups, members not in the sheet and unmatched rows are noted."""
    review: list[tuple[str, str]] = import_coding(db, DATASET, SHEET, SOURCE)
    assert [note for _, note in review] == [
        "BNE21 has groups ['A', 'B']; not used",
        "01-17-2019_ABR_P45_BNE14_NF107Ai32 not in the coding sheet; group kept",
        "01-17-2019_ABR_P45_M1_NF107Ai32 not in the coding sheet; group kept",
        "coding sheet row BNE20 matches no member",
    ]
    path: Path | None = write_coding_review(review, tmp_path)
    assert path is not None and path.name.startswith("coding_review_")


def test_groups_from_folder_names(tmp_path: Path) -> None:
    """In Reggie_NIHL, members not in the sheet get the group from the folder name."""
    connection: sqlite3.Connection = open_database(tmp_path / "nihl.sqlite")
    connection.execute("INSERT INTO datasets (dataset_id, name) VALUES (1, 'Reggie_NIHL')")
    folders: list[str] = [
        "Glyt2EGFP_F_UZ4_p56_NE2wks115",
        "Glyt2EGFP_M_VF1_p56_NE2wks106",
        "Glyt2EGFP_M_UZ1_p56_Sham",
        "Glyt2EGFP_M_XA1_p57_NE3days115",
        "Glyt2EGFP_M_XA2_p57_other",
    ]
    for i, folder in enumerate(folders, start=1):
        connection.execute(
            "INSERT INTO sessions (session_id, date, data_root, data_directory) "
            "VALUES (?, '2024-01-04', 'root', ?)",
            (i, f"abr_data/Reggie_NIHL/{folder}"),
        )
        connection.execute(
            "INSERT INTO dataset_members (dataset_id, session_id) VALUES (1, ?)", (i,)
        )
    sheet: pd.DataFrame = pd.DataFrame({"Subject": ["AA0"], "Group": ["test"]})
    import_coding(connection, "Reggie_NIHL", sheet, SOURCE)
    groups: list[str | None] = [
        row[0] for row in connection.execute("SELECT group_name FROM dataset_members")
    ]
    assert groups == ["NE115", "NE106", "Sham", "NE3days115", None]
    connection.close()


def test_imported_once(db: sqlite3.Connection) -> None:
    """A second import skips the dataset, keeping later edits."""
    import_coding(db, DATASET, SHEET, SOURCE)
    db.execute("UPDATE dataset_members SET group_name = 'AA' WHERE session_id = 1")
    review: list[tuple[str, str]] = import_coding(db, DATASET, SHEET, SOURCE)
    assert review == [(DATASET, f"already imported from {SOURCE:s}; skipped")]
    assert member_table(db)[0] == (1, "AA", 0, None)
    assert db.execute("SELECT COUNT(*) FROM treatments").fetchone()[0] == 2


@pytest.mark.parametrize("dataset", list(CODING_SHEETS))
def test_lab_coding_sheets_read(dataset: str) -> None:
    """The lab's coding sheets have Subject and Group columns (skipped when not present)."""
    root_name, file, sheet_name = CODING_SHEETS[dataset]
    try:
        root: Path = load_data_roots()[root_name] if root_name else CFG_ROOT
    except KeyError:
        pytest.skip("no data roots for this computer")
    path: Path = Path(root, file)
    if not path.is_file():
        pytest.skip(f"{path!s} not found")
    sheet: pd.DataFrame = pd.read_excel(path, sheet_name=sheet_name)
    assert {"Subject", "Group"} <= set(sheet.columns)
