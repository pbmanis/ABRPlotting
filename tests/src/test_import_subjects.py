"""Tests for creating subjects from folder names (abrplotting.import_subjects).

A small synthetic data root is scanned, its copies resolved, and its subjects imported, as
the command-line tools do. Files contain their own names, so copies are identical.
"""

import csv
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from abrplotting.database import open_database
from abrplotting.import_subjects import (
    fill_missing_details,
    import_subjects,
    write_subjects_review,
)
from abrplotting.scan_data import resolve_copies, scan_root

ROOT_NAME: str = "test_root"
N019: str = "Reggie_CBA_Age/CBA_F_N019_p269_NT"
N019_OLD: str = "Reggie_CBA_Age/Old Organization/CBA_F_p269"
NF107: str = "Tessa_NF107/03-12-2018_ABR_P163_F_NF107"
CBA15: str = "Ruilis ABRs/11-13-2007-CBA15-P16-F"
EXPOSED: str = "Tessa_CBA/05-03-2016_ABR_P98_M2_Noise_Exposed"
TWO_DAYS: str = "Eveleen's ABRs/9-09-08 rat p22"
UNFILED: str = "Tessa_CBA/unfiled_ABRS"

# (folder, run name): ABR4 click runs, each with -n, -p and -SPL files
RUNS: list[tuple[str, str]] = [
    (f"{N019}/Click", "20250319-1222"),
    (N019_OLD, "20250319-1222"),  # copy of the N019 run
    (NF107, "20180312-1200"),
    (CBA15, "20071113-1056"),
    (EXPOSED, "20160503-1334"),
    (TWO_DAYS, "20080909-1056"),
    (TWO_DAYS, "20080910-1000"),
    (UNFILED, "20160503-1334"),  # copies from two different animals
    (UNFILED, "20180312-1200"),
]


def build(tmp_path: Path) -> tuple[sqlite3.Connection, Path]:
    """Write RUNS under <root>/abr_data, scan them and resolve the copies."""
    root: Path = tmp_path / "root"
    for folder, run_name in RUNS:
        for ext in ("n", "p", "SPL"):
            path: Path = Path(root, "abr_data", folder, f"{run_name}-{ext}.txt")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(path.name)
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    scan_root(connection, ROOT_NAME, root, "abr_data")
    resolve_copies(connection, {ROOT_NAME: root})
    return connection, root


@pytest.fixture
def imported(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, Path, list]]:
    """The synthetic root, scanned and imported; returns (connection, root, review)."""
    connection, root = build(tmp_path)
    review: list[tuple[str, str]] = import_subjects(connection, {ROOT_NAME: root})
    yield connection, root, review
    connection.close()


def subject_of(connection: sqlite3.Connection, folder: str) -> list[tuple]:
    """(date, age_days, subject_id, animal_identifier, strain, sex, cross) per session."""
    return [
        tuple(row)
        for row in connection.execute(
            "SELECT s.date, s.age_days, s.subject_id, j.animal_identifier, j.strain, j.sex, "
            "j.cross FROM sessions s LEFT JOIN subjects j USING (subject_id) "
            "WHERE s.data_directory = ? ORDER BY s.date",
            (f"abr_data/{folder}",),
        )
    ]


def test_subject_from_folder_name(imported: tuple[sqlite3.Connection, Path, list]) -> None:
    """The identifier, strain, sex and age come from the folder name."""
    connection, _, _ = imported
    [(date, age, _, animal_id, strain, sex, _)] = subject_of(connection, N019)
    assert (date, age, animal_id, strain, sex) == ("2025-03-19", 269, "N019", "CBA", "F")


def test_strain_name_is_not_an_identifier(
    imported: tuple[sqlite3.Connection, Path, list],
) -> None:
    """A strain parsed as the identifier ("NF107") leaves it empty; "CBA15" is kept."""
    connection, _, _ = imported
    assert subject_of(connection, NF107)[0][3:6] == (None, "NF107", "F")
    assert subject_of(connection, CBA15)[0][3] == "CBA15"


def test_copy_folder_gets_original_subject(
    imported: tuple[sqlite3.Connection, Path, list],
) -> None:
    """A folder holding only copies shares the subject and age of the originals' folder."""
    connection, _, _ = imported
    original: list[tuple] = subject_of(connection, N019)
    assert subject_of(connection, N019_OLD) == original


def test_one_subject_per_folder(imported: tuple[sqlite3.Connection, Path, list]) -> None:
    """Sessions on two days in one folder share a subject; the age is left empty."""
    connection, _, _ = imported
    sessions: list[tuple] = subject_of(connection, TWO_DAYS)
    assert [row[0] for row in sessions] == ["2008-09-09", "2008-09-10"]
    assert sessions[0][2] == sessions[1][2] is not None
    assert sessions[0][1] is None and sessions[1][1] is None
    n_subjects: int = connection.execute("SELECT COUNT(*) FROM subjects").fetchone()[0]
    assert n_subjects == 5  # N019, NF107, CBA15, EXPOSED, TWO_DAYS


def test_treatment_from_folder_name(imported: tuple[sqlite3.Connection, Path, list]) -> None:
    """A treatment in the folder name becomes a treatments row for the subject."""
    connection, _, _ = imported
    rows: list[tuple] = [
        tuple(row)
        for row in connection.execute(
            "SELECT t.kind, s.data_directory FROM treatments t JOIN sessions s USING (subject_id)"
        )
    ]
    assert rows == [("NoiseExposed", f"abr_data/{EXPOSED}")]


def test_copies_of_two_animals_are_reviewed(
    imported: tuple[sqlite3.Connection, Path, list], tmp_path: Path
) -> None:
    """A copy folder holding runs of two animals keeps no subject and is listed."""
    connection, _, review = imported
    assert subject_of(connection, UNFILED)[0][2] is None
    assert review == [(f"abr_data/{UNFILED}", "copies only; originals belong to 2 subjects")]
    path: Path | None = write_subjects_review(review, tmp_path)
    assert path is not None
    with open(path, newline="", encoding="utf-8") as fh:
        assert list(csv.reader(fh))[1] == list(review[0])


def test_unreadable_name_is_reviewed(tmp_path: Path) -> None:
    """A name without a date cannot be parsed when its folder is not found (root moved);
    the folder and its copies keep no subject and are listed."""
    connection, _ = build(tmp_path)
    review: list[tuple[str, str]] = import_subjects(connection, {ROOT_NAME: tmp_path / "moved"})
    reasons: dict[str, str] = dict(review)
    assert reasons[f"abr_data/{N019}"].startswith("name not parsed")
    assert reasons[f"abr_data/{N019_OLD}"] == "copies only; originals have no subject"
    assert subject_of(connection, N019)[0][2] is None
    connection.close()


def test_import_again_changes_nothing(imported: tuple[sqlite3.Connection, Path, list]) -> None:
    """A second import only retries the folders left without a subject; edits are kept."""
    connection, root, review = imported
    connection.execute("UPDATE subjects SET animal_identifier = 'WJ10' WHERE strain = 'NF107'")
    before: list[tuple] = subject_of(connection, NF107)
    assert import_subjects(connection, {ROOT_NAME: root}) == review
    assert subject_of(connection, NF107) == before
    assert connection.execute("SELECT COUNT(*) FROM subjects").fetchone()[0] == 5


def test_review_not_written_when_empty(tmp_path: Path) -> None:
    """No file is written when every folder has a subject."""
    assert write_subjects_review([], tmp_path) is None
    assert list(tmp_path.iterdir()) == []


def test_six_digit_date_names_give_the_age(tmp_path: Path) -> None:
    """A name starting with a 6-digit date (090211-P59-CBA-M-1) gives its age and strain."""
    root: Path = tmp_path / "root"
    folder: Path = Path(root, "abr_data", "RuiliABRData", "090211-P59-CBA-M-1")
    folder.mkdir(parents=True)
    for ext in ("n", "p", "SPL"):
        Path(folder, f"20110902-1044-{ext}.txt").write_text(ext)
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    scan_root(connection, ROOT_NAME, root, "abr_data")
    import_subjects(connection, {ROOT_NAME: root})
    row = connection.execute(
        "SELECT s.age_days, j.strain, j.sex FROM sessions s JOIN subjects j USING (subject_id)"
    ).fetchone()
    assert tuple(row) == (59, "CBA", "M")
    connection.close()


def test_fill_missing_details(imported: tuple[sqlite3.Connection, Path, list]) -> None:
    """Empty ages and strains are filled from the folder names; values already set are kept;
    a copy folder takes the originals' age."""
    connection, root, _ = imported
    connection.execute("UPDATE sessions SET age_days = NULL")
    connection.execute("UPDATE subjects SET strain = NULL WHERE animal_identifier = 'N019'")
    connection.execute("UPDATE subjects SET strain = 'hand-set' WHERE animal_identifier = 'CBA15'")
    filled: dict = fill_missing_details(connection, {ROOT_NAME: root})
    assert subject_of(connection, N019)[0][1:5:3] == (269, "CBA")
    assert subject_of(connection, N019_OLD)[0][1] == 269  # a copy folder: the originals' age
    assert subject_of(connection, CBA15)[0][4] == "hand-set"
    assert subject_of(connection, TWO_DAYS)[0][1] is None  # two sessions: no single age
    assert filled["strains"] == 1
    assert filled["ages"] == 5  # N019, its copy, NF107, CBA15 and EXPOSED
