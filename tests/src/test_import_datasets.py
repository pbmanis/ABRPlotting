"""Tests for importing the ABR_Datasets.py definitions (abrplotting.import_datasets).

A small synthetic data root is scanned and its copies resolved, as the command-line tools
do; the definitions and folder mapping are test versions of ABR_Datasets and DATASETS.
"""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from abrplotting.abr_dataclasses import ABR_Data
from abrplotting.database import open_database
from abrplotting.import_datasets import (
    DATASETS,
    import_datasets,
    import_folder_datasets,
    load_definitions,
)
from abrplotting.scan_data import resolve_copies, scan_root

ROOT_NAME: str = "test_root"
NOT_ORGANIZED: str = "Tessa_CBA/Tessa_ABR_data (not organized?)"

# (folder under abr_data, ABR4 click run name)
RUNS: list[tuple[str, str]] = [
    ("Tessa_CBA/05-19-2016_ABR_P59_M_Unexposed", "20160519-1231"),
    ("Tessa_CBA/06-01-2016_ABR_P60_F_Unexposed", "20160601-1000"),
    (f"{NOT_ORGANIZED}/05-19-2016_ABR_P59_M_Unexposed", "20160519-1231"),  # a deeper copy
    ("Tessa_VGAT/08-28-2018_ABR_P48_M1_VGATFF", "20180828-1239"),
    ("Tessa_VGAT/08-28-2018_ABR_P48_M2_VGATWT", "20180828-1357"),
    ("Tessa_VGAT/08-28-2018_ABR_P48_M3_VGAT", "20180828-1500"),
    ("Ruilis ABRs/CBA_F_R015_P16_NT_CBA15", "20071113-1056"),
    ("Ruilis ABRs/DBA_M_R020_P30_NT", "20071120-1000"),
]

VGAT_MARKERS: dict = {"VGATWT": ("s", "any"), "VGATFF": ("o", "any"), "Unsure": ("x", "any")}
DEFINITIONS: dict[str, ABR_Data] = {
    "Tessa_CBA": ABR_Data(
        directory="Tessa/Tessa_ABR_data/CBA",
        invert=True,
        minlat=2.4,
        markers={"M": ("s", "any"), "F": ("o", "any")},
    ),
    "Tessa_CBA2": ABR_Data(directory="Tessa/CBA", invert=True, minlat=2.2),
    "Tessa_VGAT": ABR_Data(
        directory="Tessa/Tessa_ABR_data/VGAT",
        invert=True,
        minlat=2.4,
        markers=VGAT_MARKERS,
        clickselect=[["1239"], None, None],
    ),
    "Ruili": ABR_Data(directory="Ruilis ABRs", invert=True, minlat=0.6, nameselect="CBA"),
    "Empty": ABR_Data(directory="Nothing", invert=False, minlat=2.2),
    "Gone": ABR_Data(directory="Gone", invert=False, minlat=2.2),
}
TEST_DATASETS: dict[str, tuple[str, tuple[str, ...]]] = {
    "Tessa_CBA": ("Tessa_CBA", ("Tessa_CBA", "Tessa_CBA2")),  # settings from Tessa_CBA2
    "Tessa_VGAT": ("Tessa_VGAT", ("Tessa_VGAT",)),
    "Ruili": ("Ruilis ABRs", ("Ruili",)),
    "Empty": ("Nothing_here", ("Empty",)),
}


def write_runs(root: Path, runs: list[tuple[str, str]]) -> None:
    """Write -n, -p and -SPL files for each run under <root>/abr_data."""
    for folder, run_name in runs:
        for ext in ("n", "p", "SPL"):
            path: Path = Path(root, "abr_data", folder, f"{run_name}-{ext}.txt")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(path.name)


@pytest.fixture
def imported(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, Path, list]]:
    """Scan RUNS, resolve copies and import the datasets; returns (connection, root, review)."""
    root: Path = tmp_path / "root"
    write_runs(root, RUNS)
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    scan_root(connection, ROOT_NAME, root, "abr_data")
    resolve_copies(connection, {ROOT_NAME: root})
    review: list[tuple[str, str]] = import_datasets(connection, DEFINITIONS, TEST_DATASETS)
    yield connection, root, review
    connection.close()


def members(connection: sqlite3.Connection, dataset: str) -> list[tuple[str, str | None]]:
    """(subject folder name, group) of the dataset's members, by folder name."""
    return sorted(
        (Path(row["data_directory"]).name, row["group_name"])
        for row in connection.execute(
            "SELECT s.data_directory, m.group_name FROM dataset_members m "
            "JOIN datasets d USING (dataset_id) JOIN sessions s USING (session_id) "
            "WHERE d.name = ?",
            (dataset,),
        )
    )


def test_members_are_direct_subject_folders(
    imported: tuple[sqlite3.Connection, Path, list],
) -> None:
    """Only subject folders directly in the dataset folder are members, grouped by markers."""
    connection, _, _ = imported
    assert members(connection, "Tessa_CBA") == [
        ("05-19-2016_ABR_P59_M_Unexposed", "M"),
        ("06-01-2016_ABR_P60_F_Unexposed", "F"),
    ]


def test_groups_from_markers(imported: tuple[sqlite3.Connection, Path, list]) -> None:
    """A folder name matching no marker is in group "ND", as getMarkerStyle assigns it."""
    connection, _, _ = imported
    assert members(connection, "Tessa_VGAT") == [
        ("08-28-2018_ABR_P48_M1_VGATFF", "VGATFF"),
        ("08-28-2018_ABR_P48_M2_VGATWT", "VGATWT"),
        ("08-28-2018_ABR_P48_M3_VGAT", "ND"),
    ]


def test_nameselect_and_no_markers(imported: tuple[sqlite3.Connection, Path, list]) -> None:
    """nameselect limits the members; without markers the group is empty."""
    connection, _, _ = imported
    assert members(connection, "Ruili") == [("CBA_F_R015_P16_NT_CBA15", None)]


def test_dataset_parameters(imported: tuple[sqlite3.Connection, Path, list]) -> None:
    """invert and minlat are dataset parameters; merged Tessa_CBA uses Tessa_CBA2's minlat.
    minlat (from the trace start) is stored from the stimulus onset, 1 ms less."""
    connection, _, _ = imported
    params: dict[str, tuple] = {
        row["name"]: (row["invert"], row["min_latency_ms"], row["sample_rate_hz"])
        for row in connection.execute(
            "SELECT d.name, p.invert, p.min_latency_ms, p.sample_rate_hz FROM analysis_params p "
            "JOIN datasets d ON p.scope = 'dataset' AND p.scope_id = d.dataset_id"
        )
    }
    assert params == {
        "Tessa_CBA": (1, 1.2, None),
        "Tessa_VGAT": (1, 1.4, None),
        "Ruili": (1, -0.4, None),
        "Empty": (0, 1.2, None),
    }


def test_review_notes(imported: tuple[sqlite3.Connection, Path, list]) -> None:
    """Unmapped entries, differing merged settings, run selections and empty datasets."""
    _, _, review = imported
    notes: list[tuple[str, str]] = [(name, note.split(" ")[0]) for name, note in review]
    assert notes == [
        ("Gone", "not"),
        ("Tessa_CBA", "Tessa_CBA"),  # minlat 2.4, not used
        ("Tessa_CBA", "Tessa_CBA2"),  # no markers, not used
        ("Tessa_VGAT", "Tessa_VGAT"),  # clickselect
        ("Empty", "no"),
    ]
    assert "selects runs by position" in review[3][1]


def test_import_again_adds_new_sessions_only(
    imported: tuple[sqlite3.Connection, Path, list],
) -> None:
    """A second import adds sessions from a new scan, and keeps edits and parameters."""
    connection, root, _ = imported
    connection.execute("UPDATE dataset_members SET group_name = 'Unsure' WHERE group_name = 'ND'")
    write_runs(root, [("Tessa_VGAT/08-29-2018_ABR_P49_F1_VGATWT", "20180829-1100")])
    scan_root(connection, ROOT_NAME, root, "abr_data")
    import_datasets(connection, DEFINITIONS, TEST_DATASETS)
    assert members(connection, "Tessa_VGAT") == [
        ("08-28-2018_ABR_P48_M1_VGATFF", "VGATFF"),
        ("08-28-2018_ABR_P48_M2_VGATWT", "VGATWT"),
        ("08-28-2018_ABR_P48_M3_VGAT", "Unsure"),
        ("08-29-2018_ABR_P49_F1_VGATWT", "VGATWT"),
    ]
    assert connection.execute("SELECT COUNT(*) FROM analysis_params").fetchone()[0] == 4


def test_mapping_covers_the_definitions_file() -> None:
    """Every ABR_Datasets.py entry is mapped, except Reggie_PreNoiseExp (no folder)."""
    definitions: dict[str, ABR_Data] = load_definitions()
    mapped: set[str] = {entry for _, entries in DATASETS.values() for entry in entries}
    assert set(definitions) - mapped == {"Reggie_PreNoiseExp"}
    assert mapped <= set(definitions)


# (<dataset>/<group>/<subject> under the root itself, ABR4 click run name)
FOLDER_RUNS: list[tuple[str, str]] = [
    ("NrCAM/KO/CBA_F_N001_p30_KO", "20240101-1000"),
    ("NrCAM/WT/CBA_M_N002_p30_WT", "20240101-1100"),
    ("NrCAM/WT/CBA_F_N003_p31_WT", "20240102-0900"),
    ("VGAT/FF/CBA_M_N004_p40_FF", "20240103-1000"),
    ("Loose/CBA_M_N005_p40", "20240104-1000"),  # no group folder: not a member
]


def test_import_folder_datasets(tmp_path: Path) -> None:
    """Datasets and groups come from the folder names; importing again adds only new ones."""
    root: Path = tmp_path / "root"
    for folder, run_name in FOLDER_RUNS:
        for ext in ("n", "p", "SPL"):
            path: Path = Path(root, folder, f"{run_name}-{ext}.txt")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(path.name)
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    scan_root(connection, ROOT_NAME, root)
    assert import_folder_datasets(connection, {ROOT_NAME}) == 4
    assert members(connection, "NrCAM") == [
        ("CBA_F_N001_p30_KO", "KO"),
        ("CBA_F_N003_p31_WT", "WT"),
        ("CBA_M_N002_p30_WT", "WT"),
    ]
    assert members(connection, "VGAT") == [("CBA_M_N004_p40_FF", "FF")]
    assert members(connection, "Loose") == []
    speaker: list[tuple] = connection.execute(
        "SELECT d.name, p.speaker_distance_cm FROM analysis_params p "
        "JOIN datasets d ON p.scope = 'dataset' AND p.scope_id = d.dataset_id ORDER BY d.name"
    ).fetchall()
    assert [tuple(row) for row in speaker] == [("NrCAM", 5.0), ("VGAT", 5.0)]
    assert import_folder_datasets(connection, {ROOT_NAME}) == 0
    assert import_folder_datasets(connection, set()) == 0
    connection.close()
