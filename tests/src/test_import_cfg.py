"""Tests for importing the ABR sections of experiments.cfg (abrplotting.import_cfg)."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from abrplotting.database import open_database
from abrplotting.import_cfg import (
    CFG_EXPERIMENTS,
    CFG_ROOT,
    import_cfg,
    read_abr_sections,
    write_cfg_review,
)

# a small experiments.cfg: the duplicate key outside the ABR blocks must not matter
CFG: str = """experiments:
    CBA_Age:
        region: "DCN"
        System:
            Lytle2:
                databasepath: "/Volumes/A"
                databasepath: "/Volumes/B"
        ABR_settings:
            HPF: 300   # high pass filter, Hz
            LPF: 3000
            maxdur: 12.0
            stack_increment: 3.0
            click_threshold_factor: 3.0
            tone_threshold_factor: 4.0
            csv_filename: "Source_Figure1_ABR_traces"
            smoothing: 2

        ABR_subject_excludes:
            # CBA_F_R024_P13_NT_CBA24: "no responses"
            CBA_F_N000_p18_NT: "Single one in preweaning group"
            CBA_F_N099_p30_NT: "not in the dataset"

        # ABR parameters holds
        ABR_parameters:
            default:
                minimum_latency: 2.2e-3  # seconds
                invert: False
                scale: 1e-1
                fit_index: 2
            N0:
                minimum_latency: 2.2e-3
                invert: True
                scale: 1
                fit_index: 4
            CBA_M_N001_p21_NT:
                minimum_latency: 2.5e-3
                fit_index: 5
                estimated_threshold: 30.
            CBA_F_N002_p27_NT:
                bandwidth: 2
            CBA_F_R030_P20_NT:
                invert: True
    GlyT2_NIHL:
        ABR_subject_excludes: None
        ABR_parameters:
            default:
                invert: True
"""
DATASET: str = "Reggie_CBA_Age"
SOURCE: str = "experiments.cfg:CBA_Age"
FOLDERS: list[str] = ["CBA_F_N000_p18_NT", "CBA_M_N001_p21_NT", "CBA_F_N002_p27_NT", "CBA_M_X5"]


@pytest.fixture
def cfg_file(tmp_path: Path) -> Path:
    """Write CFG to a file."""
    path: Path = tmp_path / "experiments.cfg"
    path.write_text(CFG, encoding="utf-8")
    return path


@pytest.fixture
def db(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    """A dataset with dataset parameters (from ABR_Datasets.py) and four members.

    Members get subjects 1..3; the last (CBA_M_X5) has none.
    """
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    connection.execute(
        "INSERT INTO datasets (dataset_id, name, description) "
        "VALUES (1, ?, 'from ABR_Datasets.py')",
        (DATASET,),
    )
    connection.execute(
        "INSERT INTO analysis_params (scope, scope_id, invert, min_latency_ms) "
        "VALUES ('dataset', 1, 1, 1.2)"  # minlat 2.2 from the trace start (import_datasets)
    )
    for i, folder in enumerate(FOLDERS, start=1):
        subject_id: int | None = i if i < 4 else None
        if subject_id is not None:
            connection.execute("INSERT INTO subjects (subject_id) VALUES (?)", (subject_id,))
        connection.execute(
            "INSERT INTO sessions (session_id, subject_id, date, data_root, data_directory) "
            "VALUES (?, ?, '2023-01-24', 'root', ?)",
            (i, subject_id, f"abr_data/{DATASET}/{folder}"),
        )
        connection.execute(
            "INSERT INTO dataset_members (dataset_id, session_id) VALUES (1, ?)", (i,)
        )
    yield connection
    connection.close()


def params(connection: sqlite3.Connection, scope: str) -> dict[int, dict]:
    """scope_id -> the non-empty parameter columns, for one scope."""
    result: dict[int, dict] = {}
    for row in connection.execute("SELECT * FROM analysis_params WHERE scope = ?", (scope,)):
        result[row["scope_id"]] = {
            key: row[key]
            for key in row.keys()
            if key not in ("param_id", "scope", "scope_id") and row[key] is not None
        }
    return result


def test_read_abr_sections(cfg_file: Path) -> None:
    """Only the ABR blocks are parsed, so a duplicate key elsewhere does not stop it."""
    sections: dict = read_abr_sections(cfg_file, "CBA_Age")
    assert list(sections) == ["ABR_settings", "ABR_subject_excludes", "ABR_parameters"]
    assert sections["ABR_settings"]["HPF"] == 300
    assert list(sections["ABR_subject_excludes"]) == ["CBA_F_N000_p18_NT", "CBA_F_N099_p30_NT"]
    assert sections["ABR_parameters"]["N0"]["fit_index"] == 4
    other: dict = read_abr_sections(cfg_file, "GlyT2_NIHL")
    assert other == {"ABR_subject_excludes": None, "ABR_parameters": {"default": {"invert": True}}}


def test_dataset_parameters(cfg_file: Path, db: sqlite3.Connection) -> None:
    """ABR_settings and "default" set the dataset parameters, replacing ABR_Datasets.py's."""
    import_cfg(db, DATASET, read_abr_sections(cfg_file, "CBA_Age"), SOURCE)
    assert params(db, "dataset") == {
        1: {
            "hpf_hz": 300.0,
            "lpf_hz": 3000.0,
            "max_dur_ms": 12.0,
            "click_threshold_factor": 3.0,
            "tone_threshold_factor": 4.0,
            "min_latency_ms": 1.2,  # 2.2 ms from the trace start: from the stimulus onset
            "invert": 0,
            "scale": 0.1,
            "fit_index": 2,
        }
    }


def test_subject_parameters(cfg_file: Path, db: sqlite3.Connection) -> None:
    """A partial key applies to every folder containing it; a subject's own entry wins."""
    import_cfg(db, DATASET, read_abr_sections(cfg_file, "CBA_Age"), SOURCE)
    # minimum latencies from the stimulus onset: 1 ms less than the cfg's (from the trace start)
    n0: dict = {"min_latency_ms": 1.2, "invert": 1, "scale": 1.0, "fit_index": 4}
    assert params(db, "subject") == {
        1: n0,
        2: {**n0, "min_latency_ms": 1.5, "fit_index": 5, "estimated_threshold_db": 30.0},
        3: n0,  # its own entry has only an unknown field
    }


def test_excludes(cfg_file: Path, db: sqlite3.Connection) -> None:
    """An excluded member is marked with its reason; the others are not."""
    import_cfg(db, DATASET, read_abr_sections(cfg_file, "CBA_Age"), SOURCE)
    rows: list[tuple] = [
        tuple(row)
        for row in db.execute("SELECT session_id, exclude, exclude_reason FROM dataset_members")
    ]
    assert rows == [
        (1, 1, "Single one in preweaning group"),
        (2, 0, None),
        (3, 0, None),
        (4, 0, None),
    ]


def test_review_notes(cfg_file: Path, db: sqlite3.Connection, tmp_path: Path) -> None:
    """Unknown settings and fields, unmatched keys, partial-key matches and exclusions."""
    review: list[tuple[str, str]] = import_cfg(
        db, DATASET, read_abr_sections(cfg_file, "CBA_Age"), SOURCE
    )
    assert [note for _, note in review] == [
        "ABR_settings: unknown setting smoothing = 2",
        "ABR_parameters: N0 applied to 3 members whose folder names contain it: "
        "CBA_F_N000_p18_NT, CBA_F_N002_p27_NT, CBA_M_N001_p21_NT",
        "CBA_F_N002_p27_NT: unknown parameter bandwidth = 2",
        "ABR_parameters: CBA_F_R030_P20_NT matches no member",
        "ABR_subject_excludes: CBA_F_N099_p30_NT is not a member",
    ]
    path: Path | None = write_cfg_review(review, tmp_path)
    assert path is not None and path.name.startswith("cfg_review_")


def test_member_without_subject(db: sqlite3.Connection) -> None:
    """Parameters for a member with no subject are not stored, and noted."""
    sections: dict = {"ABR_parameters": {"X5": {"invert": True}}}
    review: list[tuple[str, str]] = import_cfg(db, DATASET, sections, SOURCE)
    assert review[0] == (DATASET, "CBA_M_X5 has parameters but no subject; not stored")
    assert params(db, "subject") == {}


def test_imported_once(cfg_file: Path, db: sqlite3.Connection) -> None:
    """A second import skips the dataset, keeping later edits."""
    sections: dict = read_abr_sections(cfg_file, "CBA_Age")
    import_cfg(db, DATASET, sections, SOURCE)
    db.execute("UPDATE analysis_params SET hpf_hz = 500 WHERE scope = 'dataset'")
    review: list[tuple[str, str]] = import_cfg(db, DATASET, sections, SOURCE)
    assert review == [(DATASET, f"already imported from {SOURCE:s}; skipped")]
    assert params(db, "dataset")[1]["hpf_hz"] == 500.0
    description: str = db.execute("SELECT description FROM datasets").fetchone()[0]
    assert description == f"from ABR_Datasets.py; ABR settings from {SOURCE:s}"


def test_unknown_dataset(db: sqlite3.Connection) -> None:
    """A dataset not yet imported is noted."""
    assert import_cfg(db, "Nope", {}, SOURCE) == [
        ("Nope", "not in the database; run import_datasets first")
    ]


@pytest.mark.parametrize("dataset", list(CFG_EXPERIMENTS))
def test_lab_config_files_read(dataset: str) -> None:
    """The lab's config files give the three ABR sections (skipped when not present)."""
    cfg_file, experiment = CFG_EXPERIMENTS[dataset]
    path: Path = Path(CFG_ROOT, cfg_file)
    if not path.is_file():
        pytest.skip(f"{path!s} not found")
    sections: dict = read_abr_sections(path, experiment)
    assert set(sections) == {"ABR_settings", "ABR_subject_excludes", "ABR_parameters"}
    assert "default" in sections["ABR_parameters"]
