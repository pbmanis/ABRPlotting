"""Tests for the catalog database schema (abrplotting.database), on a temporary file."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from abrplotting import database
from abrplotting.database import (
    SCHEMA_VERSION,
    active_exclusions,
    open_database,
    resolve_params,
    set_exclusion,
    set_param,
)

TABLES: set[str] = {
    "subjects",
    "treatments",
    "sessions",
    "runs",
    "datasets",
    "dataset_members",
    "analysis_params",
    "results",
    "exclusions",
    "analyses",
    "analysis_results",
}


@pytest.fixture
def db(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    """A new database with one session (no subject yet) in Reggie_CBA_Age."""
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    connection.execute(
        "INSERT INTO sessions (session_id, date, data_root, data_directory) VALUES (?, ?, ?, ?)",
        (1, "2025-03-19", "manislab_data3", "abr_data/Reggie_CBA_Age/CBA_F_N019_p269_NT"),
    )
    yield connection
    connection.close()


def add_run(db: sqlite3.Connection, folder: str, run_name: str, stimulus: str = "tone") -> None:
    """Insert a pyabr3 run into session 1."""
    db.execute(
        "INSERT INTO runs (session_id, run_name, stimulus, program, folder) VALUES (1, ?, ?, ?, ?)",
        (run_name, stimulus, "pyabr3", folder),
    )


def test_new_database_has_schema(tmp_path: Path) -> None:
    """A new file gets every table and the schema version."""
    connection: sqlite3.Connection = open_database(tmp_path / "new.sqlite")
    names: set[str] = {
        row["name"]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert names == TABLES
    assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_reopen_keeps_data(tmp_path: Path) -> None:
    """Opening an existing database does not recreate it."""
    path: Path = tmp_path / "keep.sqlite"
    connection: sqlite3.Connection = open_database(path)
    connection.execute("INSERT INTO datasets (name) VALUES ('Reggie_CBA_Age')")
    connection.commit()
    connection.close()
    connection = open_database(path)
    assert connection.execute("SELECT name FROM datasets").fetchone()["name"] == "Reggie_CBA_Age"


def test_other_schema_version_is_refused(tmp_path: Path) -> None:
    """A database written with another schema version is not opened."""
    path: Path = tmp_path / "old.sqlite"
    connection: sqlite3.Connection = sqlite3.connect(path)
    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1:d}")
    connection.close()
    with pytest.raises(ValueError, match="schema version"):
        open_database(path)


def test_session_without_subject_is_kept(db: sqlite3.Connection) -> None:
    """A session whose folder name gives no subject is recorded, with subject_id empty."""
    row: sqlite3.Row = db.execute("SELECT subject_id FROM sessions WHERE session_id = 1").fetchone()
    assert row["subject_id"] is None


def test_foreign_keys_enforced(db: sqlite3.Connection) -> None:
    """A run must belong to an existing session."""
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "INSERT INTO runs (session_id, run_name, stimulus, program) "
            "VALUES (99, 'x', 'click', 'ABR4')"
        )


def test_same_run_name_in_two_folders(db: sqlite3.Connection) -> None:
    """The same series in Interleaved_plateau and Interleaved_plateau_High are two runs."""
    add_run(db, "Interleaved_plateau", "2024-12-10_000", "interleaved_plateau")
    add_run(db, "Interleaved_plateau_High", "2024-12-10_000", "interleaved_plateau")
    assert db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 2


def test_duplicate_run_in_one_folder_is_refused(db: sqlite3.Connection) -> None:
    """A run name appears once per folder in a session."""
    add_run(db, "Interleaved_plateau", "2025-03-19_001", "interleaved_plateau")
    with pytest.raises(sqlite3.IntegrityError):
        add_run(db, "Interleaved_plateau", "2025-03-19_001", "interleaved_plateau")


def test_unknown_stimulus_is_refused(db: sqlite3.Connection) -> None:
    """Only click, tone and interleaved_plateau runs are stored."""
    with pytest.raises(sqlite3.IntegrityError):
        add_run(db, "Click", "2025-03-19", "noise")


def test_one_default_parameter_set(db: sqlite3.Connection) -> None:
    """There is at most one default parameter set, and it has no scope_id."""
    db.execute("INSERT INTO analysis_params (scope, hpf_hz) VALUES ('default', 300.0)")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO analysis_params (scope, hpf_hz) VALUES ('default', 500.0)")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO analysis_params (scope, scope_id) VALUES ('default', 1)")


def test_scoped_parameters_need_scope_id(db: sqlite3.Connection) -> None:
    """A dataset, subject or session parameter set names what it applies to."""
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO analysis_params (scope, hpf_hz) VALUES ('dataset', 500.0)")
    db.execute("INSERT INTO analysis_params (scope, scope_id, hpf_hz) VALUES ('dataset', 1, 500.0)")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO analysis_params (scope, scope_id) VALUES ('dataset', 1)")


def test_copy_points_to_original(db: sqlite3.Connection) -> None:
    """A copy records its original and how it compares; the original is marked as such."""
    add_run(db, "Click", "20230124-1145", "click")
    add_run(db, "Old", "20230124-1145", "click")
    db.execute("UPDATE runs SET copy_check = 'original' WHERE folder = 'Click'")
    db.execute(
        "UPDATE runs SET copy_of = (SELECT run_id FROM runs WHERE folder = 'Click'), "
        "copy_check = 'identical' WHERE folder = 'Old'"
    )
    originals: list[str] = [
        row["folder"] for row in db.execute("SELECT folder FROM runs WHERE copy_of IS NULL")
    ]
    assert originals == ["Click"]


@pytest.mark.parametrize(
    "copy_of, copy_check",
    [
        (1, None),  # a copy must say how it compares
        (1, "original"),  # a copy is not an original
        (None, "identical"),  # a comparison needs an original
        (1, "similar"),  # unknown comparison
    ],
)
def test_inconsistent_copy_is_refused(
    db: sqlite3.Connection, copy_of: int | None, copy_check: str | None
) -> None:
    """copy_of and copy_check must agree."""
    add_run(db, "Click", "20230124-1145", "click")  # run_id 1
    add_run(db, "Old", "20230124-1145", "click")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "UPDATE runs SET copy_of = ?, copy_check = ? WHERE folder = 'Old'",
            (copy_of, copy_check),
        )


def test_run_is_not_its_own_copy(db: sqlite3.Connection) -> None:
    """A run cannot point to itself."""
    add_run(db, "Click", "20230124-1145", "click")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE runs SET copy_of = run_id, copy_check = 'identical'")


def write_version_1(path: Path) -> None:
    """A version 1 database: the analysis_params columns of version 1 (one default row), runs,
    datasets (one dataset) and sessions, as far as the migrations need them."""
    connection: sqlite3.Connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE analysis_params (param_id INTEGER PRIMARY KEY, scope TEXT NOT NULL, "
        "scope_id INTEGER, hpf_hz REAL, lpf_hz REAL, max_dur_ms REAL, min_latency_ms REAL, "
        "sample_rate_hz REAL, invert INTEGER, scale REAL, vscale REAL, fit_index INTEGER, "
        "click_threshold_factor REAL, tone_threshold_factor REAL, UNIQUE (scope, scope_id))"
    )
    connection.execute("CREATE TABLE runs (run_id INTEGER PRIMARY KEY, run_name TEXT)")
    connection.execute("CREATE TABLE datasets (dataset_id INTEGER PRIMARY KEY, name TEXT)")
    connection.execute("CREATE TABLE sessions (session_id INTEGER PRIMARY KEY)")
    connection.execute("INSERT INTO analysis_params (scope) VALUES ('default')")
    connection.execute("INSERT INTO datasets (dataset_id, name) VALUES (1, 'Reggie_CBA_Age')")
    connection.execute("PRAGMA user_version = 1")
    connection.commit()
    connection.close()


def test_version_7_database_is_upgraded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Version 8 keeps the saved analyses (as the 'tracker' method) and their results, lets a
    second method be saved beside them, adds the run scope and the new parameters and
    columns, and sets the speaker distance (5 cm) on every dataset. Version 9 moves the
    minimum latencies to the stimulus onset (1 ms earlier) and keeps each run's latency
    reference."""
    path: Path = tmp_path / "v7.sqlite"
    write_version_1(path)
    monkeypatch.setattr(database, "SCHEMA_VERSION", 7)
    connection: sqlite3.Connection = open_database(path)  # migrated to version 7 only
    assert connection.execute("PRAGMA user_version").fetchone()[0] == 7
    connection.execute("INSERT INTO datasets (dataset_id, name) VALUES (2, 'Tessa_FVB')")
    connection.execute("INSERT INTO sessions (session_id) VALUES (1)")
    connection.execute("INSERT INTO runs (run_id, run_name) VALUES (1, '20230124-1145')")
    connection.execute(
        "INSERT INTO analysis_params (scope, scope_id, min_latency_ms) VALUES ('dataset', 1, 2.2)"
    )
    connection.execute(
        "INSERT INTO analyses (analysis_id, dataset_id, session_id, stimulus, params_hash, "
        "exclusions_hash, problems, program_version, analyzed_at) "
        "VALUES (1, 1, 1, 'click', 'p', 'e', '[]', 'v', '2026-12-15')"
    )
    connection.execute(
        "INSERT INTO analysis_results (analysis_id, run_id, cache_file, "
        "threshold_p1n1_at_or_below, levels_db, p1_ms, n1_ms, p1n1_uv, wave1_pn_uv, "
        "excluded_levels) VALUES (1, 1, 'c', 0, '[]', '[]', '[]', '[]', '[]', '[]')"
    )
    connection.commit()
    connection.close()
    monkeypatch.undo()
    connection = open_database(path)
    assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert tuple(connection.execute("SELECT analysis_id, method FROM analyses").fetchone()) == (
        1, "tracker",
    )  # fmt: skip
    assert connection.execute("SELECT COUNT(*) FROM analysis_results").fetchone()[0] == 1
    connection.execute(
        "INSERT INTO analyses (dataset_id, session_id, stimulus, method, params_hash, "
        "exclusions_hash, problems, program_version, analyzed_at) "
        "VALUES (1, 1, 'click', 'abra', 'p', 'e', '[]', 'v', '2026-12-15')"
    )  # the same member and stimulus, another method
    distances: dict[int, float] = {
        row[0]: row[1]
        for row in connection.execute(
            "SELECT scope_id, speaker_distance_cm FROM analysis_params WHERE scope = 'dataset'"
        )
    }
    assert distances == {1: 5.0, 2: 5.0}
    assert (
        connection.execute(
            "SELECT min_latency_ms FROM analysis_params WHERE scope = 'dataset' AND scope_id = 1"
        ).fetchone()[0]
        == 1.2
    )  # version 9: from the stimulus onset, 1 ms into the trace
    methods: list[str] = [r[0] for r in connection.execute("SELECT analysis_method FROM datasets")]
    assert methods == ["tracker", "tracker"]
    set_param(connection, "run", 7, "latency_reference_ms", 1.034)
    assert connection.execute(
        "SELECT latency_reference_ms FROM analysis_params WHERE scope = 'run' AND scope_id = 7"
    ).fetchone()[0] == pytest.approx(1.034)
    results: list[str] = [
        r["name"] for r in connection.execute("PRAGMA table_info(analysis_results)")
    ]
    assert results[-3:] == ["threshold_ml_db", "extra", "latency_reference_ms"]
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute("INSERT INTO analysis_params (scope) VALUES ('default')")  # still one


def test_version_1_database_is_upgraded(tmp_path: Path) -> None:
    """A version 1 database gains the estimated_threshold_db (v2), polarity_flag (v3) and
    picker setting (v4) columns, keeping its rows."""
    path: Path = tmp_path / "v1.sqlite"
    write_version_1(path)
    connection: sqlite3.Connection = open_database(path)
    assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    row: sqlite3.Row = connection.execute(
        "SELECT scope, estimated_threshold_db FROM analysis_params"
    ).fetchone()
    assert tuple(row) == ("default", None)
    params: list[str] = [
        r["name"] for r in connection.execute("PRAGMA table_info(analysis_params)")
    ]
    # bug fixed 2026-12-15: schema 8 adds columns after average_repeats
    # assert params[-5:] == [
    #     "p1_first_window_ms", "p1_before_ms", "p1_after_ms", "p1_noise_factor", "average_repeats"
    # ]
    first: int = params.index("p1_first_window_ms")
    assert params[first : first + 5] == [
        "p1_first_window_ms", "p1_before_ms", "p1_after_ms", "p1_noise_factor", "average_repeats"
    ]  # fmt: skip
    columns: list[str] = [r["name"] for r in connection.execute("PRAGMA table_info(runs)")]
    assert columns == ["run_id", "run_name", "polarity_flag"]
    tables: set[str] = {
        r["name"] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert "exclusions" in tables  # v5
    assert {"analyses", "analysis_results"} <= tables  # v6


def test_exclusions_keep_history(db: sqlite3.Connection) -> None:
    """A run and a trace are excluded; a new reason and a restore close the old row, and the
    history is kept; only the open rows are active."""
    add_run(db, "", "2025-07-29_002")
    run_id: int = db.execute("SELECT run_id FROM runs").fetchone()[0]
    set_exclusion(db, run_id, None, None, True, "noise: anesthetic")
    set_exclusion(db, run_id, 16000.0, 40.0, True, "noisy trace")
    set_exclusion(db, run_id, 16000.0, 40.0, True, "noisy trace")  # same reason: no change
    active: list[sqlite3.Row] = active_exclusions(db, 1)
    assert [(r["frequency_hz"], r["level_db"], r["reason"]) for r in active] == [
        (None, None, "noise: anesthetic"),
        (16000.0, 40.0, "noisy trace"),
    ]
    assert active[0]["run_name"] == "2025-07-29_002"
    set_exclusion(db, run_id, None, None, True, "noise: breathing")  # new reason
    set_exclusion(db, run_id, 16000.0, 40.0, False)  # restored
    active = active_exclusions(db, 1)
    assert [(r["level_db"], r["reason"]) for r in active] == [(None, "noise: breathing")]
    history: list[tuple] = [
        (r["level_db"], r["reason"], r["restored_at"] is not None)
        for r in db.execute("SELECT * FROM exclusions ORDER BY exclusion_id")
    ]
    assert history == [
        (None, "noise: anesthetic", True),
        (40.0, "noisy trace", True),
        (None, "noise: breathing", False),
    ]


def test_inconsistent_exclusions_are_refused(db: sqlite3.Connection) -> None:
    """A frequency needs a level, and a run or trace has one active exclusion."""
    add_run(db, "", "2025-07-29_002")
    run_id: int = db.execute("SELECT run_id FROM runs").fetchone()[0]
    insert: str = (
        "INSERT INTO exclusions (run_id, frequency_hz, level_db, reason, user, excluded_at) "
        "VALUES (?, ?, ?, 'r', 'u', '2026-12-11')"
    )
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(insert, (run_id, 16000.0, None))
    db.execute(insert, (run_id, None, None))
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(insert, (run_id, None, None))


def test_resolve_params_most_specific_scope(db: sqlite3.Connection) -> None:
    """Each parameter comes from the most specific scope that sets it, with its scope."""
    db.execute("INSERT INTO subjects (subject_id, animal_identifier) VALUES (7, 'N019')")
    db.execute("UPDATE sessions SET subject_id = 7 WHERE session_id = 1")
    db.execute("INSERT INTO datasets (dataset_id, name) VALUES (3, 'Reggie_CBA_Age')")
    rows: list[tuple] = [
        ("default", None, 500.0, 2500.0, 0, 2.2),
        ("dataset", 3, 300.0, 3000.0, None, None),
        ("subject", 7, None, None, 1, None),
        ("session", 1, None, 2800.0, None, None),
        ("dataset", 4, 100.0, None, None, None),  # another dataset: not used
    ]
    db.executemany(
        "INSERT INTO analysis_params (scope, scope_id, hpf_hz, lpf_hz, invert, min_latency_ms) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    assert resolve_params(db, 1, 3) == {
        "hpf_hz": (300.0, "dataset"),
        "lpf_hz": (2800.0, "session"),
        "invert": (1, "subject"),
        "min_latency_ms": (2.2, "default"),
    }


def test_resolve_params_without_subject(db: sqlite3.Connection) -> None:
    """A session with no subject skips the subject scope; nothing set gives an empty result."""
    assert resolve_params(db, 1, 3) == {}
    db.execute("INSERT INTO analysis_params (scope, scope_id, fit_index) VALUES ('dataset', 3, 4)")
    assert resolve_params(db, 1, 3) == {"fit_index": (4, "dataset")}


def test_set_param(db: sqlite3.Connection) -> None:
    """A parameter is saved at its scope, changed in place, and cleared back to the next scope."""
    db.execute("INSERT INTO datasets (dataset_id, name) VALUES (3, 'Reggie_CBA_Age')")
    set_param(db, "dataset", 3, "min_latency_ms", 2.2)
    set_param(db, "session", 1, "min_latency_ms", 3.5)
    assert resolve_params(db, 1, 3)["min_latency_ms"] == (3.5, "session")
    set_param(db, "session", 1, "p1_after_ms", 0.8)  # same row, another column
    assert (
        db.execute("SELECT COUNT(*) FROM analysis_params WHERE scope = 'session'").fetchone()[0]
        == 1
    )
    set_param(db, "session", 1, "min_latency_ms", None)
    assert resolve_params(db, 1, 3)["min_latency_ms"] == (2.2, "dataset")
    with pytest.raises(ValueError, match="not an analysis parameter"):
        set_param(db, "session", 1, "scope; DROP TABLE runs", 1)
