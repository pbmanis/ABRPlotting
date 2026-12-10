"""
The ABR catalog database (SQLite): subjects, sessions, runs, datasets, analysis parameters
and results.

One file, catalog/abr_catalog.sqlite, replaces the catalog spreadsheet, ABR_Datasets.py,
the coding sheets and the ABR sections of the .cfg files (see the database plan).

Tables, and what one row is::

    subjects         one animal (animal_identifier, e.g. "N019" or "WJ10", from the folder
                     name or the breeding records; empty when not known)
    treatments       one manipulation of a subject (noise exposure, sham, drug), with its date
    sessions         one recording day in one subject folder. subject_id may be empty when
                     the folder name does not give a subject; the session is still recorded
    runs             one click or tone protocol run, as found by pyabr3.readers.find_runs.
                     The program (ABR4 or pyabr3) is per run, since one session can hold both.
                     A run found in several folders is recorded in each; all but the original
                     have copy_of set, and copy_check says how the copy compares to it.
                     Analyses use the runs with copy_of empty. Nothing is removed from disk.
                     polarity_flag marks a click run whose response looks upside down
    datasets         one named experiment, e.g. "Reggie_CBA_Age"
    dataset_members  one session in one dataset, with its group and exclusion
    analysis_params  one parameter set at one scope (default, dataset, subject or session);
                     the most specific scope wins
    results          one analyzed run (one frequency, for tones), with the hash of the
                     parameters used

Dates are ISO text (YYYY-MM-DD). Lists (levels, frequencies, per-level amplitudes) are JSON
text. Paths are relative: sessions.data_directory to the named data root, runs.folder to the
session's data directory ("" for the subject folder itself, or e.g. "Click").
"""

import sqlite3
from pathlib import Path

SCHEMA_VERSION: int = 4
# the SQL that brings a database from each older version to the next; SCHEMA is the latest
MIGRATIONS: dict[int, str] = {
    1: "ALTER TABLE analysis_params ADD COLUMN estimated_threshold_db REAL;",
    2: "ALTER TABLE runs ADD COLUMN polarity_flag INTEGER CHECK (polarity_flag IN (0, 1));",
    3: (
        "ALTER TABLE analysis_params ADD COLUMN p1_first_window_ms REAL; "
        "ALTER TABLE analysis_params ADD COLUMN p1_before_ms REAL; "
        "ALTER TABLE analysis_params ADD COLUMN p1_after_ms REAL; "
        "ALTER TABLE analysis_params ADD COLUMN p1_noise_factor REAL;"
    ),
}
DATABASE_FILE: Path = Path(__file__).resolve().parents[2] / "catalog" / "abr_catalog.sqlite"

SCHEMA: str = """
CREATE TABLE subjects (
    subject_id INTEGER PRIMARY KEY,
    animal_identifier TEXT,
    strain TEXT,
    genotype TEXT,
    sex TEXT,
    dob TEXT,
    cross TEXT,
    reporters TEXT,
    notes TEXT
);

CREATE TABLE treatments (
    treatment_id INTEGER PRIMARY KEY,
    subject_id INTEGER NOT NULL REFERENCES subjects(subject_id),
    kind TEXT NOT NULL,
    date TEXT,
    level_db REAL,
    duration_hours REAL,
    notes TEXT
);

CREATE TABLE sessions (
    session_id INTEGER PRIMARY KEY,
    subject_id INTEGER REFERENCES subjects(subject_id),
    date TEXT NOT NULL,
    age_days INTEGER,
    data_root TEXT NOT NULL,
    data_directory TEXT NOT NULL,
    exclude INTEGER NOT NULL DEFAULT 0 CHECK (exclude IN (0, 1)),
    exclude_reason TEXT,
    UNIQUE (data_root, data_directory, date)
);

CREATE TABLE runs (
    run_id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(session_id),
    run_name TEXT NOT NULL,
    stimulus TEXT NOT NULL CHECK (stimulus IN ('click', 'tone', 'interleaved_plateau')),
    program TEXT NOT NULL CHECK (program IN ('ABR4', 'pyabr3')),
    folder TEXT NOT NULL DEFAULT '',
    sample_rate_hz REAL,
    levels_db TEXT,
    frequencies_hz TEXT,
    include INTEGER NOT NULL DEFAULT 1 CHECK (include IN (0, 1)),
    -- the same ABR4 run found in several folders: one is the original, the others point to it
    copy_of INTEGER REFERENCES runs(run_id) CHECK (copy_of <> run_id),
    copy_check TEXT CHECK (
        copy_check IN ('original', 'identical', 'different file sets', 'content differs')
    ),
    -- 1 if the response looks upside down (leads reversed?), 0 if not, empty if not checked
    polarity_flag INTEGER CHECK (polarity_flag IN (0, 1)),
    CHECK ((copy_of IS NULL) = (copy_check IS NULL OR copy_check = 'original')),
    UNIQUE (session_id, folder, run_name)
);

CREATE TABLE datasets (
    dataset_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT,
    owner TEXT,
    plot_title TEXT
);

CREATE TABLE dataset_members (
    dataset_id INTEGER NOT NULL REFERENCES datasets(dataset_id),
    session_id INTEGER NOT NULL REFERENCES sessions(session_id),
    group_name TEXT,
    exclude INTEGER NOT NULL DEFAULT 0 CHECK (exclude IN (0, 1)),
    exclude_reason TEXT,
    PRIMARY KEY (dataset_id, session_id)
);

-- scope_id is the dataset_id, subject_id or session_id named by scope (empty for default)
CREATE TABLE analysis_params (
    param_id INTEGER PRIMARY KEY,
    scope TEXT NOT NULL CHECK (scope IN ('default', 'dataset', 'subject', 'session')),
    scope_id INTEGER CHECK ((scope = 'default') = (scope_id IS NULL)),
    hpf_hz REAL,
    lpf_hz REAL,
    max_dur_ms REAL,
    min_latency_ms REAL,
    sample_rate_hz REAL,
    invert INTEGER CHECK (invert IN (0, 1)),
    scale REAL,
    vscale REAL,
    fit_index INTEGER,
    click_threshold_factor REAL,
    tone_threshold_factor REAL,
    estimated_threshold_db REAL,  -- a threshold judged by eye, where one was recorded
    -- the P1/N1 picker (peak_picking.track_p1_n1): P1 is looked for at the highest level
    -- from min_latency_ms for p1_first_window_ms, then at each lower level from p1_before_ms
    -- before to p1_after_ms after the previous P1; peaks must reach p1_noise_factor x SD
    p1_first_window_ms REAL,
    p1_before_ms REAL,
    p1_after_ms REAL,
    p1_noise_factor REAL,
    UNIQUE (scope, scope_id)
);
CREATE UNIQUE INDEX one_default_params ON analysis_params (scope) WHERE scope = 'default';

CREATE TABLE results (
    result_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(run_id),
    frequency_hz REAL,
    params_hash TEXT NOT NULL,
    threshold_db REAL,
    levels_db TEXT,
    wave1_amplitude_uv TEXT,
    wave1_latency_ms TEXT,
    program_version TEXT NOT NULL,
    analyzed_at TEXT NOT NULL
);
"""


def open_database(path: Path | str = DATABASE_FILE) -> sqlite3.Connection:
    """Open the catalog database, creating it with the current schema if it is new.

    A database with an older schema version is brought up to date (MIGRATIONS).

    Parameters
    ----------
    path : Path | str, optional
        the database file, by default DATABASE_FILE

    Returns
    -------
    sqlite3.Connection
        connection with foreign keys enforced and rows returned as sqlite3.Row

    Raises
    ------
    ValueError
        if the file holds a database with a newer schema version
    """
    connection: sqlite3.Connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    version: int = connection.execute("PRAGMA user_version").fetchone()[0]
    if version == 0:
        # a new file; an existing file without our version fails here on its first table
        connection.executescript(SCHEMA)
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION:d}")
        connection.commit()
    elif version > SCHEMA_VERSION:
        connection.close()
        raise ValueError(
            f"{path!s} has schema version {version:d}; this program uses {SCHEMA_VERSION:d}"
        )
    while 0 < version < SCHEMA_VERSION:
        connection.executescript(MIGRATIONS[version])
        version += 1
        connection.execute(f"PRAGMA user_version = {version:d}")
        connection.commit()
    return connection


def resolve_params(
    connection: sqlite3.Connection, session_id: int, dataset_id: int
) -> dict[str, tuple[object, str]]:
    """Resolve the analysis parameters for a session analyzed as part of a dataset.

    Each parameter comes from the most specific scope that sets it: the session, then the
    session's subject, then the dataset, then the default.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    session_id : int
        the session
    dataset_id : int
        the dataset it is analyzed in

    Returns
    -------
    dict[str, tuple[object, str]]
        parameter (analysis_params column) -> (value, scope it came from), for the
        parameters set at any scope
    """
    subject_id: int | None = connection.execute(
        "SELECT subject_id FROM sessions WHERE session_id = ?", (session_id,)
    ).fetchone()[0]
    resolved: dict[str, tuple[object, str]] = {}
    for scope, scope_id in (
        ("session", session_id),
        ("subject", subject_id),
        ("dataset", dataset_id),
        ("default", None),
    ):
        row: sqlite3.Row | None = connection.execute(
            "SELECT * FROM analysis_params WHERE scope = ? AND scope_id IS ?", (scope, scope_id)
        ).fetchone()
        if row is None or (scope == "subject" and subject_id is None):
            continue
        for column in row.keys():
            if column not in ("param_id", "scope", "scope_id") and row[column] is not None:
                resolved.setdefault(column, (row[column], scope))
    return resolved


def set_param(
    connection: sqlite3.Connection, scope: str, scope_id: int | None, name: str, value: object
) -> None:
    """Save one analysis parameter at a scope, or clear it there (value None).

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    scope : str
        "session", "subject", "dataset" or "default"
    scope_id : int | None
        the session_id, subject_id or dataset_id; None for the default scope
    name : str
        the parameter, an analysis_params column (e.g. "min_latency_ms")
    value : object
        the value, or None to clear it at this scope (the next scope's value then applies)

    Raises
    ------
    ValueError
        if name is not an analysis_params parameter
    """
    columns: list[str] = [
        row[1]
        for row in connection.execute("PRAGMA table_info(analysis_params)")
        if row[1] not in ("param_id", "scope", "scope_id")
    ]
    if name not in columns:
        raise ValueError(f"{name!s} is not an analysis parameter")
    updated: int = connection.execute(
        f"UPDATE analysis_params SET {name:s} = ? WHERE scope = ? AND scope_id IS ?",
        (value, scope, scope_id),
    ).rowcount
    if updated == 0 and value is not None:
        connection.execute(
            f"INSERT INTO analysis_params (scope, scope_id, {name:s}) VALUES (?, ?, ?)",
            (scope, scope_id, value),
        )
    connection.commit()
