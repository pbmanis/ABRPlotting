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
    datasets         one named experiment, e.g. "Reggie_CBA_Age", with its analysis method
    dataset_members  one session in one dataset, with its group and exclusion
    analysis_params  one parameter set at one scope (default, dataset, subject, session or
                     run); the most specific scope wins
    results          one analyzed run (one frequency, for tones), with the hash of the
                     parameters used
    exclusions       one run, or one trace (a level, at a frequency for tones), excluded from
                     analysis by hand, with the reason, who and when; restoring it sets
                     restored_at, so the table keeps the history for auditing. Exclusions
                     belong to the recording, so they hold in every dataset
    analyses         the saved analysis of one member of a dataset for one stimulus (click or
                     tone) and analysis method: what it depended on (hashes of the resolved parameters and of the
                     trace exclusions, to tell when it is out of date), its problems, when and
                     by which program version. Re-analyzing replaces it
    analysis_results one run (one frequency, for tones) of a saved analysis: thresholds and
                     per-level picks; the waveforms are in <results_root>/<dataset>/cache

Dates are ISO text (YYYY-MM-DD). Lists (levels, frequencies, per-level amplitudes) are JSON
text. Paths are relative: sessions.data_directory to the named data root, runs.folder to the
session's data directory ("" for the subject folder itself, or e.g. "Click").
"""

import getpass
import sqlite3
from datetime import datetime
from pathlib import Path

# the exclusions table (SCHEMA and MIGRATIONS[4])
EXCLUSIONS_SQL: str = """
CREATE TABLE exclusions (
    exclusion_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(run_id),
    -- both empty: the whole run; level_db alone: a click trace; both: a tone trace
    frequency_hz REAL,
    level_db REAL,
    reason TEXT NOT NULL,
    user TEXT NOT NULL,
    excluded_at TEXT NOT NULL,
    restored_at TEXT,
    CHECK (frequency_hz IS NULL OR level_db IS NOT NULL)
);
-- one active exclusion of a run or trace (COALESCE, as NULLs are distinct in an index)
CREATE UNIQUE INDEX one_active_exclusion
    ON exclusions (run_id, COALESCE(frequency_hz, -1.0), COALESCE(level_db, -1000.0))
    WHERE restored_at IS NULL;
"""

# the saved analyses (SCHEMA and MIGRATIONS[5]); analysis_results rows go with their analysis
ANALYSES_SQL: str = """
CREATE TABLE analyses (
    analysis_id INTEGER PRIMARY KEY,
    dataset_id INTEGER NOT NULL REFERENCES datasets(dataset_id),
    session_id INTEGER NOT NULL REFERENCES sessions(session_id),
    stimulus TEXT NOT NULL CHECK (stimulus IN ('click', 'tone')),
    params_hash TEXT NOT NULL,
    exclusions_hash TEXT NOT NULL,
    problems TEXT NOT NULL,  -- JSON list of [run, problem]
    program_version TEXT NOT NULL,
    analyzed_at TEXT NOT NULL,
    UNIQUE (dataset_id, session_id, stimulus)
);
CREATE TABLE analysis_results (
    analysis_id INTEGER NOT NULL REFERENCES analyses(analysis_id) ON DELETE CASCADE,
    run_id INTEGER NOT NULL REFERENCES runs(run_id),
    frequency_hz REAL,
    cache_file TEXT NOT NULL,  -- the waveforms, in <results_root>/<dataset>/cache
    threshold_db REAL,
    threshold_p1n1_db REAL,
    threshold_p1n1_at_or_below INTEGER NOT NULL CHECK (threshold_p1n1_at_or_below IN (0, 1)),
    threshold_tracked_db REAL,
    -- JSON lists, one value per level (null where there is none)
    levels_db TEXT NOT NULL,
    p1_ms TEXT NOT NULL,
    n1_ms TEXT NOT NULL,
    p1n1_uv TEXT NOT NULL,
    wave1_pn_uv TEXT NOT NULL,
    excluded_levels TEXT NOT NULL,
    UNIQUE (analysis_id, run_id, frequency_hz)
);
"""

# schema 8 (MIGRATIONS[7], also run on a new database by SCHEMA): analysis methods side by
# side, a run scope for parameters, and the latency reference, speaker distance and ABRA
# parameters. Tables whose constraints change are rebuilt with foreign keys off, so the
# rebuilt analyses keep their analysis_results rows.
SCHEMA_8_SQL: str = """
PRAGMA foreign_keys = OFF;
BEGIN;
-- scope 'run' added (scope_id is then the run_id), and the new parameters
CREATE TABLE analysis_params_8 (
    param_id INTEGER PRIMARY KEY,
    scope TEXT NOT NULL CHECK (scope IN ('default', 'dataset', 'subject', 'session', 'run')),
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
    -- 1: average a subject's repeated runs at each frequency (dataset_analysis.average_runs)
    average_repeats INTEGER CHECK (average_repeats IN (0, 1)),
    -- the electrical stimulus onset in the trace (ms); times are measured from it. Empty:
    -- worked out from each run's data
    latency_reference_ms REAL,
    -- speaker to ear (free field); the acoustic delay is shown, not subtracted
    speaker_distance_cm REAL,
    -- ABRA (dataset scope only): 1 to give it the filtered traces; its fixed settings, in
    -- points of its 244-point, 10 ms trace
    abra_filter INTEGER CHECK (abra_filter IN (0, 1)),
    abra_sigma_points REAL,
    abra_peak_spacing_points INTEGER,
    abra_trough_spacing_points INTEGER,
    abra_start_points INTEGER,
    abra_n_peaks INTEGER,
    abra_response_cutoff REAL,  -- a level is a response above this probability (0-1)
    UNIQUE (scope, scope_id)
);
INSERT INTO analysis_params_8 (
    param_id, scope, scope_id, hpf_hz, lpf_hz, max_dur_ms, min_latency_ms, sample_rate_hz,
    invert, scale, vscale, fit_index, click_threshold_factor, tone_threshold_factor,
    estimated_threshold_db, p1_first_window_ms, p1_before_ms, p1_after_ms, p1_noise_factor,
    average_repeats
)
SELECT
    param_id, scope, scope_id, hpf_hz, lpf_hz, max_dur_ms, min_latency_ms, sample_rate_hz,
    invert, scale, vscale, fit_index, click_threshold_factor, tone_threshold_factor,
    estimated_threshold_db, p1_first_window_ms, p1_before_ms, p1_after_ms, p1_noise_factor,
    average_repeats
FROM analysis_params;
DROP TABLE analysis_params;
ALTER TABLE analysis_params_8 RENAME TO analysis_params;
CREATE UNIQUE INDEX one_default_params ON analysis_params (scope) WHERE scope = 'default';
-- one saved analysis per member, stimulus and method, so the methods can be compared
CREATE TABLE analyses_8 (
    analysis_id INTEGER PRIMARY KEY,
    dataset_id INTEGER NOT NULL REFERENCES datasets(dataset_id),
    session_id INTEGER NOT NULL REFERENCES sessions(session_id),
    stimulus TEXT NOT NULL CHECK (stimulus IN ('click', 'tone')),
    method TEXT NOT NULL DEFAULT 'tracker',  -- the detection method (detectors.DETECTORS)
    params_hash TEXT NOT NULL,
    exclusions_hash TEXT NOT NULL,
    problems TEXT NOT NULL,  -- JSON list of [run, problem]
    program_version TEXT NOT NULL,
    analyzed_at TEXT NOT NULL,
    UNIQUE (dataset_id, session_id, stimulus, method)
);
INSERT INTO analyses_8 (
    analysis_id, dataset_id, session_id, stimulus, params_hash, exclusions_hash, problems,
    program_version, analyzed_at
)
SELECT
    analysis_id, dataset_id, session_id, stimulus, params_hash, exclusions_hash, problems,
    program_version, analyzed_at
FROM analyses;
DROP TABLE analyses;
ALTER TABLE analyses_8 RENAME TO analyses;
-- a method's own threshold (ABRA: its classifier's) and its other output (JSON)
ALTER TABLE analysis_results ADD COLUMN threshold_ml_db REAL;
ALTER TABLE analysis_results ADD COLUMN extra TEXT;
-- every subject of a dataset is analyzed with the same method
ALTER TABLE datasets ADD COLUMN analysis_method TEXT NOT NULL DEFAULT 'tracker';
-- the speaker was 5 cm from the nose for every dataset so far
UPDATE analysis_params SET speaker_distance_cm = 5.0 WHERE scope = 'dataset';
INSERT INTO analysis_params (scope, scope_id, speaker_distance_cm)
SELECT 'dataset', dataset_id, 5.0 FROM datasets
WHERE dataset_id NOT IN (SELECT scope_id FROM analysis_params WHERE scope = 'dataset');
COMMIT;
PRAGMA foreign_keys = ON;
"""

# schema 9 (MIGRATIONS[8], also run on a new database by SCHEMA): times are measured from
# each run's latency reference (the electrical stimulus onset, 1 ms into the trace for
# ABR4) instead of the start of the trace, so the stored minimum latencies move 1 ms earlier,
# and each saved run keeps the reference it was analyzed with
SCHEMA_9_SQL: str = """
UPDATE analysis_params SET min_latency_ms = ROUND(min_latency_ms - 1.0, 6)
WHERE min_latency_ms IS NOT NULL;
ALTER TABLE analysis_results ADD COLUMN latency_reference_ms REAL;
"""

SCHEMA_VERSION: int = 9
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
    4: EXCLUSIONS_SQL,
    5: ANALYSES_SQL,
    6: (
        "ALTER TABLE analysis_params ADD COLUMN average_repeats INTEGER "
        "CHECK (average_repeats IN (0, 1)); "
        "ALTER TABLE analysis_results ADD COLUMN sweeps TEXT;"
    ),
    7: SCHEMA_8_SQL,
    8: SCHEMA_9_SQL,
}
DATABASE_FILE: Path = Path(__file__).resolve().parents[2] / "catalog" / "abr_catalog.sqlite"

SCHEMA: str = (
    """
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
    -- 1: average a subject's repeated runs at each frequency (dataset_analysis.average_runs)
    average_repeats INTEGER CHECK (average_repeats IN (0, 1)),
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
    + EXCLUSIONS_SQL
    + ANALYSES_SQL
    # the sweeps averaged at each level (JSON list), as MIGRATIONS[6] adds it
    + "ALTER TABLE analysis_results ADD COLUMN sweeps TEXT;\n"
    + SCHEMA_8_SQL
    + SCHEMA_9_SQL
)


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


def run_param(connection: sqlite3.Connection, run_id: int, name: str) -> object | None:
    """A parameter set for one run (scope 'run'), which takes precedence over the session,
    subject, dataset and default values (resolve_params) for that run.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    run_id : int
        the run
    name : str
        the parameter, an analysis_params column (e.g. "latency_reference_ms")

    Returns
    -------
    object | None
        the value, or None if it is not set for the run
    """
    row: sqlite3.Row | None = connection.execute(
        f"SELECT {name:s} FROM analysis_params WHERE scope = 'run' AND scope_id = ?", (run_id,)
    ).fetchone()
    return None if row is None else row[0]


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


def set_exclusion(
    connection: sqlite3.Connection,
    run_id: int,
    frequency_hz: float | None,
    level_db: float | None,
    excluded: bool,
    reason: str = "",
) -> None:
    """Exclude a run, or one of its traces, from analysis, or restore it.

    Excluding something already excluded with another reason closes the old exclusion and
    records a new one; with the same reason, nothing changes. Restoring sets restored_at.
    Nothing is deleted, so the exclusions table keeps the history.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    run_id : int
        the run
    frequency_hz : float | None
        the trace's tone frequency; None for a click trace or the whole run
    level_db : float | None
        the trace's level (dB SPL); None for the whole run
    excluded : bool
        True to exclude, False to restore
    reason : str, optional
        why it is excluded, by default "" (not used when restoring)
    """
    now: str = datetime.now().isoformat(timespec="seconds")
    active: sqlite3.Row | None = connection.execute(
        "SELECT exclusion_id, reason FROM exclusions WHERE run_id = ? AND frequency_hz IS ? "
        "AND level_db IS ? AND restored_at IS NULL",
        (run_id, frequency_hz, level_db),
    ).fetchone()
    if excluded and active is not None and active["reason"] == reason:
        return
    if active is not None:
        connection.execute(
            "UPDATE exclusions SET restored_at = ? WHERE exclusion_id = ?",
            (now, active["exclusion_id"]),
        )
    if excluded:
        connection.execute(
            "INSERT INTO exclusions (run_id, frequency_hz, level_db, reason, user, excluded_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, frequency_hz, level_db, reason, getpass.getuser(), now),
        )
    connection.commit()


def active_exclusions(connection: sqlite3.Connection, session_id: int) -> list[sqlite3.Row]:
    """The exclusions in force for a session's runs.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    session_id : int
        the session

    Returns
    -------
    list[sqlite3.Row]
        run_id, run_name, folder, frequency_hz, level_db, reason, user and excluded_at of
        each active exclusion (level_db None: the whole run), by run, frequency and level
    """
    return connection.execute(
        "SELECT e.run_id, r.run_name, r.folder, e.frequency_hz, e.level_db, e.reason, e.user, "
        "e.excluded_at FROM exclusions e JOIN runs r USING (run_id) "
        "WHERE r.session_id = ? AND e.restored_at IS NULL "
        "ORDER BY r.run_name, e.frequency_hz, e.level_db",
        (session_id,),
    ).fetchall()
