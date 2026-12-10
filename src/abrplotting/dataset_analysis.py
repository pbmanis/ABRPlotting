"""
Run the ABR analysis for every member of a dataset in the catalog database.

analyze_dataset is what the GUI calls for clicks and for tones; click_analysis and
tone_analysis plot its results. It returns data, does not change the working directory or
show windows, and does not stop on errors: a run that cannot be read or analyzed is
reported with the results, so one bad run does not stop a batch. (The reader classes still
print their own messages.)

Each run is read from the folder the catalog records for it (db_reader.load_abr4_run) and
analyzed with the existing plot_data.analyze_one_subject_run, with the threshold criterion
(x the baseline SD) from the member's click_threshold_factor or tone_threshold_factor
(default 2.5).

P1 and N1 are picked by tracking P1 down from the highest level (peak_picking.track_p1_n1),
with the member's picker settings: min_latency_ms, p1_first_window_ms, p1_before_ms,
p1_after_ms and p1_noise_factor (db_reader.READER_DEFAULTS where not set). These picks give
the P1 and N1 latencies and the P1-N1 amplitude. The threshold is still the one
analyze_one_subject_run finds (from the P-P amplitude in a fixed window).

Each click run's polarity is checked (peak_picking.check_polarity, after the member's invert
setting, from min_latency_ms over p1_first_window_ms) and saved in runs.polarity_flag; a run
that looks upside down is also reported as a problem. Tone runs are not checked. Excluded
members are analyzed and kept in the results, marked "excluded"; summary plots leave them
out.

Only ABR4 runs are analyzed for now: pyabr3 runs (.p files) are not read yet.
"""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from abrplotting import abr_analyzer
from abrplotting.db_reader import load_abr4_run, make_reader
from abrplotting.peak_picking import PeakTrack, check_polarity, track_p1_n1
from abrplotting.plot_data import PData

RESULT_COLUMNS: tuple[str, ...] = (
    "dataset", "subject", "animal_id", "group", "strain", "sex", "age_days", "excluded",
    "exclude_reason", "run", "frequency_hz", "spl", "wave1_pn_uv", "threshold_db",
    "p1_latency_ms", "n1_latency_ms", "p1n1_uv",
)  # fmt: skip
# the analysis mode of plot_data.analyze_one_subject_run for each stimulus in the catalog
MODES: dict[str, str] = {"click": "clicks", "tone": "tones"}


@dataclass
class LevelSeries:
    """The waveforms and peaks of one stimulus across levels (a click run, or one frequency
    of a tone run), for plots."""

    subject: str  # the subject folder name
    run: str
    frequency_hz: float | None  # None for clicks
    group: str | None
    excluded: bool
    exclude_reason: str | None
    spls: np.ndarray  # dB SPL, one per waveform
    t_ms: np.ndarray  # time base, ms
    waves_uv: np.ndarray  # filtered waveforms, µV, one row per level
    threshold_db: float
    p1_ms: np.ndarray  # P1 latency at each level, tracked (NaN where not found)
    n1_ms: np.ndarray  # N1 latency at each level
    p1n1_uv: np.ndarray  # P1 - N1 amplitude at each level, µV


def analyze_dataset(
    connection: sqlite3.Connection,
    dataset: str,
    root_paths: dict[str, Path],
    csv_folder: Path,
    stimulus: str = "click",
    progress: Callable[[str], None] | None = None,
    session_ids: list[int] | None = None,
) -> tuple[pd.DataFrame, list[LevelSeries], list[tuple[str, str, str]]]:
    """Run the analysis of one stimulus type for every member of a dataset.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    dataset : str
        the dataset name
    root_paths : dict[str, Path]
        data root name -> where it is mounted (from scan_data.load_data_roots)
    csv_folder : Path
        where the waveform CSV of each run is written (created if needed)
    stimulus : str, optional
        "click" or "tone", by default "click"
    progress : Callable[[str], None] | None, optional
        called with the subject folder name before each member is analyzed
    session_ids : list[int] | None, optional
        analyze only these members (e.g. one subject after its settings changed); by
        default all

    Returns
    -------
    tuple[pd.DataFrame, list[LevelSeries], list[tuple[str, str, str]]]
        the results, one row per subject, run, frequency (tones) and level (RESULT_COLUMNS);
        the waveforms of each run (and frequency); and (subject, run, problem) for what
        could not be analyzed
    """
    Path(csv_folder).mkdir(parents=True, exist_ok=True)
    members: list[sqlite3.Row] = connection.execute(
        "SELECT m.session_id, m.group_name, m.exclude, m.exclude_reason, s.data_root, "
        "s.data_directory, s.age_days, j.animal_identifier, j.strain, j.sex "
        "FROM dataset_members m JOIN datasets d USING (dataset_id) "
        "JOIN sessions s USING (session_id) LEFT JOIN subjects j USING (subject_id) "
        "WHERE d.name = ? ORDER BY s.data_directory, s.date",
        (dataset,),
    ).fetchall()
    if session_ids is not None:
        members = [member for member in members if member["session_id"] in session_ids]
    rows: list[dict] = []
    series: list[LevelSeries] = []
    problems: list[tuple[str, str, str]] = []
    for member in members:
        subject: str = Path(member["data_directory"]).name
        if progress is not None:
            progress(subject)
        runs: list[sqlite3.Row] = connection.execute(
            "SELECT run_name, folder FROM runs WHERE session_id = ? AND stimulus = ? "
            "AND program = 'ABR4' AND include = 1 ORDER BY run_name",
            (member["session_id"], stimulus),
        ).fetchall()
        if len(runs) == 0:
            problems.append((subject, "", f"no ABR4 {stimulus:s} runs"))
            continue
        reader = make_reader(connection, dataset, member["session_id"], root_paths)
        params: dict[str, object] = reader.analysis_params
        subject_folder: Path = Path(root_paths[member["data_root"]], member["data_directory"])
        for run in runs:
            try:
                load_abr4_run(
                    reader, Path(subject_folder, run["folder"]), run["run_name"], stimulus
                )
            except Exception as err:  # report and go on to the next run
                problems.append(
                    (subject, run["run_name"], f"not read: {type(err).__name__}: {err!s}")
                )
                continue
            if stimulus == "click":
                levels: dict = {None: reader.clickdata[run["run_name"]]}
            else:
                levels = dict(sorted(reader.tonemapdata[run["run_name"]].items()))
            for frequency, data in levels.items():
                try:
                    result: dict = PData().analyze_one_subject_run(
                        reader,
                        run["run_name"],
                        mode=MODES[stimulus],
                        analyzer=abr_analyzer.Analyzer(sample_frequency=reader.sample_freq),
                        freq=frequency,
                        csv_folder=csv_folder,
                        threshold_factor=float(params[f"{stimulus:s}_threshold_factor"]),
                    )
                except Exception as err:  # report and go on
                    where: str = run["run_name"] if frequency is None else (
                        f"{run['run_name']:s} {frequency:.0f} Hz"
                    )  # fmt: skip
                    problems.append(
                        (subject, where, f"not analyzed: {type(err).__name__}: {err!s}")
                    )
                    continue
                t_ms: np.ndarray = np.asarray(result["t"])
                waves_uv: np.ndarray = np.asarray(result["waves"]) * 1e6
                spls: np.ndarray = np.asarray(data["spls"], dtype=float)
                track: PeakTrack = track_p1_n1(
                    t_ms,
                    waves_uv,
                    spls,
                    float(params["min_latency_ms"]),
                    first_window_ms=float(params["p1_first_window_ms"]),
                    before_ms=float(params["p1_before_ms"]),
                    after_ms=float(params["p1_after_ms"]),
                    noise_factor=float(params["p1_noise_factor"]),
                )
                one: LevelSeries = LevelSeries(
                    subject=subject,
                    run=run["run_name"],
                    frequency_hz=frequency,
                    group=member["group_name"],
                    excluded=bool(member["exclude"]),
                    exclude_reason=member["exclude_reason"],
                    spls=spls,
                    t_ms=t_ms,
                    waves_uv=waves_uv,
                    threshold_db=float(result["thr_spl"]),
                    p1_ms=track.p1_ms,
                    n1_ms=track.n1_ms,
                    p1n1_uv=track.p1n1_uv,
                )
                series.append(one)
                if stimulus == "click":
                    reversed_polarity: bool = check_polarity(
                        t_ms,
                        waves_uv,
                        spls,
                        float(params["min_latency_ms"]),
                        first_window_ms=float(params["p1_first_window_ms"]),
                    )
                    connection.execute(
                        "UPDATE runs SET polarity_flag = ? WHERE session_id = ? "
                        "AND run_name = ? AND folder = ?",
                        (int(reversed_polarity), member["session_id"], run["run_name"],
                         run["folder"]),
                    )  # fmt: skip
                    if reversed_polarity:
                        problems.append(
                            (subject, run["run_name"], "possible reversed polarity: the first "
                             "large deflection is negative")
                        )  # fmt: skip
                rows.extend(result_rows(result, one, member, dataset))
    connection.commit()
    return pd.DataFrame(rows, columns=list(RESULT_COLUMNS)), series, problems


def result_rows(result: dict, one: LevelSeries, member: sqlite3.Row, dataset: str) -> list[dict]:
    """The result rows (RESULT_COLUMNS) of one analyzed run (or frequency), one per level.

    Parameters
    ----------
    result : dict
        from plot_data.analyze_one_subject_run
    one : LevelSeries
        the series of the same result, with the tracked picks
    member : sqlite3.Row
        the member's row (subject details, group and exclusion)
    dataset : str
        the dataset name

    Returns
    -------
    list[dict]
        one row per level with a P-N amplitude
    """
    rows: list[dict] = []
    for j, spl in enumerate(result["spls"]):
        # the tracked picks are per waveform; result["spls"] may drop levels without a P-N
        k: int = int(np.flatnonzero(one.spls == spl)[0])
        rows.append(
            {
                "dataset": dataset,
                "subject": one.subject,
                "animal_id": member["animal_identifier"],
                "group": member["group_name"],
                "strain": member["strain"],
                "sex": member["sex"],
                "age_days": member["age_days"],
                "excluded": one.excluded,
                "exclude_reason": one.exclude_reason,
                "run": one.run,
                "frequency_hz": one.frequency_hz,
                "spl": float(spl),
                "wave1_pn_uv": float(result["Analyzer"].ppio[j] * 1e6),
                "threshold_db": one.threshold_db,
                "p1_latency_ms": float(one.p1_ms[k]),
                "n1_latency_ms": float(one.n1_ms[k]),
                "p1n1_uv": float(one.p1n1_uv[k]),
            }
        )
    return rows
