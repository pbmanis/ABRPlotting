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

P1 and N1 are found with the dataset's analysis method (datasets.analysis_method,
detectors.detect): the P1/N1 tracker, described here, or ABRA (detectors.abra), which also
gives waves II-V and a threshold of its own (threshold_ml_db). Each method's analysis is
saved beside the others (analyses.method). The tracker tracks P1 down from the highest level
(peak_picking.track_p1_n1),
with the member's picker settings: min_latency_ms, p1_first_window_ms, p1_before_ms,
p1_after_ms and p1_noise_factor (db_reader.READER_DEFAULTS where not set). These picks give
the P1 and N1 latencies and the P1-N1 amplitude. Two thresholds are reported:
threshold_db, the one analyze_one_subject_run finds (from the P-P amplitude in a fixed
window), and two from the tracked P1-N1 amplitudes (peak_picking.p1n1_threshold):
threshold_p1n1_db, where a Hill fit crosses the threshold factor x the baseline SD (flagged
in threshold_p1n1_at_or_below when the crossing is below the lowest level tested), and
threshold_tracked_db, the lowest level whose tracked P1-N1 reaches it (more conservative).

Each click run's polarity is checked (peak_picking.check_polarity, after the member's invert
setting, from min_latency_ms over p1_first_window_ms) and saved in runs.polarity_flag; a run
that looks upside down is also reported as a problem. Tone runs are not checked. Excluded
members are analyzed and kept in the results, marked "excluded"; summary plots leave them
out. Runs excluded by hand (database.set_exclusion) are also analyzed and kept, marked
"run_excluded" with the reason, and summary plots leave them out too. Traces (levels)
excluded by hand are left out of the P1/N1 picks and the P1-N1 thresholds; their rows are
marked "trace_excluded" and summary plots leave them out.

ABR4 runs (text files) and pyabr3 runs (.p files) are both analyzed (RUN_TYPES): clicks
from either program, and tones from ABR4 tone runs and pyabr3 interleaved plateau runs. An
interleaved plateau run is merged with its Interleaved_plateau_High runs when it is read
(db_reader.load_pyabr3_run), so the High runs are not analyzed on their own.

Given a cache folder, analyze_dataset saves each member's analysis: thresholds and picks in
the catalog (analyses, analysis_results), waveforms in the cache folder
(<results_root>/<dataset>/cache). load_analysis reads it back without re-analyzing; a member
whose parameters or trace exclusions have changed since, or whose waveforms are missing, is
stale (stale_sessions). Run and member exclusions, groups and subject details are read from
the catalog when loading, so changing them does not make an analysis stale.

With the average_repeats parameter set, a member's repeated runs at each frequency are
averaged (average_runs, weighted by the sweeps at each level) when it is analyzed or loaded;
the average (run AVERAGE_RUN) is picked and thresholded like a run, and replaces the runs in
it ("in_average") in the summaries. Averages are not saved, so average_repeats does not make
an analysis stale.
"""

import hashlib
import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from abrplotting import abr_analyzer
from abrplotting.database import active_exclusions, resolve_params, run_param
from abrplotting.db_reader import READER_DEFAULTS, load_abr4_run, load_pyabr3_run, make_reader
from abrplotting.detectors import METHOD_PARAMETERS, Detection, detect
from abrplotting.peak_picking import check_polarity
from abrplotting.plot_data import PData
from abrplotting.version import get_version_string

RESULT_COLUMNS: tuple[str, ...] = (
    "dataset", "subject", "animal_id", "group", "strain", "sex", "age_days", "excluded",
    "exclude_reason", "run", "run_excluded", "run_exclude_reason", "in_average",
    "frequency_hz", "spl",
    "trace_excluded", "wave1_pn_uv", "threshold_db", "p1_latency_ms", "n1_latency_ms",
    "p1n1_uv", "threshold_p1n1_db",
    "threshold_p1n1_at_or_below", "threshold_tracked_db", "method", "threshold_ml_db",
)  # fmt: skip
# the analysis mode of plot_data.analyze_one_subject_run for each stimulus in the catalog
MODES: dict[str, str] = {"click": "clicks", "tone": "tones"}
# the catalog runs analyzed for each stimulus: (runs.stimulus, runs.program)
RUN_TYPES: dict[str, tuple[tuple[str, str], ...]] = {
    "click": (("click", "ABR4"), ("click", "pyabr3")),
    "tone": (("tone", "ABR4"), ("interleaved_plateau", "pyabr3")),
}
HIGH_FOLDER: str = "interleaved_plateau_high"  # High runs are merged into their main run
AVERAGE_RUN: str = "average"  # the run name of a member's average of its runs (average_runs)
# bump when saved analyses must be made again (2: the sweeps at each level are saved;
# 3: times are measured from each run's latency reference; 4: the analysis method)
ANALYSIS_FORMAT: int = 4
# the members of a dataset (name), with their subject details, group and exclusion
MEMBERS_SQL: str = (
    "SELECT m.dataset_id, d.analysis_method, m.session_id, m.group_name, m.exclude, "
    "m.exclude_reason, "
    "s.data_root, s.data_directory, s.age_days, j.animal_identifier, j.strain, j.sex "
    "FROM dataset_members m JOIN datasets d USING (dataset_id) "
    "JOIN sessions s USING (session_id) LEFT JOIN subjects j USING (subject_id) "
    "WHERE d.name = ? ORDER BY s.data_directory, s.date"
)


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
    threshold_p1n1_db: float = np.nan  # from the P1-N1 amplitudes (p1n1_threshold)
    threshold_p1n1_at_or_below: bool = False  # True if below the lowest level tested
    threshold_tracked_db: float = np.nan  # lowest level whose tracked P1-N1 reaches criterion
    run_excluded: bool = False  # the run was excluded by hand (database.exclusions)
    run_exclude_reason: str | None = None
    run_id: int | None = None  # the catalog's runs.run_id
    excluded_levels: np.ndarray | None = None  # True for each trace excluded by hand
    wave1_pn_uv: np.ndarray | None = None  # analyze_one_subject_run's P-N, µV (NaN: none)
    sweeps: np.ndarray | None = None  # the sweeps averaged at each level
    in_average: bool = False  # averaged with the member's other runs (average_runs)
    latency_reference_ms: float = np.nan  # the stimulus onset in the trace; t_ms is from it
    min_latency_ms: float = np.nan  # the member's Minimum Latency (ms from the reference)
    method: str = "tracker"  # the detection method (detectors.METHODS)
    threshold_ml_db: float = np.nan  # the method's own threshold (ABRA's network), if any
    extra: dict | None = None  # the method's other output (ABRA: waves I-V, troughs)


def analyze_dataset(
    connection: sqlite3.Connection,
    dataset: str,
    root_paths: dict[str, Path],
    csv_folder: Path,
    stimulus: str = "click",
    progress: Callable[[str], None] | None = None,
    session_ids: list[int] | None = None,
    cache_folder: Path | None = None,
) -> tuple[pd.DataFrame, list[LevelSeries], list[tuple[str, str, str]]]:
    """Run the analysis of one stimulus type for every member of a dataset.

    With a cache_folder, each member's analysis is saved (save_analysis), replacing the one
    saved before.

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
    cache_folder : Path | None, optional
        where the waveforms are saved, <results_root>/<dataset>/cache; by default None (the
        analysis is not saved)

    Returns
    -------
    tuple[pd.DataFrame, list[LevelSeries], list[tuple[str, str, str]]]
        the results, one row per subject, run, frequency (tones) and level (RESULT_COLUMNS);
        the waveforms of each run (and frequency); and (subject, run, problem) for what
        could not be analyzed
    """
    Path(csv_folder).mkdir(parents=True, exist_ok=True)
    members: list[sqlite3.Row] = connection.execute(MEMBERS_SQL, (dataset,)).fetchall()
    if session_ids is not None:
        members = [member for member in members if member["session_id"] in session_ids]
    rows: list[dict] = []
    series: list[LevelSeries] = []
    problems: list[tuple[str, str, str]] = []
    for member in members:
        subject: str = Path(member["data_directory"]).name
        if progress is not None:
            progress(subject)
        # this member's series and problems, to save
        first_series: int = len(series)
        first_problem: int = len(problems)
        runs: list[sqlite3.Row] = [
            run
            for run_stimulus, program in RUN_TYPES[stimulus]
            for run in connection.execute(
                "SELECT run_id, run_name, folder, program FROM runs WHERE session_id = ? "
                "AND stimulus = ? AND program = ? AND include = 1 ORDER BY run_name",
                (member["session_id"], run_stimulus, program),
            )
            if not run["folder"].lower().startswith(HIGH_FOLDER)
        ]
        if len(runs) == 0:
            problems.append((subject, "", f"no {stimulus:s} runs"))
            if cache_folder is not None:
                save_analysis(
                    connection, member["dataset_id"], member["session_id"], stimulus,
                    [], problems[first_problem:], cache_folder, member["analysis_method"],
                )  # fmt: skip
            continue
        # whole runs excluded by hand: run_id -> reason
        excluded_runs: dict[int, str] = {
            row["run_id"]: row["reason"]
            for row in active_exclusions(connection, member["session_id"])
            if row["level_db"] is None
        }
        # traces excluded by hand: (run_id, frequency_hz) -> levels
        excluded_traces: dict[tuple[int, float | None], list[float]] = {}
        for row in active_exclusions(connection, member["session_id"]):
            if row["level_db"] is not None:
                key: tuple[int, float | None] = (row["run_id"], row["frequency_hz"])
                excluded_traces.setdefault(key, []).append(row["level_db"])
        subject_folder: Path = Path(root_paths[member["data_root"]], member["data_directory"])
        if not subject_folder.is_dir():  # e.g. the data volume is not mounted: keep the saved
            problems.append((subject, "", f"data folder not found: {subject_folder!s}"))
            continue
        reader = make_reader(connection, dataset, member["session_id"], root_paths)
        params: dict[str, object] = reader.analysis_params
        method: str = member["analysis_method"]
        if method == "abra" and not params["abra_filter"]:  # ABRA on the unfiltered traces
            reader.hpf, reader.lpf = None, None
        for run in runs:
            load: Callable = load_abr4_run if run["program"] == "ABR4" else load_pyabr3_run
            try:
                note: str | None = load(
                    reader, Path(subject_folder, run["folder"]), run["run_name"], stimulus
                )
            except KeyError:  # load_abr4_run: the run has no -SPL.txt (or, tones, -kHz.txt)
                missing: str = "-SPL.txt" if stimulus == "click" else "-SPL.txt or -kHz.txt"
                problems.append(
                    (
                        subject,
                        run["run_name"],
                        f"not read: no {missing:s} file in {run['folder']!r}",
                    )
                )
                continue
            except Exception as err:  # report and go on to the next run
                problems.append(
                    (subject, run["run_name"], f"not read: {type(err).__name__}: {err!s}")
                )
                continue
            if note is not None:  # e.g. a pyabr3 run stopped early: analyzed, but noted
                problems.append((subject, run["run_name"], note))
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
                # times are measured from the run's latency reference: set for the run, else
                # for its session, subject or dataset, else the onset in the run's data
                reference_ms: float = float(
                    next(
                        value
                        for value in (
                            run_param(connection, run["run_id"], "latency_reference_ms"),
                            params.get("latency_reference_ms"),
                            data["onset_ms"],
                        )
                        if value is not None
                    )
                )
                # bug fixed 2026-12-15: times were from the start of the trace
                # t_ms: np.ndarray = np.asarray(result["t"])
                t_ms: np.ndarray = np.asarray(result["t"]) - reference_ms
                waves_uv: np.ndarray = np.asarray(result["waves"]) * 1e6
                spls: np.ndarray = np.asarray(data["spls"], dtype=float)
                # the P-N of analyze_one_subject_run at each level; result["spls"] may drop
                # levels without one
                wave1_pn_uv: np.ndarray = np.full(len(spls), np.nan)
                for j, spl in enumerate(result["spls"]):
                    wave1_pn_uv[np.flatnonzero(spls == spl)[0]] = (
                        result["Analyzer"].ppio[j] * 1e6
                    )  # fmt: skip
                # traces excluded by hand are left out of the picks and the thresholds
                excluded_levels: np.ndarray = np.isin(
                    spls, excluded_traces.get((run["run_id"], frequency), [])
                )
                sweeps: np.ndarray = np.asarray(data["sweeps"], dtype=float)
                # bug fixed 2026-12-15: levels with no data in the file (ABR4 leaves them
                # empty, e.g. levels a tone could not reach) were analyzed as traces: all NaN,
                # they crashed ABRA and gave the tracker a NaN criterion (a "threshold" where
                # nothing was recorded). They are left out as not recorded, and reported; a
                # series with no data at all is left out of the analysis.
                where = run["run_name"] if frequency is None else (
                    f"{run['run_name']:s} {frequency:.0f} Hz"
                )  # fmt: skip
                recorded: np.ndarray = np.all(np.isfinite(waves_uv), axis=1)
                if not np.any(recorded):
                    problems.append((subject, where, "no data at any level: left out"))
                    continue
                if not np.all(recorded):
                    missing_db: str = ", ".join(f"{spl:.0f}" for spl in spls[~recorded])
                    problems.append((subject, where, f"no data at {missing_db:s} dB: left out"))
                    waves_uv, spls = waves_uv[recorded], spls[recorded]
                    wave1_pn_uv, excluded_levels = wave1_pn_uv[recorded], excluded_levels[recorded]
                    sweeps = sweeps[recorded]
                # bug fixed 2026-12-15: one method; the dataset's method finds the peaks
                # p1_ms, n1_ms, p1n1_uv, threshold_p1n1, at_or_below, threshold_tracked = (
                #     pick_thresholds(t_ms, waves_uv, spls, excluded_levels, params, stimulus)
                # )
                try:
                    found: Detection = detect(
                        method, t_ms, waves_uv, spls, excluded_levels, params, stimulus
                    )
                # bug fixed 2026-12-15: any other error in a method stopped the whole analysis;
                # it is reported for the series, and the analysis goes on
                # except (ImportError, FileNotFoundError) as err:  # ABRA not installed
                #     problems.append((subject, run["run_name"], f"not analyzed: {err!s}"))
                #     continue
                except Exception as err:  # e.g. ABRA not installed: report and go on
                    problems.append(
                        (subject, where, f"not analyzed: {type(err).__name__}: {err!s}")
                    )
                    continue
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
                    p1_ms=found.p1_ms,
                    n1_ms=found.n1_ms,
                    p1n1_uv=found.p1n1_uv,
                    threshold_p1n1_db=found.threshold_p1n1_db,
                    threshold_p1n1_at_or_below=found.threshold_p1n1_at_or_below,
                    threshold_tracked_db=found.threshold_tracked_db,
                    run_excluded=run["run_id"] in excluded_runs,
                    run_exclude_reason=excluded_runs.get(run["run_id"]),
                    run_id=run["run_id"],
                    excluded_levels=excluded_levels,
                    wave1_pn_uv=wave1_pn_uv,
                    sweeps=sweeps,
                    latency_reference_ms=reference_ms,
                    min_latency_ms=float(params["min_latency_ms"]),
                    method=method,
                    threshold_ml_db=found.threshold_ml_db,
                    extra=found.extra,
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
        if cache_folder is not None:
            save_analysis(
                connection, member["dataset_id"], member["session_id"], stimulus,
                series[first_series:], problems[first_problem:], cache_folder, method,
            )  # fmt: skip
        if params["average_repeats"]:  # averages are made, not saved
            averages, average_problems = average_runs(
                series[first_series:], params, stimulus, method
            )
            series.extend(averages)
            problems.extend(average_problems)
        for one in series[first_series:]:
            rows.extend(series_rows(one, member, dataset))
    connection.commit()
    return pd.DataFrame(rows, columns=list(RESULT_COLUMNS)), series, problems


def average_runs(
    series: list[LevelSeries], params: dict[str, object], stimulus: str, method: str = "tracker"
) -> tuple[list[LevelSeries], list[tuple[str, str, str]]]:
    """Average one member's repeated runs at each frequency (each click run, for clicks).

    At each level, the traces of the runs not excluded by hand that have it, and are not
    excluded there, are averaged, weighted by their sweeps, so that the average is that of
    all their sweeps; a level in one run only is that run's trace. The average is picked and
    thresholded as a run is (detectors.detect, with the method); it has no threshold_db or
    wave1_pn_uv. The
    runs averaged are marked in_average. Runs whose time bases differ are not averaged.

    Parameters
    ----------
    series : list[LevelSeries]
        the member's series, from analyze_dataset or load_analysis
    params : dict[str, object]
        the member's resolved parameters
    stimulus : str
        "click" or "tone"
    method : str, optional
        the detection method (detectors.METHODS), by default "tracker"

    Returns
    -------
    tuple[list[LevelSeries], list[tuple[str, str, str]]]
        an average (run AVERAGE_RUN) for each frequency with two or more runs, and
        (subject, AVERAGE_RUN, problem) for each frequency whose runs were not averaged
    """
    by_frequency: dict[float | None, list[LevelSeries]] = {}
    for one in series:
        if not one.run_excluded and one.run != AVERAGE_RUN:
            by_frequency.setdefault(one.frequency_hz, []).append(one)
    averages: list[LevelSeries] = []
    problems: list[tuple[str, str, str]] = []
    for frequency, runs in by_frequency.items():
        if len(runs) < 2:
            continue
        first: LevelSeries = runs[0]
        if any(
            len(one.t_ms) != len(first.t_ms) or not np.allclose(one.t_ms, first.t_ms)
            for one in runs[1:]
        ):
            where: str = "" if frequency is None else f" at {frequency:.0f} Hz"
            problems.append(
                (first.subject, AVERAGE_RUN,
                 f"runs{where:s} have different time bases: not averaged")
            )  # fmt: skip
            continue
        spls: np.ndarray = np.unique(np.concatenate([one.spls for one in runs]))
        waves_uv: np.ndarray = np.zeros((len(spls), len(first.t_ms)))
        sweeps: np.ndarray = np.zeros(len(spls))
        for one in runs:
            for k, spl in enumerate(one.spls):
                if one.excluded_levels is not None and one.excluded_levels[k]:
                    continue
                j: int = int(np.searchsorted(spls, spl))
                waves_uv[j] += one.sweeps[k] * one.waves_uv[k]
                sweeps[j] += one.sweeps[k]
        kept: np.ndarray = sweeps > 0  # levels with a trace not excluded
        if not np.any(kept):
            continue
        for one in runs:
            one.in_average = True
        spls, waves_uv, sweeps = spls[kept], waves_uv[kept] / sweeps[kept, None], sweeps[kept]
        found: Detection = detect(
            method, first.t_ms, waves_uv, spls, np.zeros(len(spls), dtype=bool), params, stimulus
        )
        averages.append(
            LevelSeries(
                subject=first.subject, run=AVERAGE_RUN, frequency_hz=frequency,
                group=first.group, excluded=first.excluded, exclude_reason=first.exclude_reason,
                spls=spls, t_ms=first.t_ms, waves_uv=waves_uv, threshold_db=np.nan,
                p1_ms=found.p1_ms, n1_ms=found.n1_ms, p1n1_uv=found.p1n1_uv,
                threshold_p1n1_db=found.threshold_p1n1_db,
                threshold_p1n1_at_or_below=found.threshold_p1n1_at_or_below,
                threshold_tracked_db=found.threshold_tracked_db,
                excluded_levels=np.zeros(len(spls), dtype=bool),
                wave1_pn_uv=np.full(len(spls), np.nan), sweeps=sweeps,
                latency_reference_ms=first.latency_reference_ms,
                min_latency_ms=first.min_latency_ms,
                method=method, threshold_ml_db=found.threshold_ml_db, extra=found.extra,
            )
        )  # fmt: skip
    return averages, problems


def series_rows(one: LevelSeries, member: sqlite3.Row, dataset: str) -> list[dict]:
    """The result rows (RESULT_COLUMNS) of one analyzed run (or frequency), one per level with
    a P-N amplitude from analyze_one_subject_run (one.wave1_pn_uv). An average (AVERAGE_RUN)
    has a row at every level.

    Parameters
    ----------
    one : LevelSeries
        the series, with the tracked picks and wave1_pn_uv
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
    for k, spl in enumerate(one.spls):
        if one.run != AVERAGE_RUN and not np.isfinite(one.wave1_pn_uv[k]):
            continue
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
                "run_excluded": one.run_excluded,
                "run_exclude_reason": one.run_exclude_reason,
                "in_average": one.in_average,
                "frequency_hz": one.frequency_hz,
                "spl": float(spl),
                "trace_excluded": bool(one.excluded_levels[k]),
                "wave1_pn_uv": float(one.wave1_pn_uv[k]),
                "threshold_db": one.threshold_db,
                "p1_latency_ms": float(one.p1_ms[k]),
                "n1_latency_ms": float(one.n1_ms[k]),
                "p1n1_uv": float(one.p1n1_uv[k]),
                "threshold_p1n1_db": one.threshold_p1n1_db,
                "threshold_p1n1_at_or_below": one.threshold_p1n1_at_or_below,
                "threshold_tracked_db": one.threshold_tracked_db,
                "method": one.method,
                "threshold_ml_db": one.threshold_ml_db,
            }
        )
    return rows


def json_values(values: np.ndarray) -> str:
    """A per-level array as JSON text, null where it is NaN (for analysis_results).

    Parameters
    ----------
    values : np.ndarray
        one value per level

    Returns
    -------
    str
        the JSON list
    """
    return json.dumps([float(v) if np.isfinite(v) else None for v in np.asarray(values, float)])


def analysis_hashes(
    connection: sqlite3.Connection,
    dataset_id: int,
    session_id: int,
    stimulus: str,
    method: str = "tracker",
) -> tuple[str, str]:
    """What a member's analysis depends on, as hashes, to tell when a saved one is stale.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    dataset_id : int
        the dataset
    session_id : int
        the member's session
    stimulus : str
        "click" or "tone"
    method : str, optional
        the detection method (detectors.METHODS), by default "tracker"; the parameters of
        the other methods are left out

    Returns
    -------
    tuple[str, str]
        the hash of the stimulus with the member's resolved analysis parameters (and the
        reader's defaults, and any parameters set for its runs), and the hash of its trace
        exclusions. Run exclusions are not
        included: they are applied when an analysis is loaded. Nor is average_repeats:
        averages are made when an analysis is loaded. ANALYSIS_FORMAT is included
    """
    # bug fixed 2026-12-15: speaker_distance_cm (schema 8) is shown for reference, not used
    # by the analysis, so setting it must not make every saved analysis stale
    # params: list = sorted(
    #     (name, value)
    #     for name, (value, _) in resolve_params(connection, session_id, dataset_id).items()
    #     if name != "average_repeats"
    # )
    others: tuple[str, ...] = tuple(
        prefix for name, prefix in METHOD_PARAMETERS.items() if name != method
    )  # the prefixes of the parameters of the other methods
    params: list = sorted(
        (name, value)
        for name, (value, _) in resolve_params(connection, session_id, dataset_id).items()
        if name not in ("average_repeats", "speaker_distance_cm")
        and not (others and name.startswith(others))
    )
    # parameters set for single runs of the session (scope 'run', e.g. latency_reference_ms)
    for row in connection.execute(
        "SELECT p.* FROM analysis_params p JOIN runs r ON p.scope_id = r.run_id "
        "WHERE p.scope = 'run' AND r.session_id = ? ORDER BY r.run_id",
        (session_id,),
    ):
        set_here: list = sorted(
            (name, row[name])
            for name in row.keys()  # noqa: SIM118 (iterating a Row gives its values)
            if name not in ("param_id", "scope", "scope_id") and row[name] is not None
        )
        if len(set_here) > 0:
            params.append((f"run {row['scope_id']:d}", set_here))
    traces: list[tuple] = [
        tuple(row)
        for row in connection.execute(
            "SELECT e.run_id, e.frequency_hz, e.level_db FROM exclusions e JOIN runs r "
            "USING (run_id) WHERE r.session_id = ? AND e.restored_at IS NULL "
            "AND e.level_db IS NOT NULL ORDER BY 1, 2, 3",
            (session_id,),
        )
    ]
    return (
        hashlib.sha1(
            json.dumps(
                [ANALYSIS_FORMAT, stimulus, method, params, READER_DEFAULTS], default=str
            ).encode()
        ).hexdigest(),
        hashlib.sha1(json.dumps(traces).encode()).hexdigest(),
    )


def save_analysis(
    connection: sqlite3.Connection,
    dataset_id: int,
    session_id: int,
    stimulus: str,
    series: list[LevelSeries],
    problems: list[tuple[str, str, str]],
    cache_folder: Path,
    method: str = "tracker",
) -> None:
    """Save one member's analysis, replacing the one saved before with the same method:
    thresholds and picks in analyses and analysis_results, the waveforms of each series in
    the cache folder (one .npz file per run, frequency and method, written over the old
    one). The analyses of other methods are kept. Not committed.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    dataset_id : int
        the dataset
    session_id : int
        the member's session
    stimulus : str
        "click" or "tone"
    series : list[LevelSeries]
        the member's series, from analyze_dataset
    problems : list[tuple[str, str, str]]
        the member's (subject, run, problem)
    cache_folder : Path
        <results_root>/<dataset>/cache
    method : str, optional
        the detection method (detectors.METHODS), by default "tracker"
    """
    params_hash, exclusions_hash = analysis_hashes(
        connection, dataset_id, session_id, stimulus, method
    )
    series = [one for one in series if one.run != AVERAGE_RUN]  # averages are made, not saved
    connection.execute(
        "DELETE FROM analyses WHERE dataset_id = ? AND session_id = ? AND stimulus = ? "
        "AND method = ?",
        (dataset_id, session_id, stimulus, method),
    )
    analysis_id: int = connection.execute(
        "INSERT INTO analyses (dataset_id, session_id, stimulus, method, params_hash, "
        "exclusions_hash, problems, program_version, analyzed_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            dataset_id, session_id, stimulus, method, params_hash, exclusions_hash,
            json.dumps([[run, problem] for _, run, problem in problems]),
            get_version_string(), datetime.now().isoformat(timespec="seconds"),
        ),
    ).lastrowid  # fmt: skip
    Path(cache_folder).mkdir(parents=True, exist_ok=True)
    for one in series:
        where: str = "click" if one.frequency_hz is None else f"{one.frequency_hz:.0f}"
        cache_file: str = f"{one.subject:s}__{one.run:s}__{where:s}__{method:s}.npz"
        np.savez(Path(cache_folder, cache_file), t_ms=one.t_ms, waves_uv=one.waves_uv)
        connection.execute(
            "INSERT INTO analysis_results (analysis_id, run_id, frequency_hz, cache_file, "
            "threshold_db, threshold_p1n1_db, threshold_p1n1_at_or_below, threshold_tracked_db, "
            "levels_db, p1_ms, n1_ms, p1n1_uv, wave1_pn_uv, excluded_levels, sweeps, "
            "latency_reference_ms, threshold_ml_db, extra) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                analysis_id, one.run_id, one.frequency_hz, cache_file, one.threshold_db,
                one.threshold_p1n1_db, int(one.threshold_p1n1_at_or_below),
                one.threshold_tracked_db, json_values(one.spls), json_values(one.p1_ms),
                json_values(one.n1_ms), json_values(one.p1n1_uv), json_values(one.wave1_pn_uv),
                json.dumps([bool(x) for x in one.excluded_levels]), json_values(one.sweeps),
                one.latency_reference_ms,
                None if not np.isfinite(one.threshold_ml_db) else one.threshold_ml_db,
                None if one.extra is None else json.dumps(one.extra),
            ),
        )  # fmt: skip


def stale_sessions(
    connection: sqlite3.Connection, dataset: str, stimulus: str, cache_folder: Path
) -> list[int]:
    """The members whose saved analysis with the dataset's method is out of date: their
    parameters or trace exclusions have changed since (analysis_hashes), or a waveform file
    is missing from the cache.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    dataset : str
        the dataset name
    stimulus : str
        "click" or "tone"
    cache_folder : Path
        <results_root>/<dataset>/cache

    Returns
    -------
    list[int]
        their session_ids; members never analyzed are not included
    """
    stale: list[int] = []
    for saved in connection.execute(
        "SELECT a.analysis_id, a.dataset_id, a.session_id, a.method, a.params_hash, "
        "a.exclusions_hash FROM analyses a JOIN datasets d USING (dataset_id) "
        "WHERE d.name = ? AND a.stimulus = ? AND a.method = d.analysis_method",
        (dataset, stimulus),
    ).fetchall():
        hashes: tuple[str, str] = analysis_hashes(
            connection, saved["dataset_id"], saved["session_id"], stimulus, saved["method"]
        )
        missing: bool = any(
            not Path(cache_folder, row["cache_file"]).is_file()
            for row in connection.execute(
                "SELECT cache_file FROM analysis_results WHERE analysis_id = ?",
                (saved["analysis_id"],),
            )
        )
        if missing or hashes != (saved["params_hash"], saved["exclusions_hash"]):
            stale.append(saved["session_id"])
    return stale


def load_analysis(
    connection: sqlite3.Connection, dataset: str, stimulus: str, cache_folder: Path
) -> tuple[pd.DataFrame, list[LevelSeries], list[tuple[str, str, str]]]:
    """Load a dataset's saved analysis with its analysis method (datasets.analysis_method),
    as analyze_dataset returns it, without re-analyzing.

    Run and member exclusions, groups and subject details are read from the catalog now. A
    series whose waveform file is missing from the cache is left out and reported as a
    problem (its member is stale).

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    dataset : str
        the dataset name
    stimulus : str
        "click" or "tone"
    cache_folder : Path
        <results_root>/<dataset>/cache

    Returns
    -------
    tuple[pd.DataFrame, list[LevelSeries], list[tuple[str, str, str]]]
        the results, the series and the problems of the members with a saved analysis (all
        empty when none has one)
    """
    rows: list[dict] = []
    series: list[LevelSeries] = []
    problems: list[tuple[str, str, str]] = []
    for member in connection.execute(MEMBERS_SQL, (dataset,)).fetchall():
        saved: sqlite3.Row | None = connection.execute(
            "SELECT analysis_id, problems FROM analyses WHERE dataset_id = ? AND session_id = ? "
            "AND stimulus = ? AND method = ?",
            (member["dataset_id"], member["session_id"], stimulus, member["analysis_method"]),
        ).fetchone()
        if saved is None:
            continue
        subject: str = Path(member["data_directory"]).name
        problems.extend((subject, run, problem) for run, problem in json.loads(saved["problems"]))
        excluded_runs: dict[int, str] = {
            row["run_id"]: row["reason"]
            for row in active_exclusions(connection, member["session_id"])
            if row["level_db"] is None
        }
        first_series: int = len(series)
        for result in connection.execute(
            "SELECT a.*, r.run_name FROM analysis_results a JOIN runs r USING (run_id) "
            "WHERE a.analysis_id = ? ORDER BY a.rowid",
            (saved["analysis_id"],),
        ).fetchall():
            try:
                with np.load(Path(cache_folder, result["cache_file"])) as cached:
                    t_ms: np.ndarray = cached["t_ms"]
                    waves_uv: np.ndarray = cached["waves_uv"]
            except OSError:  # not found: the member is stale (stale_sessions)
                problems.append(
                    (subject, result["run_name"], "saved waveforms not found; re-analyze")
                )
                continue
            one: LevelSeries = LevelSeries(
                subject=subject,
                run=result["run_name"],
                frequency_hz=result["frequency_hz"],
                group=member["group_name"],
                excluded=bool(member["exclude"]),
                exclude_reason=member["exclude_reason"],
                spls=np.array(json.loads(result["levels_db"]), dtype=float),
                t_ms=t_ms,
                waves_uv=waves_uv,
                threshold_db=np.nan if result["threshold_db"] is None else result["threshold_db"],
                p1_ms=np.array(json.loads(result["p1_ms"]), dtype=float),
                n1_ms=np.array(json.loads(result["n1_ms"]), dtype=float),
                p1n1_uv=np.array(json.loads(result["p1n1_uv"]), dtype=float),
                threshold_p1n1_db=(
                    np.nan if result["threshold_p1n1_db"] is None else result["threshold_p1n1_db"]
                ),
                threshold_p1n1_at_or_below=bool(result["threshold_p1n1_at_or_below"]),
                threshold_tracked_db=(
                    np.nan
                    if result["threshold_tracked_db"] is None
                    else result["threshold_tracked_db"]
                ),
                run_excluded=result["run_id"] in excluded_runs,
                run_exclude_reason=excluded_runs.get(result["run_id"]),
                run_id=result["run_id"],
                excluded_levels=np.array(json.loads(result["excluded_levels"]), dtype=bool),
                wave1_pn_uv=np.array(json.loads(result["wave1_pn_uv"]), dtype=float),
                sweeps=np.array(json.loads(result["sweeps"] or "[]"), dtype=float),
                latency_reference_ms=(
                    np.nan
                    if result["latency_reference_ms"] is None
                    else result["latency_reference_ms"]
                ),
                method=member["analysis_method"],
                threshold_ml_db=(
                    np.nan if result["threshold_ml_db"] is None else result["threshold_ml_db"]
                ),
                extra=None if result["extra"] is None else json.loads(result["extra"]),
            )
            series.append(one)
        params: dict[str, object] = dict(READER_DEFAULTS)
        params.update(
            {
                name: value
                for name, (value, _) in resolve_params(
                    connection, member["session_id"], member["dataset_id"]
                ).items()
            }
        )
        for one in series[first_series:]:  # the Minimum Latency its picks were made with
            one.min_latency_ms = float(params["min_latency_ms"])
        if params["average_repeats"]:
            averages, average_problems = average_runs(
                series[first_series:], params, stimulus, member["analysis_method"]
            )
            series.extend(averages)
            problems.extend(average_problems)
        for one in series[first_series:]:
            rows.extend(series_rows(one, member, dataset))
    return pd.DataFrame(rows, columns=list(RESULT_COLUMNS)), series, problems
