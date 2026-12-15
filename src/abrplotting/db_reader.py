"""
Configure an ABR_Reader for one dataset member from the catalog database.

This takes the place of the ABR_Datasets.py entry, the coding sheet and the settings that
plotABRs and ABR_Reader.setup supply, so the existing analysis (plot_data, abr_analyzer)
runs unchanged on what the database holds.

Runs are read from the folder the catalog records for them (load_abr4_run for ABR4 text
files, load_pyabr3_run for pyabr3 .p files), not found by the reader's own search
(characterize_abr_datafiles), which looks for clicks only in Click/ and tones only in the
subject folder.

Parameters come from database.resolve_params; those set at no scope take READER_DEFAULTS,
the values ABR_Reader.setup uses.
"""

import sqlite3
from pathlib import Path

import numpy as np
from pyabr3.readers import merge_series, read_high_series, read_pyabr3_series

import abrplotting.abr_dataclasses as ABR_DC
from abrplotting.abr_funcs import ABRFuncs
from abrplotting.abr_reader import ABR_Reader
from abrplotting.database import resolve_params

# ABR_Reader.setup's filter settings, the ABR_Data defaults for invert and minlat, the
# threshold criterion (x the baseline SD) of plot_data.analyze_one_subject_run, and the
# settings of the P1/N1 picker
READER_DEFAULTS: dict[str, object] = {
    "hpf_hz": 300.0,
    "lpf_hz": 3000.0,
    "invert": 0,
    # bug fixed 2026-12-15: times are measured from the latency reference (the stimulus
    # onset, 1 ms into an ABR4 trace), so the start of the trace is -1 ms
    # "min_latency_ms": 0.0,
    "min_latency_ms": -1.0,
    "click_threshold_factor": 2.5,
    "tone_threshold_factor": 2.5,
    # the P1/N1 picker, peak_picking.track_p1_n1
    "p1_first_window_ms": 3.0,
    "p1_before_ms": 0.2,
    "p1_after_ms": 0.5,
    "p1_noise_factor": 2.5,
    # 1: average a subject's repeated runs (dataset_analysis.average_runs); off by default
    "average_repeats": 0,
    "speaker_distance_cm": 0.0,
    # ABRA's settings (ABRA.py): its filter switch, and in points of its 244-point trace
    "abra_filter": 1,
    "abra_sigma_points": 1.0,
    "abra_peak_spacing_points": 18,
    "abra_trough_spacing_points": 14,
    "abra_start_points": 6,
    "abra_n_peaks": 5,
    "abra_response_cutoff": 0.5,
}
# pyabr3 data are recorded after the amplifier; dividing by its gain gives the voltage at the
# electrodes (as pyabr3's AnalyzeABR does, amplifier_gain=1e4)
PYABR3_AMPLIFIER_GAIN: float = 1e4
# ABR4 saves a run only when it is complete, with this many sweeps at every level
ABR4_SWEEPS: int = 800
ABR4_ONSET_MS: float = 1.0  # ABR4 records 1 ms before the electrical stimulus onset
PYABR3_PRE_STIMULUS_S: float = 1e-3  # pyabr3's reader keeps this much before the stimulus
# a pyabr3 run with fewer repetitions than this fraction of its protocol's is noted
INCOMPLETE_FRACTION: float = 0.9
DEV: float = 3.0  # peak-detection deviation, as set in ABR_Reader.setup (not in the database)


def make_reader(
    connection: sqlite3.Connection, dataset: str, session_id: int, root_paths: dict[str, Path]
) -> ABR_Reader:
    """Set up an ABR_Reader for one member of a dataset, as plotABRs does from its tables.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    dataset : str
        the dataset name
    session_id : int
        the member session
    root_paths : dict[str, Path]
        data root name -> where it is mounted (from scan_data.load_data_roots)

    Returns
    -------
    ABR_Reader
        reader configured for the member, with no runs read yet (see load_abr4_run); its
        analysis_params holds the resolved parameters, with READER_DEFAULTS filled in

    Raises
    ------
    KeyError
        if the session is not a member of the dataset
    """
    member: sqlite3.Row | None = connection.execute(
        "SELECT d.dataset_id, m.group_name, s.data_root, s.data_directory, s.age_days, "
        "s.subject_id FROM dataset_members m JOIN datasets d USING (dataset_id) "
        "JOIN sessions s USING (session_id) WHERE d.name = ? AND m.session_id = ?",
        (dataset, session_id),
    ).fetchone()
    if member is None:
        raise KeyError(f"session {session_id:d} is not a member of {dataset:s}")
    params: dict[str, object] = dict(READER_DEFAULTS)
    params.update(
        {
            name: value
            for name, (value, _) in resolve_params(connection, session_id, member[0]).items()
        }
    )
    exposure: float | None = connection.execute(
        "SELECT MAX(level_db) FROM treatments WHERE subject_id = ? AND kind = 'noise exposure'",
        (member["subject_id"],),
    ).fetchone()[0]

    folder: Path = Path(root_paths[member["data_root"]], member["data_directory"])
    reader: ABR_Reader = ABR_Reader()
    reader.datapath = folder.parent
    reader.datadir = folder.name
    reader.subject = folder.name
    # sample_freq None: ABR4 runs get their rate from the run date (abr4_sample_freq)
    reader.info = ABR_DC.ABR_Data(
        directory=folder.parent,
        term="\r",
        minlat=float(params["min_latency_ms"]),
        invert=bool(params["invert"]),
        sample_freq=params.get("sample_rate_hz"),
    )
    reader.term = reader.info.term
    reader.invert = reader.info.invert
    reader.minlat = reader.info.minlat
    reader.hpf = float(params["hpf_hz"])
    reader.lpf = float(params["lpf_hz"])
    reader.dev = DEV
    reader.group = member["group_name"] or ""
    reader.age = member["age_days"]
    reader.SPL = 0.0 if exposure is None else exposure  # as setup does without an SPL column
    reader.clickmaps, reader.clickdata, reader.tonemaps, reader.tonemapdata = {}, {}, {}, {}
    reader.analysis_params = params
    return reader


def load_abr4_run(reader: ABR_Reader, folder: Path, run_name: str, stimulus: str) -> None:
    """Read one ABR4 run from its folder into the reader, as getClickData or getToneData do.

    The waveforms are read with the reader's read_dataset, so filtering, inversion, sample
    rate and the 25 ms limit are those of the reader. Every level has ABR4_SWEEPS sweeps
    ("sweeps"): ABR4 saves only complete runs. The stimulus onset in the trace ("onset_ms",
    the run's default latency reference) is ABR4_ONSET_MS.

    Parameters
    ----------
    reader : ABR_Reader
        from make_reader
    folder : Path
        the folder holding the run's files
    run_name : str
        the run's date and time, e.g. "20230124-1145"
    stimulus : str
        "click" (into reader.clickdata) or "tone" (into reader.tonemapdata, by frequency)

    Raises
    ------
    KeyError
        if the run's -SPL.txt (or, for tones, -kHz.txt) file is missing
    FileNotFoundError
        if a click run's -p or -n file is missing
    """
    abrf: ABRFuncs = ABRFuncs()
    spls: list[float] = abrf.getSPLs(folder)[run_name]
    if stimulus == "click":
        reader.clickmaps[run_name] = {"stimtype": "click", "SPLs": spls}
        waves, timebase = reader.read_dataset(
            folder, datatype="click", fnamepos=f"{run_name}-p.txt", fnameneg=f"{run_name}-n.txt"
        )
        if waves is None:
            raise FileNotFoundError(f"{folder!s}: no -p/-n files for {run_name:s}")
        # the files hold the highest level first; getClickData reverses them to match spls
        reader.clickdata[run_name] = {
            "waves": waves[::-1], "timebase": timebase, "spls": spls,
            "sweeps": [ABR4_SWEEPS] * len(spls), "onset_ms": ABR4_ONSET_MS,
        }  # fmt: skip
        return
    freqs: list[float] = abrf.getFreqs(folder)[run_name]
    reader.tonemaps[run_name] = {"stimtype": "tonepip", "Freqs": freqs, "SPLs": spls}
    reader.tonemapdata[run_name] = {}
    for freq in freqs:
        waves, timebase = reader.read_dataset(
            folder,
            datatype="tonepip",
            fnamepos=f"{run_name}-p-{freq:.3f}.txt",
            fnameneg=f"{run_name}-n-{freq:.3f}.txt",
        )
        if waves is not None:  # a frequency missing its files is left out, as in getToneData
            reader.tonemapdata[run_name][freq] = {
                "waves": waves,
                "timebase": timebase,
                "spls": spls,
                "sweeps": [ABR4_SWEEPS] * len(spls),
                "onset_ms": ABR4_ONSET_MS,
            }


def load_pyabr3_run(reader: ABR_Reader, folder: Path, run_name: str, stimulus: str) -> str | None:
    """Read one pyabr3 run into the reader, as pyabr3's AnalyzeABR.read_and_average_abr_files
    reads it, so analyze_one_subject_run can analyze it like an ABR4 run.

    The series is read and averaged by pyabr3.readers.read_pyabr3_series, filtered with the
    reader's hpf and lpf. An interleaved plateau run is merged with the
    Interleaved_plateau_High runs of its date ("average": levels in both, weighted by their
    repetitions). The data are divided by PYABR3_AMPLIFIER_GAIN to give the voltage at the
    electrodes, and inverted if the reader's invert is set. The repetitions found at each
    level are kept as "sweeps", and the stimulus onset in the trace as "onset_ms" (the run's
    default latency reference).

    Parameters
    ----------
    reader : ABR_Reader
        from make_reader
    folder : Path
        the folder holding the run's files
    run_name : str
        the run as the catalog names it: the date for clicks ("2024-11-13"), the date and
        series index for interleaved plateau runs ("2025-03-19_001")
    stimulus : str
        "click" (into reader.clickdata) or "tone" (into reader.tonemapdata, by frequency)

    Returns
    -------
    str | None
        a note when a level has fewer than INCOMPLETE_FRACTION of the repetitions the
        protocol asked for (a run stopped early), otherwise None
    """
    date, _, index = run_name.partition("_")
    series_index: int | None = int(index) if index else None
    waves, timebase, metadata = read_pyabr3_series(
        folder, date, series_index, high_pass_filter=reader.hpf, low_pass_filter=reader.lpf
    )
    if series_index is not None:  # an interleaved plateau run: merge its High runs
        high = read_high_series(
            folder, date, high_pass_filter=reader.hpf, low_pass_filter=reader.lpf
        )
        waves, timebase, metadata = merge_series((waves, timebase, metadata), high)
    waves = waves / PYABR3_AMPLIFIER_GAIN
    if reader.invert:
        waves = -waves
    t_ms: np.ndarray = np.asarray(timebase) * 1000.0  # the stimulus at 1 ms, as in ABR4 runs
    # the stimulus onset in the trace (the run's default latency reference): pyabr3's reader
    # cuts the record a whole number of samples before it, so it is a fraction of a sample
    # after PYABR3_PRE_STIMULUS_S (read_abr_file's trim, with the run's delay and rate)
    delay_s: float = float(metadata["protocol"]["stimuli"]["delay"])
    record_hz: float = float(metadata["record_frequency"])
    trimmed: int = int((delay_s - PYABR3_PRE_STIMULUS_S) * record_hz)
    onset_ms: float = (delay_s - trimmed / record_hz) * 1000.0
    spls: list[float] = list(metadata["levels"])  # ascending, the order of waves
    reader.sample_freq = float(metadata["sample_rate"])
    found: list[int] = list(metadata["reps_found"])  # per level, in the order of spls
    if stimulus == "click":
        reader.clickdata[run_name] = {
            "waves": waves[:, 0, :], "timebase": t_ms, "spls": spls, "sweeps": found,
            "onset_ms": onset_ms,
        }  # fmt: skip
    else:
        reader.tonemapdata[run_name] = {
            float(freq): {
                "waves": waves[:, k, :],
                "timebase": t_ms,
                "spls": spls,
                "sweeps": found,
                "onset_ms": onset_ms,
            }
            for k, freq in enumerate(metadata["frequencies"])
        }
    asked: int = int(metadata["nreps"])
    if min(found) < INCOMPLETE_FRACTION * asked:
        return f"incomplete: {min(found):d} to {max(found):d} of {asked:d} repetitions per level"
    return None
