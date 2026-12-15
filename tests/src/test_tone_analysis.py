"""Tests for the tone plots (abrplotting.tone_analysis) and tone analysis from the catalog."""

import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from abrplotting.click_analysis import (
    FIT_COLOR,
    RUN_COLORS,
    TRACKED_COLOR,
    StackOptions,
    stack_columns,
    time_ticks,
)
from abrplotting.database import open_database
from abrplotting.dataset_analysis import RESULT_COLUMNS, LevelSeries, analyze_dataset
from abrplotting.plot_styles import load_plot_styles
from abrplotting.scan_data import scan_root
from abrplotting.tone_analysis import plot_tone_grid, plot_tone_summary, write_tone_grids

ABR_ROOT: Path = Path("/Volumes/Pegasus_004/ManisLab_Data3/abr_data")


def tone_series(frequency: float, gain: float, subject: str = "s1") -> LevelSeries:
    """Four levels of a damped sine at 3 ms, scaled by gain; threshold 50 dB."""
    t: np.ndarray = np.arange(0.0, 12.0, 0.02)
    spls: np.ndarray = np.array([30.0, 50.0, 70.0, 90.0])
    shape: np.ndarray = np.where(t > 3.0, np.sin(2 * np.pi * (t - 3.0)) * np.exp(-(t - 3.0)), 0.0)
    return LevelSeries(
        subject=subject, run="20180109-1423", frequency_hz=frequency, group="Sham",
        excluded=False, exclude_reason=None, spls=spls, t_ms=t,
        waves_uv=np.array([gain * shape * (spl - 30.0) / 60.0 for spl in spls]),
        threshold_db=50.0, p1_ms=np.full(4, 3.25), n1_ms=np.full(4, 3.75),
        p1n1_uv=np.full(4, 1.0),
    )  # fmt: skip


def test_tone_grid_columns_and_rows() -> None:
    """Columns by frequency (lowest at the left); levels line up across columns."""
    figure: Figure = plot_tone_grid([tone_series(30000.0, 1.0), tone_series(3000.0, 4.0)])
    axes = figure.axes
    assert [ax.get_title().split("\n")[0] for ax in axes] == ["3 kHz", "30 kHz"]
    offsets: list[list[float]] = [
        [float(line.get_ydata()[0]) for line in ax.get_lines() if len(line.get_xdata()) > 10]
        for ax in axes
    ]
    assert offsets[0] == offsets[1]  # one spacing for all columns


def test_tone_grid_rows_match_levels() -> None:
    """A run without the low levels has its traces in the rows of the levels it did use."""
    partial: LevelSeries = tone_series(3000.0, 1.0)
    keep: np.ndarray = partial.spls >= 70.0
    partial.spls = partial.spls[keep]
    partial.waves_uv = partial.waves_uv[keep]
    for name in ("p1_ms", "n1_ms", "p1n1_uv"):
        setattr(partial, name, getattr(partial, name)[keep])
    figure: Figure = plot_tone_grid([partial, tone_series(30000.0, 1.0)])
    rows: list[dict[str, float]] = [
        {text.get_text(): text.get_position()[1] for text in ax.texts if text.get_text().isdigit()}
        for ax in figure.axes
    ]
    assert sorted(rows[0]) == ["70", "90"]
    assert all(rows[0][level] == rows[1][level] for level in rows[0])
    assert rows[1]["30"] < rows[1]["50"] < rows[0]["70"]


def test_write_tone_grids(tmp_path: Path) -> None:
    """One page per subject and run."""
    series: list[LevelSeries] = [
        tone_series(3000.0, 1.0),
        tone_series(10000.0, 1.0),
        tone_series(3000.0, 1.0, subject="s2"),
    ]
    path: Path = write_tone_grids(series, tmp_path / "grids.pdf")
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", path.read_bytes())) == 2


def test_tone_summary_leaves_out_excluded_runs() -> None:
    """A run excluded by hand is left out of the group means; the subject's other run stays."""
    rows: list[dict] = [
        {"subject": "s1", "group": "Sham", "excluded": False, "run": run,
         "run_excluded": run_excluded, "frequency_hz": frequency, "spl": 80.0,
         "threshold_p1n1_db": threshold, "threshold_tracked_db": threshold + 5.0}
        for run, run_excluded, threshold in (("r1", False, 40.0), ("r2", True, 80.0))
        for frequency in (4000.0, 16000.0)
    ]  # fmt: skip
    results: pd.DataFrame = pd.DataFrame(rows, columns=list(RESULT_COLUMNS))
    figure: Figure = plot_tone_summary(results, load_plot_styles(), "Reggie_NIHL")
    dashed: list = [line for line in figure.axes[0].get_lines() if line.get_linestyle() == "--"]
    assert [list(line.get_ydata()) for line in dashed] == [[45.0, 45.0]]  # r1 only


def test_tone_summary() -> None:
    """Fit and tracked thresholds vs frequency by group, in the dataset's group order;
    excluded subjects left out."""
    rows: list[dict] = []
    for subject, group, excluded in (("s1", "NE115", False), ("s2", "Sham", False),
                                     ("s3", "Sham", True)):  # fmt: skip
        for frequency, threshold in ((4000.0, 40.0), (16000.0, 30.0)):
            rows.append(
                {"subject": subject, "group": group, "excluded": excluded, "run": "r",
                 "frequency_hz": frequency, "spl": 80.0, "threshold_db": threshold,
                 "threshold_p1n1_db": threshold, "threshold_tracked_db": threshold + 5.0}
            )  # fmt: skip
    results: pd.DataFrame = pd.DataFrame(rows, columns=list(RESULT_COLUMNS))
    figure: Figure = plot_tone_summary(results, load_plot_styles(), "Reggie_NIHL")
    ax = figure.axes[0]
    labels: list[str] = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == ["Sham (n=1)", "NE115 (n=1)", "fit (mean ± SEM)", "tracked (mean)"]
    # (Reggie_NIHL group order: Sham, NE106, NE115)
    dashed: list = [line for line in ax.get_lines() if line.get_linestyle() == "--"]
    assert [float(np.mean(line.get_ydata())) for line in dashed] == [40.0, 40.0]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["4", "16"]
    assert "1 excluded subjects not shown" in figure._suptitle.get_text()


def test_tone_summary_ml_threshold() -> None:
    """With ABRA's results, its own (ML) threshold is a dotted group mean with half-filled
    symbols, in the legend; the title names the method."""
    rows: list[dict] = [
        {"subject": "s1", "group": "Sham", "excluded": False, "run": "r",
         "frequency_hz": frequency, "spl": 80.0, "threshold_p1n1_db": 40.0,
         "threshold_tracked_db": 45.0, "method": "abra", "threshold_ml_db": ml}
        for frequency, ml in ((4000.0, 30.0), (16000.0, 20.0))
    ]  # fmt: skip
    results: pd.DataFrame = pd.DataFrame(rows, columns=list(RESULT_COLUMNS))
    figure: Figure = plot_tone_summary(results, load_plot_styles(), "Reggie_NIHL")
    ax = figure.axes[0]
    dotted: list = [line for line in ax.get_lines() if line.get_linestyle() == ":"]
    assert len(dotted) == 1 and list(dotted[0].get_ydata()) == [30.0, 20.0]
    assert dotted[0].get_fillstyle() == "bottom"
    labels: list[str] = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels[-1] == "ML (mean)"
    assert "ABRA (machine learning)" in figure._suptitle.get_text()


@pytest.mark.skipif(not ABR_ROOT.is_dir(), reason="ABR data volume not mounted")
def test_tones_read_from_both_layouts(tmp_path: Path) -> None:
    """Tone runs are read from Tone/ (Reggie) and from the subject folder (2018), which the
    old reader could not find; the 2018 10 kHz threshold is recorded as found today."""
    subjects: dict[str, str] = {
        "Reggie_CBA_Age/CBA_F_N000_p18_NT": "Reggie_CBA_Age",
        "Tessa_CBA/01-09-2018_ABR_P56_F_CBA": "Tessa_CBA",
    }
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    for folder in subjects:
        scan_root(connection, "abr_data", ABR_ROOT, folder)
    for i, (folder, dataset) in enumerate(subjects.items(), start=1):
        connection.execute("INSERT INTO datasets (dataset_id, name) VALUES (?, ?)", (i, dataset))
        connection.execute(
            "INSERT INTO dataset_members (dataset_id, session_id) "
            "SELECT ?, session_id FROM sessions WHERE data_directory = ?",
            (i, folder),
        )
    found: dict[str, list[float]] = {}
    for dataset in subjects.values():
        results, series, problems = analyze_dataset(
            connection, dataset, {"abr_data": ABR_ROOT}, tmp_path / "csv", "tone"
        )
        assert problems == []
        found[dataset] = sorted({one.frequency_hz for one in series})
        if dataset == "Tessa_CBA":
            at_10k: pd.Series = results.loc[results["frequency_hz"] == 10000.0, "threshold_db"]
            assert at_10k.iloc[0] == pytest.approx(45.5, abs=0.05)
    connection.close()
    assert found["Tessa_CBA"] == [3000.0, 10000.0, 30000.0]
    assert found["Reggie_CBA_Age"] == [
        3000.0, 4000.0, 8000.0, 12000.0, 16000.0, 24000.0, 32000.0, 48000.0,
    ]  # fmt: skip


@pytest.mark.skipif(not ABR_ROOT.is_dir(), reason="ABR data volume not mounted")
def test_interleaved_plateau_runs_are_analyzed(tmp_path: Path) -> None:
    """pyabr3 interleaved plateau runs are analyzed as tones: N019 has three runs of 9 levels
    x 7 frequencies; the third stopped early and is noted as incomplete."""
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    scan_root(connection, "abr_data", ABR_ROOT, "Reggie_CBA_Age/CBA_F_N019_p269_NT")
    connection.execute("INSERT INTO datasets (dataset_id, name) VALUES (1, 'Reggie_CBA_Age')")
    connection.execute(
        "INSERT INTO dataset_members (dataset_id, session_id) SELECT 1, session_id FROM sessions"
    )
    results, series, problems = analyze_dataset(
        connection, "Reggie_CBA_Age", {"abr_data": ABR_ROOT}, tmp_path / "csv", "tone"
    )
    connection.close()
    runs: dict[str, int] = results.groupby("run")["frequency_hz"].nunique().to_dict()
    assert runs == {"2025-03-19_000": 7, "2025-03-19_001": 7, "2025-03-19_002": 7}
    assert len(series) == 21 and all(len(one.spls) == 9 for one in series)
    assert [(run, note.split(":")[0]) for _, run, note in problems] == [
        ("2025-03-19_002", "incomplete")
    ]


def test_stack_columns_and_ticks() -> None:
    """Superimposed: a column per frequency; side by side: per series. Ticks every 1 ms."""
    a: LevelSeries = tone_series(3000.0, 1.0)
    b: LevelSeries = tone_series(3000.0, 1.0)
    b.run = "20180109-1500"
    c: LevelSeries = tone_series(8000.0, 1.0)
    assert [len(column) for column in stack_columns([c, b, a], True)] == [2, 1]
    assert [len(column) for column in stack_columns([c, b, a], False)] == [1, 1, 1]
    ticks, labels = time_ticks((0.0, 10.0))
    assert list(ticks) == [float(v) for v in range(11)]
    assert [label for label in labels if label] == ["0", "5", "10"]


def test_tone_grid_superimposed_and_marking() -> None:
    """Two runs at one frequency share a column in run colors, labels stacked in each row;
    with marking "fit" no trace is magenta."""
    a: LevelSeries = tone_series(3000.0, 1.0)
    b: LevelSeries = tone_series(3000.0, 2.0)
    b.run = "20180109-1500"
    figure: Figure = plot_tone_grid([a, b])
    assert len(figure.axes) == 1
    ax = figure.axes[0]
    colors: set[str] = {line.get_color() for line in ax.get_lines() if len(line.get_xdata()) > 10}
    assert colors == {RUN_COLORS[0], RUN_COLORS[1]}
    rows: dict[str, list[float]] = {}
    for text in ax.texts:
        if text.get_text() != "1 µV" and text.get_text().isdigit():
            rows.setdefault(text.get_text(), []).append(text.get_position()[1])
    assert all(len(ys) == 2 and ys[0] != ys[1] for ys in rows.values())  # stacked, not on top
    a.threshold_tracked_db = 70.0
    single: Figure = plot_tone_grid([a], StackOptions(superimpose=False, marking="fit"))
    single_colors: set[str] = {line.get_color() for line in single.axes[0].get_lines()}
    assert TRACKED_COLOR not in single_colors and FIT_COLOR in single_colors


def test_superimposed_run_colors_and_labels() -> None:
    """Superimposed: a run has one color in every column (alone in a column too), its
    threshold trace is thick in that color, and a level is labeled only for the runs that
    have it; each column's title names its runs."""
    a: LevelSeries = tone_series(3000.0, 1.0)  # run 20180109-1423, 30-90 dB
    b: LevelSeries = tone_series(3000.0, 2.0)
    b.run = "20180109-1500"
    keep: np.ndarray = b.spls >= 70.0
    b.spls, b.waves_uv = b.spls[keep], b.waves_uv[keep]
    b.p1_ms, b.n1_ms, b.p1n1_uv = b.p1_ms[keep], b.n1_ms[keep], b.p1n1_uv[keep]
    c: LevelSeries = tone_series(8000.0, 1.0)
    c.run = "20180109-1500"  # alone at 8 kHz
    figure: Figure = plot_tone_grid([a, b, c])
    shared, alone = figure.axes
    traces: list = [line for line in alone.get_lines() if len(line.get_xdata()) > 10]
    assert {line.get_color() for line in traces} == {RUN_COLORS[1]}  # run 1500's color
    assert max(line.get_linewidth() for line in traces) > 2.0  # the threshold trace, thick
    labels: list[str] = sorted(
        text.get_text() for text in shared.texts if text.get_text().isdigit()
    )
    assert labels == ["30", "50", "70", "70", "90", "90"]  # 30 and 50 for run 1423 only
    assert [text.get_text().split(":")[0] for text in alone.texts if ":" in text.get_text()] == [
        "1500"
    ]


def test_tone_grid_excluded_run_faded_or_hidden(tmp_path: Path) -> None:
    """A run excluded by hand is drawn faded in its own color and listed as excluded; with
    show_excluded off it is left out, the other run keeps its color, and a page with only
    excluded runs is not written."""
    a: LevelSeries = tone_series(3000.0, 1.0)  # run 20180109-1423
    b: LevelSeries = tone_series(3000.0, 2.0)
    b.run, b.run_excluded, b.run_exclude_reason = "20180109-1500", True, "noise"
    ax = plot_tone_grid([a, b]).axes[0]
    traces: list = [line for line in ax.get_lines() if len(line.get_xdata()) > 10]
    faded: set[str] = {line.get_color() for line in traces if line.get_alpha() == 0.5}
    assert faded == {RUN_COLORS[1]} and len(traces) == 8
    markers: set[str] = {line.get_color() for line in ax.get_lines() if line.get_marker() in "^v"}
    assert markers == {RUN_COLORS[0]}  # no picks marked on the excluded run
    thick: set[str] = {line.get_color() for line in traces if line.get_linewidth() > 2.0}
    assert thick == {RUN_COLORS[0]}  # no threshold trace in the excluded run
    assert "1500: excluded" in [text.get_text() for text in ax.texts]
    hidden: StackOptions = StackOptions(show_excluded=False)
    ax = plot_tone_grid([a, b], hidden).axes[0]
    traces = [line for line in ax.get_lines() if len(line.get_xdata()) > 10]
    assert {line.get_color() for line in traces} == {RUN_COLORS[0]} and len(traces) == 4
    c: LevelSeries = tone_series(3000.0, 1.0, subject="s2")
    c.run_excluded = True
    write_tone_grids([a, b, c], tmp_path / "grids.pdf", hidden)
    pages: list[bytes] = re.findall(rb"/Type\s*/Page\b(?!s)", (tmp_path / "grids.pdf").read_bytes())
    assert len(pages) == 1  # s1 only: s2's page has only an excluded run


BNE18: str = "Tessa_BNE/01-24-2019_ABR_P50_BNE18_NF107Ai32"


@pytest.mark.skipif(not ABR_ROOT.is_dir(), reason="ABR data volume not mounted")
@pytest.mark.parametrize("method", ["tracker", "abra"])
def test_levels_without_data_left_out(tmp_path: Path, method: str) -> None:
    """BNE18's tone run has no data at 90 dB at 24 kHz and none at all at 32 kHz (ABR4 left
    them empty): those are left out and reported, the other levels are analyzed, and nothing
    stops the analysis (ABRA used to fail on the empty trace)."""
    if method == "abra":
        from abrplotting.detectors import abra

        pytest.importorskip("torch")
        if not Path(abra.models_folder(), abra.WAVE1_MODEL).is_file():
            pytest.skip("ABRA's models are not installed")
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    scan_root(connection, "abr_data", ABR_ROOT, BNE18)
    connection.execute(
        "INSERT INTO datasets (dataset_id, name, analysis_method) VALUES (1, 'Tessa_BNE', ?)",
        (method,),
    )
    connection.execute(
        "INSERT INTO dataset_members (dataset_id, session_id) SELECT 1, session_id FROM sessions"
    )
    _, series, problems = analyze_dataset(
        connection, "Tessa_BNE", {"abr_data": ABR_ROOT}, tmp_path / "csv", "tone"
    )
    found: dict[str, str] = {where: problem for _, where, problem in problems}
    assert found["20190124-1054 24000 Hz"] == "no data at 90 dB: left out"
    assert found["20190124-1054 32000 Hz"] == "no data at any level: left out"
    assert not any(problem.startswith("not analyzed") for problem in found.values())
    by_frequency: dict[float, LevelSeries] = {one.frequency_hz: one for one in series}
    assert 32000.0 not in by_frequency
    at_24k: LevelSeries = by_frequency[24000.0]
    assert 90.0 not in at_24k.spls and len(at_24k.spls) == len(at_24k.waves_uv) == 8
    assert np.all(np.isfinite(at_24k.waves_uv))
    assert at_24k.threshold_tracked_db >= 50.0  # a real threshold, not a NaN criterion's
