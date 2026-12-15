"""
Plot the click ABR results of a dataset (from dataset_analysis.analyze_dataset).

The functions are the ones the GUI calls; the command line is a thin wrapper:

    plot_click_summary   wave 1 IO functions and thresholds by group, as a matplotlib Figure
    plot_click_stack     one run's waveforms, stacked by level, for auditing
    write_click_stacks   every run's stack, one page each, in a PDF

They return figures and do not show windows. Excluded members are left out of the summary;
their stacks are marked.

Usage::

    python -m abrplotting.click_analysis --dataset Reggie_CBA_Age [--db FILE]

writes click_summary.pdf, click_stacks.pdf, click_results.csv, click_problems.csv and
waveforms/ under <results_root>/<dataset> (results_root in config/data_roots.toml).
"""

import argparse
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle

from abrplotting.database import DATABASE_FILE, open_database
from abrplotting.dataset_analysis import LevelSeries, analyze_dataset
from abrplotting.detectors import METHODS
from abrplotting.plot_styles import NO_GROUP, group_looks, load_plot_styles
from abrplotting.scan_data import load_data_roots, load_results_root
from abrplotting.version import get_version_string

# bug fixed 2026-12-15: times are from the stimulus onset, so a window from 0 hid the
# 1 ms of baseline before it; the window starts at the start of the trace
# STACK_WINDOW_MS: tuple[float, float] = (0.0, 10.0)  # time shown in the waveform stacks
STACK_WINDOW_MS: tuple[float, float] = (-1.0, 10.0)  # time shown in the waveform stacks
STACK_SPACING: float = 0.7  # trace spacing, as a fraction of the largest peak-to-peak
FIT_COLOR: str = "#C62828"  # red: the threshold from the Hill fit to the P1-N1 amplitudes
TRACKED_COLOR: str = "#C000C0"  # magenta: the tracked threshold (see p1n1_threshold)
LEGEND_MARKER_COLOR: str = "#777777"  # the gray symbols in the summaries' threshold legends
ML_COLOR: str = "#B8860B"  # dark gold: a method's own threshold (ABRA's network); no run uses it
THRESHOLD_COLOR: str = FIT_COLOR  # the threshold trace in stacks and grids (the fit)
BELOW_COLOR: str = "#9E9E9E"  # traces below threshold
# superimposed runs: one color per run, in run order; not red or magenta (the thresholds)
RUN_COLORS: tuple[str, ...] = (
    "#1565C0",  # blue
    "#EF6C00",  # orange
    "#2E7D32",  # green
    "#6D4C41",  # brown
    "#5E35B1",  # purple
    "#00838F",  # teal
    "#9E9D24",  # olive
    "#546E7A",  # blue-gray
)
MARKINGS: tuple[str, ...] = ("both", "fit", "tracked")  # threshold traces shown in color
AVERAGE_COLOR: str = "black"  # a member's average of its runs (dataset_analysis.average_runs)


@dataclass
class StackOptions:
    """How the waveform stacks are drawn (the GUI's Plot options; the PDFs follow them).

    Attributes
    ----------
    superimpose : bool
        tones: the runs at one frequency in one column, each run in its own color; otherwise
        a column for each run and frequency
    marking : str
        the threshold traces shown in color: "both", "fit" (red) or "tracked" (magenta)
    window_ms : tuple[float, float]
        the time shown, ms
    show_excluded : bool
        runs and traces excluded by hand drawn faded (True), or left out (False)
    y_scale_uv : float | None
        the half-height of each level's row, µV (traces 2 * y_scale_uv apart), or None to
        scale from the largest peak-to-peak amplitude (STACK_SPACING)
    show_min_latency : bool
        a vertical dashed line at the series' Minimum Latency (LevelSeries.min_latency_ms)
    """

    superimpose: bool = True
    marking: str = "both"
    window_ms: tuple[float, float] = STACK_WINDOW_MS
    show_excluded: bool = True
    y_scale_uv: float | None = 2.0
    show_min_latency: bool = False


MIN_LATENCY_COLOR: str = "#757575"  # the dashed Minimum Latency line (show_min_latency)


def plot_click_summary(results: pd.DataFrame, styles: dict, dataset: str) -> Figure:
    """Plot wave 1 IO functions and click thresholds by group (excluded members left out).

    Parameters
    ----------
    results : pd.DataFrame
        from analyze_dataset, for clicks
    styles : dict
        from plot_styles.load_plot_styles
    dataset : str
        the dataset name, for the group order and the title

    Returns
    -------
    Figure
        panel A: wave 1 P1-N1 amplitude (tracked picks; 0 where no P1 was found) vs level,
        one thin line per run and the group mean; panel B: the thresholds of each run by
        group, from the Hill fit (filled, red median) and tracked (open, magenta median),
        and the method's own (ABRA's network: half-filled, gold median) where the results
        have it. The title names the analysis method.
    """
    # excluded subjects, runs and traces left out (run_excluded, trace_excluded empty: not
    # excluded), and runs in an average (the average stands for them)
    included: pd.DataFrame = results[
        ~results["excluded"]
        & ~results["run_excluded"].eq(True)
        & ~results["trace_excluded"].eq(True)
        & ~results["in_average"].eq(True)
    ].copy()
    included["group"] = included["group"].fillna(NO_GROUP)
    n_excluded: int = results.loc[results["excluded"], "subject"].nunique()
    order, looks = group_looks(styles, dataset, list(included["group"]))

    has_ml: bool = bool(included["threshold_ml_db"].notna().any())
    columns: list[str] = ["threshold_p1n1_db", "threshold_tracked_db"] + (
        ["threshold_ml_db"] if has_ml else []
    )
    # where each threshold's points sit around the group's position, and its median's half-width
    offsets: tuple[float, ...] = (-0.22, 0.0, 0.22) if has_ml else (-0.17, 0.17)
    half: float = 0.1 if has_ml else 0.15
    figure: Figure = Figure(figsize=(9.0, 4.0), layout="constrained")
    ax_io, ax_thr = figure.subplots(1, 2, width_ratios=[1.4, 1.0])
    for i, group in enumerate(order):
        color, marker = looks[group]
        data: pd.DataFrame = included[included["group"] == group]
        amplitude: pd.Series = data["p1n1_uv"].fillna(0.0)  # no P1 found: no response
        for _, run in data.assign(amplitude=amplitude).groupby(["subject", "run"]):
            ax_io.plot(run["spl"], run["amplitude"], color=color, linewidth=0.6, alpha=0.35)
        mean: pd.DataFrame = (
            data.assign(amplitude=amplitude).groupby("spl")["amplitude"].agg(["mean", "sem"])
        )
        n_subjects: int = data["subject"].nunique()
        ax_io.errorbar(
            mean.index, mean["mean"], yerr=mean["sem"], color=color, marker=marker,
            markersize=5, linewidth=2.0, capsize=2, label=f"{group:s} (n={n_subjects:d})",
        )  # fmt: skip
        runs: pd.DataFrame = data.groupby(["subject", "run"])[columns].first()
        jitter: np.ndarray = np.random.default_rng(i).uniform(-0.07, 0.07, len(runs))
        filled: bool = MarkerStyle(marker).is_filled()
        # fit: filled points (a black edge sets off filled markers; "x", "+" cannot have one)
        edge: dict = {"edgecolors": "black", "linewidths": 0.4} if filled else {}
        ax_thr.scatter(i + offsets[0] + jitter, runs["threshold_p1n1_db"], color=color,
                       marker=marker, s=24, zorder=3, **edge)  # fmt: skip
        ax_thr.hlines(runs["threshold_p1n1_db"].median(), i + offsets[0] - half,
                      i + offsets[0] + half, color=FIT_COLOR, linewidth=1.8)  # fmt: skip
        # tracked: open points
        open_marker: dict = (
            {"facecolors": "none", "edgecolors": color, "linewidths": 1.0}
            if filled
            else {"color": color}
        )
        ax_thr.scatter(i + offsets[1] + jitter, runs["threshold_tracked_db"], marker=marker,
                       s=24, zorder=3, **open_marker)  # fmt: skip
        ax_thr.hlines(runs["threshold_tracked_db"].median(), i + offsets[1] - half,
                      i + offsets[1] + half, color=TRACKED_COLOR, linewidth=1.8)  # fmt: skip
        if has_ml:  # the method's own: half-filled points
            ax_thr.plot(i + offsets[2] + jitter, runs["threshold_ml_db"], linestyle="none",
                        marker=marker, markersize=5.5, fillstyle="bottom", color=color,
                        markerfacecoloralt="white", zorder=3)  # fmt: skip
            ax_thr.hlines(runs["threshold_ml_db"].median(), i + offsets[2] - half,
                          i + offsets[2] + half, color=ML_COLOR, linewidth=1.8)  # fmt: skip
    ax_io.set_xlabel("Click level (dB SPL)")
    ax_io.set_ylabel("Wave 1 P1-N1 amplitude (µV)")
    ax_io.legend(fontsize=7, frameon=False)
    # bug fixed 2026-12-15: the legend showed only the median lines' colors, not the symbols
    # that tell the thresholds apart
    # ax_thr.legend(
    #     handles=[
    #         Line2D([], [], color=FIT_COLOR, lw=1.8, label="fit (filled; median)"),
    #         Line2D([], [], color=TRACKED_COLOR, lw=1.8, label="tracked (open; median)"),
    #     ],
    #     fontsize=7,
    #     frameon=False,
    # )
    legend: list[Line2D] = [
        Line2D([], [], color=FIT_COLOR, lw=1.8, marker="o", markersize=6,
               markerfacecolor=LEGEND_MARKER_COLOR, markeredgecolor="black",
               label="fit (filled; median)"),
        Line2D([], [], color=TRACKED_COLOR, lw=1.8, marker="o", markersize=6,
               markerfacecolor="none", markeredgecolor=LEGEND_MARKER_COLOR,
               label="tracked (open; median)"),
    ]  # fmt: skip
    if has_ml:
        legend.append(
            Line2D([], [], color=ML_COLOR, lw=1.8, marker="o", markersize=6,
                   fillstyle="bottom", markerfacecolor=LEGEND_MARKER_COLOR,
                   markerfacecoloralt="white", markeredgecolor=LEGEND_MARKER_COLOR,
                   label="ML (half-filled; median)")
        )  # fmt: skip
    ax_thr.legend(handles=legend, fontsize=7, frameon=False)
    ax_thr.set_xticks(range(len(order)), order, rotation=30, ha="right")
    ax_thr.set_ylabel("Click threshold (dB SPL)")
    for ax, label in ((ax_io, "A"), (ax_thr, "B")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
        ax.set_title(label, loc="left", fontweight="bold")
    excluded_note: str = f"; {n_excluded:d} excluded subjects not shown" if n_excluded else ""
    methods: list[str] = [METHODS.get(m, str(m)) for m in results["method"].dropna().unique()]
    method_note: str = f", {', '.join(methods):s}" if methods else ""
    figure.suptitle(
        f"{dataset:s}: click ABRs{method_note:s} (mean ± SEM; bars are medians){excluded_note:s}"
    )
    return figure


def stack_columns(series: list[LevelSeries], superimpose: bool) -> list[list[LevelSeries]]:
    """Group series into the columns of a waveform display, lowest frequency at the left.

    With superimpose, the tone runs at one frequency share a column (in run order); clicks,
    and tones shown side by side, have a column for each series.

    Parameters
    ----------
    series : list[LevelSeries]
        from analyze_dataset
    superimpose : bool
        put the runs at one tone frequency in one column

    Returns
    -------
    list[list[LevelSeries]]
        the columns, each a list of the series drawn in it
    """
    ordered: list[LevelSeries] = sorted(series, key=lambda s: (s.frequency_hz or 0.0, s.run))
    columns: list[list[LevelSeries]] = []
    for one in ordered:
        if (
            superimpose
            and one.frequency_hz is not None
            and len(columns) > 0
            and columns[-1][0].frequency_hz == one.frequency_hz
        ):
            columns[-1].append(one)
        else:
            columns.append([one])
    return columns


def stack_traces(
    series: LevelSeries,
    spacing: float,
    levels: np.ndarray,
    options: StackOptions,
    run_color: str | None = None,
    column: list[LevelSeries] | None = None,
) -> list[dict[str, Any]]:
    """How each trace of one series is drawn in a stack (for draw_stack and the GUI).

    A single run (run_color None): the trace at the fit threshold (the lowest level at or
    above threshold_p1n1_db, or threshold_db when there is no P1-N1 threshold) red, at the
    tracked threshold magenta (when both are at one level, a red trace with a magenta
    label), traces at or above threshold black, those below gray. Superimposed runs: each
    run's traces and labels in its run_color (below threshold too), the threshold traces
    thick and their labels boxed, red for the fit and magenta for the tracked threshold (a
    red box with a magenta label when both are at one level), traces below threshold thin.
    options.marking says which thresholds are marked; "threshold" for black/gray is the fit
    one unless only the tracked one is marked. A trace's row is its level's place in levels;
    the labels of superimposed runs that have a level are stacked in its row, in column
    order. Traces
    excluded by hand (series.excluded_levels) are drawn thin and faded, and are never the
    threshold trace. Every trace of a run excluded by hand (series.run_excluded) is treated
    the same way. With options.show_excluded False, excluded traces are left out.

    Parameters
    ----------
    series : LevelSeries
        from analyze_dataset
    spacing : float
        the spacing between rows, µV
    levels : np.ndarray
        the sorted levels (dB SPL) that set the rows
    options : StackOptions
        the threshold marking and time window
    run_color : str | None, optional
        the run's color when runs are superimposed, by default None (a single run)
    column : list[LevelSeries] | None, optional
        the runs superimposed in the column, this one among them; at each level the labels
        of the runs that have it are stacked, in this order. By default None (alone)

    Returns
    -------
    list[dict[str, Any]]
        for each trace, lowest level first: "t" and "y" (ms, µV with the row offset),
        "color", "width" (points), "spl", "label_y", "label_color", "box" (the label's box
        color, or None) and "peaks", a list of ("p1" or "n1", t, y); and "excluded"
        (True for a trace excluded by hand, drawn faded)
    """
    window: np.ndarray = (series.t_ms >= options.window_ms[0]) & (
        series.t_ms <= options.window_ms[1]
    )
    t: np.ndarray = series.t_ms[window]
    waves: np.ndarray = series.waves_uv[:, window]
    fit_threshold: float = (
        series.threshold_p1n1_db if np.isfinite(series.threshold_p1n1_db) else series.threshold_db
    )
    excluded: np.ndarray = (
        series.excluded_levels
        if series.excluded_levels is not None
        else np.zeros(len(series.spls), dtype=bool)
    ) | series.run_excluded
    at_or_above_fit: np.ndarray = (series.spls >= fit_threshold) & ~excluded
    fit_level: float = (
        float(np.min(series.spls[at_or_above_fit]))
        if options.marking != "tracked" and np.any(at_or_above_fit)
        else np.nan
    )
    tracked_level: float = series.threshold_tracked_db if options.marking != "fit" else np.nan
    above: np.ndarray = (
        (series.spls >= series.threshold_tracked_db) & ~excluded
        if options.marking == "tracked"
        else at_or_above_fit
    )
    traces: list[dict[str, Any]] = []
    for j in np.argsort(series.spls):
        if excluded[j] and not options.show_excluded:
            continue
        spl: float = float(series.spls[j])
        offset: float = float(np.searchsorted(levels, spl)) * spacing
        # the runs in the column with this level: their labels share the row
        sharing: list[LevelSeries] = (
            [one for one in column if np.any(one.spls == spl)] if column else [series]
        )
        label_step: float = spacing / len(sharing)
        place: int = next(k for k, one in enumerate(sharing) if one is series)
        at_fit: bool = spl == fit_level
        at_tracked: bool = spl == tracked_level and not excluded[j]  # (an excluded run's)
        box: str | None = None
        if run_color is not None:
            color: str = run_color
            width: float = 2.4 if at_fit or at_tracked else (0.9 if above[j] else 0.5)
            label_color: str = TRACKED_COLOR if at_fit and at_tracked else run_color
            box = FIT_COLOR if at_fit else (TRACKED_COLOR if at_tracked else None)
        else:
            if at_fit:
                color, width = FIT_COLOR, 1.4
            elif at_tracked:
                color, width = TRACKED_COLOR, 1.4
            elif above[j]:
                color, width = "black", 0.9
            else:
                color, width = BELOW_COLOR, 0.6
            label_color = TRACKED_COLOR if at_tracked else color
            if label_color == BELOW_COLOR:
                label_color = "black"
        peaks: list[tuple[str, float, float]] = []
        # a method that tells responses apart (ABRA: extra "response") marks its peaks only
        # at the levels it counts as responses
        not_response: bool = (
            series.extra is not None
            and series.extra.get("response") is not None
            and not series.extra["response"][j]
        )
        for times, kind in ((series.p1_ms, "p1"), (series.n1_ms, "n1")):
            if excluded[j] or not_response:  # no picks marked on excluded traces (a run's
                break  # are still picked), nor where the method sees no response
            if np.isfinite(times[j]) and options.window_ms[0] <= times[j] <= options.window_ms[1]:
                k: int = int(np.argmin(np.abs(t - times[j])))
                peaks.append((kind, float(t[k]), float(waves[j, k] + offset)))
        # a method's further peaks and troughs (ABRA: waves II-V), after P1 and N1
        if (
            series.extra is not None
            and not excluded[j]
            and not not_response
            and ("peaks_ms" in series.extra)
        ):
            for kind, key in (("peak", "peaks_ms"), ("trough", "troughs_ms")):
                for time in (series.extra[key][j] or [])[1:]:
                    if time is not None and options.window_ms[0] <= time <= options.window_ms[1]:
                        k = int(np.argmin(np.abs(t - time)))
                        peaks.append((kind, float(t[k]), float(waves[j, k] + offset)))
        traces.append(
            {
                "t": t,
                "y": waves[j] + offset,
                "color": color,
                "width": width,
                "spl": spl,
                "label_y": offset + ((len(sharing) - 1) / 2.0 - place) * label_step,
                "label_color": label_color,
                "box": box,
                "peaks": peaks,
                "excluded": bool(excluded[j]),
            }
        )
    return traces


def marked_thresholds(series: LevelSeries, options: StackOptions) -> list[tuple[str, float, str]]:
    """The thresholds shown for a series under options.marking, for column titles.

    Parameters
    ----------
    series : LevelSeries
        from analyze_dataset
    options : StackOptions
        options.marking: "both", "fit" or "tracked"

    Returns
    -------
    list[tuple[str, float, str]]
        (name, dB SPL, color) for the fit (red) and/or tracked (magenta) threshold, and the
        method's own threshold ("ML", dark gold: ABRA's network) where it has one
    """
    marked: list[tuple[str, float, str]] = [
        (name, value, color)
        for name, value, color in (
            ("fit", series.threshold_p1n1_db, FIT_COLOR),
            ("tracked", series.threshold_tracked_db, TRACKED_COLOR),
        )
        if options.marking in ("both", name)
    ]
    if np.isfinite(series.threshold_ml_db):
        marked.append(("ML", series.threshold_ml_db, ML_COLOR))
    return marked


def time_ticks(window_ms: tuple[float, float]) -> tuple[np.ndarray, list[str]]:
    """Time axis ticks for the stacks: every 1 ms, labeled at multiples of 5 ms (and 0).

    Parameters
    ----------
    window_ms : tuple[float, float]
        the time shown, ms

    Returns
    -------
    tuple[np.ndarray, list[str]]
        the tick times (ms) and their labels ("" where unlabeled)
    """
    ticks: np.ndarray = np.arange(np.ceil(window_ms[0]), np.floor(window_ms[1]) + 1.0)
    return ticks, [f"{tick:g}" if tick % 5.0 == 0.0 else "" for tick in ticks]


def draw_stack(
    ax,
    series: LevelSeries,
    label_size: float = 7.0,
    spacing: float | None = None,
    levels: np.ndarray | None = None,
    options: StackOptions | None = None,
    run_color: str | None = None,
    column: list[LevelSeries] | None = None,
) -> float:
    """Draw one series' waveforms stacked by level, lowest at the bottom, into an axis.

    The trace at the fit threshold (the lowest level at or above threshold_p1n1_db, or
    threshold_db when there is no P1-N1 threshold) is red; the trace at the tracked threshold
    is magenta (when both are at one level, the trace is red and its label magenta). Traces
    at or above the fit threshold are black, those below gray. P1 (up triangle) and N1 (down
    triangle) are marked wherever they were found. The level of each trace is written at its
    right. With options.show_min_latency, a vertical dashed line marks the series' Minimum
    Latency.

    Superimposed runs (run_color given) and the threshold marking options are drawn as
    stack_traces describes. The time axis has a tick every 1 ms, labeled every 5 ms.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        the axis to draw into
    series : LevelSeries
        from analyze_dataset
    label_size : float, optional
        font size of the level labels, by default 7.0
    spacing : float | None, optional
        the spacing between traces, µV; by default STACK_SPACING times the largest
        peak-to-peak amplitude of the series
    levels : np.ndarray | None, optional
        the sorted levels (dB SPL) that set the rows, so that stacks drawn side by side put
        a level in the same row; by default the series' own levels
    options : StackOptions | None, optional
        threshold marking and time window, by default StackOptions()
    run_color : str | None, optional
        the run's color when runs are superimposed, by default None (a single run)
    column : list[LevelSeries] | None, optional
        the runs superimposed in the column, this one among them; at each level the labels
        of the runs that have it are stacked, in this order. By default None (alone)

    Returns
    -------
    float
        the spacing between traces, µV
    """
    if options is None:
        options = StackOptions()
    window: np.ndarray = (series.t_ms >= options.window_ms[0]) & (
        series.t_ms <= options.window_ms[1]
    )
    if spacing is None and options.y_scale_uv is not None:
        spacing = 2.0 * options.y_scale_uv
    if spacing is None:
        spacing = STACK_SPACING * float(np.nanmax(np.ptp(series.waves_uv[:, window], axis=1)))
    if levels is None:
        levels = np.sort(series.spls)
    for trace in stack_traces(series, spacing, levels, options, run_color, column):
        alpha: float = 0.5 if trace["excluded"] else 1.0  # excluded by hand: faded
        ax.plot(trace["t"], trace["y"], color=trace["color"], linewidth=trace["width"], alpha=alpha)
        ax.text(
            options.window_ms[1] + 0.15,
            trace["label_y"],
            f"{trace['spl']:.0f}",
            va="center",
            fontsize=label_size,
            color=trace["label_color"],
            alpha=alpha,
            bbox=None
            if trace["box"] is None
            else {"boxstyle": "square,pad=0.15", "fill": False, "edgecolor": trace["box"]},
        )
        for kind, t_peak, y_peak in trace["peaks"]:
            marker: str = "^" if kind in ("p1", "peak") else "v"
            size: float = 4 if kind in ("p1", "n1") else 3  # P1/N1 larger than waves II-V
            ax.plot(t_peak, y_peak, marker, color=trace["color"], markersize=size)
    if options.show_min_latency and np.isfinite(series.min_latency_ms):
        ax.axvline(series.min_latency_ms, color=MIN_LATENCY_COLOR, linestyle="--", linewidth=0.8)
    ax.set_xlim(options.window_ms[0], options.window_ms[1] + 0.8)
    ticks, tick_labels = time_ticks(options.window_ms)
    ax.set_xticks(ticks, tick_labels)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    return spacing


def plot_click_stack(series: LevelSeries, options: StackOptions | None = None) -> Figure:
    """Plot one click run's waveforms stacked by level, for auditing (see draw_stack).

    Parameters
    ----------
    series : LevelSeries
        from analyze_dataset, for clicks
    options : StackOptions | None, optional
        threshold marking and time window, by default StackOptions()

    Returns
    -------
    Figure
        the stack, with the level of each trace at its right and a 1 µV scale bar
    """
    if options is None:
        options = StackOptions()
    end: float = options.window_ms[1]
    figure: Figure = Figure(figsize=(6.0, 8.0), layout="constrained")
    ax = figure.subplots()
    spacing: float = draw_stack(ax, series, options=options)
    # 1 µV scale bar at the lower right
    ax.plot([end - 0.5] * 2, [-spacing, -spacing + 1.0], color="black", lw=1.5)
    ax.text(end - 0.6, -spacing + 0.5, "1 µV", ha="right", va="center", fontsize=7)
    ax.set_xlabel("Time (ms)")
    title: str = (
        f"{series.subject:s}   run {series.run:s}   group {series.group or '-':s}\n"
        f"threshold: fit {series.threshold_p1n1_db:.1f} dB SPL (red), tracked "
        f"{series.threshold_tracked_db:.0f} dB SPL (magenta); old P-P "
        f"{series.threshold_db:.1f}   (dB SPL at right)"
    )
    if series.excluded:
        title += f"\nEXCLUDED: {series.exclude_reason or '':s}"
    if series.run_excluded:
        title += f"\nRUN EXCLUDED: {series.run_exclude_reason or '':s}"
    ax.set_title(title, fontsize=9, loc="left")
    return figure


def write_click_stacks(
    series: list[LevelSeries], path: Path, options: StackOptions | None = None
) -> Path:
    """Write the stack of every click run to a PDF, one page each, in the order given.

    Runs excluded by hand are left out when options.show_excluded is False.

    Parameters
    ----------
    series : list[LevelSeries]
        from analyze_dataset, for clicks
    path : Path
        the PDF file
    options : StackOptions | None, optional
        threshold marking and time window, by default StackOptions()

    Returns
    -------
    Path
        the PDF file
    """
    if options is None:
        options = StackOptions()
    with PdfPages(path) as pdf:
        for one in series:
            if options.show_excluded or not one.run_excluded:
                pdf.savefig(plot_click_stack(one, options))
    return path


def main() -> None:
    """Analyze a dataset's clicks from the command line and write the results."""
    print(f"click_analysis  version {get_version_string():s}")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--dataset", required=True, help="dataset name in the catalog")
    parser.add_argument("--db", type=Path, default=DATABASE_FILE, help="database file")
    args: argparse.Namespace = parser.parse_args()
    out: Path = Path(load_results_root(), args.dataset)
    connection: sqlite3.Connection = open_database(args.db)
    results, series, problems = analyze_dataset(
        connection, args.dataset, load_data_roots(), Path(out, "waveforms"), stimulus="click",
        progress=lambda subject: print(f"  {subject:s}"),
    )  # fmt: skip
    connection.close()
    results.to_csv(Path(out, "click_results.csv"), index=False)
    pd.DataFrame(problems, columns=["subject", "run", "problem"]).to_csv(
        Path(out, "click_problems.csv"), index=False
    )
    plot_click_summary(results, load_plot_styles(), args.dataset).savefig(
        Path(out, "click_summary.pdf")
    )
    write_click_stacks(series, Path(out, "click_stacks.pdf"))
    print(
        f"{results['subject'].nunique():d} subjects, {len(problems):d} problems; results in {out!s}"
    )


if __name__ == "__main__":
    main()
