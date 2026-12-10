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
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.markers import MarkerStyle

from abrplotting.database import DATABASE_FILE, open_database
from abrplotting.dataset_analysis import LevelSeries, analyze_dataset
from abrplotting.plot_styles import NO_GROUP, group_looks, load_plot_styles
from abrplotting.scan_data import load_data_roots, load_results_root
from abrplotting.version import get_version_string

STACK_WINDOW_MS: tuple[float, float] = (0.0, 10.0)  # time shown in the waveform stacks
STACK_SPACING: float = 0.7  # trace spacing, as a fraction of the largest peak-to-peak
THRESHOLD_COLOR: str = "#C62828"  # the threshold trace in stacks and grids
BELOW_COLOR: str = "#9E9E9E"  # traces below threshold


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
        panel A: wave 1 P-N amplitude vs level, one thin line per run and the group mean;
        panel B: threshold of each run by group, with the group median
    """
    included: pd.DataFrame = results[~results["excluded"]].copy()
    included["group"] = included["group"].fillna(NO_GROUP)
    n_excluded: int = results.loc[results["excluded"], "subject"].nunique()
    order, looks = group_looks(styles, dataset, list(included["group"]))

    figure: Figure = Figure(figsize=(9.0, 4.0), layout="constrained")
    ax_io, ax_thr = figure.subplots(1, 2, width_ratios=[1.4, 1.0])
    for i, group in enumerate(order):
        color, marker = looks[group]
        data: pd.DataFrame = included[included["group"] == group]
        for _, run in data.groupby(["subject", "run"]):
            ax_io.plot(run["spl"], run["wave1_pn_uv"], color=color, linewidth=0.6, alpha=0.35)
        mean: pd.DataFrame = data.groupby("spl")["wave1_pn_uv"].agg(["mean", "sem"])
        n_subjects: int = data["subject"].nunique()
        ax_io.errorbar(
            mean.index, mean["mean"], yerr=mean["sem"], color=color, marker=marker,
            markersize=5, linewidth=2.0, capsize=2, label=f"{group:s} (n={n_subjects:d})",
        )  # fmt: skip
        thresholds: pd.Series = data.groupby(["subject", "run"])["threshold_db"].first()
        jitter: np.ndarray = np.random.default_rng(i).uniform(-0.15, 0.15, len(thresholds))
        # a black edge sets off filled markers; line markers ("x", "+") cannot have one
        edge: dict = (
            {"edgecolors": "black", "linewidths": 0.4} if MarkerStyle(marker).is_filled() else {}
        )
        ax_thr.scatter(i + jitter, thresholds, color=color, marker=marker, s=24, zorder=3, **edge)
        ax_thr.hlines(thresholds.median(), i - 0.3, i + 0.3, color="black", linewidth=1.5)
    ax_io.set_xlabel("Click level (dB SPL)")
    ax_io.set_ylabel("Wave 1 P-N amplitude (µV)")
    ax_io.legend(fontsize=7, frameon=False)
    ax_thr.set_xticks(range(len(order)), order, rotation=30, ha="right")
    ax_thr.set_ylabel("Click threshold (dB SPL)")
    for ax, label in ((ax_io, "A"), (ax_thr, "B")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
        ax.set_title(label, loc="left", fontweight="bold")
    excluded_note: str = f"; {n_excluded:d} excluded subjects not shown" if n_excluded else ""
    figure.suptitle(f"{dataset:s}: click ABRs (mean ± SEM; bars are medians){excluded_note:s}")
    return figure


def draw_stack(
    ax, series: LevelSeries, label_size: float = 7.0, spacing: float | None = None
) -> float:
    """Draw one series' waveforms stacked by level, lowest at the bottom, into an axis.

    Levels at or above threshold are black, with P1 (up triangle) and N1 (down triangle)
    marked; the lowest of them, the threshold trace, is red. Levels below are gray. The
    level of each trace is written at its right.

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

    Returns
    -------
    float
        the spacing between traces, µV
    """
    window: np.ndarray = (series.t_ms >= STACK_WINDOW_MS[0]) & (series.t_ms <= STACK_WINDOW_MS[1])
    t: np.ndarray = series.t_ms[window]
    waves: np.ndarray = series.waves_uv[:, window]
    if spacing is None:
        spacing = STACK_SPACING * float(np.nanmax(np.ptp(waves, axis=1)))
    above: np.ndarray = series.spls >= series.threshold_db
    threshold_level: float = float(np.min(series.spls[above])) if np.any(above) else np.nan
    for row, j in enumerate(np.argsort(series.spls)):
        offset: float = row * spacing
        spl: float = float(series.spls[j])
        if spl == threshold_level:
            color, width = THRESHOLD_COLOR, 1.4
        elif above[j]:
            color, width = "black", 0.9
        else:
            color, width = BELOW_COLOR, 0.6
        ax.plot(t, waves[j] + offset, color=color, linewidth=width)
        ax.text(STACK_WINDOW_MS[1] + 0.15, offset, f"{spl:.0f}", va="center", fontsize=label_size)
        if above[j]:
            for times, marker in ((series.p1_ms, "^"), (series.n1_ms, "v")):
                if np.isfinite(times[j]) and STACK_WINDOW_MS[0] <= times[j] <= STACK_WINDOW_MS[1]:
                    k: int = int(np.argmin(np.abs(t - times[j])))
                    ax.plot(t[k], waves[j, k] + offset, marker, color=color, markersize=4)
    ax.set_xlim(STACK_WINDOW_MS[0], STACK_WINDOW_MS[1] + 0.8)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    return spacing


def plot_click_stack(series: LevelSeries) -> Figure:
    """Plot one click run's waveforms stacked by level, for auditing (see draw_stack).

    Parameters
    ----------
    series : LevelSeries
        from analyze_dataset, for clicks

    Returns
    -------
    Figure
        the stack, with the level of each trace at its right and a 1 µV scale bar
    """
    figure: Figure = Figure(figsize=(6.0, 8.0), layout="constrained")
    ax = figure.subplots()
    spacing: float = draw_stack(ax, series)
    # 1 µV scale bar at the lower right
    ax.plot([STACK_WINDOW_MS[1] - 0.5] * 2, [-spacing, -spacing + 1.0], color="black", lw=1.5)
    ax.text(STACK_WINDOW_MS[1] - 0.6, -spacing + 0.5, "1 µV", ha="right", va="center", fontsize=7)
    ax.set_xlabel("Time (ms)")
    title: str = (
        f"{series.subject:s}   run {series.run:s}   group {series.group or '-':s}\n"
        f"threshold {series.threshold_db:.1f} dB SPL (dB SPL at right)"
    )
    if series.excluded:
        title += f"\nEXCLUDED: {series.exclude_reason or '':s}"
    ax.set_title(title, fontsize=9, loc="left")
    return figure


def write_click_stacks(series: list[LevelSeries], path: Path) -> Path:
    """Write the stack of every click run to a PDF, one page each, in the order given.

    Parameters
    ----------
    series : list[LevelSeries]
        from analyze_dataset, for clicks
    path : Path
        the PDF file

    Returns
    -------
    Path
        the PDF file
    """
    with PdfPages(path) as pdf:
        for one in series:
            pdf.savefig(plot_click_stack(one))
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
