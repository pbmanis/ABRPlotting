"""
Plot the tone ABR results of a dataset (from dataset_analysis.analyze_dataset).

The functions are the ones the GUI calls; the command line is a thin wrapper:

    plot_tone_summary   thresholds vs frequency by group, as a matplotlib Figure
    plot_tone_grid      one run's waveforms: a column per frequency, levels rising upward
    write_tone_grids    every run's grid, one page each, in a PDF

They return figures and do not show windows. Excluded members are left out of the summary;
their grids are marked.

Usage::

    python -m abrplotting.tone_analysis --dataset Reggie_CBA_Age [--db FILE]

writes tone_summary.pdf, tone_grids.pdf, tone_results.csv, tone_problems.csv and
waveforms/ under <results_root>/<dataset> (results_root in config/data_roots.toml).
"""

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from abrplotting.click_analysis import (
    AVERAGE_COLOR,
    RUN_COLORS,
    STACK_SPACING,
    StackOptions,
    draw_stack,
    marked_thresholds,
    stack_columns,
)
from abrplotting.database import DATABASE_FILE, open_database
from abrplotting.dataset_analysis import AVERAGE_RUN, LevelSeries, analyze_dataset
from abrplotting.detectors import METHODS
from abrplotting.plot_styles import NO_GROUP, group_looks, load_plot_styles
from abrplotting.scan_data import load_data_roots, load_results_root
from abrplotting.version import get_version_string


def plot_tone_summary(results: pd.DataFrame, styles: dict, dataset: str) -> Figure:
    """Plot tone thresholds vs frequency by group (excluded members left out).

    Parameters
    ----------
    results : pd.DataFrame
        from analyze_dataset, for tones
    styles : dict
        from plot_styles.load_plot_styles
    dataset : str
        the dataset name, for the group order and the title

    Returns
    -------
    Figure
        the threshold from the Hill fit to the P1-N1 amplitudes (one thin line per run, and
        the group mean ± SEM, solid) and the tracked threshold (group mean, dashed), and the
        method's own (ABRA's network: group mean, dotted, half-filled symbols) where the
        results have it, on a log frequency axis. The title names the analysis method.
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
    # one threshold per run and frequency
    thresholds: pd.DataFrame = (
        included.groupby(["group", "subject", "run", "frequency_hz"])[
            ["threshold_p1n1_db", "threshold_tracked_db"] + (["threshold_ml_db"] if has_ml else [])
        ]
        .first()
        .reset_index()
    )
    thresholds["frequency_khz"] = thresholds["frequency_hz"] / 1000.0

    figure: Figure = Figure(figsize=(6.5, 4.5), layout="constrained")
    ax = figure.subplots()
    for group in order:
        color, marker = looks[group]
        data: pd.DataFrame = thresholds[thresholds["group"] == group]
        for _, run in data.groupby(["subject", "run"]):
            run = run.sort_values("frequency_khz")
            ax.plot(run["frequency_khz"], run["threshold_p1n1_db"], color=color, lw=0.6,
                    alpha=0.35)  # fmt: skip
        by_frequency = data.groupby("frequency_khz")
        fit: pd.DataFrame = by_frequency["threshold_p1n1_db"].agg(["mean", "sem"])
        ax.errorbar(
            fit.index, fit["mean"], yerr=fit["sem"], color=color, marker=marker,
            markersize=5, linewidth=2.0, capsize=2,
            label=f"{group:s} (n={data['subject'].nunique():d})",
        )  # fmt: skip
        tracked: pd.Series = by_frequency["threshold_tracked_db"].mean()
        ax.plot(tracked.index, tracked.values, color=color, linestyle="--", linewidth=1.5,
                marker=marker, markersize=4, markerfacecolor="none")  # fmt: skip
        if has_ml:  # the method's own threshold: dotted, half-filled
            ml: pd.Series = by_frequency["threshold_ml_db"].mean().dropna()
            ax.plot(ml.index, ml.values, color=color, linestyle=":", linewidth=1.5,
                    marker=marker, markersize=4, fillstyle="bottom",
                    markerfacecoloralt="white")  # fmt: skip
    ax.set_xscale("log")
    frequencies: np.ndarray = np.sort(thresholds["frequency_khz"].unique())
    ax.set_xticks(frequencies, [f"{f:g}" for f in frequencies])
    ax.minorticks_off()
    ax.set_xlabel("Tone frequency (kHz)")
    ax.set_ylabel("Threshold (dB SPL)")
    method_handles: list = [
        Line2D([], [], color="gray", lw=2.0, marker="o", markersize=5, label="fit (mean ± SEM)"),
        Line2D([], [], color="gray", lw=1.5, ls="--", marker="o", markersize=4,
               markerfacecolor="none", label="tracked (mean)"),
    ]  # fmt: skip
    if has_ml:
        method_handles.append(
            Line2D([], [], color="gray", lw=1.5, ls=":", marker="o", markersize=4,
                   fillstyle="bottom", markerfacecoloralt="white", label="ML (mean)")
        )  # fmt: skip
    group_handles, group_labels = ax.get_legend_handles_labels()
    ax.legend(handles=group_handles + method_handles, fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
    excluded_note: str = f"; {n_excluded:d} excluded subjects not shown" if n_excluded else ""
    methods: list[str] = [METHODS.get(m, str(m)) for m in results["method"].dropna().unique()]
    method_note: str = f", {', '.join(methods):s}" if methods else ""
    figure.suptitle(f"{dataset:s}: tone ABR thresholds{method_note:s}{excluded_note:s}")
    return figure


def plot_tone_grid(series: list[LevelSeries], options: StackOptions | None = None) -> Figure:
    """Plot one tone run: a column per frequency (lowest at the left), levels rising upward.

    Each column is drawn as a click stack is (click_analysis.draw_stack): the threshold
    trace red, traces below threshold gray, P1 and N1 marked at and above threshold.

    With options.superimpose, the series may come from several runs of one subject: the
    runs at one frequency share a column, each run in its own color (the same in every
    column, including columns with one run; threshold traces thick, their labels boxed),
    and each run's time and thresholds are listed above the column in its color. An average
    of the runs (AVERAGE_RUN) is drawn in AVERAGE_COLOR, listed as "avg".

    Runs and traces excluded by hand are drawn faded, or left out when
    options.show_excluded is False.

    Parameters
    ----------
    series : list[LevelSeries]
        the frequencies of one run of one subject, from analyze_dataset
    options : StackOptions | None, optional
        superimposing, threshold marking and time window, by default StackOptions()

    Returns
    -------
    Figure
        the grid, with a shared 1 µV scale bar in the first column
    """
    if options is None:
        options = StackOptions()
    start, end = options.window_ms
    # every run, before excluded runs are left out, so a run keeps its color (an average
    # has its own)
    runs: list[str] = sorted({one.run for one in series} - {AVERAGE_RUN})
    if not options.show_excluded:
        series = [one for one in series if not one.run_excluded]
    columns: list[list[LevelSeries]] = stack_columns(series, options.superimpose)
    every: list[LevelSeries] = [one for column in columns for one in column]
    # the spacing from the runs not excluded: a noisy excluded run would squeeze the others
    scaled: list[LevelSeries] = [one for one in every if not one.run_excluded] or every
    figure: Figure = Figure(figsize=(2.2 * len(columns) + 0.5, 8.0), layout="constrained")
    axes = np.atleast_1d(figure.subplots(1, len(columns), sharey=True))
    # one spacing for all columns, so levels line up and the µV scale is the same
    spacing: float = (
        2.0 * options.y_scale_uv
        if options.y_scale_uv is not None
        else STACK_SPACING
        * max(
            float(np.nanmax(np.ptp(one.waves_uv[:, (one.t_ms >= start) & (one.t_ms <= end)], 1)))
            for one in scaled
        )
    )
    # every level of the run, so a level is in the same row in every column
    levels: np.ndarray = np.unique(np.concatenate([one.spls for one in every]))
    for ax, column in zip(axes, columns):
        khz: str = f"{column[0].frequency_hz / 1000.0:g} kHz"
        if not options.superimpose:
            one: LevelSeries = column[0]
            draw_stack(ax, one, label_size=6.0, spacing=spacing, levels=levels, options=options)
            marked: str = " / ".join(
                f"{name:s} {value:.0f}" for name, value, _ in marked_thresholds(one, options)
            )
            if one.run_excluded:
                marked = "run excluded"
            else:
                marked += " dB"
            ax.set_title(f"{khz:s}\n{marked:s}", fontsize=8)
        else:
            for k, one in enumerate(column):
                average: bool = one.run == AVERAGE_RUN
                color: str = (
                    AVERAGE_COLOR if average else RUN_COLORS[runs.index(one.run) % len(RUN_COLORS)]
                )  # one per run
                draw_stack(
                    ax, one, 6.0, spacing, levels, options, run_color=color,
                    column=column,
                )  # fmt: skip
                marked = " / ".join(
                    f"{name:s} {value:.0f}" for name, value, _ in marked_thresholds(one, options)
                )
                if one.run_excluded:
                    marked = "excluded"
                ax.annotate(
                    f"{'avg' if average else one.run[-4:]:s}: {marked:s}", xy=(0.5, 1.0),
                    xycoords="axes fraction",
                    xytext=(0.0, 2.0 + 8.0 * (len(column) - 1 - k)), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.5, color=color,
                )  # fmt: skip
            ax.set_title(khz, fontsize=8, pad=4.0 + 8.0 * len(column))
        ax.set_xlabel("ms", fontsize=7)
        ax.tick_params(labelsize=7)
    axes[0].plot([end - 0.5] * 2, [-spacing, -spacing + 1.0], color="black", lw=1.5)
    axes[0].text(end - 0.6, -spacing + 0.5, "1 µV", ha="right", va="center", fontsize=6)
    first: LevelSeries = every[0]
    if options.superimpose:
        title: str = (
            f"{first.subject:s}   runs {', '.join(runs):s}   group {first.group or '-':s}"
            "   (runs at one frequency superimposed, in color; dB SPL at the right of each "
            "trace, boxed at threshold: fit red, tracked magenta)"
        )
    else:
        title = (
            f"{first.subject:s}   run {', '.join(runs):s}   group {first.group or '-':s}"
            "   (dB SPL at the right of each trace; threshold trace: fit red, tracked magenta)"
        )
    if first.excluded:
        title += f"\nEXCLUDED: {first.exclude_reason or '':s}"
    figure.suptitle(title, fontsize=9, x=0.01, ha="left")
    return figure


def write_tone_grids(
    series: list[LevelSeries], path: Path, options: StackOptions | None = None
) -> Path:
    """Write the grid of every tone run to a PDF, one page per subject and run.

    With options.superimpose (the default), a subject's runs share one page, superimposed
    at each frequency. A page whose runs are all excluded by hand is left out when
    options.show_excluded is False.

    Parameters
    ----------
    series : list[LevelSeries]
        from analyze_dataset, for tones
    path : Path
        the PDF file
    options : StackOptions | None, optional
        superimposing, threshold marking and time window, by default StackOptions()

    Returns
    -------
    Path
        the PDF file
    """
    if options is None:
        options = StackOptions()
    pages: dict[tuple[str, str], list[LevelSeries]] = {}
    for one in series:
        key: tuple[str, str] = (one.subject, "" if options.superimpose else one.run)
        pages.setdefault(key, []).append(one)
    with PdfPages(path) as pdf:
        for page_series in pages.values():
            if options.show_excluded or not all(one.run_excluded for one in page_series):
                pdf.savefig(plot_tone_grid(page_series, options))
    return path


def main() -> None:
    """Analyze a dataset's tones from the command line and write the results."""
    print(f"tone_analysis  version {get_version_string():s}")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--dataset", required=True, help="dataset name in the catalog")
    parser.add_argument("--db", type=Path, default=DATABASE_FILE, help="database file")
    args: argparse.Namespace = parser.parse_args()
    out: Path = Path(load_results_root(), args.dataset)
    connection: sqlite3.Connection = open_database(args.db)
    results, series, problems = analyze_dataset(
        connection, args.dataset, load_data_roots(), Path(out, "waveforms"), stimulus="tone",
        progress=lambda subject: print(f"  {subject:s}"),
    )  # fmt: skip
    connection.close()
    results.to_csv(Path(out, "tone_results.csv"), index=False)
    pd.DataFrame(problems, columns=["subject", "run", "problem"]).to_csv(
        Path(out, "tone_problems.csv"), index=False
    )
    plot_tone_summary(results, load_plot_styles(), args.dataset).savefig(
        Path(out, "tone_summary.pdf")
    )
    write_tone_grids(series, Path(out, "tone_grids.pdf"))
    print(
        f"{results['subject'].nunique():d} subjects, {len(problems):d} problems; results in {out!s}"
    )


if __name__ == "__main__":
    main()
