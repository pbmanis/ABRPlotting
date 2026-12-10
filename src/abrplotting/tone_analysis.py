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

from abrplotting.click_analysis import STACK_SPACING, STACK_WINDOW_MS, draw_stack
from abrplotting.database import DATABASE_FILE, open_database
from abrplotting.dataset_analysis import LevelSeries, analyze_dataset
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
        one thin line per run and the group mean ± SEM, on a log frequency axis
    """
    included: pd.DataFrame = results[~results["excluded"]].copy()
    included["group"] = included["group"].fillna(NO_GROUP)
    n_excluded: int = results.loc[results["excluded"], "subject"].nunique()
    order, looks = group_looks(styles, dataset, list(included["group"]))
    # one threshold per run and frequency
    thresholds: pd.DataFrame = (
        included.groupby(["group", "subject", "run", "frequency_hz"])["threshold_db"]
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
            ax.plot(run["frequency_khz"], run["threshold_db"], color=color, lw=0.6, alpha=0.35)
        mean: pd.DataFrame = data.groupby("frequency_khz")["threshold_db"].agg(["mean", "sem"])
        ax.errorbar(
            mean.index, mean["mean"], yerr=mean["sem"], color=color, marker=marker,
            markersize=5, linewidth=2.0, capsize=2,
            label=f"{group:s} (n={data['subject'].nunique():d})",
        )  # fmt: skip
    ax.set_xscale("log")
    frequencies: np.ndarray = np.sort(thresholds["frequency_khz"].unique())
    ax.set_xticks(frequencies, [f"{f:g}" for f in frequencies])
    ax.minorticks_off()
    ax.set_xlabel("Tone frequency (kHz)")
    ax.set_ylabel("Threshold (dB SPL)")
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
    excluded_note: str = f"; {n_excluded:d} excluded subjects not shown" if n_excluded else ""
    figure.suptitle(f"{dataset:s}: tone ABR thresholds (mean ± SEM){excluded_note:s}")
    return figure


def plot_tone_grid(series: list[LevelSeries]) -> Figure:
    """Plot one tone run: a column per frequency (lowest at the left), levels rising upward.

    Each column is drawn as a click stack is (click_analysis.draw_stack): the threshold
    trace red, traces below threshold gray, P1 and N1 marked at and above threshold.

    Parameters
    ----------
    series : list[LevelSeries]
        the frequencies of one run of one subject, from analyze_dataset

    Returns
    -------
    Figure
        the grid, with a shared 1 µV scale bar in the first column
    """
    ordered: list[LevelSeries] = sorted(series, key=lambda one: one.frequency_hz)
    figure: Figure = Figure(figsize=(2.2 * len(ordered) + 0.5, 8.0), layout="constrained")
    axes = np.atleast_1d(figure.subplots(1, len(ordered), sharey=True))
    # one spacing for all columns, so levels line up and the µV scale is the same
    window: np.ndarray = (ordered[0].t_ms >= STACK_WINDOW_MS[0]) & (
        ordered[0].t_ms <= STACK_WINDOW_MS[1]
    )
    spacing: float = STACK_SPACING * max(
        float(np.nanmax(np.ptp(one.waves_uv[:, window], axis=1))) for one in ordered
    )
    for ax, one in zip(axes, ordered):
        draw_stack(ax, one, label_size=6.0, spacing=spacing)
        ax.set_title(
            f"{one.frequency_hz / 1000.0:g} kHz\nthr {one.threshold_db:.0f} dB", fontsize=8
        )
        ax.set_xlabel("ms", fontsize=7)
        ax.tick_params(labelsize=7)
    axes[0].plot([STACK_WINDOW_MS[1] - 0.5] * 2, [-spacing, -spacing + 1.0], color="black", lw=1.5)
    axes[0].text(
        STACK_WINDOW_MS[1] - 0.6, -spacing + 0.5, "1 µV", ha="right", va="center", fontsize=6
    )
    first: LevelSeries = ordered[0]
    title: str = (
        f"{first.subject:s}   run {first.run:s}   group {first.group or '-':s}"
        "   (dB SPL at the right of each trace)"
    )
    if first.excluded:
        title += f"\nEXCLUDED: {first.exclude_reason or '':s}"
    figure.suptitle(title, fontsize=9, x=0.01, ha="left")
    return figure


def write_tone_grids(series: list[LevelSeries], path: Path) -> Path:
    """Write the grid of every tone run to a PDF, one page per subject and run.

    Parameters
    ----------
    series : list[LevelSeries]
        from analyze_dataset, for tones
    path : Path
        the PDF file

    Returns
    -------
    Path
        the PDF file
    """
    runs: dict[tuple[str, str], list[LevelSeries]] = {}
    for one in series:
        runs.setdefault((one.subject, one.run), []).append(one)
    with PdfPages(path) as pdf:
        for run_series in runs.values():
            pdf.savefig(plot_tone_grid(run_series))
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
