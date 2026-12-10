"""Survey of click ABR timing across all ABR4 recordings, plotted against recording date.

For a period, a change to the TDT DSP circuit may have dropped the ABR4 sample rate to
50 kHz while the files were still written as 100 kHz data. In those recordings the ABR
is compressed in time: the waves appear about half as far apart, and wave I appears
about half as far from the stimulus, as they should. This survey measures, in every
trace with a clear response, the spacing of the peaks and the latency of the first
peak after stimulus onset, so that such a period shows up as a step against date.

ABR4 runs are read at the rate given by abr_reader.abr4_sample_freq: 50 kHz for runs
dated within ABR4_HALF_RATE_PERIOD (2022-01-01 to 2025-12-30), when the DSP circuit ran
at half rate, and 100 kHz otherwise. This survey is what established that period.

Two references whose time base is known are measured the same way:
    - pyabr3 interleaved-plateau tone recordings at 12-16 kHz (same lab, same animals),
    - the UCSD abranalysis demo click files (TDT, 24.4 kHz), plotted at 2026.

Peak spacing and latency also depend on stimulus level, temperature and genotype, so
single points are not diagnostic; a sustained shift of about 2x is.

A trace is used when:
    - it is at least MIN_LEVEL dB SPL,
    - its largest deflection in the response window exceeds SNR_FACTOR x the SD of the
      last BASELINE_MS of the trace (the first 0.8 ms can hold the stimulus artifact), and
    - at least 3 peaks are found.
Subjects whose path contains "KO" or "FF", and the EXCLUDED_DATASETS, are left out.

Usage:
    python -m abrplotting.data_quality_tests.click_timing --every 50
"""

import argparse
import ast
import re
from datetime import datetime
from pathlib import Path
from typing import Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as mpl
import numpy as np
import pandas as pd
import scipy.signal
from pyabr3.readers import ABRFileReader, read_pn_pair

from abrplotting.abr_funcs import ABRFuncs
from abrplotting.abr_reader import abr4_sample_freq
from abrplotting.version import get_version_string

ABR_ROOT: Path = Path("/Volumes/Pegasus_004/ManisLab_Data3/abr_data")
UCSD_DEMO_DIR: Path = Path(__file__).resolve().parents[4] / "abranalysis" / "demo_ABR_files"
OUTPUT_DIR: Path = Path(__file__).resolve().parents[3] / "data_quality_results"
HPF: float = 300.0  # Hz
LPF: float = 3000.0  # Hz
MIN_LEVEL: float = 70.0  # dB SPL
SNR_FACTOR: float = 4.0  # response must exceed this many baseline SDs
BASELINE_MS: float = 2.0  # baseline = last BASELINE_MS of the trace
RESPONSE_WINDOW_MS: tuple[float, float] = (1.0, 10.0)  # ABR4 and pyabr3 traces
ONSET_MS: float = 1.0  # stimulus onset: ABR4 click_delay; pyabr3 keeps 1 ms before the stimulus
UCSD_WINDOW_MS: tuple[float, float] = (0.5, 8.0)  # 10 ms records; baseline is 8-10 ms
UCSD_ONSET_MS: float = 0.0  # "O.S. Time" is 0 in the demo files
UCSD_PLOT_DATE: datetime = datetime(2026, 6, 1)
TONE_REFERENCE_HZ: tuple[float, float] = (12000.0, 16000.0)
PEAK_PROMINENCE: float = 0.15  # fraction of the response window's peak-to-peak
CLICK_FILE: re.Pattern = re.compile(r"^(\d{8})-(\d{4})-p\.txt$")
PYABR3_FILE: re.Pattern = re.compile(r"^(\d{4}-\d{2}-\d{2})_interleaved_plateau_(\d{3})_\d{3}\.p$")
EXCLUDED_NAME: re.Pattern = re.compile(r"KO|FF")  # knockout and FF subjects
# top-level directories left out of the survey
EXCLUDED_DATASETS: set[str] = {"Eveleen's ABRs", "JUN's ABRs"}  # preweaning rat pups
PYABR3_LABEL: str = "pyabr3 tones 12-16 kHz (reference)"
UCSD_LABEL: str = "UCSD demo clicks, plotted at 2026 (reference)"

ABRF: ABRFuncs = ABRFuncs()


def find_click_runs(root: Path) -> list[Path]:
    """Find the positive-polarity file of every ABR4 click run under root.

    Parameters
    ----------
    root : Path
        top of the ABR data tree

    Returns
    -------
    list[Path]
        sorted paths of the YYYYMMDD-HHMM-p.txt files (tone files carry a frequency
        in their name and are not matched), leaving out EXCLUDED_DATASETS and paths
        containing "KO" or "FF"
    """
    return sorted(
        p
        for p in root.rglob("*-p.txt")
        if CLICK_FILE.match(p.name)
        and p.relative_to(root).parts[0] not in EXCLUDED_DATASETS
        and not EXCLUDED_NAME.search(str(p.relative_to(root)))
    )


def measure_trace(
    wave: np.ndarray, sample_freq: float, window_ms: tuple[float, float], onset_ms: float
) -> Union[dict, None]:
    """Measure the peak spacing and first-peak latency of one averaged trace.

    Parameters
    ----------
    wave : np.ndarray
        unfiltered averaged response
    sample_freq : float
        sample rate of wave, Hz
    window_ms : tuple[float, float]
        start and end of the response window, ms from the start of the trace; the end
        is moved earlier if needed so that the window stays out of the baseline
    onset_ms : float
        time of stimulus onset, ms from the start of the trace

    Returns
    -------
    Union[dict, None]
        snr, peak_spacing_ms (median spacing of the first four peaks), first_peak_ms
        (from the start of the trace) and latency_ms (from stimulus onset); None if the
        trace fails the signal-to-noise criterion or has fewer than 3 peaks
    """
    timebase_ms: np.ndarray = np.arange(len(wave)) / sample_freq * 1e3
    baseline: np.ndarray = timebase_ms >= timebase_ms[-1] - BASELINE_MS
    window_end: float = min(window_ms[1], float(timebase_ms[-1]) - BASELINE_MS)
    window: np.ndarray = (timebase_ms >= window_ms[0]) & (timebase_ms <= window_ms[1])
    window &= timebase_ms <= window_end  # keep the response window out of the baseline
    filtered: np.ndarray = ABRF.filter(wave, 4, LPF, HPF, samplefreq=sample_freq)
    noise_sd: float = float(np.std(filtered[baseline]))
    segment: np.ndarray = filtered[window]
    amplitude: float = float(np.max(np.abs(segment)))
    if noise_sd == 0 or amplitude < SNR_FACTOR * noise_sd:
        return None
    peaks: np.ndarray = scipy.signal.find_peaks(
        segment, prominence=PEAK_PROMINENCE * np.ptp(segment)
    )[0]
    if len(peaks) < 3:
        return None
    peak_times: np.ndarray = timebase_ms[window][peaks[:4]]
    return {
        "snr": amplitude / noise_sd,
        "peak_spacing_ms": float(np.median(np.diff(peak_times))),
        "first_peak_ms": float(peak_times[0]),
        "latency_ms": float(peak_times[0] - onset_ms),
    }


def measure_run(pos_file: Path, root: Path) -> tuple[list[dict], str]:
    """Measure each usable trace of one ABR4 click run.

    Parameters
    ----------
    pos_file : Path
        the run's YYYYMMDD-HHMM-p.txt file
    root : Path
        top of the ABR data tree; the first directory below it names the dataset

    Returns
    -------
    tuple[list[dict], str]
        one row per usable trace, and "ok" or the reason the run was skipped
    """
    run: str = pos_file.name[:13]
    neg_file: Path = pos_file.with_name(f"{run}-n.txt")
    spl_file: Path = pos_file.with_name(f"{run}-SPL.txt")
    if not neg_file.is_file():
        return [], "no -n file"
    if not spl_file.is_file():
        return [], "no -SPL file"
    try:
        levels: np.ndarray = np.atleast_1d(
            pd.read_csv(spl_file, header=None, sep=r"\s+").values.squeeze()
        ).astype(float)
        # click files store the highest level first; reverse to match the SPL list
        waves: np.ndarray = read_pn_pair(pos_file, neg_file, levels)[::-1]
    except (ValueError, pd.errors.ParserError, OSError):
        return [], "unreadable"
    if waves.shape[0] != len(levels) or not np.all(np.isfinite(waves)):
        return [], "levels do not match columns"

    subject_dir: Path = (
        pos_file.parent.parent if pos_file.parent.name == "Click" else pos_file.parent
    )
    rel_dir: Path = subject_dir.relative_to(root)
    rows: list[dict] = []
    level: float
    wave: np.ndarray
    for level, wave in zip(levels, waves):
        if level < MIN_LEVEL:
            continue
        result: Union[dict, None] = measure_trace(
            wave, abr4_sample_freq(run), RESPONSE_WINDOW_MS, ONSET_MS
        )
        if result is None:
            continue
        rows.append(
            {
                "source": "ABR4 click",
                "date": datetime.strptime(run[:8], "%Y%m%d"),
                "dataset": rel_dir.parts[0],
                "directory": str(rel_dir),
                "run": run,
                "level_db": level,
                "freq_hz": np.nan,
                **result,
            }
        )
    return rows, "ok"


def survey(root: Path, every: int) -> tuple[pd.DataFrame, dict[str, int]]:
    """Measure every `every`-th ABR4 click run under root.

    Parameters
    ----------
    root : Path
        top of the ABR data tree
    every : int
        use one run in this many (1 = all)

    Returns
    -------
    tuple[pd.DataFrame, dict[str, int]]
        one row per usable trace, and the number of runs per outcome
    """
    runs: list[Path] = find_click_runs(root)[::every]
    outcomes: dict[str, int] = {}
    rows: list[dict] = []
    i: int
    pos_file: Path
    for i, pos_file in enumerate(runs):
        run_rows, outcome = measure_run(pos_file, root)
        if outcome == "ok" and len(run_rows) == 0:
            outcome = "no trace met the criteria"
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        rows.extend(run_rows)
        if (i + 1) % 25 == 0:
            print(f"    {i + 1:d} / {len(runs):d} runs", flush=True)
    return pd.DataFrame(rows), outcomes


def parse_pyabr3_list(value: Union[str, list]) -> list[float]:
    """Parse a pyabr3 protocol list: a literal list, or an np.linspace/np.arange expression.

    pyabr3 stores, e.g., dblist as "np.linspace(10.0, 90.0, 9)" and evaluates it with
    eval(); only these two numpy calls are accepted here.

    Parameters
    ----------
    value : Union[str, list]
        the protocol entry

    Returns
    -------
    list[float]
        the values

    Raises
    ------
    ValueError
        if the expression is not a literal list or one of the two numpy calls
    """
    if not isinstance(value, str):
        return [float(v) for v in value]
    call: Union[re.Match, None] = re.fullmatch(r"\s*np\.(linspace|arange)\((.*)\)\s*", value)
    if call is not None:
        args: tuple = ast.literal_eval(f"({call.group(2)},)")
        return [float(v) for v in getattr(np, call.group(1))(*args)]
    return [float(v) for v in ast.literal_eval(value)]


def measure_pyabr3_tones(ip_dir: Path, root: Path) -> list[dict]:
    """Measure the 12-16 kHz traces of the pyabr3 interleaved-plateau series in one directory.

    The traces are averaged with pyabr3's ABRFileReader.average_across_traces, which
    returns them at 100 kHz with 1 ms before the stimulus, as analyze_abr.py uses it.

    Parameters
    ----------
    ip_dir : Path
        an interleaved_plateau directory of .p files
    root : Path
        top of the data tree; the first directory below it names the dataset

    Returns
    -------
    list[dict]
        one row per usable trace (TONE_REFERENCE_HZ, at least MIN_LEVEL dB SPL)
    """
    series: dict[tuple[str, int], Path] = {}
    p: Path
    for p in sorted(ip_dir.glob("*.p")):
        m: Union[re.Match, None] = PYABR3_FILE.match(p.name)
        if m is not None:
            series.setdefault((m.group(1), int(m.group(2))), p)
    reader: ABRFileReader = ABRFileReader()
    rel_dir: Path = ip_dir.parent.relative_to(root)
    rows: list[dict] = []
    for (date, index), first_file in series.items():
        protocol: dict = reader.read_abr_file(first_file)["protocol"]
        dblist: list[float] = parse_pyabr3_list(protocol["stimuli"]["dblist"])
        frlist: list[float] = parse_pyabr3_list(protocol["stimuli"]["freqlist"])
        abr, _, sample_rate, _ = reader.average_across_traces(ip_dir, index, protocol, date)
        abr = abr.reshape(len(dblist), len(frlist), -1)
        for i, level in enumerate(dblist):
            for j, freq in enumerate(frlist):
                if level < MIN_LEVEL or not (TONE_REFERENCE_HZ[0] <= freq <= TONE_REFERENCE_HZ[1]):
                    continue
                result = measure_trace(abr[i, j], sample_rate, RESPONSE_WINDOW_MS, ONSET_MS)
                if result is None:
                    continue
                rows.append(
                    {
                        "source": "pyabr3 tone",
                        "date": datetime.strptime(date, "%Y-%m-%d"),
                        "dataset": PYABR3_LABEL,
                        "directory": str(rel_dir),
                        "run": f"{date}_interleaved_plateau_{index:03d}",
                        "level_db": float(level),
                        "freq_hz": float(freq),
                        **result,
                    }
                )
    return rows


def pyabr3_reference(root: Path) -> list[dict]:
    """Measure every pyabr3 interleaved-plateau directory at <root>/<dataset>/<subject>/.

    Parameters
    ----------
    root : Path
        top of the ABR data tree

    Returns
    -------
    list[dict]
        rows from measure_pyabr3_tones for all subjects, leaving out the same
        datasets and KO/FF subjects as the click survey
    """
    rows: list[dict] = []
    ip_dir: Path
    for ip_dir in sorted(root.glob("*/*/[Ii]nterleaved_plateau*")):
        rel: Path = ip_dir.relative_to(root)
        if rel.parts[0] in EXCLUDED_DATASETS or EXCLUDED_NAME.search(str(rel)):
            continue
        print(f"    pyabr3: {rel!s}", flush=True)
        rows.extend(measure_pyabr3_tones(ip_dir, root))
    return rows


def ucsd_reference(demo_dir: Path) -> list[dict]:
    """Measure the click traces in the UCSD abranalysis demo CSV files.

    Parameters
    ----------
    demo_dir : Path
        directory holding the demo .csv files (Freq(Hz) 100 marks a click)

    Returns
    -------
    list[dict]
        one row per usable click trace, dated UCSD_PLOT_DATE
    """
    rows: list[dict] = []
    csv_file: Path
    for csv_file in sorted(demo_dir.glob("*.csv")):
        df: pd.DataFrame = pd.read_csv(csv_file, low_memory=False)
        clicks: pd.DataFrame = df[(df["Freq(Hz)"] == 100.0) & (df["Level(dB)"] >= MIN_LEVEL)]
        for _, r in clicks.iterrows():
            nsamps: int = int(r["No. Samps."])
            wave: np.ndarray = r[[str(k) for k in range(nsamps)]].to_numpy(dtype=float)
            sample_freq: float = 1e6 / float(r["Samp. Per."])
            result = measure_trace(wave, sample_freq, UCSD_WINDOW_MS, UCSD_ONSET_MS)
            if result is None:
                continue
            rows.append(
                {
                    "source": "UCSD demo click",
                    "date": UCSD_PLOT_DATE,
                    "dataset": UCSD_LABEL,
                    "directory": csv_file.name,
                    "run": f"subject {r['Sub. ID']}",
                    "level_db": float(r["Level(dB)"]),
                    "freq_hz": np.nan,
                    **result,
                }
            )
    return rows


def plot_survey(df: pd.DataFrame, outdir: Path, title: str, suffix: str = "") -> tuple[Path, Path]:
    """Plot peak spacing and wave I latency against date, with the legend as a separate table.

    Parameters
    ----------
    df : pd.DataFrame
        rows from survey(), pyabr3_reference() and ucsd_reference()
    outdir : Path
        directory for the figures
    title : str
        figure title
    suffix : str, optional
        added to the file names (e.g. "_every50"), by default ""

    Returns
    -------
    tuple[Path, Path]
        paths of the plot and of the legend table (PDF)
    """
    mpl.rcParams["text.usetex"] = False  # an imported module turns LaTeX text on
    references: list[str] = [PYABR3_LABEL, UCSD_LABEL]
    datasets: list[str] = sorted(set(df["dataset"].unique()) - set(references))
    colors: list = list(matplotlib.colormaps["tab10"].colors)
    markers: list[str] = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h"]
    style: dict[str, dict] = {
        ds: {
            "color": colors[i % len(colors)],
            "marker": markers[(i // len(colors)) % len(markers)],
            "markeredgewidth": 0,
            "alpha": 0.75,
            "ms": 4,
        }
        for i, ds in enumerate(datasets)
    }
    style[PYABR3_LABEL] = {"color": "k", "marker": "o", "markerfacecolor": "none", "ms": 6}
    style[UCSD_LABEL] = {"color": "k", "marker": "*", "ms": 11}

    fig, axs = mpl.subplots(2, 1, figsize=(12, 9), sharex=True)
    measures: list[tuple[str, str]] = [
        ("peak_spacing_ms", "Median peak spacing (ms)"),
        ("latency_ms", "First peak (wave I) latency\nafter stimulus onset (ms)"),
    ]
    abr4: pd.DataFrame = df[df["source"] == "ABR4 click"]
    for ax, (column, ylabel) in zip(axs, measures):
        median_value: float = float(abr4[column].median())
        ymax: float = max(2.2, float(df[column].quantile(0.995)) * 1.05)
        for factor, label in ((1.0, "ABR4 median"), (2.0, "2x"), (0.5, "0.5x")):
            if median_value * factor > ymax:
                continue
            ax.axhline(median_value * factor, color="0.6", lw=0.8, ls="-" if factor == 1 else "--")
            ax.text(
                1.002,
                median_value * factor,
                label,
                transform=ax.get_yaxis_transform(),
                fontsize=8,
                va="center",
                color="0.4",
            )
        for ds in datasets + references:
            d: pd.DataFrame = df[df["dataset"] == ds]
            if not d.empty:
                ax.plot(d["date"], d[column], linestyle="none", **style[ds])
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    axs[1].set_xlabel("Recording date")
    axs[1].xaxis.set_major_locator(mdates.YearLocator())
    axs[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axs[0].set_title(title, fontsize=10)
    fig.tight_layout()
    plot_file: Path = Path(outdir, f"click_timing_vs_date{suffix:s}.pdf")
    fig.savefig(plot_file)
    fig.savefig(plot_file.with_suffix(".png"), dpi=150)
    mpl.close(fig)

    table: pd.DataFrame = (
        df.groupby("dataset")
        .agg(
            first=("date", "min"),
            last=("date", "max"),
            runs=("run", "nunique"),
            points=("run", "size"),
            spacing_ms=("peak_spacing_ms", "median"),
            latency_ms=("latency_ms", "median"),
        )
        .reindex(datasets + [r for r in references if r in set(df["dataset"])])
        .reset_index()
    )
    nrows: int = len(table)
    fig, ax = mpl.subplots(1, 1, figsize=(10, 0.3 * nrows + 0.8))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(nrows + 0.5, -1)
    headers: list[tuple[float, str]] = [
        (0.04, "Directory"),
        (0.50, "First"),
        (0.60, "Last"),
        (0.70, "Runs"),
        (0.76, "Points"),
        (0.83, "Spacing ms"),
        (0.92, "Latency ms"),
    ]
    for x, h in headers:
        ax.text(x, -0.5, h, fontsize=9, fontweight="bold", va="center")
    for i, r in table.iterrows():
        s: dict = style[r["dataset"]]
        ax.plot(
            0.015,
            i,
            linestyle="none",
            marker=s["marker"],
            color=s["color"],
            markerfacecolor=s.get("markerfacecolor", s["color"]),
            ms=7,
        )
        cells: list[tuple[float, str]] = [
            (0.04, r["dataset"]),
            (0.50, f"{r['first']:%Y-%m-%d}"),
            (0.60, f"{r['last']:%Y-%m-%d}"),
            (0.70, f"{r['runs']:d}"),
            (0.76, f"{r['points']:d}"),
            (0.83, f"{r['spacing_ms']:.2f}"),
            (0.92, f"{r['latency_ms']:.2f}"),
        ]
        for x, text in cells:
            ax.text(x, i, text, fontsize=8.5, va="center")
    fig.tight_layout()
    legend_file: Path = Path(outdir, f"click_timing_legend{suffix:s}.pdf")
    fig.savefig(legend_file)
    fig.savefig(legend_file.with_suffix(".png"), dpi=150)
    mpl.close(fig)
    table.to_csv(Path(outdir, f"click_timing_legend{suffix:s}.csv"), index=False)
    return plot_file, legend_file


def main() -> None:
    """Run the survey from the command line and write the table and figures."""
    parser = argparse.ArgumentParser(description="Click ABR timing survey across ABR4 recordings")
    parser.add_argument("--root", type=Path, default=ABR_ROOT, help="top of the ABR data tree")
    parser.add_argument("--every", type=int, default=1, help="use one run in this many (1 = all)")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR, help="directory for the results")
    parser.add_argument("--ucsd", type=Path, default=UCSD_DEMO_DIR, help="UCSD demo files")
    args = parser.parse_args()

    version: str = get_version_string()
    print(f"click_timing  version {version}")
    args.out.mkdir(exist_ok=True)
    df, outcomes = survey(args.root, args.every)
    print("ABR4 click runs by outcome:")
    for outcome, n in sorted(outcomes.items(), key=lambda kv: -kv[1]):
        print(f"    {n:5d}  {outcome:s}")
    reference_rows: list[dict] = pyabr3_reference(args.root) + ucsd_reference(args.ucsd)
    df = pd.concat([df, pd.DataFrame(reference_rows)], ignore_index=True)
    if df.empty:
        print("No trace met the criteria; nothing to plot.")
        return
    suffix: str = "" if args.every == 1 else f"_every{args.every:d}"
    df.to_csv(Path(args.out, f"click_timing{suffix}.csv"), index=False)
    title: str = (
        f"ABR timing: ABR4 clicks (1 in {args.every:d} runs; 2022-01-01 to 2025-12-30 read at "
        f"50 kHz) and references, "
        f">= {MIN_LEVEL:.0f} dB SPL, response > {SNR_FACTOR:.0f} SD of baseline  "
        f"[abrplotting {version}]"
    )
    plot_file, legend_file = plot_survey(df, args.out, title, suffix)
    for source, d in df.groupby("source"):
        print(f"{source:16s}: {len(d):5d} traces from {d['run'].nunique():4d} runs")
    print(f"Wrote {plot_file}\n      {legend_file}")


if __name__ == "__main__":
    main()
