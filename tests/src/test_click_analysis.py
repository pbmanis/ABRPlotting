"""Tests for the database-driven analysis (abrplotting.dataset_analysis) and the click plots
(abrplotting.click_analysis), and the plot styles (abrplotting.plot_styles)."""

import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure

from abrplotting.click_analysis import plot_click_stack, plot_click_summary, write_click_stacks
from abrplotting.database import open_database
from abrplotting.dataset_analysis import RESULT_COLUMNS, LevelSeries, analyze_dataset
from abrplotting.plot_styles import DEFAULT_COLORS, load_plot_styles
from abrplotting.scan_data import load_results_root, scan_root

ABR_ROOT: Path = Path("/Volumes/Pegasus_004/ManisLab_Data3/abr_data")
DATASET: str = "Reggie_CBA_Age"
SUBJECTS: list[str] = ["CBA_F_N000_p18_NT", "CBA_F_N003_p27_NT", "CBA_F_N019_p269_NT"]


def synthetic_results() -> pd.DataFrame:
    """Two levels for four subjects in three groups; one subject is excluded."""
    rows: list[dict] = []
    subjects: list[tuple[str, str, bool]] = [
        ("s1", "Young Adult", False),
        ("s2", "Pubescent", False),
        ("s3", "new group", False),  # no style: takes DEFAULT_COLORS[0]
        ("s4", "Pubescent", True),
    ]
    for subject, group, excluded in subjects:
        for spl, amplitude in ((40.0, 0.5), (80.0, 2.0)):
            rows.append(
                {"dataset": DATASET, "subject": subject, "group": group, "excluded": excluded,
                 "run": "20230124-1145", "spl": spl, "wave1_pn_uv": amplitude,
                 "threshold_db": 35.0}
            )  # fmt: skip
    return pd.DataFrame(rows, columns=list(RESULT_COLUMNS))


def test_plot_styles_file() -> None:
    """The styles file gives group looks and the dataset group order."""
    styles: dict = load_plot_styles()
    assert styles["groups"]["Pubescent"] == {"color": "#5DBB63FF", "marker": "o"}
    assert styles["datasets"][DATASET]["group_order"][0] == "Preweaning"


def test_summary_groups_order_and_exclusions() -> None:
    """Groups follow the dataset order, then the rest; excluded subjects are left out."""
    figure: Figure = plot_click_summary(synthetic_results(), load_plot_styles(), DATASET)
    ax_io, ax_thr = figure.axes
    labels: list[str] = [text.get_text() for text in ax_io.get_legend().get_texts()]
    assert labels == ["Pubescent (n=1)", "Young Adult (n=1)", "new group (n=1)"]
    assert [tick.get_text() for tick in ax_thr.get_xticklabels()] == [
        "Pubescent",
        "Young Adult",
        "new group",
    ]
    assert "1 excluded subjects not shown" in figure._suptitle.get_text()
    points: list = [c for c in ax_thr.collections if isinstance(c, PathCollection)]
    new_group_color = points[-1].get_facecolor()[0]
    assert np.allclose(new_group_color[:3], [0x1F / 255, 0x77 / 255, 0xB4 / 255])
    assert DEFAULT_COLORS[0] == "#1F77B4"


def test_load_results_root(tmp_path: Path) -> None:
    """results_root is read for the computer; without it the error says what to add."""
    path: Path = tmp_path / "data_roots.toml"
    path.write_text(
        '[Lytle2]\nresults_root = "/Volumes/Results"\n\n[Lytle2.data_roots]\nx = "/x"\n'
        '\n[Tamalpais.data_roots]\nx = "/y"\n'
    )
    assert load_results_root(path, "Lytle2") == Path("/Volumes/Results")
    with pytest.raises(KeyError, match="add results_root"):
        load_results_root(path, "Tamalpais")


@pytest.mark.skipif(not ABR_ROOT.is_dir(), reason="ABR data volume not mounted")
def test_analyze_clicks_on_real_data(tmp_path: Path) -> None:
    """Three Reggie subjects: the baseline run gives the baseline threshold and is kept
    though excluded; a subject with only pyabr3 clicks is reported."""
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    for subject in SUBJECTS:
        scan_root(connection, "abr_data", ABR_ROOT, f"{DATASET}/{subject}")
    connection.execute("INSERT INTO datasets (dataset_id, name) VALUES (1, ?)", (DATASET,))
    connection.execute(
        "INSERT INTO dataset_members (dataset_id, session_id, group_name) "
        "SELECT 1, session_id, 'Pubescent' FROM sessions WHERE data_directory IN (?, ?, ?)",
        [f"{DATASET}/{subject}" for subject in SUBJECTS],
    )
    connection.execute(
        "INSERT INTO analysis_params (scope, scope_id, invert, min_latency_ms) "
        "VALUES ('dataset', 1, 1, 2.2)"
    )
    connection.execute(
        "UPDATE dataset_members SET exclude = 1, exclude_reason = 'test' WHERE session_id IN "
        "(SELECT session_id FROM sessions WHERE data_directory LIKE '%N000%')"
    )
    progress: list[str] = []
    results, click_runs, problems = analyze_dataset(
        connection, DATASET, {"abr_data": ABR_ROOT}, tmp_path / "csv", "click", progress.append
    )
    # every analyzed click run has its polarity checked and saved (none reversed here)
    flags: list[tuple] = [
        tuple(row)
        for row in connection.execute(
            "SELECT run_name, polarity_flag FROM runs WHERE stimulus = 'click' "
            "AND program = 'ABR4' ORDER BY run_name"
        )
    ]
    connection.close()
    assert flags == [("20230124-1145", 0), ("20250319-1222", 0)]
    assert progress == SUBJECTS
    assert problems == [("CBA_F_N003_p27_NT", "", "no ABR4 click runs")]
    n000: pd.DataFrame = results[results["subject"] == "CBA_F_N000_p18_NT"]
    assert len(n000) == 15 and n000["excluded"].all()
    assert n000["threshold_db"].iloc[0] == pytest.approx(31.7, abs=0.05)  # the baseline value
    assert set(results["subject"]) == {"CBA_F_N000_p18_NT", "CBA_F_N019_p269_NT"}
    assert Path(tmp_path, "csv", "CBA_F_N000_p18_NT_20230124-1145.csv").is_file()
    # the run's waveforms and peaks, for the stacks: P1 at 90 dB as in the baseline latmap
    run: LevelSeries = next(r for r in click_runs if r.subject == "CBA_F_N000_p18_NT")
    assert run.waves_uv.shape == (15, 1250) and run.excluded
    assert run.p1_ms[-1] == pytest.approx(2.7611, abs=1e-3)
    assert run.n1_ms[-1] > run.p1_ms[-1]


def synthetic_run(excluded: bool = False) -> LevelSeries:
    """Five levels of a damped sine starting at 2 ms; threshold 50 dB."""
    t: np.ndarray = np.arange(0.0, 12.0, 0.02)
    spls: np.ndarray = np.array([30.0, 40.0, 50.0, 60.0, 70.0])
    shape: np.ndarray = np.where(t > 2.0, np.sin(2 * np.pi * (t - 2.0)) * np.exp(-(t - 2.0)), 0.0)
    waves: np.ndarray = np.array([shape * (spl - 30.0) / 20.0 for spl in spls])
    return LevelSeries(
        subject="CBA_F_N000_p18_NT", run="20230124-1145", frequency_hz=None,
        group="Preweaning",
        excluded=excluded, exclude_reason="test" if excluded else None, spls=spls, t_ms=t,
        waves_uv=waves, threshold_db=50.0,
        p1_ms=np.full(5, 2.25), n1_ms=np.full(5, 2.75),
        p1n1_uv=np.full(5, 1.0),
    )  # fmt: skip


def test_click_stack() -> None:
    """Levels rise from bottom to top; the threshold trace is red; excluded runs say so."""
    figure: Figure = plot_click_stack(synthetic_run(excluded=True))
    ax = figure.axes[0]
    traces: list = [line for line in ax.get_lines() if len(line.get_xdata()) > 10]
    offsets: list[float] = [float(np.median(line.get_ydata())) for line in traces]
    assert offsets == sorted(offsets)  # 30 dB at the bottom
    colors: list[str] = [line.get_color() for line in traces]
    assert colors == ["#9E9E9E", "#9E9E9E", "#C62828", "black", "black"]
    markers: list[str] = [line.get_marker() for line in ax.get_lines() if line.get_marker() in "^v"]
    assert markers.count("^") == 3 and markers.count("v") == 3  # at and above threshold
    assert "EXCLUDED: test" in ax.get_title(loc="left")


def test_write_click_stacks(tmp_path: Path) -> None:
    """One page per run."""
    path: Path = write_click_stacks([synthetic_run(), synthetic_run()], tmp_path / "s.pdf")
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", path.read_bytes())) == 2  # not /Pages
