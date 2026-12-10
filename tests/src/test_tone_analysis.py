"""Tests for the tone plots (abrplotting.tone_analysis) and tone analysis from the catalog."""

import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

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


def test_write_tone_grids(tmp_path: Path) -> None:
    """One page per subject and run."""
    series: list[LevelSeries] = [
        tone_series(3000.0, 1.0),
        tone_series(10000.0, 1.0),
        tone_series(3000.0, 1.0, subject="s2"),
    ]
    path: Path = write_tone_grids(series, tmp_path / "grids.pdf")
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", path.read_bytes())) == 2


def test_tone_summary() -> None:
    """Thresholds vs frequency by group, in the dataset's group order; excluded left out."""
    rows: list[dict] = []
    for subject, group, excluded in (("s1", "NE115", False), ("s2", "Sham", False),
                                     ("s3", "Sham", True)):  # fmt: skip
        for frequency, threshold in ((4000.0, 40.0), (16000.0, 30.0)):
            rows.append(
                {"subject": subject, "group": group, "excluded": excluded, "run": "r",
                 "frequency_hz": frequency, "spl": 80.0, "threshold_db": threshold}
            )  # fmt: skip
    results: pd.DataFrame = pd.DataFrame(rows, columns=list(RESULT_COLUMNS))
    figure: Figure = plot_tone_summary(results, load_plot_styles(), "Reggie_NIHL")
    ax = figure.axes[0]
    labels: list[str] = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == ["Sham (n=1)", "NE115 (n=1)"]  # Reggie_NIHL order: Sham, NE106, NE115
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["4", "16"]
    assert "1 excluded subjects not shown" in figure._suptitle.get_text()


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
