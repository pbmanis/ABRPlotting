"""Tests for the main window (abrplotting.gui.main_window), run offscreen."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sqlite3  # noqa: E402
from collections.abc import Iterator  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from PyQt6 import QtCore, QtWidgets  # noqa: E402

from abrplotting.database import open_database  # noqa: E402
from abrplotting.dataset_analysis import RESULT_COLUMNS, LevelSeries  # noqa: E402
from abrplotting.gui.main_window import MEMBER_ROLE, MainWindow  # noqa: E402
from abrplotting.scan_data import scan_root  # noqa: E402
from abrplotting.version import get_version_string  # noqa: E402

ABR_ROOT: Path = Path("/Volumes/Pegasus_004/ManisLab_Data3/abr_data")
DATASET: str = "Reggie_CBA_Age"
# (subject folder, group, excluded reason)
MEMBERS: list[tuple[str, str, str | None]] = [
    ("CBA_F_N002_p27_NT", "Pubescent", None),
    ("CBA_F_N003_p27_NT", "Pubescent", "only 4 levels"),
    ("CBA_F_N013_p210_NT", "Mature Adult", None),
]


@pytest.fixture(scope="module")
def app() -> QtWidgets.QApplication:
    """One QApplication for the module."""
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def make_catalog(path: Path) -> None:
    """A catalog with MEMBERS in one dataset, and dataset and subject parameters."""
    connection: sqlite3.Connection = open_database(path)
    connection.execute("INSERT INTO datasets (dataset_id, name) VALUES (1, ?)", (DATASET,))
    for i, (folder, group, reason) in enumerate(MEMBERS, start=1):
        connection.execute("INSERT INTO subjects (subject_id) VALUES (?)", (i,))
        connection.execute(
            "INSERT INTO sessions (session_id, subject_id, date, data_root, data_directory) "
            "VALUES (?, ?, '2024-11-13', 'abr_data', ?)",
            (i, i, f"{DATASET}/{folder}"),
        )
        connection.execute(
            "INSERT INTO dataset_members (dataset_id, session_id, group_name, exclude, "
            "exclude_reason) VALUES (1, ?, ?, ?, ?)",
            (i, group, int(reason is not None), reason),
        )
    connection.execute(
        "INSERT INTO analysis_params (scope, scope_id, hpf_hz, lpf_hz, invert) "
        "VALUES ('dataset', 1, 300, 3000, 1)"
    )
    connection.execute(
        "INSERT INTO analysis_params (scope, scope_id, fit_index) VALUES ('subject', 1, 4)"
    )
    # click runs: N002's looks upside down, N013's is ok
    connection.executemany(
        "INSERT INTO runs (session_id, run_name, stimulus, program, folder, polarity_flag) "
        "VALUES (?, ?, 'click', 'ABR4', 'Click', ?)",
        [(1, "20241113-1315", 1), (3, "20241113-1500", 0)],
    )
    connection.commit()
    connection.close()


@pytest.fixture
def window(app: QtWidgets.QApplication, tmp_path: Path) -> Iterator[MainWindow]:
    """The main window on the synthetic catalog, with results going to tmp_path."""
    make_catalog(tmp_path / "catalog.sqlite")
    main: MainWindow = MainWindow(
        tmp_path / "catalog.sqlite", {"abr_data": tmp_path / "data"}, tmp_path / "results"
    )
    yield main
    main.close()


def member_items(main: MainWindow) -> dict[str, QtWidgets.QTreeWidgetItem]:
    """Subject folder name -> its tree item."""
    items: dict[str, QtWidgets.QTreeWidgetItem] = {}
    iterator = QtWidgets.QTreeWidgetItemIterator(main.tree)
    while iterator.value() is not None:
        item: QtWidgets.QTreeWidgetItem = iterator.value()
        data = item.data(0, MEMBER_ROLE)
        if data is not None and data[1] is not None:
            items[item.text(0).split()[0]] = item
        iterator += 1
    return items


def synthetic_analysis() -> dict:
    """An analysis of the three members: one click run each, two levels."""
    t: np.ndarray = np.arange(0.0, 12.0, 0.02)
    shape: np.ndarray = np.where(t > 2.0, np.sin(2 * np.pi * (t - 2.0)) * np.exp(-(t - 2.0)), 0.0)
    rows: list[dict] = []
    series: list[LevelSeries] = []
    for folder, group, reason in MEMBERS:
        series.append(
            LevelSeries(
                subject=folder, run="20241113-1315", frequency_hz=None, group=group,
                excluded=reason is not None, exclude_reason=reason,
                spls=np.array([40.0, 80.0]), t_ms=t, waves_uv=np.array([0.2 * shape, shape]),
                threshold_db=50.0, p1_ms=np.array([2.25, 2.25]), n1_ms=np.array([2.75, 2.75]),
                p1n1_uv=np.array([0.2, 1.0]),
            )
        )  # fmt: skip
        for spl, amplitude in ((40.0, 0.2), (80.0, 1.0)):
            rows.append(
                {"dataset": DATASET, "subject": folder, "group": group,
                 "excluded": reason is not None, "exclude_reason": reason,
                 "run": "20241113-1315", "spl": spl, "wave1_pn_uv": amplitude,
                 "threshold_db": 50.0}
            )  # fmt: skip
    return {
        "dataset": DATASET,
        "stimulus": "click",
        "results": pd.DataFrame(rows, columns=list(RESULT_COLUMNS)),
        "series": series,
        "problems": [("CBA_F_N013_p210_NT", "", "no ABR4 click runs")],
        "csv_folder": Path("unused"),
    }


def test_title_shows_version(window: MainWindow) -> None:
    """The title bar shows the version and commit."""
    assert window.windowTitle() == f"ABRPlotting {get_version_string():s}"


def test_tree_marks_excluded(window: MainWindow) -> None:
    """Every member is listed; the excluded one is gray, italic and gives its reason."""
    items: dict[str, QtWidgets.QTreeWidgetItem] = member_items(window)
    assert set(items) == {folder for folder, _, _ in MEMBERS}
    excluded: QtWidgets.QTreeWidgetItem = items["CBA_F_N003_p27_NT"]
    assert excluded.text(0).endswith("[excluded: only 4 levels]")
    assert excluded.font(0).italic()
    assert excluded.foreground(0).color().name() == "#9e9e9e"
    assert not items["CBA_F_N002_p27_NT"].font(0).italic()
    assert excluded.parent().text(0) == "Pubescent"


def parameter_rows(main: MainWindow) -> dict[str, tuple[str, str]]:
    """Parameter -> (value, scope) as the Parameters dock shows them."""
    return {
        main.params_table.item(r, 0).text(): (
            main.params_table.item(r, 1).text(),
            main.params_table.item(r, 2).text(),
        )
        for r in range(main.params_table.rowCount())
    }


def test_selecting_shows_parameters(window: MainWindow) -> None:
    """The Parameters dock lists every parameter with the scope its value comes from, the
    program defaults included, and the polarity check of each click run."""
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    rows: dict[str, tuple[str, str]] = parameter_rows(window)
    expected: dict[str, tuple[str, str]] = {
        "fit_index": ("4", "subject"),
        "hpf_hz": ("300.0", "dataset"),
        "invert": ("1", "dataset"),
        "lpf_hz": ("3000.0", "dataset"),
        "min_latency_ms": ("0.0", "default (program)"),
        "p1_after_ms": ("0.5", "default (program)"),
        "p1_noise_factor": ("2.5", "default (program)"),
        "max_dur_ms": ("", "not set"),
        "polarity 20241113-1315": ("upside down?", "polarity check"),
    }
    assert {name: rows[name] for name in expected} == expected


def test_save_parameter(window: MainWindow, tmp_path: Path) -> None:
    """A value saved for the session overrides the default; clearing it brings it back; a
    value that is not a number is not saved."""
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    window.save_parameter("min_latency_ms", "3.5", "session")
    assert parameter_rows(window)["min_latency_ms"] == ("3.5", "session")
    window.save_parameter("invert", "0", "subject")
    assert parameter_rows(window)["invert"] == ("0", "subject")
    connection: sqlite3.Connection = sqlite3.connect(tmp_path / "catalog.sqlite")
    assert connection.execute(
        "SELECT min_latency_ms FROM analysis_params WHERE scope = 'session' AND scope_id = 1"
    ).fetchone() == (3.5,)
    connection.close()
    window.save_parameter("min_latency_ms", "", "session")
    assert parameter_rows(window)["min_latency_ms"] == ("0.0", "default (program)")
    window.save_parameter("p1_after_ms", "late", "session")
    assert "not a number" in window.log.toPlainText()
    assert parameter_rows(window)["p1_after_ms"] == ("0.5", "default (program)")


def test_analysis_shows_summary_waveforms_and_io(window: MainWindow) -> None:
    """After an analysis: the summary is drawn, and a subject shows its stacks and IO."""
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    window.analysis_done(synthetic_analysis())
    assert window.summary_layout.count() == 1
    assert len(window.waveforms.ci.items) == 1  # one click run: one stack
    curves: list = window.io_plot.getPlotItem().listDataItems()
    assert len(curves) == 1  # the subject only: the other Pubescent member is excluded
    assert "no ABR4 click runs" in window.log.toPlainText()


def test_exclusion_is_saved_and_shown(window: MainWindow, tmp_path: Path) -> None:
    """Excluding a subject saves it with the reason, marks it, and updates the analysis."""
    window.analysis_done(synthetic_analysis())
    window.tree.setCurrentItem(member_items(window)["CBA_F_N013_p210_NT"])
    window.set_exclusion(1, 3, "noisy baseline")
    connection: sqlite3.Connection = sqlite3.connect(tmp_path / "catalog.sqlite")
    assert connection.execute(
        "SELECT exclude, exclude_reason FROM dataset_members WHERE session_id = 3"
    ).fetchone() == (1, "noisy baseline")
    connection.close()
    assert member_items(window)["CBA_F_N013_p210_NT"].font(0).italic()
    results: pd.DataFrame = window.analysis["results"]
    assert results.loc[results["subject"] == "CBA_F_N013_p210_NT", "excluded"].all()
    window.set_exclusion(1, 3, None)  # and back
    assert not member_items(window)["CBA_F_N013_p210_NT"].font(0).italic()


def test_export(window: MainWindow, tmp_path: Path) -> None:
    """Export writes the results, problems, summary and stacks for the dataset."""
    window.analysis_done(synthetic_analysis())
    window.export()
    written: set[str] = {p.name for p in Path(tmp_path, "results", DATASET).iterdir()}
    assert written == {
        "click_results.csv",
        "click_problems.csv",
        "click_summary.pdf",
        "click_stacks.pdf",
    }


@pytest.mark.skipif(not ABR_ROOT.is_dir(), reason="ABR data volume not mounted")
def test_analysis_runs_in_worker_thread(app: QtWidgets.QApplication, tmp_path: Path) -> None:
    """Analyze a one-member dataset from real data through the worker thread."""
    connection: sqlite3.Connection = open_database(tmp_path / "catalog.sqlite")
    scan_root(connection, "abr_data", ABR_ROOT, f"{DATASET}/CBA_F_N000_p18_NT")
    connection.execute("INSERT INTO datasets (dataset_id, name) VALUES (1, ?)", (DATASET,))
    connection.execute(
        "INSERT INTO dataset_members (dataset_id, session_id) SELECT 1, session_id FROM sessions"
    )
    connection.commit()
    connection.close()
    main: MainWindow = MainWindow(
        tmp_path / "catalog.sqlite", {"abr_data": ABR_ROOT}, tmp_path / "results"
    )
    main.tree.setCurrentItem(next(iter(member_items(main).values())))
    main.start_analysis()
    deadline: QtCore.QDeadlineTimer = QtCore.QDeadlineTimer(60000)
    while main.thread is not None and not deadline.hasExpired():
        app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 50)
    assert main.analysis is not None
    assert main.analysis["results"]["subject"].unique().tolist() == ["CBA_F_N000_p18_NT"]
    assert len(main.waveforms.ci.items) == 1
    # changing a setting re-analyzes the subject in the worker thread
    main.save_parameter("min_latency_ms", "2.2", "session")
    deadline = QtCore.QDeadlineTimer(60000)
    while main.thread is not None and not deadline.hasExpired():
        app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 50)
    assert "Re-analyzed CBA_F_N000_p18_NT." in main.log.toPlainText()
    assert len(main.analysis["series"]) == 1
    assert main.analysis["results"]["subject"].unique().tolist() == ["CBA_F_N000_p18_NT"]
    main.close()


def test_tree_marks_polarity(window: MainWindow) -> None:
    """A subject with a click run flagged as upside down is marked, in orange, with a tip."""
    items: dict[str, QtWidgets.QTreeWidgetItem] = member_items(window)
    flagged: QtWidgets.QTreeWidgetItem = items["CBA_F_N002_p27_NT"]
    assert flagged.text(0).endswith("[polarity?]")
    assert flagged.foreground(0).color().name() == "#e65100"
    assert "reversed" in flagged.toolTip(0)
    assert "[polarity?]" not in items["CBA_F_N013_p210_NT"].text(0)
