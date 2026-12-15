"""Tests for the main window (abrplotting.gui.main_window), run offscreen."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sqlite3  # noqa: E402
from collections.abc import Iterator  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyqtgraph as pg  # noqa: E402
import pytest  # noqa: E402
from PyQt6 import QtCore, QtTest, QtWidgets  # noqa: E402

from abrplotting.database import open_database  # noqa: E402
from abrplotting.click_analysis import ML_COLOR  # noqa: E402
from abrplotting.dataset_analysis import RESULT_COLUMNS, LevelSeries, save_analysis  # noqa: E402
from abrplotting.gui.main_window import (  # noqa: E402
    HASH_CHARS,
    HELP_COLUMNS,
    HELP_ROLE,
    MEMBER_ROLE,
    PARAM_ROLE,
    RUN_ROLE,
    MainWindow,
    ScaleBar,
    TraceCurve,
    bar_length,
)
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
                 "run": "20241113-1315", "run_excluded": False, "run_exclude_reason": None,
                 "spl": spl, "wave1_pn_uv": amplitude,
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
    """Parameter (its column; the name shown for a polarity row or a run's row) -> (value,
    scope) as the Parameters dock shows them."""
    table: QtWidgets.QTableWidget = main.params_table
    return {
        (
            table.item(r, 0).text()
            if table.item(r, 0).data(RUN_ROLE) is not None
            else table.item(r, 0).data(PARAM_ROLE) or table.item(r, 0).text()
        ): (
            table.item(r, 1).text(),
            table.item(r, 3).text(),
        )
        for r in range(table.rowCount())
    }


def test_selecting_shows_parameters(window: MainWindow) -> None:
    """The Parameters dock lists every parameter with the scope its value comes from, the
    program defaults included, and the polarity check of each click run."""
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    rows: dict[str, tuple[str, str]] = parameter_rows(window)
    expected: dict[str, tuple[str, str]] = {
        "fit_index": ("4", "subject"),
        "hpf_hz": ("300.0", "dataset"),
        "invert": ("True", "dataset"),
        "lpf_hz": ("3000.0", "dataset"),
        "min_latency_ms": ("-1.0", "default (program)"),  # the trace start
        "p1_after_ms": ("0.5", "default (program)"),
        "p1_noise_factor": ("2.5", "default (program)"),
        "max_dur_ms": ("", "not set"),
        "average_repeats": ("False", "default (program)"),
        "Polarity 20241113-1315": ("Upside down?", "polarity check"),
    }
    assert {name: rows[name] for name in expected} == expected


def test_parameter_order_and_units(window: MainWindow) -> None:
    """The rows are grouped: acquisition settings with the polarity check and Invert, then
    the thresholds, the P1 picker, and Scale and V Scale last; each with its unit."""
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    table: QtWidgets.QTableWidget = window.params_table
    names: list[str] = [table.item(r, 0).text() for r in range(table.rowCount())]
    assert names[:4] == ["Average Repeats", "Sample Rate", "Polarity 20241113-1315", "Invert"]
    # the latency reference of each run follows Speaker Distance
    references: list[str] = [name for name in names if name.startswith("Latency Reference ")]
    assert "Latency Reference 20241113-1315" in references
    assert names[4 : 7 + len(references) + 3] == [
        "LPF", "HPF", "Speaker Distance", *references,
        "Click Threshold", "Tone Threshold", "Click Threshold (Visual)",
    ]  # fmt: skip
    assert names[-2:] == ["Scale", "V Scale"]
    assert not any(name.startswith("ABRA") for name in names)  # not an ABRA dataset
    units: dict[str, str] = {names[r]: table.item(r, 2).text() for r in range(len(names))}
    assert (units["LPF"], units["Click Threshold"], units["Minimum Latency"]) == (
        "Hz", "× SD", "ms",
    )  # fmt: skip
    assert units["Click Threshold (Visual)"] == "dB SPL"


def test_latency_reference_and_speaker_distance(window: MainWindow) -> None:
    """A run's latency reference comes from its data until it is set for the run (or the
    dataset); Speaker Distance shows its acoustic delay."""
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    rows: dict[str, tuple[str, str]] = parameter_rows(window)
    assert rows["Latency Reference 20241113-1315"] == ("", "from the data (analyze)")
    table: QtWidgets.QTableWidget = window.params_table
    row: int = next(
        r for r in range(table.rowCount())
        if table.item(r, 0).text() == "Latency Reference 20241113-1315"
    )  # fmt: skip
    run_id: int = table.item(row, 0).data(RUN_ROLE)
    window.save_parameter("latency_reference_ms", "1.034", "run", run_id)
    assert parameter_rows(window)["Latency Reference 20241113-1315"] == ("1.034", "run")
    window.save_parameter("speaker_distance_cm", "5", "dataset")
    units: dict[str, str] = {
        table.item(r, 0).text(): table.item(r, 2).text() for r in range(table.rowCount())
    }
    assert units["Speaker Distance"] == "cm (0.145 ms delay)"


def test_abra_settings_for_abra_datasets(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ABRA's settings are shown for a dataset analyzed with ABRA, in points with their
    length in ms; they are set for the dataset only, and changing one from ABRA's value
    asks to confirm."""
    window.connection.execute("UPDATE datasets SET analysis_method = 'abra'")
    window.connection.commit()
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    table: QtWidgets.QTableWidget = window.params_table
    rows: dict[str, int] = {table.item(r, 0).text(): r for r in range(table.rowCount())}
    spacing: int = rows["ABRA Minimum Peak Spacing"]
    assert table.item(spacing, 1).text() == "18"
    assert table.item(spacing, 2).text() == "points (0.74 ms)"
    assert table.item(rows["ABRA Filter"], 1).text() == "True"
    scopes: list[list[str]] = []
    asked: list[str] = []

    def record(dialog: QtWidgets.QDialog) -> int:
        box: QtWidgets.QComboBox = dialog.findChildren(QtWidgets.QComboBox)[-1]
        scopes.append([box.itemText(i) for i in range(box.count())])
        dialog.findChild(QtWidgets.QLineEdit).setText("20")
        return QtWidgets.QDialog.DialogCode.Accepted

    def question(*args: object) -> QtWidgets.QMessageBox.StandardButton:
        asked.append(str(args[1]))
        return QtWidgets.QMessageBox.StandardButton.No

    monkeypatch.setattr(QtWidgets.QDialog, "exec", record)
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", question)
    window.edit_parameter(spacing, 1)
    assert scopes == [["dataset"]]
    assert asked == ["Are you sure?"]
    assert parameter_rows(window)["abra_peak_spacing_points"] == ("18", "default (program)")


def test_save_parameter(window: MainWindow, tmp_path: Path) -> None:
    """A value saved for the session overrides the default; clearing it brings it back; a
    value that is not a number is not saved."""
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    window.save_parameter("min_latency_ms", "3.5", "session")
    assert parameter_rows(window)["min_latency_ms"] == ("3.5", "session")
    window.save_parameter("invert", "False", "subject")
    assert parameter_rows(window)["invert"] == ("False", "subject")
    window.save_parameter("invert", "0", "subject")  # booleans are True or False
    assert "not True or False" in window.log.toPlainText()
    connection: sqlite3.Connection = sqlite3.connect(tmp_path / "catalog.sqlite")
    assert connection.execute(
        "SELECT min_latency_ms FROM analysis_params WHERE scope = 'session' AND scope_id = 1"
    ).fetchone() == (3.5,)
    connection.close()
    window.save_parameter("min_latency_ms", "", "session")
    assert parameter_rows(window)["min_latency_ms"] == ("-1.0", "default (program)")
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


def test_reanalysis_without_results_keeps_float_columns(window: MainWindow) -> None:
    """Re-analyzing a subject that has no results (an empty table) keeps the float columns
    float, so the IO plot can draw them (pyqtgraph's isfinite fails on object arrays)."""
    window.analysis_done(synthetic_analysis())
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    window.subject_reanalyzed(
        {
            "results": pd.DataFrame([], columns=list(RESULT_COLUMNS)),
            "series": [],
            "problems": [("CBA_F_N013_p210_NT", "", "no ABR4 click runs")],
        }
    )
    results: pd.DataFrame = window.analysis["results"]
    assert results["spl"].dtype == np.float64
    assert results["wave1_pn_uv"].dtype == np.float64
    curves: list = window.io_plot.getPlotItem().listDataItems()
    assert len(curves) == 1
    _, y = curves[0].getData()
    assert np.isfinite(y).all()


def test_database_dock_shows_tables(window: MainWindow) -> None:
    """The Database dock lists the catalog's tables and shows the chosen one's rows, which
    cannot be edited."""
    tables: list[str] = [
        window.db_table_box.itemText(n) for n in range(window.db_table_box.count())
    ]
    assert {"sessions", "runs", "exclusions", "analyses"} <= set(tables)
    window.db_table_box.setCurrentText("sessions")
    table: QtWidgets.QTableWidget = window.db_table
    headers: list[str] = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
    assert "data_directory" in headers
    assert (
        table.rowCount() == window.connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    )
    assert table.editTriggers() == QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers


def test_database_dock_shortens_hashes(window: MainWindow, tmp_path: Path) -> None:
    """The hash columns show only their last HASH_CHARS characters."""
    params_hash: str = "0123456789abcdef0123456789abcdef"
    window.connection.execute(
        "INSERT INTO analyses (dataset_id, session_id, stimulus, params_hash, exclusions_hash, "
        "problems, program_version, analyzed_at) VALUES (1, 1, 'click', ?, ?, '[]', 'test', "
        "'2026-12-15')",
        (params_hash, "f" * 32),
    )
    window.connection.commit()
    window.db_table_box.setCurrentText("analyses")
    window.show_db_table()
    table: QtWidgets.QTableWidget = window.db_table
    headers: list[str] = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
    assert table.item(0, headers.index("params_hash")).text() == params_hash[-HASH_CHARS:]
    assert table.item(0, headers.index("exclusions_hash")).text() == "f" * HASH_CHARS
    assert table.item(0, headers.index("stimulus")).text() == "click"


def test_tone_io_one_line_per_subject(window: MainWindow) -> None:
    """Tone thresholds of a subject whose frequencies were split over runs are one fit line
    (solid) and one tracked line (dashed) in ascending frequency, with the mean of the runs
    at a repeated frequency; the axis is labeled at the octaves only."""
    rows: list[dict] = []
    for run, frequencies in (
        ("20180716-1050", ((12000.0, 40.0), (16000.0, 70.0))),
        ("20180716-1126", ((2000.0, 80.0), (12000.0, 50.0), (5600.0, 60.0))),
    ):
        for frequency, threshold in frequencies:
            rows.append(
                {"dataset": DATASET, "subject": "s1", "group": "Sham", "excluded": False,
                 "run": run, "run_excluded": False, "in_average": False, "trace_excluded": False,
                 "frequency_hz": frequency, "spl": 80.0, "threshold_p1n1_db": threshold,
                 "threshold_tracked_db": threshold + 5.0}
            )  # fmt: skip
    window.analysis = {
        "dataset": DATASET,
        "stimulus": "tone",
        "results": pd.DataFrame(rows, columns=list(RESULT_COLUMNS)),
    }
    window.show_io("s1")
    curves: list = window.io_plot.getPlotItem().listDataItems()
    assert len(curves) == 2  # fit and tracked
    x, y = curves[0].getData()
    assert 10.0**x == pytest.approx([2.0, 5.6, 12.0, 16.0])
    assert y == pytest.approx([80.0, 60.0, 45.0, 70.0])  # 12 kHz: the mean of 40 and 50
    assert curves[1].getData()[1] == pytest.approx([85.0, 65.0, 50.0, 75.0])
    major, _ = window.io_plot.getAxis("bottom")._tickLevels
    assert [text for _, text in major] == ["2", "4", "8", "16"]


def test_tone_io_ml_threshold_dotted(window: MainWindow) -> None:
    """A method's own threshold (ABRA: threshold_ml_db) is a third, dotted line for the
    subject, through the frequencies that have one; the axis label says so."""
    rows: list[dict] = [
        {"dataset": DATASET, "subject": "s1", "group": "Sham", "excluded": False,
         "run": "2025-07-29_000", "run_excluded": False, "in_average": False,
         "trace_excluded": False, "frequency_hz": frequency, "spl": 80.0,
         "threshold_p1n1_db": 50.0, "threshold_tracked_db": 55.0, "threshold_ml_db": ml}
        for frequency, ml in ((4000.0, 40.0), (8000.0, np.nan), (16000.0, 30.0))
    ]  # fmt: skip
    window.analysis = {
        "dataset": DATASET,
        "stimulus": "tone",
        "results": pd.DataFrame(rows, columns=list(RESULT_COLUMNS)),
    }
    window.show_io("s1")
    curves: list = window.io_plot.getPlotItem().listDataItems()
    assert len(curves) == 3  # fit, tracked and ML
    assert curves[2].opts["pen"].style() == QtCore.Qt.PenStyle.DotLine
    x, y = curves[2].getData()
    assert 10.0**x == pytest.approx([4.0, 16.0]) and y == pytest.approx([40.0, 30.0])
    assert "ML dotted" in window.io_plot.getPlotItem().titleLabel.text  # the line key
    window.analysis["results"]["method"] = "abra"
    window.show_io("s1")
    assert "ABRA (machine learning)" in window.io_plot.getPlotItem().titleLabel.text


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


def test_run_exclusion_is_saved_and_shown(window: MainWindow, tmp_path: Path) -> None:
    """Excluding a run needs a reason, saves it (and keeps it for next time), and marks the
    run in the analysis: its stack is hidden and it leaves the IO plot. Including it again
    needs no reason."""
    window.analysis_done(synthetic_analysis())
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    assert len(window.waveforms.ci.items) == 1
    window.apply_exclusions(1, 1, False, {1: True}, "  ")  # no reason: nothing changes
    assert "give a reason" in window.log.toPlainText()
    assert len(window.waveforms.ci.items) == 1
    window.apply_exclusions(1, 1, False, {1: True, 2: False}, " anesthetic noise ")
    connection: sqlite3.Connection = sqlite3.connect(tmp_path / "catalog.sqlite")
    assert connection.execute(
        "SELECT run_id, level_db, reason, restored_at FROM exclusions"
    ).fetchall() == [(1, None, "anesthetic noise", None)]
    connection.close()
    assert window.last_reason == "anesthetic noise"
    results: pd.DataFrame = window.analysis["results"]
    mine: pd.Series = results["subject"] == "CBA_F_N002_p27_NT"
    assert results.loc[mine, "run_excluded"].all()
    assert not results.loc[~mine, "run_excluded"].eq(True).any()
    # the excluded run's stack is drawn faded (Show excluded, the default), or hidden
    assert len(window.waveforms.ci.items) == 1
    assert "1 runs, 0 traces" in window.excluded_button.text()
    plot = next(iter(window.waveforms.ci.items))
    pens: list[float] = [
        item.opts["pen"].color().alphaF()
        for item in plot.vb.addedItems
        if isinstance(item, TraceCurve)
    ]
    assert pens == pytest.approx([0.5, 0.5], abs=0.01)
    window.excluded_button.setChecked(False)
    assert len(window.waveforms.ci.items) == 0
    window.excluded_button.setChecked(True)
    assert window.io_plot.getPlotItem().listDataItems() == []
    window.apply_exclusions(1, 1, False, {1: False}, "")  # and back
    assert len(window.waveforms.ci.items) == 1
    assert window.last_reason == "anesthetic noise"


def test_trace_right_click_excludes_trace(
    app: QtWidgets.QApplication,
    window: MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A right-click on a trace offers to exclude it; the reason starts as the last one given,
    the exclusion is saved, and the subject is re-analyzed."""
    analysis: dict = synthetic_analysis()
    for one in analysis["series"]:
        one.run_id = 1  # N002's run in the catalog
    window.analysis_done(analysis)
    window.resize(900, 700)
    window.show()
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    app.processEvents()
    plot = next(iter(window.waveforms.ci.items))
    curve: TraceCurve = next(
        item for item in plot.vb.addedItems if isinstance(item, TraceCurve) and item.spl == 80.0
    )
    x, y = curve.getData()
    k: int = len(x) // 2
    point: QtCore.QPoint = window.waveforms.mapFromScene(
        plot.vb.mapViewToScene(QtCore.QPointF(float(x[k]), float(y[k])))
    )
    menus: list[list[str]] = []
    offered: list[str] = []
    reanalyzed: list[bool] = []

    def open_menu(menu: QtWidgets.QMenu, *args: object) -> None:
        menus.append([action.text() for action in menu.actions()])
        menu.actions()[0].trigger()

    def ask(*args: object, **kwargs: str) -> tuple[str, bool]:
        offered.append(kwargs["text"])
        return " bad trace ", True

    monkeypatch.setattr(QtWidgets.QMenu, "exec", open_menu)
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", ask)
    monkeypatch.setattr(window, "reanalyze_subject", lambda: reanalyzed.append(True))
    window.last_reason = "anesthetic noise"
    QtTest.QTest.mouseClick(
        window.waveforms.viewport(), QtCore.Qt.MouseButton.RightButton, pos=point
    )
    assert menus == [["Exclude 20241113-1315, 80 dB..."]]
    assert offered == ["anesthetic noise"]
    connection: sqlite3.Connection = sqlite3.connect(tmp_path / "catalog.sqlite")
    assert connection.execute(
        "SELECT run_id, frequency_hz, level_db, reason FROM exclusions"
    ).fetchall() == [(1, None, 80.0, "bad trace")]
    connection.close()
    assert reanalyzed == [True] and window.last_reason == "bad trace"


def test_saved_analysis_is_loaded_and_marked_stale(
    app: QtWidgets.QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A saved analysis is loaded when its dataset is selected, without re-analyzing; after a
    dataset parameter changes its members are marked stale, and selecting a stale subject
    re-analyzes it."""
    make_catalog(tmp_path / "catalog.sqlite")
    one: LevelSeries = next(
        s for s in synthetic_analysis()["series"] if s.subject == "CBA_F_N002_p27_NT"
    )
    one.run_id, one.wave1_pn_uv = 1, np.array([0.2, 1.0])
    one.excluded_levels, one.sweeps = np.array([False, False]), np.array([800.0, 800.0])
    connection: sqlite3.Connection = open_database(tmp_path / "catalog.sqlite")
    cache: Path = tmp_path / "results" / DATASET / "cache"
    save_analysis(connection, 1, 1, "click", [one], [], cache)
    save_analysis(
        connection, 1, 2, "click", [], [("CBA_F_N003_p27_NT", "", "no click runs")], cache
    )
    connection.commit()
    connection.close()
    main: MainWindow = MainWindow(
        tmp_path / "catalog.sqlite", {"abr_data": tmp_path / "data"}, tmp_path / "results"
    )
    reanalyzed: list[bool] = []
    monkeypatch.setattr(main, "reanalyze_subject", lambda: reanalyzed.append(True))
    main.tree.setCurrentItem(member_items(main)["CBA_F_N002_p27_NT"])
    assert main.analysis["loaded"] and main.analysis["cache_folder"] == cache
    assert set(main.analysis["results"]["subject"]) == {"CBA_F_N002_p27_NT"}
    assert len(main.waveforms.ci.items) == 1
    assert "Loaded the saved analysis of" in main.log.toPlainText()
    assert reanalyzed == [] and main.stale == set()
    main.save_parameter("hpf_hz", "250", "dataset")  # every member is stale now
    assert main.stale == {(DATASET, 1), (DATASET, 2)}
    assert "[stale]" in member_items(main)["CBA_F_N003_p27_NT"].text(0)
    assert reanalyzed == [True]  # save_parameter re-analyzes the selected subject
    main.tree.setCurrentItem(member_items(main)["CBA_F_N003_p27_NT"])
    assert reanalyzed == [True, True]
    main.close()


def test_methods_side_by_side(
    app: QtWidgets.QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each method's saved analysis is kept; the Analysis method list sets the dataset's
    method and shows that method's analysis (none yet: empty)."""
    make_catalog(tmp_path / "catalog.sqlite")
    one: LevelSeries = next(
        s for s in synthetic_analysis()["series"] if s.subject == "CBA_F_N002_p27_NT"
    )
    one.run_id, one.wave1_pn_uv = 1, np.array([0.2, 1.0])
    one.excluded_levels, one.sweeps = np.array([False, False]), np.array([800.0, 800.0])
    connection: sqlite3.Connection = open_database(tmp_path / "catalog.sqlite")
    cache: Path = tmp_path / "results" / DATASET / "cache"
    save_analysis(connection, 1, 1, "click", [one], [], cache)  # the tracker's
    connection.commit()
    connection.close()
    main: MainWindow = MainWindow(
        tmp_path / "catalog.sqlite", {"abr_data": tmp_path / "data"}, tmp_path / "results"
    )
    monkeypatch.setattr(main, "reanalyze_subject", lambda: None)
    main.tree.setCurrentItem(member_items(main)["CBA_F_N002_p27_NT"])
    assert main.method_box.currentData() == "tracker"
    assert len(main.analysis["series"]) == 1
    # ABRA "installed": its analysis is not saved yet, so nothing is shown
    monkeypatch.setattr(
        "abrplotting.gui.main_window.abra_models_folder", lambda: tmp_path / "models"
    )
    (tmp_path / "models").mkdir()
    for name in ("waveI_cnn.pth", "abr_thresholding.keras"):
        (tmp_path / "models" / name).write_bytes(b"")
    main.method_box.setCurrentIndex(main.method_box.findData("abra"))
    main.set_method(main.method_box.currentIndex())
    assert main.connection.execute("SELECT analysis_method FROM datasets").fetchone()[0] == "abra"
    assert main.analysis is None and len(main.waveforms.ci.items) == 0
    names: list[str] = [
        main.params_table.item(r, 0).text() for r in range(main.params_table.rowCount())
    ]
    assert "ABRA Response Probability Cutoff" in names  # ABRA's settings are shown now
    # back to the tracker: its saved analysis was kept
    main.method_box.setCurrentIndex(main.method_box.findData("tracker"))
    main.set_method(main.method_box.currentIndex())
    assert main.analysis is not None and len(main.analysis["series"]) == 1
    main.close()


def test_abra_refused_when_not_installed(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Choosing ABRA without its packages says why, and leaves the method as it was."""
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    warned: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda parent, title, text: warned.append(text)
    )
    window.method_box.setCurrentIndex(window.method_box.findData("abra"))
    window.set_method(window.method_box.currentIndex())
    assert warned and "uv sync --group abra" in warned[0]
    assert window.method_box.currentData() == "tracker"
    assert window.connection.execute("SELECT analysis_method FROM datasets").fetchone()[0] == (
        "tracker"
    )


def test_abra_peaks_drawn(window: MainWindow) -> None:
    """A method's further peaks (ABRA's waves II-V) and troughs are marked, smaller than P1
    and N1, only at the levels it counts as responses; its own threshold is listed (ML) in
    the column title."""
    one: LevelSeries = tone_run("20180223-1131", 4000.0, [30.0, 50.0, 70.0])
    one.extra = {
        "peaks_ms": [None, [3.25, 4.25, 5.25], [3.25, 4.25, 5.25]],
        "troughs_ms": [None, [3.75, 4.75, None], [3.75, 4.75, 5.75]],
        "response": [False, True, True],  # 30 dB is not a response: nothing marked there
    }
    one.threshold_ml_db = 50.0
    window.show_waveforms([one])
    plot: pg.PlotItem = next(iter(window.waveforms.ci.items))
    sizes: list[int] = [
        item.opts["symbolSize"]
        for item in plot.items
        if isinstance(item, pg.PlotDataItem) and item.opts.get("symbol") is not None
    ]
    # P1/N1 at 50 and 70 dB only (size 7); waves II-III there and their troughs: 2+1, 2+2
    assert sizes.count(7) == 4 and sizes.count(5) == 7
    assert ML_COLOR.lower() in plot.titleLabel.text.lower()  # the ML threshold, dark gold
    assert "ML 50" in plot.titleLabel.text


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
    """Subjects are blue-gray with the tooltip OK; one with a click run flagged as upside down
    is marked [?Polarity] in red-orange, with a tooltip explaining it. (Offscreen Qt uses the
    light palette, so the light colors apply.)"""
    items: dict[str, QtWidgets.QTreeWidgetItem] = member_items(window)
    flagged: QtWidgets.QTreeWidgetItem = items["CBA_F_N002_p27_NT"]
    assert flagged.text(0).endswith("[?Polarity]")
    assert flagged.foreground(0).color().name() == "#d84315"
    assert flagged.toolTip(0).startswith("?Polarity:") and "reversed" in flagged.toolTip(0)
    normal: QtWidgets.QTreeWidgetItem = items["CBA_F_N013_p210_NT"]
    assert "[?Polarity]" not in normal.text(0)
    assert normal.toolTip(0) == "OK"
    assert normal.foreground(0).color().name() == "#3f5f8a"
    assert items["CBA_F_N003_p27_NT"].toolTip(0).startswith("Excluded: only 4 levels")


def test_parameter_help(window: MainWindow) -> None:
    """Right-clicking a parameter's name shows what it does, wrapped at HELP_COLUMNS; the
    values have no help and no hover tooltip; From keeps its scope tooltip."""
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    table: QtWidgets.QTableWidget = window.params_table
    rows: dict[str, int] = {table.item(r, 0).text(): r for r in range(table.rowCount())}
    assert "P1 is never looked for" in table.item(rows["Minimum Latency"], 0).data(HELP_ROLE)
    assert "reversed" in table.item(rows["Polarity 20241113-1315"], 0).data(HELP_ROLE)
    assert table.item(rows["HPF"], 0).toolTip() == ""
    assert table.item(rows["HPF"], 1).toolTip() == ""
    assert table.item(rows["HPF"], 3).toolTip().startswith("Where the value comes from")
    window.show()
    value_cell: QtCore.QRect = table.visualItemRect(table.item(rows["Scale"], 1))
    window.show_parameter_help(value_cell.center())  # a value: nothing
    assert not window.help_popup.isVisible()
    name_cell: QtCore.QRect = table.visualItemRect(table.item(rows["Scale"], 0))
    window.show_parameter_help(name_cell.center())
    assert window.help_popup.isVisible()
    lines: list[str] = window.help_popup.text().split("\n")
    assert len(lines) > 1 and max(len(line) for line in lines) <= HELP_COLUMNS
    assert window.help_popup.text().startswith("Amplitude scale factor")
    window.help_popup.hide()


def test_parameter_dialog_above_value(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    """Clicking a value opens its dialog just above it (below it when there is no room
    above), so the value stays visible; clicking the name does not open it."""
    window.tree.setCurrentItem(member_items(window)["CBA_F_N002_p27_NT"])
    window.show()
    table: QtWidgets.QTableWidget = window.params_table
    rows: dict[str, int] = {table.item(r, 0).text(): r for r in range(table.rowCount())}
    opened: list[QtCore.QRect] = []

    def record(dialog: QtWidgets.QDialog) -> int:
        opened.append(dialog.geometry())  # as asked for (the offscreen platform shifts it)
        return QtWidgets.QDialog.DialogCode.Rejected

    monkeypatch.setattr(QtWidgets.QDialog, "exec", record)
    window.edit_parameter(rows["Tone Threshold"], 0)
    assert opened == []
    window.edit_parameter(rows["Tone Threshold"], 1)
    cell: QtCore.QRect = table.visualItemRect(table.item(rows["Tone Threshold"], 1))
    top: QtCore.QPoint = table.viewport().mapToGlobal(cell.topLeft())
    assert len(opened) == 1
    assert opened[0].bottom() < top.y() or opened[0].top() >= top.y() + cell.height()


def test_toolbar_font(window: MainWindow) -> None:
    """The toolbar text is 11 or 12 point."""
    toolbar: QtWidgets.QToolBar = window.findChild(QtWidgets.QToolBar)
    assert toolbar.font().pointSize() in (11, 12)


def tone_run(run: str, frequency: float, spls: list[float]) -> LevelSeries:
    """A tone series at the given levels: a damped sine at 3 ms; threshold 50 dB."""
    t: np.ndarray = np.arange(0.0, 15.0, 0.02)
    shape: np.ndarray = np.where(t > 3.0, np.sin(2 * np.pi * (t - 3.0)) * np.exp(-(t - 3.0)), 0.0)
    n: int = len(spls)
    return LevelSeries(
        subject="s1", run=run, frequency_hz=frequency, group="Sham", excluded=False,
        exclude_reason=None, spls=np.array(spls), t_ms=t,
        waves_uv=np.array([shape * spl / 90.0 for spl in spls]), threshold_db=50.0,
        p1_ms=np.full(n, 3.25), n1_ms=np.full(n, 3.75), p1n1_uv=np.full(n, 1.0),
        threshold_p1n1_db=50.0, threshold_tracked_db=60.0,
    )  # fmt: skip


def test_baseline_before_stimulus_shown(window: MainWindow) -> None:
    """The default time range starts 1 ms before the stimulus (the start of the trace), so
    the baseline before it is shown for every run."""
    assert window.plot_option_actions["-1:10"].isChecked()
    one: LevelSeries = tone_run("20180223-1131", 4000.0, [30.0, 50.0, 70.0])
    one.t_ms = one.t_ms - 1.0032  # a pyabr3 run: the trace starts just before -1 ms
    window.show_waveforms([one])
    plot: pg.PlotItem = next(iter(window.waveforms.ci.items))
    assert plot.vb.viewRange()[0][0] == pytest.approx(-1.0)
    curve = next(item for item in plot.items if isinstance(item, TraceCurve))
    assert curve.xData[0] == pytest.approx(-1.0, abs=0.03)  # drawn from -1 ms


def test_min_latency_line(window: MainWindow) -> None:
    """Plot options > Minimum latency line draws a vertical dashed line at each series'
    Minimum Latency, and removes it again; it is off at the start."""
    one: LevelSeries = tone_run("20180223-1131", 4000.0, [30.0, 50.0, 70.0])
    one.min_latency_ms = 1.2

    def lines() -> list[float]:
        plot: pg.PlotItem = next(iter(window.waveforms.ci.items))
        return [item.value() for item in plot.items if isinstance(item, pg.InfiniteLine)]

    window.show_waveforms([one])
    assert not window.plot_options.show_min_latency and lines() == []
    window.plot_option_actions["min_latency"].trigger()
    assert window.plot_options.show_min_latency
    assert lines() == [pytest.approx(1.2)]
    window.plot_option_actions["min_latency"].trigger()
    assert lines() == []


def test_y_scale(window: MainWindow) -> None:
    """Y scale ±2 µV (the default) puts the levels 4 µV apart; Auto scales from the largest
    peak-to-peak amplitude, and a choice sets it to 2 * the half-height."""
    series: list[LevelSeries] = [tone_run("20180223-1131", 4000.0, [30.0, 50.0, 70.0])]
    assert window.plot_option_actions["y_2"].isChecked()
    assert window.plot_options.y_scale_uv == 2.0  # the menu and the drawing agree
    window.show_waveforms(series)
    plot: pg.PlotItem = next(iter(window.waveforms.ci.items))
    assert plot.getViewBox().viewRange()[1] == pytest.approx([-4.0, 12.0])
    window.set_plot_option("y_5")
    plot = next(iter(window.waveforms.ci.items))
    assert plot.getViewBox().viewRange()[1] == pytest.approx([-10.0, 30.0])
    window.set_plot_option("y_auto")
    assert window.plot_options.y_scale_uv is None
    plot = next(iter(window.waveforms.ci.items))
    assert plot.getViewBox().viewRange()[1][1] < 12.0  # the traces are under 1 µV


def test_bar_length() -> None:
    """A scale bar's length is rounded to 0.2 µV steps up to 1 µV, 0.5 µV up to 5 µV, 1 µV up
    to 10 µV and 2 µV above (at least 0.2 µV)."""
    lengths: list[float] = [0.05, 0.33, 1.0, 1.2, 2.7, 5.0, 7.3, 10.0, 11.1, 15.2]
    assert [bar_length(length) for length in lengths] == pytest.approx(
        [0.2, 0.4, 1.0, 1.0, 2.5, 5.0, 7.0, 10.0, 12.0, 16.0]
    )


def test_scale_bar(app: QtWidgets.QApplication, window: MainWindow) -> None:
    """The scale bar is one item over the whole Waveforms dock (not clipped by a plot): it
    starts as a bar of the Y scale's half-height; a resized bar is rounded to its steps; a
    ruler has a tick every 0.1 µV (up to 4 µV long), labeled every 1 µV, and its length to
    20 nV at the top; moved into the last column it stays visible; redraws keep its kind,
    length and position."""
    window.resize(1200, 900)
    window.show()
    series: list[LevelSeries] = [
        tone_run("20180223-1131", frequency, [30.0, 50.0, 70.0])
        for frequency in (4000.0, 8000.0, 16000.0)
    ]
    window.show_waveforms(series)
    window.set_plot_option("y_5")
    QtTest.QTest.qWait(200)
    bar: ScaleBar = window.scale_bar_item
    assert bar.parentItem() is None and bar.isVisible()  # in the scene, not in a plot
    assert bar.length_uv() == pytest.approx(5.0)
    assert [label.textItem.toPlainText() for label in bar.labels] == ["5 µV"]
    bar.setSize((bar.WIDTH_PX, 7.3 / bar.uv_per_px))  # finished: rounded to 7
    assert window.scale_bar["length_uv"] == pytest.approx(7.0)
    assert bar.length_uv() == pytest.approx(7.0)
    bar.set_kind("ruler")
    bar.setSize((bar.WIDTH_PX, 3.455 / bar.uv_per_px))
    assert window.scale_bar["length_uv"] == pytest.approx(3.455)
    ticks: list[tuple[float, float, str | None]] = bar.ticks()
    assert len(ticks) == 35  # 0 to 3.4 µV, every 0.1 µV
    assert [text for _, _, text in ticks if text is not None] == ["0", "1", "2", "3"]
    assert bar.labels[0].textItem.toPlainText() == "3.46 µV"  # the length, at the top
    # into the last column: still shown, not clipped
    last: pg.PlotItem = max(
        (item for item in window.waveforms.ci.items if isinstance(item, pg.PlotItem)),
        key=lambda plot: plot.sceneBoundingRect().left(),
    )
    target: QtCore.QPointF = last.getViewBox().sceneBoundingRect().center()
    window.scale_bar["pos"] = (target.x(), target.y())
    bar.rescale()
    assert last.getViewBox().sceneBoundingRect().contains(bar.sceneBoundingRect().center())
    window.show_waveforms(series)  # redrawn: the same scale bar, kind, length and position
    QtTest.QTest.qWait(200)
    assert window.scale_bar_item is bar and bar.isVisible()
    assert window.scale_bar["kind"] == "ruler"
    assert bar.length_uv() == pytest.approx(3.455)
    bottom: QtCore.QPointF = bar.mapToScene(QtCore.QPointF(0.0, bar.state["size"][1]))
    assert (bottom.x(), bottom.y()) == pytest.approx((target.x(), target.y()))
    assert [a.text() for a in bar.getMenu().actions() if a.isChecked()] == ["Ruler"]
    window.show_waveforms([])  # nothing to show: hidden
    assert not bar.isVisible()


def test_plot_options(window: MainWindow) -> None:
    """Superimposed runs share a column (the default); side by side each has its own; the
    time range sets the x range; the columns fit the dock (no scroll area)."""
    series: list[LevelSeries] = [
        tone_run("20180223-1131", 4000.0, [30.0, 50.0, 70.0]),
        tone_run("20180223-1149", 4000.0, [70.0, 90.0]),
        tone_run("20180223-1131", 8000.0, [30.0, 50.0, 70.0]),
    ]
    window.show_waveforms(series)
    assert len(window.waveforms.ci.items) == 2
    assert window.waveforms.parentWidget() is not None
    assert not isinstance(window.waveforms.parentWidget(), QtWidgets.QScrollArea)
    first = window.waveforms.ci.items
    plot = next(iter(first))
    labels: list[str] = [
        item.toPlainText() for item in plot.vb.addedItems if hasattr(item, "toPlainText")
    ]
    assert sorted(labels) == ["30", "50", "70", "70", "90"]  # both runs' labels, 70 twice
    ticks = plot.getAxis("bottom")._tickLevels
    assert [text for _, text in ticks[0]] == ["0", "5", "10"]
    assert len(ticks[1]) == 9  # unlabeled ticks every 1 ms, from -1 ms
    window.set_plot_option("side_by_side")
    assert len(window.waveforms.ci.items) == 3
    window.set_plot_option("-1:12")
    plot = next(iter(window.waveforms.ci.items))
    # bug fixed 2026-12-11: the room for labels now depends on the column width (at least 2 ms)
    # assert plot.vb.viewRange()[0][1] == pytest.approx(14.0)  # 12 ms plus room for labels
    assert plot.vb.viewRange()[0][1] >= 14.0  # 12 ms plus room for labels
    window.set_plot_option("superimpose")
    window.set_plot_option("-1:10")


def test_level_labels_fit_in_clipped_plots(app: QtWidgets.QApplication, window: MainWindow) -> None:
    """The plots keep clipping their contents (turning it off crashed Qt's painting), and
    the level labels fit inside the plots, even in a narrow window with many columns."""
    window.resize(1100, 700)
    window.show()
    app.processEvents()
    window.show_waveforms(
        [tone_run("20180223-1131", f * 1000.0, [20.0, 50.0, 80.0, 100.0]) for f in range(2, 10)]
    )
    app.processEvents()
    # and after the window is made narrower: the waveforms are redrawn once it settles
    for width in (1100, 700):
        window.resize(width, 700)
        QtTest.QTest.qWait(400)
        for plot in window.waveforms.ci.items:
            assert plot.vb.flags() & plot.vb.GraphicsItemFlag.ItemClipsChildrenToShape
            right: float = plot.vb.sceneBoundingRect().right()
            for item in plot.vb.addedItems:
                if hasattr(item, "toPlainText"):
                    assert item.sceneBoundingRect().right() <= right
