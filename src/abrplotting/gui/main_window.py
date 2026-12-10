"""
The ABRPlotting main window: browse the catalog, analyze datasets, review subjects and
export results.

The window holds no analysis code. It calls the functions the command-line tools and tests
call (scan_data, import_subjects, import_datasets, dataset_analysis, click_analysis,
tone_analysis), so every result can be reproduced without it. Scans and analyses run in a
worker thread, each with its own database connection, so the window stays responsive.

Docks (they can be moved, stacked as tabs or floated):

    Datasets       dataset -> group -> subject. Excluded subjects stay listed, in gray with
                   their reason; they are only left out of the summaries. A subject with a
                   click run whose response looks upside down (runs.polarity_flag, set when
                   analyzed) is marked [polarity?], in orange.
    Waveforms      the selected subject's runs, stacked by level (clicks: a column per run;
                   tones: a column per frequency), threshold trace red, P1/N1 marked
    Summaries      the dataset summary (click IO and thresholds, or tone thresholds)
    IO functions   the selected subject (group color) over the rest of its group (gray)
    Parameters     every analysis parameter for the subject, with the scope its value comes
                   from ("default (program)" where none is set), and the polarity check of
                   each click run. Double-click a value to change it, choosing whether it
                   applies to the session, the subject or the whole dataset; an empty value
                   clears it at that scope. The subject is then re-analyzed.
    Log            progress and problems

Toolbar: Scan (find new runs on the data roots and add them to the catalog), Clicks/Tones,
Analyze (the selected dataset), Re-analyze subject (the selected subject only, e.g. after
changing its parameters), Exclude/Include (the selected subject, with a reason), Export
(results, summary and per-subject PDFs to <results_root>/<dataset>).

Usage::

    python -m abrplotting.gui.main_window [--db FILE]
"""

import argparse
import sqlite3
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PyQt6 import QtCore, QtGui, QtWidgets
from pyqtgraph.dockarea import Dock, DockArea

from abrplotting.click_analysis import (
    BELOW_COLOR,
    STACK_SPACING,
    STACK_WINDOW_MS,
    THRESHOLD_COLOR,
    plot_click_summary,
    write_click_stacks,
)
from abrplotting.database import DATABASE_FILE, open_database, resolve_params, set_param
from abrplotting.dataset_analysis import LevelSeries, analyze_dataset
from abrplotting.db_reader import READER_DEFAULTS
from abrplotting.import_datasets import import_datasets, load_definitions
from abrplotting.import_subjects import import_subjects
from abrplotting.plot_styles import NO_GROUP, group_looks, load_plot_styles
from abrplotting.scan_data import load_data_roots, load_results_root, resolve_copies, scan_root
from abrplotting.tone_analysis import plot_tone_summary, write_tone_grids
from abrplotting.version import get_version_string

STIMULI: dict[str, str] = {"Clicks": "click", "Tones": "tone"}  # toolbar label -> stimulus
SCAN_SUBDIR: str = "abr_data"  # the directory scanned on each data root
MEMBER_ROLE: int = QtCore.Qt.ItemDataRole.UserRole  # tree items: (dataset, session_id)
EXCLUDED_COLOR: str = "#9E9E9E"
INTEGER_PARAMS: tuple[str, ...] = ("invert", "fit_index")  # parameters edited as integers
PROGRAM_DEFAULT: str = "default (program)"  # the scope shown for db_reader.READER_DEFAULTS
POLARITY_COLOR: str = "#E65100"  # subjects with a click run flagged as upside down
# the member's polarity flag: 1 if any of its click runs is flagged, 0 if checked and none is
POLARITY_SQL: str = (
    "(SELECT MAX(r.polarity_flag) FROM runs r WHERE r.session_id = m.session_id "
    "AND r.stimulus = 'click') AS polarity_flag"
)


class TaskWorker(QtCore.QObject):
    """Run one function in a worker thread, reporting progress and the result."""

    progress = QtCore.pyqtSignal(str)
    finished = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, task: Callable[[Callable[[str], None]], object]):
        """
        Parameters
        ----------
        task : Callable[[Callable[[str], None]], object]
            the work; called with a progress function, and returns the result
        """
        super().__init__()
        self.task: Callable[[Callable[[str], None]], object] = task

    def run(self) -> None:
        """Run the task; emit finished with its result, or failed with the error."""
        try:
            self.finished.emit(self.task(self.progress.emit))
        except Exception as err:  # reported in the log, the window stays up
            self.failed.emit(f"{type(err).__name__}: {err!s}")


class MainWindow(QtWidgets.QMainWindow):
    """The ABRPlotting main window (see the module docstring)."""

    def __init__(
        self,
        db_path: Path = DATABASE_FILE,
        root_paths: dict[str, Path] | None = None,
        results_root: Path | None = None,
    ):
        """
        Parameters
        ----------
        db_path : Path, optional
            the catalog database, by default DATABASE_FILE
        root_paths : dict[str, Path] | None, optional
            data root name -> mount point; by default from config/data_roots.toml
        results_root : Path | None, optional
            where exports go; by default results_root in config/data_roots.toml
        """
        super().__init__()
        self.setWindowTitle(f"ABRPlotting {get_version_string():s}")
        self.resize(1400, 900)
        pg.setConfigOptions(background="w", foreground="k", antialias=True)
        self.db_path: Path = Path(db_path)
        self.connection: sqlite3.Connection = open_database(self.db_path)
        self.root_paths: dict[str, Path] = root_paths if root_paths else load_data_roots()
        self.results_root: Path | None = results_root
        self.styles: dict = load_plot_styles()
        # the last analysis: dataset, stimulus, results, series and problems
        self.analysis: dict | None = None
        self.thread: QtCore.QThread | None = None
        self.worker: TaskWorker | None = None
        self.build_toolbar()
        self.build_docks()
        self.populate_tree()

    # ---- layout ----

    def build_toolbar(self) -> None:
        """The workflow toolbar: Scan, stimulus, Analyze, Exclude/Include, Export."""
        toolbar: QtWidgets.QToolBar = self.addToolBar("Workflow")
        toolbar.setMovable(False)
        self.scan_action: QtGui.QAction = toolbar.addAction("Scan", self.start_scan)
        toolbar.addSeparator()
        self.stimulus_box: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.stimulus_box.addItems(list(STIMULI))
        toolbar.addWidget(self.stimulus_box)
        self.analyze_action: QtGui.QAction = toolbar.addAction("Analyze", self.start_analysis)
        self.reanalyze_action: QtGui.QAction = toolbar.addAction(
            "Re-analyze subject", self.reanalyze_subject
        )
        toolbar.addSeparator()
        self.exclude_action: QtGui.QAction = toolbar.addAction(
            "Exclude/Include", self.toggle_exclusion
        )
        self.export_action: QtGui.QAction = toolbar.addAction("Export", self.export)

    def build_docks(self) -> None:
        """Datasets, Waveforms/Summaries, IO functions, Parameters and Log docks."""
        area: DockArea = DockArea()
        self.setCentralWidget(area)
        self.tree: QtWidgets.QTreeWidget = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Dataset / group / subject"])
        self.tree.itemSelectionChanged.connect(self.show_selection)
        self.waveforms: pg.GraphicsLayoutWidget = pg.GraphicsLayoutWidget()
        self.summary_holder: QtWidgets.QWidget = QtWidgets.QWidget()
        self.summary_layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout(self.summary_holder)
        self.io_plot: pg.PlotWidget = pg.PlotWidget()
        self.params_table: QtWidgets.QTableWidget = QtWidgets.QTableWidget(0, 3)
        self.params_table.setHorizontalHeaderLabels(["Parameter", "Value", "From"])
        self.params_table.horizontalHeader().setStretchLastSection(True)
        self.params_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.params_table.cellDoubleClicked.connect(self.edit_parameter)
        self.log: QtWidgets.QPlainTextEdit = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)

        docks: dict[str, Dock] = {
            name: Dock(name, size=size)
            for name, size in (
                ("Datasets", (300, 800)),
                ("Waveforms", (700, 600)),
                ("Summaries", (700, 600)),
                ("IO functions", (400, 350)),
                ("Parameters", (400, 250)),
                ("Log", (1100, 150)),
            )
        }
        docks["Datasets"].addWidget(self.tree)
        docks["Waveforms"].addWidget(self.waveforms)
        docks["Summaries"].addWidget(self.summary_holder)
        docks["IO functions"].addWidget(self.io_plot)
        docks["Parameters"].addWidget(self.params_table)
        docks["Log"].addWidget(self.log)
        area.addDock(docks["Datasets"], "left")
        area.addDock(docks["Waveforms"], "right", docks["Datasets"])
        area.addDock(docks["Summaries"], "above", docks["Waveforms"])
        area.addDock(docks["IO functions"], "right", docks["Waveforms"])
        area.addDock(docks["Parameters"], "bottom", docks["IO functions"])
        area.addDock(docks["Log"], "bottom", docks["Waveforms"])
        docks["Waveforms"].raiseDock()
        self.docks: dict[str, Dock] = docks

    def write_log(self, message: str) -> None:
        """Add a line to the Log dock."""
        self.log.appendPlainText(message)

    # ---- the dataset tree ----

    def populate_tree(self) -> None:
        """Fill the tree from the catalog: dataset -> group -> subject (excluded in gray)."""
        self.tree.clear()
        members: list[sqlite3.Row] = self.connection.execute(
            "SELECT d.name, m.session_id, m.group_name, m.exclude, m.exclude_reason, "
            f"s.data_directory, s.date, {POLARITY_SQL:s} FROM dataset_members m "
            "JOIN datasets d USING (dataset_id) JOIN sessions s USING (session_id) "
            "ORDER BY d.name, m.group_name, s.data_directory"
        ).fetchall()
        datasets: dict[str, QtWidgets.QTreeWidgetItem] = {}
        groups: dict[tuple[str, str], QtWidgets.QTreeWidgetItem] = {}
        for member in members:
            dataset: str = member["name"]
            if dataset not in datasets:
                datasets[dataset] = QtWidgets.QTreeWidgetItem(self.tree, [dataset])
            group: str = member["group_name"] or NO_GROUP
            if (dataset, group) not in groups:
                groups[(dataset, group)] = QtWidgets.QTreeWidgetItem(datasets[dataset], [group])
            item: QtWidgets.QTreeWidgetItem = QtWidgets.QTreeWidgetItem(groups[(dataset, group)])
            item.setData(0, MEMBER_ROLE, (dataset, member["session_id"]))
            self.mark_member(item, Path(member["data_directory"]).name, member)
        for dataset, item in datasets.items():
            n_groups: int = item.childCount()
            item.setText(0, f"{dataset:s} ({n_groups:d} group{'' if n_groups == 1 else 's'})")
            item.setData(0, MEMBER_ROLE, (dataset, None))

    def mark_member(
        self, item: QtWidgets.QTreeWidgetItem, subject: str, member: sqlite3.Row
    ) -> None:
        """Label a subject item: an excluded subject is gray and italic, with its reason; one
        with a click run flagged as upside down is marked [polarity?] (orange unless excluded)."""
        excluded: bool = bool(member["exclude"])
        flagged: bool = member["polarity_flag"] == 1
        text: str = subject
        if flagged:
            text += "   [polarity?]"
        if excluded:
            text += f"   [excluded: {member['exclude_reason'] or '':s}]"
        item.setText(0, text)
        item.setToolTip(
            0,
            "A click run's first large deflection is negative: the recording leads may have "
            "been reversed (set invert)."
            if flagged
            else "",
        )
        font: QtGui.QFont = item.font(0)
        font.setItalic(excluded)
        item.setFont(0, font)
        color: str = EXCLUDED_COLOR if excluded else (POLARITY_COLOR if flagged else "black")
        item.setForeground(0, QtGui.QBrush(QtGui.QColor(color)))

    def refresh_marks(self) -> None:
        """Relabel every subject item from the catalog (after an analysis sets polarity flags)."""
        iterator: QtWidgets.QTreeWidgetItemIterator = QtWidgets.QTreeWidgetItemIterator(self.tree)
        while iterator.value() is not None:
            item: QtWidgets.QTreeWidgetItem = iterator.value()
            data = item.data(0, MEMBER_ROLE)
            if data is not None and data[1] is not None:
                member: sqlite3.Row = self.connection.execute(
                    f"SELECT m.exclude, m.exclude_reason, s.data_directory, {POLARITY_SQL:s} "
                    "FROM dataset_members m JOIN datasets d USING (dataset_id) "
                    "JOIN sessions s USING (session_id) WHERE d.name = ? AND m.session_id = ?",
                    data,
                ).fetchone()
                self.mark_member(item, Path(member["data_directory"]).name, member)
            iterator += 1

    def selected(self) -> tuple[str | None, int | None]:
        """The selected (dataset, session_id); session_id is None for a dataset or group."""
        items: list[QtWidgets.QTreeWidgetItem] = self.tree.selectedItems()
        if len(items) == 0:
            return None, None
        item: QtWidgets.QTreeWidgetItem = items[0]
        while item.data(0, MEMBER_ROLE) is None:  # a group: use its dataset
            item = item.parent()
        dataset, session_id = item.data(0, MEMBER_ROLE)
        if items[0].data(0, MEMBER_ROLE) is None:
            session_id = None
        return dataset, session_id

    # ---- showing a subject ----

    def show_selection(self) -> None:
        """Show the selected subject's parameters, waveforms and IO function."""
        dataset, session_id = self.selected()
        if session_id is None:
            return
        self.show_parameters(dataset, session_id)
        if self.analysis is None or self.analysis["dataset"] != dataset:
            return
        subject: str = Path(
            self.connection.execute(
                "SELECT data_directory FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
        ).name
        series: list[LevelSeries] = [s for s in self.analysis["series"] if s.subject == subject]
        self.show_waveforms(series)
        self.show_io(subject)

    def show_parameters(self, dataset: str, session_id: int) -> None:
        """Fill the Parameters dock: every parameter with its value and the scope it comes
        from, then the polarity check of each click run."""
        dataset_id: int = self.connection.execute(
            "SELECT dataset_id FROM datasets WHERE name = ?", (dataset,)
        ).fetchone()[0]
        params: dict[str, tuple[object, str]] = resolve_params(
            self.connection, session_id, dataset_id
        )
        rows: list[tuple[str, str, str]] = []
        for name in sorted(self.parameter_names()):
            if name in params:
                rows.append((name, f"{params[name][0]!s}", params[name][1]))
            elif name in READER_DEFAULTS:
                rows.append((name, f"{READER_DEFAULTS[name]!s}", PROGRAM_DEFAULT))
            else:
                rows.append((name, "", "not set"))
        for run in self.connection.execute(
            "SELECT run_name, polarity_flag FROM runs WHERE session_id = ? AND stimulus = 'click' "
            "ORDER BY run_name",
            (session_id,),
        ):
            outcome: str = {None: "not checked", 0: "ok", 1: "upside down?"}[run["polarity_flag"]]
            rows.append((f"polarity {run['run_name']:s}", outcome, "polarity check"))
        self.params_table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for column, text in enumerate(values):
                self.params_table.setItem(row, column, QtWidgets.QTableWidgetItem(text))
        self.params_table.resizeColumnsToContents()

    def parameter_names(self) -> list[str]:
        """The analysis parameters (the analysis_params columns)."""
        return [
            row[1]
            for row in self.connection.execute("PRAGMA table_info(analysis_params)")
            if row[1] not in ("param_id", "scope", "scope_id")
        ]

    def edit_parameter(self, row: int, column: int) -> None:
        """Ask for a new value of the double-clicked parameter, and the scope to save it at."""
        dataset, session_id = self.selected()
        name: str = self.params_table.item(row, 0).text()
        if session_id is None or name not in self.parameter_names():
            return  # the polarity rows are not parameters
        subject_id: int | None = self.connection.execute(
            "SELECT subject_id FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()[0]
        dialog: QtWidgets.QDialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle(f"Set {name:s}")
        form: QtWidgets.QFormLayout = QtWidgets.QFormLayout(dialog)
        value: QtWidgets.QLineEdit = QtWidgets.QLineEdit(self.params_table.item(row, 1).text())
        form.addRow("Value (empty: clear)", value)
        scope: QtWidgets.QComboBox = QtWidgets.QComboBox()
        scope.addItems(["session", "subject", "dataset"] if subject_id else ["session", "dataset"])
        form.addRow("Applies to", scope)
        buttons: QtWidgets.QDialogButtonBox = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.save_parameter(name, value.text(), scope.currentText())

    def save_parameter(self, name: str, text: str, scope: str) -> None:
        """Save a parameter for the selected subject at a scope (session, subject or dataset),
        then show it and re-analyze the subject if its dataset is the one analyzed.

        Parameters
        ----------
        name : str
            the parameter (an analysis_params column)
        text : str
            the value as typed; empty clears it at the scope
        scope : str
            "session", "subject" or "dataset"
        """
        dataset, session_id = self.selected()
        try:
            value: float | int | None = None
            if text.strip() != "":
                value = int(float(text)) if name in INTEGER_PARAMS else float(text)
        except ValueError:
            self.write_log(f"{name:s}: '{text:s}' is not a number; not saved.")
            return
        scope_id: int = {
            "session": session_id,
            "subject": self.connection.execute(
                "SELECT subject_id FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()[0],
            "dataset": self.connection.execute(
                "SELECT dataset_id FROM datasets WHERE name = ?", (dataset,)
            ).fetchone()[0],
        }[scope]
        set_param(self.connection, scope, scope_id, name, value)
        self.write_log(
            f"{name:s} = {value!s} saved for the {scope:s}"
            if value is not None
            else f"{name:s} cleared for the {scope:s}"
        )
        self.show_parameters(dataset, session_id)
        if self.analysis is not None and self.analysis["dataset"] == dataset:
            self.reanalyze_subject()

    def reanalyze_subject(self) -> None:
        """Re-analyze the selected subject only, and put it into the current analysis."""
        dataset, session_id = self.selected()
        if session_id is None:
            self.write_log("Select a subject first.")
            return
        if self.analysis is None or self.analysis["dataset"] != dataset:
            self.write_log(f"Analyze {dataset:s} first.")
            return
        stimulus: str = self.analysis["stimulus"]
        db_path: Path = self.db_path
        root_paths: dict[str, Path] = self.root_paths
        csv_folder: Path = self.analysis["csv_folder"]

        def analyze(progress: Callable[[str], None]) -> dict:
            connection: sqlite3.Connection = open_database(db_path)
            try:
                results, series, problems = analyze_dataset(
                    connection, dataset, root_paths, csv_folder, stimulus, progress, [session_id]
                )
            finally:
                connection.close()
            return {"results": results, "series": series, "problems": problems}

        self.write_log("Re-analyzing ...")
        self.run_task(analyze, self.subject_reanalyzed)

    def subject_reanalyzed(self, update: dict) -> None:
        """Replace the subject's results, series and problems in the current analysis."""
        subjects: set[str] = set(update["results"]["subject"]) | {
            s.subject for s in update["series"]
        }
        subjects |= {problem[0] for problem in update["problems"]}
        analysis: dict = self.analysis
        kept: pd.DataFrame = analysis["results"][~analysis["results"]["subject"].isin(subjects)]
        analysis["results"] = pd.concat([kept, update["results"]], ignore_index=True)
        analysis["series"] = [s for s in analysis["series"] if s.subject not in subjects]
        analysis["series"] += update["series"]
        analysis["problems"] = [p for p in analysis["problems"] if p[0] not in subjects]
        analysis["problems"] += update["problems"]
        for subject, run, problem in update["problems"]:
            self.write_log(f"  {subject:s} {run:s}: {problem:s}")
        self.write_log(f"Re-analyzed {', '.join(sorted(subjects)):s}.")
        if len(analysis["results"]) > 0:
            self.show_summary()
        self.refresh_marks()
        self.show_selection()

    def show_waveforms(self, series: list[LevelSeries]) -> None:
        """Draw the subject's series as stacks: a column per click run or tone frequency."""
        self.waveforms.clear()
        if len(series) == 0:
            return
        ordered: list[LevelSeries] = sorted(series, key=lambda s: (s.run, s.frequency_hz or 0.0))
        # one spacing for all columns, so levels line up and the µV scale is the same
        window: np.ndarray = (ordered[0].t_ms >= STACK_WINDOW_MS[0]) & (
            ordered[0].t_ms <= STACK_WINDOW_MS[1]
        )
        spacing: float = STACK_SPACING * max(
            float(np.nanmax(np.ptp(s.waves_uv[:, window], axis=1))) for s in ordered
        )
        first_plot: pg.PlotItem | None = None
        for one in ordered:
            title: str = one.run if one.frequency_hz is None else f"{one.frequency_hz / 1e3:g} kHz"
            plot: pg.PlotItem = self.waveforms.addPlot(
                title=f"{title:s} (thr {one.threshold_db:.0f})"
            )
            draw_stack_pg(plot, one, spacing)
            if first_plot is None:
                first_plot = plot
            else:
                plot.setYLink(first_plot)
        if ordered[0].excluded:
            self.waveforms.nextRow()
            self.waveforms.addLabel(
                f"EXCLUDED: {ordered[0].exclude_reason or '':s}", color=THRESHOLD_COLOR
            )

    def show_io(self, subject: str) -> None:
        """Plot the subject (group color) over the other included members of its group (gray):
        wave 1 IO for clicks, thresholds vs frequency for tones."""
        self.io_plot.clear()
        results: pd.DataFrame = self.analysis["results"]
        mine: pd.DataFrame = results[results["subject"] == subject]
        if len(mine) == 0:
            return
        group: str = mine["group"].iloc[0] if pd.notna(mine["group"].iloc[0]) else NO_GROUP
        _, looks = group_looks(self.styles, self.analysis["dataset"], [group])
        color: str = looks[group][0]
        others: pd.DataFrame = results[
            (results["group"].fillna(NO_GROUP) == group)
            & (results["subject"] != subject)
            & ~results["excluded"]
        ]
        tones: bool = self.analysis["stimulus"] == "tone"
        self.io_plot.setLogMode(x=tones, y=False)
        x, y = ("frequency_hz", "threshold_db") if tones else ("spl", "wave1_pn_uv")
        for data, pen in ((others, pg.mkPen(EXCLUDED_COLOR, width=1)), (mine, None)):
            for _, run in data.groupby(["subject", "run"]):
                if tones:
                    run = run.groupby(x)[y].first().reset_index()
                if pen is None:
                    self.io_plot.plot(
                        run[x].to_numpy(), run[y].to_numpy(), pen=pg.mkPen(color, width=2.5),
                        symbol="o", symbolBrush=color, symbolSize=6,
                    )  # fmt: skip
                else:
                    self.io_plot.plot(run[x].to_numpy(), run[y].to_numpy(), pen=pen)
        self.io_plot.setLabel("bottom", "Frequency (Hz)" if tones else "Click level (dB SPL)")
        self.io_plot.setLabel("left", "Threshold (dB SPL)" if tones else "Wave 1 P-N (µV)")
        self.io_plot.setTitle(f"{subject:s} ({group:s})")

    def show_summary(self) -> None:
        """Draw the dataset summary of the last analysis in the Summaries dock."""
        while self.summary_layout.count() > 0:
            self.summary_layout.takeAt(0).widget().deleteLater()
        plot: Callable = (
            plot_tone_summary if self.analysis["stimulus"] == "tone" else plot_click_summary
        )
        figure = plot(self.analysis["results"], self.styles, self.analysis["dataset"])
        self.summary_layout.addWidget(FigureCanvasQTAgg(figure))

    # ---- worker tasks ----

    def run_task(
        self, task: Callable[[Callable[[str], None]], object], done: Callable[[object], None]
    ) -> None:
        """Run a task in the worker thread; done is called with its result."""
        if self.thread is not None:
            self.write_log("Busy: wait for the current task to finish.")
            return
        self.set_busy(True)
        self.thread = QtCore.QThread()
        self.worker = TaskWorker(task)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.write_log)
        self.worker.finished.connect(done)
        self.worker.failed.connect(lambda message: self.write_log(f"Failed: {message:s}"))
        for signal in (self.worker.finished, self.worker.failed):
            signal.connect(self.thread.quit)
        self.thread.finished.connect(self.task_ended)
        self.thread.start()

    def task_ended(self) -> None:
        """Release the worker thread and re-enable the toolbar."""
        self.thread.deleteLater()
        self.thread, self.worker = None, None
        self.set_busy(False)

    def set_busy(self, busy: bool) -> None:
        """Disable the actions that start tasks or edit the catalog while a task runs."""
        for action in (
            self.scan_action,
            self.analyze_action,
            self.reanalyze_action,
            self.exclude_action,
        ):
            action.setEnabled(not busy)

    def start_scan(self) -> None:
        """Scan every data root for new runs, then add subjects and dataset members."""
        db_path: Path = self.db_path
        root_paths: dict[str, Path] = self.root_paths

        def scan(progress: Callable[[str], None]) -> str:
            connection: sqlite3.Connection = open_database(db_path)
            try:
                added: list[str] = []
                for name, mount in root_paths.items():
                    progress(f"Scanning {name:s} ({mount!s}) ...")
                    summary: dict = scan_root(connection, name, mount, SCAN_SUBDIR)
                    added.append(f"{name:s}: {summary['sessions']:d} sessions, "
                                 f"{summary['runs']:d} runs added")  # fmt: skip
                resolve_copies(connection, root_paths)
                import_subjects(connection, root_paths)
                import_datasets(connection, load_definitions())
            finally:
                connection.close()
            return "; ".join(added)

        self.write_log("Scan started.")
        self.run_task(scan, self.scan_done)

    def scan_done(self, message: str) -> None:
        """Report the scan and refresh the tree."""
        self.write_log(f"Scan done: {message:s}")
        self.populate_tree()

    def start_analysis(self) -> None:
        """Analyze the selected dataset for the chosen stimulus."""
        dataset, _ = self.selected()
        if dataset is None:
            self.write_log("Select a dataset (or one of its subjects) first.")
            return
        stimulus: str = STIMULI[self.stimulus_box.currentText()]
        db_path: Path = self.db_path
        root_paths: dict[str, Path] = self.root_paths
        try:
            csv_folder: Path = Path(self.results_root or load_results_root(), dataset, "waveforms")
        except KeyError as err:
            csv_folder = Path(tempfile.gettempdir(), "abrplotting_waveforms", dataset)
            self.write_log(f"{err!s}; waveform CSVs go to {csv_folder!s}")

        def analyze(progress: Callable[[str], None]) -> dict:
            connection: sqlite3.Connection = open_database(db_path)
            try:
                results, series, problems = analyze_dataset(
                    connection, dataset, root_paths, csv_folder, stimulus, progress
                )
            finally:
                connection.close()
            return {"dataset": dataset, "stimulus": stimulus, "results": results,
                    "series": series, "problems": problems,
                    "csv_folder": csv_folder}  # fmt: skip

        self.write_log(f"Analyzing {dataset:s} ({stimulus:s}s) ...")
        self.run_task(analyze, self.analysis_done)

    def analysis_done(self, analysis: dict) -> None:
        """Keep the analysis, report problems, and show the summary and selection."""
        self.analysis = analysis
        for subject, run, problem in analysis["problems"]:
            self.write_log(f"  {subject:s} {run:s}: {problem:s}")
        n_subjects: int = analysis["results"]["subject"].nunique()
        self.write_log(
            f"Analyzed {analysis['dataset']:s}: {n_subjects:d} subjects, "
            f"{len(analysis['problems']):d} problems."
        )
        if len(analysis["results"]) > 0:
            self.show_summary()
        self.refresh_marks()  # the analysis has set the polarity flags
        self.show_selection()

    # ---- editing and export ----

    def toggle_exclusion(self) -> None:
        """Exclude the selected subject from its dataset (asking for a reason), or include it."""
        dataset, session_id = self.selected()
        if session_id is None:
            self.write_log("Select a subject first.")
            return
        member: sqlite3.Row = self.connection.execute(
            "SELECT m.dataset_id, m.exclude FROM dataset_members m JOIN datasets d "
            "USING (dataset_id) WHERE d.name = ? AND m.session_id = ?",
            (dataset, session_id),
        ).fetchone()
        reason: str | None = None
        if not member["exclude"]:
            reason, ok = QtWidgets.QInputDialog.getText(self, "Exclude", "Reason for excluding:")
            if not ok or reason.strip() == "":
                return
        self.set_exclusion(member["dataset_id"], session_id, reason)

    def set_exclusion(self, dataset_id: int, session_id: int, reason: str | None) -> None:
        """Save an exclusion (reason given) or inclusion (None), and update the views."""
        self.connection.execute(
            "UPDATE dataset_members SET exclude = ?, exclude_reason = ? "
            "WHERE dataset_id = ? AND session_id = ?",
            (int(reason is not None), reason, dataset_id, session_id),
        )
        self.connection.commit()
        row: sqlite3.Row = self.connection.execute(
            f"SELECT m.exclude, m.exclude_reason, s.data_directory, {POLARITY_SQL:s} "
            "FROM dataset_members m JOIN sessions s USING (session_id) "
            "WHERE m.dataset_id = ? AND m.session_id = ?",
            (dataset_id, session_id),
        ).fetchone()
        subject: str = Path(row["data_directory"]).name
        self.mark_member(self.tree.selectedItems()[0], subject, row)
        self.write_log(f"{subject:s}: " + (f"excluded ({reason:s})" if reason else "included"))
        if self.analysis is not None:  # the last analysis follows, without re-analyzing
            results: pd.DataFrame = self.analysis["results"]
            results.loc[results["subject"] == subject, "excluded"] = reason is not None
            results.loc[results["subject"] == subject, "exclude_reason"] = reason
            for one in self.analysis["series"]:
                if one.subject == subject:
                    one.excluded, one.exclude_reason = reason is not None, reason
            if len(results) > 0:
                self.show_summary()

    def export(self) -> None:
        """Write the last analysis to <results_root>/<dataset>: CSVs, summary and PDFs."""
        if self.analysis is None:
            self.write_log("Analyze a dataset first.")
            return
        try:
            root: Path = self.results_root or load_results_root()
        except KeyError as err:
            self.write_log(f"Export: {err!s}")
            return
        out: Path = Path(root, self.analysis["dataset"])
        out.mkdir(parents=True, exist_ok=True)
        stimulus: str = self.analysis["stimulus"]
        self.analysis["results"].to_csv(Path(out, f"{stimulus:s}_results.csv"), index=False)
        pd.DataFrame(self.analysis["problems"], columns=["subject", "run", "problem"]).to_csv(
            Path(out, f"{stimulus:s}_problems.csv"), index=False
        )
        plot: Callable = plot_tone_summary if stimulus == "tone" else plot_click_summary
        plot(self.analysis["results"], self.styles, self.analysis["dataset"]).savefig(
            Path(out, f"{stimulus:s}_summary.pdf")
        )
        if stimulus == "tone":
            write_tone_grids(self.analysis["series"], Path(out, "tone_grids.pdf"))
        else:
            write_click_stacks(self.analysis["series"], Path(out, "click_stacks.pdf"))
        self.write_log(f"Exported to {out!s}")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Close the database connection with the window."""
        self.connection.close()
        super().closeEvent(event)


def draw_stack_pg(plot: pg.PlotItem, series: LevelSeries, spacing: float) -> None:
    """Draw one series stacked by level into a pyqtgraph plot, as click_analysis.draw_stack
    does for the PDFs: threshold trace red, below threshold gray, P1/N1 marked above.

    Parameters
    ----------
    plot : pg.PlotItem
        the plot to draw into
    series : LevelSeries
        from analyze_dataset
    spacing : float
        the spacing between traces, µV
    """
    window: np.ndarray = (series.t_ms >= STACK_WINDOW_MS[0]) & (series.t_ms <= STACK_WINDOW_MS[1])
    t: np.ndarray = series.t_ms[window]
    waves: np.ndarray = series.waves_uv[:, window]
    above: np.ndarray = series.spls >= series.threshold_db
    threshold_level: float = float(np.min(series.spls[above])) if np.any(above) else np.nan
    for row, j in enumerate(np.argsort(series.spls)):
        offset: float = row * spacing
        spl: float = float(series.spls[j])
        if spl == threshold_level:
            pen: QtGui.QPen = pg.mkPen(THRESHOLD_COLOR, width=2)
        elif above[j]:
            pen = pg.mkPen("k", width=1)
        else:
            pen = pg.mkPen(BELOW_COLOR, width=1)
        plot.plot(t, waves[j] + offset, pen=pen)
        label: pg.TextItem = pg.TextItem(f"{spl:.0f}", color="k", anchor=(0, 0.5))
        label.setPos(STACK_WINDOW_MS[1] + 0.1, offset)
        plot.addItem(label)
        if above[j]:
            for times, symbol in ((series.p1_ms, "t1"), (series.n1_ms, "t")):
                if np.isfinite(times[j]) and STACK_WINDOW_MS[0] <= times[j] <= STACK_WINDOW_MS[1]:
                    k: int = int(np.argmin(np.abs(t - times[j])))
                    plot.plot([t[k]], [waves[j, k] + offset], pen=None, symbol=symbol,
                              symbolSize=7, symbolBrush=pen.color())  # fmt: skip
    plot.hideAxis("left")
    plot.setLabel("bottom", "Time (ms)")
    plot.setXRange(STACK_WINDOW_MS[0], STACK_WINDOW_MS[1] + 0.8, padding=0)


def main() -> None:
    """Start the GUI."""
    print(f"ABRPlotting  version {get_version_string():s}")
    parser = argparse.ArgumentParser(description="ABRPlotting: browse, analyze and export ABRs")
    parser.add_argument("--db", type=Path, default=DATABASE_FILE, help="database file")
    args: argparse.Namespace = parser.parse_args()
    app: QtWidgets.QApplication = QtWidgets.QApplication(sys.argv)
    window: MainWindow = MainWindow(args.db)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
