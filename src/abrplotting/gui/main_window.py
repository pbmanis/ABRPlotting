"""
The ABRPlotting main window: browse the catalog, analyze datasets, review subjects and
export results.

The window holds no analysis code. It calls the functions the command-line tools and tests
call (scan_data, import_subjects, import_datasets, dataset_analysis, click_analysis,
tone_analysis), so every result can be reproduced without it. Scans and analyses run in a
worker thread, each with its own database connection, so the window stays responsive.

Selecting a dataset (or one of its subjects) loads its saved analysis for the stimulus
chosen (Clicks/Tones) from the catalog and <results_root>/<dataset>/cache, without
re-analyzing. A subject whose saved analysis is out of date (a parameter or a trace exclusion
changed since, or its saved waveforms are missing) is marked [stale]; selecting it
re-analyzes it.

Docks (they can be moved, stacked as tabs or floated)::

    Datasets       dataset -> group -> subject, subjects in blue-gray. Excluded subjects stay
                   listed, in gray and italic with their reason; they are only left out of
                   the summaries. A subject with a click run whose response looks upside
                   down (runs.polarity_flag, set when analyzed) is marked [?Polarity], in
                   red-orange; one whose saved analysis is out of date, [stale]. Each
                   subject's tooltip says which (OK, ?Polarity, Excluded, Stale).
    Waveforms      the selected subject's runs, stacked by level (clicks: a column per run;
                   tones: a column per frequency), P1/N1 marked where found. With Plot
                   options > Superimpose (the default) the tone runs at one frequency share
                   a column, each run in its own color, its threshold traces thick and their
                   labels boxed (fit red, tracked magenta); an average of the runs
                   (average_repeats) is black, "avg". The columns fit the width of the dock.
                   Times are ms from each run's latency reference (the stimulus onset).
                   Right-click a trace to exclude it (or include it again). Show excluded
                   draws excluded runs and traces faded, or hides them. A movable voltage
                   scale bar (ScaleBar; right-click: scale bar or ruler) stays visible over
                   every column.
    Summaries      the dataset summary (click IO and thresholds, or tone thresholds), leaving
                   out excluded subjects, runs and traces, and the runs an average stands for
    IO functions   the selected subject (group color) over the rest of its group (gray):
                   wave 1 P1-N1 amplitude for clicks; for tones the fit threshold (solid)
                   and the tracked threshold (dashed) vs frequency, one line of each per
                   subject in ascending frequency (the mean of the runs at a repeated
                   frequency), labeled at the octaves
    Parameters     every analysis parameter for the subject, by name with its unit and the
                   scope its value comes from ("default (program)" where none is set), in
                   groups (PARAMETER_LABELS), with the polarity check of each click run and
                   the latency reference of each run. Right-click a name for what it does.
                   Click a value to change it (the dialog opens above it), choosing whether
                   it applies to the session, the subject or the whole dataset (a latency
                   reference: its run or the dataset; ABRA's settings: the dataset only,
                   confirmed when changed from ABRA's value); an empty value clears it at
                   that scope. The subject is then re-analyzed (average_repeats only reloads).
    Database       the catalog's tables, read only (a table picker and Refresh)
    Log            progress and problems

Toolbar: Scan (find new runs on the data roots and add them to the catalog), Clicks/Tones,
Analysis method (the selected dataset's: P1/N1 tracker or ABRA; each method's saved analysis
is kept, and changing it shows that method's), Analyze (every subject of the dataset holding
the selection, with its method, saving the analysis; the
selection only chooses the dataset), Re-analyze subject (the selected subject only, e.g.
after changing its parameters), Exclude/Include (the selected subject from its dataset, and
any of its runs, with a reason), Plot options (runs superimposed or side by side, which
thresholds are marked, the time range, the Y scale, the Minimum latency line), Export
(results, summary and per-subject PDFs to
<results_root>/<dataset>; the PDFs follow Plot options and Show excluded).

Usage::

    python -m abrplotting.gui.main_window [--db FILE]
"""

import argparse
import importlib.util
import sqlite3
import sys
import tempfile
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyqtgraph as pg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PyQt6 import QtCore, QtGui, QtWidgets, sip
from pyqtgraph.dockarea import Dock, DockArea

from abrplotting.click_analysis import (
    AVERAGE_COLOR,
    MARKINGS,
    MIN_LATENCY_COLOR,
    RUN_COLORS,
    STACK_SPACING,
    THRESHOLD_COLOR,
    StackOptions,
    marked_thresholds,
    plot_click_summary,
    stack_columns,
    stack_traces,
    time_ticks,
    write_click_stacks,
)
from abrplotting.database import (
    DATABASE_FILE,
    active_exclusions,
    open_database,
    resolve_params,
    run_param,
    set_exclusion,
    set_param,
)
from abrplotting.dataset_analysis import (
    AVERAGE_RUN,
    LevelSeries,
    analyze_dataset,
    load_analysis,
    stale_sessions,
)
from abrplotting.db_reader import READER_DEFAULTS
from abrplotting.detectors import METHODS
from abrplotting.detectors.abra import THRESHOLD_MODEL, WAVE1_MODEL
from abrplotting.detectors.abra import models_folder as abra_models_folder
from abrplotting.import_datasets import import_datasets, import_folder_datasets, load_definitions
from abrplotting.import_subjects import import_subjects
from abrplotting.plot_styles import NO_GROUP, group_looks, load_plot_styles
from abrplotting.scan_data import (
    load_data_roots,
    load_folder_roots,
    load_results_root,
    resolve_copies,
    scan_root,
)
from abrplotting.tone_analysis import plot_tone_summary, write_tone_grids
from abrplotting.version import get_version_string

STIMULI: dict[str, str] = {"Clicks": "click", "Tones": "tone"}  # toolbar label -> stimulus
SCAN_SUBDIR: str = "abr_data"  # the directory scanned on each data root
MEMBER_ROLE: int = QtCore.Qt.ItemDataRole.UserRole  # tree items: (dataset, session_id)
EXCLUDED_COLOR: str = "#9E9E9E"
INTEGER_PARAMS: tuple[str, ...] = ("invert", "fit_index")  # parameters edited as integers
BOOLEAN_PARAMS: tuple[str, ...] = (
    "invert", "average_repeats", "abra_filter",
)  # shown as True/False (1/0)  # fmt: skip
# set for a whole dataset only: every subject of a dataset is analyzed the same way
DATASET_ONLY_PARAMS: tuple[str, ...] = (
    "abra_filter", "abra_sigma_points", "abra_peak_spacing_points", "abra_trough_spacing_points",
    "abra_start_points", "abra_n_peaks", "abra_response_cutoff",
)  # fmt: skip
ABRA_POINT_MS: float = 10.0 / 244.0  # one point of ABRA's 244-point, 10 ms trace
SOUND_SPEED_M_S: float = 344.0  # for the acoustic delay shown with Speaker Distance
ABRA_MODEL_FILES: tuple[str, ...] = (WAVE1_MODEL, THRESHOLD_MODEL)  # in abra_models
PARAM_ROLE: int = QtCore.Qt.ItemDataRole.UserRole  # Parameters name cells: the column
HELP_ROLE: int = QtCore.Qt.ItemDataRole.UserRole + 1  # Parameters name cells: the help text
RUN_ROLE: int = QtCore.Qt.ItemDataRole.UserRole + 2  # Parameters name cells: a row's run_id
HELP_COLUMNS: int = 40  # the right-click help is wrapped at this many characters
HASH_CHARS: int = 10  # the Database dock shows the last this many characters of a hash
# the Parameters dock's rows, in order: parameter -> (name shown, unit). The polarity check
# of each click run follows sample_rate_hz; parameters not listed come before scale.
PARAMETER_LABELS: dict[str, tuple[str, str]] = {
    "average_repeats": ("Average Repeats", ""),
    "sample_rate_hz": ("Sample Rate", "Hz"),
    "invert": ("Invert", ""),
    "lpf_hz": ("LPF", "Hz"),
    "hpf_hz": ("HPF", "Hz"),
    "speaker_distance_cm": ("Speaker Distance", "cm"),
    # one row per run (Latency Reference <run>), after Speaker Distance
    "latency_reference_ms": ("Latency Reference", "ms"),
    "click_threshold_factor": ("Click Threshold", "× SD"),
    "tone_threshold_factor": ("Tone Threshold", "× SD"),
    "estimated_threshold_db": ("Click Threshold (Visual)", "dB SPL"),
    "min_latency_ms": ("Minimum Latency", "ms"),
    "p1_first_window_ms": ("P1 Window, Highest Level", "ms"),
    "p1_before_ms": ("P1 Window Start, Lower Levels", "ms"),
    "p1_after_ms": ("P1 Window End, Lower Levels", "ms"),
    "p1_noise_factor": ("P1 Prominence", "× SD"),
    "max_dur_ms": ("Trace Duration", "ms"),
    "fit_index": ("Fit Index", ""),
    # ABRA (shown for datasets analyzed with it); "points" are of its 244-point, 10 ms trace
    "abra_filter": ("ABRA Filter", ""),
    "abra_sigma_points": ("ABRA Smoothing (Gaussian sigma)", "points"),
    "abra_peak_spacing_points": ("ABRA Minimum Peak Spacing", "points"),
    "abra_trough_spacing_points": ("ABRA Minimum Trough Spacing", "points"),
    "abra_start_points": ("ABRA Search Start Before Wave I", "points"),
    "abra_n_peaks": ("ABRA Peaks", ""),
    "abra_response_cutoff": ("ABRA Response Probability Cutoff", "0-1"),
    "scale": ("Scale", ""),
    "vscale": ("V Scale", ""),
}
PROGRAM_DEFAULT: str = "default (program)"  # the scope shown for db_reader.READER_DEFAULTS
# subject colors in the tree, (light, dark) for the light and dark system appearance
SUBJECT_COLORS: dict[str, tuple[str, str]] = {
    "ok": ("#3F5F8A", "#8FB0D6"),  # blue-gray
    "polarity": ("#D84315", "#FF8A65"),  # red-orange: a click run flagged as upside down
    "excluded": ("#9E9E9E", "#9E9E9E"),  # gray
}
POLARITY_TIP: str = (
    "?Polarity: in at least one click run the first large deflection is negative, so the "
    "recording leads may have been reversed. Check the waveforms; if they are upside down, "
    "set Invert to True in Parameters (click its value)."
)
STALE_TIP: str = (
    "Stale: the saved analysis is out of date (a parameter or a trace exclusion changed since, "
    "or its saved waveforms are missing). Selecting the subject re-analyzes it."
)
# what each analysis parameter does (tooltips in the Parameters dock)
PARAMETER_HELP: dict[str, str] = {
    "hpf_hz": "High-pass filter cutoff (Hz) applied to the waveforms before analysis.",
    "lpf_hz": "Low-pass filter cutoff (Hz) applied to the waveforms before analysis.",
    "invert": "True flips the waveforms upside down (for recordings made with the leads "
    "reversed); False leaves them as recorded.",
    "min_latency_ms": "P1 is never looked for earlier than this time (ms from the run's "
    "Latency Reference, the stimulus onset), at any level. The default, -1 ms, is the start "
    "of the trace. Raise it if P1 is picked on an early bump. The polarity check also "
    "starts here.",
    "p1_first_window_ms": "At the highest level only, P1 is looked for from Minimum Latency "
    "to Minimum Latency plus this value (ms). P1 is the earliest peak there whose prominence "
    "is at least P1 Prominence x the baseline SD and at least 25% of the largest prominence "
    "in the window.",
    "p1_before_ms": "At each lower level, the P1 window starts this long (ms) before the P1 "
    "found at the nearest higher level that had one, but never before Minimum Latency. "
    "Example: previous P1 at 1.50 ms, 0.2 ms: the window starts at 1.30 ms.",
    "p1_after_ms": "At each lower level, the P1 window ends this long (ms) after the P1 found "
    "at the nearest higher level that had one. Example: previous P1 at 1.50 ms, 0.5 ms: the "
    "window ends at 2.00 ms. Latency grows as the level falls, so this is normally larger "
    "than P1 Window Start; too large a value may reach wave 2 near threshold.",
    "p1_noise_factor": "A peak counts as P1 (or as the wave-2 peak that ends the N1 search) "
    "only if its prominence is at least this many baseline SDs (baseline: 20-25 ms from the "
    "start of the trace).",
    "latency_reference_ms": "The time (ms from the start of the trace) of the electrical "
    "stimulus onset; latencies, Minimum Latency, the P1 windows and the waveform time axis "
    "are measured from it. Set for one run or for the whole dataset; when not set it comes "
    "from the run's data: 1 ms for ABR4, and for pyabr3 1 ms plus the fraction of a sample "
    "left when the record was cut 1 ms before the protocol's delay.",
    "speaker_distance_cm": "Distance from the speaker to the ear (free field). The acoustic "
    "delay it gives (at 344 m/s) is shown with it, for reference; it is not subtracted from "
    "the latencies.",
    "abra_filter": "True gives ABRA the traces filtered with LPF and HPF; False gives it the "
    "unfiltered traces.",
    "abra_sigma_points": "ABRA smooths each trace with a Gaussian of this SD before finding "
    "its peaks. A point is one sample of ABRA's 244-point, 10 ms trace (0.041 ms).",
    "abra_peak_spacing_points": "ABRA's peaks (waves I-V) must be at least this many points "
    "apart (0.041 ms each).",
    "abra_trough_spacing_points": "ABRA's troughs must be at least this many points apart "
    "(0.041 ms each).",
    "abra_start_points": "ABRA looks for peaks from this many points (0.041 ms each) before "
    "the wave I time its network predicts.",
    "abra_n_peaks": "How many of the largest peaks ABRA keeps (waves I to V).",
    "abra_response_cutoff": "ABRA's threshold network gives each level's trace a response "
    "probability from 0 to 1; the level is a response when it is above this cutoff. The "
    "threshold is the lowest response level, going down until two levels in a row are not "
    "responses. A higher cutoff asks for more certainty, so thresholds tend to rise.",
    "click_threshold_factor": "Threshold criterion for clicks: a response must reach this "
    "many baseline SDs (P1-N1 amplitude; also the old P-P method).",
    "tone_threshold_factor": "Threshold criterion for tones: a response must reach this "
    "many baseline SDs.",
    "sample_rate_hz": "Sample rate (Hz) to use instead of the one from the run date (ABR4: "
    "50 kHz for runs from 2022-01-01 to 2025-12-30, else 100 kHz). Normally left empty.",
    "estimated_threshold_db": "A threshold judged by eye (dB SPL), where one was recorded. "
    "Stored for reference; not used by the analysis.",
    "max_dur_ms": "Trace duration (ms) from the experiment's configuration. Stored; not used "
    "by the current analysis.",
    "scale": "Amplitude scale factor from the experiment's configuration. Stored; not used "
    "by the current analysis.",
    "vscale": "Extra amplitude correction from the experiment's configuration (early pyabr3 "
    "data). Stored; not used by the current analysis.",
    "fit_index": "Index of the first level used in the old IO fit, from the experiment's "
    "configuration. Stored; not used by the current analysis.",
    "average_repeats": "True averages the subject's repeated runs at each frequency, weighted "
    "by their sweeps (excluded runs and traces left out); the average replaces the runs in "
    "the summaries. False (the default) keeps the runs separate. Changing it does not "
    "re-analyze.",
}
# bug fixed 2026-12-11: the waveform columns fit the dock; no minimum width or scrolling
# COLUMN_WIDTH: int = 150  # minimum width (pixels) of a waveform column; the dock scrolls
# the Plot options menu: (section, ((key, menu text), ...)); the first of each is the default
PLOT_OPTION_CHOICES: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("Runs at one frequency", (("superimpose", "Superimpose"), ("side_by_side", "Side by side"))),
    (
        "Threshold marking",
        (
            ("both", "Fit and tracked"),
            ("fit", "Fit only (red)"),
            ("tracked", "Tracked only (magenta)"),
        ),
    ),
    # bug fixed 2026-12-15: the ranges start at the trace start (-1 ms, from the stimulus
    # onset), so the baseline before the stimulus is shown; keys are "start:end"
    # ("Time range", (("0-10", "0-10 ms"), ("0-12", "0-12 ms"), ("custom", "Custom..."))),
    (
        "Time range",
        (("-1:10", "-1 to 10 ms"), ("-1:12", "-1 to 12 ms"), ("custom", "Custom...")),
    ),
    (
        "Y scale",
        (("y_auto", "Auto"),)
        + tuple((f"y_{uv:g}", f"±{uv:g} µV") for uv in (1.0, 2.0, 3.0, 5.0, 8.0, 10.0)),
    ),
)
# the Plot options checked at start (StackOptions' defaults)
PLOT_OPTION_DEFAULTS: tuple[str, ...] = ("superimpose", "both", "-1:10", "y_2")
SCOPE_TIP: str = (
    "Where the value comes from: session, subject or dataset (most specific wins), or "
    "'default (program)' when none is set."
)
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


class TraceCurve(pg.PlotCurveItem):
    """One trace of a stack, which opens the trace menu on right-click.

    The menu is given every trace under the pointer (superimposed runs overlap), so each
    one can be excluded or included.
    """

    def __init__(
        self,
        series: LevelSeries,
        spl: float,
        menu: Callable[[list[tuple[LevelSeries, float]], QtCore.QPointF], None] | None,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        series : LevelSeries
            the series the trace belongs to
        spl : float
            the trace's level, dB SPL
        menu : Callable[[list[tuple[LevelSeries, float]], QtCore.QPointF], None] | None
            called on right-click with (series, level) of each trace under the pointer and
            the screen position; None for no menu
        **kwargs : Any
            for pg.PlotCurveItem (x, y, pen)
        """
        super().__init__(**kwargs)
        self.series: LevelSeries = series
        self.spl: float = spl
        self.menu: Callable[[list[tuple[LevelSeries, float]], QtCore.QPointF], None] | None = menu
        self.setClickable(True, width=8)  # pixels either side of the trace

    def mouseClickEvent(self, ev: Any) -> None:
        """On a right-click on the trace, open the menu for the traces under the pointer;
        other clicks as pg.PlotCurveItem (a right-click elsewhere opens the plot's menu).

        Parameters
        ----------
        ev : pyqtgraph.GraphicsScene.mouseEvents.MouseClickEvent
            the click
        """
        if (
            self.menu is None
            or ev.button() != QtCore.Qt.MouseButton.RightButton
            or not self.mouseShape().contains(ev.pos())
        ):
            super().mouseClickEvent(ev)
            return
        ev.accept()
        hits: list[tuple[LevelSeries, float]] = [
            (item.series, item.spl)
            for item in self.getViewBox().addedItems
            if isinstance(item, TraceCurve)
            and item.mouseShape().contains(item.mapFromScene(ev.scenePos()))
        ]
        self.menu(hits, ev.screenPos())


def bar_length(length_uv: float) -> float:
    """A scale bar's length, rounded to its steps: 0.2 µV up to 1 µV, 0.5 µV up to 5 µV,
    1 µV up to 10 µV, and 2 µV above that (at least 0.2 µV).

    Parameters
    ----------
    length_uv : float
        the length, µV

    Returns
    -------
    float
        the rounded length, µV
    """
    step: float = 0.2 if length_uv <= 1.0 else 0.5 if length_uv <= 5.0 else 1.0
    if length_uv > 10.0:
        step = 2.0
    return max(0.2, round(round(length_uv / step) * step, 6))


class ScaleBar(pg.ROI):
    """The voltage scale of the Waveforms dock: a bar ("x µV", with ticks at its ends) or a
    ruler (ticks every 0.05, 0.1 or 0.2 µV by its length; longer every 5 ticks, longer and
    labeled every 10; its full length, to 20 nV, at the top).

    It is drawn over the whole dock (not in a plot, which would clip it), in pixels, and
    sized from the µV scale of the first column (every column has the same µV scale). Drag
    it to move it anywhere in the dock; drag the handle at its top to change its length (it
    stays vertical; a bar's length is rounded to its steps, see bar_length); right-click it
    to choose the kind. The lines have a white outline, so it shows on a light or dark
    background, and turn blue under the pointer. Its kind, length and position are written
    to the kept dict, so redraws keep it.
    """

    WIDTH_PX: float = 12.0  # the longest ticks, pixels
    LINE: QtGui.QPen = pg.mkPen("k", width=1.5)
    HOVER_LINE: QtGui.QPen = pg.mkPen("#1E88E5", width=2.0)
    OUTLINE: QtGui.QPen = pg.mkPen("w", width=4.0)

    def __init__(self, kept: dict) -> None:
        """
        Parameters
        ----------
        kept : dict
            the window's scale bar settings: "kind" ("bar" or "ruler"), and "length_uv" and
            "pos" (the bottom of the line, in the dock's pixels), None until the scale bar
            is resized or moved; updated here
        """
        super().__init__(
            (0.0, 0.0), (self.WIDTH_PX, 1.0), movable=True,
            handlePen=pg.mkPen("#1E88E5", width=2), handleHoverPen=pg.mkPen("#E53935", width=2),
        )  # fmt: skip
        self.kept: dict = kept
        self.setZValue(1000)  # over the plots
        self.view: pg.ViewBox | None = None  # the first column's, for the µV scale
        self.uv_per_px: float = 0.0
        self.default_length_uv: float = 1.0
        self.default_point: QtCore.QPointF = QtCore.QPointF(0.0, 0.0)
        self.labels: list[pg.TextItem] = []
        # fits the scale bar to the view after its scale changes, not during the change
        # (which can be in the middle of painting the scene)
        self.rescale_timer: QtCore.QTimer = QtCore.QTimer(self)
        self.rescale_timer.setSingleShot(True)
        self.rescale_timer.timeout.connect(self.rescale)
        self.addScaleHandle([0, 0], [0, 1])  # at the top, the bottom fixed: only the length
        self.sigRegionChanged.connect(self.update_labels)
        self.sigRegionChangeFinished.connect(self.finish_change)

    def set_view(
        self, view: pg.ViewBox, default_length_uv: float, default_point: QtCore.QPointF
    ) -> None:
        """Take the µV scale from a new first column (after the waveforms are redrawn).

        Parameters
        ----------
        view : pg.ViewBox
            the first column's view
        default_length_uv : float
            the length until the scale bar is resized, µV (rounded as bar_length does)
        default_point : QtCore.QPointF
            where the bottom of the line goes until the scale bar is moved, in the view's
            coordinates (ms, µV)
        """
        self.view = view
        self.default_length_uv = bar_length(default_length_uv)
        self.default_point = default_point
        view.sigTransformChanged.connect(lambda *_: self.rescale_timer.start(0))
        self.rescale_timer.start(0)

    def length_uv(self) -> float:
        """The length shown, µV.

        Returns
        -------
        float
            the length in pixels times the view's µV per pixel
        """
        return float(self.state["size"][1]) * self.uv_per_px

    def rescale(self) -> None:
        """Size the scale bar from the view's µV per pixel, with its bottom at the kept (or
        default) position, kept inside the dock."""
        if self.view is None or sip.isdeleted(self.view) or self.scene() is None:
            return
        uv_per_px: float = float(self.view.viewPixelSize()[1])
        if not uv_per_px > 0.0:
            return
        self.uv_per_px = uv_per_px
        length_px: float = (self.kept["length_uv"] or self.default_length_uv) / uv_per_px
        bottom: QtCore.QPointF = (
            QtCore.QPointF(*self.kept["pos"])
            if self.kept["pos"] is not None
            else self.view.mapViewToScene(self.default_point)
        )
        area: QtCore.QRectF = self.scene().views()[0].sceneRect()
        x: float = min(max(bottom.x(), area.left()), area.right() - 3.0 * self.WIDTH_PX)
        y: float = min(max(bottom.y(), area.top() + length_px), area.bottom())
        self.setPos((x, y - length_px), update=False)
        self.setSize((self.WIDTH_PX, length_px), finish=False)

    def ticks(self) -> list[tuple[float, float, str | None]]:
        """The ticks, from the bottom of the line.

        Returns
        -------
        list[tuple[float, float, str | None]]
            (height µV, length pixels, label or None) of each tick: the two ends of a bar;
            for a ruler, a tick every 0.05 µV (rulers up to 1 µV long), 0.1 µV (up to 4 µV)
            or 0.2 µV, longer every 5 ticks, and longer and labeled every 10
        """
        length: float = self.length_uv()
        if self.kept["kind"] == "bar":
            return [(0.0, self.WIDTH_PX, None), (length, self.WIDTH_PX, None)]
        step: float = 0.05 if length <= 1.0 else 0.1 if length <= 4.0 else 0.2
        ticks: list[tuple[float, float, str | None]] = []
        for k in range(int(length / step + 1e-6) + 1):
            if k % 10 == 0:
                ticks.append((k * step, self.WIDTH_PX, f"{k * step:g}"))
            else:
                ticks.append(
                    (k * step, 0.6 * self.WIDTH_PX if k % 5 == 0 else 0.35 * self.WIDTH_PX, None)
                )
        return ticks

    def update_labels(self) -> None:
        """Replace the labels: a bar's length beside it; a ruler's labeled ticks (each at
        least 12 pixels from the last and from the top) and its full length, to 20 nV, at
        the top."""
        for label in self.labels:
            if label.scene() is not None:
                label.scene().removeItem(label)
        self.labels = []
        if self.uv_per_px <= 0.0:
            return
        length_px: float = float(self.state["size"][1])
        length: float = self.length_uv()
        # (x, y in pixels from the top of the item, text, anchor)
        places: list[tuple[float, float, str, tuple[float, float]]] = []
        if self.kept["kind"] == "bar":
            places.append((self.WIDTH_PX + 2.0, length_px / 2.0, f"{length:g} µV", (0, 0.5)))
        else:
            places.append((0.0, -2.0, f"{round(length / 0.02) * 0.02:.2f} µV", (0, 1)))
            last: float = np.inf
            for height, _, text in self.ticks():
                y: float = length_px - height / self.uv_per_px
                if text is not None and last - y >= 12.0 and y >= 10.0:
                    places.append((self.WIDTH_PX + 2.0, y, text, (0, 0.5)))
                    last = y
        font: QtGui.QFont = QtGui.QFont()
        font.setPointSize(9 if self.kept["kind"] == "bar" else 7)
        for x, y, text, anchor in places:
            label: pg.TextItem = pg.TextItem(
                text, color="k", anchor=anchor, fill=pg.mkBrush(255, 255, 255, 200)
            )
            label.setFont(font)
            label.setParentItem(self)
            label.setPos(x, y)
            self.labels.append(label)

    def finish_change(self) -> None:
        """After a move or resize: round a bar's length to its steps, and keep the length and
        the position of the bottom."""
        if self.uv_per_px <= 0.0:
            return
        length: float = self.length_uv()
        self.kept["length_uv"] = bar_length(length) if self.kept["kind"] == "bar" else length
        bottom: QtCore.QPointF = self.mapToScene(QtCore.QPointF(0.0, self.state["size"][1]))
        self.kept["pos"] = (float(bottom.x()), float(bottom.y()))
        self.rescale()

    def set_kind(self, kind: str) -> None:
        """Draw the scale as a bar or a ruler.

        Parameters
        ----------
        kind : str
            "bar" or "ruler"
        """
        self.kept["kind"] = kind
        self.finish_change()
        self.update_labels()
        self.update()

    def contextMenuEnabled(self) -> bool:
        """The menu is always on (pg.ROI only has one when the ROI is removable).

        Returns
        -------
        bool
            True
        """
        return True

    def getMenu(self) -> QtWidgets.QMenu:
        """The right-click menu: the kind of scale.

        Returns
        -------
        QtWidgets.QMenu
            Scale bar / Ruler, the current one checked
        """
        self.menu = QtWidgets.QMenu()
        group: QtGui.QActionGroup = QtGui.QActionGroup(self.menu)
        for kind, text in (("bar", "Scale bar"), ("ruler", "Ruler")):
            action: QtGui.QAction = self.menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(self.kept["kind"] == kind)
            group.addAction(action)
            action.triggered.connect(lambda _checked, kind=kind: self.set_kind(kind))
        return self.menu

    def boundingRect(self) -> QtCore.QRectF:
        """The line and ticks, with room for the outline.

        Returns
        -------
        QtCore.QRectF
            the item's rectangle, 3 pixels larger on each side
        """
        return QtCore.QRectF(0.0, 0.0, self.WIDTH_PX, float(self.state["size"][1])).adjusted(
            -3.0, -3.0, 3.0, 3.0
        )

    def paint(self, p: QtGui.QPainter, opt: Any, widget: Any) -> None:
        """Draw the vertical line and its ticks (to the right of the line), over a white
        outline; blue under the pointer.

        Parameters
        ----------
        p : QtGui.QPainter
            the painter, in pixels from the top of the line
        opt : QtWidgets.QStyleOptionGraphicsItem
            unused
        widget : QtWidgets.QWidget | None
            unused
        """
        length_px: float = float(self.state["size"][1])
        if self.uv_per_px <= 0.0:
            return
        lines: list[tuple[QtCore.QPointF, QtCore.QPointF]] = [
            (QtCore.QPointF(0.0, 0.0), QtCore.QPointF(0.0, length_px))
        ] + [
            (
                QtCore.QPointF(0.0, length_px - height / self.uv_per_px),
                QtCore.QPointF(tick, length_px - height / self.uv_per_px),
            )
            for height, tick, _ in self.ticks()
        ]
        for pen in (self.OUTLINE, self.HOVER_LINE if self.mouseHovering else self.LINE):
            p.setPen(pen)
            for start, end in lines:
                p.drawLine(start, end)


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
        screen: QtGui.QScreen | None = QtGui.QGuiApplication.primaryScreen()
        if screen is not None:  # most of the screen, so the docks are not cut off
            available: QtCore.QRect = screen.availableGeometry()
            self.resize(int(0.92 * available.width()), int(0.9 * available.height()))
        else:
            self.resize(1600, 1000)
        pg.setConfigOptions(background="w", foreground="k", antialias=True)
        self.db_path: Path = Path(db_path)
        self.connection: sqlite3.Connection = open_database(self.db_path)
        self.root_paths: dict[str, Path] = root_paths if root_paths else load_data_roots()
        # roots holding <dataset>/<group>/<subject> folders, from the same file as root_paths
        self.folder_roots: set[str] = set() if root_paths else load_folder_roots()
        self.results_root: Path | None = results_root
        self.styles: dict = load_plot_styles()
        # the last analysis: dataset, stimulus, results, series and problems
        self.analysis: dict | None = None
        self.thread: QtCore.QThread | None = None
        self.worker: TaskWorker | None = None
        # how the waveforms are drawn (Plot options), and the series last drawn
        self.plot_options: StackOptions = StackOptions()
        # the Waveforms dock's scale bar (ScaleBar), kept while the program runs: the length
        # (µV) and the position of its bottom (the dock's pixels) None until it is resized or
        # moved (then the Y scale's half-height, at the lower right of the first column)
        self.scale_bar: dict = {"kind": "bar", "length_uv": None, "pos": None}
        self.scale_bar_item: ScaleBar | None = None  # made at the first stack drawn
        self.shown_series: list[LevelSeries] = []
        self.last_reason: str = ""  # the last reason for excluding, offered again
        # (dataset, session_id) of the members whose saved analysis is out of date
        self.stale: set[tuple[str, int]] = set()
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
        # the saved analysis for the stimulus chosen (show_selection loads it)
        self.stimulus_box.currentTextChanged.connect(lambda _text: self.show_selection())
        toolbar.addWidget(self.stimulus_box)
        # the selected dataset's analysis method (detectors.METHODS), set for the dataset
        toolbar.addWidget(QtWidgets.QLabel(" Analysis method "))
        self.method_box: QtWidgets.QComboBox = QtWidgets.QComboBox()
        for method, label in METHODS.items():
            self.method_box.addItem(label, method)
        self.method_box.setToolTip(
            "How the selected dataset is analyzed: every subject of a dataset the same way. "
            "Each method's saved analysis is kept, so changing it shows that method's results "
            "(Analyze makes them)."
        )
        self.method_box.activated.connect(self.set_method)
        toolbar.addWidget(self.method_box)
        self.analyze_action: QtGui.QAction = toolbar.addAction("Analyze", self.start_analysis)
        self.reanalyze_action: QtGui.QAction = toolbar.addAction(
            "Re-analyze subject", self.reanalyze_subject
        )
        toolbar.addSeparator()
        self.exclude_action: QtGui.QAction = toolbar.addAction(
            "Exclude/Include", self.toggle_exclusion
        )
        self.export_action: QtGui.QAction = toolbar.addAction("Export", self.export)
        toolbar.addSeparator()
        # Plot options: a drop-down menu, one exclusive choice per section
        options_button: QtWidgets.QToolButton = QtWidgets.QToolButton()
        options_button.setText("Plot options")
        options_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu: QtWidgets.QMenu = QtWidgets.QMenu(options_button)
        self.plot_option_actions: dict[str, QtGui.QAction] = {}
        for section, choices in PLOT_OPTION_CHOICES:
            menu.addSection(section)
            group: QtGui.QActionGroup = QtGui.QActionGroup(menu)
            for key, text in choices:
                action: QtGui.QAction = menu.addAction(text)
                action.setCheckable(True)
                action.setChecked(key in PLOT_OPTION_DEFAULTS)
                group.addAction(action)
                action.triggered.connect(lambda _checked, key=key: self.set_plot_option(key))
                self.plot_option_actions[key] = action
        # a toggle, not one of a set of choices: a dashed line at the Minimum Latency
        menu.addSection("Markers")
        latency_action: QtGui.QAction = menu.addAction("Minimum latency line")
        latency_action.setCheckable(True)
        latency_action.setChecked(self.plot_options.show_min_latency)
        latency_action.triggered.connect(lambda _checked: self.set_plot_option("min_latency"))
        self.plot_option_actions["min_latency"] = latency_action
        options_button.setMenu(menu)
        toolbar.addWidget(options_button)
        font: QtGui.QFont = toolbar.font()  # 11 point, or 12 if that is already the size
        font.setPointSize(12 if font.pointSize() >= 11 else 11)
        toolbar.setFont(font)
        self.stimulus_box.setFont(font)
        options_button.setFont(font)

    def set_plot_option(self, key: str) -> None:
        """Apply a Plot options choice (a key of PLOT_OPTION_CHOICES) and redraw the
        waveforms; Export follows the same options. "custom" asks for the time range.
        "show_excluded" and "hide_excluded" come from the Show excluded button, and
        "min_latency" toggles the dashed Minimum Latency line."""
        options: StackOptions = self.plot_options
        if key in ("superimpose", "side_by_side"):
            options.superimpose = key == "superimpose"
        elif key in ("show_excluded", "hide_excluded"):
            options.show_excluded = key == "show_excluded"
        elif key in MARKINGS:
            options.marking = key
        elif key == "min_latency":  # toggled
            options.show_min_latency = self.plot_option_actions["min_latency"].isChecked()
        elif key.startswith("y_"):  # the half-height of a row, µV, or "auto"
            options.y_scale_uv = None if key == "y_auto" else float(key[2:])
        elif key == "custom":
            text, ok = QtWidgets.QInputDialog.getText(
                self, "Time range", "Start and end (ms from the stimulus), e.g. -1, 15:",
                text=f"{options.window_ms[0]:g}, {options.window_ms[1]:g}",
            )  # fmt: skip
            try:
                start, end = (float(value) for value in text.replace(",", " ").split())
            except ValueError:
                start, end = 0.0, 0.0  # not two numbers
            if not ok or end <= start:
                if ok:
                    self.write_log(f"Time range: give a start and a later end, not {text!r}.")
                # keep the range shown, and check its menu item again
                shown: str = f"{options.window_ms[0]:g}:{options.window_ms[1]:g}"
                self.plot_option_actions.get(shown, self.plot_option_actions["custom"]).setChecked(
                    True
                )
                return
            options.window_ms = (start, end)
            self.plot_option_actions["custom"].setText(f"Custom ({start:g} to {end:g} ms)...")
        else:
            start_text, end_text = key.split(":")
            options.window_ms = (float(start_text), float(end_text))
        self.show_waveforms(self.shown_series)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Restart the waveform redraw timer when the Waveforms view changes width.

        Parameters
        ----------
        watched : QtCore.QObject
            the object the event is for
        event : QtCore.QEvent
            the event

        Returns
        -------
        bool
            False (from QMainWindow.eventFilter): the event is passed on
        """
        if (
            watched is self.waveforms
            and event.type() == QtCore.QEvent.Type.Resize
            and event.size().width() != event.oldSize().width()
        ):
            self.redraw_timer.start()
        return super().eventFilter(watched, event)

    def build_docks(self) -> None:
        """Datasets, Waveforms/Summaries, IO functions, Parameters and Log docks."""
        area: DockArea = DockArea()
        self.setCentralWidget(area)
        self.tree: QtWidgets.QTreeWidget = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Dataset / group / subject"])
        # full names, with a horizontal scroll bar when the dock is narrower
        self.tree.header().setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        self.tree.header().setStretchLastSection(False)
        self.tree.itemSelectionChanged.connect(self.show_selection)
        self.waveforms: pg.GraphicsLayoutWidget = pg.GraphicsLayoutWidget()
        self.waveforms.ci.layout.setHorizontalSpacing(4)  # room for more columns
        # redraw the waveforms (room for the level labels, title size) when a change in the
        # view's width has settled
        self.redraw_timer: QtCore.QTimer = QtCore.QTimer(self)
        self.redraw_timer.setSingleShot(True)
        self.redraw_timer.setInterval(200)
        self.redraw_timer.timeout.connect(lambda: self.show_waveforms(self.shown_series))
        self.waveforms.installEventFilter(self)
        # bug fixed 2026-12-11: right-hand columns were cut off (the macOS scroll bar is hidden
        # until scrolled); the columns now fit the dock
        # # the waveforms scroll sideways when the columns (tone frequencies) do not fit
        # self.waveform_scroll: QtWidgets.QScrollArea = QtWidgets.QScrollArea()
        # self.waveform_scroll.setWidget(self.waveforms)
        # self.waveform_scroll.setWidgetResizable(True)
        self.summary_holder: QtWidgets.QWidget = QtWidgets.QWidget()
        self.summary_layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout(self.summary_holder)
        self.io_plot: pg.PlotWidget = pg.PlotWidget()
        self.params_table: QtWidgets.QTableWidget = QtWidgets.QTableWidget(0, 4)
        self.params_table.setHorizontalHeaderLabels(["Parameter", "Value", "Unit", "From"])
        self.params_table.horizontalHeader().setStretchLastSection(True)
        self.params_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.params_table.cellClicked.connect(self.edit_parameter)
        self.params_table.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.params_table.customContextMenuRequested.connect(self.show_parameter_help)
        # a parameter's help (right-click its name): dark text on light, in any appearance;
        # it closes on the next click
        self.help_popup: QtWidgets.QLabel = QtWidgets.QLabel(self, QtCore.Qt.WindowType.Popup)
        self.help_popup.setStyleSheet(
            "QLabel { background: #FFFDE7; color: #000000; border: 1px solid #616161; "
            "padding: 6px; font-size: 12pt; }"
        )
        self.log: QtWidgets.QPlainTextEdit = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        # the catalog's tables, read-only: a table picker, Refresh, and the rows
        self.db_table_box: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.db_table_box.addItems(
            [
                row[0]
                for row in self.connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND name NOT LIKE 'sqlite_%' ORDER BY name"
                )
            ]
        )
        self.db_table_box.currentTextChanged.connect(self.show_db_table)
        refresh_button: QtWidgets.QPushButton = QtWidgets.QPushButton("Refresh")
        refresh_button.clicked.connect(self.show_db_table)
        db_controls: QtWidgets.QWidget = QtWidgets.QWidget()
        controls_layout: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout(db_controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.addWidget(QtWidgets.QLabel("Table:"))
        controls_layout.addWidget(self.db_table_box)
        controls_layout.addWidget(refresh_button)
        controls_layout.addStretch(1)
        self.db_table: QtWidgets.QTableWidget = QtWidgets.QTableWidget()
        self.db_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)

        docks: dict[str, Dock] = {
            name: Dock(name, size=size)
            for name, size in (
                ("Datasets", (460, 800)),
                ("Waveforms", (700, 600)),
                ("Summaries", (700, 600)),
                ("IO functions", (540, 380)),
                ("Parameters", (540, 340)),
                ("Log", (1100, 150)),
                ("Database", (1100, 200)),
            )
        }
        docks["Datasets"].addWidget(self.tree)
        # bug fixed 2026-12-11: no scroll area (see above)
        # docks["Waveforms"].addWidget(self.waveform_scroll)
        # runs and traces excluded by hand: drawn faded, or hidden (the PDFs follow)
        self.excluded_button: QtWidgets.QToolButton = QtWidgets.QToolButton()
        self.excluded_button.setText("Show excluded")
        self.excluded_button.setCheckable(True)
        self.excluded_button.setChecked(self.plot_options.show_excluded)
        self.excluded_button.toggled.connect(
            lambda checked: self.set_plot_option("show_excluded" if checked else "hide_excluded")
        )
        docks["Waveforms"].addWidget(self.excluded_button)
        docks["Waveforms"].addWidget(self.waveforms)
        docks["Summaries"].addWidget(self.summary_holder)
        docks["IO functions"].addWidget(self.io_plot)
        docks["Parameters"].addWidget(self.params_table)
        docks["Log"].addWidget(self.log)
        docks["Database"].addWidget(db_controls)
        docks["Database"].addWidget(self.db_table)
        area.addDock(docks["Datasets"], "left")
        # the Database dock across the bottom of everything to the right of the Datasets
        area.addDock(docks["Database"], "right", docks["Datasets"])
        area.addDock(docks["Summaries"], "top", docks["Database"])
        area.addDock(docks["Waveforms"], "above", docks["Summaries"])  # its tab first, left
        area.addDock(docks["IO functions"], "right", docks["Waveforms"])
        area.addDock(docks["Parameters"], "bottom", docks["IO functions"])
        area.addDock(docks["Log"], "bottom", docks["Waveforms"])
        docks["Waveforms"].raiseDock()
        self.docks: dict[str, Dock] = docks
        self.show_db_table()

    def write_log(self, message: str) -> None:
        """Add a line to the Log dock."""
        self.log.appendPlainText(message)

    def show_db_table(self) -> None:
        """Show the rows of the table chosen in the Database dock, read from the catalog
        opened read-only (the rows cannot be edited here). Sorted by clicking a column.
        Hashes (columns ending in _hash) show only their last HASH_CHARS characters."""
        name: str = self.db_table_box.currentText()
        if name == "":
            return
        connection: sqlite3.Connection = sqlite3.connect(
            f"file:{self.db_path}?mode=ro", uri=True
        )  # fmt: skip
        try:
            cursor: sqlite3.Cursor = connection.execute(f'SELECT * FROM "{name:s}"')
            columns: list[str] = [description[0] for description in cursor.description]
            rows: list[tuple] = cursor.fetchall()
        finally:
            connection.close()
        table: QtWidgets.QTableWidget = self.db_table
        table.setSortingEnabled(False)  # while filling, or rows move as they are added
        table.clear()
        table.setColumnCount(len(columns))
        table.setRowCount(len(rows))
        table.setHorizontalHeaderLabels(columns)
        hashes: set[int] = {c for c, column in enumerate(columns) if column.endswith("_hash")}
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                if c in hashes and isinstance(value, str):
                    value = value[-HASH_CHARS:]
                item: QtWidgets.QTableWidgetItem = QtWidgets.QTableWidgetItem()
                # numbers as numbers, so they sort by value
                item.setData(
                    QtCore.Qt.ItemDataRole.DisplayRole,
                    value if isinstance(value, int | float) or value is None else str(value),
                )
                table.setItem(r, c, item)
        table.setSortingEnabled(True)
        table.resizeColumnsToContents()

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
        """Label a subject item, in blue-gray with the tooltip "OK"; an excluded subject is gray
        and italic, with its reason; one with a click run flagged as upside down is marked
        [?Polarity] (red-orange unless excluded), with a tooltip explaining it."""
        excluded: bool = bool(member["exclude"])
        flagged: bool = member["polarity_flag"] == 1
        text: str = subject
        tips: list[str] = []
        if flagged:
            text += "   [?Polarity]"
            tips.append(POLARITY_TIP)
        if excluded:
            text += f"   [excluded: {member['exclude_reason'] or '':s}]"
            tips.insert(0, f"Excluded: {member['exclude_reason'] or '':s} (left out of summaries)")
        if item.data(0, MEMBER_ROLE) in self.stale:
            text += "   [stale]"
            tips.append(STALE_TIP)
        item.setText(0, text)
        item.setToolTip(0, "\n\n".join(tips) if tips else "OK")
        font: QtGui.QFont = item.font(0)
        font.setItalic(excluded)
        item.setFont(0, font)
        dark: bool = self.tree.palette().color(QtGui.QPalette.ColorRole.Base).lightness() < 128
        state: str = "excluded" if excluded else ("polarity" if flagged else "ok")
        item.setForeground(0, QtGui.QBrush(QtGui.QColor(SUBJECT_COLORS[state][int(dark)])))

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

    def show_selection(self, auto_reanalyze: bool = True) -> None:
        """Show the selected subject's parameters, waveforms and IO function.

        The saved analysis of the selected dataset (for the stimulus chosen) is loaded first
        when it is not the current one (load_saved). A stale subject is re-analyzed, unless
        auto_reanalyze is False (after a re-analysis).

        Parameters
        ----------
        auto_reanalyze : bool, optional
            re-analyze the selected subject if it is stale, by default True
        """
        dataset, session_id = self.selected()
        if dataset is None:
            return
        method: str = self.connection.execute(
            "SELECT analysis_method FROM datasets WHERE name = ?", (dataset,)
        ).fetchone()[0]
        self.method_box.setCurrentIndex(self.method_box.findData(method))
        stimulus: str = STIMULI[self.stimulus_box.currentText()]
        if self.analysis is None or (self.analysis["dataset"], self.analysis["stimulus"]) != (
            dataset,
            stimulus,
        ):
            self.load_saved(dataset, stimulus)
            if self.analysis is not None:
                return  # loaded: analysis_done has shown the selection
        if session_id is None:
            return
        self.show_parameters(dataset, session_id)
        if self.analysis is None:  # none saved, none analyzed
            return
        subject: str = Path(
            self.connection.execute(
                "SELECT data_directory FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
        ).name
        series: list[LevelSeries] = [s for s in self.analysis["series"] if s.subject == subject]
        self.show_waveforms(series)
        self.show_io(subject)
        if auto_reanalyze and (dataset, session_id) in self.stale and self.thread is None:
            self.write_log(f"{subject:s}: the saved analysis is out of date.")
            self.reanalyze_subject()

    def show_parameters(self, dataset: str, session_id: int) -> None:
        """Fill the Parameters dock: every parameter with its value and the scope it comes
        from, then the polarity check of each click run.

        The polarity check follows Sample Rate, and the latency reference of each run follows
        Speaker Distance (the value set for the run or the dataset, else the one the run was
        analyzed with, from its data). ABRA's settings are shown for datasets analyzed with
        ABRA. The unit of a setting in points gives its length in ms, and Speaker
        Distance's the acoustic delay."""
        dataset_id: int
        method: str
        dataset_id, method = self.connection.execute(
            "SELECT dataset_id, analysis_method FROM datasets WHERE name = ?", (dataset,)
        ).fetchone()
        params: dict[str, tuple[object, str]] = resolve_params(
            self.connection, session_id, dataset_id
        )
        # bug fixed 2026-12-15: the rows were alphabetical (related parameters apart), showed
        # column names, booleans as 0/1 and no units
        # rows: list[tuple[str, str, str]] = []
        # for name in sorted(self.parameter_names()):
        order: list[str] = [name for name in PARAMETER_LABELS if name not in ("scale", "vscale")]
        order += [name for name in self.parameter_names() if name not in PARAMETER_LABELS]
        order += ["scale", "vscale"]
        # rows: (column or None for a polarity row, run_id or None, name shown, value, unit,
        # from, help)
        rows: list[tuple[str | None, int | None, str, str, str, str, str]] = []
        for name in order:
            if name not in self.parameter_names() or (
                name.startswith("abra_") and method != "abra"
            ):
                continue
            if name == "latency_reference_ms":  # one row per run
                for run in self.connection.execute(
                    "SELECT r.run_id, r.run_name, (SELECT a.latency_reference_ms FROM "
                    "analysis_results a JOIN analyses n USING (analysis_id) WHERE "
                    "a.run_id = r.run_id AND n.dataset_id = ? AND a.latency_reference_ms "
                    "IS NOT NULL LIMIT 1) AS used FROM runs r WHERE r.session_id = ? AND "
                    "r.include = 1 AND r.copy_of IS NULL AND lower(r.folder) NOT LIKE "
                    "'interleaved_plateau_high%' ORDER BY r.run_name",
                    (dataset_id, session_id),
                ):
                    reference: object = run_param(self.connection, run["run_id"], name)
                    from_scope: str = "run"
                    if reference is None and name in params:
                        reference, from_scope = params[name]
                    elif reference is None:
                        reference, from_scope = run["used"], "from the data"
                    rows.append(
                        (
                            name,
                            run["run_id"],
                            f"Latency Reference {run['run_name']:s}",
                            "" if reference is None else f"{round(float(reference), 4)!s}",
                            "ms",
                            from_scope if reference is not None else "from the data (analyze)",
                            PARAMETER_HELP[name],
                        )
                    )
                continue
            value: object = ""
            source: str = "not set"
            if name in params:
                value, source = params[name]
            elif name in READER_DEFAULTS:
                value, source = READER_DEFAULTS[name], PROGRAM_DEFAULT
            if name in BOOLEAN_PARAMS and value != "" and value is not None:
                value = bool(value)
            label, unit = PARAMETER_LABELS.get(name, (name, ""))
            if isinstance(value, int | float) and not isinstance(value, bool):
                if unit == "points":
                    unit = f"points ({float(value) * ABRA_POINT_MS:.2f} ms)"
                elif name == "speaker_distance_cm":
                    delay_ms: float = float(value) / 100.0 / SOUND_SPEED_M_S * 1000.0
                    unit = f"cm ({delay_ms:.3f} ms delay)"
            rows.append(
                (name, None, label, f"{value!s}", unit, source, PARAMETER_HELP.get(name, ""))
            )
            if name == "sample_rate_hz":  # the polarity check of each click run comes next
                for run in self.connection.execute(
                    "SELECT run_name, polarity_flag FROM runs WHERE session_id = ? "
                    "AND stimulus = 'click' ORDER BY run_name",
                    (session_id,),
                ):
                    outcome: str = {None: "Not checked", 0: "OK", 1: "Upside down?"}[
                        run["polarity_flag"]
                    ]
                    rows.append(
                        (
                            None,
                            None,
                            f"Polarity {run['run_name']:s}",
                            outcome,
                            "",
                            "polarity check",
                            POLARITY_TIP.split(": ", 1)[1],
                        )
                    )
        self.params_table.setRowCount(len(rows))
        for row, (name, run_id, *texts, help_text) in enumerate(rows):
            for column, text in enumerate(texts):
                cell: QtWidgets.QTableWidgetItem = QtWidgets.QTableWidgetItem(text)
                self.params_table.setItem(row, column, cell)
            self.params_table.item(row, 0).setData(PARAM_ROLE, name)
            self.params_table.item(row, 0).setData(HELP_ROLE, help_text)
            self.params_table.item(row, 0).setData(RUN_ROLE, run_id)
            if name is not None:
                self.params_table.item(row, 3).setToolTip(SCOPE_TIP)
        self.params_table.resizeColumnsToContents()

    def parameter_names(self) -> list[str]:
        """The analysis parameters (the analysis_params columns)."""
        return [
            row[1]
            for row in self.connection.execute("PRAGMA table_info(analysis_params)")
            if row[1] not in ("param_id", "scope", "scope_id")
        ]

    def show_parameter_help(self, position: QtCore.QPoint) -> None:
        """Show what the right-clicked parameter (or polarity check) does, in a popup at the
        mouse, wrapped at HELP_COLUMNS characters. Only the name column has help."""
        item: QtWidgets.QTableWidgetItem | None = self.params_table.itemAt(position)
        if item is None or item.column() != 0:
            return
        tip: str = item.data(HELP_ROLE) or ""
        if tip:
            self.help_popup.setText(
                textwrap.fill(
                    tip, width=HELP_COLUMNS, break_long_words=False, break_on_hyphens=False
                )
            )
            self.help_popup.adjustSize()
            self.help_popup.move(self.params_table.viewport().mapToGlobal(position))
            self.help_popup.show()

    def edit_parameter(self, row: int, column: int) -> None:
        """Ask for a new value of the clicked parameter value, and the scope to save it at.
        The dialog opens just above the value, so the value stays visible. ABRA's settings
        can be set for the dataset only, and a latency reference for its run or the dataset;
        changing an ABRA setting from its default asks to confirm."""
        dataset, session_id = self.selected()
        name: str | None = self.params_table.item(row, 0).data(PARAM_ROLE)
        if column != 1 or session_id is None or name not in self.parameter_names():
            return  # only the values; the polarity rows are not parameters
        subject_id: int | None = self.connection.execute(
            "SELECT subject_id FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()[0]
        dialog: QtWidgets.QDialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle(f"Set {self.params_table.item(row, 0).text():s}")
        form: QtWidgets.QFormLayout = QtWidgets.QFormLayout(dialog)
        current: str = self.params_table.item(row, 1).text()
        if name in BOOLEAN_PARAMS:
            choice: QtWidgets.QComboBox = QtWidgets.QComboBox()
            choice.addItems(["True", "False", ""])
            choice.setCurrentText(current)
            form.addRow("Value (empty: clear)", choice)
        else:
            value: QtWidgets.QLineEdit = QtWidgets.QLineEdit(current)
            form.addRow("Value (empty: clear)", value)
        scope: QtWidgets.QComboBox = QtWidgets.QComboBox()
        # bug fixed 2026-12-15: every parameter could be set for any scope; ABRA's settings
        # are for a whole dataset, and a latency reference is per run
        # scope.addItems(["session", "subject", "dataset"] if subject_id else ["session", "dataset"])
        if name in DATASET_ONLY_PARAMS:
            scope.addItems(["dataset"])
        elif name == "latency_reference_ms":
            scope.addItems(["run", "dataset"])
        else:
            scope.addItems(
                ["session", "subject", "dataset"] if subject_id else ["session", "dataset"]
            )
        form.addRow("Applies to", scope)
        buttons: QtWidgets.QDialogButtonBox = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        # the dialog's contents (setGeometry places them exactly, not the title bar) end just
        # above the value cell, or start below it when the title bar would leave the screen
        dialog.adjustSize()
        cell: QtCore.QRect = self.params_table.visualItemRect(self.params_table.item(row, 1))
        top: QtCore.QPoint = self.params_table.viewport().mapToGlobal(cell.topLeft())
        screen: QtCore.QRect = self.screen().availableGeometry()
        title_px: int = self.style().pixelMetric(QtWidgets.QStyle.PixelMetric.PM_TitleBarHeight)
        y: int = top.y() - dialog.height()
        if y - title_px < screen.top():
            y = top.y() + cell.height() + title_px
        x: int = max(screen.left(), min(top.x(), screen.right() - dialog.width()))
        dialog.setGeometry(x, y, dialog.width(), dialog.height())
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            text: str = choice.currentText() if name in BOOLEAN_PARAMS else value.text()
            if name.startswith("abra_") and not self.confirm_abra_setting(name, text):
                return
            self.save_parameter(
                name, text, scope.currentText(), self.params_table.item(row, 0).data(RUN_ROLE)
            )

    def confirm_abra_setting(self, name: str, text: str) -> bool:
        """Ask "Are you sure?" before an ABRA setting is changed from ABRA's own value.

        Parameters
        ----------
        name : str
            the ABRA setting (an analysis_params column starting with ``abra_``)
        text : str
            the value as typed; empty (clear: ABRA's value applies) needs no confirmation

        Returns
        -------
        bool
            True to save the value
        """
        default: object = READER_DEFAULTS[name]
        try:
            new: float = 1.0 if text.strip().lower() == "true" else (
                0.0 if text.strip().lower() == "false" else float(text)
            )  # fmt: skip
        except ValueError:
            return True  # save_parameter reports it
        if text.strip() == "" or new == float(default):
            return True
        shown: str = f"{bool(default)!s}" if name in BOOLEAN_PARAMS else f"{default!s}"
        answer: QtWidgets.QMessageBox.StandardButton = QtWidgets.QMessageBox.question(
            self,
            "Are you sure?",
            f"{PARAMETER_LABELS[name][0]:s}: ABRA was trained and tested with {shown:s}. "
            f"Results with {text.strip():s} may not match ABRA's. Change it?",
        )
        return answer == QtWidgets.QMessageBox.StandardButton.Yes

    def save_parameter(self, name: str, text: str, scope: str, run_id: int | None = None) -> None:
        """Save a parameter for the selected subject at a scope (session, subject or dataset),
        then show it and re-analyze the subject if its dataset is the one analyzed.

        Parameters
        ----------
        name : str
            the parameter (an analysis_params column)
        text : str
            the value as typed; empty clears it at the scope
        scope : str
            "session", "subject" or "dataset"; or "run", for one run of the subject
        run_id : int | None, optional
            the run, for scope "run"
        """
        dataset, session_id = self.selected()
        if name in BOOLEAN_PARAMS and text.strip().lower() not in ("true", "false", ""):
            self.write_log(f"{name:s}: '{text:s}' is not True or False; not saved.")
            return
        try:
            value: float | int | None = None
            if name in BOOLEAN_PARAMS and text.strip() != "":
                value = int(text.strip().lower() == "true")
            elif text.strip() != "":
                value = int(float(text)) if name in INTEGER_PARAMS else float(text)
        except ValueError:
            self.write_log(f"{name:s}: '{text:s}' is not a number; not saved.")
            return
        scope_id: int = {
            "run": run_id,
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
            f"{name:s} = {bool(value) if name in BOOLEAN_PARAMS else value!s} saved for the "
            f"{scope:s}"
            if value is not None
            else f"{name:s} cleared for the {scope:s}"
        )
        self.show_parameters(dataset, session_id)
        if self.analysis is not None and self.analysis["dataset"] == dataset:
            if name == "average_repeats":  # averages are made when loading: no re-analysis
                self.load_saved(dataset, self.analysis["stimulus"])
                return
            self.update_stale()  # e.g. a dataset parameter: every member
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
        cache_folder: Path | None = self.analysis.get("cache_folder")  # None: not saved

        def analyze(progress: Callable[[str], None]) -> dict:
            connection: sqlite3.Connection = open_database(db_path)
            try:
                results, series, problems = analyze_dataset(
                    connection, dataset, root_paths, csv_folder, stimulus, progress, [session_id],
                    cache_folder,
                )  # fmt: skip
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
        # bug fixed 2026-12-11: an empty table (object columns) in the concat made every float
        # column object, and pyqtgraph's isfinite failed on the IO plot's curves
        # analysis["results"] = pd.concat([kept, update["results"]], ignore_index=True)
        frames: list[pd.DataFrame] = [f for f in (kept, update["results"]) if len(f) > 0]
        analysis["results"] = pd.concat(frames, ignore_index=True) if frames else kept
        analysis["series"] = [s for s in analysis["series"] if s.subject not in subjects]
        analysis["series"] += update["series"]
        analysis["problems"] = [p for p in analysis["problems"] if p[0] not in subjects]
        analysis["problems"] += update["problems"]
        for subject, run, problem in update["problems"]:
            self.write_log(f"  {subject:s} {run:s}: {problem:s}")
        self.write_log(f"Re-analyzed {', '.join(sorted(subjects)):s}.")
        if len(analysis["results"]) > 0:
            self.show_summary()
        self.update_stale()
        self.show_selection(auto_reanalyze=False)

    def show_waveforms(self, series: list[LevelSeries]) -> None:
        """Draw the subject's series as stacks: a column per click run, or per tone frequency
        (the runs merged in order of frequency; a frequency in two runs is labeled with the
        run time). The columns fit the width of the dock, and are redrawn when its width
        changes.

        With Plot options > Superimpose (the default), the tone runs at one frequency share a
        column, each run in its own color, with its thresholds listed in that color above
        the column.

        Runs and traces excluded by hand are drawn faded, or left out with the Show excluded
        button off; the button counts them."""
        self.shown_series = series
        self.waveforms.clear()
        if self.scale_bar_item is not None:  # shown again when there is a stack
            self.scale_bar_item.hide()
        excluded_runs: int = len({s.run for s in series if s.run_excluded})
        excluded_traces: int = sum(
            int(np.sum(s.excluded_levels))
            for s in series
            if s.excluded_levels is not None and not s.run_excluded
        )
        self.excluded_button.setText(
            f"Show excluded ({excluded_runs:d} runs, {excluded_traces:d} traces)"
        )
        # sets each run's color (an average has its own)
        runs: list[str] = sorted({one.run for one in series} - {AVERAGE_RUN})
        options: StackOptions = self.plot_options
        if not options.show_excluded:
            series = [s for s in series if not s.run_excluded]
        if len(series) == 0:
            # self.waveforms.setMinimumWidth(0)
            return
        start, end = options.window_ms
        columns: list[list[LevelSeries]] = stack_columns(series, options.superimpose)
        every: list[LevelSeries] = [one for column in columns for one in column]
        # the spacing from the runs not excluded: a noisy excluded run would squeeze the others
        scaled: list[LevelSeries] = [s for s in every if not s.run_excluded] or every
        frequencies: list[float | None] = [column[0].frequency_hz for column in columns]
        # one spacing for all columns, so levels line up and the µV scale is the same
        spacing: float = (
            2.0 * options.y_scale_uv
            if options.y_scale_uv is not None
            else STACK_SPACING
            * max(
                float(np.nanmax(np.ptp(s.waves_uv[:, (s.t_ms >= start) & (s.t_ms <= end)], 1)))
                for s in scaled
            )
        )
        # every level shown, so a level is in the same row in every column
        levels: np.ndarray = np.unique(np.concatenate([s.spls for s in every]))
        # room at the right of each plot for the level labels, from the column's width in
        # pixels: the plots clip their contents, so the labels must fit inside them
        column_px: float = max(self.waveforms.width() / len(columns) - 8.0, 1.0)
        font_metrics: QtGui.QFontMetricsF = QtGui.QFontMetricsF(self.waveforms.scene().font())
        label_px: float = 10.0 + max(  # 10: the text item's margins and border
            font_metrics.horizontalAdvance(f"{spl:.0f}") for spl in levels
        )
        share: float = min(label_px / column_px, 0.6)  # of the plot's width
        margin: float = max(2.0, (share * (end - start) + 0.1) / (1.0 - share))
        # bug fixed 2026-12-11: right-hand columns were cut off; the scroll bar is hidden on
        # macOS until scrolled, so the columns now fit the dock instead of scrolling
        # self.waveforms.setMinimumWidth(COLUMN_WIDTH * len(ordered))
        # titles: a smaller font when the columns are crowded, as titles set the columns'
        # minimum widths; every title the same height, so the plots (and rows) line up
        crowded: bool = self.waveforms.width() < 100 * len(columns)
        title_size, line_height = ("7pt", 11) if crowded else ("9pt", 14)
        titles: list[tuple[pg.PlotItem, list[str]]] = []
        first_plot: pg.PlotItem | None = None
        for column in columns:
            plot: pg.PlotItem = self.waveforms.addPlot()
            lines: list[str] = [column[0].run]
            if column[0].frequency_hz is not None:
                lines = [f"{column[0].frequency_hz / 1e3:g} kHz"]
                if len(column) == 1 and frequencies.count(column[0].frequency_hz) > 1:
                    # in two runs: say which
                    lines.append("avg" if column[0].run == AVERAGE_RUN else column[0].run[-4:])
            titles.append((plot, lines))
            # superimposed tones: every column in run colors (one color per run), each run
            # listed by its time in the title, even when it is alone in the column
            by_run: bool = options.superimpose and column[0].frequency_hz is not None
            for one in column:
                marked: str = " / ".join(
                    f"<span style='color:{color}'>{'ML ' if name == 'ML' else '':s}"
                    f"{value:.0f}</span>"
                    for name, value, color in marked_thresholds(one, options)
                )
                if not by_run:
                    draw_stack_pg(
                        plot, one, spacing, levels, options, label_margin_ms=margin,
                        trace_menu=self.trace_menu,
                    )  # fmt: skip
                    lines.append("run excluded" if one.run_excluded else f"{marked:s} dB")
                else:
                    average: bool = one.run == AVERAGE_RUN
                    run_color: str = (
                        AVERAGE_COLOR
                        if average
                        else RUN_COLORS[runs.index(one.run) % len(RUN_COLORS)]
                    )
                    draw_stack_pg(
                        plot, one, spacing, levels, options, run_color, column, margin,
                        self.trace_menu,
                    )  # fmt: skip
                    lines.append(
                        f"<span style='color:{run_color}'>"
                        f"{'avg' if average else one.run[-4:]}</span> "
                        + ("excluded" if one.run_excluded else marked)
                    )
            if first_plot is None:
                first_plot = plot
            else:
                plot.setYLink(first_plot)
        title_height: int = line_height * max(len(lines) for _, lines in titles) + 4
        for plot, lines in titles:
            plot.setTitle("<br>".join(lines), size=title_size)
            plot.titleLabel.setMaximumHeight(title_height)
            plot.layout.setRowFixedHeight(0, title_height)
        # the linked range must hold every level's row, not just the first column's
        first_plot.setYRange(-spacing, len(levels) * spacing, padding=0)
        # the voltage scale, in the first column (every column has the same µV scale); a kept
        # position outside the plot (after a change of time range or Y scale) is not used
        # bug fixed 2026-12-11: the scale bar was in the first plot, which clipped it when it
        # was moved to another column; it is now one item over the whole dock
        # kept: dict = self.scale_bar
        # pos: tuple[float, float] | None = kept["pos"]
        # if pos is None or not (
        #     start <= pos[0] <= end and -spacing <= pos[1] <= len(levels) * spacing
        # ):
        #     pos = (end - 0.3 * (end - start), -0.9 * spacing)
        # first_plot.addItem(
        #     ScaleBar(
        #         kept, pos, kept["length_uv"] or nice_value(spacing / 2.0), 0.06 * (end - start)
        #     ),
        #     ignoreBounds=True,
        # )
        if self.scale_bar_item is None:
            self.scale_bar_item = ScaleBar(self.scale_bar)
            self.waveforms.scene().addItem(self.scale_bar_item)
        self.scale_bar_item.set_view(
            first_plot.getViewBox(),
            spacing / 2.0,
            QtCore.QPointF(end - 0.3 * (end - start), -0.9 * spacing),
        )
        self.scale_bar_item.show()
        if every[0].excluded:
            self.waveforms.nextRow()
            self.waveforms.addLabel(
                f"EXCLUDED: {every[0].exclude_reason or '':s}", color=THRESHOLD_COLOR
            )
        # fit the layout to the dock again: a wider layout drawn before (e.g. many columns
        # side by side) is otherwise kept until the window is resized
        self.waveforms.ci.setGeometry(self.waveforms.range)

    def show_io(self, subject: str) -> None:
        """Plot the subject (group color) over the other included members of its group (gray):
        for clicks the wave 1 P1-N1 amplitude vs level (0 where no P1 was found); for tones
        the fit threshold (solid) and the tracked threshold (dashed, the subject only) vs
        frequency, one line per subject through its frequencies in ascending order (the mean
        of the runs at a frequency recorded more than once), on a log axis labeled in kHz at
        the octaves. A method with its own threshold (ABRA's network: threshold_ml_db) adds
        it as a dotted line (the subject only)."""
        self.io_plot.clear()
        results: pd.DataFrame = self.analysis["results"]
        # excluded runs and traces left out, and runs in an average (the average stands for
        # them)
        results = results[
            ~results["run_excluded"].eq(True)
            & ~results["trace_excluded"].eq(True)
            & ~results["in_average"].eq(True)
        ]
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
        axis: pg.AxisItem = self.io_plot.getAxis("bottom")
        for data, pen in ((others, pg.mkPen(EXCLUDED_COLOR, width=1)), (mine, None)):
            # bug fixed 2026-12-11: tone thresholds were drawn as one line per run, so a
            # subject whose frequencies were split over runs had several lines; now one line
            # per subject, by ascending frequency
            # for _, run in data.groupby(["subject", "run"]):
            for _, run in data.groupby(["subject"] if tones else ["subject", "run"]):
                if tones:  # one threshold per frequency, x = log10(kHz)
                    # by_frequency: pd.DataFrame = (
                    #     run.groupby("frequency_hz")[["threshold_p1n1_db", "threshold_tracked_db"]]
                    #     .first()
                    #     .sort_index()
                    # )
                    # each run's thresholds at a frequency (one per row), then their mean
                    by_frequency: pd.DataFrame = (
                        run.groupby(["frequency_hz", "run"])[
                            ["threshold_p1n1_db", "threshold_tracked_db", "threshold_ml_db"]
                        ]
                        .first()
                        .groupby("frequency_hz")
                        .mean()
                        .sort_index()
                    )
                    x: np.ndarray = np.log10(by_frequency.index.to_numpy() / 1000.0)
                    curves: list[tuple[np.ndarray, QtCore.Qt.PenStyle]] = [
                        (by_frequency["threshold_p1n1_db"].to_numpy(), QtCore.Qt.PenStyle.SolidLine)
                    ]
                    if pen is None:
                        curves.append(
                            (
                                by_frequency["threshold_tracked_db"].to_numpy(),
                                QtCore.Qt.PenStyle.DashLine,
                            )
                        )
                        ml: np.ndarray = by_frequency["threshold_ml_db"].to_numpy(dtype=float)
                        if np.any(np.isfinite(ml)):  # the method's own threshold: dotted
                            curves.append((ml, QtCore.Qt.PenStyle.DotLine))
                else:
                    x = run["spl"].to_numpy()
                    curves = [(run["p1n1_uv"].fillna(0.0).to_numpy(), QtCore.Qt.PenStyle.SolidLine)]
                for y, style in curves:
                    xs: np.ndarray = x
                    if style == QtCore.Qt.PenStyle.DotLine:  # the frequencies it has one at
                        finite: np.ndarray = np.isfinite(y)
                        xs, y = x[finite], y[finite]
                    if pen is None:
                        self.io_plot.plot(
                            xs, y, pen=pg.mkPen(color, width=2.5, style=style), symbol="o",
                            symbolBrush=color if style == QtCore.Qt.PenStyle.SolidLine else None,
                            symbolPen=color, symbolSize=6,
                        )  # fmt: skip
                    else:
                        self.io_plot.plot(x, y, pen=pen)
        if tones:
            khz: np.ndarray = np.sort(results["frequency_hz"].dropna().unique()) / 1000.0
            # bug fixed 2026-12-11: a tick at every frequency tested (5.4, 5.6, 11.4 ... kHz in
            # some datasets) crowded the axis; ticks now at the octaves (1, 2, 4 ... kHz) only
            # axis.setTicks([[(float(np.log10(f)), f"{f:g}") for f in khz], []])
            octaves: list[float] = [
                2.0**k
                for k in range(int(np.floor(np.log2(khz[0]))), int(np.ceil(np.log2(khz[-1]))) + 1)
            ]
            axis.setTicks([[(float(np.log10(f)), f"{f:g}") for f in octaves], []])
            self.io_plot.setLabel("bottom", "Frequency (kHz)")
            has_ml: bool = bool(mine["threshold_ml_db"].notna().any())
            # bug fixed 2026-12-15: the line key in the axis label was cut off; it is in the
            # title now
            # self.io_plot.setLabel("left", "Threshold (dB SPL): fit solid, tracked dashed")
            self.io_plot.setLabel("left", "Threshold (dB SPL)")
            key: str = "fit solid, tracked dashed" + (", ML dotted" if has_ml else "")
        else:
            axis.setTicks(None)
            self.io_plot.setLabel("bottom", "Click level (dB SPL)")
            self.io_plot.setLabel("left", "Wave 1 P1-N1 (µV)")
            key = ""
        method: str = next(iter(mine["method"].dropna()), "")
        shown: str = f" · {METHODS.get(method, method):s}" if method else ""
        self.io_plot.setTitle(
            f"{subject:s} ({group:s}){shown:s}" + (f"<br><small>{key:s}</small>" if key else "")
        )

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
        self.method_box.setEnabled(not busy)

    def set_method(self, index: int) -> None:
        """Set the analysis method of the selected dataset (the Analysis method list), and
        show that method's saved analysis; the other methods' saved analyses are kept.
        ABRA is refused, with the reason, when its packages or model files are missing.

        Parameters
        ----------
        index : int
            the chosen entry of the list
        """
        dataset, _ = self.selected()
        method: str = self.method_box.itemData(index)
        if dataset is None:
            self.write_log("Select a dataset (or one of its subjects) to set its method.")
            self.method_box.setCurrentIndex(0)
            return
        current: str = self.connection.execute(
            "SELECT analysis_method FROM datasets WHERE name = ?", (dataset,)
        ).fetchone()[0]
        if method == current:
            return
        if method == "abra":
            missing: list[str] = [
                name for name in ("torch", "keras") if importlib.util.find_spec(name) is None
            ]
            folder: Path = abra_models_folder()
            if missing or not all(Path(folder, f).is_file() for f in ABRA_MODEL_FILES):
                reason: str = (
                    f"{' and '.join(missing):s} not installed: run uv sync --group abra"
                    if missing
                    else f"ABRA's model files are not in {folder!s}; set abra_models in "
                    "config/data_roots.toml"
                )
                QtWidgets.QMessageBox.warning(self, "ABRA is not available", reason)
                self.method_box.setCurrentIndex(self.method_box.findData(current))
                return
        self.connection.execute(
            "UPDATE datasets SET analysis_method = ? WHERE name = ?", (method, dataset)
        )
        self.connection.commit()
        self.write_log(
            f"{dataset:s}: analysis method {METHODS[method]:s} (the saved analyses of the other "
            "methods are kept). Analyze makes this method's analysis."
        )
        stimulus: str = STIMULI[self.stimulus_box.currentText()]
        self.load_saved(dataset, stimulus)
        if self.analysis is None:  # nothing saved with this method yet
            self.show_waveforms([])
            self.io_plot.clear()
            _, session_id = self.selected()
            if session_id is not None:
                self.show_parameters(dataset, session_id)

    def start_scan(self) -> None:
        """Scan every data root for new runs, then add subjects and dataset members."""
        db_path: Path = self.db_path
        root_paths: dict[str, Path] = self.root_paths
        folder_roots: set[str] = self.folder_roots

        def scan(progress: Callable[[str], None]) -> str:
            connection: sqlite3.Connection = open_database(db_path)
            try:
                added: list[str] = []
                for name, mount in root_paths.items():
                    progress(f"Scanning {name:s} ({mount!s}) ...")
                    # a folder root holds its datasets at the mount point, not in abr_data
                    subdir: str = "" if name in folder_roots else SCAN_SUBDIR
                    try:
                        summary: dict = scan_root(connection, name, mount, subdir)
                    except FileNotFoundError as err:
                        added.append(str(err))
                        continue
                    added.append(f"{name:s}: {summary['sessions']:d} sessions, "
                                 f"{summary['runs']:d} runs added")  # fmt: skip
                resolve_copies(connection, root_paths)
                import_subjects(connection, root_paths)
                # the ABR_Datasets.py datasets are in abr_data; with only folder roots they
                # would all be created empty
                if len(set(root_paths) - folder_roots) > 0:
                    import_datasets(connection, load_definitions())
                import_folder_datasets(connection, folder_roots)
            finally:
                connection.close()
            return "; ".join(added)

        self.write_log("Scan started.")
        self.run_task(scan, self.scan_done)

    def scan_done(self, message: str) -> None:
        """Report the scan and refresh the tree."""
        self.write_log(f"Scan done: {message:s}")
        self.populate_tree()

    def results_folders(self, dataset: str) -> tuple[Path, Path]:
        """Where a dataset's waveform CSVs and saved waveforms (the cache) go.

        Parameters
        ----------
        dataset : str
            the dataset name

        Returns
        -------
        tuple[Path, Path]
            <results_root>/<dataset>/waveforms and <results_root>/<dataset>/cache; under a
            temporary folder when no results_root is set
        """
        try:
            folder: Path = Path(self.results_root or load_results_root(), dataset)
        except KeyError as err:
            folder = Path(tempfile.gettempdir(), "abrplotting_results", dataset)
            self.write_log(f"{err!s}; results go to {folder!s}")
        return Path(folder, "waveforms"), Path(folder, "cache")

    def load_saved(self, dataset: str, stimulus: str) -> None:
        """Load the saved analysis of a dataset for a stimulus (catalog and cache) as the
        current one, and show it (analysis_done); with none saved, there is no current
        analysis until Analyze.

        Parameters
        ----------
        dataset : str
            the dataset name
        stimulus : str
            "click" or "tone"
        """
        csv_folder, cache_folder = self.results_folders(dataset)
        results, series, problems = load_analysis(self.connection, dataset, stimulus, cache_folder)
        if len(series) == 0 and len(problems) == 0:
            self.analysis = None
            self.stale = set()
            self.refresh_marks()
            return
        self.analysis_done(
            {"dataset": dataset, "stimulus": stimulus, "results": results, "series": series,
             "problems": problems, "csv_folder": csv_folder, "cache_folder": cache_folder,
             "loaded": True}
        )  # fmt: skip

    def update_stale(self) -> None:
        """Find the members of the current analysis whose saved analysis is out of date
        (dataset_analysis.stale_sessions), and relabel the tree (with the polarity flags)."""
        self.stale = set()
        if self.analysis is not None and self.analysis.get("cache_folder") is not None:
            dataset: str = self.analysis["dataset"]
            self.stale = {
                (dataset, session_id)
                for session_id in stale_sessions(
                    self.connection, dataset, self.analysis["stimulus"],
                    self.analysis["cache_folder"],
                )
            }  # fmt: skip
            if self.stale:
                self.write_log(
                    f"{len(self.stale):d} subjects of {dataset:s} are stale (marked); selecting "
                    "one re-analyzes it."
                )
        self.refresh_marks()

    def start_analysis(self) -> None:
        """Analyze the selected dataset for the chosen stimulus."""
        dataset, _ = self.selected()
        if dataset is None:
            self.write_log("Select a dataset (or one of its subjects) first.")
            return
        stimulus: str = STIMULI[self.stimulus_box.currentText()]
        db_path: Path = self.db_path
        root_paths: dict[str, Path] = self.root_paths
        csv_folder, cache_folder = self.results_folders(dataset)

        def analyze(progress: Callable[[str], None]) -> dict:
            connection: sqlite3.Connection = open_database(db_path)
            try:
                results, series, problems = analyze_dataset(
                    connection, dataset, root_paths, csv_folder, stimulus, progress,
                    cache_folder=cache_folder,
                )  # fmt: skip
            finally:
                connection.close()
            return {"dataset": dataset, "stimulus": stimulus, "results": results,
                    "series": series, "problems": problems,
                    "csv_folder": csv_folder, "cache_folder": cache_folder}  # fmt: skip

        n_members: int = self.connection.execute(
            "SELECT COUNT(*) FROM dataset_members m JOIN datasets d USING (dataset_id) "
            "WHERE d.name = ?",
            (dataset,),
        ).fetchone()[0]
        self.write_log(
            f"Analyzing all {n_members:d} subjects of {dataset:s} ({stimulus:s}s); the selection "
            "only chooses the dataset (Re-analyze subject does one) ..."
        )
        self.run_task(analyze, self.analysis_done)

    def analysis_done(self, analysis: dict) -> None:
        """Keep the analysis, report problems, and show the summary and selection."""
        self.analysis = analysis
        for subject, run, problem in analysis["problems"]:
            self.write_log(f"  {subject:s} {run:s}: {problem:s}")
        n_subjects: int = analysis["results"]["subject"].nunique()
        no_runs_text: str = f"no {analysis['stimulus']:s} runs"
        no_runs: int = sum(1 for p in analysis["problems"] if p[2] == no_runs_text)
        others: int = len(analysis["problems"]) - no_runs
        self.write_log(
            ("Loaded the saved analysis of " if analysis.get("loaded") else "Analyzed ")
            + f"{analysis['dataset']:s} ({analysis['stimulus']:s}s, ABR4 and pyabr3): "
            f"{n_subjects:d} subjects with results; {no_runs:d} with {no_runs_text:s}; "
            f"{others:d} other problems."
        )
        if len(analysis["results"]) > 0:
            self.show_summary()
        self.update_stale()  # and the polarity flags the analysis has set
        self.show_selection()

    # ---- editing and export ----

    def toggle_exclusion(self) -> None:
        """Exclude the selected subject from its dataset (asking for a reason), or include it.

        The dialog also lists the subject's runs, each with a checkbox: a checked run is
        excluded, in every dataset (apply_exclusions). The reason is for what is newly
        excluded; it starts as the last reason given, to edit as needed."""
        dataset, session_id = self.selected()
        if session_id is None:
            self.write_log("Select a subject first.")
            return
        member: sqlite3.Row = self.connection.execute(
            "SELECT m.dataset_id, m.exclude, m.exclude_reason FROM dataset_members m "
            "JOIN datasets d USING (dataset_id) WHERE d.name = ? AND m.session_id = ?",
            (dataset, session_id),
        ).fetchone()
        runs: list[sqlite3.Row] = self.connection.execute(
            "SELECT run_id, run_name, stimulus, folder FROM runs WHERE session_id = ? "
            "AND copy_of IS NULL ORDER BY run_name",
            (session_id,),
        ).fetchall()
        excluded_runs: dict[int, str] = {
            row["run_id"]: row["reason"]
            for row in active_exclusions(self.connection, session_id)
            if row["level_db"] is None
        }
        dialog: QtWidgets.QDialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Exclude / Include")
        layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout(dialog)
        subject_box: QtWidgets.QCheckBox = QtWidgets.QCheckBox(
            f"Exclude the subject from {dataset:s}"
            + (f"  [excluded: {member['exclude_reason'] or '':s}]" if member["exclude"] else "")
        )
        subject_box.setChecked(bool(member["exclude"]))
        layout.addWidget(subject_box)
        layout.addWidget(QtWidgets.QLabel("Exclude runs (in every dataset):"))
        run_list: QtWidgets.QListWidget = QtWidgets.QListWidget()
        for run in runs:
            text: str = f"{run['run_name']:s}  ({run['stimulus']:s}, {run['folder'] or '.':s})"
            if run["run_id"] in excluded_runs:
                text += f"  [excluded: {excluded_runs[run['run_id']]:s}]"
            item: QtWidgets.QListWidgetItem = QtWidgets.QListWidgetItem(text)
            item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                QtCore.Qt.CheckState.Checked
                if run["run_id"] in excluded_runs
                else QtCore.Qt.CheckState.Unchecked
            )
            run_list.addItem(item)
        layout.addWidget(run_list)
        layout.addWidget(QtWidgets.QLabel("Reason (for what is newly excluded):"))
        reason_edit: QtWidgets.QLineEdit = QtWidgets.QLineEdit(self.last_reason)
        layout.addWidget(reason_edit)
        buttons: QtWidgets.QDialogButtonBox = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        run_states: dict[int, bool] = {
            run["run_id"]: run_list.item(i).checkState() == QtCore.Qt.CheckState.Checked
            for i, run in enumerate(runs)
        }
        self.apply_exclusions(
            member["dataset_id"], session_id, subject_box.isChecked(), run_states,
            reason_edit.text(),
        )  # fmt: skip

    def trace_menu(
        self, traces: list[tuple[LevelSeries, float]], screen_pos: QtCore.QPointF
    ) -> None:
        """Offer to exclude, or include, each trace under the pointer (a right-click on a
        trace in the Waveforms dock). An average's traces are not offered: it is made from
        the runs' traces.

        Parameters
        ----------
        traces : list[tuple[LevelSeries, float]]
            (series, level in dB SPL) of each trace under the pointer
        screen_pos : QtCore.QPointF
            where the menu opens
        """
        menu: QtWidgets.QMenu = QtWidgets.QMenu(self)
        for series, spl in traces:
            if series.run == AVERAGE_RUN:
                continue
            excluded: bool = series.excluded_levels is not None and bool(
                series.excluded_levels[np.flatnonzero(series.spls == spl)[0]]
            )
            where: str = (
                series.run
                + ("" if series.frequency_hz is None else f", {series.frequency_hz / 1e3:g} kHz")
                + f", {spl:.0f} dB"
            )
            action: QtGui.QAction = menu.addAction(
                f"Include {where:s}" if excluded else f"Exclude {where:s}..."
            )
            action.triggered.connect(
                lambda _checked, s=series, level=spl, e=excluded: self.exclude_trace(
                    s, level, not e
                )
            )
        if not menu.isEmpty():
            menu.exec(screen_pos.toPoint())

    def exclude_trace(self, series: LevelSeries, spl: float, exclude: bool) -> None:
        """Exclude one trace (asking for the reason, which starts as the last one given) or
        include it again, in the catalog; then re-analyze the subject.

        Parameters
        ----------
        series : LevelSeries
            the series the trace belongs to
        spl : float
            the trace's level, dB SPL
        exclude : bool
            True to exclude, False to include
        """
        reason: str = ""
        if exclude:
            reason, ok = QtWidgets.QInputDialog.getText(
                self, "Exclude trace", "Reason for excluding:", text=self.last_reason
            )
            reason = reason.strip()
            if not ok or reason == "":
                return
            self.last_reason = reason
        set_exclusion(self.connection, series.run_id, series.frequency_hz, spl, exclude, reason)
        where: str = series.run + (
            "" if series.frequency_hz is None else f" {series.frequency_hz / 1e3:g} kHz"
        )
        self.write_log(
            f"{series.subject:s} {where:s} {spl:.0f} dB: "
            + (f"excluded ({reason:s})" if exclude else "included")
        )
        self.reanalyze_subject()

    def apply_exclusions(
        self,
        dataset_id: int,
        session_id: int,
        exclude_subject: bool,
        run_states: dict[int, bool],
        reason: str,
    ) -> None:
        """Save what changed in the Exclude / Include dialog, and update the views.

        The last analysis follows without re-analyzing: its results and series of each
        changed run are marked run_excluded (or not), with the reason.

        Parameters
        ----------
        dataset_id : int
            the dataset the subject is excluded from
        session_id : int
            the subject's session
        exclude_subject : bool
            True to exclude the subject from the dataset, False to include it
        run_states : dict[int, bool]
            run_id -> True to exclude the run (in every dataset), False to include it
        reason : str
            the reason for what is newly excluded; required if anything is
        """
        reason = reason.strip()
        member: sqlite3.Row = self.connection.execute(
            "SELECT m.exclude, s.data_directory FROM dataset_members m "
            "JOIN sessions s USING (session_id) WHERE m.dataset_id = ? AND m.session_id = ?",
            (dataset_id, session_id),
        ).fetchone()
        excluded_runs: set[int] = {
            row["run_id"]
            for row in active_exclusions(self.connection, session_id)
            if row["level_db"] is None
        }
        changed: dict[int, bool] = {
            run_id: state
            for run_id, state in run_states.items()
            if state != (run_id in excluded_runs)
        }
        newly: bool = (exclude_subject and not member["exclude"]) or any(changed.values())
        if newly and reason == "":
            self.write_log("Exclude: give a reason.")
            return
        if newly:
            self.last_reason = reason
        if exclude_subject != bool(member["exclude"]):
            self.set_exclusion(dataset_id, session_id, reason if exclude_subject else None)
        subject: str = Path(member["data_directory"]).name
        for run_id, state in changed.items():
            set_exclusion(self.connection, run_id, None, None, state, reason)
            run_name: str = self.connection.execute(
                "SELECT run_name FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()[0]
            run_reason: str | None = reason if state else None
            self.write_log(
                f"{subject:s} run {run_name:s}: "
                + (f"excluded ({reason:s})" if state else "included")
            )
            if self.analysis is not None:
                results: pd.DataFrame = self.analysis["results"]
                rows: pd.Series = (results["subject"] == subject) & (results["run"] == run_name)
                results.loc[rows, "run_excluded"] = state
                results.loc[rows, "run_exclude_reason"] = run_reason
                for one in self.analysis["series"]:
                    if one.subject == subject and one.run == run_name:
                        one.run_excluded, one.run_exclude_reason = state, run_reason
        if changed and self.analysis is not None and len(self.analysis["results"]) > 0:
            self.show_summary()
            self.show_selection()
            # averaging the subject's runs: the averages change too
            if resolve_params(self.connection, session_id, dataset_id).get(
                "average_repeats", (0, "")
            )[0]:
                self.reanalyze_subject()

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
        # the waveform PDFs show or leave out excluded runs as the Waveforms dock does (the
        # results CSV keeps them, marked)
        series: list[LevelSeries] = self.analysis["series"]
        if stimulus == "tone":
            write_tone_grids(series, Path(out, "tone_grids.pdf"), self.plot_options)
        else:
            write_click_stacks(series, Path(out, "click_stacks.pdf"), self.plot_options)
        self.write_log(f"Exported to {out!s}")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Close the database connection with the window."""
        self.connection.close()
        super().closeEvent(event)


def draw_stack_pg(
    plot: pg.PlotItem,
    series: LevelSeries,
    spacing: float,
    levels: np.ndarray,
    options: StackOptions,
    run_color: str | None = None,
    column: list[LevelSeries] | None = None,
    label_margin_ms: float = 2.0,
    trace_menu: Callable[[list[tuple[LevelSeries, float]], QtCore.QPointF], None] | None = None,
) -> None:
    """Draw one series stacked by level into a pyqtgraph plot, as click_analysis.draw_stack
    does for the PDFs: the trace at the fit threshold red, at the tracked threshold magenta
    (red trace and magenta label when both are at one level), traces below the fit threshold
    gray, P1/N1 marked wherever they were found. With options.show_min_latency, a vertical
    dashed line marks the series' Minimum Latency.

    Superimposed runs (run_color given) and the threshold marking options are drawn as
    click_analysis.stack_traces describes. The time axis has a tick every 1 ms, labeled
    every 5 ms.

    Parameters
    ----------
    plot : pg.PlotItem
        the plot to draw into
    series : LevelSeries
        from analyze_dataset
    spacing : float
        the spacing between traces, µV
    levels : np.ndarray
        the sorted levels (dB SPL) of all columns; a trace's row is its level's place here
    options : StackOptions
        threshold marking and time window
    run_color : str | None, optional
        the run's color when runs are superimposed, by default None (a single run)
    column : list[LevelSeries] | None, optional
        the runs superimposed in the column, this one among them; at each level the labels
        of the runs that have it are stacked, in this order. By default None (alone)
    label_margin_ms : float, optional
        the room for the level labels after the end of the time window, ms, by default 2.0
    trace_menu : Callable[[list[tuple[LevelSeries, float]], QtCore.QPointF], None] | None
        opened on a right-click on a trace (TraceCurve), by default None (no menu). Traces
        excluded by hand are drawn faded (alpha 0.5), with their labels.
    """
    for trace in stack_traces(series, spacing, levels, options, run_color, column):
        # thick (3) for threshold traces of superimposed runs, 2 for single-run thresholds
        pen_width: int = 3 if trace["width"] > 2.0 else (2 if trace["width"] > 1.0 else 1)
        color: QtGui.QColor = pg.mkColor(trace["color"])
        label_color: QtGui.QColor = pg.mkColor(trace["label_color"])
        if trace["excluded"]:  # excluded by hand: faded
            color.setAlphaF(0.5)
            label_color.setAlphaF(0.5)
        plot.addItem(
            TraceCurve(
                series, trace["spl"], trace_menu, x=trace["t"], y=trace["y"],
                pen=pg.mkPen(color, width=pen_width),
            )
        )  # fmt: skip
        label: pg.TextItem = pg.TextItem(
            f"{trace['spl']:.0f}",
            color=label_color,
            anchor=(0, 0.5),
            border=None if trace["box"] is None else pg.mkPen(trace["box"], width=1),
        )
        label.setPos(options.window_ms[1] + 0.1, trace["label_y"])
        plot.addItem(label)
        for kind, t_peak, y_peak in trace["peaks"]:
            plot.plot(
                [t_peak],
                [y_peak],
                pen=None,
                symbol="t1" if kind in ("p1", "peak") else "t",
                symbolSize=7 if kind in ("p1", "n1") else 5,  # P1/N1 larger than waves II-V
                symbolBrush=trace["color"],
                symbolPen=trace["color"],
            )
    if options.show_min_latency and np.isfinite(series.min_latency_ms):
        plot.addItem(
            pg.InfiniteLine(
                pos=series.min_latency_ms,
                angle=90,
                pen=pg.mkPen(MIN_LATENCY_COLOR, width=1, style=QtCore.Qt.PenStyle.DashLine),
            ),
            ignoreBounds=True,
        )
    plot.hideAxis("left")
    plot.setLabel("bottom", "Time (ms)")
    ticks, tick_labels = time_ticks(options.window_ms)
    plot.getAxis("bottom").setTicks(
        [
            [(tick, text) for tick, text in zip(ticks, tick_labels) if text != ""],
            [(tick, "") for tick, text in zip(ticks, tick_labels) if text == ""],
        ]
    )
    # the label of the first tick (0 ms) sits on the axis edge: show it anyway
    plot.getAxis("bottom").setStyle(hideOverlappingLabels=False)
    # bug fixed 2026-12-11: turning off the ViewBox's clipping crashed Qt's scene painting
    # (segfault in QGraphicsView.paintEvent); the labels now fit inside the plot instead
    # # level labels in narrow columns may run past the plot's right edge: do not clip them
    # plot.vb.setFlag(plot.vb.GraphicsItemFlag.ItemClipsChildrenToShape, False)
    # plot.setXRange(options.window_ms[0], options.window_ms[1] + 2.0, padding=0)
    plot.setXRange(options.window_ms[0], options.window_ms[1] + label_margin_ms, padding=0)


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
