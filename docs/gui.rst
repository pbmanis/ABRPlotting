The main window
===============

The window is made of docks: panels that can be moved, stacked as tabs, or floated by
dragging their title bars. :doc:`workflow` shows how they are used together.

Toolbar
-------

**Scan**
    Find new sessions and runs on every data root and add them to the catalog, with their
    subjects and dataset memberships.
**Clicks / Tones**
    The stimulus shown and analyzed. Changing it loads that stimulus's saved analysis.
**Analysis method**
    How the selected dataset is analyzed: *P1/N1 tracker* or *ABRA (machine learning)* (see
    :ref:`analysis-methods`). It applies to the whole dataset. Each method's saved analysis is
    kept, so changing it shows that method's results, or nothing until **Analyze**. ABRA is
    refused, with the reason, when its packages or model files are not installed.
**Analyze**
    Analyze every subject of the dataset that holds the selection with its method, and save
    the analysis.
**Re-analyze subject**
    Analyze only the selected subject (for example after changing a parameter).
**Exclude/Include**
    Exclude the selected subject from its dataset, and exclude any of its runs, with a
    reason. Unticking includes them again.
**Plot options**
    How the waveforms are drawn, in the window and in exported PDFs:

    * *Runs at one frequency*: superimposed (one column per frequency, a color per run) or
      side by side (a column per run and frequency);
    * *Threshold marking*: both thresholds, the fit only, or the tracked only;
    * *Time range*: -1 to 10 ms (the default), -1 to 12 ms, or a custom range, in ms from
      the stimulus onset; starting at -1 ms shows the 1 ms of baseline before the stimulus;
    * *Y scale*: the half-height of each level's row, ±1 to ±10 µV (±2 µV by default, so the
      traces are 4 µV apart), or *Auto* (scaled from the largest response);
    * *Markers › Minimum latency line*: a vertical dashed line at the subject's Minimum
      Latency, where P1 is first looked for. It is off when the program starts; choose it
      again to remove the line.
**Export**
    Write the results, problems, summary and waveform PDFs to ``<results_root>/<dataset>``
    (see :ref:`export`).

Long tasks (Scan, Analyze, Re-analyze) run in the background; the toolbar is disabled until
they finish, and their progress is written to the Log.

Datasets
--------

The tree of datasets, groups and subjects. A subject's marks (also explained in its
tooltip):

``[excluded: reason]``, gray and italic
    excluded from the dataset's summaries.
``[?Polarity]``, red-orange
    a click run looks upside down (the first large deflection is negative).
``[stale]``
    the saved analysis is out of date; selecting the subject re-analyzes it.

Selecting a dataset or subject loads the dataset's saved analysis if it is not already
shown.

Waveforms
---------

The selected subject's responses, stacked by level with the lowest at the bottom; the
level is written at the right of each trace. A level is in the same row in every column.

* **Clicks**: a column per run.
* **Tones**: a column per frequency, lowest at the left. Superimposed runs are drawn in their
  own colors, the same in every column. Each run is listed above the column by its time
  (``_000``, ``_001``, …), with its fit and tracked thresholds.
* **Thresholds**: threshold traces are thick, with boxed labels: red for the fit threshold,
  magenta for the tracked one. With a single run (side by side), the fit threshold trace is
  red, the tracked one magenta, traces above threshold black and those below gray.
* **Peaks**: P1 (▲) and N1 (▼) are marked where found. With ABRA, waves II-V and their
  troughs are marked too, with smaller triangles, and all of ABRA's marks are shown only at
  the levels it counts as responses.
* **ML threshold**: with ABRA, its own threshold is listed in the column title after the
  fit (red) and tracked (magenta) thresholds, as *ML* in dark gold.
* **Averages** of repeated runs (``average_repeats``) are black and listed as **avg**.
* **Time axis**: ms from the stimulus onset (each run's latency reference; see
  :ref:`time-reference`), a tick every 1 ms, labeled every 5 ms. The trace starts about
  1 ms before 0.
* **Scale bar**: a voltage scale bar you can drag anywhere in the dock; it stays visible
  over any column. Right-click it to choose:

  * *Scale bar*: drag its top handle to change its length, in steps of 0.2 µV up to 1 µV,
    0.5 µV up to 5 µV, 1 µV up to 10 µV and 2 µV above;
  * *Ruler*: any length, with ticks every 0.05 µV (up to 1 µV long), 0.1 µV (up to 4 µV) or
    0.2 µV (longer), labeled like a ruler; its whole length is shown at the top, to the
    nearest 0.02 µV.

  Its kind, length and place are kept until the program is closed. Exported PDFs have a
  fixed 1 µV bar.
* **Right-click a trace** to exclude it, or include it again. Where traces overlap, the menu
  lists every trace under the pointer. A right-click elsewhere in a plot opens the plot's
  own menu (zoom, export).
* **Show excluded** (above the plots) counts the subject's excluded runs and traces, and
  draws them faded (on, the default) or hides them (off).

The columns always fit the dock; they are redrawn when the window is resized.

Summaries
---------

The dataset's group summary for the current stimulus: click IO functions and thresholds,
or tone thresholds against frequency. Excluded subjects, runs and traces are left out, and
so are runs that an average stands for. The title names the analysis method shown. With
ABRA, its own (ML) threshold is added: half-filled points with a gold median for clicks, a
dotted group mean for tones. The legends show each threshold's symbol: filled for the fit,
open for the tracked, and half-filled for ML.

IO functions
------------

The selected subject in its group's color, over the other included subjects of its group in
gray:

* clicks: wave 1 P1-N1 amplitude against level;
* tones: the fit threshold (solid) and the tracked threshold (dashed) against frequency, one
  line of each per subject joining its frequencies in ascending order, whichever runs they
  were recorded in; with ABRA, its own (ML) threshold is a third, dotted line. The title
  names the analysis method and gives the key. Where a frequency was recorded in more than one run, the point is the
  mean of those runs. The frequency axis is labeled at the octaves (2, 4, 8, … kHz); points
  at other frequencies are drawn where they belong, without labels of their own.

Parameters
----------

Every analysis parameter for the selected subject: its name, value, unit, and where the
value comes from (``run``, ``session``, ``subject``, ``dataset``, ``default (program)``,
``from the data``, or ``not set``). Related settings are grouped:

#. Average Repeats, Sample Rate, the polarity check of each click run, Invert, LPF, HPF;
#. Speaker Distance, with the acoustic delay it gives (for example *cm (0.145 ms delay)* for
   5 cm), and the Latency Reference of each run;
#. the thresholds: Click, Tone, and Click (Visual);
#. Minimum Latency and the P1 picker settings;
#. Trace Duration and Fit Index; Scale and V Scale last.

For a dataset analyzed with ABRA, ABRA's settings are listed too; a setting in *points* (of
ABRA's 244-point, 10 ms trace) shows its length in ms.

* **Right-click a name** for an explanation, in a box wrapped at 40 characters. It closes on
  the next click. Values have no help.
* **Click a value** to change it. The dialog opens just above the value, so the value stays
  visible. Choose where the new value applies:

  * most settings: the **session**, the **subject**, or the whole **dataset**;
  * a **Latency Reference**: its **run**, or the whole **dataset**;
  * **ABRA's settings**: the **dataset** only, since every subject of a dataset is analyzed
    the same way. Changing one from ABRA's own value asks *Are you sure?* first.

  True/False settings (Average Repeats, Invert, ABRA Filter) offer True or False. An empty
  value clears the setting at that scope.
* After a change, the subject is re-analyzed and other affected subjects are marked
  ``[stale]``. Changing Average Repeats only reloads the saved analysis, and Speaker
  Distance changes nothing (it is shown for reference).

See :ref:`parameters`.

Database
--------

The catalog's tables, read only, along the bottom of the window to the right of Datasets:
choose a table, and **Refresh** to read it again. Click a column header to sort. Hash columns
(``params_hash``, ``exclusions_hash``) show only their last 10 characters.

Log
---

Progress messages, problems found while reading or analyzing, and a record of every
exclusion and parameter change made in the session.
