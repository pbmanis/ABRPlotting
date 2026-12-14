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
**Analyze**
    Analyze every subject of the dataset that holds the selection, and save the analysis.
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
    * *Time range*: 0-10 ms, 0-12 ms, or a custom range.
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
* **Peaks**: P1 (▲) and N1 (▼) are marked where found.
* **Averages** of repeated runs (``average_repeats``) are black and listed as **avg**.
* **Time axis**: a tick every 1 ms, labeled every 5 ms.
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
so are runs that an average stands for.

IO functions
------------

The selected subject in its group's color, over the other included subjects of its group in
gray:

* clicks: wave 1 P1-N1 amplitude against level;
* tones: the fit threshold (solid) and the tracked threshold (dashed) against frequency.

Parameters
----------

Every analysis parameter for the selected subject, its value, and where the value comes
from: ``session``, ``subject``, ``dataset``, ``default (program)``, or ``not set``. Below them,
the polarity check of each click run.

* Hover over (or right-click) a name for an explanation.
* Double-click a value to change it, choosing the scope it applies to. An empty value clears
  it at that scope.
* After a change, the subject is re-analyzed and other affected subjects are marked
  ``[stale]``. Changing ``average_repeats`` only reloads the saved analysis.

See :ref:`parameters`.

Log
---

Progress messages, problems found while reading or analyzing, and a record of every
exclusion and parameter change made in the session.
