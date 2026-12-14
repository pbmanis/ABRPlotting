Typical workflow
================

This page walks through a typical session in the GUI:

* bringing in new data;
* analyzing a dataset and reviewing each subject;
* rejecting runs or single traces that are not usable;
* adjusting the analysis parameters;
* reading the group summaries and exporting the results.

The examples use the Reggie_NIHL dataset. :doc:`gui` describes each part of the window in
more detail.

Before you start, mount the data volume, check that ``config/data_roots.toml`` has an entry
for your computer (see :doc:`installation`), and start the GUI with ``uv run abrplotting``.


1. Bring in new recordings
--------------------------

If recordings have been added since the catalog was last updated, press **Scan** in the
toolbar. Scan:

* looks through the ``abr_data`` folder of every data root for sessions and runs that are not
  in the catalog yet, and adds them;
* works out which copies of a run are duplicates;
* creates subjects from the subject folder names;
* adds new sessions to their datasets.

Progress and a summary appear in the **Log** dock, and the **Datasets** tree is refreshed.
Existing entries, and any edits you have made, are kept. Skip this step if no new data have
been recorded.


2. Choose a dataset and a stimulus
----------------------------------

In the **Datasets** dock, the tree lists each dataset, its groups, and the subjects in each
group. Choose **Clicks** or **Tones** in the toolbar, then click a dataset or one of its
subjects.

* **If the dataset has been analyzed before**, its saved analysis loads straight away (the
  Log says *Loaded the saved analysis of …*). Summaries, waveforms and IO functions are shown
  without re-reading any data.
* **If it has not**, press **Analyze**. Every subject of the dataset is analyzed in the
  background; the Log shows each subject as it goes, then lists the problems found (for
  example *no tone runs*, or a pyabr3 run that stopped early) and a count of subjects with
  results. The analysis is saved, so next time it loads instead.

Analyze always works on the whole dataset that holds the selection. To re-analyze a single
subject, select it and press **Re-analyze subject**.

Subjects in the tree are marked:

``[excluded: reason]`` (gray, italic)
    left out of the summaries, still listed and still analyzed.
``[?Polarity]`` (red-orange)
    in a click run the first large deflection is negative: the recording leads may have been
    reversed (see :ref:`reversed polarity <polarity>`).
``[stale]``
    the saved analysis is out of date because a parameter or a trace exclusion changed
    after it was made. Selecting the subject re-analyzes it.

Hover over a subject for an explanation of its marks.


3. Review a subject
-------------------

Click a subject. Four docks fill in:

**Waveforms**
    The responses stacked by level, lowest at the bottom, with the level (dB SPL) at the
    right of each trace.

    * Clicks: one column per run.
    * Tones: one column per frequency. With **Plot options › Superimpose** (the default), the
      runs at one frequency share the column, each run in its own color. The color is the
      same in every column, and the column title lists each run (by its time, e.g.
      ``_001``) with its thresholds.

    P1 (▲) and N1 (▼) are marked where they were found. The threshold traces are drawn
    thick, with their level labels boxed: a **red** box for the fit threshold and a
    **magenta** box for the tracked threshold. When both thresholds fall at the same level,
    the box is red with a magenta label.
**IO functions**
    The subject, in its group's color, over the other subjects of its group (gray).

    * Clicks: wave 1 P1-N1 amplitude against level.
    * Tones: thresholds against frequency, the fit solid and the tracked dashed.
**Parameters**
    Every analysis setting for this subject, and where its value comes from (session,
    subject, dataset, or the program's default).
**Log**
    Messages and problems.

Use **Plot options** in the toolbar to change how the waveforms are drawn:

* superimposed or side by side;
* which threshold is marked (both, the fit only, or the tracked only);
* the time range (0-10 ms, 0-12 ms, or one you type in).

Exported PDFs follow the same options.

What to look for:

* P1 marked on the first wave, rising in amplitude and shortening in latency as the level
  goes up;
* the threshold traces at the lowest level with a clear response;
* traces or whole runs made noisy by movement, breathing or a change in anesthesia;
* repeated runs at one frequency that disagree.


4. Reject (and restore) data
----------------------------

Nothing is ever deleted. An exclusion only leaves data out of the analysis and the
summaries. Each exclusion is stored in the catalog with its reason, who made it and when.
Including something again keeps that history, for auditing.

Reason fields start with the last reason you gave; edit it, or press OK to reuse it.

**A whole run.**
For example, a run made noisy after the anesthetic level changed, while the subject's other
runs are good.

#. Select the subject and press **Exclude/Include**.
#. Tick the run in the list, type the reason, and press OK.

The run is left out of the subject's thresholds, the IO plot, the summaries and the
averages. It stays in the exported results table, marked ``run_excluded`` with the reason.
A run excluded this way is excluded in every dataset that includes the session. To include
it again, untick it.

**A single trace.**
For example, one level with a movement artifact.

#. Right-click the trace in the Waveforms dock.
#. Choose **Exclude <run>, <frequency>, <level> dB…** and give the reason.

The subject is re-analyzed without that trace: it gets no P1/N1 picks, and it is not used
for either threshold. Where runs overlap, the menu lists every trace under the pointer, so
pick the one you mean. To include a trace again, right-click it and choose **Include …**
(turn on **Show excluded** first if it is hidden).

**A whole subject.**
Press **Exclude/Include** and tick **Exclude the subject from <dataset>**, with the reason.
The subject is left out of that dataset's summaries only.

**Seeing what is excluded.**
The **Show excluded** button above the waveforms counts the subject's excluded runs and
traces.

* On (the default): excluded runs and traces are drawn faded, with no picks or threshold
  marks, and each excluded run is listed as *excluded* in the column titles.
* Off: they are hidden.

The PDFs follow the button.


5. Adjust the analysis parameters
---------------------------------

The **Parameters** dock lists every setting for the selected subject. Hover over (or
right-click) a parameter's name for what it does. To change one:

#. Double-click its value.
#. Type the new value, and choose where it applies:

   * the **session** (this recording);
   * the **subject**;
   * the whole **dataset**.

   The most specific setting wins. Leave the value empty to clear it at that scope, so the
   next scope's value (or the program's default) applies again.

The selected subject is re-analyzed at once. Other subjects affected by the change (all of
them, for a dataset setting) are marked ``[stale]``. Select each one to re-analyze it, or
press **Analyze** to redo the whole dataset.

The most common adjustments:

``invert``
    Set it to 1 for a subject marked ``[?Polarity]`` whose waveforms are upside down.
``min_latency_ms``
    Raise it if P1 is picked on an early bump (the stimulus artifact, or the cochlear
    microphonic).
``p1_first_window_ms``, ``p1_before_ms``, ``p1_after_ms``
    How far P1 is looked for at the highest level, and how far it may move from one level
    to the next.
``click_threshold_factor``, ``tone_threshold_factor``
    How many baseline standard deviations a response must reach to count as above
    threshold (2.5 by default).

All parameters are listed in :ref:`parameters`.

.. _polarity:

**Reversed polarity.**
Each click run is checked after analysis. If the first large deflection after
``min_latency_ms`` is negative, the subject is marked ``[?Polarity]`` and the Parameters dock
says *upside down?* for that run. Look at the waveforms; if they are inverted, set
``invert`` to 1 for the session or subject.


6. Average repeated runs (optional)
-----------------------------------

When a subject was recorded more than once with the same stimulus, the runs can be
averaged. To turn averaging on, set ``average_repeats`` to 1 for the dataset (or for one
subject) in the Parameters dock. Averaging is then done as follows:

* At each frequency (each click run, for clicks), the included runs are averaged level by
  level, weighted by their sweeps, so the average is that of all the sweeps recorded.
  pyabr3 runs count the repetitions actually recorded at each level; ABR4 runs count 800
  sweeps per level.
* Excluded runs and excluded traces are left out. A level recorded in only one run is that
  run's trace.
* The average is picked and thresholded like a run. It is drawn in **black** and listed as
  **avg** in the column titles.
* In the summaries and the IO plot, the average **replaces** the runs it was made from, so
  each subject counts once at each frequency.

Turning averaging on or off does not re-analyze anything: the averages are rebuilt when the
saved analysis is loaded. Exclude bad runs and traces first; changing a run exclusion
rebuilds the subject's averages.


7. Read the summaries
---------------------

Click the dataset (or any of its subjects) and open the **Summaries** tab. These are made
from the subjects that are not excluded, leaving out excluded runs and traces and, when
averaging, the runs an average stands for.

**Clicks**
    * Wave 1 P1-N1 amplitude against level: one thin line per run, and each group's mean.
    * The thresholds of each group: the fit threshold (filled, red median) and the tracked
      threshold (open, magenta median).
**Tones**
    Thresholds against frequency for each group: one thin line per run, the group mean ±
    SEM of the fit threshold (solid), and the group mean of the tracked threshold (dashed).

The title says how many excluded subjects are not shown. Group colors, markers and order
come from ``config/plot_styles.toml``. The summaries update as soon as you exclude or include
something.

.. _export:

8. Export
---------

Press **Export** to write the current analysis to ``<results_root>/<dataset>``:

``click_results.csv`` / ``tone_results.csv``
    One row per subject, run, frequency and level: picks, amplitudes, both thresholds, and
    the exclusion and averaging flags (``excluded``, ``run_excluded``, ``trace_excluded``,
    ``in_average``) with the reasons.
``click_problems.csv`` / ``tone_problems.csv``
    What could not be read or analyzed.
``click_summary.pdf`` / ``tone_summary.pdf``
    The group summary.
``click_stacks.pdf`` / ``tone_grids.pdf``
    Every subject's waveforms, one page each, drawn with the current Plot options and Show
    excluded setting.


Next time
---------

Everything above is kept in the catalog and the results folder: exclusions with their
reasons, parameters, and the analysis itself. Selecting the dataset again loads it as you
left it. Only subjects marked ``[stale]`` need re-analyzing, and selecting them does that.
