How the analysis works
======================

The catalog
-----------

Everything ABRPlotting knows about the recordings is in one SQLite file,
``catalog/abr_catalog.sqlite``:

* **subjects**: animals;
* **sessions**: one recording day in one subject folder;
* **runs**: one click or tone protocol run; a session can hold both ABR4 and pyabr3 runs;
* **datasets** and their members, each member with its group and exclusion;
* **analysis parameters** at four scopes (default, dataset, subject, session; the most
  specific wins);
* **exclusions** of runs and traces;
* the **saved analyses**.

Paths are stored relative to named data roots (see :doc:`installation`). The catalog
replaces ``ABR_Datasets.py``, the coding sheets, the ``.cfg`` files and ``ABRs.xlsx``.

Reading the data
----------------

Each run is read from the folder the catalog records for it, as its program wrote it:

* **ABR4** runs (``.txt`` files) are read and filtered by the ABR4 reader. Their sample
  rate follows from the run date unless ``sample_rate_hz`` is set.
* **pyabr3** runs (``.p`` files) are read and averaged by pyabr3's own reader, filtered with
  the same high- and low-pass settings, and scaled to the voltage at the electrodes. An
  interleaved-plateau run is merged with its *Interleaved_plateau_High* runs. A run that
  stopped early (fewer than 90% of the repetitions asked for) is reported as a problem, but
  is still analyzed.

Both are inverted when ``invert`` is 1.

Peaks and thresholds
--------------------

**P1 and N1** are found by tracking P1 down from the highest level:

* at the highest level, P1 is the first sufficiently prominent peak after
  ``min_latency_ms``, within ``p1_first_window_ms``;
* at each lower level, P1 is looked for near the previous level's P1, from ``p1_before_ms``
  before it to ``p1_after_ms`` after it;
* a peak counts only if its prominence reaches ``p1_noise_factor`` times the baseline
  standard deviation;
* N1 is the trough after P1.

Three thresholds are reported:

``threshold_p1n1_db`` (the **fit** threshold)
    Where a Hill function fitted to the P1-N1 amplitudes crosses the criterion (the
    threshold factor times the baseline SD). It is flagged
    ``threshold_p1n1_at_or_below`` when the crossing is below the lowest level tested.
``threshold_tracked_db`` (the **tracked** threshold)
    The lowest level whose tracked P1-N1 amplitude reaches the criterion. It is more
    conservative than the fit threshold.
``threshold_db``
    The older peak-to-peak method, kept for comparison.

Each click run is also checked for reversed polarity, and the result is stored with the
run.

Exclusions
----------

* **Subjects** are excluded per dataset: they are left out of that dataset's summaries.
* **Runs and single traces** are excluded per recording (in every dataset):

  * an excluded **run** is still read and analyzed, but marked, and left out of the
    summaries and averages;
  * an excluded **trace** is left out of the P1/N1 tracking and both P1-N1 thresholds.

Every exclusion keeps its reason, who made it and when. Including something again marks the
exclusion as restored rather than deleting it, so the full history stays in the catalog.

Averaging repeated runs
-----------------------

With ``average_repeats`` set to 1, a subject's runs at each frequency are averaged:

* level by level, weighted by the sweeps behind each trace: pyabr3's recorded repetitions,
  or 800 for ABR4, which saves only complete runs;
* leaving out excluded runs and traces;
* a level present in one run only is used as it is;
* runs with different time bases (sample rates) are not averaged, and that is reported.

The average is picked and thresholded like a run, and replaces its runs in the summaries
(``in_average`` marks them in the results). Averages are made whenever an analysis is made
or loaded; they are not saved.

.. _saved-analyses:

Saved analyses
--------------

Each analysis is saved as it is made:

* thresholds, picks, sweep counts and problems in the catalog;
* the waveforms in ``<results_root>/<dataset>/cache``.

Loading a dataset reads them back without touching the raw data. Exclusions, groups and
subject details are read fresh from the catalog when loading.

A subject's saved analysis is **stale** when any of its analysis parameters (other than
``average_repeats``) or its trace exclusions have changed since, or its saved waveforms are
missing. Stale subjects are marked in the GUI and re-analyzed when selected.

If a subject's data folder cannot be found (for example, the data volume is not mounted),
re-analyzing it reports the problem and keeps the saved analysis.

.. _parameters:

Analysis parameters
-------------------

Set in the GUI's Parameters dock, at the session, subject or dataset scope. Where none is
set, the program's default applies.

.. list-table::
   :header-rows: 1
   :widths: 25 12 63

   * - Parameter
     - Default
     - What it does
   * - ``hpf_hz``
     - 300
     - High-pass filter cutoff (Hz) applied before analysis.
   * - ``lpf_hz``
     - 3000
     - Low-pass filter cutoff (Hz) applied before analysis.
   * - ``invert``
     - 0
     - 1 flips the waveforms (for recordings made with the leads reversed).
   * - ``min_latency_ms``
     - 0
     - Earliest time at which P1 is looked for at the highest level; also the start of the
       polarity check.
   * - ``p1_first_window_ms``
     - 3.0
     - How long after ``min_latency_ms`` P1 is looked for at the highest level.
   * - ``p1_before_ms``
     - 0.2
     - At each lower level, P1 is looked for from this long before the previous P1 …
   * - ``p1_after_ms``
     - 0.5
     - … to this long after it.
   * - ``p1_noise_factor``
     - 2.5
     - Prominence a peak must reach, in baseline SDs.
   * - ``click_threshold_factor``
     - 2.5
     - Click threshold criterion, in baseline SDs.
   * - ``tone_threshold_factor``
     - 2.5
     - Tone threshold criterion, in baseline SDs.
   * - ``average_repeats``
     - 0
     - 1 averages the subject's repeated runs (see above).
   * - ``sample_rate_hz``
     - (from the run date)
     - Overrides the ABR4 sample rate; normally left empty.
   * - ``estimated_threshold_db``
     - (none)
     - A threshold judged by eye, where recorded; stored for reference only.
   * - ``max_dur_ms``, ``scale``, ``vscale``, ``fit_index``
     - (none)
     - From the old experiment configuration; stored, not used by the current analysis.
