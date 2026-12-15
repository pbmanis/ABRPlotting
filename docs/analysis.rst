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
* **analysis parameters** at five scopes (default, dataset, subject, session, run; the most
  specific wins);
* **exclusions** of runs and traces;
* the **saved analyses**, one per subject, stimulus and analysis method, so that methods can
  be compared side by side. Each dataset has its analysis method (see
  :ref:`analysis-methods`).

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

  Click runs recorded before pyabr3's fix of 15 December 2026 placed each click one
  interval late, so the first segment of the record held no click and the last click fell
  outside the average. pyabr3's reader tells these files apart (they have no saved stimulus
  start times) and averages only the segments that hold a click. With alternating polarity,
  an odd number of clicks leaves out the last one, so both polarities count equally.

Both readers use an exact time base (one sample every 1/sample rate).

Both are inverted when ``invert`` is True.

.. _time-reference:

Times and the latency reference
-------------------------------

All times (latencies, ``min_latency_ms``, the P1 windows and the waveform time axis) are
measured from each run's **latency reference**: the electrical stimulus onset in the trace.

* By default it comes from the run's data. ABR4 records 1 ms before the stimulus, so the
  reference is 1.0 ms. pyabr3's reader keeps 1 ms before the protocol's stimulus delay,
  rounded down to a whole sample, so its reference is 1 ms plus a fraction of a sample: with
  a 3 ms delay, 1.0032 ms at 97,656 Hz and 1.034 ms at 24,414 Hz.
* It can be set for a run (``latency_reference_ms`` at the run scope) or for a whole dataset,
  in the Parameters dock. The value each run was analyzed with is saved with it.
* The trace therefore starts about 1 ms before 0. The default ``min_latency_ms``, -1 ms, is
  the start of the trace.
* The baseline window for the noise standard deviation stays 20-25 ms from the start of the
  trace, so moving the reference does not change the noise estimate or the thresholds.
* ``speaker_distance_cm`` (5 cm, free field, for every dataset so far) is shown with its
  acoustic delay at 344 m/s, for reference. The delay is not subtracted from the latencies;
  it is to be measured directly. Closed-field stimulation, with a delay for each ear, will be
  added when such data are recorded.

The catalog's version 9 converted the minimum latencies stored before (measured from the
start of the trace) by subtracting 1 ms, and the importers of ``ABR_Datasets.py`` and the
``.cfg`` files do the same.

.. _analysis-methods:

Analysis methods
----------------

Each dataset is analyzed with one method, chosen in the GUI (**Analysis method**), so every
subject of a dataset is analyzed the same way:

* **P1/N1 tracker** (the default): P1 tracked down from the highest level, described below;
* **ABRA (machine learning)**: the detection of ABRA, described in :ref:`abra`.

Each method's saved analysis is kept: changing a dataset's method shows that method's saved
results (or none, until it is analyzed), and changing back shows the other's again. Whatever
the method, P1 and N1 are reported with their latencies and P1-N1 amplitudes, and the fit
and tracked thresholds are made from those amplitudes in the same way, so the methods can be
compared directly. The results and exports name the method of each row (``method``).

Peaks and thresholds
--------------------

**P1 and N1** are found by tracking P1 down from the highest level (the P1/N1 tracker):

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

.. _abra:

ABRA
----

ABRPlotting can use the detection of ABRA, the Auditory Brainstem Response Analyzer of the
Manor lab (Erra, Chen et al.; `abranalysis <https://github.com/ucsdmanorlab/abranalysis>`_).
Only ABRA's detection is used, its two trained networks and the peak finding around them;
the data are read, and the results plotted, by ABRPlotting as for the tracker. It needs ABRA's
packages and model files (see :doc:`installation`).

For each series, the first 10 ms of each trace after its latency reference is resampled to
244 points (ABRA's input; about 24.4 kHz), as ABRA does, and scaled to 0-1. With
``abra_filter`` True (the default) these are the traces filtered with ``hpf_hz`` and
``lpf_hz``; with it False the dataset is read unfiltered (for ABRA and the plots).

* **Waves I-V.** A network predicts where wave I is in each trace. The trace is smoothed
  (``abra_sigma_points``), and its ``abra_n_peaks`` highest peaks at least
  ``abra_peak_spacing_points`` apart are found, from ``abra_start_points`` before the
  predicted wave I. Each peak's trough is the first trough (troughs at least
  ``abra_trough_spacing_points`` apart) after it and before the next peak. A point is one of
  the 244 (0.041 ms). P1 and N1 are wave I and its trough; their latencies are in ms from the
  latency reference, and the P1-N1 amplitude is read from the trace in µV.
* **Threshold** (``threshold_ml_db``, *ML*). A second network gives each level of the series
  a response probability (0-1); a level is a response when it is above
  ``abra_response_cutoff``. The threshold is the lowest response, going down from the highest
  level and stopping at two non-responses in a row. It is reported as a third threshold,
  beside the fit and tracked thresholds made from ABRA's P1-N1 amplitudes. When no level is
  a response, it is left empty.

  Where it is shown (only when the dataset's method is ABRA):

  * the waveform column titles, as *ML* in dark gold after the fit and tracked thresholds;
  * the IO plot (tones), as a dotted line;
  * the summaries: half-filled points with a gold median for clicks, a dotted group mean
    with half-filled symbols for tones;
  * the results and exports, in the column ``threshold_ml_db``.

The levels counted as responses are those this rule counts: above the cutoff and at or above
the threshold. ABRA's peaks are marked on the waveforms at those levels only; they are
measured at every level, and the fit and tracked thresholds use them all.

ABRPlotting's ABRA was checked against ABRA's own code on real traces: the predicted wave I
and waves I-V are the same. It differs from ABRA where ABRA's code has faults: when no level is
a response, the threshold is reported as missing (ABRA gives the highest level); a trace is
cut at 10 ms (ABRA uses all of a longer trace); the search start is kept inside the trace;
and a peak's trough stays with it when fewer than five peaks are found (ABRA then drops the
last trough). ABRA's settings are set for whole datasets only, and the GUI asks for
confirmation before one is changed from ABRA's value.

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

With ``average_repeats`` set to True, a subject's runs at each frequency are averaged:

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
``average_repeats`` and ``speaker_distance_cm``, and those of the other analysis methods), a
parameter set for one of its runs, or its trace exclusions have changed since, or its saved
waveforms are missing. Only the analysis made with the dataset's current method is checked.
Stale subjects are marked in the GUI and re-analyzed when selected.

If a subject's data folder cannot be found (for example, the data volume is not mounted),
re-analyzing it reports the problem and keeps the saved analysis.

.. _parameters:

Analysis parameters
-------------------

Set in the GUI's Parameters dock (which shows each by name, with its unit), at the session,
subject or dataset scope; ``latency_reference_ms`` also for a single run, and ABRA's settings
for a dataset only. Where none is set, the program's default applies.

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
     - False
     - True flips the waveforms (for recordings made with the leads reversed).
   * - ``latency_reference_ms``
     - (from the run's data)
     - The stimulus onset in the trace (ms); all times are measured from it (see
       :ref:`time-reference`). Set for a run or a dataset.
   * - ``speaker_distance_cm``
     - 0 (5 for every dataset so far)
     - Speaker to ear, free field; its acoustic delay is shown, not subtracted.
   * - ``min_latency_ms``
     - -1 (the start of the trace)
     - Earliest time, from the latency reference, at which P1 is looked for (at every
       level); also the start of the polarity check.
   * - ``p1_first_window_ms``
     - 3.0
     - How long after ``min_latency_ms`` P1 is looked for at the highest level.
   * - ``p1_before_ms``
     - 0.2
     - At each lower level, the P1 window starts this long before the P1 found at the
       nearest higher level that had one (never before ``min_latency_ms``).
   * - ``p1_after_ms``
     - 0.5
     - At each lower level, the P1 window ends this long after that P1.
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
     - False
     - True averages the subject's repeated runs (see above).
   * - ``sample_rate_hz``
     - (from the run date)
     - Overrides the ABR4 sample rate; normally left empty.
   * - ``estimated_threshold_db``
     - (none)
     - A threshold judged by eye, where recorded; stored for reference only.
   * - ``max_dur_ms``, ``scale``, ``vscale``, ``fit_index``
     - (none)
     - From the old experiment configuration; stored, not used by the current analysis.
   * - ``abra_filter``, ``abra_sigma_points``, ``abra_peak_spacing_points``,
       ``abra_trough_spacing_points``, ``abra_start_points``, ``abra_n_peaks``,
       ``abra_response_cutoff``
     - True, 1, 18, 14, 6, 5, 0.5
     - ABRA's settings (see :ref:`abra`), for datasets analyzed with ABRA: whether it gets
       the filtered traces, its smoothing, peak and trough spacing and search start (in
       points of its 244-point, 10 ms trace, 0.041 ms each), how many peaks it keeps, and the
       response probability above which a level counts as a response. Set for a dataset
       only; changing one from ABRA's value asks for confirmation.
