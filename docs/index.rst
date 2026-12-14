ABRPlotting
===========

ABRPlotting analyzes auditory brainstem response (ABR) recordings made with pyabr3 (``.p``
files) or the older ABR4 MATLAB program (``.txt`` files). It reads both kinds of data the
same way, and gives:

* a **catalog** of every subject, recording session, run and dataset, kept in one SQLite
  file (``catalog/abr_catalog.sqlite``), replacing ``ABR_Datasets.py``, the coding sheets,
  the ``.cfg`` files and ``ABRs.xlsx``;
* **click and tone analysis**: P1 and N1 picked by tracking them down from the highest
  level, and two thresholds from the P1-N1 amplitudes (a Hill fit and a tracked threshold);
* **auditing plots** of every subject's waveforms, with the picks and thresholds marked;
* **group summaries**: click IO functions and thresholds, and tone thresholds by frequency;
* a **GUI** for reviewing subjects, excluding bad runs or traces, adjusting the analysis
  parameters, and exporting the results.

Most people will only use the GUI. Start with :doc:`installation`, then follow
:doc:`workflow`.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   installation
   workflow
   gui
   analysis
   command_line

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
