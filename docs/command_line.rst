Command-line tools
==================

The GUI calls the same functions as these tools, so any result can be reproduced without it.
Each prints its version when it starts. All take ``--db FILE`` to use a catalog other than
``catalog/abr_catalog.sqlite``.

Building the catalog
--------------------

Run in this order when setting up a catalog from scratch. The GUI's **Scan** button runs the
scan, subject and dataset steps together.

``python -m abrplotting.scan_data [--root manislab_data3] [--subdir abr_data]``
    Scan a data root for ABR runs, and add new sessions and runs.
``python -m abrplotting.import_subjects``
    Create subjects for scanned sessions, from the subject folder names.
``python -m abrplotting.import_datasets [--definitions ABR_Datasets.py]``
    Import the datasets defined in ``ABR_Datasets.py``. Existing datasets are kept; only
    newly scanned sessions are added to them.
``python -m abrplotting.import_cfg``
    Import the ABR sections of the experiments' ``.cfg`` files as analysis parameters.
``python -m abrplotting.import_coding``
    Import groups, treatments and outliers from the experiments' coding sheets.

Analyzing a dataset
-------------------

``python -m abrplotting.click_analysis --dataset Reggie_CBA_Age``

``python -m abrplotting.tone_analysis --dataset Reggie_NIHL``

Each analyzes every member of the dataset and writes to ``<results_root>/<dataset>``:

* the results CSV;
* the problems CSV;
* the summary PDF;
* the per-subject waveform PDF;
* ``waveforms/``.

Housekeeping
------------

``python -m abrplotting.tools.clear_scratchpad FOLDER [--yes]``
    Lists, and with ``--yes`` deletes, the contents of a Claude Code scratchpad folder. It
    refuses any folder that is not one.
