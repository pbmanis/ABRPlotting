Installation and setup
======================

Requirements
------------

* Python 3.13, managed with `uv <https://docs.astral.sh/uv/>`_.
* `pyabr3 <https://github.com/pbmanis/pyabr3>`_, checked out next to this repository
  (``../pyabr3``); it is installed from there in editable mode.
* The data volume holding the ABR recordings, mounted.

Install
-------

From the repository folder::

    uv sync

This creates ``.venv`` with ABRPlotting and its dependencies. ``uv sync --group docs`` also
installs Sphinx, to build this documentation.

To use the **ABRA** analysis method (see :ref:`abra`), also install its packages, PyTorch and
Keras::

    uv sync --inexact --group abra

``--inexact`` keeps the other groups you have installed. TensorFlow is not needed: Keras
runs ABRA's threshold network on PyTorch. ABRA's two model files (``waveI_cnn.pth`` and
``abr_thresholding.keras``) are read from its own repository,
`abranalysis <https://github.com/ucsdmanorlab/abranalysis>`_, checked out next to this one
(``../abranalysis/models``); they are not copied into ABRPlotting.

Configure your computer
-----------------------

The catalog stores paths relative to named **data roots**, so it holds no machine-specific
paths. Tell ABRPlotting where the roots are mounted on your computer in
``config/data_roots.toml``, under your computer's name (without ``.local``)::

    [Lytle2]
    results_root = "/Volumes/Pegasus_004/ManisLab_Data3/abr_results/"

    [Lytle2.data_roots]
    manislab_data3 = "/Volumes/Pegasus_004/ManisLab_Data3"

If ABRA's models are somewhere else, add their folder to your computer's table::

    [Lytle2]
    abra_models = "/path/to/abranalysis/models"

``results_root`` is where analyses are saved and exported: one folder per dataset, holding

* ``cache/``: the saved waveforms of the last analysis (see :ref:`saved-analyses`);
* ``waveforms/``: a CSV of each analyzed run;
* the files written by Export (see :ref:`export`).

Group colors, markers and the order of the groups in each dataset's plots are set in
``config/plot_styles.toml``. A group not listed there gets a default color, after the listed
groups. The summaries tell the thresholds apart by filled, open and half-filled symbols, so
a marker drawn only as lines cannot be used: ``x`` is drawn as the filled ``X``, ``+`` as the
filled ``P``, and any other (``|``, ``_``, ``1`` …) as ``o``.

Start the GUI
-------------

::

    uv run abrplotting

or ``uv run python -m abrplotting.gui.main_window``. Give ``--db FILE`` to open a catalog
other than ``catalog/abr_catalog.sqlite``. The version and the short git hash are shown in
the window title.

The first time a catalog is opened by a newer version of ABRPlotting, it is brought up to
date (its schema version is upgraded); nothing in it is lost. After the upgrade to
version 9 (times measured from the stimulus onset), every saved analysis is out of date and
is re-analyzed when its subject is selected, or with **Analyze**.

Build this documentation
------------------------

::

    uv run --group docs sphinx-build docs docs/_build/html

then open ``docs/_build/html/index.html``.
