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

Configure your computer
-----------------------

The catalog stores paths relative to named **data roots**, so it holds no machine-specific
paths. Tell ABRPlotting where the roots are mounted on your computer in
``config/data_roots.toml``, under your computer's name (without ``.local``)::

    [Lytle2]
    results_root = "/Volumes/Pegasus_004/ManisLab_Data3/abr_results/"

    [Lytle2.data_roots]
    manislab_data3 = "/Volumes/Pegasus_004/ManisLab_Data3"

``results_root`` is where analyses are saved and exported: one folder per dataset, holding

* ``cache/``: the saved waveforms of the last analysis (see :ref:`saved-analyses`);
* ``waveforms/``: a CSV of each analyzed run;
* the files written by Export (see :ref:`export`).

Group colors, markers and the order of the groups in each dataset's plots are set in
``config/plot_styles.toml``. A group not listed there gets a default color, after the listed
groups.

Start the GUI
-------------

::

    uv run abrplotting

or ``uv run python -m abrplotting.gui.main_window``. Give ``--db FILE`` to open a catalog
other than ``catalog/abr_catalog.sqlite``. The version and the short git hash are shown in
the window title.

The first time a catalog is opened by a newer version of ABRPlotting, it is brought up to
date (its schema version is upgraded); nothing in it is lost.

Build this documentation
------------------------

::

    uv run --group docs sphinx-build docs docs/_build/html

then open ``docs/_build/html/index.html``.
