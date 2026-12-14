# ABRPlotting

Analysis and plotting of auditory brainstem response (ABR) data recorded with pyabr3 or the
older ABR4 (MATLAB) program.

- A catalog of subjects, sessions, runs and datasets in one SQLite file
  (`catalog/abr_catalog.sqlite`).
- Click and tone analysis: P1/N1 tracked from the highest level down, with fit and tracked
  thresholds from the P1-N1 amplitudes.
- A PyQt6 GUI for reviewing subjects, excluding runs or single traces (with reasons kept for
  auditing), adjusting the analysis parameters, averaging repeated runs, and exporting group
  summaries.

Python 3.13, managed with [uv](https://docs.astral.sh/uv/).

## Quick start

```
uv sync
uv run abrplotting
```

Before the first run, add your computer's data roots and results folder to
`config/data_roots.toml`.

## Documentation

The user guide (including a typical workflow) and the API reference are in `docs/`. Build
them with:

```
uv run --group docs sphinx-build docs docs/_build/html
```

and open `docs/_build/html/index.html`.
