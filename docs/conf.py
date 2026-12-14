"""Sphinx configuration for the ABRPlotting documentation.

Build the HTML pages with::

    uv run --group docs sphinx-build docs docs/_build/html
"""

from abrplotting.version import get_version_string

project: str = "ABRPlotting"
author: str = "Paul B. Manis"
copyright: str = "2026, Paul B. Manis"
release: str = get_version_string()  # the version and the short git hash
version: str = release

extensions: list[str] = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # numpy-style docstrings
    "sphinx.ext.viewcode",
]
napoleon_google_docstring: bool = False
napoleon_numpy_docstring: bool = True
autodoc_member_order: str = "bysource"
autodoc_typehints: str = "description"

exclude_patterns: list[str] = ["_build"]
html_theme: str = "alabaster"
html_title: str = f"ABRPlotting {release:s}"
