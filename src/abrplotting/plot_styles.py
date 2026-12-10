"""
Group colors, markers and order for the ABR plots (config/plot_styles.toml).

Used by the click and tone summaries and by the GUI, so a group looks the same everywhere.
"""

import tomllib
from pathlib import Path

PLOT_STYLES_FILE: Path = Path(__file__).resolve().parents[2] / "config" / "plot_styles.toml"
# colors for groups without a style, assigned in this order (matplotlib "tab10")
DEFAULT_COLORS: tuple[str, ...] = (
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
)  # fmt: skip
OVERFLOW_COLOR: str = "#555555"  # for groups beyond DEFAULT_COLORS
NO_GROUP: str = "no group"  # the label for members without a group


def load_plot_styles(path: Path = PLOT_STYLES_FILE) -> dict:
    """Read the group colors, markers and per-dataset group order.

    Parameters
    ----------
    path : Path, optional
        the styles file, by default PLOT_STYLES_FILE

    Returns
    -------
    dict
        "groups": group -> {"color", "marker"}; "datasets": dataset -> {"group_order"}
    """
    with open(path, "rb") as fh:
        styles: dict = tomllib.load(fh)
    return {"groups": styles.get("groups", {}), "datasets": styles.get("datasets", {})}


def group_looks(
    styles: dict, dataset: str, groups: list[str]
) -> tuple[list[str], dict[str, tuple[str, str]]]:
    """Order the groups present in a plot and give each its color and marker.

    Groups follow the dataset's group_order, then the others sorted. Groups without a style
    take DEFAULT_COLORS in that order (OVERFLOW_COLOR beyond them) and the "o" marker.

    Parameters
    ----------
    styles : dict
        from load_plot_styles
    dataset : str
        the dataset name
    groups : list[str]
        the groups present

    Returns
    -------
    tuple[list[str], dict[str, tuple[str, str]]]
        the groups in plot order, and group -> (color, marker)
    """
    present: list[str] = sorted(set(groups))
    order: list[str] = [
        g for g in styles["datasets"].get(dataset, {}).get("group_order", []) if g in present
    ]
    order += [g for g in present if g not in order]
    unstyled: list[str] = [g for g in order if g not in styles["groups"]]
    looks: dict[str, tuple[str, str]] = {}
    for group in order:
        if group in styles["groups"]:
            looks[group] = (styles["groups"][group]["color"], styles["groups"][group]["marker"])
        else:
            i: int = unstyled.index(group)
            looks[group] = (DEFAULT_COLORS[i] if i < len(DEFAULT_COLORS) else OVERFLOW_COLOR, "o")
    return order, looks
