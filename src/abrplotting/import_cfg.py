"""
Import the ABR sections of the experiments.cfg files into the catalog database.

Run after import_datasets. CFG_EXPERIMENTS names the config file and experiment for each
dataset. Only the experiment's ABR_settings, ABR_subject_excludes and ABR_parameters blocks
are read (read_abr_sections), so errors elsewhere in these large configuration files do not
stop the import. The files are only read.

    ABR_settings          dataset parameters: HPF, LPF, maxdur and the click and tone
                          threshold factors (SETTINGS_FIELDS). Plot and output settings
                          (IGNORED_SETTINGS) are not stored.
    ABR_parameters        "default" -> dataset parameters; these replace the invert and
                          minlat from ABR_Datasets.py. Other keys -> subject parameters:
                          a key equal to a member's folder name applies to that subject; any
                          other key (e.g. "N0") applies to every member whose folder name
                          contains it, and a subject's own entry wins, field by field.
                          minimum_latency is converted from seconds to ms.
    ABR_subject_excludes  dataset_members.exclude, with the reason

Each dataset is imported once: its description records the source, and a later run skips
it, so later edits in the database are kept. What needs a look (keys matching no member,
unknown fields, the members a partial key matched) is written to cfg_review_<date-time>.csv.

Usage::

    python -m abrplotting.import_cfg [--db FILE] [--cfg-root FOLDER]
"""

import argparse
import csv
import re
import sqlite3
import textwrap
from datetime import datetime
from pathlib import Path

from pyqtgraph import configfile as pgconfigfile

from abrplotting.database import DATABASE_FILE, open_database
from abrplotting.db_reader import ABR4_ONSET_MS
from abrplotting.version import get_version_string

CFG_ROOT: Path = Path(__file__).resolve().parents[3]  # the folder holding the lab's repositories
# dataset -> (config file under CFG_ROOT, experiment in it)
CFG_EXPERIMENTS: dict[str, tuple[str, str]] = {
    "Reggie_CBA_Age": ("RE_CBA/config/experiments.cfg", "CBA_Age"),
    "Reggie_NIHL": ("RE_CBA/config/experiments.cfg", "GlyT2_NIHL"),
}
ABR_SECTIONS: tuple[str, ...] = ("ABR_settings", "ABR_subject_excludes", "ABR_parameters")
SETTINGS_FIELDS: dict[str, str] = {
    "HPF": "hpf_hz",
    "LPF": "lpf_hz",
    "maxdur": "max_dur_ms",
    "click_threshold_factor": "click_threshold_factor",
    "tone_threshold_factor": "tone_threshold_factor",
}
IGNORED_SETTINGS: tuple[str, ...] = ("stack_increment", "csv_filename", "outputpath")
# ABR_parameters field -> (analysis_params column, factor to its units)
PARAMETER_FIELDS: dict[str, tuple[str, float]] = {
    "minimum_latency": ("min_latency_ms", 1000.0),
    "invert": ("invert", 1),
    "scale": ("scale", 1),
    "vscale": ("vscale", 1),
    "fit_index": ("fit_index", 1),
    "estimated_threshold": ("estimated_threshold_db", 1),
}


def read_abr_sections(path: Path, experiment: str) -> dict:
    """Read the ABR blocks of one experiment from a pyqtgraph configuration file.

    Parameters
    ----------
    path : Path
        the experiments.cfg file
    experiment : str
        the experiment name, at the second level of the file (under "experiments:")

    Returns
    -------
    dict
        section name (from ABR_SECTIONS) -> its parsed value; sections not in the file are
        left out
    """
    lines: list[str] = Path(path).read_text(encoding="utf-8").splitlines()
    sections: dict = {}
    current: str | None = None
    i: int = 0
    while i < len(lines):
        if (m := re.match(r"^    ([^\s#][^:]*):", lines[i])) is not None:
            current = m[1].strip()
        m = re.match(rf"^        ({'|'.join(ABR_SECTIONS):s}):", lines[i])
        if m is None or current != experiment:
            i += 1
            continue
        # the block is its own line, then everything indented further (or blank, or comment)
        j: int = i + 1
        while j < len(lines) and (
            lines[j].strip() == "" or lines[j].startswith(" " * 12) or lines[j].lstrip()[0] == "#"
        ):
            j += 1
        block: str = textwrap.dedent("\n".join(lines[i:j])) + "\n"
        sections[m[1]] = pgconfigfile.parseString(block)[1][m[1]]
        i = j
    return sections


def to_columns(values: dict, review: list[tuple[str, str]], dataset: str, key: str) -> dict:
    """Convert one ABR_parameters entry to analysis_params columns and units.

    Parameters
    ----------
    values : dict
        the entry, field -> value
    review : list[tuple[str, str]]
        notes; unknown fields are added here
    dataset : str
        dataset name, for the notes
    key : str
        the entry's key, for the notes

    Returns
    -------
    dict
        analysis_params column -> value
    """
    columns: dict = {}
    for field, value in values.items():
        if field not in PARAMETER_FIELDS:
            review.append((dataset, f"{key:s}: unknown parameter {field:s} = {value!s}"))
            continue
        column, factor = PARAMETER_FIELDS[field]
        columns[column] = value * factor
        # bug fixed 2026-12-15: minimum_latency is from the start of the trace; times are now
        # measured from the stimulus onset, ABR4_ONSET_MS into the trace (schema 9)
        if column == "min_latency_ms":
            columns[column] = round(columns[column] - ABR4_ONSET_MS, 6)
    return columns


def import_cfg(
    connection: sqlite3.Connection, dataset: str, sections: dict, source: str
) -> list[tuple[str, str]]:
    """Import one experiment's ABR sections for a dataset.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    dataset : str
        the dataset name
    sections : dict
        from read_abr_sections
    source : str
        "<config file>:<experiment>", recorded in the dataset's description

    Returns
    -------
    list[tuple[str, str]]
        (dataset, note) for what needs a look
    """
    review: list[tuple[str, str]] = []
    row: sqlite3.Row | None = connection.execute(
        "SELECT dataset_id, description FROM datasets WHERE name = ?", (dataset,)
    ).fetchone()
    if row is None:
        return [(dataset, "not in the database; run import_datasets first")]
    marker: str = f"ABR settings from {source:s}"
    if marker in (row["description"] or ""):
        return [(dataset, f"already imported from {source:s}; skipped")]
    dataset_id: int = row["dataset_id"]

    # dataset scope: ABR_settings and the "default" parameters
    settings: dict = sections.get("ABR_settings") or {}
    dataset_columns: dict = {}
    for field, value in settings.items():
        if field in SETTINGS_FIELDS:
            dataset_columns[SETTINGS_FIELDS[field]] = value
        elif field not in IGNORED_SETTINGS:
            review.append((dataset, f"ABR_settings: unknown setting {field:s} = {value!s}"))
    parameters: dict = sections.get("ABR_parameters") or {}
    dataset_columns.update(to_columns(parameters.get("default", {}), review, dataset, "default"))
    if len(dataset_columns) > 0:
        names: list[str] = list(dataset_columns)
        cursor: sqlite3.Cursor = connection.execute(
            f"UPDATE analysis_params SET {', '.join(f'{n} = ?' for n in names):s} "
            "WHERE scope = 'dataset' AND scope_id = ?",
            (*dataset_columns.values(), dataset_id),
        )
        if cursor.rowcount == 0:
            connection.execute(
                f"INSERT INTO analysis_params (scope, scope_id, {', '.join(names):s}) "
                f"VALUES ('dataset', ?{', ?' * len(names):s})",
                (dataset_id, *dataset_columns.values()),
            )

    # subject scope: the other ABR_parameters keys, matched to the members' folder names
    members: dict[str, int | None] = {
        Path(member["data_directory"]).name: member["subject_id"]
        for member in connection.execute(
            "SELECT s.data_directory, s.subject_id FROM dataset_members m "
            "JOIN sessions s USING (session_id) WHERE m.dataset_id = ?",
            (dataset_id,),
        )
    }
    keys: list[str] = [key for key in parameters if key != "default"]
    matched: dict[str, list[str]] = {key: [] for key in keys}
    for folder, subject_id in sorted(members.items()):
        columns: dict = {}
        for key in keys:  # partial keys first, then the folder's own entry
            if key != folder and key in folder:
                columns.update(to_columns(parameters[key], [], dataset, key))
                matched[key].append(folder)
        if folder in parameters:
            columns.update(to_columns(parameters[folder], [], dataset, folder))
            matched[folder].append(folder)
        if len(columns) == 0:
            continue
        if subject_id is None:
            review.append((dataset, f"{folder:s} has parameters but no subject; not stored"))
            continue
        connection.execute(
            f"INSERT OR IGNORE INTO analysis_params (scope, scope_id, {', '.join(columns):s}) "
            f"VALUES ('subject', ?{', ?' * len(columns):s})",
            (subject_id, *columns.values()),
        )
    for key in keys:
        to_columns(parameters[key], review, dataset, key)  # notes unknown fields once
        if len(matched[key]) == 0:
            review.append((dataset, f"ABR_parameters: {key:s} matches no member"))
        elif key not in members:
            review.append(
                (dataset, f"ABR_parameters: {key:s} applied to {len(matched[key]):d} members "
                 f"whose folder names contain it: {', '.join(matched[key]):s}")
            )  # fmt: skip

    # exclusions
    excludes: dict = sections.get("ABR_subject_excludes") or {}
    for folder, reason in excludes.items():
        cursor = connection.execute(
            "UPDATE dataset_members SET exclude = 1, exclude_reason = ? WHERE dataset_id = ? "
            "AND session_id IN (SELECT session_id FROM sessions WHERE data_directory LIKE ?)",
            (str(reason), dataset_id, f"%/{folder:s}"),
        )
        if cursor.rowcount == 0:
            review.append((dataset, f"ABR_subject_excludes: {folder:s} is not a member"))

    connection.execute(
        "UPDATE datasets SET description = COALESCE(description || '; ', '') || ? "
        "WHERE dataset_id = ?",
        (marker, dataset_id),
    )
    connection.commit()
    return review


def write_cfg_review(review: list[tuple[str, str]], folder: Path) -> Path | None:
    """Write the import notes to a new CSV file.

    Parameters
    ----------
    review : list[tuple[str, str]]
        from import_cfg
    folder : Path
        where to write cfg_review_<YYYYMMDD-HHMMSS>.csv

    Returns
    -------
    Path | None
        the file written, or None if there are no notes (no file is written)
    """
    if len(review) == 0:
        return None
    path: Path = Path(folder, f"cfg_review_{datetime.now():%Y%m%d-%H%M%S}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dataset", "note"])
        writer.writerows(review)
    return path


def main() -> None:
    """Import the ABR sections from the command line and print what was done."""
    print(f"import_cfg  version {get_version_string():s}")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--db", type=Path, default=DATABASE_FILE, help="database file")
    parser.add_argument("--cfg-root", type=Path, default=CFG_ROOT, help="folder of the repos")
    args: argparse.Namespace = parser.parse_args()
    connection: sqlite3.Connection = open_database(args.db)
    review: list[tuple[str, str]] = []
    for dataset, (cfg_file, experiment) in CFG_EXPERIMENTS.items():
        sections: dict = read_abr_sections(Path(args.cfg_root, cfg_file), experiment)
        notes: list[tuple[str, str]] = import_cfg(
            connection, dataset, sections, f"{cfg_file:s}:{experiment:s}"
        )
        print(f"  {dataset:s} <- {cfg_file:s}:{experiment:s} ({len(notes):d} notes)")
        review.extend(notes)
    connection.close()
    review_file: Path | None = write_cfg_review(review, args.db.parent)
    if review_file is not None:
        print(f"notes to review: {review_file!s}")


if __name__ == "__main__":
    main()
