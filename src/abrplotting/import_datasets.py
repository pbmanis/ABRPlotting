"""
Import the datasets defined in ABR_Datasets.py into the catalog database.

Run after scan_data and import_subjects. Most "directory" entries in ABR_Datasets.py name
folders from before the data were reorganized, so DATASETS gives each dataset's current
folder (under abr_data) and the ABR_Datasets entries it replaces. Where two entries
described the same folder, they become one dataset, named by the first entry.

For each dataset:

    members         the sessions in subject folders directly inside the dataset folder (as
                    the old reader read them), limited to names containing "nameselect".
                    Deeper folders (Old Organization, backed up) hold older copies.
    group_name      from "markers", as abr_funcs.getMarkerStyle assigns it: the last marker
                    key found in the folder name ("any") or at its end ("end"), otherwise
                    "ND". Empty for datasets without markers (set later from coding sheets).
    analysis_params "invert" and "minlat", at the dataset scope

Not imported: "sample_freq" (the ABR4 rate now comes from the run date, and a dataset rate
would also apply to its pyabr3 runs), "term" (the reader handles both line endings), and
"clickselect"/"toneselect", which select runs by a subject's position in an old directory
listing; these are listed in datasets_review_<date-time>.csv to set runs.include by hand.

An existing dataset is left as it is; only sessions added since (by a new scan) are added
to it, so hand edits are kept.

Usage::

    python -m abrplotting.import_datasets [--db FILE] [--definitions ABR_Datasets.py]
"""

import argparse
import csv
import importlib.util
import sqlite3
from datetime import datetime
from pathlib import Path

from abrplotting.abr_dataclasses import ABR_Data
from abrplotting.abr_funcs import ABRFuncs
from abrplotting.database import DATABASE_FILE, open_database
from abrplotting.db_reader import ABR4_ONSET_MS
from abrplotting.version import get_version_string

DEFINITIONS_FILE: Path = Path(__file__).resolve().parents[2] / "ABR_Datasets.py"
DATA_SUBDIR: str = "abr_data"

# dataset name -> (current folder under abr_data, ABR_Datasets entries it replaces). The
# markers come from the first entry; invert and minlat too, except where SETTINGS_FROM
# names another entry.
# Reggie_PreNoiseExp is not here: its folder does not exist.
DATASETS: dict[str, tuple[str, tuple[str, ...]]] = {
    "NrCAMKO": ("Tessa_Coate-NrCAM-ABRs_KO", ("NrCAMKO",)),
    "NrCAMWT": ("Tessa_Coate-NrCAM-ABRs_WT", ("NrCAMWT",)),
    "CNTNAP2X": ("Tessa_CNTNAP2", ("CNTNAP2X",)),
    "CNTNAP2_Het": ("Tessa_CNTNAP2_Het", ("CNTNAP2_Het",)),
    "CNTNAP2_HG": ("Tessa_CNTNAP2_Het_GP4.3", ("CNTNAP2_HG",)),
    "CNTNAP2_KO": ("Tessa_CNTNAP2_KO", ("CNTNAP2_KO",)),
    "CNTNAP2_WT": ("Tessa_CNTNAP2_WT", ("CNTNAP2_WT",)),
    "GP43Norm": ("Tessa_GP4.3-Thy1-Normal", ("GP43Norm",)),
    "Tessa_VGAT": ("Tessa_VGAT", ("Tessa_VGAT",)),
    "Tessa_VGATNIHL": ("Tessa_VGATNIHL", ("Tessa_VGATNIHL",)),
    "Tessa_FVB": ("Tessa_FVB", ("Tessa_FVB",)),
    "Tessa_CBA": ("Tessa_CBA", ("Tessa_CBA", "Tessa_CBA2")),
    "Tessa_CBA_NE": ("Tessa_CBA_NoiseExposed", ("Tessa_CBA_NE",)),
    "Tessa_NF107": ("Tessa_NF107", ("Tessa_NF107",)),
    "Tessa_NF107Ai32": ("Tessa_NF107Ai32", ("Tessa_NF107Ai32", "TessaNF107Ai32")),
    "Tessa_BNE": ("Tessa_BNE", ("Tessa_BNE",)),
    "Yong": ("Yong's ABRs", ("Yong",)),
    "Jun": ("JUN's ABRs", ("Jun",)),
    "Ruili": ("Ruilis ABRs", ("Ruili",)),
    "RuiliABRData": ("Ruili ABR data/backed up", ("RuiliCBAP40", "RuiliCBAP20")),
    "Eveleen": ("Eveleen's ABRs", ("Eveleen",)),
    "Amber": ("Amber_ABR_data", ("Amber",)),
    "Reggie_B2sMath1Cre": ("Reggie_E_B2Spectrin", ("Reggie_B2sMath1Cre",)),
    "Reggie_CBA_Age": ("Reggie_CBA_Age", ("Reggie_CBA_Age",)),
    "Reggie_NIHL": ("Reggie_NIHL", ("Reggie_NIHL",)),
}
# Tessa_CBA2 ("Tessa/CBA") is the organized folder that became Tessa_CBA, so its minlat
# (2.2) is used; the M/F markers of Tessa_CBA (minlat 2.4) are kept for the groups
SETTINGS_FROM: dict[str, str] = {"Tessa_CBA": "Tessa_CBA2"}


def load_definitions(path: Path = DEFINITIONS_FILE) -> dict[str, ABR_Data]:
    """Read the ABR_Datasets dictionary from ABR_Datasets.py.

    Parameters
    ----------
    path : Path, optional
        the file, by default DEFINITIONS_FILE (in the repository root)

    Returns
    -------
    dict[str, ABR_Data]
        dataset name -> definition
    """
    spec = importlib.util.spec_from_file_location("ABR_Datasets", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path!s}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ABR_Datasets


def import_datasets(
    connection: sqlite3.Connection,
    definitions: dict[str, ABR_Data],
    datasets: dict[str, tuple[str, tuple[str, ...]]] = DATASETS,
) -> list[tuple[str, str]]:
    """Create the datasets, their members and their parameters.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    definitions : dict[str, ABR_Data]
        from load_definitions
    datasets : dict[str, tuple[str, tuple[str, ...]]], optional
        dataset name -> (folder under abr_data, ABR_Datasets entries), by default DATASETS

    Returns
    -------
    list[tuple[str, str]]
        (dataset, note) for what needs a look: run selections to set by hand, merged
        entries whose settings differ, entries not imported, and datasets with no members
    """
    review: list[tuple[str, str]] = []
    mapped: set[str] = {entry for _, entries in datasets.values() for entry in entries}
    for entry in sorted(set(definitions) - mapped):
        review.append((entry, "not imported: no current folder"))
    abrf: ABRFuncs = ABRFuncs()
    for name, (folder, entries) in datasets.items():
        settings: ABR_Data = definitions[SETTINGS_FROM.get(name, entries[0])]
        markers: dict = definitions[entries[0]].markers
        used: str = f"invert {settings.invert!s}, minlat {settings.minlat:.1f}, markers {markers!s}"
        for entry in entries:
            other: ABR_Data = definitions[entry]
            if (other.invert, other.minlat, other.markers) != (
                settings.invert, settings.minlat, markers
            ):  # fmt: skip
                review.append(
                    (name, f"{entry:s} has invert {other.invert!s}, minlat {other.minlat:.1f}, "
                     f"markers {other.markers!s}; the dataset uses {used:s}")
                )  # fmt: skip
            if len(other.clickselect) > 0 or len(other.toneselect) > 0:
                review.append(
                    (name, f"{entry:s} selects runs by position: clickselect "
                     f"{other.clickselect!s}, toneselect {other.toneselect!s}; set runs.include")
                )  # fmt: skip
        cursor: sqlite3.Cursor = connection.execute(
            "INSERT OR IGNORE INTO datasets (name, description) VALUES (?, ?)",
            (name, f"from ABR_Datasets.py: {', '.join(entries):s}"),
        )
        dataset_id: int = connection.execute(
            "SELECT dataset_id FROM datasets WHERE name = ?", (name,)
        ).fetchone()[0]
        if cursor.rowcount == 1:  # a new dataset
            connection.execute(
                "INSERT INTO analysis_params (scope, scope_id, invert, min_latency_ms) "
                "VALUES ('dataset', ?, ?, ?)",
                # bug fixed 2026-12-15: minlat is from the start of the trace; times are now
                # measured from the stimulus onset, ABR4_ONSET_MS into the trace (schema 9)
                # (dataset_id, int(settings.invert), settings.minlat),
                (dataset_id, int(settings.invert), round(settings.minlat - ABR4_ONSET_MS, 6)),
            )
        sessions: list[sqlite3.Row] = connection.execute(
            "SELECT session_id, data_directory FROM sessions WHERE data_directory LIKE ?",
            (f"{DATA_SUBDIR:s}/{folder:s}/%",),
        ).fetchall()
        for session in sessions:
            subject_folder: Path = Path(session["data_directory"])
            if subject_folder.parent != Path(DATA_SUBDIR, folder):
                continue
            if settings.nameselect not in subject_folder.name:
                continue
            group: str | None = None
            if len(markers) > 0:
                _, group = abrf.getMarkerStyle(directory=subject_folder, markers=markers)
            connection.execute(
                "INSERT OR IGNORE INTO dataset_members (dataset_id, session_id, group_name) "
                "VALUES (?, ?, ?)",
                (dataset_id, session["session_id"], group),
            )
        n_members: int = connection.execute(
            "SELECT COUNT(*) FROM dataset_members WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()[0]
        if n_members == 0:
            review.append((name, f"no sessions found in {DATA_SUBDIR:s}/{folder:s}"))
    connection.commit()
    return review


def import_folder_datasets(connection: sqlite3.Connection, folder_roots: set[str]) -> int:
    """Create datasets and their members from <dataset>/<group>/<subject> folders.

    For the data roots laid out this way (scan_data.load_folder_roots), each session in a
    subject folder two levels below the root joins the dataset named by the first folder,
    in the group named by the second. Sessions at other depths are not members. As in
    import_datasets, existing datasets and members are left as they are.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    folder_roots : set[str]
        the data root names laid out as <dataset>/<group>/<subject>

    Returns
    -------
    int
        the number of members added
    """
    n_added: int = 0
    for root_name in sorted(folder_roots):
        sessions: list[sqlite3.Row] = connection.execute(
            "SELECT session_id, data_directory FROM sessions WHERE data_root = ?",
            (root_name,),
        ).fetchall()
        for session in sessions:
            parts: tuple[str, ...] = Path(session["data_directory"]).parts
            if len(parts) != 3:
                continue
            dataset, group = parts[0], parts[1]
            cursor: sqlite3.Cursor = connection.execute(
                "INSERT OR IGNORE INTO datasets (name, description) VALUES (?, ?)",
                (dataset, f"from the folders of {root_name:s}"),
            )
            dataset_id: int = connection.execute(
                "SELECT dataset_id FROM datasets WHERE name = ?", (dataset,)
            ).fetchone()[0]
            if cursor.rowcount == 1:  # a new dataset: the speaker distance of every dataset
                connection.execute(
                    "INSERT INTO analysis_params (scope, scope_id, speaker_distance_cm) "
                    "VALUES ('dataset', ?, 5.0)",
                    (dataset_id,),
                )
            cursor = connection.execute(
                "INSERT OR IGNORE INTO dataset_members (dataset_id, session_id, group_name) "
                "VALUES (?, ?, ?)",
                (dataset_id, session["session_id"], group),
            )
            n_added += cursor.rowcount
    connection.commit()
    return n_added


def write_datasets_review(review: list[tuple[str, str]], folder: Path) -> Path | None:
    """Write the dataset notes to a new CSV file.

    Parameters
    ----------
    review : list[tuple[str, str]]
        from import_datasets
    folder : Path
        where to write datasets_review_<YYYYMMDD-HHMMSS>.csv

    Returns
    -------
    Path | None
        the file written, or None if there are no notes (no file is written)
    """
    if len(review) == 0:
        return None
    path: Path = Path(folder, f"datasets_review_{datetime.now():%Y%m%d-%H%M%S}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dataset", "note"])
        writer.writerows(review)
    return path


def main() -> None:
    """Import the datasets from the command line and print what was added."""
    print(f"import_datasets  version {get_version_string():s}")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--db", type=Path, default=DATABASE_FILE, help="database file")
    parser.add_argument(
        "--definitions", type=Path, default=DEFINITIONS_FILE, help="ABR_Datasets.py"
    )
    args: argparse.Namespace = parser.parse_args()
    connection: sqlite3.Connection = open_database(args.db)
    review: list[tuple[str, str]] = import_datasets(connection, load_definitions(args.definitions))
    for row in connection.execute(
        "SELECT d.name, COUNT(m.session_id) AS n, "
        "group_concat(DISTINCT m.group_name) AS groups FROM datasets d "
        "LEFT JOIN dataset_members m USING (dataset_id) GROUP BY d.dataset_id ORDER BY d.name"
    ):
        print(f"  {row['name']:20s} {row['n']:4d} sessions  groups: {row['groups'] or '':s}")
    connection.close()
    review_file: Path | None = write_datasets_review(review, args.db.parent)
    if review_file is not None:
        print(f"datasets to review: {review_file!s}")


if __name__ == "__main__":
    main()
