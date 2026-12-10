"""
Import groups, treatments and outliers from the experiments' coding sheets.

Run after import_cfg. CODING_SHEETS names the coding sheet for each dataset. Rows are
matched to the dataset's members by the animal identifier (sheet column "Subject", ignoring
case). The sheets are only read.

For a member found in the sheet:

    group_name   the sheet's "Group", replacing the group from ABR_Datasets.py markers (the
                 strain and genotype stay on the subject). A row without a Group gives
                 UNKNOWN_GROUP until the group is otherwise determined.
    treatments   a "noise exposure" row with the date (NE_Date) and level (SPL, dB), where
                 the sheet has them and SPL is not 0
    exclude      set when the sheet's "outlier" is "yes" (reason "outlier (coding sheet)"),
                 unless the member is already excluded for another reason

A member not in the sheet keeps its group, except in datasets listed in FOLDER_GROUPS,
where the group is derived from the folder name. A sheet ID given two different groups is
not used.

Each dataset is imported once (its description records the source), so later edits are
kept. Members not in the sheet, sheet rows matching no member, and conflicts are written
to coding_review_<date-time>.csv.

Usage::

    python -m abrplotting.import_coding [--db FILE] [--cfg-root FOLDER]
"""

import argparse
import csv
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from abrplotting.database import DATABASE_FILE, open_database
from abrplotting.import_cfg import CFG_ROOT
from abrplotting.scan_data import load_data_roots
from abrplotting.version import get_version_string

# dataset -> (data root name, or "" for CFG_ROOT; the file under it; the sheet)
CODING_SHEETS: dict[str, tuple[str, str, str]] = {
    "Reggie_CBA_Age": (
        "manislab_data3",
        "Edwards_Reginald/RE_datasets/CBA_Age/CBA_Age_Coding.xlsx",
        "codes",
    ),
    "Reggie_NIHL": (
        "manislab_data3",
        "Edwards_Reginald/RE_datasets/GlyT2_EGFP_NIHL/GlyT2_NIHL_Coding.xlsx",
        "coding",
    ),
    "Tessa_BNE": (
        "",
        "mrk-nf107-data/datasets/NF107Ai32_NIHL/NF107Ai32_NoiseExposure_Code.xlsx",
        "SubjectData",
    ),
}
UNKNOWN_GROUP: str = "unknown"
OUTLIER_REASON: str = "outlier (coding sheet)"
# dataset -> [(pattern at the end of the folder name, group)], for members not in the sheet.
# Reggie_NIHL: "NE2wks115" is the sheet's "NE115" (all 26 coded members agree, 2026-12-10);
# "NE3days115" has no sheet group, so it keeps its own name.
FOLDER_GROUPS: dict[str, list[tuple[str, str]]] = {
    "Reggie_NIHL": [
        (r"_NE2wks(\d+)$", r"NE\1"),
        (r"_(NE3days\d+)$", r"\1"),
        (r"_(Sham)$", r"\1"),
    ],
}


def import_coding(
    connection: sqlite3.Connection, dataset: str, sheet: pd.DataFrame, source: str
) -> list[tuple[str, str]]:
    """Import one dataset's coding sheet.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    dataset : str
        the dataset name
    sheet : pd.DataFrame
        the coding sheet, with at least the columns "Subject" and "Group"
    source : str
        the sheet's file and name, recorded in the dataset's description

    Returns
    -------
    list[tuple[str, str]]
        (dataset, note) for what needs a look
    """
    row: sqlite3.Row | None = connection.execute(
        "SELECT dataset_id, description FROM datasets WHERE name = ?", (dataset,)
    ).fetchone()
    if row is None:
        return [(dataset, "not in the database; run import_datasets first")]
    marker: str = f"coding from {source:s}"
    if marker in (row["description"] or ""):
        return [(dataset, f"already imported from {source:s}; skipped")]
    dataset_id: int = row["dataset_id"]
    review: list[tuple[str, str]] = []

    # sheet rows by animal identifier; an ID with two different groups is not used
    coded: dict[str, pd.Series] = {}
    sheet = sheet[sheet["Subject"].notna()]
    for animal_id, rows in sheet.groupby(sheet["Subject"].astype(str).str.strip().str.upper()):
        groups: set[str] = set(rows["Group"].dropna().astype(str))
        if len(groups) > 1:
            review.append((dataset, f"{animal_id:s} has groups {sorted(groups)!s}; not used"))
            continue
        coded[animal_id] = rows.iloc[0]

    members: list[sqlite3.Row] = connection.execute(
        "SELECT m.session_id, m.exclude, s.data_directory, s.subject_id, "
        "UPPER(j.animal_identifier) AS animal_id FROM dataset_members m "
        "JOIN sessions s USING (session_id) LEFT JOIN subjects j USING (subject_id) "
        "WHERE m.dataset_id = ? ORDER BY s.data_directory, s.date",
        (dataset_id,),
    ).fetchall()
    found: set[str] = set()
    treated: set[int] = set()
    for member in members:
        folder: str = Path(member["data_directory"]).name
        where: tuple[int, int] = (dataset_id, member["session_id"])
        if member["animal_id"] not in coded:
            group: str | None = None
            for pattern, replacement in FOLDER_GROUPS.get(dataset, []):
                if (m := re.search(pattern, folder)) is not None:
                    group = m.expand(replacement)
                    break
            if group is not None:
                connection.execute(
                    "UPDATE dataset_members SET group_name = ? "
                    "WHERE dataset_id = ? AND session_id = ?",
                    (group, *where),
                )
            note: str = f"group {group:s} from the folder name" if group else "group kept"
            review.append((dataset, f"{folder:s} not in the coding sheet; {note:s}"))
            continue
        found.add(member["animal_id"])
        entry: pd.Series = coded[member["animal_id"]]
        group = UNKNOWN_GROUP if pd.isna(entry["Group"]) else str(entry["Group"])
        connection.execute(
            "UPDATE dataset_members SET group_name = ? WHERE dataset_id = ? AND session_id = ?",
            (group, *where),
        )
        if str(entry.get("outlier", "")).strip().lower() == "yes" and not member["exclude"]:
            connection.execute(
                "UPDATE dataset_members SET exclude = 1, exclude_reason = ? "
                "WHERE dataset_id = ? AND session_id = ?",
                (OUTLIER_REASON, *where),
            )
        level: float | None = None if pd.isna(entry.get("SPL")) else float(entry["SPL"])
        ne_date: object = entry.get("NE_Date")  # text "YYYY.MM.DD", or a date read by Excel
        exposed: pd.Timestamp = (
            ne_date
            if isinstance(ne_date, pd.Timestamp)
            else pd.to_datetime(str(ne_date), format="%Y.%m.%d", errors="coerce")
        )
        if (level or not pd.isna(exposed)) and member["subject_id"] not in treated:
            connection.execute(
                "INSERT INTO treatments (subject_id, kind, date, level_db, notes) "
                "VALUES (?, 'noise exposure', ?, ?, ?)",
                (
                    member["subject_id"],
                    None if pd.isna(exposed) else exposed.date().isoformat(),
                    level,
                    marker,
                ),
            )
            treated.add(member["subject_id"])
    for animal_id in sorted(set(coded) - found):
        review.append((dataset, f"coding sheet row {animal_id:s} matches no member"))

    connection.execute(
        "UPDATE datasets SET description = COALESCE(description || '; ', '') || ? "
        "WHERE dataset_id = ?",
        (marker, dataset_id),
    )
    connection.commit()
    return review


def write_coding_review(review: list[tuple[str, str]], folder: Path) -> Path | None:
    """Write the import notes to a new CSV file.

    Parameters
    ----------
    review : list[tuple[str, str]]
        from import_coding
    folder : Path
        where to write coding_review_<YYYYMMDD-HHMMSS>.csv

    Returns
    -------
    Path | None
        the file written, or None if there are no notes (no file is written)
    """
    if len(review) == 0:
        return None
    path: Path = Path(folder, f"coding_review_{datetime.now():%Y%m%d-%H%M%S}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dataset", "note"])
        writer.writerows(review)
    return path


def main() -> None:
    """Import the coding sheets from the command line and print what was done."""
    print(f"import_coding  version {get_version_string():s}")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--db", type=Path, default=DATABASE_FILE, help="database file")
    parser.add_argument("--cfg-root", type=Path, default=CFG_ROOT, help="folder of the repos")
    args: argparse.Namespace = parser.parse_args()
    root_paths: dict[str, Path] = load_data_roots()
    connection: sqlite3.Connection = open_database(args.db)
    review: list[tuple[str, str]] = []
    for dataset, (root_name, file, sheet_name) in CODING_SHEETS.items():
        path: Path = Path(root_paths[root_name] if root_name else args.cfg_root, file)
        sheet: pd.DataFrame = pd.read_excel(path, sheet_name=sheet_name)
        notes: list[tuple[str, str]] = import_coding(
            connection, dataset, sheet, f"{Path(file).name:s}:{sheet_name:s}"
        )
        print(f"  {dataset:s} <- {Path(file).name:s}:{sheet_name:s} ({len(notes):d} notes)")
        review.extend(notes)
    for row in connection.execute(
        "SELECT d.name, m.group_name, COUNT(*) AS n, SUM(m.exclude) AS excluded "
        "FROM dataset_members m JOIN datasets d USING (dataset_id) WHERE d.name IN "
        f"({', '.join('?' * len(CODING_SHEETS)):s}) GROUP BY d.name, m.group_name",
        list(CODING_SHEETS),
    ):
        print(f"    {row['name']:16s} {row['group_name']!s:12s} {row['n']:4d}  excluded {row[3]:d}")
    connection.close()
    review_file: Path | None = write_coding_review(review, args.db.parent)
    if review_file is not None:
        print(f"notes to review: {review_file!s}")


if __name__ == "__main__":
    main()
