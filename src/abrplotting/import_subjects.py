"""
Create subjects for scanned sessions, from the subject folder names.

Run after scan_data. Each session without a subject is handled once; sessions that already
have a subject (from an earlier import, or set by hand) are left as they are.

One subject is made for each folder holding original runs (runs.copy_of empty), with the
strain, sex, genotype and cross that catalog_abrs.get_metadata parses from the folder name.
All sessions in that folder share the subject. Folders are not merged by animal identifier:
parsed identifiers are not unique (the same "KO1" labels animals in different cohorts).

A folder whose runs are all copies gets the subject of the folder holding the originals.

Also set from the folder name:

    animal_identifier  the parsed identifier (e.g. "N019", "CBA15", "UJ3"), but left empty
                       when it is a strain or line name (NOT_ANIMAL_IDS, e.g. "NF107"); that
                       name is then the strain, if get_metadata found no other
    age_days           the Pnn age, when the folder holds a single session
    treatments         one row (kind only, no date) when the name gives a treatment

The parsed date is not used: session dates come from the run files.

fill_missing_details fills ages and strains still empty for subjects already imported (e.g.
after a fix to the folder-name parsing), without changing any value already set.

Folders that cannot be parsed, and copy folders whose originals belong to more than one
subject, keep an empty subject and are written to subjects_review_<date-time>.csv beside
the database.

Usage::

    python -m abrplotting.import_subjects [--db FILE]
"""

import argparse
import csv
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from abrplotting.catalog_abrs import get_metadata
from abrplotting.database import DATABASE_FILE, open_database
from abrplotting.scan_data import load_data_roots
from abrplotting.version import get_version_string

# strain and line names that get_metadata can read as an animal identifier; a number after
# the strain (e.g. "CBA15") makes it an identifier
NOT_ANIMAL_IDS: re.Pattern = re.compile(
    r"^(NF107|CBA(/CAJ|/J)?|C57(BL(/6J?)?)?|FVB(/NJ?)?|AI32|BK2|CHR2|MYO10|MY010)$",
    re.IGNORECASE,
)


def import_subjects(
    connection: sqlite3.Connection, root_paths: dict[str, Path]
) -> list[tuple[str, str]]:
    """Create subjects for the sessions that have none, from their folder names.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    root_paths : dict[str, Path]
        data root name -> where it is mounted (from load_data_roots)

    Returns
    -------
    list[tuple[str, str]]
        (data directory, reason) for each folder left without a subject
    """
    review: list[tuple[str, str]] = []
    # folders holding original runs, then copy-only folders, so originals have subjects first
    folders: list[sqlite3.Row] = connection.execute(
        "SELECT s.data_root, s.data_directory, COUNT(DISTINCT s.session_id) AS n_sessions, "
        "SUM(r.copy_of IS NULL) > 0 AS has_originals "
        "FROM sessions s JOIN runs r USING (session_id) WHERE s.subject_id IS NULL "
        "GROUP BY s.data_root, s.data_directory "
        "ORDER BY has_originals DESC, s.data_root, s.data_directory"
    ).fetchall()
    for folder in folders:
        where: tuple[str, str] = (folder["data_root"], folder["data_directory"])
        if folder["has_originals"]:
            try:
                md = get_metadata(
                    Path(folder["data_directory"]).name,
                    filepath=Path(root_paths[folder["data_root"]], folder["data_directory"]),
                )
            except ValueError as err:
                review.append((folder["data_directory"], f"name not parsed: {err!s}"))
                continue
            animal_id: str | None = md.Animal_identifier
            strain: str | None = md.Strain
            if animal_id is not None and NOT_ANIMAL_IDS.match(animal_id) is not None:
                # get_metadata stops at the identifier, so it never read this as the strain
                if strain is None:
                    strain = animal_id
                animal_id = None
            subject_id: int | None = connection.execute(
                "INSERT INTO subjects (animal_identifier, strain, genotype, sex, cross) "
                "VALUES (?, ?, ?, ?, ?)",
                (animal_id, strain, md.Genotype, md.Sex, md.Cross),
            ).lastrowid
            if md.Treatment is not None:
                connection.execute(
                    "INSERT INTO treatments (subject_id, kind) VALUES (?, ?)",
                    (subject_id, md.Treatment),
                )
            age_days: int | None = md.Age if folder["n_sessions"] == 1 else None
            connection.execute(
                "UPDATE sessions SET subject_id = ?, age_days = ? "
                "WHERE data_root = ? AND data_directory = ?",
                (subject_id, age_days, *where),
            )
            continue
        # a copy-only folder: the subjects and ages of the sessions holding the originals
        originals: list[sqlite3.Row] = connection.execute(
            "SELECT DISTINCT os.subject_id, os.age_days FROM sessions s "
            "JOIN runs r USING (session_id) JOIN runs o ON o.run_id = r.copy_of "
            "JOIN sessions os ON os.session_id = o.session_id "
            "WHERE s.data_root = ? AND s.data_directory = ?",
            where,
        ).fetchall()
        subject_ids: set[int | None] = {row["subject_id"] for row in originals}
        if len(subject_ids) != 1 or None in subject_ids:
            reason: str = (
                "originals have no subject"
                if subject_ids == {None}
                else f"originals belong to {len(subject_ids):d} subjects"
            )
            review.append((folder["data_directory"], f"copies only; {reason:s}"))
            continue
        ages: set[int | None] = {row["age_days"] for row in originals}
        connection.execute(
            "UPDATE sessions SET subject_id = ?, age_days = ? "
            "WHERE data_root = ? AND data_directory = ?",
            (subject_ids.pop(), ages.pop() if len(ages) == 1 else None, *where),
        )
    connection.commit()
    return review


def fill_missing_details(connection: sqlite3.Connection, root_paths: dict[str, Path]) -> dict:
    """Fill session ages and subject strains that are empty, from the folder names.

    For subjects already imported, e.g. after a fix to catalog_abrs.get_metadata. Only empty
    values are filled; nothing set (by an import or by hand) is changed. As in
    import_subjects: a folder holding original runs is parsed (its age is used when it holds
    a single session; a strain or line name parsed as the identifier is the strain if no
    other was found), and a folder holding only copies takes the age of the originals'
    sessions.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    root_paths : dict[str, Path]
        data root name -> where it is mounted (from load_data_roots)

    Returns
    -------
    dict
        "ages": sessions given an age; "strains": subjects given a strain
    """
    filled: dict = {"ages": 0, "strains": 0}
    folders: list[sqlite3.Row] = connection.execute(
        "SELECT s.data_root, s.data_directory, MIN(s.subject_id) AS subject_id, "
        "COUNT(DISTINCT s.session_id) AS n_sessions, SUM(r.copy_of IS NULL) > 0 AS has_originals "
        "FROM sessions s JOIN runs r USING (session_id) WHERE s.subject_id IS NOT NULL "
        "GROUP BY s.data_root, s.data_directory "
        "ORDER BY has_originals DESC, s.data_root, s.data_directory"
    ).fetchall()
    for folder in folders:
        where: tuple[str, str] = (folder["data_root"], folder["data_directory"])
        if folder["has_originals"]:
            try:
                md = get_metadata(
                    Path(folder["data_directory"]).name,
                    filepath=Path(root_paths[folder["data_root"]], folder["data_directory"]),
                )
            except ValueError:
                continue
            age_days: int | None = md.Age if folder["n_sessions"] == 1 else None
            strain: str | None = md.Strain
            if md.Animal_identifier is not None and NOT_ANIMAL_IDS.match(md.Animal_identifier):
                strain = strain or md.Animal_identifier
            if strain is not None:
                filled["strains"] += connection.execute(
                    "UPDATE subjects SET strain = ? WHERE subject_id = ? AND strain IS NULL",
                    (strain, folder["subject_id"]),
                ).rowcount
        else:
            ages: set[int | None] = {
                row[0]
                for row in connection.execute(
                    "SELECT DISTINCT os.age_days FROM sessions s JOIN runs r USING (session_id) "
                    "JOIN runs o ON o.run_id = r.copy_of "
                    "JOIN sessions os ON os.session_id = o.session_id "
                    "WHERE s.data_root = ? AND s.data_directory = ?",
                    where,
                )
            }
            age_days = ages.pop() if len(ages) == 1 else None
        if age_days is not None:
            filled["ages"] += connection.execute(
                "UPDATE sessions SET age_days = ? "
                "WHERE data_root = ? AND data_directory = ? AND age_days IS NULL",
                (age_days, *where),
            ).rowcount
    connection.commit()
    return filled


def write_subjects_review(review: list[tuple[str, str]], folder: Path) -> Path | None:
    """Write the folders left without a subject to a new CSV file.

    Parameters
    ----------
    review : list[tuple[str, str]]
        from import_subjects
    folder : Path
        where to write subjects_review_<YYYYMMDD-HHMMSS>.csv

    Returns
    -------
    Path | None
        the file written, or None if every folder has a subject (no file is written)
    """
    if len(review) == 0:
        return None
    path: Path = Path(folder, f"subjects_review_{datetime.now():%Y%m%d-%H%M%S}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["data_directory", "reason"])
        writer.writerows(review)
    return path


def main() -> None:
    """Import subjects from the command line and print what was added."""
    print(f"import_subjects  version {get_version_string():s}")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--db", type=Path, default=DATABASE_FILE, help="database file")
    args: argparse.Namespace = parser.parse_args()
    connection: sqlite3.Connection = open_database(args.db)
    n_before: int = connection.execute("SELECT COUNT(*) FROM subjects").fetchone()[0]
    review: list[tuple[str, str]] = import_subjects(connection, load_data_roots())
    n_added: int = connection.execute("SELECT COUNT(*) FROM subjects").fetchone()[0] - n_before
    filled: dict = fill_missing_details(connection, load_data_roots())
    connection.close()
    print(f"added {n_added:d} subjects; {len(review):d} folders left without a subject")
    print(f"filled {filled['ages']:d} empty session ages and {filled['strains']:d} empty strains")
    review_file: Path | None = write_subjects_review(review, args.db.parent)
    if review_file is not None:
        print(f"folders to review: {review_file!s}")


if __name__ == "__main__":
    main()
