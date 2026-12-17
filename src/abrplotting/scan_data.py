"""
Scan a data root for ABR runs and add new sessions and runs to the catalog database.

Every folder under the scanned directory is a candidate subject folder; its runs are found
with pyabr3.readers.find_runs, which also reads its Click, Tone(s) and Interleaved_plateau*
subfolders (so those are not scanned again as subject folders). Each subject folder and
recording date is one session.

A scan only adds: sessions and runs already in the database are left as they are, so
entries edited by hand are never overwritten. Subjects are not created here, since subject
identity is settled when the catalog is imported; sessions.subject_id stays empty.

Folders that cannot be read are listed in the summary rather than stopping the scan.

The same ABR4 run (identified by its date and time) is often found in several folders: an
experiment folder holding a copy from another experiment, or an older layout left beside the
reorganized one. After a scan, resolve_copies picks one original for each such run and marks
the others as copies of it (runs.copy_of, runs.copy_check). Nothing is removed from disk.
Runs whose copies need a look are written to copies_review_<date-time>.csv beside the
database (a new file for each scan, so earlier lists are kept).

Usage::

    python -m abrplotting.scan_data [--root manislab_data3] [--subdir abr_data] [--db FILE]
"""

import argparse
import csv
import hashlib
import os
import re
import socket
import sqlite3
import tomllib
from datetime import datetime
from pathlib import Path

from pyabr3.readers import Run, find_runs
from pyabr3.readers import abr_regexs as REX
from pyabr3.readers.runs import is_run_folder

from abrplotting.database import DATABASE_FILE, open_database
from abrplotting.version import get_version_string

DATA_ROOTS_FILE: Path = Path(__file__).resolve().parents[2] / "config" / "data_roots.toml"

# parts of a path (lower case) marking a staging area or an older copy, not organized data
COPY_FOLDER_NAMES: tuple[str, ...] = (
    "old organization",
    "backed up",
    "not organized",
    "unfiled",
    "abrstransfer",
)
# the rules choosing the original among copies, in the order they are applied
COPY_RULES: tuple[str, ...] = ("readable", "folder name", "subject ID", "path order")


def load_data_roots(path: Path = DATA_ROOTS_FILE, computer: str | None = None) -> dict[str, Path]:
    """Read where each named data root is mounted on this computer.

    Parameters
    ----------
    path : Path, optional
        the data roots file, by default DATA_ROOTS_FILE
    computer : str | None, optional
        computer name, by default this computer's host name without its domain

    Returns
    -------
    dict[str, Path]
        data root name -> mount point

    Raises
    ------
    KeyError
        if the file has no data roots for the computer
    """
    if computer is None:
        computer = socket.gethostname().split(".")[0]
    with open(path, "rb") as fh:
        config: dict = tomllib.load(fh)
    if computer not in config:
        raise KeyError(f"{path!s} has no [{computer:s}.data_roots] table")
    return {name: Path(mount) for name, mount in config[computer]["data_roots"].items()}


def load_results_root(path: Path = DATA_ROOTS_FILE, computer: str | None = None) -> Path:
    """Read where analysis results are written on this computer (one folder per dataset).

    Parameters
    ----------
    path : Path, optional
        the data roots file, by default DATA_ROOTS_FILE
    computer : str | None, optional
        computer name, by default this computer's host name without its domain

    Returns
    -------
    Path
        the results root, from "results_root" in the computer's table

    Raises
    ------
    KeyError
        if the computer's table has no results_root
    """
    if computer is None:
        computer = socket.gethostname().split(".")[0]
    with open(path, "rb") as fh:
        config: dict = tomllib.load(fh)
    if "results_root" not in config.get(computer, {}):
        raise KeyError(f'{path!s}: add results_root = "<folder>" to the [{computer:s}] table')
    return Path(config[computer]["results_root"])


def load_folder_roots(path: Path = DATA_ROOTS_FILE, computer: str | None = None) -> set[str]:
    """Read which data roots hold <dataset>/<group>/<subject> folders on this computer.

    Such a root is scanned from its mount point (not abr_data), and its datasets and groups
    are the folder names (import_datasets.import_folder_datasets).

    Parameters
    ----------
    path : Path, optional
        the data roots file, by default DATA_ROOTS_FILE
    computer : str | None, optional
        computer name, by default this computer's host name without its domain

    Returns
    -------
    set[str]
        the data root names in "folder_roots" in the computer's table (empty if none)
    """
    if computer is None:
        computer = socket.gethostname().split(".")[0]
    with open(path, "rb") as fh:
        config: dict = tomllib.load(fh)
    return set(config.get(computer, {}).get("folder_roots", []))


def add_runs(
    connection: sqlite3.Connection, root_name: str, root_path: Path, subject_folder: Path,
    runs: list[Run],
) -> tuple[int, int]:  # fmt: skip
    """Add the sessions and runs of one subject folder, skipping those already present.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    root_name : str
        name of the data root, e.g. "manislab_data3"
    root_path : Path
        where the data root is mounted
    subject_folder : Path
        the folder the runs were found in
    runs : list[Run]
        the runs, from find_runs(subject_folder)

    Returns
    -------
    tuple[int, int]
        the number of sessions and of runs added
    """
    data_directory: str = subject_folder.relative_to(root_path).as_posix()
    n_sessions: int = 0
    n_runs: int = 0
    for run in runs:
        session_date: str = run.date.isoformat()
        cursor: sqlite3.Cursor = connection.execute(
            "INSERT OR IGNORE INTO sessions (date, data_root, data_directory) VALUES (?, ?, ?)",
            (session_date, root_name, data_directory),
        )
        n_sessions += cursor.rowcount
        session_id: int = connection.execute(
            "SELECT session_id FROM sessions WHERE data_root = ? AND data_directory = ? "
            "AND date = ?",
            (root_name, data_directory, session_date),
        ).fetchone()[0]
        folder: str = run.folder.relative_to(subject_folder).as_posix()
        cursor = connection.execute(
            "INSERT OR IGNORE INTO runs (session_id, run_name, stimulus, program, folder, "
            "sample_rate_hz) VALUES (?, ?, ?, ?, ?, ?)",
            (
                session_id, run.run_id, run.stimulus, run.datatype,
                "" if folder == "." else folder, run.sample_rate,
            ),
        )  # fmt: skip
        n_runs += cursor.rowcount
    return n_sessions, n_runs


def scan_root(
    connection: sqlite3.Connection, root_name: str, root_path: Path, subdir: str = ""
) -> dict:
    """Scan one directory of a data root and add its new sessions and runs.

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    root_name : str
        name of the data root, e.g. "manislab_data3"
    root_path : Path
        where the data root is mounted
    subdir : str, optional
        the directory under the root to scan, e.g. "abr_data"; by default the whole root

    Returns
    -------
    dict
        "folders": subject folders with runs, "sessions" and "runs": the numbers added,
        "problems": list of (folder, error message) for folders that could not be read

    Raises
    ------
    FileNotFoundError
        if the directory to scan does not exist (os.walk would find nothing, silently)
    """
    summary: dict = {"folders": 0, "sessions": 0, "runs": 0, "problems": []}
    scan_folder: Path = Path(root_path, subdir)
    if not scan_folder.is_dir():
        raise FileNotFoundError(f"{root_name:s}: folder to scan not found: {scan_folder!s}")
    for dirpath, dirnames, _ in os.walk(scan_folder):
        # run folders are read with their subject folder; hidden folders are not data
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and not is_run_folder(d))
        subject_folder: Path = Path(dirpath)
        try:
            runs: list[Run] = find_runs(subject_folder)
        except (OSError, ValueError) as err:
            summary["problems"].append((subject_folder.relative_to(root_path).as_posix(), str(err)))
            continue
        if len(runs) == 0:
            continue
        n_sessions, n_runs = add_runs(connection, root_name, root_path, subject_folder, runs)
        summary["folders"] += 1
        summary["sessions"] += n_sessions
        summary["runs"] += n_runs
    connection.commit()
    return summary


def run_fingerprint(folder: Path, run_name: str) -> dict[str, str]:
    """List the files of one ABR4 run in a folder, with a hash of each file's contents.

    Parameters
    ----------
    folder : Path
        the folder holding the run's files
    run_name : str
        the run's date and time, e.g. "20230124-1145"

    Returns
    -------
    dict[str, str]
        file name -> MD5 hash of its contents
    """
    run_file: re.Pattern = re.compile(rf"^{re.escape(run_name)}[-.]")
    return {
        p.name: hashlib.md5(p.read_bytes()).hexdigest()
        for p in sorted(folder.iterdir())
        if p.is_file() and run_file.match(p.name)
    }


def resolve_copies(connection: sqlite3.Connection, root_paths: dict[str, Path]) -> list[dict]:
    """Mark ABR4 runs found in more than one folder as one original and its copies.

    Only runs not yet compared (copy_check empty) are changed. When a run already has an
    original, from an earlier scan or chosen by hand, new copies are compared to it.
    Otherwise the original is chosen by these rules (COPY_RULES), in order:

    1. readable: it has the files needed to read it (-n, -p and -SPL; also -kHz for tones)
    2. folder name: its path has none of COPY_FOLDER_NAMES
    3. subject ID: its subject folder name gives a subject ID (the newer layout)
    4. path order: the first path

    Parameters
    ----------
    connection : sqlite3.Connection
        the catalog database
    root_paths : dict[str, Path]
        data root name -> where it is mounted (from load_data_roots)

    Returns
    -------
    list[dict]
        one per run changed: "run_name", "original" (its path relative to the data root),
        "decided_by" (the rule, or "earlier scan"), and "copies": list of
        (path, copy_check) for the copies marked in this call
    """
    run_names: list[str] = [
        row[0]
        for row in connection.execute(
            "SELECT run_name FROM runs WHERE program = 'ABR4' GROUP BY run_name "
            "HAVING COUNT(*) > 1 AND SUM(copy_check IS NULL) > 0 ORDER BY run_name"
        )
    ]
    resolved: list[dict] = []
    for run_name in run_names:
        rows: list[sqlite3.Row] = connection.execute(
            "SELECT r.run_id, r.stimulus, r.folder, r.copy_check, s.data_root, s.data_directory "
            "FROM runs r JOIN sessions s USING (session_id) "
            "WHERE r.program = 'ABR4' AND r.run_name = ?",
            (run_name,),
        ).fetchall()
        paths: dict[int, Path] = {
            row["run_id"]: Path(row["data_directory"], row["folder"]) for row in rows
        }
        prints: dict[int, dict[str, str]] = {
            row["run_id"]: run_fingerprint(
                Path(root_paths[row["data_root"]], paths[row["run_id"]]), run_name
            )
            for row in rows
        }
        originals: list[int] = [row["run_id"] for row in rows if row["copy_check"] == "original"]
        if len(originals) > 0:
            original: int = originals[0]
            decided_by: str = "earlier scan"
        else:
            # rank by COPY_RULES; False sorts first, so each entry is True when the rule fails
            ranks: dict[int, tuple[bool, bool, bool, str]] = {}
            for row in rows:
                names: set[str] = {name.lower() for name in prints[row["run_id"]]}
                needed: list[str] = [f"{run_name}-spl.txt"]
                if row["stimulus"] == "tone":
                    needed.append(f"{run_name}-khz.txt")
                readable: bool = (
                    all(name in names for name in needed)
                    and any(name.startswith(f"{run_name}-n") for name in names)
                    and any(name.startswith(f"{run_name}-p") for name in names)
                )
                path: str = paths[row["run_id"]].as_posix()
                ranks[row["run_id"]] = (
                    not readable,
                    any(word in path.lower() for word in COPY_FOLDER_NAMES),
                    REX.re_subject.match(Path(row["data_directory"]).name) is None,
                    path,
                )
            order: list[int] = sorted(ranks, key=lambda run_id: ranks[run_id])
            original = order[0]
            best, runner_up = ranks[order[0]], ranks[order[1]]
            decided_by = COPY_RULES[
                next((i for i in range(3) if best[i] != runner_up[i]), len(COPY_RULES) - 1)
            ]
            connection.execute(
                "UPDATE runs SET copy_check = 'original' WHERE run_id = ?", (original,)
            )
        copies: list[tuple[str, str]] = []
        for row in rows:
            if row["run_id"] == original or row["copy_check"] is not None:
                continue
            copy_print: dict[str, str] = prints[row["run_id"]]
            original_print: dict[str, str] = prints[original]
            if copy_print == original_print:
                copy_check: str = "identical"
            elif all(
                copy_print[n] == original_print[n] for n in copy_print.keys() & original_print
            ):
                copy_check = "different file sets"
            else:
                copy_check = "content differs"
            connection.execute(
                "UPDATE runs SET copy_of = ?, copy_check = ? WHERE run_id = ?",
                (original, copy_check, row["run_id"]),
            )
            copies.append((paths[row["run_id"]].as_posix(), copy_check))
        resolved.append(
            {
                "run_name": run_name,
                "original": paths[original].as_posix(),
                "decided_by": decided_by,
                "copies": copies,
            }
        )
    connection.commit()
    return resolved


def write_copies_review(resolved: list[dict], folder: Path) -> Path | None:
    """Write the runs whose copies need a look to a new CSV file, one row per copy.

    A run is listed when any of its copies is not identical to its original. Runs whose
    copies are all identical are not listed, even when the original was chosen only by path
    order: identical files give the same analysis whichever copy is the original.

    Parameters
    ----------
    resolved : list[dict]
        from resolve_copies
    folder : Path
        where to write copies_review_<YYYYMMDD-HHMMSS>.csv

    Returns
    -------
    Path | None
        the file written, or None if no run needs a look (no file is written)
    """
    review: list[dict] = [
        group for group in resolved if any(check != "identical" for _, check in group["copies"])
    ]
    if len(review) == 0:
        return None
    path: Path = Path(folder, f"copies_review_{datetime.now():%Y%m%d-%H%M%S}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["run_name", "decided_by", "original", "copy", "copy_check"])
        for group in review:
            for copy_path, check in group["copies"]:
                writer.writerow(
                    [group["run_name"], group["decided_by"], group["original"], copy_path, check]
                )
    return path


def main() -> None:
    """Scan a data root from the command line and print what was added."""
    print(f"scan_data  version {get_version_string():s}")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--root", default="manislab_data3", help="data root name")
    parser.add_argument("--subdir", default="abr_data", help="directory under the root")
    parser.add_argument("--db", type=Path, default=DATABASE_FILE, help="database file")
    args: argparse.Namespace = parser.parse_args()
    root_paths: dict[str, Path] = load_data_roots()
    connection: sqlite3.Connection = open_database(args.db)
    summary: dict = scan_root(connection, args.root, root_paths[args.root], args.subdir)
    resolved: list[dict] = resolve_copies(connection, root_paths)
    connection.close()
    print(
        f"{summary['folders']:d} subject folders with runs; added {summary['sessions']:d} "
        f"sessions and {summary['runs']:d} runs to {args.db!s}"
    )
    for folder, message in summary["problems"]:
        print(f"  not read: {folder:s}: {message:s}")
    n_copies: int = sum(len(group["copies"]) for group in resolved)
    n_different: int = sum(
        check != "identical" for group in resolved for _, check in group["copies"]
    )
    print(
        f"{len(resolved):d} runs found in more than one folder; marked {n_copies:d} copies "
        f"({n_different:d} not identical to their original)"
    )
    review_file: Path | None = write_copies_review(resolved, args.db.parent)
    if review_file is not None:
        print(f"copies to review: {review_file!s}")


if __name__ == "__main__":
    main()
