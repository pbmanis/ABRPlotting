"""Tests for scanning a data root into the catalog database (abrplotting.scan_data).

The data root is a small synthetic tree with empty files: find_runs works from file names.
"""

import csv
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from abrplotting.database import open_database
from abrplotting.scan_data import (
    load_data_roots,
    load_folder_roots,
    resolve_copies,
    scan_root,
    write_copies_review,
)

ROOT_NAME: str = "test_root"

# file paths under <root>/abr_data
FILES: list[str] = [
    # Reggie layout: ABR4 clicks in Click/, ABR4 tones in Tone/, pyabr3 tones, two dates
    "Reggie_CBA_Age/CBA_F_N019_p269_NT/Click/20250319-1222-n.txt",
    "Reggie_CBA_Age/CBA_F_N019_p269_NT/Click/20250319-1222-p.txt",
    "Reggie_CBA_Age/CBA_F_N019_p269_NT/Click/20250319-1222-SPL.txt",
    "Reggie_CBA_Age/CBA_F_N019_p269_NT/Tone/20250320-0900-n-16000.000.txt",
    "Reggie_CBA_Age/CBA_F_N019_p269_NT/Interleaved_plateau/2025-03-19_interleaved_plateau_000_000.p",
    "Reggie_CBA_Age/CBA_F_N019_p269_NT/Interleaved_plateau/2025-03-19_interleaved_plateau_000_001.p",
    "Reggie_CBA_Age/CBA_F_N019_p269_NT/Interleaved_plateau_High/2025-03-19_interleaved_plateau_000_000.p",
    # older layout: clicks and tones in the subject folder, no parseable subject ID
    "Tessa_CBA/01-09-2018_ABR_P56_F_CBA/20180109-1412-n.txt",
    "Tessa_CBA/01-09-2018_ABR_P56_F_CBA/20180109-1423-n-4000.000.txt",
    # not data
    "Tessa_CBA/.hidden/20180109-1500-n.txt",
    "Tessa_CBA/notes.txt",
]


@pytest.fixture
def scanned(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, Path, dict]]:
    """Build the tree, scan it into a new database, and return (connection, root, summary)."""
    root: Path = tmp_path / "root"
    for name in FILES:
        Path(root, "abr_data", name).parent.mkdir(parents=True, exist_ok=True)
        Path(root, "abr_data", name).touch()
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    summary: dict = scan_root(connection, ROOT_NAME, root, "abr_data")
    yield connection, root, summary
    connection.close()


def runs_table(connection: sqlite3.Connection) -> list[tuple]:
    """All runs as (data_directory, date, folder, run_name, stimulus, program, rate)."""
    return [
        tuple(row)
        for row in connection.execute(
            "SELECT s.data_directory, s.date, r.folder, r.run_name, r.stimulus, r.program, "
            "r.sample_rate_hz FROM runs r JOIN sessions s USING (session_id) "
            "ORDER BY s.data_directory, s.date, r.folder, r.run_name"
        )
    ]


def test_scan_finds_all_runs(scanned: tuple[sqlite3.Connection, Path, dict]) -> None:
    """Every run in both layouts is recorded once, with its folder, program and rate."""
    connection, _, summary = scanned
    n019: str = "abr_data/Reggie_CBA_Age/CBA_F_N019_p269_NT"
    tessa: str = "abr_data/Tessa_CBA/01-09-2018_ABR_P56_F_CBA"
    assert runs_table(connection) == [
        (n019, "2025-03-19", "Click", "20250319-1222", "click", "ABR4", 50000.0),
        (n019, "2025-03-19", "Interleaved_plateau", "2025-03-19_000", "interleaved_plateau",
         "pyabr3", None),
        (n019, "2025-03-19", "Interleaved_plateau_High", "2025-03-19_000", "interleaved_plateau",
         "pyabr3", None),
        (n019, "2025-03-20", "Tone", "20250320-0900", "tone", "ABR4", 50000.0),
        (tessa, "2018-01-09", "", "20180109-1412", "click", "ABR4", 100000.0),
        (tessa, "2018-01-09", "", "20180109-1423", "tone", "ABR4", 100000.0),
    ]  # fmt: skip
    assert summary == {"folders": 2, "sessions": 3, "runs": 6, "problems": []}


def test_sessions_have_no_subject_yet(scanned: tuple[sqlite3.Connection, Path, dict]) -> None:
    """Subjects are linked when the catalog is imported, not by the scan."""
    connection, _, _ = scanned
    assert (
        connection.execute("SELECT COUNT(*) FROM sessions WHERE subject_id IS NULL").fetchone()[0]
        == 3
    )


def test_rescan_adds_nothing(scanned: tuple[sqlite3.Connection, Path, dict]) -> None:
    """A second scan finds the same runs and leaves the database unchanged."""
    connection, root, _ = scanned
    connection.execute("UPDATE runs SET include = 0 WHERE run_name = '20180109-1412'")
    summary: dict = scan_root(connection, ROOT_NAME, root, "abr_data")
    assert (summary["sessions"], summary["runs"]) == (0, 0)
    assert (
        connection.execute("SELECT include FROM runs WHERE run_name = '20180109-1412'").fetchone()[
            0
        ]
        == 0
    )


def test_rescan_adds_new_run(scanned: tuple[sqlite3.Connection, Path, dict]) -> None:
    """A run recorded after the first scan is added to its existing session."""
    connection, root, _ = scanned
    Path(root, "abr_data", "Tessa_CBA/01-09-2018_ABR_P56_F_CBA/20180109-1500-n.txt").touch()
    summary: dict = scan_root(connection, ROOT_NAME, root, "abr_data")
    assert (summary["sessions"], summary["runs"]) == (0, 1)


def test_load_data_roots(tmp_path: Path) -> None:
    """Data roots are read for the named computer; an unknown computer is an error."""
    path: Path = tmp_path / "data_roots.toml"
    path.write_text('[Lytle2.data_roots]\nmanislab_data3 = "/Volumes/Pegasus_004/ManisLab_Data3"\n')
    assert load_data_roots(path, "Lytle2") == {
        "manislab_data3": Path("/Volumes/Pegasus_004/ManisLab_Data3")
    }
    with pytest.raises(KeyError, match="Tamalpais"):
        load_data_roots(path, "Tamalpais")


def test_load_folder_roots(tmp_path: Path) -> None:
    """Folder roots are read for the named computer; none when the key or table is missing."""
    path: Path = tmp_path / "data_roots.toml"
    path.write_text(
        '[Lytle2.data_roots]\nmanislab_data3 = "/Volumes/Pegasus_004/ManisLab_Data3"\n'
        '[WinPC]\nfolder_roots = ["abr_core_data"]\n'
        '[WinPC.data_roots]\nabr_core_data = "D:/abr_core_data"\n'
    )
    assert load_folder_roots(path, "WinPC") == {"abr_core_data"}
    assert load_folder_roots(path, "Lytle2") == set()
    assert load_folder_roots(path, "Tamalpais") == set()


def test_scan_missing_folder_is_an_error(tmp_path: Path) -> None:
    """A folder to scan that does not exist is reported, not scanned as empty."""
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    with pytest.raises(FileNotFoundError, match="abr_data"):
        scan_root(connection, ROOT_NAME, tmp_path / "root", "abr_data")
    connection.close()


# copies of ABR4 runs: (file path under <root>/abr_data, contents). By default a file's
# contents are its name, so copies with the same file names are identical.
REGGIE: str = "Reggie_CBA_Age"
COPY_FILES: list[tuple[str, str | None]] = [
    # identical click copy in Old Organization: the organized folder wins on folder name
    (f"{REGGIE}/CBA_F_N000_p18_NT/Click/20230124-1145-n.txt", None),
    (f"{REGGIE}/CBA_F_N000_p18_NT/Click/20230124-1145-p.txt", None),
    (f"{REGGIE}/CBA_F_N000_p18_NT/Click/20230124-1145-SPL.txt", None),
    (f"{REGGIE}/Old Organization/CBA_F_p18/20230124-1145-n.txt", None),
    (f"{REGGIE}/Old Organization/CBA_F_p18/20230124-1145-p.txt", None),
    (f"{REGGIE}/Old Organization/CBA_F_p18/20230124-1145-SPL.txt", None),
    # tone run whose organized copy has no SPL file: the Old Organization copy is readable
    (f"{REGGIE}/CBA_M_N010_p75_NT/Tone/20240312-1157-n-16000.000.txt", None),
    (f"{REGGIE}/CBA_M_N010_p75_NT/Tone/20240312-1157-p-16000.000.txt", None),
    (f"{REGGIE}/CBA_M_N010_p75_NT/Tone/20240312-1157-kHz.txt", None),
    (f"{REGGIE}/Old Organization/CBA_M_p75/20240312-1157-n-16000.000.txt", None),
    (f"{REGGIE}/Old Organization/CBA_M_p75/20240312-1157-p-16000.000.txt", None),
    (f"{REGGIE}/Old Organization/CBA_M_p75/20240312-1157-kHz.txt", None),
    (f"{REGGIE}/Old Organization/CBA_M_p75/20240312-1157-SPL.txt", None),
    # older layout beside the reorganized one, one file differing: the subject ID decides
    ("Ruilis ABRs/11-13-2007-CBA15-P16-F/20071113-1056-n.txt", "old n"),
    ("Ruilis ABRs/11-13-2007-CBA15-P16-F/20071113-1056-p.txt", None),
    ("Ruilis ABRs/11-13-2007-CBA15-P16-F/20071113-1056-SPL.txt", None),
    ("Ruilis ABRs/CBA_F_R015_P16_NT_CBA15/Click/20071113-1056-n.txt", None),
    ("Ruilis ABRs/CBA_F_R015_P16_NT_CBA15/Click/20071113-1056-p.txt", None),
    ("Ruilis ABRs/CBA_F_R015_P16_NT_CBA15/Click/20071113-1056-SPL.txt", None),
    # the same recording in two experiments, nothing to choose between: path order
    ("Tessa_CBA/05-19-2016_ABR_P59_M_Unexposed/20160519-1231-n.txt", None),
    ("Tessa_CBA/05-19-2016_ABR_P59_M_Unexposed/20160519-1231-p.txt", None),
    ("Tessa_CBA/05-19-2016_ABR_P59_M_Unexposed/20160519-1231-SPL.txt", None),
    ("Tessa_CBA_NoiseExposed/05-19-2016_ABR_P59_M_Unexposed/20160519-1231-n.txt", None),
    ("Tessa_CBA_NoiseExposed/05-19-2016_ABR_P59_M_Unexposed/20160519-1231-p.txt", None),
    ("Tessa_CBA_NoiseExposed/05-19-2016_ABR_P59_M_Unexposed/20160519-1231-SPL.txt", None),
    # a run found once is not a copy
    ("Tessa_CBA/01-09-2018_ABR_P56_F_CBA/20180109-1412-n.txt", None),
]


def write_files(root: Path, files: list[tuple[str, str | None]]) -> None:
    """Write the files under <root>/abr_data."""
    for name, contents in files:
        path: Path = Path(root, "abr_data", name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name if contents is None else contents)


@pytest.fixture
def copies(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, Path, list[dict]]]:
    """Scan COPY_FILES and resolve the copies; return (connection, root, resolved)."""
    root: Path = tmp_path / "root"
    write_files(root, COPY_FILES)
    connection: sqlite3.Connection = open_database(tmp_path / "test.sqlite")
    scan_root(connection, ROOT_NAME, root, "abr_data")
    resolved: list[dict] = resolve_copies(connection, {ROOT_NAME: root})
    yield connection, root, resolved
    connection.close()


def copy_table(connection: sqlite3.Connection) -> dict[str, list[tuple[str, str | None, str]]]:
    """run_name -> [(path, copy_check, path of the original or "")] in path order."""
    table: dict[str, list[tuple[str, str | None, str]]] = {}
    for row in connection.execute(
        "SELECT r.run_name, s.data_directory || '/' || r.folder AS path, r.copy_check, "
        "COALESCE(os.data_directory || '/' || o.folder, '') AS original "
        "FROM runs r JOIN sessions s USING (session_id) "
        "LEFT JOIN runs o ON o.run_id = r.copy_of "
        "LEFT JOIN sessions os ON os.session_id = o.session_id ORDER BY path"
    ):
        table.setdefault(row["run_name"], []).append(
            (row["path"].rstrip("/"), row["copy_check"], row["original"].rstrip("/"))
        )
    return table


def test_copies_are_resolved(copies: tuple[sqlite3.Connection, Path, list[dict]]) -> None:
    """Each run in several folders has one original, chosen by the first rule that differs."""
    connection, _, resolved = copies
    decided: dict[str, tuple[str, str]] = {
        group["run_name"]: (group["original"], group["decided_by"]) for group in resolved
    }
    reggie: str = f"abr_data/{REGGIE}"
    assert decided == {
        "20071113-1056": ("abr_data/Ruilis ABRs/CBA_F_R015_P16_NT_CBA15/Click", "subject ID"),
        "20160519-1231": ("abr_data/Tessa_CBA/05-19-2016_ABR_P59_M_Unexposed", "path order"),
        "20230124-1145": (f"{reggie}/CBA_F_N000_p18_NT/Click", "folder name"),
        "20240312-1157": (f"{reggie}/Old Organization/CBA_M_p75", "readable"),
    }


def test_copies_point_to_original(copies: tuple[sqlite3.Connection, Path, list[dict]]) -> None:
    """Copies record their original and how their files compare; single runs are unmarked."""
    connection, _, _ = copies
    table: dict[str, list[tuple[str, str | None, str]]] = copy_table(connection)
    ruili: str = "abr_data/Ruilis ABRs"
    reggie: str = f"abr_data/{REGGIE}"
    assert table["20071113-1056"] == [
        (f"{ruili}/11-13-2007-CBA15-P16-F", "content differs",
         f"{ruili}/CBA_F_R015_P16_NT_CBA15/Click"),
        (f"{ruili}/CBA_F_R015_P16_NT_CBA15/Click", "original", ""),
    ]  # fmt: skip
    assert table["20240312-1157"] == [
        (f"{reggie}/CBA_M_N010_p75_NT/Tone", "different file sets",
         f"{reggie}/Old Organization/CBA_M_p75"),
        (f"{reggie}/Old Organization/CBA_M_p75", "original", ""),
    ]  # fmt: skip
    assert table["20230124-1145"][1] == (
        f"{reggie}/Old Organization/CBA_F_p18",
        "identical",
        f"{reggie}/CBA_F_N000_p18_NT/Click",
    )
    assert table["20180109-1412"] == [("abr_data/Tessa_CBA/01-09-2018_ABR_P56_F_CBA", None, "")]


def test_rescan_keeps_chosen_original(
    copies: tuple[sqlite3.Connection, Path, list[dict]],
) -> None:
    """A rescan keeps an original chosen by hand, and compares a new copy to it."""
    connection, root, _ = copies
    tessa: str = "abr_data/Tessa_CBA/05-19-2016_ABR_P59_M_Unexposed"
    noise: str = "abr_data/Tessa_CBA_NoiseExposed/05-19-2016_ABR_P59_M_Unexposed"
    # choose the NoiseExposed copy as the original, by hand
    run_id: dict[str, int] = {
        row["path"]: row["run_id"]
        for row in connection.execute(
            "SELECT r.run_id, s.data_directory AS path FROM runs r JOIN sessions s "
            "USING (session_id) WHERE r.run_name = '20160519-1231'"
        )
    }
    connection.execute("UPDATE runs SET copy_of = NULL, copy_check = 'original' WHERE run_id = ?",
                       (run_id[noise],))  # fmt: skip
    connection.execute("UPDATE runs SET copy_of = ?, copy_check = 'identical' WHERE run_id = ?",
                       (run_id[noise], run_id[tessa]))  # fmt: skip
    connection.commit()
    write_files(root, [(f"Old ABR data/05-19-2016_ABR_P59_M/20160519-1231-{ext}.txt", None)
                       for ext in ("n", "p", "SPL")])  # fmt: skip
    scan_root(connection, ROOT_NAME, root, "abr_data")
    resolved: list[dict] = resolve_copies(connection, {ROOT_NAME: root})
    assert resolved == [
        {
            "run_name": "20160519-1231",
            "original": noise,
            "decided_by": "earlier scan",
            "copies": [("abr_data/Old ABR data/05-19-2016_ABR_P59_M", "identical")],
        }
    ]
    assert copy_table(connection)["20160519-1231"][1] == (tessa, "identical", noise)


def test_resolve_again_changes_nothing(
    copies: tuple[sqlite3.Connection, Path, list[dict]],
) -> None:
    """With no new copies, resolving again leaves every run as it was."""
    connection, root, _ = copies
    before: dict = copy_table(connection)
    assert resolve_copies(connection, {ROOT_NAME: root}) == []
    assert copy_table(connection) == before


def test_copies_review_lists_runs_to_check(
    copies: tuple[sqlite3.Connection, Path, list[dict]], tmp_path: Path
) -> None:
    """Runs with a copy that differs are listed; runs whose copies are identical are not,
    even when path order chose the original (20160519-1231)."""
    _, _, resolved = copies
    path: Path | None = write_copies_review(resolved, tmp_path)
    assert path is not None and path.name.startswith("copies_review_")
    with open(path, newline="") as fh:
        rows: list[dict[str, str]] = list(csv.DictReader(fh))
    assert [(row["run_name"], row["decided_by"], row["copy_check"]) for row in rows] == [
        ("20071113-1056", "subject ID", "content differs"),
        ("20240312-1157", "readable", "different file sets"),
    ]
    assert rows[1]["original"] == f"abr_data/{REGGIE}/Old Organization/CBA_M_p75"
    assert rows[1]["copy"] == f"abr_data/{REGGIE}/CBA_M_N010_p75_NT/Tone"


def test_copies_review_not_written_when_all_clear(tmp_path: Path) -> None:
    """No file is written when every copy is identical, including after a path-order tie."""
    resolved: list[dict] = [
        {
            "run_name": "20230124-1145",
            "original": "a/Click",
            "decided_by": "folder name",
            "copies": [("a/Old Organization/b", "identical")],
        },
        {
            "run_name": "20160519-1231",
            "original": "Tessa_CBA/c",
            "decided_by": "path order",
            "copies": [("Tessa_CBA_NoiseExposed/c", "identical")],
        },
    ]
    assert write_copies_review(resolved, tmp_path) is None
    assert list(tmp_path.iterdir()) == []
