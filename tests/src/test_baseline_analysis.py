"""Baseline tests: the current analysis pipeline on real recordings.

These pin down what the pipeline produces today, so that later changes (the database,
the shared pyabr3 readers, refactoring) can be checked against it. The data are read
from the lab data volume; the tests are skipped when it is not mounted.

Reference values were recorded on 2026-12-09, after the ABR4 sample-rate corrections
(runs dated 2022-01-01 to 2025-12-30 are read at 50 kHz). A deliberate change to the
analysis that moves these numbers must update them here, with the reason.

Updated 2026-12-10: the default bandpass became 300-3000 Hz (was 500-2500 Hz in
ABR_Reader.setup), matching the experiments' ABR_settings. The 500-2500 Hz values were
THRESHOLD_DB 36.6, and P1 latencies from 3.2013 ms at threshold to 2.7811 ms.

Updated 2026-12-10: the threshold criterion is threshold_factor (2.5) x the baseline SD;
Analyzer.thresholds had applied the factor twice (6.25x). With 6.25x the values were
THRESHOLD_DB 38.6 and 11 P1 latencies above threshold, from 4.8419 ms.

The reader settings mirror the "Reggie_CBA_Age" entry of ABR_Datasets.py and what
ABR_Reader.setup() sets (bandpass 300-3000 Hz, dev 3.0).

The expected-failure tests record folder layouts the current reader cannot load. They
should pass once runs are found by the shared pyabr3 finder (see the database plan).
"""

from pathlib import Path

import numpy as np
import pytest

import abrplotting.abr_dataclasses as ABR_DC
from abrplotting.abr_reader import ABR_Reader
from abrplotting.database import open_database
from abrplotting.db_reader import load_abr4_run, make_reader
from abrplotting.scan_data import scan_root

ABR_ROOT: Path = Path("/Volumes/Pegasus_004/ManisLab_Data3/abr_data")

# Reggie layout: clicks in Click/, ABR4 tones in Tone/
CLICK_DATASET: str = "Reggie_CBA_Age"
CLICK_SUBJECT: str = "CBA_F_N000_p18_NT"
CLICK_RUN: str = "20230124-1145"

SPLS: list[float] = [20.0 + 5.0 * k for k in range(15)]
THRESHOLD_DB: float = 31.7
PPIO_UV: list[float] = [
    -0.07291, -0.074079, 0.048672, 0.008794, 0.261286, 0.587207, 1.087872, 1.885176,
    1.982969, 2.383833, 2.465041, 2.444312, 2.657934, 2.173128, 2.373265,
]  # fmt: skip
P1_FIRST: list[int] = [132, 428, 161, 238, 242, 154, 149, 146, 144, 142, 141, 140, 139, 140, 138]
N1_FIRST: list[int] = [205, 509, 206, 334, 318, 188, 177, 174, 172, 171, 170, 168, 170, 171, 168]
# bug fixed 2026-12-15: the recorded latencies came from the linspace time base (each step
# npoints/(npoints-1) x 1/fs); the exact time base puts them on the 0.02 ms (50 kHz) samples
# LATMAP_MS: list[float] = [
#     4.7619, 4.8419, 3.0812, 2.9812, 2.9212, 2.8812, 2.8412, 2.8211, 2.8011, 2.7811, 2.8011,
#     2.7611,
# ]  # fmt: skip
LATMAP_MS: list[float] = [
    4.76, 4.84, 3.08, 2.98, 2.92, 2.88, 2.84, 2.82, 2.80, 2.78, 2.80, 2.76,
]  # fmt: skip

pytestmark = pytest.mark.skipif(not ABR_ROOT.is_dir(), reason="ABR data volume not mounted")


def _make_reader(dataset: str, subject: str) -> ABR_Reader:
    """Set up an ABR_Reader for one subject as plotABRs does, without the catalog.

    Parameters
    ----------
    dataset : str
        dataset directory under ABR_ROOT
    subject : str
        subject directory under the dataset

    Returns
    -------
    ABR_Reader
        reader with the data files characterized
    """
    reader: ABR_Reader = ABR_Reader()
    reader.datapath = Path(ABR_ROOT, dataset)
    reader.datadir = subject
    reader.subject = subject
    reader.info = ABR_DC.ABR_Data(
        directory=dataset, term="\r", minlat=2.2, invert=True, sample_freq=50000.0
    )
    reader.term = reader.info.term
    reader.invert = reader.info.invert
    reader.minlat = reader.info.minlat
    reader.hpf, reader.lpf, reader.dev = 300.0, 3000.0, 3.0
    reader.group = "Control"
    reader.age = 18
    reader.SPL = None
    reader.characterize_abr_datafiles(subject)
    return reader


@pytest.fixture
def click_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Run the click analysis for CLICK_RUN, as plotABRs.do_clicks does.

    analyze_one_subject_run writes a CSV to ./ABR_CSVs, so the test runs in tmp_path.
    """
    monkeypatch.chdir(tmp_path)
    Path(tmp_path, "ABR_CSVs").mkdir(exist_ok=True)
    from abrplotting import abr_analyzer
    from abrplotting.plot_data import PData

    reader: ABR_Reader = _make_reader(CLICK_DATASET, CLICK_SUBJECT)
    reader.getClickData(select=[CLICK_RUN], directory=CLICK_SUBJECT)
    analyzer = abr_analyzer.Analyzer(sample_frequency=reader.sample_freq)
    return PData().analyze_one_subject_run(reader, CLICK_RUN, mode="clicks", analyzer=analyzer)


def test_click_run_read_at_50khz(click_result: dict) -> None:
    """The 2023 run is read at 50 kHz and cropped to 25 ms (1250 samples)."""
    assert click_result["waves"].shape == (15, 1250)
    assert click_result["t"][-1] == pytest.approx(25.0, abs=0.02)
    assert list(click_result["spls"]) == SPLS


def test_click_threshold(click_result: dict) -> None:
    """The fitted click threshold is unchanged."""
    assert click_result["thr_spl"] == pytest.approx(THRESHOLD_DB, abs=0.05)


def test_click_io_function(click_result: dict) -> None:
    """The peak-to-peak IO function (uV) is unchanged at every level."""
    np.testing.assert_allclose(click_result["Analyzer"].ppio * 1e6, PPIO_UV, atol=1e-5)


def test_click_p1_n1_positions(click_result: dict) -> None:
    """The first P1 and N1 sample indices at every level are unchanged."""
    n: int = len(SPLS)
    assert [int(click_result["p1"][j][0]) for j in range(n)] == P1_FIRST
    assert [int(click_result["n1"][j][0]) for j in range(n)] == N1_FIRST


def test_click_p1_latency_above_threshold(click_result: dict) -> None:
    """P1 latencies (ms) at the levels above threshold are unchanged."""
    np.testing.assert_allclose(click_result["latmap"], LATMAP_MS, atol=1e-3)


@pytest.mark.xfail(strict=True, reason="ABR4 tones in Tone/ are not found; needs the shared finder")
def test_reggie_tone_folder_is_found() -> None:
    """ABR4 tone runs stored in Tone/ (here 20230124-1207) should be found."""
    reader: ABR_Reader = _make_reader(CLICK_DATASET, CLICK_SUBJECT)
    assert any(key.startswith("20230124-1207") for key in reader.tonemaps)


@pytest.mark.xfail(strict=True, reason="pyabr3 .p tone runs are not read; needs the shared finder")
def test_pyabr3_interleaved_plateau_is_found() -> None:
    """pyabr3 interleaved-plateau tone runs (Interleaved_plateau/) should be found."""
    reader: ABR_Reader = _make_reader(CLICK_DATASET, "CBA_F_N019_p269_NT")
    assert len(reader.tonemaps) > 0


@pytest.mark.xfail(
    strict=True, raises=KeyError, reason="subject-level layout fails with KeyError on tone runs"
)
def test_subject_level_layout_is_found() -> None:
    """Clicks and tones stored in the subject folder (pre-2020 layout) should be found."""
    reader: ABR_Reader = _make_reader("Tessa_CBA", "01-09-2018_ABR_P56_F_CBA")
    assert "20180109-1412" in reader.clickmaps
    assert any(key.startswith("20180109-1423") for key in reader.tonemaps)


def test_waveform_csv_named_for_subject_and_run(click_result: dict) -> None:
    """The waveform CSV is named after the subject and run, so subjects do not overwrite it."""
    assert Path("ABR_CSVs", f"{CLICK_SUBJECT}_{CLICK_RUN}.csv").is_file()
    assert not Path("ABR_CSVs", f"{CLICK_DATASET}.csv").exists()


@pytest.fixture
def db_click_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Run the click analysis with the reader configured from a catalog database.

    The database is built by scanning the subject folder; the dataset holds the invert and
    minlat of the ABR_Datasets.py entry, and the filters take db_reader.READER_DEFAULTS
    (the ABR_Reader.setup values), so the results must equal click_result's. The run is read
    from the folder the catalog records (load_abr4_run), not by the reader's own search.
    """
    monkeypatch.chdir(tmp_path)
    Path(tmp_path, "ABR_CSVs").mkdir(exist_ok=True)
    from abrplotting import abr_analyzer
    from abrplotting.plot_data import PData

    connection = open_database(tmp_path / "test.sqlite")
    scan_root(connection, "abr_data", ABR_ROOT, f"{CLICK_DATASET}/{CLICK_SUBJECT}")
    connection.execute("INSERT INTO datasets (dataset_id, name) VALUES (1, ?)", (CLICK_DATASET,))
    connection.execute(
        "INSERT INTO dataset_members (dataset_id, session_id) SELECT 1, session_id FROM sessions"
    )
    connection.execute(
        "INSERT INTO analysis_params (scope, scope_id, invert, min_latency_ms) "
        "VALUES ('dataset', 1, 1, 2.2)"
    )
    [(session_id,)] = connection.execute("SELECT session_id FROM sessions").fetchall()
    reader: ABR_Reader = make_reader(connection, CLICK_DATASET, session_id, {"abr_data": ABR_ROOT})
    [(folder,)] = connection.execute(
        "SELECT folder FROM runs WHERE run_name = ?", (CLICK_RUN,)
    ).fetchall()
    connection.close()
    load_abr4_run(reader, Path(ABR_ROOT, CLICK_DATASET, CLICK_SUBJECT, folder), CLICK_RUN, "click")
    analyzer = abr_analyzer.Analyzer(sample_frequency=reader.sample_freq)
    return PData().analyze_one_subject_run(reader, CLICK_RUN, mode="clicks", analyzer=analyzer)


def test_database_reader_reproduces_baseline(click_result: dict, db_click_result: dict) -> None:
    """Configured from the database, the analysis gives the same numbers as from
    ABR_Datasets.py (migration step 6, with the same settings)."""
    np.testing.assert_array_equal(db_click_result["waves"], click_result["waves"])
    np.testing.assert_array_equal(db_click_result["t"], click_result["t"])
    assert db_click_result["thr_spl"] == click_result["thr_spl"]
    np.testing.assert_array_equal(db_click_result["Analyzer"].ppio, click_result["Analyzer"].ppio)
    np.testing.assert_array_equal(db_click_result["latmap"], click_result["latmap"])
    for peak in ("p1", "n1"):
        for j in range(len(SPLS)):
            np.testing.assert_array_equal(db_click_result[peak][j], click_result[peak][j])
