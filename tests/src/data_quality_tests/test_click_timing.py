"""Tests for abrplotting.data_quality_tests.click_timing.

A synthetic ABR4 click run has four Gaussian "waves" 0.8 ms apart, written with the
highest level first as ABR4 does. One level holds only noise, so it fails the
signal-to-noise criterion.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from abrplotting.data_quality_tests import click_timing as CT

FS: float = 100000.0
NPTS: int = 2500
RUN: str = "20180101-1200"  # outside the half-rate period
LEVELS: list[float] = [50.0, 70.0, 80.0, 90.0]  # 80 dB holds noise only
SPACING_MS: float = 0.8
WAVE_TIMES_MS: list[float] = [1.5, 2.3, 3.1, 3.9]


def _trace(level: float, rng: np.random.Generator) -> np.ndarray:
    """Synthetic click response for one level, in V.

    Parameters
    ----------
    level : float
        stimulus level, dB SPL; 80 dB returns noise only
    rng : np.random.Generator
        source of the baseline noise

    Returns
    -------
    np.ndarray
        NPTS samples at FS
    """
    t_ms: np.ndarray = np.arange(NPTS) / FS * 1e3
    noise: np.ndarray = rng.normal(0.0, 2e-8, NPTS)
    if level == 80.0:
        return noise
    waves: np.ndarray = sum(np.exp(-0.5 * ((t_ms - t0) / 0.12) ** 2) for t0 in WAVE_TIMES_MS)
    return level * 2e-8 * waves + noise


def _write(path: Path, data: np.ndarray) -> None:
    """Write (npts x ncols) samples as an ABR4 text file (tab separated, CRLF)."""
    path.write_text("\r\n".join("\t".join(f"{v:.6e}" for v in row) for row in data) + "\r\n")


@pytest.fixture
def abr_root(tmp_path: Path) -> Path:
    """Data tree: <root>/DatasetA/subject1/Click/ with one click run and one tone file."""
    click_dir: Path = Path(tmp_path, "DatasetA", "subject1", "Click")
    click_dir.mkdir(parents=True)
    rng: np.random.Generator = np.random.default_rng(1)
    columns: np.ndarray = np.column_stack([_trace(lv, rng) for lv in LEVELS[::-1]])  # highest first
    _write(Path(click_dir, f"{RUN}-p.txt"), columns)
    _write(Path(click_dir, f"{RUN}-n.txt"), columns)
    Path(click_dir, f"{RUN}-SPL.txt").write_text("\r\n".join(f"{lv:.6e}\t" for lv in LEVELS))
    _write(Path(click_dir.parent, f"{RUN}-p-8000.000.txt"), columns)  # a tone file
    return tmp_path


def test_find_click_runs_skips_tone_files(abr_root: Path) -> None:
    """Only YYYYMMDD-HHMM-p.txt files are click runs."""
    runs: list[Path] = CT.find_click_runs(abr_root)
    assert [p.name for p in runs] == [f"{RUN}-p.txt"]


def test_measure_run_selects_levels_and_spacing(abr_root: Path) -> None:
    """70 and 90 dB pass; 50 dB is below MIN_LEVEL and 80 dB fails the SNR criterion."""
    rows, outcome = CT.measure_run(CT.find_click_runs(abr_root)[0], abr_root)
    assert outcome == "ok"
    assert [r["level_db"] for r in rows] == [70.0, 90.0]
    for r in rows:
        assert r["peak_spacing_ms"] == pytest.approx(SPACING_MS, abs=0.05)
        assert r["dataset"] == "DatasetA"
        assert r["directory"] == str(Path("DatasetA", "subject1"))
        assert r["snr"] > CT.SNR_FACTOR


def test_measure_run_without_spl_file_is_skipped(abr_root: Path) -> None:
    """A run with no SPL file is skipped with its reason."""
    pos_file: Path = CT.find_click_runs(abr_root)[0]
    pos_file.with_name(f"{RUN}-SPL.txt").unlink()
    rows, outcome = CT.measure_run(pos_file, abr_root)
    assert rows == []
    assert outcome == "no -SPL file"


def test_excluded_datasets_are_skipped(abr_root: Path) -> None:
    """Runs under a directory in EXCLUDED_DATASETS are not surveyed."""
    excluded: Path = Path(abr_root, "JUN's ABRs", "pup1")
    excluded.mkdir(parents=True)
    Path(excluded, f"{RUN}-p.txt").write_text("0\r\n")
    runs: list[Path] = CT.find_click_runs(abr_root)
    assert [p.parent.parent.parent.name for p in runs] == ["DatasetA"]


def test_ko_and_ff_subjects_are_skipped(abr_root: Path) -> None:
    """Subjects whose path contains KO or FF are not surveyed."""
    for name in ("B2S_Math1cre_F_4-7_P32_KO", "mouse_FF_3"):
        d: Path = Path(abr_root, "DatasetA", name, "Click")
        d.mkdir(parents=True)
        Path(d, f"{RUN}-p.txt").write_text("0\r\n")
    runs: list[Path] = CT.find_click_runs(abr_root)
    assert [p.parent.parent.name for p in runs] == ["subject1"]


def test_measure_trace_latency_is_from_onset() -> None:
    """latency_ms is the first peak time minus the stimulus onset."""
    rng: np.random.Generator = np.random.default_rng(2)
    result: dict = CT.measure_trace(_trace(90.0, rng), FS, CT.RESPONSE_WINDOW_MS, CT.ONSET_MS)
    assert result["first_peak_ms"] == pytest.approx(WAVE_TIMES_MS[0], abs=0.05)
    assert result["latency_ms"] == pytest.approx(WAVE_TIMES_MS[0] - CT.ONSET_MS, abs=0.05)


def test_ucsd_reference_reads_click_rows(tmp_path: Path) -> None:
    """Rows with Freq(Hz) 100 and level >= MIN_LEVEL are measured; tones are not."""
    fs: float = 1e6 / 40.96
    t_ms: np.ndarray = np.arange(244) / fs * 1e3
    wave: np.ndarray = sum(np.exp(-0.5 * ((t_ms - t0) / 0.12) ** 2) for t0 in (1.3, 2.1, 2.9, 3.7))
    header: list[str] = ["Sub. ID", "Freq(Hz)", "Level(dB)", "Samp. Per.", "No. Samps."]
    rows: list[list] = [
        [55, 100.0, 90.0, 40.96, 244, *wave],
        [55, 100.0, 50.0, 40.96, 244, *wave],
        [55, 16000.0, 90.0, 40.96, 244, *wave],
    ]
    pd.DataFrame(rows, columns=header + [str(k) for k in range(244)]).to_csv(
        Path(tmp_path, "55.csv"), index=False
    )
    out: list[dict] = CT.ucsd_reference(tmp_path)
    assert [r["level_db"] for r in out] == [90.0]
    assert out[0]["peak_spacing_ms"] == pytest.approx(0.8, abs=0.06)
    assert out[0]["latency_ms"] == pytest.approx(1.3, abs=0.06)


PYABR3_SAMPLE: Path = Path(__file__).resolve().parents[4] / "pyabr3" / "abr_data"


@pytest.mark.skipif(
    not Path(PYABR3_SAMPLE, "2024-12-10-p572-A", "interleaved_plateau").is_dir(),
    reason="pyabr3 sample data not present",
)
def test_measure_pyabr3_tones_on_sample_data() -> None:
    """Real pyabr3 interleaved-plateau data give 12-16 kHz rows at >= MIN_LEVEL."""
    ip_dir: Path = Path(PYABR3_SAMPLE, "2024-12-10-p572-A", "interleaved_plateau")
    rows: list[dict] = CT.measure_pyabr3_tones(ip_dir, PYABR3_SAMPLE)
    assert len(rows) > 0
    for r in rows:
        assert CT.TONE_REFERENCE_HZ[0] <= r["freq_hz"] <= CT.TONE_REFERENCE_HZ[1]
        assert r["level_db"] >= CT.MIN_LEVEL


def test_parse_pyabr3_list() -> None:
    """Literal lists and np.linspace/np.arange strings are parsed; other code is refused."""
    assert CT.parse_pyabr3_list("np.linspace(10.0, 90.0, 9)") == [10.0 * k for k in range(1, 10)]
    assert CT.parse_pyabr3_list("[2000., 4000.0, 16000.00, 32000]") == [
        2000.0,
        4000.0,
        16000.0,
        32000.0,
    ]
    assert CT.parse_pyabr3_list("np.arange(0, 3)") == [0.0, 1.0, 2.0]
    with pytest.raises(ValueError):
        CT.parse_pyabr3_list("__import__('os').getcwd()")
