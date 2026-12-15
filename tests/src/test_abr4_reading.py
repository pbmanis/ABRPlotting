"""Tests for reading ABR4 text files with abrplotting.abr_reader.ABR_Reader.

The synthetic files mimic ABR4 output (checked against recordings from 2016-2024):
tab separated, CRLF line endings, one column per level, sampled at 100 kHz
(acquire4.m interpolates to InterpFreq = 100000 before saving). Click files store
the levels highest first; tone files store them lowest first. The SPL file lists the
levels in ascending order for both.

Each column holds a 1 kHz tone burst centered at 5.0 ms, scaled with level, so the
level labels, the time base and the polarity averaging can all be checked.
"""

from pathlib import Path

import numpy as np
import pytest

import abrplotting.abr_dataclasses as ABR_DC
from abrplotting.abr_reader import ABR_Reader, abr4_sample_freq

FS: float = 100000.0  # ABR4 saved sample rate, Hz
NPTS: int = 2500  # 25 ms, as in the recordings
LEVELS: list[float] = [30.0, 50.0, 70.0, 90.0]
RUN: str = "20180101-1200"  # outside the half-rate period
TONE_FREQ: float = 8000.0
BURST_MS: float = 5.0  # time of the burst peak, ms


def _burst(level: float) -> np.ndarray:
    """1 kHz tone burst (Gaussian envelope) peaking at BURST_MS, amplitude proportional to level.

    Parameters
    ----------
    level : float
        stimulus level, dB SPL; the amplitude is level * 1e-8 V

    Returns
    -------
    np.ndarray
        NPTS samples at FS
    """
    t: np.ndarray = np.arange(NPTS) / FS
    t0: float = BURST_MS * 1e-3
    envelope: np.ndarray = np.exp(-0.5 * ((t - t0) / 0.6e-3) ** 2)
    return level * 1e-8 * envelope * np.cos(2 * np.pi * 1000.0 * (t - t0))


def _write_columns(path: Path, data: np.ndarray, short_last_row: bool = False) -> None:
    """Write a (npts x ncols) array as an ABR4-style text file.

    Parameters
    ----------
    path : Path
        file to write
    data : np.ndarray
        samples, one column per level, in the order they appear in the file
    short_last_row : bool, optional
        if True, the last row holds only the first column, so the other
        columns read back with a NaN last sample, by default False
    """
    rows: list[str] = ["\t".join(f"{v:.6e}" for v in row) for row in data[:-1]]
    if short_last_row:
        rows.append(f"{data[-1, 0]:.6e}")
    else:
        rows.append("\t".join(f"{v:.6e}" for v in data[-1]))
    path.write_text("\r\n".join(rows) + "\r\n", encoding="ascii")


def _write_run(
    directory: Path, run: str, suffix: str, file_levels: list[float], short_pos: bool
) -> None:
    """Write the positive and negative files for one run.

    The positive file holds signal + c and the negative file signal - c, so the
    average of the two is the signal alone.

    Parameters
    ----------
    directory : Path
        directory for the files
    run : str
        run name, e.g. "20240101-1200"
    suffix : str
        "" for clicks, "-<freq>.000" for a tone frequency
    file_levels : list[float]
        levels in the order of the file columns
    short_pos : bool
        if True, the positive file has a short last row (NaN last samples)
    """
    signal: np.ndarray = np.column_stack([_burst(lv) for lv in file_levels])
    common: np.ndarray = np.column_stack(
        [np.full(NPTS, 2e-7 * (i + 1)) for i in range(len(file_levels))]
    )
    _write_columns(Path(directory, f"{run}-p{suffix}.txt"), signal + common, short_pos)
    _write_columns(Path(directory, f"{run}-n{suffix}.txt"), signal - common)


def _make_reader(datapath: Path) -> ABR_Reader:
    """An ABR_Reader set up the way ABR_Reader.setup leaves it, without a catalog.

    Parameters
    ----------
    datapath : Path
        directory holding the subject directory "subject"

    Returns
    -------
    ABR_Reader
        reader with click and tone maps for RUN
    """
    reader: ABR_Reader = ABR_Reader()
    reader.datapath = datapath
    reader.datadir = "subject"
    reader.info = ABR_DC.ABR_Data()  # sample_freq None, as in every entry of ABR_Datasets.py
    reader.term = "\r"
    reader.subject = "subject"
    reader.SPL = None
    reader.clickmaps = {
        RUN: {
            "stimtype": "click",
            "SPLs": LEVELS,
            "group": None,
            "Strain": "",
            "Subject": "subject",
            "SPL": None,
        }
    }
    reader.tonemaps = {RUN: {"stimtype": "tonepip", "SPLs": LEVELS, "Freqs": [TONE_FREQ]}}
    return reader


@pytest.fixture
def abr4_dir(tmp_path: Path) -> Path:
    """A subject directory with one click run (Click/) and one tone run (8 kHz)."""
    subject: Path = Path(tmp_path, "subject")
    click_dir: Path = Path(subject, "Click")
    click_dir.mkdir(parents=True)
    for d in (subject, click_dir):
        Path(d, f"{RUN}-SPL.txt").write_text("\r\n".join(f"{lv:.6e}\t" for lv in LEVELS) + "\r\n")
    _write_run(click_dir, RUN, "", LEVELS[::-1], short_pos=False)  # clicks: highest first
    _write_run(subject, RUN, f"-{TONE_FREQ:.3f}", LEVELS, short_pos=False)  # tones: lowest first
    return tmp_path


def _peak_to_peak(waves: np.ndarray) -> np.ndarray:
    """Peak-to-peak amplitude of each waveform (row)."""
    return np.ptp(waves, axis=1)


def test_click_levels_labeled_correctly(abr4_dir: Path) -> None:
    """Click waveforms are returned in the order of the SPL list (ascending)."""
    reader: ABR_Reader = _make_reader(abr4_dir)
    reader.getClickData(select=[RUN], directory="subject")
    data: dict = reader.clickdata[RUN]
    assert list(data["spls"]) == LEVELS
    assert np.all(np.diff(_peak_to_peak(data["waves"])) > 0)


def test_tone_levels_labeled_correctly(abr4_dir: Path) -> None:
    """Tone waveforms are returned in the order of the SPL list (ascending)."""
    reader: ABR_Reader = _make_reader(abr4_dir)
    reader.getToneData(select=[RUN], directory="subject")
    data: dict = reader.tonemapdata[RUN][TONE_FREQ]
    assert list(data["spls"]) == LEVELS
    assert np.all(np.diff(_peak_to_peak(data["waves"])) > 0)


def test_polarities_are_averaged(abr4_dir: Path) -> None:
    """The average of the two polarities is the signal, not twice the signal."""
    reader: ABR_Reader = _make_reader(abr4_dir)
    reader.getClickData(select=[RUN], directory="subject")
    expected: np.ndarray = np.array([np.ptp(_burst(lv)) for lv in LEVELS])
    np.testing.assert_allclose(_peak_to_peak(reader.clickdata[RUN]["waves"]), expected, rtol=0.1)


def test_default_time_base_is_100khz(abr4_dir: Path) -> None:
    """With no sample_freq set for the dataset, ABR4 data are read at 100 kHz.

    The burst peak must appear at 5.0 ms and the record must span 25 ms.
    """
    reader: ABR_Reader = _make_reader(abr4_dir)
    reader.getClickData(select=[RUN], directory="subject")
    data: dict = reader.clickdata[RUN]
    tb: np.ndarray = data["timebase"]
    loudest: np.ndarray = data["waves"][-1]
    assert reader.sample_freq == FS
    assert tb[np.argmax(loudest)] == pytest.approx(BURST_MS, abs=0.05)
    assert tb[-1] == pytest.approx(25.0, abs=0.05)


def test_nan_last_sample_is_patched(tmp_path: Path) -> None:
    """A short last row (NaN last samples) must not turn the filtered traces into NaN."""
    subject: Path = Path(tmp_path, "subject", "Click")
    subject.mkdir(parents=True)
    Path(subject, f"{RUN}-SPL.txt").write_text("\r\n".join(f"{lv:.6e}\t" for lv in LEVELS) + "\r\n")
    _write_run(subject, RUN, "", LEVELS[::-1], short_pos=True)
    reader: ABR_Reader = _make_reader(tmp_path)
    reader.getClickData(select=[RUN], directory="subject")
    assert np.all(np.isfinite(reader.clickdata[RUN]["waves"]))


@pytest.mark.parametrize(
    "run, expected",
    [
        ("20211231-2359", 100000.0),
        ("20220101-0000", 50000.0),
        ("20230503-1057", 50000.0),
        ("20251230-1200", 50000.0),
        ("20251231-0900", 100000.0),
    ],
)
def test_abr4_sample_freq_by_date(run: str, expected: float) -> None:
    """ABR4 runs from 2022-01-01 to 2025-12-30 (inclusive) are read at 50 kHz."""
    assert abr4_sample_freq(run) == expected


def test_time_base_is_one_sample_per_period(abr4_dir: Path) -> None:
    """The time base starts at 0 and steps exactly 1/fs (no linspace stretch)."""
    reader: ABR_Reader = _make_reader(abr4_dir)
    reader.getClickData(select=[RUN], directory="subject")
    tb: np.ndarray = reader.clickdata[RUN]["timebase"]
    assert tb[0] == 0.0
    assert np.allclose(np.diff(tb), 1000.0 / FS, rtol=0.0, atol=1e-12)
    assert tb[-1] == pytest.approx((len(tb) - 1) * 1000.0 / FS, abs=1e-9)


def test_half_rate_run_time_base(tmp_path: Path) -> None:
    """A run dated in the half-rate period is read at 50 kHz: the burst appears at 10 ms."""
    run: str = "20230503-1057"
    click_dir: Path = Path(tmp_path, "subject", "Click")
    click_dir.mkdir(parents=True)
    Path(click_dir, f"{run}-SPL.txt").write_text(
        "\r\n".join(f"{lv:.6e}\t" for lv in LEVELS) + "\r\n"
    )
    _write_run(click_dir, run, "", LEVELS[::-1], short_pos=False)
    reader: ABR_Reader = _make_reader(tmp_path)
    reader.clickmaps[run] = reader.clickmaps.pop(RUN)
    reader.getClickData(select=[run], directory="subject")
    data: dict = reader.clickdata[run]
    assert reader.sample_freq == FS / 2
    assert data["timebase"][np.argmax(data["waves"][-1])] == pytest.approx(2 * BURST_MS, abs=0.1)


def test_dataset_sample_freq_takes_precedence(abr4_dir: Path) -> None:
    """A sample_freq set for the dataset is used whatever the run date."""
    reader: ABR_Reader = _make_reader(abr4_dir)
    reader.info.sample_freq = 50000.0
    reader.getClickData(select=[RUN], directory="subject")
    assert reader.sample_freq == 50000.0
