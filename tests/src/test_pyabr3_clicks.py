"""Tests that pyabr3 click runs recorded with the old click timing (click k at
delay + (k + 1) x interval; files without stim_starts) are averaged from the segments that
hold a click, with the alternating polarities balanced, as ABRPlotting reads them
(db_reader.load_pyabr3_run; the averaging is pyabr3's stimulus_segments)."""

import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from abrplotting.db_reader import PYABR3_AMPLIFIER_GAIN, load_pyabr3_run

FS: float = 100000.0  # Hz, the recording rate of the synthetic files
DELAY_S: float = 0.003
INTERVAL_S: float = 0.025
LEVELS: list[float] = [80.0, 40.0]  # protocol order (descending, as pyabr3 records)
RESPONSE_MS: float = 2.5  # the response peak, ms after its click
NREPS: int = 2
DATE: str = "2024-11-13"


def write_run(folder: Path, nstim: int, record_s: float) -> None:
    """Write a pyabr3 click run with the old timing: at each level, click k at
    delay + (k + 1) x interval gives a response (level/80 x PYABR3_AMPLIFIER_GAIN µV-units at
    RESPONSE_MS) and an artifact (5x as large, at the click) whose sign alternates with the
    click's polarity."""
    folder.mkdir(parents=True, exist_ok=True)
    t: np.ndarray = np.arange(int(record_s * FS)) / FS
    protocol: dict = {
        "stimuli": {
            "delay": DELAY_S, "interval": INTERVAL_S, "nstim": nstim, "nreps": NREPS,
            "alternate": True, "dblist": LEVELS, "freqlist": [], "stimulus_period": 0.01,
        },
        "recording": {},
    }  # fmt: skip
    for level, spl in enumerate(LEVELS):
        data: np.ndarray = np.zeros_like(t)
        for k in range(nstim):
            click: float = DELAY_S + (k + 1) * INTERVAL_S
            data += spl / 80.0 * np.exp(-(((t - click - RESPONSE_MS / 1e3) / 2e-4) ** 2))
            data += (-1) ** k * 5.0 * np.exp(-(((t - click - 5e-5) / 5e-5) ** 2))
        data *= PYABR3_AMPLIFIER_GAIN * 1e-6  # 1 µV at the electrodes after the gain
        for rep in range(NREPS):
            record: dict = {
                "calibration": None, "protocol": protocol, "record_frequency": FS,
                "data": data.copy(), "subject_data": None,
            }  # fmt: skip
            with open(Path(folder, f"{DATE:s}_click_{level:03d}_{rep + 1:03d}.p"), "wb") as fh:
                pickle.dump(record, fh)


def read_run(tmp_path: Path, nstim: int, record_s: float) -> dict:
    """Write a run in a Click folder (pyabr3 takes the stimulus from the folder name) and
    read it as ABRPlotting does; returns the reader's clickdata entry."""
    folder: Path = Path(tmp_path, "Click")
    write_run(folder, nstim, record_s)
    reader: SimpleNamespace = SimpleNamespace(
        hpf=None, lpf=None, invert=False, clickdata={}, sample_freq=None
    )
    load_pyabr3_run(reader, folder, DATE, "click")
    return reader.clickdata[DATE]


def peak_and_artifact(wave_uv: np.ndarray, t_ms: np.ndarray) -> tuple[float, float]:
    """The response peak (near 1 ms + RESPONSE_MS) and the artifact left near 1 ms, µV."""
    response: float = float(np.max(wave_uv[(t_ms > 3.0) & (t_ms < 4.0)]))
    artifact: float = float(np.max(np.abs(wave_uv[(t_ms > 0.8) & (t_ms < 1.3)])))
    return response, artifact


def test_only_click_segments_averaged(tmp_path: Path) -> None:
    """All 40 clicks are averaged and the empty first segment is not: the response keeps
    its full size and the alternating artifact cancels."""
    data: dict = read_run(tmp_path, nstim=40, record_s=1.3)
    waves_uv: np.ndarray = data["waves"] * 1e6
    response, artifact = peak_and_artifact(waves_uv[-1], data["timebase"])  # 80 dB last
    assert response == pytest.approx(1.0, abs=0.01)
    assert artifact < 0.01
    assert peak_and_artifact(waves_uv[0], data["timebase"])[0] == pytest.approx(0.5, abs=0.01)


def test_odd_clicks_balanced(tmp_path: Path) -> None:
    """With 39 clicks the last is left out, so the polarities balance and the artifact
    cancels."""
    data: dict = read_run(tmp_path, nstim=39, record_s=1.3)
    response, artifact = peak_and_artifact(data["waves"][-1] * 1e6, data["timebase"])
    assert response == pytest.approx(1.0, abs=0.01)
    assert artifact < 0.01


def test_short_record_uses_whole_segments(tmp_path: Path) -> None:
    """A record without room for every click's segment averages the whole segments only, an
    even number of them, so the response keeps its size and the artifact cancels."""
    data: dict = read_run(tmp_path, nstim=40, record_s=0.9)  # segments 1..34 hold clicks
    response, artifact = peak_and_artifact(data["waves"][-1] * 1e6, data["timebase"])
    assert response == pytest.approx(1.0, abs=0.01)
    assert artifact < 0.01


@pytest.mark.parametrize("record_hz", [FS, 97656.25, 24414.0625])
def test_onset_is_the_stimulus_in_the_trace(tmp_path: Path, record_hz: float) -> None:
    """The run's onset (its default latency reference) is where the stimulus is in the
    trace: 1 ms after its start, plus the fraction of a sample pyabr3's trim leaves; the
    response then peaks RESPONSE_MS after it."""
    global FS
    saved: float = FS
    FS = record_hz  # write_run records at this rate
    try:
        data: dict = read_run(tmp_path, nstim=40, record_s=1.3)
    finally:
        FS = saved
    trimmed: int = int((DELAY_S - 1e-3) * record_hz)
    assert data["onset_ms"] == pytest.approx((DELAY_S - trimmed / record_hz) * 1000.0)
    assert 1.0 <= data["onset_ms"] < 1.0 + 1000.0 / record_hz
    t_ms: np.ndarray = data["timebase"] - data["onset_ms"]
    peak: float = float(t_ms[int(np.argmax(data["waves"][-1]))])
    assert peak == pytest.approx(RESPONSE_MS, abs=0.011)  # within a 100 kHz sample
