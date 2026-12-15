"""Tests for the detection methods (abrplotting.detectors): the dispatch, and ABRA's data
preparation, threshold rule and peak finding (with its networks replaced, so that the rules
are tested on their own; and with ABRA's networks, where they are installed)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from abrplotting.db_reader import READER_DEFAULTS
from abrplotting.detectors import METHODS, Detection, abra, detect

T_MS: np.ndarray = np.arange(-1.0, 24.0, 0.01)  # 100 kHz, from the latency reference
SPLS: np.ndarray = np.array([30.0, 50.0, 70.0, 90.0])
HAVE_TORCH: bool = importlib.util.find_spec("torch") is not None


def abr_like(spl: float) -> np.ndarray:
    """Five positive waves 1 ms apart from 1.5 ms (each with a trough after it), scaled by
    level, with a little noise."""
    wave: np.ndarray = np.zeros_like(T_MS)
    for k in range(5):
        wave += np.exp(-(((T_MS - 1.5 - k) / 0.15) ** 2)) * (1.0 - 0.1 * k)
        wave -= 0.6 * np.exp(-(((T_MS - 2.0 - k) / 0.15) ** 2))
    noise: np.ndarray = np.random.default_rng(int(spl)).normal(0.0, 0.02, len(T_MS))
    return (spl - 20.0) / 70.0 * wave + noise


def test_methods_and_unknown_method() -> None:
    """The tracker is the first (default) method; an unknown method is refused."""
    assert next(iter(METHODS)) == "tracker" and "abra" in METHODS
    with pytest.raises(KeyError):
        detect("nope", T_MS, np.zeros((1, len(T_MS))), SPLS[:1], np.zeros(1, bool), {}, "click")


@pytest.mark.parametrize("n", [1000, 500, 244, 120])
def test_resample_like_abra(n: int) -> None:
    """244 points: linear at ABRA's positions when there are more samples (the last two of
    246 dropped), a cubic spline when fewer, the samples when exactly 244."""
    trace: np.ndarray = np.sin(np.linspace(0.0, 3.0, n))
    values, positions = abra.resample(trace)
    assert len(values) == len(positions) == abra.ABRA_POINTS
    if n > abra.ABRA_POINTS:
        assert positions[1] == pytest.approx(n / (abra.ABRA_POINTS + 1))
    elif n < abra.ABRA_POINTS:
        assert positions[-1] == pytest.approx(n - 1)
    else:
        assert np.array_equal(values, trace)
    assert np.allclose(values, np.interp(positions, np.arange(n), trace), atol=1e-3)


class FakeThreshold:
    """Stands in for ABRA's threshold network: given probabilities, in the order of the
    levels passed (ascending SPLS)."""

    def __init__(self, probabilities: list[float]) -> None:
        self.probabilities: np.ndarray = np.array(probabilities)

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        assert x.shape[1:] == (abra.ABRA_POINTS, 1)
        assert x.min() == 0.0 and x.max() == 1.0  # the levels are scaled together
        return self.probabilities[: len(x), np.newaxis]


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch) -> dict:
    """ABRA's networks replaced: wave I predicted at point 37 (about 1.5 ms)."""
    torch = pytest.importorskip("torch")
    models: dict = {
        "wave1": lambda x: torch.tensor([[37.0]]),
        "threshold": FakeThreshold([0.1, 0.9, 0.95, 0.99]),
        "torch": torch,
    }
    monkeypatch.setattr(abra, "load_models", lambda: models)
    return models


def run_abra(waves: np.ndarray, excluded: np.ndarray | None = None) -> Detection:
    return detect(
        "abra", T_MS, waves, SPLS,
        np.zeros(len(SPLS), bool) if excluded is None else excluded,
        dict(READER_DEFAULTS), "click",
    )  # fmt: skip


def test_abra_peaks_and_troughs(fake_models: dict) -> None:
    """Waves I-V and the trough after each are found (in ms from the reference); P1 and N1
    are wave I and its trough, and the P1-N1 amplitude comes from the µV trace."""
    waves: np.ndarray = np.array([abr_like(spl) for spl in SPLS])
    found: Detection = run_abra(waves)
    peaks: list[float] = found.extra["peaks_ms"][-1]
    troughs: list[float | None] = found.extra["troughs_ms"][-1]
    assert np.allclose(peaks, [1.5, 2.5, 3.5, 4.5, 5.5], atol=0.05)
    assert np.allclose(troughs, [2.0, 3.0, 4.0, 5.0, 6.0], atol=0.05)
    assert found.p1_ms[-1] == pytest.approx(peaks[0]) and found.n1_ms[-1] == troughs[0]
    assert found.p1n1_uv[-1] == pytest.approx(1.6, abs=0.1)
    assert found.extra["wave1_index"][-1] == 37
    assert np.isfinite(found.threshold_p1n1_db) or found.threshold_p1n1_at_or_below


@pytest.mark.parametrize(
    ("probabilities", "threshold"),
    [
        ([0.1, 0.9, 0.95, 0.99], 50.0),  # 30 dB is not a response
        ([0.7, 0.2, 0.95, 0.99], 30.0),  # one non-response between: go on
        ([0.9, 0.2, 0.1, 0.99], 90.0),  # two in a row: stop, even with 30 dB above the cutoff
        ([0.1, 0.2, 0.3, 0.4], np.nan),  # none: NaN (ABRA.py gives the highest level)
    ],
)
def test_abra_threshold_rule(
    fake_models: dict, probabilities: list[float], threshold: float
) -> None:
    """The threshold is the lowest response (probability above the cutoff), going down from
    the highest level and stopping at two non-responses in a row."""
    fake_models["threshold"] = FakeThreshold(probabilities)
    found: Detection = run_abra(np.array([abr_like(spl) for spl in SPLS]))
    assert found.threshold_ml_db == pytest.approx(threshold, nan_ok=True)
    assert found.extra["probability"] == pytest.approx(probabilities)
    # responses: above the cutoff and at or above the threshold (none without one)
    assert found.extra["response"] == [
        bool(p > 0.5 and spl >= threshold) for p, spl in zip(probabilities, SPLS)
    ]


def test_abra_leaves_out_excluded_traces(fake_models: dict) -> None:
    """A trace excluded by hand has no peaks, troughs or probability."""
    fake_models["threshold"] = FakeThreshold([0.9, 0.95, 0.99])
    excluded: np.ndarray = np.array([False, True, False, False])
    found: Detection = run_abra(np.array([abr_like(spl) for spl in SPLS]), excluded)
    assert found.extra["peaks_ms"][1] is None and found.extra["probability"][1] is None
    assert np.isnan(found.p1_ms[1]) and np.isfinite(found.p1_ms[-1])


@pytest.mark.skipif(
    not HAVE_TORCH
    or not all(
        Path(abra.models_folder(), f).is_file() for f in (abra.WAVE1_MODEL, abra.THRESHOLD_MODEL)
    ),
    reason="ABRA's networks are not installed (uv sync --group abra, and its model files)",
)
def test_abra_with_its_networks() -> None:
    """With ABRA's own networks: wave I is predicted inside the trace, P1 comes before N1,
    and every kept level has a response probability between 0 and 1."""
    found: Detection = run_abra(np.array([abr_like(spl) for spl in SPLS]))
    assert all(0 <= index < abra.ABRA_POINTS for index in found.extra["wave1_index"])
    assert found.p1_ms[-1] < found.n1_ms[-1]
    assert all(0.0 <= p <= 1.0 for p in found.extra["probability"])
