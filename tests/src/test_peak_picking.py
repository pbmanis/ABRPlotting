"""Tests for P1/N1 tracking and the polarity check (abrplotting.peak_picking)."""

import numpy as np
import pytest

from abrplotting.peak_picking import check_polarity, p1n1_threshold, track_p1_n1

T_MS: np.ndarray = np.arange(0.0, 25.0, 0.01)
SPLS: np.ndarray = np.array([90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0])  # highest first


def p1_latency(spl: float) -> float:
    """The synthetic P1 latency: 3.0 ms at 90 dB, 0.025 ms later per dB lower."""
    return 3.0 + 0.025 * (90.0 - spl)


def series(seed: int = 0, bump: bool = True) -> np.ndarray:
    """Five-wave responses (P1, N1, waves 2-5) shrinking and moving later with level;
    none at 30 dB. A small early bump (0.9 ms before P1) is added at 50-60 dB. The noise is
    smoothed (Gaussian, 0.1 ms SD), like filtered recordings, to an SD of 0.01 µV."""
    rng: np.random.Generator = np.random.default_rng(seed)
    kernel: np.ndarray = np.exp(-0.5 * (np.arange(-40, 41) / 10.0) ** 2)
    waves: list[np.ndarray] = []
    for spl in SPLS:
        size: float = max(0.0, (spl - 35.0) / 55.0)  # µV scale; 0 at 30 dB
        lat: float = p1_latency(spl)
        wave: np.ndarray = np.zeros_like(T_MS)
        # (offset from P1, amplitude, width): P1, N1, P2, N2, P3, N3, P4, P5
        for offset, amp, width in ((0.0, 1.0, 0.12), (0.45, -1.3, 0.14), (0.9, 1.2, 0.12),
                                   (1.3, -1.0, 0.14), (1.7, 1.3, 0.13), (2.1, -0.9, 0.15),
                                   (2.5, 1.0, 0.15), (3.4, 0.8, 0.3)):  # fmt: skip
            wave += size * amp * np.exp(-0.5 * ((T_MS - lat - offset) / width) ** 2)
        if bump and spl in (50.0, 60.0):
            wave += 0.5 * size * np.exp(-0.5 * ((T_MS - (lat - 0.9)) / 0.08) ** 2)
        noise: np.ndarray = np.convolve(rng.normal(0.0, 1.0, T_MS.size), kernel, mode="same")
        waves.append(wave + 0.01 * noise / np.std(noise))
    return np.array(waves)


def test_p1_tracked_down_the_levels() -> None:
    """P1 is found at each level with a response, at the right latency, never moving earlier
    as the level falls, despite the earlier bump at 50-60 dB."""
    track = track_p1_n1(T_MS, series(), SPLS, min_latency_ms=2.2)
    found: np.ndarray = np.isfinite(track.p1_ms)
    assert list(found) == [True] * 6 + [False]  # no response at 30 dB
    expected: np.ndarray = np.array([p1_latency(s) for s in SPLS[:6]])
    np.testing.assert_allclose(track.p1_ms[:6], expected, atol=0.03)
    assert np.all(np.diff(track.p1_ms[:6]) >= 0)  # later as the level falls


def test_n1_is_the_trough_before_wave_2() -> None:
    """N1 is the trough 0.45 ms after P1, and P1 - N1 grows with level."""
    track = track_p1_n1(T_MS, series(), SPLS, min_latency_ms=2.2)
    np.testing.assert_allclose(track.n1_ms[:6] - track.p1_ms[:6], 0.45, atol=0.05)
    assert np.all(np.diff(track.p1n1_uv[:6]) < 0)  # SPLS are highest first


def test_order_of_levels_is_kept() -> None:
    """Results are in the order of the levels given, whatever that order is."""
    ascending = track_p1_n1(T_MS, series()[::-1], SPLS[::-1], min_latency_ms=2.2)
    descending = track_p1_n1(T_MS, series(), SPLS, min_latency_ms=2.2)
    np.testing.assert_array_equal(ascending.p1_ms, descending.p1_ms[::-1])


def test_noise_is_the_baseline_sd() -> None:
    """The noise is the baseline SD (20-25 ms), here the added noise of 0.01 µV."""
    track = track_p1_n1(T_MS, series(), SPLS, min_latency_ms=2.2)
    assert track.noise_sd_uv == pytest.approx(0.01, rel=0.1)


def test_polarity() -> None:
    """A series is flagged when its first large deflection is negative (leads reversed)."""
    assert not check_polarity(T_MS, series(bump=False), SPLS, min_latency_ms=2.2)
    assert check_polarity(T_MS, -series(bump=False), SPLS, min_latency_ms=2.2)


def test_p1_at_the_start_of_the_window() -> None:
    """A P1 just after min_latency_ms is found, not the next peak (run 1347 with 3.5 ms)."""
    track = track_p1_n1(T_MS, series(bump=False), SPLS, min_latency_ms=p1_latency(90.0) - 0.02)
    assert track.p1_ms[0] == pytest.approx(p1_latency(90.0), abs=0.03)


def test_p1n1_threshold() -> None:
    """The fit crosses the criterion between the levels around it, and the tracked threshold
    is the lowest level reaching it; a fit crossing below the lowest level is reported as
    that level, flagged; no response gives 100 for both."""
    levels: np.ndarray = np.array([20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0])
    amps: np.ndarray = np.array([np.nan, np.nan, 0.5, 1.5, 3.0, 4.5, 5.5, 6.0])
    fit, below, tracked, (xs, ys) = p1n1_threshold(levels, amps, criterion_uv=0.3)
    assert 30.0 < fit < 40.0 and not below and len(xs) == len(ys) > 0
    assert tracked == 40.0
    fit, below, tracked, _ = p1n1_threshold(levels[2:], amps[2:], criterion_uv=0.3)
    assert (fit, below, tracked) == (40.0, True, 40.0)
    fit, below, tracked, _ = p1n1_threshold(levels, np.full(8, 0.1), criterion_uv=0.3)
    assert (fit, below, tracked) == (100.0, False, 100.0)
    # a stray pick at 20 dB, below a level that fails, does not lower the tracked threshold
    stray: np.ndarray = np.array([0.5, np.nan, 0.5, 1.5, 3.0, 4.5, 5.5, 6.0])
    assert p1n1_threshold(levels, stray, criterion_uv=0.3)[2] == 40.0
