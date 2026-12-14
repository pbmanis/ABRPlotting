"""
Find P1 and N1 in an ABR series by tracking them from the highest level down.

P1 is the first positive wave, N1 the trough that follows it, before wave 2. As the level
falls, the whole response moves later and wave 1 shrinks, so P1 is found at the highest
level first and then searched for at each lower level only in a window around the previous
level's P1 (from before_ms earlier to after_ms later). The latency therefore cannot jump to
an earlier bump. Where no peak in the window clears the noise, P1 and N1 are not found
(NaN) for that level, and the next level is searched around the last P1 found.

A peak counts only if it clears the noise: its prominence must be at least noise_factor x
the baseline SD (the SD in the baseline window, by default 20-25 ms, averaged over levels;
noise_factor defaults to 2.5, like the threshold factor). At the highest level a peak must
also have at least relative_prominence x the largest prominence in the window, so a small
early bump is not taken for P1. The wave-2 peak that ends the search for N1 must clear the
noise too.

Peaks are looked for from EDGE_PAD_MS before each window, but only those inside the window
are accepted: a peak at the very start of a window could not otherwise be seen rising, and
the next peak would be taken instead.

check_polarity flags a series whose first large deflection after the minimum latency is
negative, which is what recording leads reversed would give. It only flags; whether to invert
a subject is decided by hand (the invert parameter).

p1n1_threshold finds two thresholds from the tracked P1-N1 amplitudes: where a Hill fit
crosses threshold factor x baseline SD, and the lowest level whose P1-N1 reaches it.

This is a separate picker from Analyzer.get_triphasic (peakdetect), which it does not change.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from abrplotting.fit_thresholds import fit_thresholds

EDGE_PAD_MS: float = 0.3  # peaks are looked for this much before a window, to see them rise


@dataclass
class PeakTrack:
    """P1 and N1 of one series, in the order of the levels given."""

    p1_ms: np.ndarray  # P1 latency at each level (NaN where not found)
    n1_ms: np.ndarray  # N1 latency at each level
    p1n1_uv: np.ndarray  # P1 - N1 amplitude, µV
    noise_sd_uv: float  # the mean baseline SD, µV
    noise_criterion_uv: float  # the prominence a peak must reach (noise_factor x SD), µV


def baseline_sd(t_ms: np.ndarray, waves_uv: np.ndarray, baseline_ms: tuple[float, float]) -> float:
    """The SD in the baseline window, averaged over levels (µV).

    Parameters
    ----------
    t_ms : np.ndarray
        time base, ms
    waves_uv : np.ndarray
        waveforms, µV, one row per level
    baseline_ms : tuple[float, float]
        the baseline window, ms; the last 5 ms of the trace if it ends before the window

    Returns
    -------
    float
        the mean SD, µV
    """
    if t_ms[-1] < baseline_ms[0]:
        baseline_ms = (t_ms[-1] - 5.0, t_ms[-1])
    window: np.ndarray = (t_ms >= baseline_ms[0]) & (t_ms <= baseline_ms[1])
    return float(np.nanmean(np.std(waves_uv[:, window], axis=1)))


def track_p1_n1(
    t_ms: np.ndarray,
    waves_uv: np.ndarray,
    spls: np.ndarray,
    min_latency_ms: float,
    first_window_ms: float = 3.0,
    before_ms: float = 0.2,
    after_ms: float = 0.5,
    n1_window_ms: float = 1.2,
    noise_factor: float = 2.5,
    relative_prominence: float = 0.25,
    baseline_ms: tuple[float, float] = (20.0, 25.0),
) -> PeakTrack:
    """Find P1 and N1 at each level, tracking P1 from the highest level down.

    Parameters
    ----------
    t_ms : np.ndarray
        time base, ms
    waves_uv : np.ndarray
        waveforms, µV, one row per level, positive up (after any inversion)
    spls : np.ndarray
        the level of each waveform, dB SPL
    min_latency_ms : float
        P1 is not looked for earlier than this
    first_window_ms : float, optional
        at the highest level, P1 is looked for from min_latency_ms to min_latency_ms plus
        this, by default 3.0
    before_ms : float, optional
        at lower levels, the window starts this much before the previous P1, by default 0.2
    after_ms : float, optional
        and ends this much after it, by default 0.5
    n1_window_ms : float, optional
        N1 is the lowest point between P1 and the next positive peak (wave 2), looked for
        no further than this after P1, by default 1.2
    noise_factor : float, optional
        a peak's prominence must be at least this times the baseline SD, by default 2.5
    relative_prominence : float, optional
        at the highest level, a peak must also have at least this fraction of the largest
        prominence in the window, by default 0.25
    baseline_ms : tuple[float, float], optional
        the baseline window, ms, by default (20.0, 25.0)

    Returns
    -------
    PeakTrack
        P1 and N1 latencies and the P1 - N1 amplitude at each level, in the order given
    """
    n_levels: int = len(spls)
    p1_ms: np.ndarray = np.full(n_levels, np.nan)
    n1_ms: np.ndarray = np.full(n_levels, np.nan)
    p1n1_uv: np.ndarray = np.full(n_levels, np.nan)
    noise_sd: float = baseline_sd(t_ms, waves_uv, baseline_ms)
    noise: float = noise_factor * noise_sd
    previous: float | None = None  # the last P1 found, ms
    for j in np.argsort(spls)[::-1]:  # highest level first
        wave: np.ndarray = waves_uv[j]
        if previous is None:
            start, end = min_latency_ms, min_latency_ms + first_window_ms
        else:
            start, end = max(min_latency_ms, previous - before_ms), previous + after_ms
        window: np.ndarray = np.flatnonzero((t_ms >= start - EDGE_PAD_MS) & (t_ms <= end))
        if len(window) < 3:
            continue
        peaks, properties = find_peaks(wave[window], prominence=noise)
        inside: np.ndarray = t_ms[window[peaks]] >= start  # the pad only shows the rise
        peaks, prominences = peaks[inside], properties["prominences"][inside]
        if len(peaks) == 0:
            continue
        if previous is None:  # the highest level: ignore small bumps
            peaks = peaks[prominences >= relative_prominence * prominences.max()]
        p1: int = int(window[peaks[0]])  # the earliest peak that qualifies
        # N1: the lowest point before the next positive peak (wave 2) or the window end
        after: np.ndarray = np.flatnonzero((t_ms > t_ms[p1]) & (t_ms <= t_ms[p1] + n1_window_ms))
        if len(after) < 3:
            continue
        next_peaks, _ = find_peaks(wave[after], prominence=noise)
        stop: int = int(after[next_peaks[0]]) if len(next_peaks) > 0 else int(after[-1])
        n1: int = p1 + int(np.argmin(wave[p1 : stop + 1]))
        p1_ms[j], n1_ms[j] = t_ms[p1], t_ms[n1]
        p1n1_uv[j] = wave[p1] - wave[n1]
        previous = float(t_ms[p1])
    return PeakTrack(
        p1_ms=p1_ms,
        n1_ms=n1_ms,
        p1n1_uv=p1n1_uv,
        noise_sd_uv=noise_sd,
        noise_criterion_uv=noise,
    )


def check_polarity(
    t_ms: np.ndarray,
    waves_uv: np.ndarray,
    spls: np.ndarray,
    min_latency_ms: float,
    first_window_ms: float = 3.0,
    large_fraction: float = 0.5,
) -> bool:
    """Flag a series whose response seems upside down (recording leads reversed).

    At the highest level, the first deflection after min_latency_ms that reaches
    large_fraction of the largest absolute value in the window is found; the series is
    flagged if that deflection is negative.

    Parameters
    ----------
    t_ms : np.ndarray
        time base, ms
    waves_uv : np.ndarray
        waveforms, µV, one row per level, after any inversion already set
    spls : np.ndarray
        the level of each waveform, dB SPL
    min_latency_ms : float
        the start of the window, ms
    first_window_ms : float, optional
        the length of the window, by default 3.0
    large_fraction : float, optional
        the fraction of the largest absolute value that counts as large, by default 0.5

    Returns
    -------
    bool
        True if the first large deflection is negative
    """
    wave: np.ndarray = waves_uv[int(np.argmax(spls))]
    window: np.ndarray = (t_ms >= min_latency_ms) & (t_ms <= min_latency_ms + first_window_ms)
    segment: np.ndarray = wave[window] - np.median(wave[window])
    large: np.ndarray = np.flatnonzero(np.abs(segment) >= large_fraction * np.abs(segment).max())
    return bool(segment[large[0]] < 0)


def p1n1_threshold(
    spls: np.ndarray, p1n1_uv: np.ndarray, criterion_uv: float
) -> tuple[float, bool, float, tuple[np.ndarray, np.ndarray]]:
    """The thresholds from the P1-N1 amplitudes: where a Hill fit to them crosses the
    criterion, and the lowest level whose tracked P1-N1 reaches it.

    Levels where no P1 was found count as amplitude 0. The fit is fit_thresholds' (a Hill
    function, crossing looked for from 1 to 90 dB in 1 dB steps; above 90 dB, or none, gives
    100). A crossing below the lowest level tested is reported as that level, flagged. The
    tracked threshold is the more conservative of the two: going down from the highest level,
    the last level before the first one that does not reach the criterion (a stray noise pick
    at a lower level does not count); 100 if the highest level does not reach it.

    Parameters
    ----------
    spls : np.ndarray
        the levels, dB SPL
    p1n1_uv : np.ndarray
        the P1 - N1 amplitude at each level, µV (NaN where no P1 was found)
    criterion_uv : float
        the amplitude a response must reach (threshold factor x baseline SD), µV

    Returns
    -------
    tuple[float, bool, float, tuple[np.ndarray, np.ndarray]]
        the fit threshold (dB SPL); True if it is at or below the lowest level tested; the
        tracked threshold (dB SPL); and the fitted curve (levels, µV), empty if there were
        too few levels to fit (the fit threshold is then the tracked one)
    """
    amplitudes: np.ndarray = np.nan_to_num(np.asarray(p1n1_uv, dtype=float), nan=0.0)
    levels: np.ndarray = np.asarray(spls, dtype=float)
    tracked: float = 100.0
    for j in np.argsort(levels)[::-1]:  # down from the highest level, to the first failure
        if amplitudes[j] < criterion_uv:
            break
        tracked = float(levels[j])
    if len(levels) < 3:  # too few levels for a 3-parameter fit
        return tracked, False, tracked, (np.array([]), np.array([]))
    threshold, (xs, ys) = fit_thresholds(list(levels), amplitudes, criterion_uv)
    lowest: float = float(levels.min())
    curve: tuple[np.ndarray, np.ndarray] = (np.asarray(xs), np.asarray(ys))
    if threshold < lowest:
        return lowest, True, tracked, curve
    return float(threshold), False, tracked, curve
