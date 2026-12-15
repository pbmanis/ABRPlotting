"""
The P1/N1 tracker: P1 is tracked down from the highest level (peak_picking.track_p1_n1), and
the fit and tracked thresholds are made from its P1-N1 amplitudes (peak_picking.p1n1_threshold).
This is the analysis that was dataset_analysis.pick_thresholds.
"""

import numpy as np

from abrplotting.detectors import BASELINE_FROM_START_MS, Detection
from abrplotting.peak_picking import PeakTrack, p1n1_threshold, track_p1_n1


def detect(
    t_ms: np.ndarray,
    waves_uv: np.ndarray,
    spls: np.ndarray,
    excluded_levels: np.ndarray,
    params: dict[str, object],
    stimulus: str,
) -> Detection:
    """Pick P1 and N1 (peak_picking.track_p1_n1) and find the P1-N1 thresholds
    (peak_picking.p1n1_threshold) of a series, leaving out the traces excluded by hand.

    Parameters
    ----------
    t_ms : np.ndarray
        time base, ms from the latency reference (from the start of the trace)
    waves_uv : np.ndarray
        the waveforms, µV, one row per level
    spls : np.ndarray
        the levels, dB SPL
    excluded_levels : np.ndarray
        True for each trace excluded by hand
    params : dict[str, object]
        the member's resolved parameters (the picker settings and threshold factors)
    stimulus : str
        "click" or "tone"

    Returns
    -------
    Detection
        P1 and N1 latencies and P1-N1 amplitudes at each level (NaN where not found or
        excluded), the fit threshold, whether it is below the lowest level, and the tracked
        threshold (NaN when every trace is excluded)
    """
    keep: np.ndarray = ~np.asarray(excluded_levels, dtype=bool)
    p1_ms: np.ndarray = np.full(len(spls), np.nan)
    n1_ms: np.ndarray = np.full(len(spls), np.nan)
    p1n1_uv: np.ndarray = np.full(len(spls), np.nan)
    if not np.any(keep):
        return Detection(p1_ms, n1_ms, p1n1_uv, np.nan, False, np.nan)
    track: PeakTrack = track_p1_n1(
        t_ms,
        waves_uv[keep],
        spls[keep],
        float(params["min_latency_ms"]),
        first_window_ms=float(params["p1_first_window_ms"]),
        before_ms=float(params["p1_before_ms"]),
        after_ms=float(params["p1_after_ms"]),
        noise_factor=float(params["p1_noise_factor"]),
        baseline_ms=(t_ms[0] + BASELINE_FROM_START_MS[0], t_ms[0] + BASELINE_FROM_START_MS[1]),
    )
    p1_ms[keep], n1_ms[keep], p1n1_uv[keep] = track.p1_ms, track.n1_ms, track.p1n1_uv
    criterion_uv: float = float(params[f"{stimulus:s}_threshold_factor"]) * track.noise_sd_uv
    threshold_p1n1, at_or_below, threshold_tracked, _ = p1n1_threshold(
        spls[keep], track.p1n1_uv, criterion_uv
    )
    return Detection(p1_ms, n1_ms, p1n1_uv, threshold_p1n1, at_or_below, threshold_tracked)
