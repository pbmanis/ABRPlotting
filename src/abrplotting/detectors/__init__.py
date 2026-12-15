"""
Detection methods: how P1 and N1 (and, for some methods, more peaks) are found in one series
(a click run, or one frequency of a tone run) and how its thresholds are made.

Every method takes the same input (detect) and returns a Detection, so the rest of the
analysis, the saved analyses and the plots do not depend on the method. A method that needs
the data in another form (ABRA: 244 points over 10 ms, scaled) prepares it itself. Each
dataset is analyzed with one method (datasets.analysis_method); the saved analyses of the
methods are kept side by side (analyses.method), so they can be compared.

Methods (METHODS)::

    tracker   P1 tracked down from the highest level (peak_picking.track_p1_n1); the fit
              and tracked thresholds from its P1-N1 amplitudes
    abra      ABRA (Erra, Chen et al., ucsdmanorlab/abranalysis): a network predicts wave I,
              then waves I-V and their troughs are found in the smoothed trace; a second
              network gives each level a response probability, and its threshold is a third
              one (threshold_ml_db). The fit and tracked thresholds are made from its P1-N1
              amplitudes, as for the tracker (detectors.abra)

To add a method: a module here with a detect function of this signature, an entry in
METHODS, and the prefix of its own parameters in METHOD_PARAMETERS (analysis_params
columns, set for a dataset only).
"""

from dataclasses import dataclass, field

import numpy as np

# method -> the name shown (the Analysis method list); the first is the default
METHODS: dict[str, str] = {"tracker": "P1/N1 tracker", "abra": "ABRA (machine learning)"}
# method -> the prefix of the analysis parameters only it uses
METHOD_PARAMETERS: dict[str, str] = {"abra": "abra_"}
# the baseline window for the noise SD, ms from the start of the trace (the samples it covered
# before times were measured from the latency reference)
BASELINE_FROM_START_MS: tuple[float, float] = (20.0, 25.0)


@dataclass
class Detection:
    """The peaks and thresholds of one series, at each of its levels (in the order given)."""

    p1_ms: np.ndarray  # P1 latency at each level (NaN where not found or excluded)
    n1_ms: np.ndarray  # N1 latency at each level
    p1n1_uv: np.ndarray  # P1 - N1 amplitude at each level, µV
    threshold_p1n1_db: float  # the fit threshold, from the P1-N1 amplitudes
    threshold_p1n1_at_or_below: bool  # True if it is below the lowest level
    threshold_tracked_db: float  # the lowest level whose P1-N1 reaches the criterion
    threshold_ml_db: float = np.nan  # the method's own threshold (ABRA's network), if any
    extra: dict = field(default_factory=dict)  # the method's other output, saved as JSON


def detect(
    method: str,
    t_ms: np.ndarray,
    waves_uv: np.ndarray,
    spls: np.ndarray,
    excluded_levels: np.ndarray,
    params: dict[str, object],
    stimulus: str,
) -> Detection:
    """Find the peaks and thresholds of one series with a method, leaving out the traces
    excluded by hand.

    Parameters
    ----------
    method : str
        a key of METHODS
    t_ms : np.ndarray
        time base, ms from the latency reference
    waves_uv : np.ndarray
        the waveforms, µV, one row per level
    spls : np.ndarray
        the levels, dB SPL
    excluded_levels : np.ndarray
        True for each trace excluded by hand
    params : dict[str, object]
        the member's resolved parameters
    stimulus : str
        "click" or "tone"

    Returns
    -------
    Detection
        the peaks and thresholds

    Raises
    ------
    KeyError
        if the method is not one of METHODS
    """
    if method not in METHODS:
        raise KeyError(f"unknown analysis method {method!r}; known: {', '.join(METHODS)}")
    if method == "abra":  # imported only when used: it needs the abra dependency group
        from abrplotting.detectors import abra

        return abra.detect(t_ms, waves_uv, spls, excluded_levels, params, stimulus)
    from abrplotting.detectors import tracker

    return tracker.detect(t_ms, waves_uv, spls, excluded_levels, params, stimulus)
