"""
ABRA's detection (Erra, Chen et al., "ABRA: Auditory Brainstem Response Analyzer",
github.com/ucsdmanorlab/abranalysis, ABRA.py), applied to ABRPlotting's series. Only ABRA's
detection is used: its two networks and the peak finding around them. ABRA's data reading
and plotting are not.

For each series, the first 10 ms after the latency reference of each trace is resampled to
244 points, as ABRA's interpolate_and_smooth does (linear when there are more samples,
a cubic spline when fewer), and scaled to 0-1 (ABRA standardizes and then min-max scales,
which is the same as min-max scaling):

* wave I network (PyTorch, waveI_cnn.pth): each trace, scaled alone, gives the index of
  wave I. Waves I-V are then the abra_n_peaks highest peaks of the trace smoothed with a
  Gaussian (abra_sigma_points), at least abra_peak_spacing_points apart, from
  abra_start_points before the predicted index; each peak's trough is the first trough
  (at least abra_trough_spacing_points apart) after it and before the next peak.
* threshold network (Keras, abr_thresholding.keras, run on Keras' PyTorch backend): the
  levels of the series, scaled together, each get a response probability; a level is a
  response above abra_response_cutoff. The threshold (threshold_ml_db) is the lowest
  response level, going down from the highest level and stopping at two non-responses in a
  row.

P1 and N1 are wave I's peak and trough. Their latencies are in ms from the latency reference
(the indexes of the 244 points are mapped back to the trace's time base), and the P1 - N1
amplitude is read from the trace in µV. The fit and tracked thresholds are made from these
amplitudes as for the tracker (peak_picking.p1n1_threshold, with the threshold factor x the
baseline SD).

Differences from ABRA.py, which are fixes: when no level is a response the threshold is NaN
(ABRA gives the highest level); the search start is kept inside the trace; a peak without a
trough has a NaN trough, so troughs stay with their peaks (ABRA leaves them out, shifting the
later ones); and the trace is cut at 10 ms (ABRA's max() kept all of a longer trace).

The models are read from the folder named by "abra_models" in this computer's table of
config/data_roots.toml, else from ../abranalysis/models next to this repository; ABRA's
repository has no license file, so its models are not copied here. Needs the abra
dependency group (uv sync --group abra).
"""

import os
import socket
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from abrplotting.detectors import BASELINE_FROM_START_MS, Detection
from abrplotting.peak_picking import baseline_sd, p1n1_threshold
from abrplotting.scan_data import DATA_ROOTS_FILE

ABRA_POINTS: int = 244  # the networks' input length
ABRA_WINDOW_MS: float = 10.0  # the time those points span, from the latency reference
WAVE1_MODEL: str = "waveI_cnn.pth"
THRESHOLD_MODEL: str = "abr_thresholding.keras"
DEFAULT_MODELS: Path = Path(__file__).resolve().parents[4] / "abranalysis" / "models"
# ABRA.py's settings of its wave I network (filters and dropouts)
CNN_SETTINGS: dict[str, float] = {
    "filter1": 128, "filter2": 32, "dropout1": 0.5, "dropout2": 0.3, "dropout_fc": 0.1,
}  # fmt: skip
_models: dict[str, Any] = {}  # loaded once: "wave1" (torch), "threshold" (keras)


def models_folder(path: Path = DATA_ROOTS_FILE, computer: str | None = None) -> Path:
    """Where ABRA's two model files are on this computer.

    Parameters
    ----------
    path : Path, optional
        the data roots file, by default DATA_ROOTS_FILE
    computer : str | None, optional
        computer name, by default this computer's host name without its domain

    Returns
    -------
    Path
        "abra_models" from the computer's table, else DEFAULT_MODELS
    """
    if computer is None:
        computer = socket.gethostname().split(".")[0]
    with open(path, "rb") as fh:
        config: dict = tomllib.load(fh)
    return Path(config.get(computer, {}).get("abra_models", DEFAULT_MODELS))


def load_models() -> dict[str, Any]:
    """Load ABRA's wave I network (PyTorch) and threshold network (Keras on the PyTorch
    backend), once.

    Returns
    -------
    dict[str, Any]
        "wave1": the wave I network, in evaluation mode; "threshold": the threshold network

    Raises
    ------
    FileNotFoundError
        if a model file is not in models_folder()
    ImportError
        if torch or keras is not installed (uv sync --group abra)
    """
    if _models:
        return _models
    os.environ.setdefault("KERAS_BACKEND", "torch")  # before keras is imported
    import keras
    import torch
    from torch import nn

    class CNN(nn.Module):
        """ABRA.py's wave I network (same layers, so its saved weights load)."""

        def __init__(self, filter1: int, filter2: int, dropout1: float, dropout2: float,
                     dropout_fc: float) -> None:  # fmt: skip
            super().__init__()
            self.conv1 = nn.Conv1d(1, filter1, kernel_size=3, stride=1, padding=1)
            self.pool = nn.MaxPool1d(kernel_size=2, stride=2, padding=0)
            self.conv2 = nn.Conv1d(filter1, filter2, kernel_size=3, stride=1, padding=1)
            self.fc1 = nn.Linear(filter2 * 61, 128)
            self.fc2 = nn.Linear(128, 1)
            self.dropout1 = nn.Dropout(dropout1)
            self.dropout2 = nn.Dropout(dropout2)
            self.dropout_fc = nn.Dropout(dropout_fc)
            self.batch_norm1 = nn.BatchNorm1d(filter1)
            self.batch_norm2 = nn.BatchNorm1d(filter2)

        def forward(self, x: Any) -> Any:
            x = self.pool(nn.functional.relu(self.batch_norm1(self.conv1(x))))
            x = self.dropout1(x)
            x = self.pool(nn.functional.relu(self.batch_norm2(self.conv2(x))))
            x = self.dropout2(x)
            x = x.view(-1, self.fc1.in_features)
            x = nn.functional.relu(self.fc1(x))
            x = self.dropout_fc(x)
            return self.fc2(x)

    folder: Path = models_folder()
    for name in (WAVE1_MODEL, THRESHOLD_MODEL):
        if not Path(folder, name).is_file():
            raise FileNotFoundError(
                f"ABRA model {name} not found in {folder!s}; set abra_models in "
                f"{DATA_ROOTS_FILE.name} to the folder holding ABRA's models"
            )
    wave1: Any = CNN(**CNN_SETTINGS)
    wave1.load_state_dict(torch.load(Path(folder, WAVE1_MODEL), weights_only=True))
    wave1.eval()
    _models["wave1"] = wave1
    _models["threshold"] = keras.models.load_model(Path(folder, THRESHOLD_MODEL))
    _models["torch"] = torch
    return _models


def resample(trace: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resample a trace to ABRA_POINTS points as ABRA's interpolate_and_smooth does.

    Parameters
    ----------
    trace : np.ndarray
        the samples

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        the ABRA_POINTS values, and the position of each in the trace (in samples), to map
        an index back to a time
    """
    n: int = len(trace)
    if n > ABRA_POINTS:  # linear, at ABRA's points (it drops the last two of 246)
        positions: np.ndarray = np.linspace(0, n, ABRA_POINTS + 2)[:ABRA_POINTS]
        return np.interp(positions, np.arange(n), trace), positions
    if n < ABRA_POINTS:  # fewer samples: a cubic spline
        positions = np.linspace(0, n - 1, ABRA_POINTS)
        return CubicSpline(np.arange(n), trace)(positions), positions
    return np.asarray(trace, dtype=float), np.arange(n, dtype=float)


def detect(
    t_ms: np.ndarray,
    waves_uv: np.ndarray,
    spls: np.ndarray,
    excluded_levels: np.ndarray,
    params: dict[str, object],
    stimulus: str,
) -> Detection:
    """Find waves I-V and their troughs, and ABRA's threshold, in a series, leaving out the
    traces excluded by hand.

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
        the member's resolved parameters (ABRA's settings and the threshold factors)
    stimulus : str
        "click" or "tone"

    Returns
    -------
    Detection
        P1 (wave I) and N1 (its trough) latencies and P1-N1 amplitudes at each level, the
        fit and tracked thresholds from them, ABRA's threshold (threshold_ml_db), and in
        extra, at each level (None where excluded): "peaks_ms" and "troughs_ms" (waves I-V
        and their troughs, null where not found), "wave1_index" (the network's prediction,
        of the 244 points), "probability" (the threshold network's) and "response" (True at
        the levels the threshold counts: above abra_response_cutoff and at or above
        threshold_ml_db)
    """
    n_levels: int = len(spls)
    keep: np.ndarray = ~np.asarray(excluded_levels, dtype=bool)
    p1_ms: np.ndarray = np.full(n_levels, np.nan)
    n1_ms: np.ndarray = np.full(n_levels, np.nan)
    p1n1_uv: np.ndarray = np.full(n_levels, np.nan)
    extra: dict[str, list] = {
        key: [None] * n_levels
        for key in ("peaks_ms", "troughs_ms", "wave1_index", "probability", "response")
    }
    if not np.any(keep):
        return Detection(p1_ms, n1_ms, p1n1_uv, np.nan, False, np.nan, extra=extra)
    models: dict[str, Any] = load_models()
    torch: Any = models["torch"]
    window: np.ndarray = np.flatnonzero((t_ms >= 0.0) & (t_ms < ABRA_WINDOW_MS))
    dt_ms: float = float(t_ms[1] - t_ms[0])
    n_peaks: int = int(params["abra_n_peaks"])
    resampled: dict[int, np.ndarray] = {}
    for j in np.flatnonzero(keep):
        values, positions = resample(waves_uv[j, window])
        resampled[int(j)] = values
        scaled: np.ndarray = (values - values.min()) / (values.max() - values.min())
        with torch.no_grad():
            output = models["wave1"](
                torch.tensor(scaled, dtype=torch.float32).reshape(1, 1, ABRA_POINTS)
            )
        wave1: int = round(float(output.numpy()[0][0]))  # ABRA rounds the prediction
        smoothed: np.ndarray = gaussian_filter1d(scaled, sigma=float(params["abra_sigma_points"]))
        start: int = min(max(wave1 - int(params["abra_start_points"]), 0), ABRA_POINTS - 1)
        peaks, _ = find_peaks(smoothed[start:], distance=int(params["abra_peak_spacing_points"]))
        peaks = np.sort(peaks[np.argsort(smoothed[peaks + start])[-n_peaks:]] + start)
        troughs, _ = find_peaks(-smoothed, distance=int(params["abra_trough_spacing_points"]))
        trough_of: list[int | None] = []
        for k, peak in enumerate(peaks):
            end: int = int(peaks[k + 1]) if k + 1 < len(peaks) else ABRA_POINTS
            after: np.ndarray = troughs[(troughs > peak) & (troughs < end)]
            trough_of.append(int(after[0]) if len(after) > 0 else None)
        # each of the 244 points' time, ms from the latency reference
        point_ms: np.ndarray = t_ms[window[0]] + positions * dt_ms
        peaks_ms: list[float] = [float(point_ms[peak]) for peak in peaks]
        troughs_ms: list[float | None] = [
            None if t is None else float(point_ms[t]) for t in trough_of
        ]
        extra["peaks_ms"][j] = peaks_ms
        extra["troughs_ms"][j] = troughs_ms
        extra["wave1_index"][j] = wave1
        if len(peaks_ms) > 0 and troughs_ms[0] is not None:
            p1_ms[j], n1_ms[j] = peaks_ms[0], troughs_ms[0]
            p1n1_uv[j] = float(
                np.interp(p1_ms[j], t_ms, waves_uv[j]) - np.interp(n1_ms[j], t_ms, waves_uv[j])
            )
    # the threshold network: the levels scaled together
    kept: list[int] = sorted(resampled)
    stack: np.ndarray = np.array([resampled[j] for j in kept])
    stack = (stack - stack.min()) / (stack.max() - stack.min())
    probability: np.ndarray = (
        models["threshold"].predict(stack[:, :, np.newaxis].astype("float32"), verbose=0).ravel()
    )
    threshold_ml: float = np.nan
    previous_response: bool | None = None
    for k in np.argsort(spls[kept])[::-1]:  # highest level first
        if probability[k] > float(params["abra_response_cutoff"]):
            threshold_ml, previous_response = float(spls[kept][k]), True
        elif previous_response is False:
            break  # two levels in a row without a response
        else:
            previous_response = False
    for k in range(len(kept)):
        extra["probability"][kept[k]] = float(probability[k])
        extra["response"][kept[k]] = bool(
            probability[k] > float(params["abra_response_cutoff"])
            and spls[kept][k] >= threshold_ml  # False when there is no threshold (NaN)
        )
    noise_sd_uv: float = baseline_sd(
        t_ms,
        waves_uv[keep],
        (t_ms[0] + BASELINE_FROM_START_MS[0], t_ms[0] + BASELINE_FROM_START_MS[1]),
    )
    criterion_uv: float = float(params[f"{stimulus:s}_threshold_factor"]) * noise_sd_uv
    threshold_p1n1, at_or_below, threshold_tracked, _ = p1n1_threshold(
        spls[keep], p1n1_uv[keep], criterion_uv
    )
    return Detection(
        p1_ms, n1_ms, p1n1_uv, threshold_p1n1, at_or_below, threshold_tracked,
        threshold_ml_db=threshold_ml, extra=extra,
    )  # fmt: skip
