"""Tests for averaging a member's repeated runs (abrplotting.dataset_analysis.average_runs)."""

import numpy as np
import pytest

from abrplotting.dataset_analysis import AVERAGE_RUN, LevelSeries, average_runs, series_rows
from abrplotting.db_reader import READER_DEFAULTS

# bug fixed 2026-12-15: times are measured from the latency reference (the stimulus onset,
# 1 ms into the trace), so the trace starts at -1 ms; the response is where it was
# T_MS: np.ndarray = np.arange(0.0, 12.0, 0.02)
# SHAPE: np.ndarray = np.where(
#     T_MS > 2.0, np.sin(2 * np.pi * (T_MS - 2.0)) * np.exp(-(T_MS - 2.0)), 0.0
# )
TRACE_MS: np.ndarray = np.arange(0.0, 12.0, 0.02)  # from the start of the trace
T_MS: np.ndarray = TRACE_MS - 1.0
SHAPE: np.ndarray = np.where(
    TRACE_MS > 2.0, np.sin(2 * np.pi * (TRACE_MS - 2.0)) * np.exp(-(TRACE_MS - 2.0)), 0.0
)


def run(name: str, spls: list[float], gains: list[float], sweeps: float) -> LevelSeries:
    """A 16 kHz tone run of s1: SHAPE times each gain, with the same sweeps at every level."""
    n: int = len(spls)
    return LevelSeries(
        subject="s1", run=name, frequency_hz=16000.0, group="Sham", excluded=False,
        exclude_reason=None, spls=np.array(spls), t_ms=T_MS,
        waves_uv=np.array([gain * SHAPE for gain in gains]), threshold_db=np.nan,
        p1_ms=np.full(n, np.nan), n1_ms=np.full(n, np.nan), p1n1_uv=np.full(n, np.nan),
        excluded_levels=np.zeros(n, dtype=bool), wave1_pn_uv=np.full(n, 1.0),
        sweeps=np.full(n, sweeps),
    )  # fmt: skip


def test_average_is_weighted_by_sweeps() -> None:
    """At each level the runs' traces are averaged by their sweeps, leaving out excluded
    traces; a level in one run (or not excluded in one run only) is that run's trace."""
    a: LevelSeries = run("2025-07-29_000", [30.0, 50.0, 70.0], [1.0, 2.0, 3.0], 512.0)
    a.excluded_levels = np.array([False, True, False])  # 50 dB excluded in run 000
    b: LevelSeries = run("2025-07-29_001", [50.0, 70.0, 90.0], [4.0, 5.0, 6.0], 7.0)
    averages, problems = average_runs([a, b], dict(READER_DEFAULTS), "tone")
    assert problems == []
    assert len(averages) == 1 and a.in_average and b.in_average
    average: LevelSeries = averages[0]
    assert (average.run, average.frequency_hz) == (AVERAGE_RUN, 16000.0)
    assert average.spls.tolist() == [30.0, 50.0, 70.0, 90.0]
    assert average.sweeps.tolist() == [512.0, 7.0, 519.0, 7.0]
    gains: list[float] = [1.0, 4.0, (512.0 * 3.0 + 7.0 * 5.0) / 519.0, 6.0]
    assert np.allclose(average.waves_uv, np.array([gain * SHAPE for gain in gains]))
    assert np.isfinite(average.p1_ms[-1])  # picked like a run
    # an average has a results row at every level (it has no wave1_pn_uv)
    rows: list[dict] = series_rows(average, {"animal_identifier": None, "group_name": "Sham",
                                             "strain": None, "sex": None, "age_days": None},
                                   "Reggie_NIHL")  # fmt: skip
    assert [row["spl"] for row in rows] == [30.0, 50.0, 70.0, 90.0]


def test_excluded_run_and_time_bases() -> None:
    """A run excluded by hand is not averaged (one run left: no average); runs with
    different time bases are not averaged, and that is reported."""
    a: LevelSeries = run("2025-07-29_000", [30.0, 50.0], [1.0, 2.0], 512.0)
    b: LevelSeries = run("2025-07-29_001", [30.0, 50.0], [1.0, 2.0], 512.0)
    b.run_excluded = True
    averages, problems = average_runs([a, b], dict(READER_DEFAULTS), "tone")
    assert averages == [] and problems == [] and not a.in_average
    b.run_excluded = False
    b.t_ms = T_MS * 0.5  # another sample rate
    averages, problems = average_runs([a, b], dict(READER_DEFAULTS), "tone")
    assert averages == []
    assert problems == [
        ("s1", AVERAGE_RUN, "runs at 16000 Hz have different time bases: not averaged")
    ]


@pytest.mark.parametrize("excluded", [[True, True], [True, False]])
def test_every_trace_excluded_at_a_level(excluded: list[bool]) -> None:
    """A level whose traces are all excluded is left out of the average."""
    a: LevelSeries = run("2025-07-29_000", [30.0, 50.0], [1.0, 2.0], 512.0)
    b: LevelSeries = run("2025-07-29_001", [30.0, 50.0], [1.0, 2.0], 512.0)
    a.excluded_levels = np.array([True, excluded[0]])
    b.excluded_levels = np.array([True, excluded[1]])
    averages, _ = average_runs([a, b], dict(READER_DEFAULTS), "tone")
    if all(excluded):
        assert averages == [] and not a.in_average  # nothing left: the runs stand alone
    else:
        assert averages[0].spls.tolist() == [50.0]
