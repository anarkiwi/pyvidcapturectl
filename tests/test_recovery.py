"""Capture-clock recovery from integer frame brackets."""

# pylint: disable=missing-function-docstring
from types import SimpleNamespace

import numpy as np
import pytest

from pyvidcapturectl import recovery

T = 33_333_333
EPOCH = 1_700_000_000_000_000_001
PERIODS = (T - 66, T + 66)


def run(first, last, latency, phase, base=0):
    """Bracket each start with the two surrounding samples of a double-rate capture."""
    n = np.arange(first, last + 1, dtype=np.int64)
    ticks = -((2 * (phase - latency - n * T)) // T)
    lo = EPOCH + phase + (ticks - 1) * T // 2
    hi = EPOCH + phase + ticks * T // 2
    return recovery.Brackets(lo, hi, n - base)


@pytest.mark.parametrize(
    "middle,tail,expected",
    [
        ((2, 5), (4, 9), [400]),
        ((9, 3), (1, 12), [400, 401]),
        ((2, 5), (70, 9), []),
    ],
)
def test_offsets_with_a_missing_event(middle, tail, expected):
    lead = run(0, 299, 0, 1_000_000)
    mid = run(400, 8999, *(x * 1_000_000 for x in middle), base=400)
    end = run(9100, 9199, *(x * 1_000_000 for x in tail))
    mid.n[4000] = -1
    observed = recovery.Brackets.of(mid.lo, mid.hi, mid.n)
    assert observed.n.size == 8599
    assert recovery.candidates([lead, end], observed, PERIODS) == expected


def test_fractional_period_and_large_indices(monkeypatch):
    n = np.array([4_000_000, 4_000_004, 4_004_000], dtype=np.int64)
    starts = EPOCH + T * n + n // 4
    lead = recovery.Brackets(starts, starts, n)
    mid = recovery.Brackets(starts + 17, starts + 17, n + 12)
    assert recovery.latency(mid, T + 0.25, -12) == (EPOCH + 17, EPOCH + 17)
    solve = recovery.linprog

    def check(cost, **kwargs):
        for data in (cost, kwargs["A_ub"], kwargs["b_ub"], kwargs["bounds"]):
            assert data.dtype == np.float32
        assert np.abs(kwargs["A_ub"]).max() <= 1
        assert np.abs(kwargs["b_ub"]).max() < 17
        return solve(cost, **kwargs)

    monkeypatch.setattr(recovery, "linprog", check)
    assert recovery.candidates([lead], mid, PERIODS) == [-12]
    assert not recovery.candidates([lead], mid, (T, T))


def test_invalid_and_empty_inputs():
    with pytest.raises(ValueError, match="one lower"):
        recovery.Brackets([0], [1], [])
    empty = recovery.Brackets([], [], [])
    assert not recovery.candidates([empty], empty, PERIODS)
    with pytest.raises(ValueError, match="positive"):
        recovery.candidates([], empty, (0, 1))


def test_solver_failure(monkeypatch):
    monkeypatch.setattr(recovery, "linprog", lambda *a, **kw: SimpleNamespace(status=4, message="failure"))
    event = recovery.Brackets([0], [1], [0])
    with pytest.raises(RuntimeError, match="failure"):
        recovery.candidates([event], event, PERIODS)
