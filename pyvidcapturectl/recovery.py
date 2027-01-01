"""Recover the frame numbering of an unmarked run between marked runs on one capture clock."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor

import numpy as np
from scipy.optimize import linprog

__all__ = ["Brackets", "candidates", "latency"]

_MS = np.float32(1_000_000)


@dataclass(frozen=True)
class Brackets:
    """Integer nanosecond bounds on frame starts, with frame numbers in run-local coordinates."""

    lo: np.ndarray
    hi: np.ndarray
    n: np.ndarray

    def __post_init__(self):
        for name in ("lo", "hi", "n"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.int64))
        if self.lo.shape != self.hi.shape or self.lo.shape != self.n.shape or self.n.ndim != 1:
            raise ValueError("Expected one lower and upper bound per frame number")

    @classmethod
    def of(cls, lo: np.ndarray, hi: np.ndarray, n: np.ndarray) -> Brackets:
        """Keep only observations whose frame identifier is nonnegative."""
        named = np.asarray(n) >= 0
        return cls(np.asarray(lo)[named], np.asarray(hi)[named], np.asarray(n)[named])


def _period(value):
    """Split a caller's period without quantizing its absolute value to float32."""
    return Fraction(*value.as_integer_ratio()) if hasattr(value, "as_integer_ratio") else Fraction(int(value))


def latency(b: Brackets, period: float, shift: int = 0) -> tuple[int, int]:
    """Admitted latency interval in ns, including clock origin, with frame numbers n + shift."""
    rate = _period(period)
    whole = round(rate)
    first = int(b.n[0])
    base, phase = divmod((first + shift) * rate, 1)
    n = b.n - first
    drift = np.multiply(n, np.float32(rate - whole), dtype=np.float32) + np.float32(phase)
    offset = n * whole + np.rint(drift).astype(np.int64)
    return int(np.max(b.lo - offset)) - base, int(np.min(b.hi - offset)) - base


def _reach(end: Brackets, mid: Brackets, periods) -> tuple[int, int]:
    """Necessary shift bounds from a pair of events, including a half-period of relock latency."""
    i, j = (0, -1) if end.lo[0] <= mid.lo[0] else (-1, 0)
    delta = int(end.n[j]) - int(mid.n[i])
    early = int(mid.lo[i]) - int(end.hi[j])
    late = int(mid.hi[i]) - int(end.lo[j])
    lower = min(early / t for t in periods) - Fraction(1, 2)
    upper = max(late / t for t in periods) + Fraction(1, 2)
    return delta + ceil(lower), delta + floor(upper)


def _feasible(ends, mid, shift, periods):
    """Fit one period and a latency per run. Both offsets and full-span drift are in ms."""
    whole = round(sum(periods) / 2)
    runs = [mid, *ends]
    epoch = mid.lo[0]
    anchor = mid.n[0] + shift
    indices = [mid.n - mid.n[0], *(end.n - anchor for end in ends)]
    span = np.float32(max(1, *(np.abs(n).max() for n in indices)))
    width = 1 + len(runs)
    count = sum(n.size for n in indices)
    rows = np.zeros((2 * count + 2 * len(ends), width), dtype=np.float32)
    rhs = np.empty(len(rows), dtype=np.float32)
    start = 0
    biases = []
    for col, (run, n) in enumerate(zip(runs, indices), 1):
        base = n * whole
        lo = run.lo - epoch - base
        hi = run.hi - epoch - base
        bias = (int(lo.max()) + int(hi.min())) // 2
        biases.append(bias)
        lower = slice(start, start + n.size)
        upper = slice(count + start, count + start + n.size)
        rows[upper, 0] = n.astype(np.float32) / span
        rows[upper, col] = 1
        rows[lower] = -rows[upper]
        rhs[lower] = (bias - lo).astype(np.float32) / _MS
        rhs[upper] = (hi - bias).astype(np.float32) / _MS
        start += n.size

    # |latency_mid - latency_end| <= (whole + drift / span) / 2.
    row = 2 * count
    for col, bias in enumerate(biases[1:], 2):
        for sign in (-1, 1):
            rows[row, 0] = -np.float32(0.5) / span
            rows[row, 1], rows[row, col] = sign, -sign
            rhs[row] = np.float32(whole + 2 * sign * (bias - biases[0])) / (2 * _MS)
            row += 1

    bounds = np.empty((width, 2), dtype=np.float32)
    bounds[:, 0], bounds[:, 1] = -np.inf, np.inf
    bounds[0] = [np.float32(t - whole) * span / _MS for t in periods]
    result = linprog(np.zeros(width, dtype=np.float32), A_ub=rows, b_ub=rhs, bounds=bounds, method="highs")
    if result.status not in (0, 2):
        raise RuntimeError(f"Clock feasibility solver failed: {result.message}")
    return result.status == 0


def candidates(ends: list[Brackets], mid: Brackets, periods: tuple[float, float]) -> list[int]:
    """Every shift making the middle run's latency within half a frame of each marked run's.

    A single admissible period must account for every bracket in all runs.
    """
    limits = tuple(map(_period, periods))
    if len(limits) != 2 or not 0 < limits[0] <= limits[1]:
        raise ValueError("Expected a positive ordered frame period range")
    if not ends or not mid.n.size or any(not end.n.size for end in ends):
        return []
    low, high = zip(*(_reach(end, mid, limits) for end in ends))
    return [m for m in range(max(low), min(high) + 1) if _feasible(ends, mid, m, limits)]
