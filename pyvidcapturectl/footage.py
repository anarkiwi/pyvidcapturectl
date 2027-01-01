"""Natural footage as a stimulus: which source frame every captured frame shows.

The player shows frame ``n`` of a timecoded clip at ``origin + n * interval`` on its own
clock, so identity is a line fitted through the captures whose strip still reads, unwrapped
over the loop; a capture is attributed by its time, so a program that mangles the strip loses none.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft, sparse
from scipy.optimize import linprog

from .clock import boundary

__all__ = ["ClockModel", "attribute", "clock_model", "motion_model", "runs"]

_SECOND = 1_000_000_000


@dataclass(frozen=True)
class ClockModel:
    """Display centre of frame zero and interval in ns, optionally looping every period frames."""

    origin: int
    interval: float
    period: int | None = None
    support: int = 0

    @classmethod
    def identity(cls, fps: float) -> ClockModel:
        """Clock of an unedited recording at its native frame rate."""
        return cls(0, _SECOND / float(fps))

    def unwrapped(self, times: np.ndarray) -> np.ndarray:
        """Nearest frame number without folding repeated loops."""
        return _nearest(np.asarray(times, dtype=np.int64) - self.origin, self.interval)

    def index(self, times: np.ndarray) -> np.ndarray:
        """Frame shown at each capture timestamp in ns."""
        n = self.unwrapped(times)
        return n % self.period if self.period else n

    def centre(self, index: np.ndarray) -> np.ndarray:
        """Centre of each unwrapped display interval in ns."""
        return boundary(self.origin, index, self.interval)


def _nearest(delta, interval):
    """Resolve the fractional period correction relative to a whole-ns prediction."""
    guess = delta // round(interval)
    residual = delta - boundary(0, guess, interval)
    return guess + np.rint(residual.astype(np.float32) / np.float32(interval)).astype(np.int64)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Each maximal run of true entries in ``mask`` as a half-open ``(start, stop)``."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask).astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


def _agreeing(times: np.ndarray, codes: np.ndarray, interval: float, bits: int, period: int | None):
    """Unwrapped codes, and which captures agree with the modal lag in runs no misread could make.

    A misread lands on a lag with odds ``2**-bits``, so ``k`` successive frames agree by chance with
    odds ``2**-(bits * (k - 1))``: runs over more than ``1 + log2(n) / bits`` distinct frames keep the
    expected chance runs under one, and a held strip, one code at a growing lag, spans one frame.
    """
    phase = times - boundary(0, codes, interval)
    if period:
        span = round(period * interval)
        phase %= span
    bins = _nearest(phase, interval / 2)
    values, counts = np.unique(bins, return_counts=True)
    mode = boundary(0, values[counts.argmax()], interval / 2)
    off = phase - mode
    if period:
        off = (off + span // 2) % span - span // 2
        codes = codes + period * _nearest(times - mode - boundary(0, codes, interval), period * interval)
    hit = np.abs(off) <= round(3 * interval / 4)
    keep = np.zeros(hit.size, dtype=bool)
    least = 1 + np.log2(np.float32(max(2, hit.size))) / bits
    for start, stop in runs(hit):
        if np.unique(codes[start:stop]).size > least:
            keep[start:stop] = True
    return codes, keep


#: HiGHS's own primal feasibility tolerance, below which a slack is zero.
SLACK_TOL = 1e-7


def _solve(times, codes, interval, *, margin):
    """Fit start and full-span drift in frame units relative to a nominal integer-ns line.

    First minimise total time spent outside the decoded frames with one slack per
    observation. On the inliers maximise the smallest distance to a boundary.
    """
    size = codes.size
    step = round(interval)
    span = max(1, int(np.ptp(codes)))
    anchor = int(codes[0])
    codes = codes - anchor
    residual = times - times[0] - step * codes
    scale = np.float32(step)
    rows = np.ones((2 * size, 2), dtype=np.float32)
    rows[size:, 0] = -1
    rows[:size, 1] = codes.astype(np.float32) / np.float32(span)
    rows[size:, 1] = -(codes + 1).astype(np.float32) / np.float32(span)
    rhs = np.concatenate([residual, step - residual]).astype(np.float32) / scale
    width = 3 if margin else size + 2
    bounds = np.full((width, 2), np.inf, dtype=np.float32)
    bounds[:, 0] = -np.inf
    bounds[1] = (-span / 2, span / 2)
    cost = np.zeros(width, dtype=np.float32)
    if margin:
        matrix = np.c_[rows, np.ones(rhs.size, dtype=np.float32)]
        cost[-1] = -1
    else:
        slack = -sparse.identity(size, dtype=np.float32)
        matrix = sparse.hstack([sparse.csr_matrix(rows), sparse.vstack([slack, slack])], format="csr")
        bounds[2:, 0] = 0
        cost[2:] = 1
    found = linprog(cost, A_ub=matrix, b_ub=rhs, bounds=bounds, method="highs")
    if not found.success or (margin and found.x[2] < -SLACK_TOL):
        return None
    start = int(times[0]) + round(float(found.x[0]) * step)
    correction = float(found.x[1]) * step / span
    start -= anchor * step + round(anchor * correction)
    rate = step + correction
    return start, rate, found.x[2:] <= SLACK_TOL


def _fit(times, codes, interval):
    if codes.size < 2:
        return None
    line = _solve(times, codes, interval, margin=False)
    if line is None:
        return None
    exact = line[2]
    refined = _solve(times[exact], codes[exact], interval, margin=True) if exact.any() else None
    start, step, _ = refined or line
    return start, step, int(exact.sum())


def clock_model(
    times: np.ndarray,
    codes: np.ndarray,
    *,
    fps: float,
    bits: int = 16,
    period: int | None = None,
    frames: int | None = None,
) -> ClockModel | None:
    """Fit strip readings against capture times in ns, or return None if none agree.

    ``codes`` holds each capture's strip reading, negative where illegible; a code past the clip's
    ``frames`` or loop ``period`` is a misread. The agreeing runs are fitted by :func:`_fit`, then
    every legible capture that line places in its own frame; a clip played once must overlap the take.
    """
    times = np.asarray(times, dtype=np.int64)
    codes = np.asarray(codes, dtype=np.int64)
    length = period or frames
    legible = (codes >= 0) & ((codes < length) if length else True)
    if legible.sum() < 2:
        return None
    interval = _SECOND / float(fps)
    t = times[legible] - times[0]
    c, keep = _agreeing(t, codes[legible], interval, bits, period)
    line = _fit(t[keep], c[keep], interval)
    if line is None:
        return None
    on = (boundary(line[0], c, line[1]) <= t) & (t < boundary(line[0], c + 1, line[1]))
    start, step, support = _fit(t[on], c[on], interval) or line
    start += int(times[0])
    if frames and not period and not (start < times[-1] and start + round(frames * step) > times[0]):
        return None
    return ClockModel(start + round(step / 2), step, period, support)


def attribute(times: np.ndarray, model: ClockModel, *, frames: int | None = None) -> np.ndarray:
    """Per capture, the clip frame it shows, or -1 where another capture of that frame sat nearer its centre.

    Captures arrive at the card's rate, not the player's, so a frame may be captured twice or not
    at all; the one nearest the centre of its display interval is furthest from either switch.
    """
    times = np.asarray(times, dtype=np.int64)
    if not times.size:
        return np.empty(0, dtype=np.int64)
    unwrapped = model.unwrapped(times)
    offset = np.abs(times - model.centre(unwrapped))
    order = np.lexsort((offset, unwrapped))
    first = np.r_[True, np.diff(unwrapped[order]) != 0]
    out = np.full(times.size, -1, dtype=np.int64)
    out[order[first]] = unwrapped[order[first]]
    if model.period:
        out[order[first]] %= model.period
    if frames is not None and not model.period:
        out[(out < 0) | (out >= frames)] = -1
    return out


def _ranks(values: np.ndarray) -> np.ndarray:
    """Centred ranks, the scale a rank correlation is taken on."""
    ranks = np.argsort(np.argsort(values, kind="stable"), kind="stable").astype(np.float32)
    return ranks - ranks.mean()


def motion_model(
    times: np.ndarray,
    output_ti: np.ndarray,
    source_ti: np.ndarray,
    *,
    fps: float,
    period: int | None = None,
) -> ClockModel | None:
    """Fit capture times in ns from motion alone when the strip never reads.

    ``output_ti`` (each capture's TI against the one before) is summed over grids at the clip's rate
    and rank-correlated with the source's TI at every whole-frame lag, circularly over a loop, ranks
    so no single cut decides; grid phases step by half the capture spacing, as finely as captures resolve.
    """
    times = np.asarray(times, dtype=np.int64)
    interval = _SECOND / float(fps)
    count = int(int(times[-1] - times[0]) / interval) if times.size > 1 else 0
    if count < 4 or np.size(source_ti) < 4:
        return None
    motion = np.nan_to_num(np.asarray(output_ti, dtype=np.float32))
    x = _ranks(np.nan_to_num(np.asarray(source_ti, dtype=np.float32)))
    gaps = np.diff(times)
    spacing = int(np.partition(gaps, gaps.size // 2)[gaps.size // 2])
    grid = boundary(int(times[0]), np.arange(count, dtype=np.int64), interval)
    best = (-np.inf, 0)
    denominator = np.linalg.norm(x)
    size = x.size if period else x.size + count
    spectrum = np.conj(fft.rfft(x, size))
    for phase in range(0, round(interval), max(1, spacing // 2) if spacing > 0 else round(interval)):
        slot = np.searchsorted(grid + phase, times)
        valid = (slot > 0) & (slot < count)
        y = np.zeros(period or count, dtype=np.float32)
        np.add.at(y, slot[valid] % y.size, motion[valid])
        y = _ranks(y)
        score = fft.irfft(fft.rfft(y, size) * spectrum, size)
        shift = int(np.argmax(score))
        found = score[shift] / (np.linalg.norm(y) * denominator or 1)
        if found > best[0]:
            lag = shift if period or shift < y.size else shift - size
            best = (found, int(times[0]) + phase + round(interval * lag))
    return ClockModel(origin=best[1], interval=interval, period=period)
