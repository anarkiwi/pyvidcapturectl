"""Integer capture clocks and bounded frame fits with single-precision residuals."""

from __future__ import annotations

from bisect import bisect_left, insort
from dataclasses import dataclass, field
from fractions import Fraction
from math import gcd

import numpy as np

from .alignment import segments

__all__ = [
    "Line",
    "LineError",
    "Polygon",
    "capture_line",
    "capture_times",
    "extend",
    "fit",
    "segments",
    "periods_since",
]


class LineError(RuntimeError):
    """The brackets admit no frame line within the measured jitter."""

    def __init__(self, message, miss=float("inf")):
        super().__init__(message)
        self.miss = miss


def _center(values, seg):
    starts = np.flatnonzero(np.r_[True, np.diff(seg) != 0])
    counts = np.diff(np.r_[starts, len(seg)]).astype(np.float32)
    offsets = (values - values[starts][seg]).astype(np.float32)
    mean = np.add.reduceat(offsets, starts) / counts
    return offsets - mean[seg]


def capture_line(t_ns, sequence, seg):
    """Fit one period with independent intercepts for contiguous runs."""
    t = np.asarray(t_ns, dtype=np.int64)
    s = np.asarray(sequence, dtype=np.int64)
    kept = np.diff(seg) == 0
    if not kept.any():
        return float("nan"), 0.0
    base = int(np.diff(t)[kept].sum()) // int(np.diff(s)[kept].sum())
    x = _center(s, seg)
    y = _center(t - base * s, seg)
    correction = (x @ y) / (x @ x)
    return base + float(correction), float(np.abs(y - correction * x).max())


def capture_times(t_ns, sequence, seg, period):
    """Remove within-run timestamp jitter around the common period."""
    t = np.asarray(t_ns, dtype=np.int64)
    s = np.asarray(sequence, dtype=np.int64)
    if not np.isfinite(period):
        raise LineError("need adjacent captures to measure the capture period")
    whole = round(period)
    correction = np.float32(period - whole)
    jitter = _center(t - whole * s, seg) - correction * _center(s, seg)
    return t - np.rint(jitter).astype(np.int64)


def boundary(origin, n, period):
    """Nearest integer nanoseconds with a fractional per-frame correction."""
    step = round(period)
    index = np.asarray(n, dtype=np.int64)
    correction = index.astype(np.float32) * np.float32(period - step)
    return round(origin) + index * step + np.rint(correction).astype(np.int64)


def periods_since(t_ns, origin, period):
    """Elapsed frame periods after subtracting the integer clock origin."""
    times = np.asarray(t_ns, dtype=np.int64)
    whole = (times - round(origin)) // round(period)
    delta = times - boundary(origin, whole, period)
    return whole.astype(np.float32) + delta.astype(np.float32) / np.float32(period)


def _intersection(a, b, x, y):
    u, p, w = (i * y - j * x for i, j in zip(a, b))
    common = gcd(u, p, w) * (1 if w > 0 else -1)
    return u // common, p // common, w // common


@dataclass
class Polygon:
    """Feasible lines as homogeneous integer vertices (time, period, denominator)."""

    ref: int
    vertices: list

    def __post_init__(self):
        if isinstance(self.vertices, np.ndarray):
            self.vertices = [(int(u), int(p), 1) for u, p in self.vertices]

    @classmethod
    def through(cls, n, lo, hi):
        """Parallelogram through two distinct frame brackets."""
        span = int(n[1] - n[0])
        pairs = [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]
        return cls(n[0], [(int(u) * span, int(v) - int(u), span) for u, v in pairs])

    @classmethod
    def within(cls, n, lo, hi, period):
        """Rectangle through one bracket over a period range."""
        pairs = [(lo, period[0]), (hi, period[0]), (hi, period[1]), (lo, period[1])]
        return cls(n, [(int(u) * w, p, w) for u, t in pairs for p, w in [float(t).as_integer_ratio()]])

    @property
    def periods(self):
        """Minimum and maximum admitted frame periods."""
        values = [p / w for _, p, w in self.vertices]
        return min(values), max(values)

    def at(self, n):
        """Outward-rounded integer boundary range for each frame."""
        indexes = np.asarray(n, dtype=np.int64) - self.ref
        low = np.full(indexes.shape, np.iinfo(np.int64).max, dtype=np.int64)
        high = np.full_like(low, np.iinfo(np.int64).min)
        for u, p, w in self.vertices:
            base, r = divmod(u, w)
            step, s = divmod(p, w)
            absolute = base + indexes * step
            if w * (1 + int(np.max(np.abs(indexes), initial=0))) <= np.iinfo(np.int64).max:
                delta = r + indexes * s
                lower, upper = delta // w, -((-delta) // w)
            else:
                delta = r + indexes.astype(object) * s
                lower = np.asarray(delta // w, dtype=np.int64)
                upper = np.asarray(-((-delta) // w), dtype=np.int64)
            np.minimum(low, absolute + lower, out=low)
            np.maximum(high, absolute + upper, out=high)
        return low, high

    def meet(self, n, lo, hi):
        """Clip to a bracket, widening only to the nearest feasible boundary."""
        distance = 0
        for sign, limit in ((1, int(hi)), (-1, -int(lo))):
            v = self.vertices
            sides = [sign * (u + (n - self.ref) * p) - limit * w for u, p, w in v]
            if max(sides) <= 0:
                continue
            if min(sides) > 0:
                gap = min(Fraction(side, pt[2]) for side, pt in zip(sides, v))
                distance = float(gap)
                sides = [side * gap.denominator - pt[2] * gap.numerator for side, pt in zip(sides, v)]
            out = []
            for i, x in enumerate(sides):
                if x * sides[i - 1] < 0:
                    out.append(_intersection(v[i - 1], v[i], sides[i - 1], x))
                if x <= 0:
                    out.append(v[i])
            self.vertices = out
        return distance

    def least_squares(self, n, mid):
        """Minimize midpoint error in coordinates relative to an admitted integer baseline."""
        offset = np.asarray(n, dtype=np.int64) - self.ref
        span = int(offset[-1] - offset[0])
        step = (int(mid[-1]) - int(mid[0])) // span if span else round(self.periods[0])
        epoch = int(mid[0]) - int(offset[0]) * step
        scale = max(1, int(np.max(np.abs(offset))))
        x = offset.astype(np.float32) / np.float32(scale)
        a = np.stack([np.ones_like(x), x], axis=1)
        r = (np.asarray(mid, dtype=np.int64) - epoch - offset * step).astype(np.float32)
        if mid.dtype.kind == "f":
            r += np.modf(mid)[0].astype(np.float32)
        v = np.array(
            [((b - epoch * d) / d, (t - step * d) * scale / d) for b, t, d in self.vertices], dtype=np.float32
        )
        h, g = a.T @ a, a.T @ r
        if len(v) > 2 and np.linalg.matrix_rank(h) == 2:
            free = np.linalg.solve(h, g)
            if _inside(v, free):
                return epoch + float(free[0]), step + float(free[1] / np.float32(scale))
        d = np.roll(v, -1, axis=0) - v
        curv = np.einsum("ij,jk,ik->i", d, h, d)
        slope = np.einsum("ij,ij->i", d, g - v @ h)
        s = np.divide(slope, curv, out=np.zeros_like(curv), where=curv > 0).clip(0, 1)
        choices = v + s[:, None] * d
        cost = np.square(a @ choices.T - r[:, None]).sum(axis=0)
        best = choices[np.argmin(cost)]
        return epoch + float(best[0]), step + float(best[1] / np.float32(scale))


def _inside(v: np.ndarray, x: np.ndarray) -> bool:
    d = np.roll(v, -1, axis=0) - v
    cross = d[:, 0] * (x[1] - v[:, 1]) - d[:, 1] * (x[0] - v[:, 0])
    return bool((cross >= 0).all() or (cross <= 0).all())


@dataclass(frozen=True)
class Line:
    """One run's frame line: frame ``n`` starts at ``origin + n * period`` on the capture clock.

    ``frame`` names each bracket's start, -1 for a stray no line meets within the jitter; ``tied``
    starts admit adjacent frames and resolve toward the nearest named neighbour.
    ``slack`` is the most a bracket was widened, ``residual`` the furthest a named one passes the line,
    and ``rejected`` the named starts whose group no line through the largest met.
    """

    origin: float
    period: float
    slack: float
    residual: float
    frame: np.ndarray
    polygon: Polygon
    tied: int = 0
    mid: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    rejected: int = 0

    @property
    def strays(self) -> np.ndarray:
        """Brackets no admitted line meets: bytes that changed with no frame starting."""
        return np.flatnonzero(self.frame < 0)

    def frame_of(self, t_ns: np.ndarray) -> np.ndarray:
        """The frame each time falls in."""
        near = np.rint(periods_since(t_ns, self.origin, self.period)).astype(np.int64)
        return near - (boundary(self.origin, near, self.period) > t_ns)

    def margin(self, t_ns: np.ndarray) -> np.ndarray:
        """How far each time lies from the nearest boundary any admitted line puts there.

        Zero where a boundary may fall on it, so the frame it shows is uncertain.
        """
        t = np.asarray(t_ns, dtype=np.int64)
        lo, hi = self.polygon.at(np.rint(periods_since(t, self.origin, self.period)))
        return np.maximum(np.maximum(lo - t, t - hi), 0)


def fit(
    lo: np.ndarray,
    hi: np.ndarray,
    frame: np.ndarray,
    jitter: float,
    *,
    period: tuple[float, float] | None = None,
    group: np.ndarray | None = None,
    resolution: float = 0.0,
) -> Line:
    """The frame line through starts bracketed by ``(lo, hi]`` in capture order, ``frame >= 0`` named already.

    Named brackets clip the polygon a ``group`` at a time, the largest first; a later group missing it
    past ``jitter`` is unnamed again, the first a :class:`LineError`. The rest are named outward, each by
    the one frame the polygon admits between its named neighbours'; one missing it by less than
    ``jitter`` is widened to meet it, by more a stray, -1. A start lies a ``resolution`` past ``lo``.
    """
    lo, hi = np.asarray(lo, dtype=np.int64) + round(resolution), np.asarray(hi, dtype=np.int64)
    frame = np.asarray(frame, dtype=np.int64).copy()
    named = np.flatnonzero(frame >= 0)
    group = np.zeros(frame.size, dtype=np.int64) if group is None else np.asarray(group, dtype=np.int64)
    counted = not named.size
    if counted:
        if period is None or not frame.size:
            raise LineError("no bracket is named, so nothing fixes the frame line")
        at = _densest(lo, hi, period)
        frame[at], named = int(np.ceil((hi[at] - lo[0]) / period[0])) + 1, np.array([at])
    ids, sizes = np.unique(group[named], return_counts=True)
    order_groups = ids[np.argsort(-sizes, kind="stable")]
    first = named[group[named] == order_groups[0]]
    ends = first[[np.argmin(frame[first]), np.argmax(frame[first])]]
    if frame[ends[0]] != frame[ends[1]]:
        poly = Polygon.through((int(frame[ends[0]]), int(frame[ends[1]])), lo[ends], hi[ends])
    elif period is not None:
        poly = Polygon.within(int(frame[ends[0]]), int(lo[ends[0]]), int(hi[ends[0]]), period)
    else:
        raise LineError("the named brackets are all one frame's, so nothing fixes the period")
    worst, rejected = 0.0, 0
    for index, g in enumerate(order_groups):
        members = named[group[named] == g]
        before, misses = poly.vertices.copy(), [
            poly.meet(int(frame[i]), int(lo[i]), int(hi[i])) for i in members
        ]
        if max(misses) <= jitter:
            worst = max(worst, *misses)
            continue
        if not index:
            miss = max(misses)
            raise LineError(
                f"frame {frame[members[int(np.argmax(misses))]]}'s start misses every line through those "
                f"before it by {miss / 1e6:.3f} ms, past the capture jitter of {jitter / 1e6:.3f} ms",
                miss=miss,
            )
        poly.vertices, frame[members], rejected = before, -1, rejected + members.size
    named = np.flatnonzero(frame >= 0)
    rest = np.setdiff1d(np.arange(frame.size), named)
    if rest.size:
        place = np.searchsorted(named, rest)
        left, right = named[np.maximum(place - 1, 0)], named[np.minimum(place, named.size - 1)]
        rest = rest[np.argsort(np.minimum(np.abs(rest - left), np.abs(rest - right)), kind="stable")]
    order, tied = sorted(int(i) for i in named), 0
    for i in rest:
        at = bisect_left(order, int(i))
        low = int(frame[order[at - 1]]) if at else None
        high = int(frame[order[at]]) if at < len(order) else None
        nearer_low = at and (at == len(order) or i - order[at - 1] <= order[at] - i)
        frame[i], tie, miss = _name(poly, int(lo[i]), int(hi[i]), (low, high), bool(nearer_low), jitter)
        if frame[i] >= 0:
            tied, worst = tied + tie, max(worst, miss)
            insort(order, int(i))
    if counted:
        first = int(frame[frame >= 0].min())
        frame[frame >= 0] -= first
        poly.ref -= first
    return _line(poly, frame, lo + (hi - lo) // 2, worst, tied, lo, hi, rejected)


def _densest(lo: np.ndarray, hi: np.ndarray, period: tuple[float, float]) -> int:
    """The bracket to count an unnamed run from: the middle of its longest stretch of starts a frame apart.

    Naming runs outward from it, so the period is narrowed over consecutive frames before any long
    stretch without a start, where a wide period would admit two frames.
    """
    mid = lo + (hi - lo) // 2
    unit = 0.5 * (period[0] + period[1])
    one = np.abs(np.diff(mid).astype(np.float32) - np.float32(unit)) < np.float32(0.5 * unit)
    if not one.any():
        return 0
    edges = np.flatnonzero(np.diff(np.r_[0, one.astype(np.int8), 0]))
    begin, end = edges[::2], edges[1::2]
    longest = int(np.argmax(end - begin))
    return int((begin[longest] + end[longest]) // 2)


def extend(line: Line, lo: np.ndarray, hi: np.ndarray, jitter: float, resolution: float = 0.0) -> Line:
    """``line`` carried on over brackets after all it named in capture order, named as :func:`fit` does."""
    lo = np.asarray(lo, dtype=np.int64) + round(resolution)
    poly = Polygon(line.polygon.ref, line.polygon.vertices.copy())
    frame = np.full(np.size(lo), -1, dtype=np.int64)
    low = int(line.frame.max()) if line.frame.size else None
    worst, tied = line.slack, line.tied
    for i, (a, b) in enumerate(zip(np.asarray(lo, dtype=np.int64), np.asarray(hi, dtype=np.int64))):
        frame[i], tie, miss = _name(poly, int(a), int(b), (low, None), True, jitter)
        if frame[i] >= 0:
            low, tied, worst = int(frame[i]), tied + tie, max(worst, miss)
    mid = np.r_[line.mid, lo + (np.asarray(hi, dtype=np.int64) - lo) // 2]
    return _line(poly, np.r_[line.frame, frame], mid, worst, tied, rejected=line.rejected)


def _name(
    poly: Polygon, lo: float, hi: float, between: tuple[int | None, int | None], from_low: bool, jitter: float
) -> tuple[int, bool, float]:
    """``(frame, tied, widened)`` for one start: the frame the polygon admits strictly ``between`` two.

    Two that fit take the one nearer the neighbour it is named from; none that fits within ``jitter``
    of widening is a stray, -1. The polygon is clipped to the bracket named.
    """
    low, high = between
    u, p, w = poly.vertices[0]
    guess = poly.ref + (((lo + hi) * w - 2 * u + p) // (2 * p))
    near = np.arange(guess - 1, guess + 2)
    near = near[((low is None) | (near > (low or 0))) & ((high is None) | (near < (high or 0)))]
    bounds = [[(u + (int(index) - poly.ref) * p, w) for u, p, w in poly.vertices] for index in near]
    least = np.array([min(-(-v // w) for v, w in row) for row in bounds], dtype=np.int64)
    most = np.array([max(-(-v // w) for v, w in row) for row in bounds], dtype=np.int64)
    gap = np.maximum(np.maximum(lo - most, least - hi), 0)
    fits = near[(most > lo) & (least <= hi)]
    if not fits.size:
        if not near.size or gap.min() > jitter:
            return -1, False, 0.0
        fits = near[gap == gap.min()]
    side = low if from_low and low is not None else (high if high is not None else low)
    chosen = int(fits[np.argmin(np.abs(fits - side))]) if side is not None else int(fits[0])
    before = poly.vertices
    miss = poly.meet(chosen, lo, hi)
    if miss > jitter:
        poly.vertices = before
        return -1, False, 0.0
    return chosen, fits.size > 1, miss


def _line(
    poly: Polygon,
    frame: np.ndarray,
    mid: np.ndarray,
    worst: float,
    tied: int,
    lo: np.ndarray | None = None,
    hi: np.ndarray | None = None,
    rejected: int = 0,
) -> Line:
    """The least-squares line in ``poly`` through the named brackets' midpoints."""
    ok = frame >= 0
    u, p = poly.least_squares(frame[ok], mid[ok])
    p = min(max(p, poly.periods[0]), poly.periods[1])
    origin = round(u) - int(boundary(0, poly.ref, p))
    residual = worst
    if lo is not None and hi is not None and ok.any():
        at = boundary(origin, frame[ok], p)
        lower = int(np.max(lo[ok] - at))
        upper = int(np.min(hi[ok] - at))
        shift = min(max(0, lower), upper) if lower <= upper else (lower + upper) // 2
        origin += shift
        residual = max(lower - shift, shift - upper, worst)
    return Line(
        origin=round(origin),
        period=p,
        slack=worst,
        residual=residual,
        frame=frame,
        polygon=poly,
        tied=int(tied),
        mid=mid,
        rejected=rejected,
    )
