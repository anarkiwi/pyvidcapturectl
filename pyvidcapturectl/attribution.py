"""Exact attribution of a locked take: which capture shows each clip frame.

Each gap-free run's frame starts lie on a straight line on the capture clock (:mod:`frameline`),
named by the strips the dry lead-in and lead-out carry and fitted through every start the strips
or the captures' bytes show; each capture shows the frame its time falls in on that line.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
import numpy as np
from pyvidcapturectl import clock as frameline, recovery as relock
from pyvidcapturectl.clock import capture_times
from pyvidcapturectl.alignment import signed, changes, anchors, by_frame, ambiguity as _ambiguity

LOG = logging.getLogger(__name__)


class LockError(RuntimeError):
    """A take's captures cannot be attributed to clip frames exactly."""


class LostTimecodeError(RuntimeError):
    """A take carries no lock record, so nothing says which capture shows which clip frame."""


class SignalLossError(LockError):
    """Clip frames fell where the card showed its own pictures, not the device's signal."""


class AnchorError(LockError):
    """The lead-in's unprocessed captures name too few frames by strip to fix the frame line."""


#: Frames an unprocessed stretch must show for its strips to fix the frame line: a start is strip-named
#: only when the capture before it shows the frame before (:func:`anchors`), and a run is fixed only by
#: named starts on two frames (:func:`_lines`), so the frame before the first named one counts too.
ANCHOR_FRAMES = 3


def require_anchor(found: "Attribution", what: str) -> "Attribution":
    """``found`` once its lead-in's strips fixed its frame line; an :class:`AnchorError` naming ``what`` else.

    Nothing else numbers a session's frames, so a lead-in that leaves it to the Pi's flips is refused.
    """
    if not found.anchored:
        raise AnchorError(
            f"{what}: the lead-in's unprocessed captures name no two frames by strip, so they do not fix "
            f"the frame line; it must show {ANCHOR_FRAMES} consecutive legible strip-coded frames"
        )
    return found


@dataclass(frozen=True)
class Attribution:
    """Per clip frame, the capture that shows it; per capture, the clip frame it shows.

    ``picked[j]`` is the capture nearest clip frame ``j``'s centre on the line (the later on a tie),
    -1 where none shows it; ``shown[k]`` is the clip frame capture ``k`` shows, negative in the lead-in.
    ``faults`` are legible strips a frame off where a boundary may cross: what attribution can get wrong.
    ``span`` is the first and last capture of the run ``line`` is fitted to. ``ambiguity`` is, per capture,
    how many frames earlier than ``shown`` the clock also admits (:mod:`relock`), per run in ``clock``.
    """

    picked: np.ndarray
    shown: np.ndarray
    starts: np.ndarray
    per_frame: int
    lead: int
    line: frameline.Line
    capture_ns: float
    jitter_ns: float
    frame0_ns: int
    runs: int
    slips: int
    uncertain: int
    tied: int
    drops: int
    read: int
    agreed: int
    ahead: int
    faults: int
    strays: int
    rejected: int = 0
    span: tuple[int, int] = (0, -1)
    resolution: float = 0.0
    ambiguity: np.ndarray | None = None
    clock: tuple = ()
    #: Whether the strips fixed the first run's line, the lead-in's.
    anchored: bool = True
    #: The clip file's index of clip frame 0, when its lead-in is not ``lead``.
    source_lead: int | None = None

    @property
    def source_offset(self) -> int:
        """The clip file's index of clip frame 0: its own lead-in, which a session plays only the end of."""
        return self.lead if self.source_lead is None else self.source_lead

    @property
    def period_ns(self) -> float:
        """The frame period on the capture clock."""
        return self.line.period

    @property
    def drift_ppm(self) -> float:
        """How far the frame period runs from a whole number of capture periods, in parts per million."""
        return (self.line.period / (self.per_frame * self.capture_ns) - 1.0) * 1e6

    @property
    def drift_range_ppm(self) -> tuple[float, float]:
        """The least and greatest drift any line the brackets admit has."""
        least, most = self.line.polygon.periods
        unit = self.per_frame * self.capture_ns
        return (least / unit - 1.0) * 1e6, (most / unit - 1.0) * 1e6

    @property
    def spread_ms(self) -> float:
        """How far apart the lines the brackets admit put clip frame 0's start, in ms."""
        lo, hi = self.line.polygon.at(np.array([self.lead]))
        return float(hi[0] - lo[0]) / 1e6

    @property
    def behind(self) -> int:
        """Legible strips showing an earlier frame than the line: the program showing past frames."""
        return self.read - self.agreed - self.ahead

    @property
    def first_capture(self) -> int:
        """The first capture showing clip frame 0."""
        return int(np.flatnonzero(self.shown == 0)[0])

    def record(self) -> dict:
        """The frame line and how the take bears it out, JSON-ready."""
        least, most = self.drift_range_ppm
        return {
            "drift_ppm": self.drift_ppm,
            "drift_range_ppm": [least, most],
            "period_ns": self.period_ns,
            "capture_ns": self.capture_ns,
            "residual_ms": self.line.residual / 1e6,
            "jitter_ms": self.jitter_ns / 1e6,
            "frame0_spread_ms": self.spread_ms,
            "runs": self.runs,
            "slips": self.slips,
            "uncertain": self.uncertain,
            "tied": self.tied,
            "strips_read": self.read,
            "strips_agree": self.agreed,
            "strips_ahead": self.ahead,
            "strips_behind": self.behind,
            "faults": self.faults,
            "strays": self.strays,
            "rejected": self.rejected,
            "clock": list(self.clock),
        }

    @property
    def complete(self) -> bool:
        """Whether every clip frame has a capture."""
        return bool(self.picked.size) and bool(np.all(self.picked >= 0))

    def summary(self) -> str:
        """One line: frames covered, the line against the jitter, slips, boundary captures, strips, drops."""
        covered = int(np.count_nonzero(self.picked >= 0))
        return (
            f"{covered}/{self.picked.size} clip frames attributed over {self.runs} runs; frame line "
            f"{self.drift_ppm:+.1f} ppm ({self.drift_range_ppm[0]:+.1f}..{self.drift_range_ppm[1]:+.1f}) "
            f"off {self.per_frame} captures a frame, residual "
            f"{self.line.residual / 1e6:.3f} of {self.jitter_ns / 1e6:.3f} ms jitter, frame 0 within "
            f"{self.spread_ms:.3f} ms; {self.slips} slips; {self.uncertain} captures on a boundary, "
            f"{self.tied} tied; strips agree {self.agreed}/{self.read}, {self.ahead} ahead, "
            f"{self.behind} behind, {self.faults} a boundary off, {self.rejected} lead strips off the line; "
            f"{self.strays} byte changes off the line in the clip; {self.drops} frames lost by the driver"
        )


@dataclass(frozen=True)
class View:
    """One take of a session: its clip frames ``offset..offset+count-1`` of the session's, and the
    session captures it holds, ``captures``, rising.
    """

    offset: int
    count: int
    captures: np.ndarray

    def picked(self, picked: np.ndarray) -> np.ndarray:
        """The take's own capture showing each of its clip frames, -1 where the take holds none."""
        mine = picked[self.offset : self.offset + self.count]
        if not self.captures.size:
            return np.full(mine.size, -1, dtype=np.int64)
        at = np.clip(np.searchsorted(self.captures, mine), 0, self.captures.size - 1)
        return np.where((mine >= 0) & (self.captures[at] == mine), at, -1)

    def span(self, run: np.ndarray) -> tuple[int, int]:
        """The take's own first and last capture of a run given by session captures."""
        lo = int(np.searchsorted(self.captures, run[0])) if run.size else 0
        hi = int(np.searchsorted(self.captures, run[-1], side="right")) - 1 if run.size else -1
        return lo, hi


def displays(flips: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Each stretch a frame was up: start times, frames and ends, plus the vblank period, from a flip log."""
    t = flips["t_ns"].astype(np.int64)
    seg = (flips["flags"] & 1) != 0
    steps = np.diff(t)[~seg[1:]]
    vblank = float(np.median(steps)) if steps.size else float("nan")
    start = seg | np.r_[True, flips["frame"][1:] != flips["frame"][:-1]]
    idx = np.flatnonzero(start)
    if not np.isfinite(vblank) or vblank <= 0:
        raise LockError("no display period within a segment")
    ends = np.r_[t[idx[1:] - 1], t[-1]] + round(vblank)
    return t[idx], flips["frame"][idx].astype(np.int64), ends, vblank


def run_line(
    lo: np.ndarray,
    hi: np.ndarray,
    named: np.ndarray,
    jitter: float,
    period: tuple[float, float] | None,
    group: np.ndarray | None = None,
    resolution: float = 0.0,
) -> frameline.Line:
    """A run's frame line; strips missing every line past the capture jitter are a :class:`LockError`."""
    try:
        return frameline.fit(lo, hi, named, jitter, period=period, group=group, resolution=resolution)
    except frameline.LineError as err:
        raise LockError(str(err)) from err


def attribute(
    codes: np.ndarray,
    frames: np.ndarray,
    flips: np.ndarray,
    *,
    hold: int,
    lead: int,
    count: int,
    tail: int = 0,
    bits: int = 16,
    trusted: np.ndarray | None = None,
    view: View | None = None,
) -> Attribution:
    # A ``view`` attributes one take of the session whose captures these are.
    """Attribute every capture of a take to the clip frame it shows.

    ``codes`` are the captures' strip codes, ``frames`` their V4L2 records and ``flips`` the Pi's
    flip log; the clip played ``lead`` lead-in frames, ``count`` clip frames and ``tail`` lead-out.
    Only strips on captures ``trusted`` (all by default) are evidence: a program processing its input shows
    its own picture there, so those strips neither anchor the line nor count against it. A run with no strip
    the Pi's flips cannot number is left unattributed; the take stays exact only if the clip needs none of it.
    """
    if len(codes) != len(frames) or len(frames) < 2 or len(flips) < 2:
        raise LockError("need matching codes and captures and at least two display events")
    seg = frameline.segments(frames["t_ns"], frames["sequence"])
    resolution = int(np.gcd.reduce(frames["t_ns"])) if frames.size else 0
    capture, jitter = frameline.capture_line(frames["t_ns"], frames["sequence"], seg)
    tau = capture_times(frames["t_ns"], frames["sequence"], seg, capture)
    starts, up, _, vblank = displays(flips)
    shown_at = np.full(int(up.max()) + 1 if up.size else 0, -1, dtype=np.int64)
    shown_at[up[::-1]] = starts[::-1] - starts[0]
    clip = signed(np.asarray(codes, dtype=np.int64), bits)
    legible = (codes >= 0) & (clip >= -lead) & (clip < count + tail)
    if trusted is not None:
        legible &= np.asarray(trusted, dtype=bool)
    played = np.where(legible, clip + lead, -1)
    dry = np.where((clip < 0) | (clip >= count), played, -1)
    named, group = anchors(dry, seg)
    digest = frames["digest"]
    k = np.flatnonzero(np.r_[False, seg[1:] == seg[:-1]] & (changes(digest) | (named >= 0)))
    lines, clocks, fixed = _lines(
        tau, k, seg, (named, group), (jitter, resolution), (shown_at, hold * vblank)
    )
    main_run = max(lines, key=lambda s: int(np.count_nonzero(seg == s)))
    main = lines[main_run]
    shown = np.full(tau.size, -1 - lead, dtype=np.int64)
    uncertain = np.zeros(tau.size, dtype=bool)
    tie = np.zeros(tau.size, dtype=bool)
    for s, line in lines.items():
        at = np.flatnonzero(seg == s)
        n, on, ties = _frames(line, tau[at], digest[at], resolution)
        shown[at], uncertain[at], tie[at] = n - lead, on, ties
    begins = np.r_[True, (shown[1:] != shown[:-1]) | (seg[1:] != seg[:-1])]
    per_frame = max(1, int(round(main.period / capture)))
    picked = _pick(shown, tau, seg, lines, lead, count, resolution)
    diff = np.where(legible, clip - shown, 0)
    stray = np.zeros(tau.size, dtype=bool)
    stray[np.concatenate([k[seg[k] == s][line.strays] for s, line in lines.items()]).astype(np.int64)] = True
    view = View(0, count, np.arange(tau.size)) if view is None else view
    mine, first = view.captures, view.offset
    stray &= (shown >= first) & (shown < first + view.count)
    run_of = seg[mine]
    in_main = mine[seg[mine] == main_run]
    return Attribution(
        picked=view.picked(picked),
        shown=shown[mine] - first,
        starts=begins[mine],
        per_frame=per_frame,
        lead=lead + first,
        line=main,
        capture_ns=capture,
        jitter_ns=jitter,
        frame0_ns=int(frameline.boundary(main.origin, lead + first, main.period)),
        runs=int(np.unique(run_of).size),
        slips=_slips({s: lines[s] for s in np.unique(run_of) if s in lines}, tau[mine], run_of, per_frame),
        uncertain=int(uncertain[mine].sum()),
        tied=int(tie[mine].sum()),
        drops=int(np.clip(np.diff(frames["sequence"][mine]) - 1, 0, None).sum()),
        read=int(legible[mine].sum()),
        agreed=int(np.count_nonzero(legible[mine] & (diff[mine] == 0))),
        ahead=int(np.count_nonzero(diff[mine] > 0)),
        faults=int(np.count_nonzero(uncertain[mine] & (np.abs(diff[mine]) == 1))),
        strays=int(np.count_nonzero(stray[mine])),
        rejected=int(sum(line.rejected for line in lines.values())),
        span=view.span(np.flatnonzero(seg == main_run) if not in_main.size else in_main),
        resolution=resolution,
        ambiguity=_ambiguity(seg, clocks)[mine],
        clock=tuple(
            {**said, "run": int(said["run"] - run_of[0])} for s, said in clocks.items() if s in set(run_of)
        ),
        anchored=seg[0] in fixed,
    )


def _lines(
    tau: np.ndarray, k: np.ndarray, seg: np.ndarray, anchored: tuple, error: tuple, pi: tuple
) -> tuple:
    """Each run's frame line through its starts ``k``, within ``error``, its clock numbering, the runs fixed.

    ``pi`` is ``(shown_at, period)``: when the Pi first showed each frame, and its frame period.

    The run with most strip-named frames fixes the period an outage leaves alone and the lag from the
    Pi showing a frame to its start; another run keeps its strips only if their largest group spans two
    frames and keeps that lag too, or misses it by under half a frame, as a relock moves it (:func:`_bridge`),
    and is otherwise numbered by the lag.
    """
    named, group = anchored
    jitter, resolution = error
    shown_at, pi_period = pi
    runs = [int(s) for s in np.unique(seg[k])]
    own = {s: named[k[seg[k] == s]] for s in runs}

    def spans(s: int) -> bool:
        mine = k[seg[k] == s]
        ok = named[mine] >= 0
        if not ok.any():
            return False
        ids, sizes = np.unique(group[mine][ok], return_counts=True)
        largest = ok & (group[mine] == ids[np.argmax(sizes)])
        return np.unique(named[mine][largest]).size > 1

    fixed = sorted((s for s in runs if spans(s)), key=lambda s: -int((own[s] >= 0).sum()))
    if not fixed:
        raise AnchorError(
            "no run of captures carries two legible strip-coded frames, so nothing fixes the line; "
            f"an unprocessed stretch must show {ANCHOR_FRAMES} consecutive legible strip-coded frames"
        )

    def fitted(s: int, period: tuple[float, float] | None) -> frameline.Line:
        mine, lo, hi = _starts(tau, k, seg, s)
        return run_line(lo, hi, own[s], jitter, period, group[mine], resolution)

    lines = {s: fitted(s, None) for s in fixed}
    period = lines[fixed[0]].polygon.periods
    for s in runs:
        if s not in lines:
            own[s] = np.full_like(own[s], -1)
            lines[s] = fitted(s, period)
    between = [s for s in runs if s not in fixed and min(fixed) < s < max(fixed)]
    rate = min(lines.values(), key=lambda line: np.ptp(line.polygon.periods)).period / pi_period
    valid = shown_at >= 0
    shown_at[valid] += np.rint(shown_at[valid].astype(np.float32) * np.float32(rate - 1)).astype(np.int64)
    lag = _lag(lines[fixed[0]], shown_at)
    for s in fixed[1:]:
        mine = _lag(lines[s], shown_at)
        if max(lag[0], mine[0]) <= min(lag[1], mine[1]):
            lag = (max(lag[0], mine[0]), min(lag[1], mine[1]))
            continue
        if max(mine[0] - lag[1], lag[0] - mine[1]) < lines[s].period / 2:
            continue
        if between:
            LOG.warning(
                "captures in run %d carry strips off the Pi lag of the rest; the clock numbers the take", s
            )
            continue
        LOG.warning(
            "captures in run %d carry strips off the Pi lag of the rest; counting its frames instead", s
        )
        own[s] = np.full_like(own[s], -1)
        lines[s] = fitted(s, period)
    clocks = _clocked(lines, between, fixed, [tau, k, seg, own], resolution)
    anchored = [s for s in fixed if (own[s] >= 0).any()]
    for s in runs:
        if not (own[s] >= 0).any() and s not in clocks:
            try:
                lines[s] = _bridge(lines[s], lag, shown_at)
            except LockError as err:
                LOG.warning("captures in run %d are left unattributed: %s", s, err)
                del lines[s]
    return lines, clocks, anchored


def _starts(
    tau: np.ndarray, k: np.ndarray, seg: np.ndarray, s: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run ``s``'s frame starts among ``k``, and the capture times bracketing each."""
    mine = k[seg[k] == s]
    return mine, tau[mine - 1], tau[mine]


def _clocked(lines: dict, between: list[int], fixed: list[int], seen: list, resolution: float) -> dict:
    """Number each strip-less run between strip-fixed ones by the capture clock (:mod:`relock`).

    ``seen`` is ``[tau, k, seg, own]``: capture times, frame starts, runs, strip-named frames. The period
    range is the take's, every run's admitted range intersected. Each run is numbered by its highest
    candidate; its record says every candidate, the latencies at the middle period, and the frame a gap's
    rounding would have named, which is reported only. A run no shift fits fails the take if it is the
    longest such run, and is otherwise left unattributed.
    """
    tau, k, seg, own = seen
    lows, highs = zip(*(lines[s].polygon.periods for s in [*fixed, *between]))
    periods = (max(lows), min(highs))
    if periods[0] > periods[1]:
        raise LockError("the runs' frame lines admit no common period")
    t = 0.5 * (periods[0] + periods[1])

    def brackets(s: int, n: np.ndarray) -> relock.Brackets:
        _, lo, hi = _starts(tau, k, seg, s)
        return relock.Brackets.of(lo + resolution, hi, n)

    out = {}
    longest = max(between, key=lambda s: int(np.count_nonzero(seg == s)), default=None)
    for s in between:
        ends = [brackets(f, own[f]) for f in (max(f for f in fixed if f < s), min(f for f in fixed if f > s))]
        line = lines[s]
        mid = brackets(s, line.frame)
        found = relock.candidates(ends, mid, periods)
        said = {
            "run": s,
            "candidates": found,
            "periods_ns": list(periods),
            "latency_before_ns": list(relock.latency(ends[0], t)),
            "latency_after_ns": list(relock.latency(ends[1], t)),
            "latency_ns": list(relock.latency(mid, t)),
            "gap_count": int(ends[0].n.max() + np.rint((mid.lo.min() - ends[0].hi.max()) / t)),
        }
        if not found:
            if s == longest:
                raise LockError(f"the capture clock numbers run {s} no way: {said}")
            LOG.warning("captures in run %d are left unattributed: the capture clock numbers it no way", s)
            del lines[s]
            continue
        shift = max(found)
        said["latency_ns"] = list(relock.latency(mid, t, shift))
        ok = line.frame >= 0
        lines[s] = frameline.Line(
            origin=int(frameline.boundary(line.origin, -shift, line.period)),
            period=line.period,
            slack=line.slack,
            residual=line.residual,
            frame=np.where(ok, line.frame + shift, line.frame),
            polygon=frameline.Polygon(line.polygon.ref + shift, line.polygon.vertices),
            tied=line.tied,
        )
        out[s] = said
    return out


def _lag(line: frameline.Line, shown_at: np.ndarray) -> tuple[float, float]:
    """The lag from the Pi showing a frame to its start that a line admits over its frames.

    Flip times are relative to the first display and scaled to the capture clock.
    """
    up = np.flatnonzero((shown_at >= 0))
    n = up[(up >= line.frame[line.frame >= 0].min()) & (up <= line.frame.max())]
    least, most = line.polygon.at(n)
    if not n.size:
        return -np.inf, np.inf
    return int(np.max(least - shown_at[n])), int(np.min(most - shown_at[n]))


def _bridge(line: frameline.Line, lag: tuple[float, float], shown_at: np.ndarray) -> frameline.Line:
    """A run with no strip, counted from 0, renumbered by the one shift whose Pi lag meets ``lag``.

    A link cycle restarts the Pi on a vblank grid of a new phase and the device relocks to it, so the lag
    can move by under half a frame across the outage while shifts move it by whole frames: where no
    shift meets ``lag``, the one nearest it, within half a frame, is the run's.
    """
    lo, hi = lag
    ok = line.frame >= 0
    span = np.arange(line.frame[ok].min(), line.frame[ok].max() + 1)
    least, most = line.polygon.at(span)
    up = np.flatnonzero((shown_at >= 0))
    centre = int(up[np.argmin(np.abs(shown_at[up] + (lo + hi) // 2 - (least[0] + most[0]) // 2))])
    misses = {}
    for shift in range(centre - int(span[0]) - 1, centre - int(span[0]) + 2):
        n = span + shift
        inside = (n >= 0) & (n < shown_at.size)
        inside[inside] = shown_at[n[inside]] >= 0
        p = shown_at[n[inside]]
        if inside.any():
            misses[shift] = max(int(np.max(least[inside] - p)) - hi, lo - int(np.min(most[inside] - p)), 0.0)
    near = [shift for shift, miss in misses.items() if miss == 0.0]
    if not near:
        best = min(misses.values(), default=np.inf)
        near = [shift for shift, miss in misses.items() if miss == best < line.period / 2]
    if len(near) != 1:
        raise LockError(f"the Pi's flip log numbers a run with no strip {len(near)} ways across its outage")
    shift = near[0]
    return frameline.Line(
        origin=int(frameline.boundary(line.origin, -shift, line.period)),
        period=line.period,
        slack=line.slack,
        residual=line.residual,
        frame=np.where(ok, line.frame + shift, line.frame),
        polygon=frameline.Polygon(line.polygon.ref + shift, line.polygon.vertices),
        tied=line.tied,
    )


def _frames(
    line: frameline.Line, tau: np.ndarray, digest: np.ndarray, resolution: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each capture's frame: the side of its nearest boundary every admitted line puts it, else its bytes'.

    The admitted range is widened by the line's slack, and a capture within the timestamps' ``resolution``
    of it is on its side. Bytes equal to the capture before's are its frame, to the next's the next;
    equal to both or neither, any choice measures alike and the line's stands, marked in the mask returned.
    """
    b = np.rint(frameline.periods_since(tau, line.origin, line.period)).astype(np.int64)
    lo, hi = line.polygon.at(b)
    new = hi + line.slack <= tau + resolution
    old = lo - line.slack >= tau - resolution
    on = ~(new | old)
    same_before = np.r_[False, digest[1:] == digest[:-1]]
    same_after = np.r_[digest[:-1] == digest[1:], False]
    sure = on & (same_before != same_after)
    n = np.where(
        new | (sure & same_after), b, np.where(old | (sure & same_before), b - 1, line.frame_of(tau))
    )
    return n, on, on & ~sure


def _pick(
    shown: np.ndarray, tau: np.ndarray, seg: np.ndarray, lines: dict, lead: int, count: int, resolution: float
) -> np.ndarray:
    """Per clip frame, the capture showing it nearest its centre on its run's line.

    The later wins a tie within the timestamps' ``resolution``.
    """
    k = np.flatnonzero((shown >= 0) & (shown < count) & np.isin(seg, list(lines)))
    if k.size:
        away = np.empty(k.size, dtype=np.int64)
        for run, line in lines.items():
            mask = seg[k] == run
            selected = k[mask]
            start = frameline.boundary(line.origin, shown[selected] + lead, line.period)
            away[mask] = np.abs(2 * (tau[selected] - start) - round(line.period))
        closest = np.full(count, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(closest, shown[k], away)
        k = k[away - closest[shown[k]] <= 2 * round(resolution)]
    return by_frame(shown[k], k, count)


def _slips(lines: dict, tau: np.ndarray, seg: np.ndarray, per_frame: int) -> int:
    """Frames a run's line captures other than ``per_frame`` times, its end frames aside: the card's slips."""
    total = 0
    for s, line in lines.items():
        _, counts = np.unique(line.frame_of(tau[seg == s]), return_counts=True)
        total += int(np.count_nonzero(counts[1:-1] != per_frame))
    return total
