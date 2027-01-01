"""Frame structure, motion and band-level tear diagnostics."""

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .storage import captures

QUANTUM = np.float32(1) / np.float32(255)
LUMA_709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

#: Size every take is judged at, point-sampled so each sample is a pixel the card
#: delivered: blending would invent mid-tones at edges and average away the
#: noise the motion test is calibrated against.
INSPECT_SIZE = (160, 90)
#: Standard errors within which a statistic counts as equal to its null value:
#: the conventional three-sigma bound, a 0.27% chance of rejecting a true null.
SIGMA = 3.0


#: Bands judged for tearing: the top and middle thirds, as row fractions.
BANDS = ((0.0, 1 / 3), (1 / 3, 2 / 3))


@dataclass(frozen=True)
class TakeReport:
    """What a finished take actually holds, so a dead one is caught here and not on playback.

    ``picture`` counts frames with spatial structure, and the rest are uniform
    fields: a take is recorded only while the transmitter drives the session
    timing, so every frame is the program's own output. ``spread`` is
    the median frame's luma range in 8-bit steps, and ``motion`` the mean
    correlation of consecutive frame differences, -0.5 for a held picture, and
    None when too few distinct frames define one.
    """

    frames: int = 0
    picture: int = 0
    spread: int = 0
    motion: float | None = None
    frozen: bool = True
    luma: float = 0.0

    @property
    def mostly_picture(self) -> bool:
        """Whether most frames carry a picture, moving or not: a render's and a passthrough's load test."""
        return 2 * self.picture > self.frames

    @property
    def usable(self) -> bool:
        """Whether the take carries a picture that is not held still: a render's standard."""
        return self.mostly_picture and not self.frozen

    @property
    def ever_structured(self) -> bool:
        """Whether any frame holds spatial structure: an archive's standard.

        A sweep visits setpoints whose output is a flat field and a generator may
        hold one picture, so neither motion nor a majority is required: only a
        take of uniform fields alone is dark.
        """
        return self.picture > 0

    def __str__(self) -> str:
        verdict = "" if self.usable else "  UNUSABLE: " + ("frozen" if self.mostly_picture else "no picture")
        motion = "n/a" if self.motion is None else f"{self.motion:+.2f}"
        return (
            f"{self.frames} frames: {self.picture} picture, {self.frames - self.picture} uniform; "
            f"luma range {self.spread}, "
            f"motion {motion}, mean luma {self.luma:.3f}{verdict}"
        )


def held(frames: np.ndarray) -> tuple[float | None, bool]:
    """Mean correlation of consecutive frame differences, and whether they show one picture held.

    A held picture is one image plus noise independent from frame to frame, so
    consecutive differences ``n[t+1] - n[t]`` and ``n[t+2] - n[t+1]`` share one
    noise term with opposite sign and correlate at exactly -1/2, whatever the
    noise's size or spatial texture: the take is its own noise floor. Motion
    correlates them positively, flicker towards -1. Snow also gives -1/2, but
    shares no picture across frames, which a one-way analysis of variance over
    pixels tells apart: a held picture's temporal mean varies across the frame
    by more than averaging its residuals could. Exact repeats carry no
    evidence either way and are dropped; fewer than four distinct frames
    cannot show motion.
    """
    if len(frames) < 4:
        return None, True
    flat = np.asarray(frames, dtype=np.float32).reshape(len(frames), -1)
    changed = np.any(flat[1:] != flat[:-1], axis=1)
    if not changed.all():
        if np.count_nonzero(changed) < 3:
            return None, True
        flat = flat[np.r_[True, changed]]
    step = np.diff(flat, axis=0)
    norm = np.linalg.norm(step, axis=1)
    corr = np.einsum("ij,ij->i", step[:-1], step[1:]) / (norm[:-1] * norm[1:])
    motion = float(corr.mean())
    noise = abs(motion + 0.5) <= SIGMA * corr.std(ddof=1) / math.sqrt(len(corr))
    if not noise:
        return motion, False
    count, pixels = flat.shape
    mean = flat.mean(axis=0)
    within = float(np.square(flat - mean).sum()) / (pixels * (count - 1))
    ratio = count * float(mean.var(ddof=1)) / within
    shared = ratio > 1.0 + SIGMA * math.sqrt(2.0 / (pixels - 1) + 2.0 / (pixels * (count - 1)))
    return motion, bool(shared)


def inspect_take(
    path: str | Path, *, ffmpeg: str = "ffmpeg", samples: int = 240, start_s: float = 0.0
) -> TakeReport:
    """Judge a finished take by structure and motion, never by brightness.

    The spatial range must exceed one quantization step. Skip the lead-in with start_s.
    """
    width, height = INSPECT_SIZE
    with captures(path, start_s=start_s, ffmpeg=ffmpeg) as source:
        argv = [ffmpeg, "-loglevel", "error", *source, "-vf"]
        argv += [f"scale={width}:{height}:flags=neighbor,fps=source_fps/{max(1, samples // 60)}"]
        argv += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
        data = subprocess.run(argv, check=False, capture_output=True).stdout
    stride = width * height * 3
    count = len(data) // stride
    if not count:
        return TakeReport()
    rgb = np.frombuffer(data, np.uint8, count * stride).reshape(count, height, width, 3)
    weights = (LUMA_709 / 255.0).astype(np.float32)
    return luma_report(np.einsum("...c,c->...", rgb, weights, dtype=np.float32, casting="unsafe"))


def inspect_luma(frames: np.ndarray, *, start: int = 0, every: int = 4) -> TakeReport:
    """:func:`inspect_take` over decoded 8-bit luma: every ``every``-th frame from ``start``."""
    picked = np.asarray(frames)[max(0, start) :: max(1, every)]
    if not picked.size:
        return TakeReport()
    return luma_report(picked.astype(np.float32) / np.float32(255.0))


def luma_report(luma: np.ndarray) -> TakeReport:
    """A take's :class:`TakeReport` from its sampled luma in ``[0, 1]``."""
    luma = np.asarray(luma, dtype=np.float32)
    count = len(luma)
    if not count:
        return TakeReport()
    steps = np.rint(np.ptp(luma.reshape(count, -1), axis=1) / QUANTUM)
    motion, frozen = held(luma)
    return TakeReport(
        frames=count,
        picture=int(np.count_nonzero(steps > 1)),
        spread=int(np.median(steps)),
        motion=motion,
        frozen=frozen,
        luma=float(luma.mean()),
    )


def band_error(a: np.ndarray, b: np.ndarray, band: slice) -> np.ndarray:
    """Mean absolute difference of two frame stacks over a band of rows, per frame."""
    return np.abs(np.subtract(a[:, band], b[:, band], dtype=np.float32)).mean(axis=(1, 2))


def _match_errors(captured: np.ndarray, source: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compare current and adjacent bands, cancelling a stable spatial bias using both neighbours."""
    residual = captured - source

    def error(candidate):
        delta = captured[1:-1] - candidate
        direct = np.abs(delta).mean(axis=(1, 2))
        before = np.abs(delta - residual[:-2]).mean(axis=(1, 2))
        after = np.abs(delta - residual[2:]).mean(axis=(1, 2))
        return np.minimum(direct, np.maximum(before, after))

    return error(source[1:-1]), np.minimum(error(source[:-2]), error(source[2:]))


def tears(captured: np.ndarray, source: np.ndarray) -> tuple[int, int]:
    """Bands judged and bands torn, over captures paired with the source frames they should show.

    The MAE balls around own and adjacent source bands must be disjoint at the winning
    residual radius. Overlapping balls leave the match ambiguous.
    """
    if captured.shape != source.shape or captured.ndim != 3:
        raise ValueError("expected matching frame stacks")
    cap = captured.astype(np.float32)
    src = source.astype(np.float32)
    if len(src) < 3 or not np.ptp(src):
        return 0, 0
    src -= src.mean()
    gain = np.vdot(src, cap) / np.vdot(src, src)
    src *= gain
    src += cap.mean()
    judged = torn = 0
    rows = cap.shape[1]
    for top, bottom in BANDS:
        band = slice(int(round(top * rows)), int(round(bottom * rows)))
        own, near = _match_errors(cap[:, band], src[:, band])
        apart = np.minimum(band_error(src[1:-1], src[:-2], band), band_error(src[1:-1], src[2:], band))
        seen = (apart > 2 * own) ^ (apart > 2 * near)
        judged += int(seen.sum())
        torn += int((seen & (near < own)).sum())
    return judged, torn
