"""Pair recordings using ordered landmarks or an explicitly shared timestamp domain."""

from dataclasses import dataclass
from hashlib import blake2b

import numpy as np
from tqdm import tqdm


@dataclass(frozen=True)
class Alignment:
    """Ordered landmarks, relative clock fit and fraction of reference landmarks matched."""

    ids: list
    reference_indices: np.ndarray
    recording_indices: np.ndarray
    offsets_ms: np.ndarray
    drift_ppm: float | None
    confidence: float
    dropped_frames: int | None
    repeated_frames: int | None
    clocks: tuple[str, str]


def _clock(video):
    from .v4l2rec import read_log, sidecar

    if video.path and sidecar(video.path).exists():
        ns = read_log(video.path)["t_ns"]
        if len(ns) != len(video.times_ms):
            raise ValueError("frame log length differs from recording")
        return (ns - ns[0]).astype(np.float32) / np.float32(1_000_000), "v4l2"
    return video.times_ms, "pts"


def _content(video):
    from .timeline import pictures

    unique = {}
    with pictures(video.path, video.size) as frames:
        for i, frame in enumerate(tqdm(frames, total=len(video.times_ms), unit="frame", desc="content")):
            key = blake2b(frame, digest_size=16).digest()
            unique[key] = None if key in unique else i
    return {key: i for key, i in unique.items() if i is not None}


def _fit(x, offsets):
    if len(x) < 2:
        return None
    centered = x - x.mean()
    power = centered @ centered
    if power == 0:
        return None
    return float((centered @ (offsets - offsets.mean())) / power * np.float32(1_000_000))


class Synchronizer:
    """Align by strip ID, unique identical RGB pictures or common-clock nanoseconds."""

    def __init__(self, fps=30):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("expected a positive frame rate")
        self.fps = np.float32(fps)

    def align(self, reference, recording, *, method="timecode", **options):
        """Scan two files. Content matching requires identical decoded pixels."""
        from .timeline import scan

        return self.align_videos(scan(reference, **options), scan(recording, **options), method=method)

    @staticmethod
    def align_videos(reference, recording, *, method="timecode"):
        """Fit recording minus reference elapsed time on common landmarks."""
        if method == "timecode":
            left, right = reference.positions, recording.positions
            report = recording.report.get("clip", recording.report)
        elif method == "content":
            if reference.size != recording.size:
                raise ValueError("content requires matching frame sizes")
            left, right = _content(reference), _content(recording)
            report = {}
        else:
            raise ValueError("expected timecode or content")
        ids = sorted(left.keys() & right.keys(), key=right.get)
        a = np.array([left[k] for k in ids], dtype=np.intp)
        b = np.array([right[k] for k in ids], dtype=np.intp)
        if np.any(np.diff(a) <= 0):
            raise ValueError("matched IDs have conflicting order, check the source and --frames")
        x, xc = _clock(reference)
        y, yc = _clock(recording)
        offsets = y[b] - x[a]
        return Alignment(
            ids,
            a,
            b,
            offsets,
            _fit(x[a], offsets),
            len(ids) / max(len(left), 1),
            report.get("missing_ids") if report.get("missing_ids") is not None else report.get("skipped_ids"),
            (
                report.get("interior_repeats")
                if report.get("interior_repeats") is not None
                else report.get("repeats")
            ),
            (xc, yc),
        )

    def align_timestamps(self, reference, recording):
        """Map each capture to its unique nearest reference within half a nominal frame, else -1.

        Inputs share the same clock and contain strictly increasing integer nanoseconds.
        """
        ref, cap = (np.asarray(x) for x in (reference, recording))
        for times in (ref, cap):
            if (
                times.ndim != 1
                or times.dtype.kind != "i"
                or not times.size
                or np.any(times[1:] <= times[:-1])
            ):
                raise ValueError("expected increasing signed integer nanoseconds")
        ref, cap = ref.astype(np.int64), cap.astype(np.int64)
        pos = np.searchsorted(ref, cap)
        before, after = np.maximum(pos - 1, 0), np.minimum(pos, len(ref) - 1)
        low, high = np.abs(cap - ref[before]), np.abs(cap - ref[after])
        nearest = np.where(low < high, before, after)
        valid = ((before == after) | (low != high)) & (
            np.minimum(low, high) < np.float32(500_000_000) / self.fps
        )
        return np.where(valid, nearest, -1)
