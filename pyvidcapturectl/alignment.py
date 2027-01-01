"""Capture continuity, strip anchors and frame loss across signal outages."""

import numpy as np
from .v4l2rec import FLAG_ERROR

#: A capture interval past the midpoint between one capture period and two is a lost capture or an outage.
GAP_PERIODS = 1.5


def segments(t_ns: np.ndarray, sequence: np.ndarray) -> np.ndarray:
    """Each capture's gap-free run: a lost sequence number or a long interval starts the next."""
    dt = np.diff(np.asarray(t_ns, dtype=np.int64))
    if not dt.size:
        return np.zeros(np.size(t_ns), dtype=np.int64)
    breaks = (dt > GAP_PERIODS * np.median(dt)) | (np.diff(sequence) != 1)
    return np.r_[0, np.cumsum(breaks)].astype(np.int64)


def signed(codes: np.ndarray, bits: int) -> np.ndarray:
    """Strip codes as clip frame indices, the lead-in's wrapped ones negative."""
    half = 1 << (bits - 1)
    return np.where(codes >= half, codes - (1 << bits), codes)


def changes(digest: np.ndarray) -> np.ndarray:
    """Captures whose bytes differ from the capture before's, outside any run of three such in a row.

    A frame lasting over one and a half captures cannot be captured once twice running, so a longer
    run of changes is the card's picture settling, not frames starting.
    """
    new = np.r_[False, digest[1:] != digest[:-1]]
    edges = np.flatnonzero(np.diff(np.r_[0, new.astype(np.int8), 0]))
    length = np.zeros(new.size + 1, dtype=np.int64)
    np.add.at(length, edges[::2], edges[1::2] - edges[::2])
    np.subtract.at(length, edges[1::2], edges[1::2] - edges[::2])
    return new & (np.cumsum(length)[:-1] < 3)


def signal_lost(log: np.ndarray) -> np.ndarray:
    """Per capture of a V4L2 frame log, whether the card showed it without the device's signal.

    A break between gap-free runs (:func:`segments`) is the card
    delivering nothing. The captures running into one carry the driver's error flag, corrupted data;
    after one, the card's restart pictures differ from the capture before every time until it holds a
    frame again, since each of the device's frames is captured twice with identical bytes (:func:`changes`).
    So a break loses its contiguous error-flagged captures before it and its captures from it up to the
    first repeating the one before, the whole run if none does. The recording's start is no break.
    """
    seg = segments(log["t_ns"], log["sequence"])
    n = seg.size
    if not n:
        return np.zeros(0, dtype=bool)
    idx = np.arange(n)
    digest = log["digest"]
    repeat = np.r_[False, (digest[1:] == digest[:-1]) & (seg[1:] == seg[:-1])]
    held = np.full(seg[-1] + 1, n, dtype=np.int64)
    np.minimum.at(held, seg[repeat], idx[repeat])
    after = (seg > 0) & (idx < held[seg])
    error = (log["flags"] & FLAG_ERROR) != 0
    end = np.flatnonzero(np.r_[seg[1:] != seg[:-1], True])[seg]
    clean = np.maximum.accumulate(np.where(error, -1, idx))
    return after | (error & (clean[end] < idx) & (seg < seg[-1]))


def lost_frames(picked: np.ndarray, log: np.ndarray) -> np.ndarray:
    """Per clip frame, whether the card lost the device's signal over it.

    ``picked`` is each clip frame's capture in ``log``, -1 for none (:attr:`Attribution.picked`). A
    picked frame is lost where its capture is :func:`signal_lost`; an unpicked one where the nearest
    picked frames before and after it lie in different runs, a break between them.
    """
    picked = np.asarray(picked, dtype=np.int64)
    seg = segments(log["t_ns"], log["sequence"])
    frame = np.arange(picked.size)
    has = picked >= 0
    lost = np.zeros(picked.size, dtype=bool)
    lost[has] = signal_lost(log)[picked[has]]
    before = np.maximum.accumulate(np.where(has, frame, -1))
    after = np.minimum.accumulate(np.where(has, frame, picked.size)[::-1])[::-1]
    gap = np.flatnonzero(~has & (before >= 0) & (after < picked.size))
    lost[gap] = seg[picked[before[gap]]] != seg[picked[after[gap]]]
    return lost


def anchors(played: np.ndarray, seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strip-named frame starts, and each one's group: the run of starts on consecutive frames it is in.

    A program showing past frames' strips makes a group of its own, which the frame line then refuses.
    """
    k = np.arange(1, played.size)
    k = k[(seg[k] == seg[k - 1]) & (played[k - 1] >= 0) & (played[k - 1] == played[k] - 1)]
    out, group = np.full(played.size, -1, dtype=np.int64), np.full(played.size, -1, dtype=np.int64)
    out[k] = played[k]
    group[k] = np.cumsum(np.r_[True, (np.diff(played[k]) != 1) | (np.diff(seg[k]) != 0)])
    return out, group


def by_frame(frames: np.ndarray, captures: np.ndarray, count: int) -> np.ndarray:
    """Per clip frame, the capture ``captures`` gives it at ``frames`` (the last of several), or -1."""
    picked = np.full(count, -1, dtype=np.int64)
    picked[frames] = captures
    return picked


def ambiguity(seg: np.ndarray, clocks: dict) -> np.ndarray:
    """Per capture, how far below its run's numbering, the highest candidate, the lowest one lies."""
    out = np.zeros(seg.size, dtype=np.int64)
    for s, said in clocks.items():
        out[seg == s] = max(said["candidates"]) - min(said["candidates"])
    return out
