"""Capture loss and strip landmarks."""

# pylint: disable=missing-function-docstring
import numpy as np
from pyvidcapturectl import alignment as L
from pyvidcapturectl.v4l2rec import FLAG_ERROR, FRAME

VBLANK_NS = 16_666_667


def card_log(n, *, breaks=(), errors=(), digest=None):
    """``n`` captures at 60 Hz, the card delivering nothing before each of ``breaks``, sequence unbroken."""
    log = np.zeros(n, FRAME)
    log["sequence"] = np.arange(n)
    log["t_ns"] = np.arange(n) * VBLANK_NS + np.searchsorted(np.asarray(breaks), np.arange(n), "right") * (
        20 * VBLANK_NS
    )
    log["flags"][list(errors)] = FLAG_ERROR
    log["digest"] = np.arange(n) // 2 + 1 if digest is None else digest
    return log


def lossy_log():
    """Restart pictures at the recording's start, before a break at 10 and through one at 20."""
    digest = np.arange(30) // 2 + 1
    digest[:3] = [100, 101, 102]
    digest[10:13] = [200, 201, 202]
    digest[13] = 202
    digest[20:] = 300 + np.arange(10)
    return card_log(30, breaks=(10, 20), errors=(2, 5, 7, 8, 9), digest=digest)


def test_the_card_is_without_the_signal_into_a_break_and_until_it_holds_a_frame_after():
    lost = L.signal_lost(lossy_log())
    assert np.flatnonzero(lost).tolist() == [7, 8, 9, 10, 11, 12, *range(20, 30)]


def test_a_log_without_a_break_loses_nothing():
    log = card_log(12, errors=(3, 11), digest=np.arange(12))
    assert not L.signal_lost(log).any() and L.signal_lost(log[:0]).size == 0


def test_clip_frames_are_lost_across_a_break_or_on_a_lost_capture():
    picked = np.array([-1, 2, -1, 4, -1, -1, 11, 14, -1])
    assert L.lost_frames(picked, lossy_log()).tolist() == [0, 0, 0, 0, 1, 1, 1, 0, 0]


def test_landmarks():
    seg = L.segments([0, 10, 20, 40, 50, 60], [0, 1, 2, 3, 4, 6])
    assert seg.tolist() == [0, 0, 0, 1, 1, 2]
    named, groups = L.anchors(np.arange(6), seg)
    assert named.tolist() == [-1, 1, 2, -1, 4, -1]
    assert groups.tolist() == [-1, 1, 1, -1, 2, -1]
    assert L.ambiguity(seg, {1: {"candidates": [2, 5]}}).tolist() == [0, 0, 0, 3, 3, 0]
    assert L.signed(np.array([255, 0, 1]), 8).tolist() == [-1, 0, 1]
    assert L.by_frame([1, 1, 2], [2, 3, 4], 3).tolist() == [-1, 3, 4]
    assert L.changes(np.array([1, 1, 2, 2, 3, 4, 5])).tolist() == [
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
