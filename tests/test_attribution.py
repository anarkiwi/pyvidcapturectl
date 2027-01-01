"""Synthetic frame attribution against integer source and capture clocks."""

# pylint: disable=missing-function-docstring

import numpy as np
import pytest

from pyvidcapturectl import attribution as lock
from pyvidcapturectl.v4l2rec import FRAME


def take(slots, *, lead=8, count=6, tail=0, trust=None, view=None, epoch=10**16):
    """Two captures per picture with a display on an independent clock."""
    slots = np.asarray(slots, dtype=np.int64)
    shown = slots // 2
    code = (shown - lead) & 65535
    frames = np.zeros(len(slots), dtype=FRAME)
    frames["t_ns"] = epoch + slots * 16666667
    frames["sequence"] = slots
    frames["digest"] = shown + 1
    flips = np.zeros(lead + count + tail + 1, dtype=[("frame", "i8"), ("t_ns", "i8"), ("flags", "i8")])
    flips["frame"] = np.arange(len(flips))
    flips["t_ns"] = epoch // 2 + flips["frame"] * 33333334
    return lock.attribute(
        code, frames, flips, lead=lead, count=count, tail=tail, hold=1, trusted=trust, view=view
    )


def test_continuous():
    found = take(np.arange(28))
    assert lock.require_anchor(found, "clip").complete
    assert found.first_capture == 16 and found.shown.tolist() == (np.arange(28) // 2 - 8).tolist()
    assert found.record()["strips_agree"] == 28 and found.source_offset == 8
    assert found.behind == 0 and "6/6 clip frames" in found.summary()
    assert found.line.margin(np.array([10**16], dtype=np.int64)).shape == (1,)
    assert found.frame0_ns > 10**16 and found.drift_ppm == pytest.approx(0)
    view = lock.View(2, 3, np.arange(20, 26))
    assert take(np.arange(28), view=view).shown.tolist() == [0, 0, 1, 1, 2, 2]
    assert view.span(np.array([], dtype=np.int64)) == (0, -1)


def test_unmarked():
    with pytest.raises(lock.AnchorError):
        take(np.arange(28), trust=np.zeros(28, dtype=bool))
    slots = np.r_[0:12, 16:28]
    found = take(slots, trust=slots < 12)
    assert found.runs == 2 and found.drops == 4 and found.complete
    np.testing.assert_array_equal(found.shown, slots // 2 - 8)


def test_middle_run():
    slots = np.r_[0:30, 35:70, 75:100]
    found = take(slots, lead=18, count=17, tail=15, trust=(slots < 30) | (slots >= 75))
    assert found.complete and found.clock[0]["run"] == 1
    actual = slots // 2 - 18
    assert np.all((found.shown - found.ambiguity <= actual) & (actual <= found.shown))
