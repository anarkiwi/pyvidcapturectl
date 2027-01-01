"""Landmark, content and clock alignment."""

# pylint: disable=missing-function-docstring
import numpy as np
import pytest
from pyvidcapturectl import Synchronizer
from pyvidcapturectl.timeline import Video
from pyvidcapturectl.v4l2rec import FRAME, sidecar
from tests.test_timeline import clip, red_codes


def test_files(tmp_path):
    ref = clip(tmp_path / "ref.mkv", [0, 1, 2, 3])
    rec = clip(tmp_path / "rec.mkv", [0, 1, 1, 3])
    sync = Synchronizer()
    opts = {"strip_px": 4, "bits": 8, "read_codes": red_codes, "frames": 4}
    aligned = sync.align(ref, rec, **opts)
    assert aligned.ids == [0, 1, 3]
    assert aligned.confidence == 0.75 and aligned.drift_ppm == 0
    assert aligned.dropped_frames == aligned.repeated_frames == 1
    content = sync.align(ref, rec, method="content", **opts)
    assert content.reference_indices.tolist() == [0, 3]
    assert content.dropped_frames is None


def test_driver_clock(tmp_path):
    path = tmp_path / "a.mkv"
    ms = np.array([0, 100, 200], np.float32)
    ref = Video(None, (32, 16), ms, {1: 0, 2: 1, 3: 2}, {})
    rec = Video(path, (32, 16), ms, ref.positions, {})
    rows = np.zeros(3, dtype=FRAME)
    rows["t_ns"] = 10**16 + np.arange(3) * 100_010_000
    rows.tofile(sidecar(path))
    aligned = Synchronizer.align_videos(ref, rec)
    assert aligned.clocks == ("pts", "v4l2")
    assert aligned.drift_ppm == pytest.approx(100, abs=0.1)
    assert aligned.offsets_ms.dtype == np.float32
    rows[:1].tofile(sidecar(path))
    with pytest.raises(ValueError, match="length"):
        Synchronizer.align_videos(ref, rec)
    with pytest.raises(ValueError, match="conflicting"):
        Synchronizer.align_videos(ref, Video(None, (32, 16), ms, {1: 2, 2: 0}, {}))
    with pytest.raises(ValueError, match="timecode"):
        Synchronizer.align_videos(ref, rec, method="invalid")


def test_common_clock():
    sync = Synchronizer(25)
    origin = 10**16
    ref = origin + np.array([0, 40_000_000])
    cap = origin + np.array([-20_000_001, 1, 20_000_000, 20_000_001])
    assert sync.align_timestamps(ref, cap).tolist() == [-1, 0, -1, 1]
    with pytest.raises(ValueError):
        sync.align_timestamps(ref, cap[::-1])
    with pytest.raises(ValueError):
        Synchronizer(0)
