"""Timeline reports, strip decoding and driver metadata from synthetic captures."""

# pylint: disable=missing-function-docstring

import subprocess

import numpy as np
import pytest

from pyvidcapturectl.timeline import pictures, scan, timeline
from tests import takes


def test_unreadable_boundaries_wrap_and_ambiguous_codes():
    codes = np.array([65535, 0, 0, 2, -1, 4, 3, 4], dtype=np.int32)
    report, ids = timeline(codes, 16)
    assert ids == {65535: 0, 0: 1, 2: 3, 3: 6}
    assert report["repeats"] == report["gap_events"] == report["skipped_ids"] == 1
    assert report["backward_steps"] == report["unreadable"] == report["ambiguous_ids"] == 1
    limited, ids = timeline(codes, 16, frames=3)
    assert ids == {0: 1, 2: 3}
    assert limited["missing_ids"] == 1 and limited["outside_range"] == 4
    report, _ = timeline(np.array([1, -1, 1], np.int32), 16, 4)
    assert report["interior_repeats"] == 0


@pytest.mark.parametrize("codes,bits,frames", [([1], 0, None), ([1], 16, 65537), ([[2]], 8, None)])
def test_invalid_codes(codes, bits, frames):
    with pytest.raises(ValueError):
        timeline(codes, bits, frames)


def clip(path, ids):
    data = np.zeros((len(ids), 16, 32, 3), np.uint8)
    data[:, -4:, :, 0] = np.array(ids, np.uint8)[:, None, None]
    data[:, :-4] = 120
    cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-s", "32x16", "-pix_fmt", "rgb24"]
    cmd += ["-r", "25", "-i", "-", "-c:v", "ffv1", "-pix_fmt", "bgr0", str(path)]
    subprocess.run(cmd, input=data.tobytes(), check=True)
    return path


def red_codes(strips, *, bits):
    assert bits == 8 and strips.dtype == np.float32
    assert strips.shape[1:] == (4, 32, 3)
    ids = np.rint(strips[:, 0, 0, 0] * np.float32(255)).astype(np.int32)
    ids[ids == 255] = -1
    return ids


def test_scan_restricts_selected_ids_to_bounded_clip(tmp_path):
    path = clip(tmp_path / "clip.mkv", [4, 255, 0, 1, 1, 3, 4, 4])
    video = scan(path, strip_px=4, bits=8, read_codes=red_codes, frames=5)
    assert video.positions == {0: 2, 1: 3, 3: 5, 4: 6}
    assert video.times_ms.dtype == np.float32
    np.testing.assert_array_equal(video.times_ms, np.arange(8, dtype=np.float32) * 40)
    bounded = video.report["clip"]
    assert bounded["start"] == 2 and bounded["stop"] == 7
    assert bounded["skipped_ids"] == bounded["missing_ids"] == bounded["interior_repeats"] == 1
    assert video.report["unreadable"] == 1 and video.report["span_ms"] == 280
    with pictures(path, video.size, indices={3, 5}) as frames:
        selected = [rgb.copy() for rgb in frames]
    assert [rgb[-1, 0, 0] for rgb in selected] == [1, 3]
    assert all(np.all(rgb[:-4] == 120) for rgb in selected)
    with pytest.raises(ValueError, match="strip does not fit"):
        scan(path, strip_px=16, bits=8, read_codes=red_codes)


@pytest.mark.parametrize("ids", [[0, 255, 4], [0, 2, 1, 4], [4, 0]])
def test_uncertain_bounded_clip_preserves_global_report(tmp_path, ids):
    path = clip(tmp_path / "clip.mkv", ids)
    video = scan(path, strip_px=4, bits=8, read_codes=red_codes, frames=5)
    assert "clip" not in video.report and video.report["decoded"] == len(ids)


def test_usb_sidecar_restores_duplicated_captures(tmp_path):
    path = takes.recorded(tmp_path / "usb.mkv", takes.jpegs([1, 1, 3, 4, 4]))
    video = scan(path, strip_px=4, bits=8, read_codes=red_codes)
    assert video.report["decoded"] == 5
    assert video.report["v4l2"].pop("max_driver_interval_ns") == 16_667_000
    assert video.report["v4l2"] == {"driver_skips": 0, "error_flags": 0, "identical_repeats": 2}
