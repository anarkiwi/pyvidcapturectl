"""Gray codes under geometric and signal changes, including the default scan decoder."""

import subprocess

import numpy as np
import pytest
from scipy.ndimage import zoom

from pyvidcapturectl import timecode as tc
from pyvidcapturectl.timeline import scan


def test_cell_boundaries():
    """MSB-first Gray code for 6 is 0101. A white reference precedes it."""
    row = tc.timecode_row(6, 13, bits=4)
    assert row.dtype == np.float32
    np.testing.assert_array_equal(row, [1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1])
    with pytest.raises(ValueError):
        tc.timecode_row(6, 4, bits=4)


@pytest.mark.parametrize("width", [17, 35, 160, 1920])
def test_native_strip(width):
    """Match SSRAST01's integer cell boundaries without a display."""
    row = tc.timecode_row(0x5555, width)
    edges = (np.arange(18) * width + 8) // 17
    # The Gray code is 0x7fff, so only the first data cell is black.
    assert np.flatnonzero(row == 0).tolist() == list(range(edges[1], edges[2]))


def test_state_codes():
    """Guard cells let every byte survive gain, pedestal, noise and horizontal scaling."""
    base = np.full((16, 101, 3), 0.125, np.float32)
    rng = np.random.default_rng(3)
    for index in range(tc.state_index_capacity()):
        frame = tc.with_state_index(base, index + 256)
        np.testing.assert_array_equal(tc.crop_strip(frame), base[:-8])
        degraded = 0.6 * frame + 0.1 + 0.01 * rng.standard_normal(frame.shape, dtype=np.float32)
        assert tc.read_state_index(zoom(degraded, (1, 0.75, 1), order=1)) == index
    assert tc.read_state_index(base) is None
    assert np.all(base == 0.125)


def test_timecode_and_scan(tmp_path):
    """A repeated frame survives a real video encode and default timeline scan."""
    base = np.zeros((16, 96, 3), np.float32)
    indices = [0, 1, 1, 3, 65535]
    frames = np.stack([tc.burn_timecode(base, i) for i in indices])
    assert [tc.read_timecode(frame) for frame in frames] == indices
    assert tc.read_timecode(frames[0] * 0.1) is None
    np.testing.assert_array_equal(tc.read_codes(frames[:, -8:], bits=16), indices)
    assert np.all(tc.read_codes(frames[:, -8:] * 0.1, bits=16) == -1)
    path = tmp_path / "gray.mkv"
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-s",
        "96x16",
        "-pix_fmt",
        "rgb24",
        "-i",
        "-",
        "-c:v",
        "ffv1",
        str(path),
    ]
    subprocess.run(command, input=(frames * 255).astype(np.uint8).tobytes(), check=True)
    assert scan(path).positions == {0: 0, 1: 1, 3: 3, 65535: 4}


def test_single_pixel_cells():
    """Each cell's sample columns lie within its own boundaries even at the minimum width."""
    base = np.zeros((4, 10, 3), np.float32)
    for index in range(256):
        assert tc.read_state_index(tc.with_state_index(base, index)) == index
    assert tc.read_state_index(base[:, :-1]) is None
