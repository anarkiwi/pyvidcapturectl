"""Gray-coded state strips with two references and frame strips with one white marker."""

from __future__ import annotations

from functools import lru_cache

import numpy as np


def state_index_capacity(bits=8):
    """Number of distinct state indices a strip can carry."""
    return 1 << bits


@lru_cache(maxsize=32)
def _edges(width, count):
    """Nearest pixel boundaries, rounding half-pixel ties to even."""
    if width < count or count < 2:
        raise ValueError("A strip needs a marker and at least one column per bit")
    whole, rem = np.divmod(width * np.arange(count + 1), count)
    return whole + ((2 * rem > count) | ((2 * rem == count) & (whole % 2 == 1)))


def _gray_bits(index, bits):
    return ((index ^ (index >> 1)) >> np.arange(bits - 1, -1, -1)) & 1


def _binary(gray):
    bits = gray.shape[-1]
    binary = np.bitwise_xor.accumulate(gray, axis=-1, dtype=np.int64)
    return np.sum(binary << np.arange(bits - 1, -1, -1), axis=-1)


def _stamp(frame, row, strip_px):
    out = np.array(frame, dtype=np.float32, copy=True)
    out[max(0, out.shape[0] - int(strip_px)) :] = row[:, None]
    return out


def with_state_index(frame, index, *, bits=8, strip_px=8):
    """Mark the bottom edge with white, the wrapped state in Gray code, and black."""
    edges = _edges(frame.shape[1], bits + 2)
    code = _gray_bits(int(index) % state_index_capacity(bits), bits)
    row = np.repeat(np.r_[1, code, 0], np.diff(edges))
    return _stamp(frame, row, strip_px)


def read_state_index(frame, *, bits=8, strip_px=8, min_contrast=0.15):
    """Decode against the guard cells, returning None for inadequate contrast.

    Sample the middle half of each cell at five points to tolerate horizontal scaling.
    """
    height, width = frame.shape[:2]
    if width < bits + 2 or not height or strip_px <= 0:
        return None
    rows = min(int(strip_px), height)
    margin = rows // 4
    strip = frame[height - rows + margin : height - margin]
    edges = _edges(width, bits + 2)
    cols = edges[:-1, None] + np.diff(edges)[:, None] * np.arange(2, 7) // 8
    samples = np.asarray(strip[:, cols], dtype=np.float32)
    cells = np.median(samples.mean(axis=-1), axis=(0, 2))
    if cells[0] - cells[-1] < min_contrast:
        return None
    return int(_binary(cells[1:-1] > np.float32(0.5) * (cells[0] + cells[-1])))


def crop_strip(frame, *, strip_px=8):
    """Remove the state-index strip before analysis."""
    frame = np.asarray(frame)
    return frame[: max(0, frame.shape[0] - int(strip_px))]


def timecode_row(index: int, width: int, *, bits: int = 16) -> np.ndarray:
    """Return a unit-range float32 row with a white marker followed by Gray-coded bits."""
    edges = _edges(width, bits + 1)
    cells = np.empty(bits + 1, dtype=np.float32)
    cells[0] = 1
    cells[1:] = _gray_bits(int(index), bits)
    return np.repeat(cells, np.diff(edges))


def burn_timecode(frame: np.ndarray, index: int, *, bits: int = 16, strip_px: int = 8) -> np.ndarray:
    """Return a copy of the frame with a croppable bottom-edge timecode."""
    return _stamp(frame, timecode_row(index, frame.shape[1], bits=bits), strip_px)


def read_codes(strips: np.ndarray, *, bits: int, min_contrast: float = 0.25) -> np.ndarray:
    """Frame indices from (frames, rows, width, channels) unit-range strips, -1 where unreadable."""
    edges = _edges(strips.shape[2], bits + 1)
    strip = np.mean(strips, axis=(1, 3), dtype=np.float32)
    cells = np.add.reduceat(strip, edges[:-1], axis=1)
    cells /= np.diff(edges).astype(np.float32)
    mean = cells.mean(axis=1, keepdims=True)
    legible = (np.ptp(cells, axis=1) >= min_contrast) & (cells[:, 0] >= mean[:, 0])
    return np.where(legible, _binary(cells[:, 1:] > mean), -1)


def read_timecode(
    frame: np.ndarray, *, bits: int = 16, strip_px: int = 8, min_contrast: float = 0.25
) -> int | None:
    """Read a single frame's timecode, or None for a missing or washed-out strip."""
    strip = frame[None, max(0, frame.shape[0] - strip_px) :]
    code = read_codes(strip, bits=bits, min_contrast=min_contrast)[0]
    return None if code < 0 else int(code)
