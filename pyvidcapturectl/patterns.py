"""Synthetic RGB video patterns with unit-range float32 samples."""

from __future__ import annotations

import numpy as np

__all__ = ["BAND_NOISE_SIGMA", "PATTERNS", "centred", "generate"]

PATTERNS = (
    "zoneplate",
    "grating_sweep",
    "smpte_bars",
    "luma_ramp",
    "chroma_ramp",
    "dot_lattice",
    "siemens_star",
    "noise_1f",
    "band_noise",
    "flat_grey",
    "black",
    "motion_ball",
)

#: Band-noise blur radius as a fraction of width.
BAND_NOISE_SIGMA = 0.025
_PI = np.float32(np.pi)


def generate(name, *, width, height, frame_index=0, rng, **params):
    """Render one stimulus frame as ``(H, W, 3) float32`` in ``[0, 1]``, RGB.

    ``frame_index`` advances the time-varying patterns; ``rng`` seeds the
    stochastic ones. Extra keyword arguments are pattern-specific overrides.
    """
    try:
        fn = _GENERATORS[name]
    except KeyError as exc:
        raise ValueError(f"unknown pattern {name!r}; known: {', '.join(PATTERNS)}") from exc
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError("Expected positive frame dimensions")
    frame = fn(width, height, int(frame_index), rng, **params)
    if frame.ndim == 2:
        frame = np.repeat(frame[:, :, None], 3, axis=2)
    return np.clip(frame, 0.0, 1.0, out=frame)


def _axis(length):
    return np.arange(length, dtype=np.float32) - np.float32(length - 1) / np.float32(2)


def centred(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Centred isotropic pixel axes, ``x`` a row and ``y`` a column, the longer side spanning [-1, 1]."""
    radius = np.float32(max(width, height)) / np.float32(2)
    x = _axis(width) / radius
    y = _axis(height) / radius
    return x[None, :], y[:, None]


def _zoneplate(width, height, _frame_index, _rng, nyquist_frac=1.0):
    x = _axis(width)
    y = _axis(height)
    r2 = y[:, None] ** 2 + x[None, :] ** 2
    return 0.5 + 0.5 * np.cos(_PI * np.float32(nyquist_frac) / np.float32(min(width, height)) * r2)


def _grating_sweep(
    width, height, frame_index, _rng, cpp_min=0.005, cpp_max=0.25, hz=1.0, fps=60.0, angle=0.0
):
    x, y = centred(width, height)
    angle = np.float32(angle)
    scale = np.float32(max(width, height)) / np.float32(2)
    u = (np.cos(angle) * x + np.sin(angle) * y) * scale + scale
    slope = (np.float32(cpp_max) - np.float32(cpp_min)) / (np.float32(4) * scale)
    chirp = np.float32(cpp_min) * u + slope * u**2
    phase = np.float32(hz) * np.float32(frame_index) / np.float32(fps)
    return 0.5 + 0.5 * np.sin(np.float32(2) * _PI * (chirp + phase))


_BARS75 = np.array(
    [
        [0.75, 0.75, 0.75],
        [0.75, 0.75, 0.0],
        [0.0, 0.75, 0.75],
        [0.0, 0.75, 0.0],
        [0.75, 0.0, 0.75],
        [0.75, 0.0, 0.0],
        [0.0, 0.0, 0.75],
    ],
    dtype=np.float32,
)
_PLUGE = np.array(
    [[0.0, 0.0, 0.2], [1.0, 1.0, 1.0], [0.2, 0.0, 0.2], [0.0, 0.0, 0.0], [0.04, 0.04, 0.04]],
    dtype=np.float32,
)


def _bar_row(width, colors):
    idx = np.minimum((np.arange(width) * len(colors)) // width, len(colors) - 1)
    return colors[idx]


def _smpte_bars(width, height, _frame_index, _rng):
    top = height * 2 // 3
    mid = height * 3 // 4
    frame = np.empty((height, width, 3), dtype=np.float32)
    frame[:top] = _bar_row(width, _BARS75)
    frame[top:mid] = _bar_row(width, _BARS75[::-1] * np.float32([[0.0, 0.0, 1.0]]))
    frame[mid:] = _bar_row(width, _PLUGE)
    return frame


def _luma_ramp(width, height, _frame_index, _rng, steps=0):
    ramp = np.linspace(0.0, 1.0, width, dtype=np.float32)
    if steps:
        ramp = np.floor(ramp * steps) / max(steps - 1, 1)
    return np.repeat(ramp[None, :], height, axis=0)


def _hue_rgb(hue):
    h6 = 6.0 * hue
    return np.stack(
        [
            np.clip(np.abs(h6 - 3.0) - 1.0, 0.0, 1.0),
            np.clip(2.0 - np.abs(h6 - 2.0), 0.0, 1.0),
            np.clip(2.0 - np.abs(h6 - 4.0), 0.0, 1.0),
        ],
        axis=-1,
    )


def _chroma_ramp(width, height, _frame_index, _rng):
    hue = _hue_rgb(np.linspace(0.0, 1.0, width, endpoint=False, dtype=np.float32))
    sat = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None, None]
    return (1.0 - sat) + sat * hue[None, :, :]


def _dot_lattice(width, height, _frame_index, _rng, pitch=16.0, sigma=1.6, offset=0.0):
    def profile(n):
        p = (np.arange(n, dtype=np.float32) + offset) % pitch - pitch / 2.0
        return np.exp(-0.5 * (p / sigma) ** 2)

    return profile(height)[:, None] * profile(width)[None, :]


def _siemens_star(width, height, _frame_index, _rng, spokes=36):
    x, y = centred(width, height)
    theta = np.arctan2(y, x)
    return (np.sin(spokes * theta) > 0).astype(np.float32)


def _noise_1f(width, height, _frame_index, rng, beta=1.0):
    from scipy import fft

    white = rng.standard_normal((height, width), dtype=np.float32)
    rows = np.arange(height)
    fy = np.divide(np.minimum(rows, height - rows), height, dtype=np.float32)
    fx = np.arange(width // 2 + 1, dtype=np.float32) / width
    radial = np.hypot(fy[:, None], fx)
    radial[0, 0] = np.inf
    field = fft.irfft2(fft.rfft2(white) * radial ** -np.float32(beta), s=(height, width))
    field -= np.mean(field)
    scale = np.float32(6) * np.std(field) or np.float32(1)
    return 0.5 + field / scale


def _band_noise(width, height, _frame_index, rng, sigma_frac=BAND_NOISE_SIGMA):
    """Low-pass colour texture for displacement measurements."""
    import cv2

    blob = max(np.float32(2), np.float32(sigma_frac) * np.float32(width))
    shape = (max(2, int(np.float32(height) / blob)), max(2, int(np.float32(width) / blob)), 3)
    # Archived registration textures consume one 53-bit uniform sample per colour component.
    samples = rng.integers(1 << 53, size=shape, dtype=np.uint64)
    coarse = np.ldexp(samples.astype(np.float32), -53)
    field = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)  # pylint: disable=no-member
    return (field - field.min()) / (np.ptp(field) or np.float32(1))


def _flat_grey(width, height, _frame_index, _rng, level=0.5):
    return np.full((height, width), np.float32(level))


def _black(width, height, _frame_index, _rng):
    return np.zeros((height, width), dtype=np.float32)


def _motion_ball(width, height, frame_index, _rng, fps=60.0, hz=1.0, radius=0.08, background=0.1):
    phase = _PI * np.float32(hz) * np.float32(frame_index) / np.float32(fps)
    x, y = centred(width, height)
    cx = np.float32(0.8) * np.sin(phase)
    cy = np.float32(0.7) - np.float32(1.4) * np.abs(np.sin(phase))
    dist = np.hypot(x - cx, y - cy)
    edge = np.float32(2) / np.float32(max(width, height))
    ball = np.clip((radius - dist) / edge, 0.0, 1.0)
    return background + (1.0 - background) * ball


_GENERATORS = {
    "zoneplate": _zoneplate,
    "grating_sweep": _grating_sweep,
    "smpte_bars": _smpte_bars,
    "luma_ramp": _luma_ramp,
    "chroma_ramp": _chroma_ramp,
    "dot_lattice": _dot_lattice,
    "siemens_star": _siemens_star,
    "noise_1f": _noise_1f,
    "band_noise": _band_noise,
    "flat_grey": _flat_grey,
    "black": _black,
    "motion_ball": _motion_ball,
}
