"""Unit-range stimuli, noise sampling and spatial calibration."""

import numpy as np
import pytest

from pyvidcapturectl import patterns


def image(name, index=0, **params):
    """One odd-sized frame with a reproducible noise source."""
    return patterns.generate(
        name, width=95, height=63, frame_index=index, rng=np.random.default_rng(5), **params
    )


@pytest.mark.parametrize("name", patterns.PATTERNS)
def test_frame(name):
    """Both spatial axes, the channel order and the time dependence are deterministic."""
    frame = image(name)
    assert frame.shape == (63, 95, 3)
    assert frame.dtype == np.float32
    assert 0 <= frame.min() <= frame.max() <= 1
    assert np.array_equal(frame, image(name, 8)) == (name not in ("motion_ball", "grating_sweep"))


def test_calibration():
    """Calibration stimuli have known levels and orientation."""
    np.testing.assert_array_equal(image("smpte_bars")[0, -1], [0, 0, 0.75])
    np.testing.assert_array_equal(np.unique(image("luma_ramp", steps=5)), np.arange(5, dtype=np.float32) / 4)
    np.testing.assert_array_equal(image("chroma_ramp")[0, 0], [1, 0, 0])
    assert np.all(image("chroma_ramp")[-1] == 1)
    assert np.all(image("black") == 0)
    assert np.all(image("flat_grey", level=0.25) == 0.25)
    assert np.all(image("zoneplate")[31, 47] == 1)


def test_band_noise_samples(monkeypatch):
    """Replay the first colour triple of the PCG64 registration texture."""
    import cv2

    resize = cv2.resize  # pylint: disable=no-member

    def sample(array, *args, **opts):
        assert array.dtype == np.float32
        np.testing.assert_array_equal(array[0, 0], np.array([0.77395606, 0.43887845, 0.85859793], np.float32))
        return resize(array, *args, **opts)

    monkeypatch.setattr(cv2, "resize", sample)
    patterns.generate("band_noise", width=96, height=64, rng=np.random.default_rng(42))


def test_errors():
    """Invalid stimulus requests fail before allocating frames."""
    with pytest.raises(ValueError, match="unknown pattern"):
        image("absent")
    with pytest.raises(ValueError, match="dimensions"):
        patterns.generate("black", width=0, height=8, rng=None)
