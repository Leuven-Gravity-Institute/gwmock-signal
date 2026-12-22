"""The shorter device kernel that reads a series oversampled by two."""

from __future__ import annotations

import numpy as np
import pytest

from gwmock_signal.projection.resampling import (
    DEFAULT_KAISER_BETA,
    DEFAULT_SINC_TAPS,
    OVERSAMPLED_READ_BETA,
    OVERSAMPLED_READ_TAPS,
    oversampled_read_weights,
    resample_uniform_sinc,
)

pytestmark = pytest.mark.unit

HALF = (OVERSAMPLED_READ_TAPS - 1) // 2


@pytest.fixture
def _double_precision():
    """JAX in 64-bit mode, as the projection requires."""
    jax = pytest.importorskip("jax")
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def _gain_error(frequency):
    """Largest error of the kernel on ``exp(i pi frequency n)``, over positions between two samples."""
    fraction = np.linspace(0.0, 1.0, 101)[:-1]
    weights = np.polynomial.chebyshev.chebval(2.0 * fraction - 1.0, oversampled_read_weights())
    read = np.exp(1j * np.pi * frequency * np.arange(-HALF, HALF + 1)) @ weights
    return np.max(np.abs(read - np.exp(1j * np.pi * frequency * fraction)))


def test_the_weights_read_every_frequency_an_oversampled_series_holds():
    """Up to half the kernel's Nyquist, where the input's own Nyquist lies, plus what Earth's rotation adds."""
    assert max(_gain_error(frequency) for frequency in np.linspace(0.0, 0.5001, 101)) < 5e-14


def test_the_weights_are_not_for_a_series_that_was_not_oversampled():
    """The premise of using them only after the oversampling: near Nyquist they are wrong."""
    assert _gain_error(0.95) > 0.1


def test_the_weights_are_the_kaiser_windowed_sinc():
    """The expansion in the fraction reproduces the kernel's formula, normalised, at every tap."""
    fraction = np.linspace(0.0, 1.0, 57)[:-1, None]
    x = fraction - np.arange(-HALF, HALF + 1)
    window = np.i0(OVERSAMPLED_READ_BETA * np.sqrt(1.0 - (x / (HALF + 1.0)) ** 2)) / np.i0(OVERSAMPLED_READ_BETA)
    expected = np.sinc(x) * window
    expected /= expected.sum(axis=1, keepdims=True)
    weights = np.polynomial.chebyshev.chebval(2.0 * fraction[:, 0] - 1.0, oversampled_read_weights()).T
    np.testing.assert_allclose(weights, expected, rtol=0, atol=5e-15)


def _band_limited_pair(n):
    """Two series of noise with nothing above half their Nyquist frequency."""
    spectrum = np.random.default_rng(3).normal(size=(2, n // 2 + 1, 2)) @ np.array([1.0, 1j])
    spectrum[:, n // 4 :] = 0.0
    series = np.fft.irfft(spectrum, n=n)
    return series / np.max(np.abs(series))


@pytest.mark.usefixtures("_double_precision")
def test_the_device_read_agrees_with_the_default_kernel_and_its_ends():
    """Both kernels give the same values inside, and zero outside, the series."""
    from gwmock_signal.projection.jax_projection import _read_oversampled

    n = 2048
    series = _band_limited_pair(n)
    rng = np.random.default_rng(5)
    index = np.arange(100, n - 100)
    fraction = rng.uniform(-30.0, 30.0, index.size)
    read = np.asarray(_read_oversampled(series, index, n, fraction=fraction))
    for row, values in zip(read, series, strict=True):
        expected = resample_uniform_sinc(
            values, index, fraction=fraction, taps=DEFAULT_SINC_TAPS, beta=DEFAULT_KAISER_BETA
        )
        # Where neither kernel reaches past an end; the longer one does first.
        inside = np.abs(index + fraction - n / 2) < n / 2 - 65
        assert np.max(np.abs(row - expected)[inside]) < 1e-12

    whole = np.array([-1, 0, n - 1, n - 1, 5, 5, 2**31 - 1])
    shift = np.array([0.5, 0.0, 0.0, 0.5, -5.5, np.nan, 1.0])
    ends = np.asarray(_read_oversampled(series, whole, n, fraction=shift))
    np.testing.assert_allclose(ends[:, 1:3], series[:, [0, n - 1]], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(ends[:, [0, 3, 4, 5, 6]], 0.0)


@pytest.mark.usefixtures("_double_precision")
def test_a_kernel_the_caller_chose_is_the_one_that_reads(monkeypatch):
    """The shorter kernel stands in for the default only."""
    from gwmock_signal.projection import jax_projection

    called = []
    monkeypatch.setattr(jax_projection, "_read_oversampled", lambda *_, **__: called.append("short"))
    series, index = np.ones((2, 512)), np.arange(200, 210)
    common = {"fraction": 0.25, "oversampled": True}
    jax_projection._read_polarizations(series, index, 512, taps=DEFAULT_SINC_TAPS, beta=DEFAULT_KAISER_BETA, **common)
    assert called == ["short"]
    read = jax_projection._read_polarizations(series, index, 512, taps=63, beta=16.0, **common)
    np.testing.assert_allclose(read, 1.0, rtol=0, atol=1e-12)
    assert called == ["short"]
