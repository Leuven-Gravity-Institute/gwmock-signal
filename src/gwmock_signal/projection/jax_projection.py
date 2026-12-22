#
# Copyright (C) 2026 Leuven Gravity Institute
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
"""JAX building blocks for on-device detector projection.

Used by the on-device (GPU) simulation path. The antenna pattern and time delay are
:mod:`gwmock_signal.projection.kernels` under :mod:`jax.numpy`, the same code the NumPy
path in :mod:`gwmock_signal.projection.network` runs; the sidereal time and the
frequency-domain projection are JAX-specific. This module imports JAX at import time, so
it must only be imported by the device path or its tests, never by always-loaded modules
(the package must still import without the optional ``[jax]`` extra).

!!! important "Double precision required"

    GPS times are ~1e9 and Julian dates ~2.45e6, so these helpers require JAX's
    64-bit mode (``jax.config.update("jax_enable_x64", True)``). The ripple
    backend enables this on construction; callers of this module must ensure it
    is enabled or results are silently wrong in float32.

!!! note "Evaluate once when Earth rotation is off"

    For ``earth_rotation=False`` the sidereal time is the same for the whole
    segment, so callers should evaluate :func:`gmst_rad` **once** at the
    reference time (a scalar) rather than per sample. Only the time-dependent
    (``earth_rotation=True``) path passes an array of times.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gwmock_signal.projection import finite_arm, kernels, solar_system
from gwmock_signal.projection.resampling import (
    DEFAULT_KAISER_BETA,
    DEFAULT_SINC_TAPS,
    OVERSAMPLED_READ_TAPS,
    OVERSAMPLING_FACTOR,
    SPEED_OF_LIGHT_M_S,
    edge_padding,
    kaiser_window_chebyshev,
    oversampled_read_weights,
    validate_kernel,
)
from gwmock_signal.projection.sidereal import GMST_KINKS

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import ArrayLike

# Julian Date of the GPS epoch (1980-01-06 00:00:00 UTC).
_JD_GPS_EPOCH = 2444244.5
# Julian Date of J2000.0.
_JD_J2000 = 2451545.0
_SECONDS_PER_DAY = 86400.0
_JULIAN_CENTURY_DAYS = 36525.0
# GPS = TAI - 19 s (fixed); TT = TAI + 32.184 s (fixed).
_GPS_MINUS_TAI = -19.0
_TT_MINUS_TAI = 32.184
# Default TAI - UTC (leap seconds), valid from 2017-01-01. Step IERS data: pass an
# explicit value for other epochs. UTC = GPS - (tai_minus_utc + _GPS_MINUS_TAI).
_DEFAULT_TAI_MINUS_UTC = 37.0
_ARCSEC_TO_RAD = math.pi / 648000.0


def gmst_rad(
    t_gps: ArrayLike,
    *,
    tai_minus_utc: float = _DEFAULT_TAI_MINUS_UTC,
    dut1: float = 0.0,
) -> Array:
    """Greenwich Mean Sidereal Time in radians (IAU 2006), as a JAX array.

    Mirrors Astropy's ``Time(..., format="gps").sidereal_time("mean")`` using the
    IAU 2006 model: the Earth Rotation Angle plus the sidereal precession
    polynomial. Fed the leap-second count and ``dut1`` that Astropy uses, it
    reproduces Astropy's GMST to better than 1e-6 rad.

    Args:
        t_gps: GPS time(s) in seconds. Scalar or any-shaped array.
        tai_minus_utc: Leap-second offset TAI - UTC in seconds. Step IERS data;
            the default (37 s) is valid from 2017-01-01. Pass the value for the
            relevant epoch for sub-millisecond accuracy.
        dut1: UT1 - UTC in seconds (IERS, |dut1| < 0.9 s). Defaults to 0; with
            the default the result is accurate to ~1e-4 rad (the neglected dut1).
            Pass Astropy's ``delta_ut1_utc`` to anchor to ~1e-6 rad.

    Returns:
        GMST in radians wrapped to ``[0, 2*pi)``, same shape as ``t_gps``.
    """
    import jax.numpy as jnp  # noqa: PLC0415 — optional [jax] dep, kept out of module import

    t_gps = jnp.asarray(t_gps, dtype=jnp.float64)
    utc_seconds = t_gps - (tai_minus_utc + _GPS_MINUS_TAI)
    jd_utc = _JD_GPS_EPOCH + utc_seconds / _SECONDS_PER_DAY
    jd_ut1 = jd_utc + dut1 / _SECONDS_PER_DAY
    jd_tt = jd_utc + (tai_minus_utc + _TT_MINUS_TAI) / _SECONDS_PER_DAY

    # Earth Rotation Angle (the dominant, linear-in-UT1 term).
    tu = jd_ut1 - _JD_J2000
    era = 2.0 * jnp.pi * jnp.mod(0.7790572732640 + 1.00273781191135448 * tu, 1.0)

    # Sidereal precession polynomial (arcseconds), evaluated in TT centuries.
    t_cent = (jd_tt - _JD_J2000) / _JULIAN_CENTURY_DAYS
    poly_arcsec = (
        0.014506
        + 4612.156534 * t_cent
        + 1.3915817 * t_cent**2
        - 0.00000044 * t_cent**3
        - 0.000029956 * t_cent**4
        - 0.0000000368 * t_cent**5
    )

    return jnp.mod(era + poly_arcsec * _ARCSEC_TO_RAD, 2.0 * jnp.pi)


def antenna_pattern(
    response: ArrayLike,
    gmst: ArrayLike,
    *,
    right_ascension: ArrayLike,
    declination: ArrayLike,
    polarization_angle: ArrayLike,
) -> tuple[Array, Array]:
    """Tensor antenna-pattern factors (F+, Fx) for one detector, as JAX arrays.

    :func:`gwmock_signal.projection.kernels.antenna_pattern` under :mod:`jax.numpy`, the same
    code the NumPy path runs, taking the detector response tensor and sidereal time as inputs
    (``response`` from :func:`gwmock_signal.projection.geometry.reconstructed_geometry`,
    ``gmst`` from :func:`gmst_rad`).

    For ``earth_rotation=False`` callers pass a scalar ``gmst`` (evaluated once at
    the reference time); the time-dependent path passes an array (e.g. via ``vmap``).

    Args:
        response: 3x3 detector response tensor.
        gmst: Greenwich Mean Sidereal Time in radians (scalar or array).
        right_ascension: Source right ascension in radians, in the **mean equator and equinox of
            date** rather than J2000. `project_polarizations_to_network` applies that rotation once
            before dispatching here; a direct caller must do the same, or the sidereal angle and the
            sky position refer to different frames -- worth 3.7% of peak strain when it was missed.
        declination: Source declination in radians.
        polarization_angle: Polarization angle psi in radians.

    Returns:
        ``(f_plus, f_cross)``, each of the broadcast shape of ``gmst`` and the angles (per-sample
        right ascension and declination give per-sample factors).
    """
    import jax.numpy as jnp  # noqa: PLC0415 — optional [jax] dep, kept out of module import

    return kernels.antenna_pattern(
        jnp.asarray(response, dtype=jnp.float64),
        jnp.asarray(gmst, dtype=jnp.float64),
        right_ascension,
        declination,
        polarization_angle,
        xp=jnp,
    )


def _arm_pattern(
    arm: ArrayLike,
    gmst: ArrayLike,
    *,
    right_ascension: ArrayLike,
    declination: ArrayLike,
    polarization_angle: ArrayLike,
) -> tuple[Array, Array, Array]:
    """Return one arm's ``(F+, Fx)`` and its alignment with the source (:func:`.kernels.arm_pattern`)."""
    import jax.numpy as jnp  # noqa: PLC0415 — optional [jax] dep, kept out of module import

    return kernels.arm_pattern(arm, gmst, right_ascension, declination, polarization_angle, xp=jnp)


def time_delay_from_geocenter(
    location: ArrayLike,
    gmst: ArrayLike,
    *,
    right_ascension: ArrayLike,
    declination: ArrayLike,
) -> Array:
    """Geocenter-to-detector time delay (seconds) for one detector, as a JAX array.

    :func:`gwmock_signal.projection.kernels.time_delay_from_geocenter` under :mod:`jax.numpy`,
    the same code the NumPy path runs, taking the detector location and sidereal time as inputs. As with :func:`antenna_pattern`,
    pass a scalar ``gmst`` for ``earth_rotation=False``.

    Args:
        location: Earth-fixed detector position in metres (3-vector).
        gmst: Greenwich Mean Sidereal Time in radians (scalar or array).
        right_ascension: Source right ascension in radians, in the **mean equator and equinox of
            date** rather than J2000. `project_polarizations_to_network` applies that rotation once
            before dispatching here; a direct caller must do the same, or the sidereal angle and the
            sky position refer to different frames -- worth 3.7% of peak strain when it was missed.
        declination: Source declination in radians.

    Returns:
        Time delay in seconds, of the broadcast shape of ``gmst`` and the angles.
    """
    import jax.numpy as jnp  # noqa: PLC0415 — optional [jax] dep, kept out of module import

    return kernels.time_delay_from_geocenter(
        jnp.asarray(location, dtype=jnp.float64),
        jnp.asarray(gmst, dtype=jnp.float64),
        right_ascension,
        declination,
        xp=jnp,
    )


def project_polarizations_fd(  # noqa: PLR0913
    frequencies: ArrayLike,
    plus: ArrayLike,
    cross: ArrayLike,
    *,
    f_plus: ArrayLike,
    f_cross: ArrayLike,
    time_delay: ArrayLike,
    n_samples: int,
    sampling_frequency: float,
    arm_length: float | None = None,
    alignment: ArrayLike | None = None,
) -> Array:
    """Project frequency-domain polarizations onto one detector, returning strain in time.

    Forms the detector response ``F+ h+ + Fx hx`` in the frequency domain, applies the
    geocenter-to-detector delay as the exact phase shift ``exp(-2j pi f tau)``, and
    inverse real-FFTs to the time-domain strain. This is the on-device counterpart of
    the ``earth_rotation=False`` branch of
    :func:`gwmock_signal.projection.network.project_polarizations_to_network`.

    The coalescence stays where the input ``plus``/``cross`` place it (``t = 0`` for
    :class:`~gwmock_signal.waveform.backends.ripple.FrequencyDomainPolarizations`); the
    caller positions it within the analysis segment.

    Args:
        frequencies: One-sided frequency grid in Hz, shape ``(n_samples // 2 + 1,)``.
        plus: Frequency-domain plus polarization on ``frequencies``.
        cross: Frequency-domain cross polarization on ``frequencies``.
        f_plus: Plus antenna-pattern factor (scalar for ``earth_rotation=False``).
        f_cross: Cross antenna-pattern factor.
        time_delay: Geocenter-to-detector delay in seconds.
        n_samples: Length of the real time series the inverse FFT produces.
        sampling_frequency: Sample rate in Hz (the ``irfft`` is scaled by it, i.e. ``/dt``).
        arm_length: For one arm of the finite-arm response, its length in metres; static. ``f_plus``,
            ``f_cross`` and ``time_delay`` are then that arm's, at its midpoint, and the residual of its
            length (:func:`~gwmock_signal.projection.kernels.finite_arm_residual`) is applied.
        alignment: With ``arm_length``, the cosine between the arm and the direction to the source.

    Returns:
        The time-domain detector strain, shape ``(n_samples,)``.
    """
    import jax.numpy as jnp  # noqa: PLC0415 — optional [jax] dep, kept out of module import

    frequencies = jnp.asarray(frequencies)
    strain_f = f_plus * jnp.asarray(plus) + f_cross * jnp.asarray(cross)
    strain_f = strain_f * jnp.exp(-2j * jnp.pi * frequencies * time_delay)
    if arm_length is not None:
        strain_f = strain_f * kernels.finite_arm_residual(
            frequencies * (arm_length / SPEED_OF_LIGHT_M_S), alignment, xp=jnp
        )
    return jnp.fft.irfft(strain_f, n=n_samples) * sampling_frequency


#: A whole sample or fraction beyond this many samples is taken as outside any series: the device kernel
#: indexes in int32, so whole samples and carried fractions are added only below it and cannot overflow.
_FAR = 2**29


def _oversample_fourier(samples: ArrayLike, n_samples: int, factor: int = OVERSAMPLING_FACTOR) -> Array:
    """Interpolate a series onto a grid ``factor`` times finer, on the device.

    The device counterpart of :func:`gwmock_signal.projection.resampling.oversample_fourier`, step for step:
    zero-padded to twice its length, the Nyquist bin split evenly between the positive and the negative
    frequency, extended with zeros to the finer grid's Nyquist frequency, and cut to
    ``factor * (n_samples - 1) + 1`` samples, sample ``k`` of the input landing on sample ``factor * k``. Exact
    for a whole series tapered to zero at both ends, as there.

    Args:
        samples: Uniformly sampled series, shape ``(n_samples,)``.
        n_samples: Length of ``samples``; static.
        factor: How many times finer the result's grid is.

    Returns:
        The interpolated series, shape ``(factor * (n_samples - 1) + 1,)``.
    """
    import jax.numpy as jnp  # noqa: PLC0415 — optional [jax] dep, kept out of module import

    padded = 2 * n_samples
    spectrum = jnp.fft.rfft(jnp.asarray(samples, dtype=jnp.float64), padded)
    spectrum = spectrum.at[-1].multiply(0.5)
    return jnp.fft.irfft(spectrum, factor * padded)[: factor * (n_samples - 1) + 1] * factor


def _interpolate_uniform_sinc(  # noqa: PLR0913
    samples: ArrayLike,
    index: ArrayLike,
    n_samples: int,
    *,
    fraction: ArrayLike | None = None,
    taps: int = DEFAULT_SINC_TAPS,
    beta: float = DEFAULT_KAISER_BETA,
) -> Array:
    """Kaiser-windowed sinc resampling of a uniformly sampled series.

    The device counterpart of
    :func:`gwmock_signal.projection.resampling.resample_uniform_sinc`; both must use the
    same kernel or the two projection paths disagree by more than either one's own error,
    so the tap count and window parameter are imported from that module rather than
    restated here.

    For a band-limited uniformly sampled signal the sinc series is the exact interpolant,
    so accuracy is set by the tap count and can be refined until it stops mattering. A
    cubic cannot be refined at all.

    Positions whose centre index falls outside ``[0, n_samples - 1]`` return zero. Taps that
    reach outside while the centre is inside are *clamped* to the first or last sample, which
    repeats it -- so this helper alone does not zero-pad. Callers that need true zero padding,
    including :func:`project_polarizations_td_rotating`, pass an already-padded array and an
    index offset by that padding; see
    :func:`gwmock_signal.projection.resampling.edge_padding`.

    The taps are accumulated in a ``fori_loop`` rather than gathered into one
    ``(taps, ...)`` array: at Einstein Telescope BNS segment lengths a 127-tap gather
    would need over a hundred arrays of ``n_samples`` live at once, and device memory —
    not arithmetic — is the binding constraint on this path.

    As there, a position may be given as an integer ``index`` plus a separate ``fraction``, which are
    never added in floating point: a float64 position near sample 10**7 resolves only ~1e-9 of a
    sample, where the fraction alone keeps its own precision.

    Args:
        samples: Uniformly sampled series, shape ``(n_samples,)``.
        index: Sample positions to evaluate at, any shape: fractional, or, with ``fraction``, whole
            numbers (an integer array).
        n_samples: Length of ``samples``.
        fraction: Offset added to each position of ``index``, in samples; broadcastable to it.
        taps: Number of kernel taps; odd.
        beta: Kaiser window shape parameter.

    Returns:
        Interpolated values, the shape of ``index``.
    """
    import jax  # noqa: PLC0415 — optional [jax] dep, kept out of module import
    import jax.numpy as jnp  # noqa: PLC0415
    from jax.scipy.special import i0  # noqa: PLC0415

    taps, beta = validate_kernel(taps, beta)
    samples = jnp.asarray(samples, dtype=jnp.float64)
    if fraction is None:
        index = jnp.asarray(index, dtype=jnp.float64)
        base = jnp.floor(index)
        frac = index - base
        base_int = base.astype(jnp.int32)
    else:
        index = jnp.asarray(index)
        if not jnp.issubdtype(index.dtype, jnp.integer):
            raise TypeError(f"index must be an integer array when fraction is given, not {index.dtype}")
        base_int, frac = _split_position(index, fraction)
    half = (taps - 1) // 2
    denominator = half + 1.0
    normalisation = i0(jnp.asarray(beta, dtype=jnp.float64))

    # The window is `i0(beta * sqrt(1 - v)) / i0(beta)` with `v = (x / denominator) ** 2`, evaluated
    # once per tap. Because `i0` is even, that composition is analytic in `v`, so a polynomial in `v`
    # replaces both the `i0` and the `sqrt`: measured 2.18x on this kernel in float64, with the error
    # against an analytic sinusoid unchanged at 4.027e-12 of peak. `beta` is static here, so the fit
    # happens on the host once per distinct beta. `None` means no degree reached the accuracy target,
    # and then `i0` is kept rather than a worse window accepted.
    window_coefficients = kaiser_window_chebyshev(float(beta))
    coefficients = None if window_coefficients is None else jnp.asarray(window_coefficients, dtype=jnp.float64)

    def _window(x: Array) -> Array:
        if coefficients is None:
            return i0(beta * jnp.sqrt(jnp.maximum(0.0, 1.0 - (x / denominator) ** 2))) / normalisation
        # Clamped at 1 to mirror the exact form's `maximum(0.0, 1 - v)`, and **unreachable by
        # construction**: `x = frac - offset` with `frac` in [0, 1) and `offset` in [-half, half]
        # gives `|x| < half + 1 = denominator`, so `v < 1` strictly. Verified by mutation -- removing
        # the clamp changes no test result, because no input reaches it. Kept so the two
        # implementations read alike, not because it guards a live case; a reader who assumes it is
        # load-bearing would be wrong.
        #
        # Clenshaw in the Chebyshev basis, never monomials: converting a degree-24 fit and using
        # Horner was measured to cost three orders of accuracy (1.9e-14 against 1.8e-11).
        v = jnp.minimum(1.0, (x / denominator) ** 2)
        t = 2.0 * v - 1.0
        b_kp1 = jnp.zeros_like(t)
        b_kp2 = jnp.zeros_like(t)
        for coefficient in coefficients[:0:-1]:
            b_kp1, b_kp2 = 2.0 * t * b_kp1 - b_kp2 + coefficient, b_kp1
        return t * b_kp1 - b_kp2 + coefficients[0]

    # One sine for the whole tap loop, hoisted exactly as the NumPy path does it; see
    # :func:`gwmock_signal.projection.resampling.resample_uniform_sinc` for why the reduction is
    # to [-1/2, 1/2] and not [0, 1). Worth more here than there: this path's window is a
    # polynomial, so the sine was the loop's dominant cost rather than a small share of it. The
    # `(-1)**nearest` factor cancels in the normalised quotient and is kept for the same reason
    # as there: so each `weight` is the kernel weight and not its negation.
    nearest = jnp.round(frac)
    hoisted_sine = jnp.where(nearest == 0.0, 1.0, -1.0) * jnp.sin(jnp.pi * (frac - nearest))

    def _accumulate(step: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        total, weight_sum = carry
        offset = step - half
        x = frac - offset
        # sin(pi*(frac - offset)) = (-1)**offset * sin(pi*frac); the sign flip is exact. `x == 0`
        # only at `frac == 0`, `offset == 0`, where sinc is 1 and the divisor is substituted so
        # the invalid division never happens.
        numerator = jnp.where(offset % 2 == 0, hoisted_sine, -hoisted_sine)
        at_zero = x == 0.0
        sinc = jnp.where(at_zero, 1.0, numerator / (jnp.pi * jnp.where(at_zero, 1.0, x)))
        weight = sinc * _window(x)
        gathered = samples[jnp.clip(base_int + offset, 0, n_samples - 1)]
        return total + weight * gathered, weight_sum + weight

    zeros = jnp.zeros_like(frac)
    total, weight_sum = jax.lax.fori_loop(0, taps, _accumulate, (zeros, zeros))

    # Normalised to unit DC gain, matching the NumPy implementation.
    interpolated = jnp.where(weight_sum != 0.0, total / weight_sum, 0.0)
    return jnp.where(_inside(base_int, frac, n_samples), interpolated, 0.0)


def _split_position(index: Array, fraction: ArrayLike) -> tuple[Array, Array]:
    """Return the sample each position ``index + fraction`` follows and how far it is after it, in ``[0, 1)``.

    A whole sample or carried fraction beyond :data:`_FAR`, or a non-finite fraction, puts the position outside
    any series, as on the host. It is excluded before the sum, which then cannot overflow int32, and gets sample -1.
    """
    import jax.numpy as jnp  # noqa: PLC0415 — optional [jax] dep, kept out of module import

    offset_samples = jnp.broadcast_to(jnp.asarray(fraction, dtype=jnp.float64), index.shape)
    carried = jnp.floor(jnp.where(jnp.isfinite(offset_samples), offset_samples, 0.0))
    far = ~jnp.isfinite(offset_samples) | (index > _FAR) | (index < -_FAR) | (jnp.abs(carried) > _FAR)
    base = jnp.where(far, -1, index.astype(jnp.int32) + jnp.where(far, 0.0, carried).astype(jnp.int32))
    return base, jnp.where(far, 0.0, offset_samples - carried)


def _inside(base: Array, frac: Array, n_samples: int) -> Array:
    """Return where a position lies in ``[0, n_samples - 1]``, the last sample reached only exactly; as on the host."""
    return (base >= 0) & ((base < n_samples - 1) | ((base == n_samples - 1) & (frac == 0.0)))


def _read_oversampled(series: ArrayLike, index: Array, n_samples: int, *, fraction: ArrayLike) -> Array:
    """Read several series oversampled by :data:`OVERSAMPLING_FACTOR` at the same positions.

    The kernel of :func:`~gwmock_signal.projection.resampling.oversampled_read_weights`: 47 taps, their weights
    evaluated once for all the series. It is for a series that holds nothing above half its Nyquist frequency;
    :func:`_interpolate_uniform_sinc` reads any other. Positions and the ends are treated as there.

    Args:
        series: Oversampled series, shape ``(n_series, n_samples)``.
        index: Whole sample positions, an integer array.
        n_samples: Length of each series.
        fraction: Offset added to each position of ``index``, in samples; broadcastable to it.

    Returns:
        Interpolated values, shape ``(n_series, *index.shape)``.
    """
    import jax  # noqa: PLC0415 — optional [jax] dep, kept out of module import
    import jax.numpy as jnp  # noqa: PLC0415

    series = jnp.asarray(series, dtype=jnp.float64)
    base, frac = _split_position(index, fraction)
    coefficients = jnp.asarray(oversampled_read_weights())
    half = (OVERSAMPLED_READ_TAPS - 1) // 2
    t = 2.0 * frac - 1.0

    def _accumulate(tap: Array, total: Array) -> Array:
        b_kp1 = jnp.zeros_like(t)
        b_kp2 = jnp.zeros_like(t)
        for degree in range(coefficients.shape[0] - 1, 0, -1):
            b_kp1, b_kp2 = 2.0 * t * b_kp1 - b_kp2 + coefficients[degree, tap], b_kp1
        weight = t * b_kp1 - b_kp2 + coefficients[0, tap]
        return total + weight * series[:, jnp.clip(base + tap - half, 0, n_samples - 1)]

    total = jax.lax.fori_loop(0, OVERSAMPLED_READ_TAPS, _accumulate, jnp.zeros((series.shape[0], *t.shape)))
    return jnp.where(_inside(base, frac, n_samples), total, 0.0)


def _read_polarizations(  # noqa: PLR0913 -- the series, the positions and the kernel settings
    series: Array, index: Array, n_samples: int, *, fraction: ArrayLike, oversampled: bool, taps: int, beta: float
) -> Array:
    """Read plus and cross, stacked, at the same positions, shape ``(2, *index.shape)``.

    An oversampled series is read with the shorter kernel that is as accurate there, unless the caller chose
    another than the default kernel.
    """
    import jax.numpy as jnp  # noqa: PLC0415 — optional [jax] dep, kept out of module import

    if oversampled and (taps, beta) == (DEFAULT_SINC_TAPS, DEFAULT_KAISER_BETA):
        return _read_oversampled(series, index, n_samples, fraction=fraction)
    return jnp.stack(
        [_interpolate_uniform_sinc(row, index, n_samples, fraction=fraction, taps=taps, beta=beta) for row in series]
    )


def _sidereal_angle(
    offsets: ArrayLike, gmst_start: ArrayLike, gmst_rate: ArrayLike, gmst_kinks: tuple[ArrayLike, ArrayLike] | None
) -> Array:
    """Return GMST at ``offsets`` seconds after the first sample.

    The host's line, bending at each UTC midnight when ``gmst_kinks`` is given
    (:func:`~gwmock_signal.projection.sidereal.gmst_piecewise`): the angle
    :func:`project_polarizations_td_rotating` forms at its samples, here at the half samples.
    """
    import jax.numpy as jnp  # noqa: PLC0415 — optional [jax] dep, kept out of module import

    angle = gmst_start + gmst_rate * offsets
    if gmst_kinks is not None:
        kinks, changes = gmst_kinks
        for k in range(GMST_KINKS):
            angle = angle + changes[k] * jnp.maximum(offsets - kinks[k], 0.0)
    return angle


@dataclass(frozen=True)
class _Midway:
    """Half a sample after each sample of the device projection.

    For the finite arms' residual of a tapered signal (``midway`` of
    :func:`~gwmock_signal.projection.finite_arm.apply_residual`).

    Attributes:
        offsets: Each half sample's time after the first sample, in seconds.
        gmst: The sidereal angle there.
        sky: The source's right ascension and declination of date there.
        index: Where each half sample lies on the oversampled polarizations: an odd index.
    """

    offsets: ArrayLike
    gmst: ArrayLike
    sky: dict
    index: ArrayLike

    def reading(  # noqa: PLR0913 -- one arm's geometry, the series read and the kernel settings
        self,
        arm: ArrayLike,
        point: ArrayLike,
        series: Array,
        read_length: int,
        *,
        polarization_angle: ArrayLike,
        sampling_frequency: float,
        shift_samples: ArrayLike,
        factor: int,
        solar: SolarArguments | None,
        taps: int,
        beta: float,
    ) -> Array:
        """Return the arm's midpoint strain at the half samples, read as the samples are."""
        f_plus, f_cross, _ = _arm_pattern(arm, self.gmst, polarization_angle=polarization_angle, **self.sky)
        site = time_delay_from_geocenter(point, self.gmst, **self.sky)
        shift = -site * sampling_frequency - shift_samples
        if solar is not None:
            shift = shift + solar.delay(self.offsets - site) * sampling_frequency - solar.offset_samples
        plus, cross = _read_polarizations(
            series, self.index, read_length, fraction=factor * shift, oversampled=factor > 1, taps=taps, beta=beta
        )
        return f_plus * plus + f_cross * cross


def project_polarizations_td_rotating(  # noqa: PLR0913
    plus: ArrayLike,
    cross: ArrayLike,
    *,
    response: ArrayLike,
    location: ArrayLike,
    sampling_frequency: float,
    n_samples: int,
    # `ArrayLike`, not `float`, for everything `jax_batch` maps over: under its `jax.vmap` these
    # arrive as traced per-event arrays, so `float` describes only the single-event caller. That
    # includes `gmst_rate`, which is each event's own (`sidereal.gmst_piecewise`).
    right_ascension: ArrayLike,
    declination: ArrayLike,
    right_ascension_rate: ArrayLike,
    declination_rate: ArrayLike,
    polarization_angle: ArrayLike,
    gmst_start: ArrayLike,
    gmst_rate: ArrayLike,
    extra_shift_samples: ArrayLike = 0.0,
    sinc_taps: int = DEFAULT_SINC_TAPS,
    kaiser_beta: float = DEFAULT_KAISER_BETA,
    tapered: bool = False,
    arms: ArrayLike | None = None,
    arm_lengths: tuple[float, float] | None = None,
    solar: SolarArguments | None = None,
    gmst_kinks: tuple[ArrayLike, ArrayLike] | None = None,
) -> Array:
    """Project time-domain polarizations with a time-dependent antenna pattern.

    The on-device counterpart of the ``earth_rotation=True`` branch of
    :func:`gwmock_signal.projection.network.project_polarizations_to_network`, and the
    algorithm is deliberately identical to it, step for step: the geocenter delay and
    the antenna-pattern factors are evaluated **per sample**, the polarizations are
    resampled at the delayed times, and the two are combined as
    ``F+(t) h+(t - tau(t)) + Fx(t) hx(t - tau(t))``.

    This matters for long signals. Earth turns 15 degrees per hour, so over the
    2048 s (10 Hz) to 16384 s (5 Hz) segments a binary-neutron-star inspiral occupies
    in the Einstein Telescope band, the detector sweeps tens of degrees. Evaluating the
    response once at the segment midpoint — all the frequency-domain path can do,
    since a time-varying response is not a frequency-domain multiply — is not a small
    approximation there, it is the wrong answer.

    !!! note "Edge support is zero-padded, not clipped"

        The delay and the sinc kernel both reach outside the input buffer near its ends. The
        polarizations are therefore gathered from a zero-padded copy, so out-of-range taps
        contribute zero. Without that they would clip to the first or last sample and *repeat*
        it, which distorts the edges by an amount that depends on how large the waveform is
        there -- fine for a tapered inspiral, wrong for a waveform with abrupt support, and this
        primitive is waveform-agnostic. The width comes from
        :func:`~gwmock_signal.projection.resampling.edge_padding`, which both projection paths
        call so neither can pad differently from the other. It covers the largest geocenter
        delay *any ground-based detector* can have -- Earth's equatorial radius over c, not this
        detector's own distance, because ``location`` is a traced argument here and making it
        static would cost one compiled kernel per detector -- plus the kernel half-width and the
        sub-sample alignment shift. ``require_terrestrial_location`` enforces that assumption on
        the host, where the geometry is still concrete.

    !!! warning "Accurate to 0.8 x Nyquist, or up to Nyquist when ``tapered``"

        Resampling at the delayed times uses the Kaiser-windowed sinc kernel in
        :mod:`gwmock_signal.projection.resampling`, which is the exact interpolant for a
        band-limited series in the limit of many taps. Its error is nonetheless a steep
        function of how close the signal comes to Nyquist: the shipped kernel reaches ~1e-12
        up to about 0.8 x Nyquist and degrades sharply above that (0.4 of the signal at 0.98).
        With ``tapered``, the polarizations -- a whole signal falling smoothly to zero at both
        ends -- are first interpolated exactly onto a grid twice as fine
        (:func:`_oversample_fourier`), where their whole band lies at or below half the kernel's
        Nyquist frequency, and the kernel reads that grid. That costs device memory: twice the
        padded series per polarization, and the transforms' working arrays while it is built.
        Without it, choose the sample rate well above the signal's highest frequency.
        ``project_polarizations_to_network`` does the same on the host.

    !!! note "Time coordinate"

        The output series is labelled in the same time coordinate as the input, and the
        detector strain at sample ``t`` is ``F(t) h_geo(t - tau(t))``: the antenna pattern
        is evaluated at ``t``, and the polarizations are resampled at ``t - tau(t)``.
        Taking ``t_geo = t - tau(t)`` is the first Newton step of the exact relation
        ``t = t_geo + tau(t_geo)``; the residual is of order ``tau * dtau/dt`` (about
        3e-8 s, i.e. 6e-5 samples at 2048 Hz), so no iteration is performed.

    Args:
        plus: Time-domain plus polarization, shape ``(n_samples,)``.
        cross: Time-domain cross polarization, shape ``(n_samples,)``.
        response: 3x3 detector response tensor.
        location: Earth-fixed detector position in metres (3-vector).
        sampling_frequency: Sample rate in Hz.
        n_samples: Number of samples.
        right_ascension: Source right ascension in radians, in the **mean equator and equinox of
            date** rather than J2000. `project_polarizations_to_network` applies that rotation once
            before dispatching here; a direct caller must do the same, or the sidereal angle and the
            sky position refer to different frames -- worth 3.7% of peak strain when it was missed.
        declination: Source declination in radians.
        polarization_angle: Polarization angle psi in radians.
        gmst_start: Greenwich Mean Sidereal Time in radians at the first sample, computed on
            the host by :func:`~gwmock_signal.projection.sidereal.gmst_piecewise`.
            Supplied rather than computed here so that Astropy remains the only
            implementation of the sidereal model.
        gmst_rate: dGMST/dt in radians per second up to the first ``gmst_kinks`` bend, from the same.
        right_ascension_rate: How fast the precessed right ascension moves, in radians per second,
            from :func:`~gwmock_signal.projection.sidereal.precessed_sky_anchor_and_rate`. Required
            rather than defaulted, because a caller that forgets it gets a position frozen for the
            whole segment -- which steps at every segment boundary and broke continuous-wave phase
            coherence at 1.6e-08 of peak against a 1e-09 tolerance. Anchored at the first sample, the
            same origin as ``gmst_start``.
        declination_rate: The same for declination.
        extra_shift_samples: Additional shift, in samples, applied together with the
            geocenter delay. Used to land the output on a caller's sample lattice; because it
            joins the delay inside one resampling, the alignment costs no extra interpolation
            and inherits the kernel's accuracy rather than a downstream cubic's.
        sinc_taps: Taps in the resampling kernel. More taps cost arithmetic and buy
            accuracy; the default is set by measured convergence. At the default taps and shape a
            ``tapered`` signal is read with a shorter kernel, as accurate (:func:`_read_oversampled`).
        kaiser_beta: Kaiser window shape parameter for the resampling kernel.
        tapered: Whether the polarizations are a whole signal that falls smoothly to zero at
            both ends, so they can be oversampled exactly before the kernel reads them; static.
            Leave it False for a piece cut from a longer signal, whose cut ends the global
            interpolation would ring from across the whole piece.
        arms: The x- and y-arm unit vectors, shape ``(2, 3)``, for the finite-arm response; ``None``
            for the long-wavelength one. The detector is then the x arm's response minus the y arm's,
            each read at its midpoint with the residual of its length applied, as on the host
            (:mod:`~gwmock_signal.projection.finite_arm`).
        arm_lengths: The two arms' lengths in metres; static, since the residual's filters are worked
            out on the host from them.
        solar: The solar-system delay, as :class:`SolarArguments`; ``None`` for none.
        gmst_kinks: ``(offsets, changes)``, each of shape ``(GMST_KINKS,)``: the UTC midnights after the
            first sample, in seconds from it, and the change of GMST rate at each, in rad/s, from
            :func:`~gwmock_signal.projection.sidereal.gmst_piecewise` with ``gmst_start`` and
            ``gmst_rate``. GMST is then the line bending at each midnight, which follows Astropy to
            within 1e-13 rad as measured from 2005 to 2026 (:mod:`~gwmock_signal.projection.sidereal`). ``None`` uses the line alone, which is
            exact to about 6e-14 rad within a UTC day but drifts after a UTC midnight, by 9.3e-11 rad
            744 s after one: Astropy's GMST changes rate there (:mod:`~gwmock_signal.projection.sidereal`).
            The projection functions in this package pass it when the samples cross a UTC midnight.

    Returns:
        The time-domain detector strain, shape ``(n_samples,)``.
    """
    import jax.numpy as jnp  # noqa: PLC0415 — optional [jax] dep, kept out of module import

    dt = 1.0 / sampling_frequency
    sample_offsets = jnp.arange(n_samples, dtype=jnp.float64) * dt

    # GMST from the host's anchor and rate, bending at each UTC midnight (`sidereal.gmst_piecewise`).
    # Formed here from the sample index and a few scalars, not read from a per-sample input, and the
    # bends only when the caller passes them: on some platforms the compiled projection of a sample
    # depends on the compiled length, and the line alone is the form checked not to (see `sidereal`).
    # Deliberately left unwrapped: only its sine and cosine are used, and wrapping would put a
    # discontinuity mid-segment.
    gmst = gmst_start + gmst_rate * sample_offsets
    if gmst_kinks is not None:
        kinks, changes = gmst_kinks
        for k in range(GMST_KINKS):
            gmst = gmst + changes[k] * jnp.maximum(sample_offsets - kinks[k], 0.0)

    # The sky position moves too, because precession is a rotation into the frame *of date* and the
    # date advances across the segment. Linear in absolute time, so two abutting segments agree
    # exactly where they meet; frozen per segment they do not, and the step is what a continuous-wave
    # coherence test sees.
    right_ascension_of_date = right_ascension + right_ascension_rate * sample_offsets
    declination_of_date = declination + declination_rate * sample_offsets

    # Gather from a zero-padded copy so kernel taps reaching past either end read zero rather
    # than clamping to the first or last sample and repeating it. Sized for the largest
    # geocenter delay this detector can have (|location| / c, a sky-independent upper bound),
    # the kernel half-width, and the sub-sample alignment shift.
    pad = edge_padding(sampling_frequency, sinc_taps, kaiser_beta)
    padded_plus = jnp.pad(jnp.asarray(plus, dtype=jnp.float64), (pad, pad))
    padded_cross = jnp.pad(jnp.asarray(cross, dtype=jnp.float64), (pad, pad))
    padded_length = n_samples + 2 * pad
    factor = OVERSAMPLING_FACTOR if tapered else 1
    if tapered:
        padded_plus = _oversample_fourier(padded_plus, padded_length)
        padded_cross = _oversample_fourier(padded_cross, padded_length)
    polarizations = jnp.stack([padded_plus, padded_cross])
    read_length = factor * (padded_length - 1) + 1
    index = factor * (pad + jnp.arange(n_samples, dtype=jnp.int32))
    sky = {"right_ascension": right_ascension_of_date, "declination": declination_of_date}

    # The response terms, as on the host: the detector at its vertex, or each arm at its midpoint.
    location = jnp.asarray(location, dtype=jnp.float64)
    if arms is None:
        terms = [(1.0, location, None, None)]
    else:
        arms = jnp.asarray(arms, dtype=jnp.float64)
        terms = [
            (
                sign,
                location + 0.5 * arm_lengths[k] * arms[k],
                arms[k],
                arm_lengths[k],
            )
            for k, sign in enumerate((1.0, -1.0))
        ]

    # Half a sample after each sample, for the finite arms' residual of a tapered signal
    # (`finite_arm.apply_residual`'s `midway`), read on the oversampled series an odd index.
    midway = None
    if arms is not None and tapered:
        midway_offsets = sample_offsets + 0.5 * dt
        midway = _Midway(
            offsets=midway_offsets,
            gmst=_sidereal_angle(midway_offsets, gmst_start, gmst_rate, gmst_kinks),
            sky={
                "right_ascension": right_ascension + right_ascension_rate * midway_offsets,
                "declination": declination + declination_rate * midway_offsets,
            },
            index=index + factor // 2,
        )

    strain = jnp.zeros(n_samples)
    for sign, point, arm, length in terms:
        # Antenna pattern at the detector-time sample, i.e. the time coordinate the output series is
        # labelled with. Evaluating it at t + tau would mix the detector and geocenter time coordinates.
        if arm is None:
            f_plus, f_cross = antenna_pattern(response, gmst, polarization_angle=polarization_angle, **sky)
        else:
            f_plus, f_cross, alignment = _arm_pattern(arm, gmst, polarization_angle=polarization_angle, **sky)
        site = time_delay_from_geocenter(point, gmst, **sky)
        # Sample position of the signal time on the padded input grid: t - tau(t), plus the solar-system
        # delay at the geocentre then, plus any lattice alignment the caller asked for -- one shift, one
        # resampling. The whole sample and the shift are passed apart, as on the host path, so the shift
        # keeps its own precision at any index; on an oversampled series both scale by the factor, exactly.
        shift = -site * sampling_frequency - extra_shift_samples
        if solar is not None:
            shift = shift + solar.delay(sample_offsets - site) * sampling_frequency - solar.offset_samples
        plus_shifted, cross_shifted = _read_polarizations(
            polarizations,
            index,
            read_length,
            fraction=factor * shift,
            oversampled=tapered,
            taps=sinc_taps,
            beta=kaiser_beta,
        )
        part = f_plus * plus_shifted + f_cross * cross_shifted
        if arm is not None:
            between = (
                None
                if midway is None
                else midway.reading(
                    arm,
                    point,
                    polarizations,
                    read_length,
                    polarization_angle=polarization_angle,
                    sampling_frequency=sampling_frequency,
                    shift_samples=extra_shift_samples,
                    factor=factor,
                    solar=solar,
                    taps=sinc_taps,
                    beta=kaiser_beta,
                )
            )
            part = finite_arm.apply_residual(
                part,
                alignment,
                arm_length_m=length,
                sample_rate=sampling_frequency,
                tapered=tapered,
                taps=sinc_taps,
                beta=kaiser_beta,
                xp=jnp,
                midway=between,
            )
        strain = strain + sign * part
    return strain


@dataclass(frozen=True)
class SolarArguments:
    """The solar-system delay in the form a compiled device kernel takes it.

    Attributes:
        arrays: :meth:`~gwmock_signal.projection.solar_system.DelayModel.arrays`, traced.
        components: ``(roemer, einstein, shapiro)``; static.
        start_offset: The first sample's time less the model's epoch, seconds; traced.
        absorbed: ``(reference time less the epoch, delay, rate)`` for a transient, traced; ``None`` for
            polarizations in SSB time.
        offset_samples: Whole samples by which SSB-time polarizations run ahead of their labels.
    """

    arrays: tuple
    components: tuple[bool, bool, bool]
    start_offset: ArrayLike
    absorbed: ArrayLike | None
    offset_samples: ArrayLike = 0

    def delay(self, sample_offsets: ArrayLike) -> Array:
        """Return the delay to add at geocentre times ``sample_offsets`` after the first sample."""
        import jax.numpy as jnp  # noqa: PLC0415 — optional [jax] dep, kept out of module import

        since = sample_offsets + self.start_offset
        value = solar_system.evaluate_arrays(self.arrays, self.components, since, xp=jnp)
        if self.absorbed is None:
            return value
        reference, delay, rate = self.absorbed[0], self.absorbed[1], self.absorbed[2]
        return value - delay - rate * (since - reference)
