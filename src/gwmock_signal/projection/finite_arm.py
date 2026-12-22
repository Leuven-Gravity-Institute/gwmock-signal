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
"""The finite-arm detector response on the host projection path.

The long-wavelength response treats a detector as a point at its vertex. Each arm in fact measures
the strain averaged along the light's round trip to its end mirror and back (R. Essick, S. Vitale and
M. Evans, Phys. Rev. D 96, 084004 (2017), Eq. (4)). For an arm of length ``L`` the difference is of
order ``f L / c``: 1.7e-4 at 5 Hz and 0.14 at 4096 Hz for 10 km. It matters most where detectors share
arms. In a triangle each arm line is used by two interferometers with opposite signs, so the signal
cancels in the null stream ``E1 + E2 + E3`` only if both read it as the same average; placed at their
vertices, they read it 10 km apart.

The response is split in two, see :func:`~gwmock_signal.projection.kernels.finite_arm_residual`:

* the strain at the arm's **midpoint** rather than at the vertex, a pure time shift. It changes as
  Earth turns, and is applied sample by sample with the same resampling kernel as the vertex delay;
* the **residual** ``R(f L / c, mu)``, the average over the two legs of the trip about that midpoint,
  where ``mu`` is the cosine between the arm and the direction to the source. It is a filter that
  depends on ``mu``, which changes as Earth turns. It is applied as a few fixed filters whose outputs are
  combined sample by sample with weights that depend on ``mu``: the terms of :func:`residual_terms` for a
  whole tapered signal, and otherwise filters at fixed values of ``mu`` (:func:`alignment_nodes`) between
  which the residual is interpolated.

Both are applied to the arm's strain after the antenna pattern, in detector time. Applying the residual
there rather than to the polarizations before the delay treats the slowly changing antenna pattern,
delay and ``mu`` as constant across the residual's length of two light crossings of the arm (67 us for
10 km). The delay changes by at most 1.5e-6 s per second as Earth turns, so the error is at most of that
order times the residual itself. Against the strain averaged by quadrature along each arm's light path,
with Earth turning during the trip, it is 1e-11 of peak at 100 Hz, 4e-10 at 700 Hz and 3e-9 at 1.8 kHz
for the ET triangle, within that bound (``tests/projection/test_finite_arm.py``).

The same Doppler shift carries what lies within that fraction of Nyquist in the polarizations past
Nyquist in the arm's strain. For a whole tapered signal the residual is therefore applied to the arm's
strain sampled twice as finely, read half a sample after each sample as well (``midway`` of
:func:`apply_residual`), where nothing aliases.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from gwmock_data.resampling import resample_uniform_sinc

from gwmock_signal.projection.kernels import finite_arm_residual
from gwmock_signal.projection.resampling import SPEED_OF_LIGHT_M_S

#: Largest error tolerated, at any ``mu`` and any frequency up to Nyquist, in interpolating the residual
#: between :func:`alignment_nodes`. The residual is of order one, so this is relative to the signal.
ALIGNMENT_INTERPOLATION_TOLERANCE = 1e-14

#: Most alignment nodes :func:`alignment_nodes` will use. 14 suffice for 15 km arms at 16384 Hz.
_MAX_ALIGNMENT_NODES = 64

#: Chebyshev points in ``x`` and in ``mu`` from which :func:`residual_terms` expands the residual: a few for the
#: decay of the coefficients, more for each arm light crossing as the residual's phases turn faster, up to a cap.
_RESIDUAL_FIT_POINTS = 48
_RESIDUAL_FIT_POINTS_PER_CROSSING = 13
_MAX_RESIDUAL_FIT_POINTS = 256

#: Largest change to the residual from a trailing coefficient that :func:`residual_terms` drops: rounding noise.
_RESIDUAL_COEFFICIENT_FLOOR = 3e-16

#: Frequencies, as fractions of the largest, at which :func:`alignment_nodes` checks the interpolation.
_CHECKED_FRACTIONS = np.linspace(0.125, 1.0, 8)

#: Values of ``mu`` at which :func:`alignment_nodes` checks the interpolation.
_CHECKED_ALIGNMENTS = np.linspace(-1.0, 1.0, 2001)


def _chebyshev_points(count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``count`` Chebyshev points of the second kind on ``[-1, 1]`` and their barycentric weights."""
    order = np.arange(count)
    weights = (-1.0) ** order
    weights[0] *= 0.5
    weights[-1] *= 0.5
    return np.cos(np.pi * order / (count - 1)), weights


def _interpolation_weights(alignment: Any, nodes: np.ndarray, weights: np.ndarray, *, xp: Any = np) -> Iterator[Any]:
    """Yield, for each node in turn, its barycentric interpolation weight at every ``alignment``.

    The second barycentric form, which is exact at the nodes and stable for Chebyshev points. A sample
    whose ``alignment`` equals a node exactly takes that node's value. One node at a time, so a long
    series holds two arrays of its length here rather than one per node.
    """
    alignment = xp.asarray(alignment, dtype=xp.float64)
    hit = xp.full(alignment.shape, -1)
    total = xp.zeros(alignment.shape)
    for index, node in enumerate(nodes):
        difference = alignment - node
        exact = difference == 0.0
        hit = xp.where(exact, index, hit)
        total = total + weights[index] / xp.where(exact, 1.0, difference)
    for index, node in enumerate(nodes):
        difference = alignment - node
        term = weights[index] / xp.where(difference == 0.0, 1.0, difference) / total
        yield xp.where(hit >= 0, (hit == index).astype(xp.float64), term)


@functools.lru_cache(maxsize=64)
def alignment_nodes(max_arm_light_crossings: float) -> np.ndarray:
    """Return the values of ``mu`` at which the residual is filtered, for frequencies up to a bound.

    The fewest Chebyshev points of the second kind on ``[-1, 1]`` from which barycentric interpolation
    reproduces :func:`~gwmock_signal.projection.kernels.finite_arm_residual` within
    :data:`ALIGNMENT_INTERPOLATION_TOLERANCE` at every ``mu`` checked, for ``x = f L / c`` up to
    ``max_arm_light_crossings``: 11 for 10 km arms at 8192 Hz, 12 for 15 km.

    Raises:
        ValueError: If no number up to the cap reaches the tolerance, which would take arms of
            hundreds of kilometres at these sample rates.
    """
    crossings = float(max_arm_light_crossings) * _CHECKED_FRACTIONS
    exact = finite_arm_residual(crossings[:, None], _CHECKED_ALIGNMENTS[None, :], xp=np)
    for count in range(2, _MAX_ALIGNMENT_NODES + 1):
        nodes, weights = _chebyshev_points(count)
        values = finite_arm_residual(crossings[:, None], nodes[None, :], xp=np)
        basis = np.stack(list(_interpolation_weights(_CHECKED_ALIGNMENTS, nodes, weights)))
        if np.max(np.abs(values @ basis - exact)) < ALIGNMENT_INTERPOLATION_TOLERANCE:
            return nodes
    raise ValueError(
        f"The finite-arm residual at {max_arm_light_crossings:.3g} arm light crossings per period cannot be "
        f"interpolated in the arm's alignment within {ALIGNMENT_INTERPOLATION_TOLERANCE:g} with "
        f"{_MAX_ALIGNMENT_NODES} nodes. That is far beyond any ground-based arm at a usual sample rate."
    )


def _parity_series(coefficients: Any, t: Any, *, odd: bool) -> Any:
    """Return the Chebyshev series at ``t`` whose ``coefficients`` are those of the even or the odd degrees.

    By Clenshaw's recurrence in ``u = 2 t^2 - 1``, half as long as in ``t``: ``T_2j(t)`` is ``T_j(u)``, and
    ``T_(2j+1)(t)`` is ``t`` times a polynomial in ``u`` with the same recurrence, starting from ``1`` and ``2u - 1``.
    """
    u = 2.0 * t * t - 1.0
    later, latest = 0.0, 0.0
    for degree in range(coefficients.shape[0] - 1, 0, -1):
        later, latest = 2.0 * u * later - latest + coefficients[degree], later
    return t * ((2.0 * u - 1.0) * later - latest + coefficients[0]) if odd else u * later - latest + coefficients[0]


@dataclass(frozen=True)
class ResidualTerms:
    """The terms of :func:`residual_terms` of one parity, each the product of a filter and a weight.

    Attributes:
        odd: Whether the terms are odd in both ``x`` and ``mu`` and imaginary, rather than even and real.
        limit: Largest ``|x|`` the terms hold for.
        crossings: Coefficients of the filters, shape ``(degrees, terms)``: series in ``x / limit`` of this parity.
        alignment: Coefficients of the weights, shape ``(degrees, terms)``: series in ``mu`` of this parity.
    """

    odd: bool
    limit: float
    crossings: np.ndarray
    alignment: np.ndarray

    def __len__(self) -> int:
        """Return the number of terms."""
        return self.crossings.shape[1]

    def response(self, term: Any, x: Any, *, xp: Any = np) -> Any:
        """Return a term's filter at ``x = f L / c``, to be multiplied by ``i`` if the terms are odd."""
        return _parity_series(xp.asarray(self.crossings)[:, term], x / self.limit, odd=self.odd)

    def weight(self, term: Any, mu: Any, *, xp: Any = np) -> Any:
        """Return a term's weight at the alignment ``mu``."""
        return _parity_series(xp.asarray(self.alignment)[:, term], mu, odd=self.odd)


@functools.lru_cache(maxsize=64)
def residual_terms(max_arm_light_crossings: float) -> tuple[ResidualTerms, ResidualTerms]:
    """Return the residual less one, ``R(x, mu) - 1``, as a short sum of filters times weights.

    The real part of :func:`~gwmock_signal.projection.kernels.finite_arm_residual` is even in ``x`` and in
    ``mu`` and its imaginary part odd in both. The residual is expanded in Chebyshev polynomials of ``x`` and
    ``mu``, and the singular value decomposition of each part's coefficients gives the fewest products of a
    function of ``x`` and a function of ``mu`` that reproduce it. They are kept until the sum is within
    :data:`ALIGNMENT_INTERPOLATION_TOLERANCE` of the residual wherever it is checked, for ``|x|`` up to
    ``max_arm_light_crossings`` (that many times the tolerance where it is above one, as the rounding of the
    residual's phases grows with it): 10 terms for 10 km arms and 12 for 15 km, for ``x`` up to that at 8192 Hz.
    Each filter is a real polynomial of low degree, where the residual at one of :func:`alignment_nodes` takes
    two complex exponentials and two sines.

    Returns:
        The even terms and the odd ones.

    Raises:
        ValueError: If the expansion does not reach the tolerance, which would take arms of hundreds of
            kilometres at the usual sample rates.
    """
    limit = float(max_arm_light_crossings)
    tolerance = ALIGNMENT_INTERPOLATION_TOLERANCE * max(1.0, limit)
    wanted_points = _RESIDUAL_FIT_POINTS + math.ceil(_RESIDUAL_FIT_POINTS_PER_CROSSING * limit)
    count = min(wanted_points, _MAX_RESIDUAL_FIT_POINTS)
    # cos(pi j (2k + 1) / 2n), the angle reduced to one turn in integers: its rounding would limit the fit.
    turns = np.outer(np.arange(count), 2 * np.arange(count) + 1) % (4 * count)
    polynomials = np.cos(np.pi * turns / (2 * count))
    points = polynomials[1]
    to_coefficients = 2.0 / count * polynomials
    to_coefficients[0] *= 0.5
    fitted = finite_arm_residual(limit * points[:, None], points[None, :], xp=np) - 1.0
    checked = limit * np.linspace(0.0, 1.0, 101)[:, None]
    exact = finite_arm_residual(checked, _CHECKED_ALIGNMENTS[None, :], xp=np) - 1.0
    parts: list[ResidualTerms] = []
    for odd, values, wanted in ((False, fitted.real, exact.real), (True, fitted.imag, exact.imag)):
        coefficients = (to_coefficients @ values @ to_coefficients.T)[int(odd) :: 2, int(odd) :: 2]
        left, singular, right = np.linalg.svd(coefficients)
        for count_kept in range(1, singular.size + 1):
            filters = _trimmed(left[:, :count_kept] * singular[:count_kept], 1.0)
            weights = _trimmed(right[:count_kept].T, singular[:count_kept])
            part = ResidualTerms(odd, limit, filters, weights)
            total = sum(part.response(k, checked) * part.weight(k, _CHECKED_ALIGNMENTS) for k in range(count_kept))
            if np.max(np.abs(total - wanted)) < tolerance:
                parts.append(part)
                break
        else:
            raise ValueError(
                f"The finite-arm residual at {limit:.3g} arm light crossings per period cannot be expanded within "
                f"{tolerance:g}. That is far beyond any ground-based arm at a usual sample rate."
            )
    return parts[0], parts[1]


def _trimmed(coefficients: np.ndarray, scale: Any) -> np.ndarray:
    """Return ``(degrees, terms)`` coefficients without what is, times ``scale``, rounding noise, read-only."""
    kept = np.where(np.abs(coefficients) * scale > _RESIDUAL_COEFFICIENT_FLOOR, coefficients, 0.0)
    degrees = np.flatnonzero(np.any(kept != 0.0, axis=1))
    kept = kept[: degrees[-1] + 1 if degrees.size else 1].copy()
    kept.setflags(write=False)
    return kept


def _repeat(count: int, body: Callable[[Any, Any], Any], value: Any, *, xp: Any) -> Any:
    """Return ``value`` after ``value = body(k, value)`` for each ``k`` below ``count``.

    A compiled loop on the device. Unrolled there, every pass would be compiled with its own copy of what the
    body reads from outside it: the sines of the arm's alignment were evaluated again for each term.
    """
    if xp is np:
        for k in range(count):
            value = body(k, value)
        return value
    import jax  # noqa: PLC0415 — optional [jax] dep, kept out of module import

    return jax.lax.fori_loop(0, count, body, value)


def _fast_length(minimum: int) -> int:
    """Return the smallest integer at least ``minimum`` with no prime factor above 5, a fast FFT length."""
    best = 1 << max(0, (minimum - 1).bit_length())
    power5 = 1
    while power5 < best:
        power35 = power5
        while power35 < best:
            candidate = power35
            while candidate < minimum:
                candidate *= 2
            best = min(best, candidate)
            power35 *= 3
        power5 *= 5
    return best


def _leg_nodes(alignment: float, crossing_samples: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the delays, in samples, and the weights averaging the strain over the two legs of the trip.

    Gauss-Legendre points on each leg: the outward leg over delays ``[-mu, 2 + mu] T / 2`` and the
    return leg over ``[-2 + mu, -mu] T / 2``, with ``T`` the one-way crossing time, each carrying half the
    weight. For a band-limited signal the error falls like ``(pi W)^(2n) / (2n)!^2`` for a leg ``W``
    samples long and ``n`` points; ``8 + ceil(4 W)`` points keep it below 1e-12 up to Nyquist.
    """
    half = 0.5 * crossing_samples
    legs = (
        (-alignment * half, crossing_samples + alignment * half),
        (-crossing_samples + alignment * half, -alignment * half),
    )
    points, weights = np.polynomial.legendre.leggauss(8 + math.ceil(4.0 * crossing_samples))
    delays = [0.5 * (start + end) + 0.5 * (end - start) * points for start, end in legs]
    return np.concatenate(delays), np.concatenate([0.25 * weights, 0.25 * weights])


@functools.lru_cache(maxsize=256)
def residual_kernel(alignment: float, crossing_samples: float, *, taps: int, beta: float) -> np.ndarray:
    """Return the residual as a finite filter, for a series that is a piece of a longer signal.

    The average over the two legs of the trip of the resampling kernel's own interpolant, minus the
    sample itself: what interpolating the series at each Gauss-Legendre point of :func:`_leg_nodes` and
    averaging gives, less the series. It is as accurate as that kernel -- to 0.8 of Nyquist -- and as
    local, so the ends of a piece cut from a longer signal disturb only the kernel's half-width at
    each end rather than ringing across it, which the exact frequency-domain residual would do.

    Cached, and read-only: every arm of a given length at a given rate shares it.

    Returns:
        Taps centred on lag zero, an odd number of them.
    """
    delays, weights = _leg_nodes(alignment, crossing_samples)
    half_width = (taps - 1) // 2
    reach = half_width + math.ceil(crossing_samples) + 1
    # The impulse sits a further half-width from each end, so every tap of every position read lies
    # inside the array whatever the kernel does at an array's ends.
    centre = reach + half_width
    impulse = np.zeros(2 * centre + 1)
    impulse[centre] = 1.0
    lags = np.arange(-reach, reach + 1, dtype=np.int64)
    # Every Gauss-Legendre point at every lag in one call: row k is the kernel read at delay k.
    interpolated = resample_uniform_sinc(
        impulse,
        np.broadcast_to(centre + lags, (len(delays), len(lags))).ravel(),
        fraction=np.repeat(-delays, len(lags)),
        taps=taps,
        beta=beta,
    ).reshape(len(delays), len(lags))
    kernel = weights @ interpolated - impulse[centre - reach : centre + reach + 1]
    kernel.setflags(write=False)
    return kernel


def apply_residual(  # noqa: PLR0913 -- the series, its geometry and the kernel settings
    arm_strain: Any,
    alignment: Any,
    *,
    arm_length_m: float,
    sample_rate: float,
    tapered: bool,
    taps: int,
    beta: float,
    xp: Any = np,
    midway: Any | None = None,
) -> Any:
    """Return one arm's strain with the residual of its finite length applied, sample by sample.

    The arm's strain is taken in detector time, and as Earth turns the delay to the arm changes by up
    to 1.5e-6 s per second, which shifts every frequency in it by up to that fraction: what lies within
    that fraction of Nyquist in the polarizations can lie just past Nyquist in the arm's strain. Sampled
    at the polarizations' rate it aliases there, and a filter applied at that rate gives it the response
    of the frequency it aliases to -- ``conj R`` instead of ``R`` at Nyquist, 13% of it for 15 km arms at
    8192 Hz. ``midway`` avoids that: with the strain also half a sample after each sample, the residual
    is applied as to the series sampled twice as finely, where nothing reaches its Nyquist frequency, and
    read back at the original samples (:func:`_apply_residual_midway`).

    Args:
        arm_strain: The arm's long-wavelength strain, taken at its midpoint, in detector time.
        alignment: ``mu`` at each sample, the cosine between the arm and the direction to the source.
        arm_length_m: The arm's length in metres.
        sample_rate: Samples per second.
        tapered: Whether ``arm_strain`` is a whole signal that falls to zero at both ends. If so the
            residual is applied exactly, in the frequency domain, up to Nyquist; otherwise as the
            finite filter of :func:`residual_kernel`, accurate to 0.8 of Nyquist.
        taps: Taps of the resampling kernel, which sizes the finite filter.
        beta: Kaiser window shape parameter of that kernel.
        xp: Array namespace, :mod:`numpy` or :mod:`jax.numpy`. The nodes and the finite filters are
            worked out on the host either way; only the filtering runs in ``xp``.
        midway: The same strain half a sample after each sample, of the same length; ``tapered`` only.
            ``None`` applies the residual at ``sample_rate``, which aliases what Earth's rotation carries
            past Nyquist.

    Returns:
        The arm's strain, of the same length.

    Raises:
        ValueError: If ``midway`` is given for a strain that is not ``tapered``.
    """
    if midway is None:
        return _apply_residual(
            arm_strain, alignment, arm_length_m, sample_rate, tapered=tapered, taps=taps, beta=beta, xp=xp
        )
    if not tapered:
        raise ValueError("midway samples are used only for a tapered strain, whose residual is applied exactly")
    return _apply_residual_midway(arm_strain, midway, alignment, arm_length_m, sample_rate, xp=xp)


def _apply_residual_midway(  # noqa: PLR0913 -- the two series and their geometry
    arm_strain: Any, midway: Any, alignment: Any, arm_length_m: float, sample_rate: float, *, xp: Any
) -> Any:
    """:func:`apply_residual` of a tapered strain read at the samples and half a sample after each.

    The exact residual applied to the two series interleaved, at twice the rate, and read back at the
    samples, without forming the interleaved series: with ``E`` and ``O`` the spectra of the samples and
    of the half samples, the interleaved series' spectrum is ``E(f) + p O(f)`` at ``f`` and ``E(f) - p O(f)``
    at ``f - fs``, ``p = exp(-i pi f / fs)``, and reading every other sample averages the two. The residual
    filtered at ``f`` and at ``f - fs`` gives, on the samples' own frequencies,

    ``((H(f) + H(f - fs)) E + p (H(f) - H(f - fs)) O) / 2``,

    which is ``H E`` when the half samples hold nothing past Nyquist (``p O = E``), and otherwise gives
    what lies past it the response of its own frequency. The transforms are those of the samples alone;
    the terms of :func:`residual_terms` hold over twice the band, which ``f - fs`` reaches.
    """
    count = arm_strain.shape[0]
    crossing = arm_length_m / SPEED_OF_LIGHT_M_S
    length = _fast_length(2 * count)
    samples = xp.fft.rfft(arm_strain, n=length)
    halves = xp.fft.rfft(midway, n=length)
    frequency = xp.arange(length // 2 + 1, dtype=xp.float64) * (sample_rate / length)
    halves = halves * xp.exp(-1j * math.pi * frequency / sample_rate)
    strain = arm_strain
    for terms in residual_terms(crossing * sample_rate):

        def add_term(term: Any, strain: Any, terms: ResidualTerms = terms) -> Any:
            here = terms.response(term, frequency * crossing, xp=xp)
            aliased = terms.response(term, (frequency - sample_rate) * crossing, xp=xp)
            spectrum = (0.5j if terms.odd else 0.5) * ((here + aliased) * samples + (here - aliased) * halves)
            return strain + terms.weight(term, alignment, xp=xp) * xp.fft.irfft(spectrum, n=length)[:count]

        strain = _repeat(len(terms), add_term, strain, xp=xp)
    return strain


def _apply_residual(  # noqa: PLR0913 -- the series, its geometry and the kernel settings
    arm_strain: Any,
    alignment: Any,
    arm_length_m: float,
    sample_rate: float,
    *,
    tapered: bool,
    taps: int,
    beta: float,
    xp: Any,
) -> Any:
    """:func:`apply_residual` at ``sample_rate``, without half samples."""
    count = arm_strain.shape[0]
    crossing_samples = arm_length_m / SPEED_OF_LIGHT_M_S * sample_rate
    nodes = alignment_nodes(0.5 * crossing_samples)
    interpolation = _interpolation_weights(alignment, nodes, _chebyshev_points(len(nodes))[1], xp=xp)
    kernels = (
        []
        if tapered
        else [residual_kernel(float(node), float(crossing_samples), taps=taps, beta=beta) for node in nodes]
    )
    reach = 0 if tapered else (len(kernels[0]) - 1) // 2
    # Twice the series, so the product of spectra is a linear convolution: what the residual spreads past
    # one end does not wrap round to the other.
    length = _fast_length(2 * count + 2 * reach)
    spectrum = xp.fft.rfft(arm_strain, n=length)
    # x = f L / c on the transform's frequencies, formed in `xp` rather than on the host: on the device a
    # host array would be captured as a constant of the compiled kernel, one per node and per arm.
    crossings = (
        xp.arange(length // 2 + 1, dtype=xp.float64) * (sample_rate / length * arm_length_m / SPEED_OF_LIGHT_M_S)
        if tapered
        else None
    )

    strain = arm_strain
    for index, (node, weight) in enumerate(zip(nodes, interpolation, strict=True)):
        if tapered:
            response = finite_arm_residual(crossings, float(node), xp=xp) - 1.0
            filtered = xp.fft.irfft(spectrum * response, n=length)[:count]
        else:
            response = xp.asarray(np.fft.rfft(kernels[index], n=length))
            filtered = xp.fft.irfft(spectrum * response, n=length)[reach : reach + count]
        strain = strain + weight * filtered
    return strain
