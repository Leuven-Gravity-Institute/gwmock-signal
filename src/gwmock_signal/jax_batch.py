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
"""Batched, on-device CBC simulation for catalogue-scale generation.

Generates a whole catalogue of compact-binary signals on device: ripple
frequency-domain waveforms under ``jax.vmap`` (one shared, worst-case grid), then
the JAX antenna pattern + geocenter delay + inverse FFT per event and detector.
The result is raw strain arrays plus timing metadata; injecting those signals into
fixed-duration data-segment files (including signals spanning several segments) is
a separate assembly step.

Requires the optional ``[jax]`` extra (via :class:`RippleBackend`). JAX is imported
lazily so the package still imports without it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from gwmock_signal.injection.core import _inject
from gwmock_signal.multichannel.stack import DetectorStrainStack
from gwmock_signal.projection import solar_system
from gwmock_signal.projection.effects import ProjectionEffects
from gwmock_signal.projection.geometry import (
    DetectorKey,
    DetectorSpec,
    reconstructed_geometry,
    resolve_detectors,
)
from gwmock_signal.projection.jax_projection import (
    SolarArguments,
    antenna_pattern,
    project_polarizations_fd,
    project_polarizations_td_rotating,
    time_delay_from_geocenter,
)
from gwmock_signal.projection.network import _arm_lengths, _resolve_effects, _response_terms
from gwmock_signal.projection.resampling import (
    SPEED_OF_LIGHT_M_S,
    edge_padding,
    require_shift_within_padding,
    require_terrestrial_location,
)
from gwmock_signal.projection.sidereal import (
    GMST_KINKS,
    gmst_piecewise,
    gmst_rad_astropy,
    precessed_sky_anchor_and_rate,
)
from gwmock_signal.projection.solar_system import SolarSystemEphemeris
from gwmock_signal.sampling_grid import SamplingGrid
from gwmock_signal.timeseries import TimeSeries, as_timeseries
from gwmock_signal.waveform.backends.ripple import FrequencyDomainPolarizations, RippleBackend

if TYPE_CHECKING:
    import gwpy.timeseries
    from jax import Array


@dataclass(frozen=True)
class BatchedDetectorStrain:
    """Catalogue-scale detector strain as raw arrays plus timing metadata.

    ``strain`` has shape ``(n_events, n_detectors, n_samples)`` and is a JAX array
    (on device). Each event/detector row is a time series with sample spacing
    ``1 / sampling_frequency``; coalescence sits ``-epoch`` seconds from the start of the
    buffer, near its end. The row is the waveform segment zero-padded by
    :func:`~gwmock_signal.projection.resampling.edge_padding` samples at each end before
    projection, as :func:`~gwmock_signal.projection.network.project_polarizations_to_network`
    pads, so ``n_samples`` here is the waveform's length plus twice that padding and ``epoch``
    (and ``start_index``) describe the padded row.

    Where the buffer *begins* depends on whether it was aligned to an output lattice:

    - **Aligned** (``grid`` and ``start_index`` set): the first sample is at
      ``grid.time_of(start_index)``, exactly on the lattice, so superposing the signal onto a
      segment of that grid is an integer-offset add.
    - **Unaligned** (both ``None``): the first sample is at ``epoch + coa_time[event]``, an
      arbitrary time, and a consumer must resample to place it -- which is accurate only for
      heavily oversampled strain.

    The signals are not yet placed on a shared timeline or segmented into files; that assembly
    step is handled separately.
    """

    strain: Array
    detector_names: tuple[str, ...]
    coa_time: np.ndarray
    epoch: float
    sampling_frequency: float
    #: Lattice index of each event's first sample, when the batch was generated against an
    #: output grid. Set means every event starts exactly on that grid, so superposing it is an
    #: integer-offset add; ``None`` means the starts are arbitrary and the consumer has to
    #: resample, which is accurate only for heavily oversampled signals.
    start_index: np.ndarray | None = None
    #: The grid the indices refer to, or ``None`` when unaligned.
    grid: SamplingGrid | None = None


#: Peak device buffers, in units of one ``n_events x n_samples`` float64 array, needed by
#: batched waveform generation itself — the part that does not scale with the number of
#: detectors. Calibrated from a single measurement: an IMRPhenomXPHM batch of 16384 events
#: at 8192 samples on 3 detectors asked XLA for 85.4 GiB, which is 85.4 such units, and
#: :data:`_PROJECTION_BUFFERS_PER_DETECTOR` accounts for the rest.
#:
#: This is one data point, not a calibration curve. It is used only to size chunks and to
#: turn an opaque out-of-memory abort into an actionable error, so it is deliberately on
#: the pessimistic side: over-estimating costs a smaller chunk, under-estimating costs a
#: crashed production run.
_GENERATION_BUFFERS = 73.4

#: Additional peak buffers per detector, same units: the projected strain plus the inverse
#: FFT and stacking temporaries that accompany it.
_PROJECTION_BUFFERS_PER_DETECTOR = 4.0

#: Multiplier applied when ``earth_rotation=True``. The rotating path inverse-FFTs the
#: polarizations, holds the sidereal angle it forms per sample, delay and antenna-pattern arrays, and
#: gathers through a windowed-sinc kernel, so it needs more live arrays per detector than
#: the frequency-domain path. Not separately measured -- flagged in the docstring.
_ROTATION_BUFFER_MULTIPLIER = 1.6

#: Fraction of device memory a batch may be sized to occupy. The rest is headroom for
#: allocator fragmentation and anything else resident.
_DEFAULT_MEMORY_FRACTION = 0.6


#: How close ``segment_duration * sampling_frequency`` must be to a whole number for the
#: segments to share one lattice. A segment boundary landing mid-sample cannot be honoured by
#: any integer-offset scheme.
_WHOLE_SAMPLE_TOLERANCE = 1e-6

#: Distinct projection-kernel configurations kept compiled. Each holds one XLA executable.
_KERNEL_CACHE_SIZE = 32


def _resolve_detector_specs(
    detector_names: Sequence[DetectorSpec],
) -> tuple[tuple[str, ...], tuple[DetectorKey, ...]]:
    """Split detector specifications into output channel names and lookup keys.

    Thin wrapper over :func:`~gwmock_signal.projection.geometry.resolve_detectors` that returns
    tuples, because the keys are used as ``lru_cache`` arguments for the compiled kernels and the
    names go into a frozen dataclass -- both need to be hashable.

    Args:
        detector_names: Built-in LAL interferometer codes and/or ``CustomDetector`` instances.

    Returns:
        ``(output_names, lookup_keys)``, parallel and in the order given.

    Raises:
        ValueError: If no detectors are given, or a name is duplicated -- either would silently
            produce a strain array whose detector axis does not correspond to the requested
            channels.
    """
    resolved = resolve_detectors(detector_names)
    if not resolved:
        raise ValueError("At least one detector is required.")
    output_names = tuple(name for name, _ in resolved)
    if len(set(output_names)) != len(output_names):
        duplicated = sorted({name for name in output_names if output_names.count(name) > 1})
        raise ValueError(
            f"Detector names must be unique; got duplicates {duplicated}. Two CustomDetector "
            f"instances may share a geometry but not a name, since the name keys the output."
        )
    return output_names, tuple(key for _, key in resolved)


@lru_cache(maxsize=_KERNEL_CACHE_SIZE)
def _static_projection_kernel(
    n_samples: int, sampling_frequency: float, arm_length: float | None = None
) -> Callable[..., Array]:
    """Return a cached jitted kernel for the midpoint-only (``earth_rotation=False``) path.

    Takes the spectra of the *padded* time-domain polarizations (see :func:`_time_domain_kernel`),
    so the phase shift that applies the geocentre delay moves the signal into the zero padding
    rather than wrapping it round to the other end of the buffer, as the host projection does. The
    frequency grid is an argument, computed once per call rather than once per event.

    Args:
        n_samples: Samples in the padded buffer the kernel returns.
        sampling_frequency: Sample rate in Hz.

        arm_length: For one arm of the finite-arm response, its length in metres; the callable then
            also takes each event's ``alignment``, the cosine between the arm and the source.

    Returns:
        A callable over ``(frequencies, plus, cross, f_plus, f_cross, time_delay, alignment)``,
        batched over events and unmapped over the shared frequency grid.
    """
    import jax  # noqa: PLC0415 — optional [jax] dep, kept out of module import

    def _project_event(  # noqa: PLR0913, PLR0917 - one vmapped argument per projection input
        frequencies: Array,
        plus: Array,
        cross: Array,
        f_plus: Array,
        f_cross: Array,
        time_delay: Array,
        alignment: Array,
    ) -> Array:
        return project_polarizations_fd(
            frequencies,
            plus,
            cross,
            f_plus=f_plus,
            f_cross=f_cross,
            time_delay=time_delay,
            n_samples=n_samples,
            sampling_frequency=sampling_frequency,
            arm_length=arm_length,
            alignment=alignment,
        )

    return jax.jit(jax.vmap(_project_event, in_axes=(None, 0, 0, 0, 0, 0, 0)))


@lru_cache(maxsize=_KERNEL_CACHE_SIZE)
def _time_domain_kernel(
    n_samples: int, sampling_frequency: float, merger_index: int, padding: int
) -> Callable[[Array], Array]:
    """Return a cached jitted inverse FFT that places coalescence in the segment and pads it.

    The buffer is zero-padded by ``padding`` samples at each end, as
    :func:`~gwmock_signal.projection.network.project_polarizations_to_network` pads the
    polarizations, so the geocentre-to-detector delay applied afterwards has somewhere to move the
    signal to. Shared by both branches, which then differ only in how the detector response is
    applied.

    Args:
        n_samples: Samples per event segment, before padding.
        sampling_frequency: Sample rate in Hz.
        merger_index: Sample index coalescence is rolled to, before padding.
        padding: Zero samples added at each end.

    Returns:
        A callable mapping a batch of spectra to time-domain buffers of
        ``n_samples + 2 * padding`` samples.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    def _to_time_domain(spectrum: Array) -> Array:
        placed = jnp.roll(jnp.fft.irfft(spectrum, n=n_samples) * sampling_frequency, merger_index)
        return jnp.pad(placed, (padding, padding))

    return jax.jit(jax.vmap(_to_time_domain))


@lru_cache(maxsize=_KERNEL_CACHE_SIZE)
def _rotating_projection_kernel(
    n_samples: int,
    sampling_frequency: float,
    arm_lengths: tuple[float, float] | None = None,
    solar_components: tuple[bool, bool, bool] | None = None,
    sidereal_bends: bool = False,
) -> Callable[..., Array]:
    """Return a cached jitted kernel for the rotating (``earth_rotation=True``) path.

    Detector geometry is an unmapped *argument*, not a closed-over value, so one compiled kernel
    serves the whole network. The sidereal rate and its bends are mapped arguments, one per event,
    because each is a chord between Astropy values at that event's own epoch; closed over, they would
    make every distinct epoch a new cache key -- reintroducing exactly the per-call recompilation
    this cache removes.

    Args:
        n_samples: Samples in the padded buffer the kernel projects and returns.
        sampling_frequency: Sample rate in Hz.

        arm_lengths: The two arm lengths for the finite-arm response, ``None`` for the long-wavelength
            one; static, since the residual's filters are worked out on the host from them.
        solar_components: ``(roemer, einstein, shapiro)`` for the solar-system delay, ``None`` for none.
        sidereal_bends: Whether sidereal time bends at a UTC midnight inside the buffer, for some event;
            without, the kernel evaluates the line alone and ignores the bend arguments.

    Returns:
        A callable over ``(plus, cross, ra, dec, ra_rate, dec_rate, psi, gmst_start, gmst_kinks,
        gmst_changes, extra_shift, solar_arrays, solar_start_offset, solar_absorbed, gmst_rate, response,
        location, arms)``, batched over events except the geometry; ``gmst_start``, ``gmst_rate``,
        ``gmst_kinks`` and ``gmst_changes`` are each event's
        :func:`~gwmock_signal.projection.sidereal.gmst_piecewise`, and the solar arguments are each event's
        :meth:`~gwmock_signal.projection.solar_system.DelayModel.arrays`, first sample's time since the
        model's epoch, and absorbed ``(reference, delay, rate)``.
    """
    import jax  # noqa: PLC0415

    def _one(  # noqa: PLR0913, PLR0917 - vmapped per-event arrays plus unmapped geometry
        plus: Array,
        cross: Array,
        ra: Array,
        dec: Array,
        ra_rate: Array,
        dec_rate: Array,
        psi: Array,
        gmst_start: Array,
        gmst_kinks: Array,
        gmst_changes: Array,
        extra_shift: Array,
        solar_arrays: tuple,
        solar_start_offset: Array,
        solar_absorbed: Array,
        gmst_rate: Array,
        response: Array,
        location: Array,
        arms: Array,
    ) -> Array:
        solar = (
            None
            if solar_components is None
            else SolarArguments(solar_arrays, solar_components, solar_start_offset, solar_absorbed)
        )
        return project_polarizations_td_rotating(
            plus,
            cross,
            response=response,
            location=location,
            sampling_frequency=sampling_frequency,
            n_samples=n_samples,
            right_ascension=ra,
            declination=dec,
            right_ascension_rate=ra_rate,
            declination_rate=dec_rate,
            polarization_angle=psi,
            gmst_start=gmst_start,
            gmst_rate=gmst_rate,
            gmst_kinks=(gmst_kinks, gmst_changes) if sidereal_bends else None,
            extra_shift_samples=extra_shift,
            arms=None if arm_lengths is None else arms,
            arm_lengths=arm_lengths,
            solar=solar,
        )

    # The sky-position rates are mapped, not unmapped: where they are non-zero they are per-event,
    # because each event's segment sits at its own epoch and the precession polynomials' derivatives
    # differ between epochs. Sharing one rate across a batch would be a second, silent approximation.
    return jax.jit(jax.vmap(_one, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None, None)))


def estimate_batch_memory_bytes(
    n_events: int,
    n_detectors: int,
    n_samples: int,
    *,
    earth_rotation: bool = True,
) -> int:
    """Estimate peak device memory for one :func:`simulate_cbc_batch` call.

    A vmapped batch holds far more than the strain it returns: the measured peak for an
    IMRPhenomXPHM batch was about 28x its own output. The estimate is therefore
    ``n_events * n_samples * 8 * (generation + per_detector * n_detectors)``, with the
    coefficients above.

    !!! warning "One calibration point"

        The coefficients come from a single A100 measurement with IMRPhenomXPHM, and the
        split between detector-independent and per-detector buffers is assumed rather than
        measured. Treat this as an order-of-magnitude guard that produces a useful error
        message, not as an accurate predictor. Approximants with smaller graphs than
        IMRPhenomXPHM will be over-estimated, which only costs a smaller chunk.

    Args:
        n_events: Events in the batch.
        n_detectors: Detectors projected onto.
        n_samples: Samples per event segment.
        earth_rotation: Whether the rotating projection is used, which needs more
            simultaneous buffers per detector.

    Returns:
        Estimated peak bytes.
    """
    if min(n_events, n_detectors, n_samples) < 1:
        raise ValueError("n_events, n_detectors and n_samples must all be >= 1")
    per_detector = _PROJECTION_BUFFERS_PER_DETECTOR * (_ROTATION_BUFFER_MULTIPLIER if earth_rotation else 1.0)
    buffers = _GENERATION_BUFFERS + per_detector * n_detectors
    return int(n_events * n_samples * 8 * buffers)


def available_device_memory_bytes() -> int | None:
    """Return the memory limit of the default JAX device, or ``None`` if unknown.

    CPU devices do not report a limit, and neither do some older backends, so callers must
    treat ``None`` as "cannot check" rather than as "no limit".
    """
    try:
        import jax  # noqa: PLC0415 — optional [jax] dep, kept out of module import
    except ImportError:
        return None
    devices = jax.devices()
    if not devices:
        return None
    stats = getattr(devices[0], "memory_stats", lambda: None)()
    if not stats:
        return None
    limit = stats.get("bytes_limit")
    return int(limit) if limit else None


def recommend_chunk_size(
    n_detectors: int,
    n_samples: int,
    *,
    earth_rotation: bool = True,
    memory_fraction: float = _DEFAULT_MEMORY_FRACTION,
    available_bytes: int | None = None,
) -> int | None:
    """Return the largest event count expected to fit, or ``None`` if unknown.

    Args:
        n_detectors: Detectors projected onto.
        n_samples: Samples per event segment.
        earth_rotation: Whether the rotating projection is used.
        memory_fraction: Fraction of device memory the batch may occupy; must be in ``(0, 1]``.
        available_bytes: Device memory limit; queried from JAX when omitted.

    Returns:
        A chunk size of at least 1, or ``None`` when the device limit is unknown.

    Raises:
        ValueError: If ``memory_fraction`` is outside ``(0, 1]``.
    """
    # A fraction above 1 would recommend a chunk larger than the device, i.e. it would hand
    # back exactly the out-of-memory abort this function exists to prevent.
    if not 0.0 < memory_fraction <= 1.0:
        raise ValueError(f"memory_fraction must be in (0, 1]; got {memory_fraction}.")
    limit = available_device_memory_bytes() if available_bytes is None else available_bytes
    if not limit:
        return None
    per_event = estimate_batch_memory_bytes(1, n_detectors, n_samples, earth_rotation=earth_rotation)
    return max(1, int(limit * memory_fraction // per_event))


def _check_batch_fits(n_events: int, n_detectors: int, n_samples: int, *, earth_rotation: bool) -> None:
    """Raise a useful error when a batch is not expected to fit in device memory.

    XLA's own failure for this is a bare ``RESOURCE_EXHAUSTED`` naming a number of GiB,
    with nothing about which knob to turn. This names the estimate, the limit, the factors
    the estimate is made of, and a chunk size that should work.

    The three remedies are ranked, because they are **not** equivalent and the message says so.
    ``chunk_size`` splits the batch and leaves the model untouched, so it costs only wall-clock.
    ``n_chirp_mass_bins`` sits in the middle: it shortens the buffers themselves, at a per-event grid
    discretization measured at 0.014% and 0.022% mismatch on this repository's wide-mass catalogue.
    Raising ``minimum_frequency`` is last, and is not an equal option: it fits by discarding the
    early inspiral, changing what was simulated rather than how it was computed. Offering the first
    and the last in one breath, as this message once did, invites a user to damage every waveform in
    a run to satisfy a memory limit.

    The wording is deliberate and is as strong as the evidence: chunking preserves the *model*, not
    the bits. Chunking is **not** bitwise:
    reviewers measured a chunked run against a whole one at a few times 1e-13 of peak on both the
    aligned and unaligned assembly paths, while whole-vs-whole is bit-identical run to run. The
    residue is *not* superposition arithmetic -- it arises in the per-event frequency-domain
    generation, where XLA picks different reduction orderings for different batch shapes, so the
    grid-defining worst-case event comes out bit-identical and the others do not. The guardrail is
    ``tests/test_jax_batch.py::test_simulate_cbc_catalogue_chunking_does_not_change_the_model`` at
    1e-9 of peak.

    Two caveats on the middle remedy, both measured, because a user who tries it and gains nothing
    has spent a run finding out. Binning stops shortening buffers when the backend pins
    ``segment_duration`` -- it still splits the catalogue into per-bin calls, so peak memory can
    fall, but the buffers do not. And it barely helps a *narrow* chirp-mass catalogue: 29.5-31.0
    solar masses gives 25600 samples at one bin against 25300 at four, about 1%. Its leverage comes
    from mass spread, not from the number of bins.

    ``earth_rotation=False`` is *not* offered: it is a different physical model, not a cheaper route
    to the same one. ``memory_fraction`` is not a remedy either -- it sizes automatically chosen
    chunks and cannot make an oversized explicit batch fit.

    The 0.014-0.022% figures are *overlap* mismatch, the measure the message names. Pointwise, the
    largest difference reaches about 1.3% of peak at three or more bins, so the phrase must not be
    read as a bound on sample-by-sample agreement.
    """
    limit = available_device_memory_bytes()
    if not limit:
        return
    estimate = estimate_batch_memory_bytes(n_events, n_detectors, n_samples, earth_rotation=earth_rotation)
    if estimate <= limit:
        return
    suggestion = recommend_chunk_size(n_detectors, n_samples, earth_rotation=earth_rotation, available_bytes=limit)
    raise MemoryError(
        f"This batch is estimated to need {estimate / 2**30:.1f} GiB of device memory but the "
        f"device reports {limit / 2**30:.1f} GiB: {n_events} events x {n_detectors} detectors x "
        f"{n_samples} samples, earth_rotation={earth_rotation}. Generate the catalogue through "
        f"simulate_cbc_catalogue(chunk_size={suggestion}): it splits the batch without changing the "
        f"simulated signals, which agree to ~1e-13 of peak rather than bitwise, and costs only "
        f"wall-clock. If that is not enough and the catalogue spans a "
        f"range of chirp masses, n_chirp_mass_bins shortens the buffers themselves and agrees with "
        f"a single grid to a fraction of a percent in overlap; it gains little on a narrow mass "
        f"range, or when the backend pins segment_duration. Raising minimum_frequency would also "
        f"fit, and is the "
        f"last resort rather than an equal option: it discards the early inspiral, so it changes "
        f"what is simulated rather than how it is computed. The estimate is approximate (see "
        f"estimate_batch_memory_bytes); pass a larger chunk_size explicitly if you believe it is "
        f"pessimistic."
    )


@dataclass(frozen=True)
class _EventSky:
    """Each event's sky position and solar-system delay, resolved on the host for the batched kernels.

    Attributes:
        right_ascension: At each event's first unpadded sample; of date when precessing, J2000 otherwise.
        declination: Likewise.
        right_ascension_rate: How fast it moves, radians per second; zero without precession.
        declination_rate: Likewise.
        delays: ``None`` without the solar-system delays, else ``(models, absorbed)``: each event's
            :class:`~gwmock_signal.projection.solar_system.DelayModel`, and its
            ``(coalescence less the model's epoch, delay, rate)`` there.
        padded_start: Each event's first padded sample, GPS.
    """

    right_ascension: np.ndarray
    declination: np.ndarray
    right_ascension_rate: np.ndarray
    declination_rate: np.ndarray
    delays: tuple[list[solar_system.DelayModel], np.ndarray] | None
    padded_start: np.ndarray

    @property
    def solar(self) -> tuple | None:
        """Return ``(components, stacked arrays, start offsets, absorbed)`` for the rotating kernel."""
        if self.delays is None:
            return None
        models, absorbed = self.delays
        arrays = tuple(np.stack(parts) for parts in zip(*(model.arrays() for model in models), strict=True))
        offsets = self.padded_start - np.array([model.epoch for model in models])
        return models[0].components, arrays, offsets, absorbed


def _solar_delay_at(delays: tuple[list[solar_system.DelayModel], np.ndarray], gps: np.ndarray) -> np.ndarray:
    """Return each event's solar-system delay at its own GPS time, with its coalescence values absorbed.

    ``delays`` is :attr:`_EventSky.delays`.
    """
    values = []
    for model, absorbed, time in zip(*delays, np.atleast_1d(gps), strict=True):
        since = np.array([time - model.epoch])
        values.append(float(model.evaluate(since)[0]) - absorbed[1] - absorbed[2] * (since[0] - absorbed[0]))
    return np.asarray(values)


def _event_sky(  # noqa: PLR0913
    effects: ProjectionEffects,
    ephemeris: SolarSystemEphemeris,
    *,
    right_ascension: np.ndarray,
    declination: np.ndarray,
    coa_time: np.ndarray,
    input_start: np.ndarray,
    span: float,
    padding_seconds: float,
) -> _EventSky:
    """Resolve each event's sky line and solar-system delay as the host projection does for one event.

    The sky line is anchored at the event's first unpadded sample; the solar-system delay is absorbed at
    its coalescence and evaluated from the J2000 position.

    One precession call and one delay model per event, in Python on the host: measured at 326 us per event
    for a 16384 s span, so 30 s for 1e5 events and five minutes for 1e6, beside the device work it
    prepares. The models share their shapes by construction, so the build could be vectorised if that
    ever dominates.
    """
    count = len(coa_time)
    right_ascension = np.broadcast_to(right_ascension, (count,)).astype(float)
    declination = np.broadcast_to(declination, (count,)).astype(float)
    if effects.source_precession:
        lines = [
            precessed_sky_anchor_and_rate(float(ra), float(dec), float(start))
            for ra, dec, start in zip(right_ascension, declination, input_start, strict=True)
        ]
        anchor = np.array([line[0] for line in lines])
        rates = np.array([line[1] for line in lines])
    else:
        anchor = np.stack([right_ascension, declination], axis=1)
        rates = np.zeros((count, 2))
    padded_start = input_start - padding_seconds
    delays = None
    if effects.solar_system:
        components = {
            "roemer": effects.roemer_delay,
            "einstein": effects.einstein_delay,
            "shapiro": effects.shapiro_delay,
        }
        models, rows = [], []
        for ra, dec, start, coalescence in zip(right_ascension, declination, padded_start, coa_time, strict=True):
            first, last = _delay_model_bounds(float(start), span)
            model = solar_system.DelayModel.build(first, last, float(ra), float(dec), ephemeris, **components)
            value, rate = solar_system.delay(np.array([coalescence]), float(ra), float(dec), ephemeris, **components)
            models.append(model)
            rows.append((float(coalescence) - model.epoch, float(value[0]), float(rate[0])))
        delays = (models, np.array(rows))
    return _EventSky(anchor[:, 0], anchor[:, 1], rates[:, 0], rates[:, 1], delays, padded_start)


def simulate_cbc_batch(  # noqa: PLR0913
    approximant: str,
    detector_names: Sequence[DetectorSpec],
    *,
    sampling_frequency: float,
    minimum_frequency: float,
    parameters: Mapping[str, object],
    backend: RippleBackend | None = None,
    effects: ProjectionEffects | None = None,
    ephemeris: SolarSystemEphemeris | None = None,
    output_grid: SamplingGrid | None = None,
    earth_rotation: bool | None = None,
) -> BatchedDetectorStrain:
    """Simulate a catalogue of CBC signals on device, one strain per event and detector.

    Evaluates ripple frequency-domain waveforms for the whole catalogue under
    ``jax.vmap`` (a single grid sized worst-case for the longest inspiral), then
    projects each event onto each detector with the JAX antenna pattern and geocenter
    delay and inverse-FFTs to strain. The antenna pattern and delay are evaluated per
    sample by default and once per event at the **segment midpoint** when
    ``earth_rotation=False``, matching the two branches of
    :func:`gwmock_signal.projection.network.project_polarizations_to_network`.

    Like that function, the batch pads each waveform segment by
    :func:`~gwmock_signal.projection.resampling.edge_padding` samples at each end before projecting,
    so the geocentre-to-detector delay cannot move signal past either end. Each row is therefore
    ``2 * edge_padding(sampling_frequency)`` samples longer than the waveform segment and starts
    ``edge_padding(sampling_frequency)`` samples earlier, with the same start and length as the host
    projection of the same waveform; ``epoch`` and ``start_index`` in the result describe that
    padded row.

    Args:
        approximant: A supported ripple approximant name.
        detector_names: Built-in LAL interferometer codes (e.g. ``"H1"``, ``"L1"``) and/or
            :class:`~gwmock_signal.detector.CustomDetector` instances. A custom detector is
            resolved through its own geometry, and its output channel is keyed by its ``name``.
        sampling_frequency: Sample rate in Hz.
        minimum_frequency: Low-frequency cutoff in Hz.
        parameters: Mapping of **canonical** gwmock-pop parameter names (no aliases)
            to equal-length 1-D arrays. In addition to the waveform parameters
            (masses, spins, distance, inclination, coa_phase) this must include
            ``right_ascension``, ``declination``, ``polarization_angle`` and
            ``coa_time``.
        backend: Optional configured :class:`RippleBackend` (e.g. with a fixed
            ``segment_duration`` or ``f_ref``). Defaults to ``RippleBackend()``.
        output_grid: Sample lattice the returned strain should start on. When given, each
            event's first sample is placed exactly on the grid and the sub-sample remainder is
            absorbed into the shift the projection already applies -- an exact resampling
            rather than a second, cruder one downstream. Superposition then becomes an
            integer-offset add. When omitted, buffers start at the arbitrary time
            ``epoch + coa_time`` and the consumer must resample; see
            :mod:`gwmock_signal.sampling_grid` for what that costs.
        effects: Which physical effects the projection includes, as on the host; see
            :class:`~gwmock_signal.projection.effects.ProjectionEffects`. ``None``, the default, means
            all of them. Without ``earth_rotation`` the antenna pattern and delays are evaluated once at
            the segment midpoint and applied as an exact frequency-domain shift, which suits signals
            short compared with an hour: a binary neutron star in the Einstein Telescope band occupies
            2048 s at 10 Hz and 16384 s at 5 Hz, over which the detector sweeps tens of degrees. The
            solar-system delays are absorbed at each event's ``coa_time``.
        ephemeris: The Earth and Sun tables for the solar-system delays; the LALPulsar DE405 tables by
            default.
        earth_rotation: Deprecated; ``effects=ProjectionEffects(earth_rotation=...)``.

    Returns:
        A :class:`BatchedDetectorStrain` with the ``(n_events, n_detectors,
        n_samples + 2 * edge_padding(sampling_frequency))`` strain, ``n_samples`` being the
        waveform segment's length, and per-event timing metadata describing the padded rows.
    """
    import jax.numpy as jnp  # noqa: PLC0415

    effects = _resolve_effects(effects, earth_rotation=earth_rotation, caller="simulate_cbc_batch")
    earth_rotation = effects.earth_rotation
    backend = backend or RippleBackend()
    # Resolved before anything expensive: an unknown detector should fail here, not after a
    # catalogue has been generated. The two halves are used for different things -- lookup_keys
    # index LAL's registry, output_names key the result -- and conflating them is what limited
    # this path to built-in interferometer codes.
    output_names, lookup_keys = _resolve_detector_specs(detector_names)
    lengths = _arm_lengths(list(detector_names)) if effects.finite_arm_length else None

    # Before generating anything: the estimate includes the waveform-generation buffers, so a
    # check placed after generation could never fire for a batch that exhausts memory *during*
    # generation -- which is most of the estimate. The grid length does not need the waveform, only
    # the masses (or a pinned segment duration, which _segment_samples handles), so it can be sized
    # up front. Sized with the projection's padding included, which counts it against generation
    # too: pessimistic by a few hundred samples, in the direction the estimate is meant to err.
    _check_batch_fits(
        len(np.atleast_1d(np.asarray(_required(parameters, "coa_time")))),
        len(lookup_keys),
        _planned_n_samples(backend, parameters, minimum_frequency, sampling_frequency)
        + 2 * edge_padding(sampling_frequency),
        earth_rotation=earth_rotation,
    )
    ephemeris = SolarSystemEphemeris() if ephemeris is None else ephemeris
    _require_ephemeris_span(
        effects,
        ephemeris,
        backend,
        parameters,
        minimum_frequency=minimum_frequency,
        sampling_frequency=sampling_frequency,
        output_grid=output_grid,
    )

    fd = backend.generate_fd_polarizations_batch(
        approximant,
        sampling_frequency=sampling_frequency,
        minimum_frequency=minimum_frequency,
        parameters=parameters,
    )
    n_samples = fd.n_samples
    dt = 1.0 / sampling_frequency
    merger_index, waveform_epoch = backend.coalescence_placement(n_samples, sampling_frequency)
    # Padded as project_polarizations_to_network pads, so the geocentre delay cannot move signal
    # past either end: dropped on the rotating branch, wrapped round to the other end on the
    # phase-shift branch. Every event and detector gets the same padding, start and length as the
    # host projection of the same waveform, and the returned epoch and start indices describe the
    # padded buffer, so a consumer placing it by either needs no change.
    padding = edge_padding(sampling_frequency)
    projected_samples = n_samples + 2 * padding
    epoch = waveform_epoch - padding * dt

    right_ascension = jnp.asarray(_required(parameters, "right_ascension"), dtype=jnp.float64)
    declination = jnp.asarray(_required(parameters, "declination"), dtype=jnp.float64)
    polarization_angle = jnp.asarray(_required(parameters, "polarization_angle"), dtype=jnp.float64)
    coa_time = np.asarray(_required(parameters, "coa_time"), dtype=float)

    start_index, alignment_shift = _alignment(coa_time, waveform_epoch, output_grid, sampling_frequency)

    sky = _event_sky(
        effects,
        ephemeris,
        right_ascension=np.asarray(right_ascension, dtype=float),
        declination=np.asarray(declination, dtype=float),
        coa_time=coa_time,
        input_start=coa_time + waveform_epoch - alignment_shift / sampling_frequency,
        span=(projected_samples - 1) * dt,
        padding_seconds=padding * dt,
    )

    if earth_rotation:
        # The aligned buffer starts one fractional sample earlier than requested, so the
        # sidereal anchor must move with it or F(t) and tau(t) are evaluated up to a full
        # sample after the samples they multiply. `epoch` is the padded buffer's, so the anchor is
        # its first padded sample, where the kernel's sample offsets count from.
        segment_start_gps = coa_time + epoch - alignment_shift / sampling_frequency
        strain = _project_rotating(
            fd,
            lookup_keys,
            n_samples=n_samples,
            padding=padding,
            sampling_frequency=sampling_frequency,
            merger_index=merger_index,
            segment_start_gps=segment_start_gps,
            # The kernel counts from each event's first padded sample, so the sky line is carried there
            # from the first unpadded one, where it was fitted, as on the host.
            right_ascension=jnp.asarray(sky.right_ascension - sky.right_ascension_rate * padding * dt),
            declination=jnp.asarray(sky.declination - sky.declination_rate * padding * dt),
            right_ascension_rate=jnp.asarray(sky.right_ascension_rate),
            declination_rate=jnp.asarray(sky.declination_rate),
            polarization_angle=polarization_angle,
            alignment_shift=alignment_shift,
            arm_lengths={name: lengths[name] for name in output_names} if lengths is not None else None,
            output_names=output_names,
            solar=sky.solar,
        )
        return BatchedDetectorStrain(
            strain=strain,
            detector_names=output_names,
            coa_time=coa_time,
            epoch=epoch,
            sampling_frequency=sampling_frequency,
            start_index=start_index,
            grid=output_grid,
        )

    per_detector = _project_static(
        fd,
        lookup_keys,
        output_names,
        n_samples=n_samples,
        padding=padding,
        sampling_frequency=sampling_frequency,
        merger_index=merger_index,
        epoch=epoch,
        coa_time=coa_time,
        alignment_shift=alignment_shift,
        polarization_angle=polarization_angle,
        sky=sky,
        arm_lengths=lengths,
    )
    strain = jnp.stack(per_detector, axis=1)  # (n_events, n_detectors, n_samples + 2 * padding)
    return BatchedDetectorStrain(
        strain=strain,
        detector_names=output_names,
        coa_time=coa_time,
        epoch=epoch,
        sampling_frequency=sampling_frequency,
        start_index=start_index,
        grid=output_grid,
    )


def _project_static(  # noqa: PLR0913
    fd: FrequencyDomainPolarizations,
    lookup_keys: Sequence[DetectorKey],
    output_names: Sequence[str],
    *,
    n_samples: int,
    padding: int,
    sampling_frequency: float,
    merger_index: int,
    epoch: float,
    coa_time: np.ndarray,
    alignment_shift: np.ndarray,
    polarization_angle: Array,
    sky: _EventSky,
    arm_lengths: Mapping[str, tuple[float, float]] | None,
) -> list[Array]:
    """Project a batch with the antenna pattern and delays held at each segment's midpoint, on device.

    Returns:
        One ``(n_events, n_samples + 2 * padding)`` strain per detector.
    """
    import jax.numpy as jnp  # noqa: PLC0415

    dt = 1.0 / sampling_frequency
    projected_samples = n_samples + 2 * padding
    lengths = arm_lengths
    # earth_rotation=False reference time: the midpoint of each event's placed segment. The padding
    # is symmetric, so this is also the midpoint of the padded buffer, which is where the host
    # projection evaluates it.
    midpoint_offset = epoch + 0.5 * (projected_samples - 1) * dt
    # Astropy is the single implementation of the sidereal model for both branches and
    # both projection paths; see gwmock_signal.projection.sidereal. The alignment shift moves
    # the buffer, so the midpoint reference time moves with it, as in the rotating branch.
    aligned_midpoint = coa_time + midpoint_offset - alignment_shift / sampling_frequency
    gmst = jnp.asarray(gmst_rad_astropy(aligned_midpoint), dtype=jnp.float64)

    # The phase shift is applied to the padded buffer, not to the waveform's own spectrum: on the
    # waveform's grid it is circular, and wraps whatever the delay moves past an end round to the
    # other. Padding first, as the host does, is what moves that signal into the padding instead.
    to_time_domain = _time_domain_kernel(n_samples, sampling_frequency, merger_index, padding)
    padded_plus = jnp.fft.rfft(to_time_domain(fd.plus), axis=-1) * dt
    padded_cross = jnp.fft.rfft(to_time_domain(fd.cross), axis=-1) * dt
    padded_frequencies = jnp.asarray(np.fft.rfftfreq(projected_samples, d=dt), dtype=jnp.float64)

    shift = jnp.asarray(alignment_shift, dtype=jnp.float64) / sampling_frequency
    if sky.delays is not None:
        # Held at the reference time, as the pattern and the site delay are on this branch.
        shift = shift - jnp.asarray(_solar_delay_at(sky.delays, aligned_midpoint))
    right_ascension_fd, declination_fd = jnp.asarray(sky.right_ascension), jnp.asarray(sky.declination)
    angles = {"right_ascension": right_ascension_fd, "declination": declination_fd}
    per_detector = []
    for name, key in zip(output_names, lookup_keys, strict=True):
        # The padding is sized for a terrestrial delay, and this phase shift is circular on the padded
        # buffer, so a point further out would move signal past an edge and wrap it round.
        # `_response_terms` checks the vertex and any arm midpoint, here, where they are concrete.
        terms = _response_terms(key, None if lengths is None else lengths[name], sampling_frequency)
        detector = 0.0
        for sign, tensor, point, arm, length in (
            (term.sign, term.tensor, term.location, term.arm, term.length) for term in terms
        ):
            f_plus, f_cross = antenna_pattern(tensor, gmst, polarization_angle=polarization_angle, **angles)
            # The alignment offset is a pure time shift, so it rides on the same exact phase factor as the
            # geocenter delay: no interpolation is involved on this branch at all.
            delay = time_delay_from_geocenter(point, gmst, **angles) + shift
            alignment = (
                jnp.zeros_like(delay)
                if arm is None
                else -SPEED_OF_LIGHT_M_S * time_delay_from_geocenter(arm, gmst, **angles)
            )
            project_batch = _static_projection_kernel(projected_samples, sampling_frequency, length)
            detector = detector + sign * project_batch(
                padded_frequencies, padded_plus, padded_cross, f_plus, f_cross, delay, alignment
            )
        per_detector.append(detector)

    return per_detector


def _project_rotating(  # noqa: PLR0913
    fd: FrequencyDomainPolarizations,
    lookup_keys: Sequence[DetectorKey],
    *,
    n_samples: int,
    padding: int,
    sampling_frequency: float,
    merger_index: int,
    segment_start_gps: np.ndarray,
    right_ascension: Array,
    declination: Array,
    right_ascension_rate: Array,
    declination_rate: Array,
    polarization_angle: Array,
    alignment_shift: np.ndarray,
    arm_lengths: Mapping[str, tuple[float, float]] | None = None,
    output_names: Sequence[str] = (),
    solar: tuple | None = None,
) -> Array:
    """Project a batch with a time-dependent antenna pattern, on device.

    A time-varying response is not a frequency-domain multiply, so unlike the static
    path this one inverse-FFTs the polarizations first, places coalescence in the
    segment, zero-pads it by ``padding`` samples at each end, and then applies the per-sample
    response in the time domain via
    :func:`~gwmock_signal.projection.jax_projection.project_polarizations_td_rotating` across the
    padded buffer, so no delayed sample falls outside it.

    Args:
        fd: Frequency-domain polarizations from the ripple backend.
        lookup_keys: Lookup keys from :func:`~gwmock_signal.projection.geometry.resolve_detectors`,
            one per detector -- a detector code, or a ``CustomDetector``'s defining fields. Not the
            output channel names, which for a custom detector differ.
        n_samples: Samples per event segment, before padding.
        padding: Zero samples added at each end of the segment before projecting.
        sampling_frequency: Sample rate in Hz.
        merger_index: Sample index coalescence is rolled to, before padding.
        segment_start_gps: GPS time of each event's first *padded* sample, shape
            ``(n_events,)``. Used on the host to anchor sidereal time per event.
        right_ascension: Per-event right ascension in radians.
        declination: Per-event declination in radians.
        right_ascension_rate: Per-event rate of change of right ascension, in radians per second:
            zero without source precession.
        declination_rate: Per-event rate of change of declination, in radians per second.
        polarization_angle: Per-event polarization angle in radians.
        alignment_shift: Per-event sub-sample offset, in samples, to absorb so the output
            starts on the caller's lattice. Folded into the resampling the projection already
            performs, so it is one exact operation rather than two.
        arm_lengths: Each detector's arm lengths, keyed by output name, for the finite-arm response;
            ``None`` for the long-wavelength one.
        output_names: The detectors' output names, in the order of ``lookup_keys``.
        solar: :attr:`_EventSky.solar`, or ``None`` without the solar-system delays.

    Returns:
        Strain of shape ``(n_events, n_detectors, n_samples + 2 * padding)``.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    to_time_domain = _time_domain_kernel(n_samples, sampling_frequency, merger_index, padding)
    plus_td = to_time_domain(fd.plus)
    cross_td = to_time_domain(fd.cross)

    # Astropy on the host, per event: an anchor, a rate and the bends at the next UTC midnights
    # (`sidereal.gmst_piecewise`), chords between Astropy values at the event's own epoch, which the
    # kernel evaluates per sample. No second sidereal implementation.
    # Checked on the host, where these are concrete: inside the jitted kernel the geometry and
    # the shift are traced, so the padding assumptions cannot be validated there.
    require_shift_within_padding(alignment_shift, name="alignment_shift")
    for key in lookup_keys:
        require_terrestrial_location(reconstructed_geometry(key)[1], name=f"location of {key}")

    anchors, rates, kinks, changes, valid_until = gmst_piecewise(segment_start_gps)
    span = (n_samples + 2 * padding - 1) / sampling_frequency
    # Bends only for the events whose buffer crosses a UTC midnight. The others are projected apart, by the
    # line alone, as in the per-event path (`network._project_rotating_on_device`): on some platforms the
    # compiled projection of a sample depends on the compiled length once the bends are in the graph, and
    # an event that does not need them keeps the computation it had before they existed.
    crosses = kinks[:, 0] < span
    if span > float(np.min(valid_until)):
        raise ValueError(
            f"A {span:.0f} s buffer is longer than the sidereal model covers from its start "
            f"({float(np.min(valid_until)):.0f} s, the next {GMST_KINKS + 1} UTC midnights); project shorter buffers."
        )
    # Explicit dtype, so every call shares one signature and the kernel compiles once per shape.
    gmst_anchors, gmst_rate, gmst_kinks, gmst_changes = (
        jnp.asarray(values, dtype=jnp.float64) for values in (anchors, rates, kinks, changes)
    )

    count = len(segment_start_gps)
    if solar is None:
        components, solar_arrays, start_offsets, absorbed = (
            None,
            (np.zeros((count, 1)),),
            np.zeros(count),
            np.zeros((count, 3)),
        )
    else:
        components, solar_arrays, start_offsets, absorbed = solar
    solar_arguments = (
        tuple(jnp.asarray(array) for array in solar_arrays),
        jnp.asarray(start_offsets, dtype=jnp.float64),
        jnp.asarray(absorbed, dtype=jnp.float64),
    )

    # Everything mapped over events, in the kernel's argument order up to the per-event rate.
    per_event = (
        plus_td,
        cross_td,
        jnp.asarray(right_ascension),
        jnp.asarray(declination),
        jnp.asarray(right_ascension_rate),
        jnp.asarray(declination_rate),
        jnp.asarray(polarization_angle),
        gmst_anchors,
        gmst_kinks,
        gmst_changes,
        jnp.asarray(alignment_shift, dtype=jnp.float64),
        *solar_arguments,
        gmst_rate,
    )
    groups = [(np.flatnonzero(crosses == bends), bends) for bends in (False, True)]
    groups = [(events, bends) for events, bends in groups if events.size]

    def _project_group(events: np.ndarray, bends: bool) -> Array:
        # A batch that is one group is passed as it is, so it projects exactly as an unsplit batch would.
        if events.size == count:
            arguments = per_event
        else:
            arguments = jax.tree_util.tree_map(lambda values: jnp.take(values, events, axis=0), per_event)
        per_detector = []
        for name, key in zip(output_names or [""] * len(lookup_keys), lookup_keys, strict=True):
            response, location = reconstructed_geometry(key)
            lengths = None if arm_lengths is None else (float(arm_lengths[name][0]), float(arm_lengths[name][1]))
            terms = _response_terms(key, lengths, sampling_frequency)
            arms = (
                np.stack([term.arm for term in terms if term.arm is not None])
                if lengths is not None
                else np.zeros((2, 3))
            )
            project_batch = _rotating_projection_kernel(
                n_samples + 2 * padding, sampling_frequency, lengths, components, bends
            )
            per_detector.append(
                project_batch(
                    *arguments,
                    jnp.asarray(response, dtype=jnp.float64),
                    jnp.asarray(location, dtype=jnp.float64),
                    jnp.asarray(arms, dtype=jnp.float64),
                )
            )
        return jnp.stack(per_detector, axis=1)

    if len(groups) == 1:
        return _project_group(*groups[0])
    # Each group projected with its own kernel, then put back in the caller's order.
    order = np.concatenate([events for events, _ in groups])
    projected = jnp.concatenate([_project_group(events, bends) for events, bends in groups], axis=0)
    return jnp.take(projected, np.argsort(order), axis=0)


def assemble_segments(
    batch: BatchedDetectorStrain,
    *,
    segment_duration: float,
    segment_start_times: Sequence[float] | np.ndarray,
    backgrounds: Sequence[Mapping[str, TimeSeries | gwpy.timeseries.TimeSeries]] | None = None,
    interpolate_if_offset: bool = True,
) -> list[DetectorStrainStack]:
    """Scatter the batched signals into fixed-duration data segments (in memory).

    Each output segment spans ``[start, start + segment_duration)``. A signal longer than
    ``segment_duration`` contributes its overlapping part to each of the consecutive segments
    it spans.

    When ``batch`` was generated against a :class:`~gwmock_signal.sampling_grid.SamplingGrid`
    -- see ``output_grid`` on :func:`simulate_cbc_batch` -- every signal already starts on the
    output lattice and superposition is an exact integer-offset add. The segment starts are
    then required to lie on that same grid, and are rejected rather than rounded if they do
    not. Otherwise signals fall between samples and
    each is resampled onto the segment's lattice, as
    :func:`~gwmock_signal.injection.inject_strain` does, which is only accurate for heavily
    oversampled strain.

    Args:
        batch: Batched per-event/detector strain from :func:`simulate_cbc_batch`.
        segment_duration: Duration of every output segment, in seconds.
        segment_start_times: GPS start time of each output segment (typically a
            contiguous tiling, e.g. ``start + k * segment_duration``).
        backgrounds: Optional per-segment backgrounds, aligned with
            ``segment_start_times``; each maps detector name to a background
            time series to inject into, a :class:`~gwmock_signal.timeseries.TimeSeries` or a GWpy
            ``TimeSeries``. When ``None`` (default), zero-noise
            segments are created.
        interpolate_if_offset: Whether to resample, as ``inject_strain`` does, a signal whose
            start is not on a segment-sample boundary. Unused when the batch
            carries a sampling grid, because then nothing needs interpolating.

    Returns:
        One :class:`~gwmock_signal.multichannel.stack.DetectorStrainStack` per
        entry in ``segment_start_times`` (same order), with channels in
        ``batch.detector_names`` order.
    """
    if backgrounds is not None and len(backgrounds) != len(segment_start_times):
        raise ValueError("backgrounds must be aligned one-to-one with segment_start_times.")
    if backgrounds is not None:
        backgrounds = [{name: as_timeseries(segment[name]) for name in batch.detector_names} for segment in backgrounds]

    strain = np.asarray(batch.strain)
    _, _, n_samples = strain.shape
    sampling_frequency = batch.sampling_frequency
    dt = 1.0 / sampling_frequency
    grid, start_index = batch.grid, batch.start_index
    if grid is not None and start_index is not None:
        # Where the buffer actually begins, which differs from epoch + coa_time by the
        # fractional remainder the device absorbed. Using the requested time here would
        # misattribute overlap for events sitting within a fraction of a sample of a boundary.
        signal_start = np.asarray(grid.time_of(start_index), dtype=float)
    else:
        signal_start = batch.epoch + np.asarray(batch.coa_time, dtype=float)
    signal_end = signal_start + n_samples * dt
    n_segment_samples = round(segment_duration * sampling_frequency)
    detectors = batch.detector_names

    # The events' and the segments' first samples on the shared lattice, or None off it.
    lattice: tuple[np.ndarray, np.ndarray] | None = None
    if grid is not None and start_index is not None:
        # The catalogue wrapper checks this, but a direct caller reaches here too, and integer
        # overlap arithmetic on a rounded length would silently describe a different interval
        # from the one requested.
        exact_samples = segment_duration * sampling_frequency
        if abs(exact_samples - round(exact_samples)) > _WHOLE_SAMPLE_TOLERANCE:
            raise ValueError(
                f"segment_duration * sampling_frequency must be a whole number of samples for a "
                f"grid-aligned batch; {segment_duration} x {sampling_frequency} = {exact_samples}."
            )
        segment_index = grid.require_on_lattice(
            np.asarray(segment_start_times, dtype=float), name="segment_start_times"
        )
        lattice = (np.asarray(start_index, dtype=np.int64), segment_index)
        # Checked up front rather than per channel: a mismatched background is a caller error, and
        # discovering it on the last segment after assembling every earlier one wastes the work.
        _require_backgrounds_match_segments(
            backgrounds,
            detectors=detectors,
            segment_index=segment_index,
            n_segment_samples=n_segment_samples,
            grid=grid,
            sampling_frequency=sampling_frequency,
        )

    segments: list[DetectorStrainStack] = []
    for k, raw_start in enumerate(segment_start_times):
        seg_start = float(raw_start)
        seg_end = seg_start + segment_duration
        offset = None if lattice is None else lattice[0] - int(lattice[1][k])
        if offset is not None:
            # Integer lattice arithmetic, not reconstructed GPS times. Both are on one lattice
            # by construction here, so comparing sample counts is exact and implements the
            # half-open convention [start, start + duration) without float round-off deciding
            # whether a signal ending exactly on a boundary belongs to the next segment.
            overlapping = np.nonzero((offset < n_segment_samples) & (offset + n_samples > 0))[0]
        else:
            overlapping = np.nonzero((signal_start < seg_end) & (signal_end > seg_start))[0]
        channels: dict[str, TimeSeries] = {}
        for d, name in enumerate(detectors):
            if offset is not None:
                channels[name] = _aligned_channel(
                    background=None if backgrounds is None else backgrounds[k][name],
                    strain=strain[:, d],
                    offsets=offset,
                    overlapping=overlapping,
                    n_segment_samples=n_segment_samples,
                    segment_start=seg_start,
                    sampling_frequency=sampling_frequency,
                )
                continue
            channels[name] = _unaligned_channel(
                background=None if backgrounds is None else backgrounds[k][name],
                strain=strain[:, d],
                signal_start=signal_start,
                overlapping=overlapping,
                n_segment_samples=n_segment_samples,
                segment_start=seg_start,
                sampling_frequency=sampling_frequency,
                interpolate_if_offset=interpolate_if_offset,
            )
        segments.append(DetectorStrainStack.from_mapping(detectors, channels))
    return segments


def _unaligned_channel(  # noqa: PLR0913
    *,
    background: TimeSeries | None,
    strain: np.ndarray,
    signal_start: np.ndarray,
    overlapping: np.ndarray,
    n_segment_samples: int,
    segment_start: float,
    sampling_frequency: float,
    interpolate_if_offset: bool,
) -> TimeSeries:
    """Add every overlapping signal into one segment and detector, resampling those off its lattice.

    Args:
        background: Segment to add into, or ``None`` for a zero background. Never mutated.
        strain: Per-event strain for one detector, shape ``(n_events, n_samples)``.
        signal_start: GPS time of each event's first sample.
        overlapping: Indices of events that overlap this segment.
        n_segment_samples: Samples in the segment.
        segment_start: GPS time of the segment's first sample.
        sampling_frequency: Sample rate in Hz.
        interpolate_if_offset: Whether to resample a signal that is off the segment's lattice.

    Returns:
        The background plus every overlapping signal.
    """
    if background is None:
        channel = TimeSeries(np.zeros(n_segment_samples), t0=segment_start, sample_rate=sampling_frequency)
    else:
        channel = background.copy()
    for i in overlapping:
        injection = TimeSeries(strain[i], t0=float(signal_start[i]), sample_rate=sampling_frequency)
        channel = _inject(channel, injection, interpolate_if_offset=interpolate_if_offset)
    return channel


def _require_backgrounds_match_segments(  # noqa: PLR0913
    backgrounds: Sequence[Mapping[str, TimeSeries]] | None,
    *,
    detectors: tuple[str, ...],
    segment_index: np.ndarray,
    n_segment_samples: int,
    grid: SamplingGrid,
    sampling_frequency: float,
) -> None:
    """Check every supplied background against the segment it is paired with.

    A no-op when ``backgrounds`` is ``None``, so the caller needs no branch.

    Args:
        backgrounds: Per-segment mapping of detector name to background, or ``None``.
        detectors: Detector names, in batch order.
        segment_index: Lattice index of each segment's first sample.
        n_segment_samples: Samples each segment must contain.
        grid: Lattice the batch and the segment starts share.
        sampling_frequency: Sample rate in Hz the batch was generated at.

    Raises:
        ValueError: If any background does not match its segment.
    """
    if backgrounds is None:
        return
    for k, index in enumerate(segment_index):
        for name in detectors:
            _require_background_matches_segment(
                backgrounds[k][name],
                name=name,
                segment_index=int(index),
                n_segment_samples=n_segment_samples,
                grid=grid,
                sampling_frequency=sampling_frequency,
            )


def _require_background_matches_segment(  # noqa: PLR0913
    background: TimeSeries,
    *,
    name: str,
    segment_index: int,
    n_segment_samples: int,
    grid: SamplingGrid,
    sampling_frequency: float,
) -> None:
    """Reject a background that does not describe the segment it will be added to.

    The signals are placed by integer lattice offsets derived from ``segment_start_times``, so a
    background describing a *different* interval cannot be reconciled with them -- and the failure
    is silent in either direction. Taking the background's own epoch for the result would label
    the output with one interval while the data sits at another; taking the segment's, as this
    code does, silently discards what the caller asked for. Both were measured: a background
    offset by 100 s, one at twice the sample rate, and one of half the length were all accepted
    and produced quietly wrong output, the last of them a half-length segment.

    Rejecting instead follows the same rule as the sampling grid itself -- a mismatch is a caller
    error worth naming, not something to round away.

    Args:
        background: Caller-supplied background for one segment and detector.
        name: Detector name, for the error message.
        segment_index: Lattice index of the segment's first sample.
        n_segment_samples: Samples the segment must contain.
        grid: Lattice the batch and the segment starts share.
        sampling_frequency: Sample rate in Hz the batch was generated at.

    Raises:
        ValueError: If the background's length, sample rate or epoch does not match the segment.
    """
    if background.n_samples != n_segment_samples:
        raise ValueError(
            f"background for {name} at segment index {segment_index} has {background.n_samples} "
            f"samples, but the segment is {n_segment_samples}. A shorter background silently "
            f"yields a shorter segment, so it is rejected."
        )
    background_rate = background.sample_rate
    # Relative comparison: a rate that is not a power of two does not round-trip exactly through
    # gwpy's dt, so exact equality would reject a background the caller built correctly.
    if not np.isclose(background_rate, sampling_frequency, rtol=1e-12, atol=0.0):
        raise ValueError(
            f"background for {name} at segment index {segment_index} is sampled at "
            f"{background_rate} Hz, but the batch is at {sampling_frequency} Hz."
        )
    background_index = int(grid.require_on_lattice(background.t0, name=f"t0 of background for {name}"))
    if background_index != segment_index:
        raise ValueError(
            f"background for {name} starts at lattice index {background_index}, but the segment "
            f"it is paired with starts at {segment_index} "
            f"({(background_index - segment_index) / sampling_frequency:+g} s away). The signals "
            f"are placed by integer offsets from the segment start, so a background describing a "
            f"different interval cannot be combined with them."
        )


def _aligned_channel(  # noqa: PLR0913
    *,
    background: TimeSeries | None,
    strain: np.ndarray,
    offsets: np.ndarray,
    overlapping: np.ndarray,
    n_segment_samples: int,
    segment_start: float,
    sampling_frequency: float,
) -> TimeSeries:
    """Superpose one segment and detector, wrapping the result exactly once.

    The accumulator is a bare array, copied once from the background and wrapped in a
    ``TimeSeries`` only at the end, which does not copy it again. The scatter runs at ~1.1x the
    memory-bandwidth bound for the traffic it must do, so a redundant traversal of the segment is
    a first-order cost rather than bookkeeping.

    Args:
        background: Segment to add into, or ``None`` for a zero background. Never mutated.
        strain: Per-event strain for one detector, shape ``(n_events, n_samples)``.
        offsets: Start offset of each event in samples relative to the segment start.
        overlapping: Indices of events that overlap this segment.
        n_segment_samples: Samples in the segment.
        segment_start: GPS time of the segment's first sample.
        sampling_frequency: Sample rate in Hz.

    Returns:
        The background plus every overlapping signal.
    """
    if background is None:
        data = np.zeros(n_segment_samples, dtype=float)
        unit = None
    else:
        data = np.array(background.data, dtype=float, copy=True)
        unit = background.unit
    _superpose_on_lattice(data, strain, offsets, overlapping)
    return TimeSeries(data, t0=segment_start, sample_rate=sampling_frequency, unit=unit)


def _superpose_on_lattice(
    data: np.ndarray,
    strain: np.ndarray,
    offsets: np.ndarray,
    overlapping: np.ndarray,
) -> None:
    """Add lattice-aligned signals into one segment, in place, with integer slicing only.

    Exact by construction: every signal already starts on the segment's own lattice, so this
    is a slice addition with no resampling. The alternative -- letting a signal land between
    samples and resampling it during assembly -- costs a second pass over every signal; with
    the cubic spline once used for it, it reached 12% error at half Nyquist and 49% at 0.8
    Nyquist, discarding the accuracy the device projection was built for.

    Args:
        data: Accumulator for one segment and detector, shape ``(n_segment_samples,)``,
            **modified in place**. The caller owns it and wraps it afterwards.
        strain: Per-event strain for one detector, shape ``(n_events, n_samples)``.
        offsets: Start offset of each event in samples relative to the segment start.
        overlapping: Indices of events that overlap this segment.
    """
    n_segment_samples = data.shape[0]
    n_signal = strain.shape[1]
    for i in overlapping:
        offset = int(offsets[i])
        source_start = max(0, -offset)
        source_stop = min(n_signal, n_segment_samples - offset)
        if source_stop <= source_start:
            continue
        target_start = offset + source_start
        data[target_start : target_start + (source_stop - source_start)] += strain[i, source_start:source_stop]


def simulate_cbc_catalogue(  # noqa: PLR0913
    approximant: str,
    detector_names: Sequence[DetectorSpec],
    *,
    sampling_frequency: float,
    minimum_frequency: float,
    parameters: Mapping[str, object],
    segment_duration: float,
    start_time: float,
    end_time: float,
    backend: RippleBackend | None = None,
    effects: ProjectionEffects | None = None,
    ephemeris: SolarSystemEphemeris | None = None,
    n_chirp_mass_bins: int = 1,
    chunk_size: int | None = None,
    memory_fraction: float = _DEFAULT_MEMORY_FRACTION,
    align_to_output_grid: bool = True,
    interpolate_if_offset: bool = True,
    earth_rotation: bool | None = None,
) -> list[DetectorStrainStack]:
    """Generate a catalogue on device and assemble it into fixed-duration segments.

    Convenience wrapper that runs :func:`simulate_cbc_batch` and then
    :func:`assemble_segments`, tiling ``[start_time, end_time)`` into contiguous
    zero-noise segments of ``segment_duration``. Signals are placed at their
    ``coa_time`` and split across the segments they span; signals outside the span
    simply do not appear. For non-zero backgrounds use the two-step API
    (:func:`simulate_cbc_batch` then :func:`assemble_segments`) so you can supply a
    background per segment.

    Two independent memory controls (composable):

    - ``chunk_size`` bounds the *peak* generation memory by processing at most that
      many events per batched call. All chunks of a bin share that bin's grid, so
      chunking leaves the *model* untouched -- it agrees with processing the whole
      bin at once to a few times 1e-13 of peak, measured on both the aligned and
      unaligned assembly paths. It is **not** bit-for-bit: XLA picks different
      reduction orderings for different batch shapes, so the same event generated in
      a batch of four and a batch of two differs in the last few bits. Nothing
      physical changes; see :func:`_check_batch_fits`.
    - ``n_chirp_mass_bins`` bounds the *buffer length* by generating heavier events
      on shorter grids. Because each bin uses a different frequency resolution,
      binning is **not** bit-identical to a single grid (see below).

    Args:
        approximant: A supported ripple approximant name.
        detector_names: Built-in LAL interferometer codes (e.g. ``"H1"``, ``"L1"``) and/or
            :class:`~gwmock_signal.detector.CustomDetector` instances, as for
            :func:`simulate_cbc_batch`.
        sampling_frequency: Sample rate in Hz.
        minimum_frequency: Low-frequency cutoff in Hz.
        parameters: Canonical catalogue parameters as struct-of-arrays (see
            :func:`simulate_cbc_batch`).
        segment_duration: Duration of every output segment, in seconds.
        start_time: GPS start of the first segment.
        end_time: GPS time the tiling must cover up to; the final segment is the
            first one whose span reaches or passes ``end_time``.
        backend: Optional configured :class:`RippleBackend`. If it pins a
            ``segment_duration`` that grid is used for every bin (binning then
            saves no *buffer* memory, though it still splits the catalogue into
            per-bin calls, and the run keeps the single-grid model).
        effects: Forwarded to :func:`simulate_cbc_batch`; all on by default. Its ``earth_rotation``
            also makes the automatic chunk size smaller, because the rotating path holds more buffers
            per detector.
        ephemeris: Forwarded to :func:`simulate_cbc_batch`.
        n_chirp_mass_bins: Number of chirp-mass groups generated separately, each on
            its own worst-case grid (lightest first), injected on top of the
            earlier bins. ``1`` (default) uses a single grid sized for the
            lowest-mass event. Binned output agrees with a single-grid run only at
            the per-event grid discretization level (a fraction of a percent in
            overlap) — the resolution the per-event path uses.
        chunk_size: Generate at most this many events per batched call (within each bin).
            Model-preserving whatever the value -- it only bounds peak memory, and agrees
            with an unchunked run to a few times 1e-13 of peak rather than bitwise. When omitted,
            a size is chosen from the device memory limit and the grid actually selected
            (see :func:`recommend_chunk_size`) — previously the default was no chunking at
            all, which is what made a large catalogue abort with a bare XLA
            out-of-memory error. Pass an explicit value to override the estimate.
        memory_fraction: Fraction of device memory an automatically chosen chunk may
            occupy. Ignored when ``chunk_size`` is given.
        align_to_output_grid: Generate every batch on the lattice defined by this function's
            own segment starts, so superposition is an exact integer-offset add. Defaults to
            ``True`` because the alternative resamples each already-projected signal a second
            time during assembly. Set ``False`` only to reproduce that older behaviour
            deliberately; it is a legacy mode, not a fallback.
        interpolate_if_offset: Forwarded to :func:`assemble_segments`.

        earth_rotation: Deprecated; ``effects=ProjectionEffects(earth_rotation=...)``.

    Returns:
        One :class:`~gwmock_signal.multichannel.stack.DetectorStrainStack` per
        segment, in time order.
    """
    effects = _resolve_effects(effects, earth_rotation=earth_rotation, caller="simulate_cbc_catalogue")
    if segment_duration <= 0:
        raise ValueError("segment_duration must be > 0")
    if end_time <= start_time:
        raise ValueError("end_time must be greater than start_time")
    if n_chirp_mass_bins < 1:
        raise ValueError("n_chirp_mass_bins must be >= 1")
    if chunk_size is not None and chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    backend = backend or RippleBackend()
    # Resolved once here purely so an unusable detector is reported before any generation. Each
    # chunk resolves again inside simulate_cbc_batch, which is cheap: a CustomDetector caches its
    # LAL detector on first use, and a built-in code is a dictionary lookup.
    _resolve_detector_specs(detector_names)
    n_segments = int(np.ceil((end_time - start_time) / segment_duration))
    segment_start_times = start_time + np.arange(n_segments) * segment_duration

    output_grid: SamplingGrid | None = None
    if align_to_output_grid:
        samples_per_segment = segment_duration * sampling_frequency
        if abs(samples_per_segment - round(samples_per_segment)) > _WHOLE_SAMPLE_TOLERANCE:
            raise ValueError(
                f"segment_duration * sampling_frequency must be a whole number of samples for the "
                f"segments to share one lattice; {segment_duration} x {sampling_frequency} = "
                f"{samples_per_segment}. Adjust one of them, or pass align_to_output_grid=False to "
                f"accept resampled superposition."
            )
        # One grid for the whole catalogue, so every chunk and every chirp-mass bin lands on the
        # same lattice and can be superposed with integer offsets. The starts are then rebuilt
        # *from integer sample indices* rather than kept as start_time + k * segment_duration:
        # over a long span the repeated float multiplication accumulates representation error,
        # so a start intended to be on the lattice can drift off it even when the spacing is a
        # whole number of samples.
        output_grid = SamplingGrid(epoch=float(start_time), sampling_frequency=sampling_frequency)
        segment_start_times = output_grid.time_of(np.arange(n_segments, dtype=np.int64) * round(samples_per_segment))

    bins = _chirp_mass_bins(parameters, n_chirp_mass_bins)
    # Every bin before the first is generated: chunks run lightest first, so an event outside the
    # ephemeris in a heavy bin would otherwise fail after the lighter bins had all been generated.
    ephemeris = SolarSystemEphemeris() if ephemeris is None else ephemeris
    for bin_indices in bins:
        _require_ephemeris_span(
            effects,
            ephemeris,
            _bin_backend(backend, parameters, bin_indices, minimum_frequency, sampling_frequency),
            {key: np.asarray(values)[bin_indices] for key, values in parameters.items()},
            minimum_frequency=minimum_frequency,
            sampling_frequency=sampling_frequency,
            output_grid=output_grid,
        )

    segments: list[DetectorStrainStack] | None = None
    for bin_indices in bins:
        # Pin the grid to this bin's worst case so every chunk of the bin shares it
        # (so chunking within the bin does not change the model). A user-pinned backend is left as-is.
        bin_backend = _bin_backend(backend, parameters, bin_indices, minimum_frequency, sampling_frequency)
        # Size the chunk from this bin's own grid: bins differ in n_samples by design, so a
        # single catalogue-wide chunk size would be wrong for all but one of them.
        effective_chunk = chunk_size
        if effective_chunk is None:
            # Plus the projection's padding, which every returned row carries; see simulate_cbc_batch.
            bin_samples = _bin_n_samples(
                bin_backend, parameters, bin_indices, minimum_frequency, sampling_frequency
            ) + 2 * edge_padding(sampling_frequency)
            effective_chunk = recommend_chunk_size(
                len(tuple(detector_names)),
                bin_samples,
                earth_rotation=effects.earth_rotation,
                memory_fraction=memory_fraction,
            )
        for chunk_indices in _count_chunks(bin_indices, effective_chunk):
            chunk_parameters = {key: np.asarray(values)[chunk_indices] for key, values in parameters.items()}
            batch = simulate_cbc_batch(
                approximant,
                detector_names,
                sampling_frequency=sampling_frequency,
                minimum_frequency=minimum_frequency,
                parameters=chunk_parameters,
                backend=bin_backend,
                effects=effects,
                ephemeris=ephemeris,
                output_grid=output_grid,
            )
            # Chain groups: inject each on top of the segments built from earlier ones.
            backgrounds = [stack.to_dict() for stack in segments] if segments is not None else None
            segments = assemble_segments(
                batch,
                segment_duration=segment_duration,
                segment_start_times=segment_start_times,
                backgrounds=backgrounds,
                interpolate_if_offset=interpolate_if_offset,
            )
    return segments if segments is not None else []


def _chirp_mass(parameters: Mapping[str, object]) -> np.ndarray:
    """Return the (detector-frame) chirp mass for every event in ``parameters``."""
    mass1 = np.asarray(_required(parameters, "detector_frame_mass_1"), dtype=float)
    mass2 = np.asarray(_required(parameters, "detector_frame_mass_2"), dtype=float)
    return (mass1 * mass2) ** 0.6 / (mass1 + mass2) ** 0.2


def _symmetric_mass_ratio(parameters: Mapping[str, object]) -> np.ndarray:
    """Return the symmetric mass ratio for every event in ``parameters``.

    Needed alongside the chirp mass because the 1PN term in the inspiral duration depends on the
    total mass, and at fixed chirp mass a more asymmetric binary is heavier and lasts longer. Sizing
    a grid from the lightest chirp mass alone therefore does not identify the worst case.
    """
    mass1 = np.asarray(_required(parameters, "detector_frame_mass_1"), dtype=float)
    mass2 = np.asarray(_required(parameters, "detector_frame_mass_2"), dtype=float)
    return mass1 * mass2 / (mass1 + mass2) ** 2


def _chirp_mass_bins(parameters: Mapping[str, object], n_bins: int) -> list[np.ndarray]:
    """Split event indices into ``n_bins`` contiguous chirp-mass groups (lightest first).

    Empty bins (when ``n_bins`` exceeds the event count) are dropped.
    """
    order = np.argsort(_chirp_mass(parameters))
    return [group for group in np.array_split(order, n_bins) if group.size > 0]


def _count_chunks(indices: np.ndarray, chunk_size: int | None) -> list[np.ndarray]:
    """Split ``indices`` into consecutive chunks of at most ``chunk_size`` (or one chunk)."""
    if chunk_size is None:
        return [indices]
    return [indices[start : start + chunk_size] for start in range(0, len(indices), chunk_size)]


def _bin_backend(
    backend: RippleBackend,
    parameters: Mapping[str, object],
    bin_indices: np.ndarray,
    minimum_frequency: float,
    sampling_frequency: float,
) -> RippleBackend:
    """Return a backend pinned to the bin's worst-case grid (or ``backend`` if already pinned)."""
    if backend.segment_duration is not None:
        return backend
    return backend.with_segment_duration(
        backend.segment_duration_for(
            _chirp_mass(parameters)[bin_indices],
            minimum_frequency,
            sampling_frequency,
            eta=_symmetric_mass_ratio(parameters)[bin_indices],
        )
    )


def _alignment(
    coa_time: np.ndarray,
    waveform_epoch: float,
    output_grid: SamplingGrid | None,
    sampling_frequency: float,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Split each event's padded start into a lattice index and the sub-sample remainder to absorb.

    Without a grid there is nothing to align to and the remainder is zero, which leaves both projection
    branches exactly as they were. Returns ``(start_index, alignment_shift)``, the shift in samples.
    """
    if output_grid is None:
        return None, np.zeros_like(coa_time)
    if output_grid.sampling_frequency != sampling_frequency:
        raise ValueError(
            f"output_grid.sampling_frequency ({output_grid.sampling_frequency}) must equal "
            f"sampling_frequency ({sampling_frequency})."
        )
    start_index, alignment_shift = output_grid.split_index(coa_time + waveform_epoch)
    # Whole samples, so the padded buffer stays on the lattice the unpadded one was put on.
    return start_index - edge_padding(sampling_frequency), alignment_shift


def _delay_model_bounds[Time: (float, np.ndarray)](padded_start: Time, span: float) -> tuple[Time, Time]:
    """Return the times an event's delay model is built over: its padded buffer, 0.1 s wider at each end."""
    return padded_start - 0.1, padded_start + span + 0.1


def _require_ephemeris_span(  # noqa: PLR0913
    effects: ProjectionEffects,
    ephemeris: SolarSystemEphemeris,
    backend: RippleBackend,
    parameters: Mapping[str, object],
    *,
    minimum_frequency: float,
    sampling_frequency: float,
    output_grid: SamplingGrid | None,
) -> None:
    """Refuse, before any waveform is generated, events whose delay models would reach outside the ephemeris.

    Each event's span is the one :func:`_event_sky` will build its model over, from the same planned
    buffer, alignment and bounds, so the check refuses exactly the events the models would.

    Raises:
        ValueError: If any event's span reaches outside the tables.
    """
    if not effects.solar_system:
        return
    n_samples = _planned_n_samples(backend, parameters, minimum_frequency, sampling_frequency)
    _, waveform_epoch = backend.coalescence_placement(n_samples, sampling_frequency)
    padding = edge_padding(sampling_frequency)
    coa_time = np.asarray(_required(parameters, "coa_time"), dtype=float)
    _, alignment_shift = _alignment(coa_time, waveform_epoch, output_grid, sampling_frequency)
    # Each step in the order simulate_cbc_batch and _event_sky take it, so the times are the same floats.
    dt = 1.0 / sampling_frequency
    padded_start = (coa_time + waveform_epoch - alignment_shift / sampling_frequency) - padding * dt
    first, last = _delay_model_bounds(padded_start, (n_samples + 2 * padding - 1) * dt)
    for table in ephemeris.tables():
        table.state(np.concatenate([first, last]))


def _planned_n_samples(
    backend: RippleBackend,
    parameters: Mapping[str, object],
    minimum_frequency: float,
    sampling_frequency: float,
) -> int:
    """Return the shared grid length the batch will allocate, before generating it.

    The batched ripple path sizes one grid from the longest inspiral present (or from a pinned
    segment duration), so the dominant term in the memory estimate is knowable in advance. That is
    what lets the preflight run before any large allocation happens.

    Every event is passed, exactly as the backend does when it generates: sizing this from a proxy
    such as the lightest chirp mass could disagree with the grid actually allocated, which would
    make the preflight estimate wrong in the direction that matters.
    """
    return int(
        backend._segment_samples(
            _chirp_mass(parameters),
            minimum_frequency,
            sampling_frequency,
            eta=_symmetric_mass_ratio(parameters),
        )
    )


def _bin_n_samples(
    backend: RippleBackend,
    parameters: Mapping[str, object],
    bin_indices: np.ndarray,
    minimum_frequency: float,
    sampling_frequency: float,
) -> int:
    """Return the grid length the bin will use, without generating any waveform.

    Needed before the batch runs so the chunk can be sized from the grid that will
    actually be allocated: bins deliberately differ in ``n_samples``, so one
    catalogue-wide chunk size would be wrong for all but one of them.
    """
    return int(
        backend._segment_samples(
            _chirp_mass(parameters)[bin_indices],
            minimum_frequency,
            sampling_frequency,
            eta=_symmetric_mass_ratio(parameters)[bin_indices],
        )
    )


def _required(parameters: Mapping[str, object], name: str) -> object:
    """Return a required batch parameter or raise a clear error."""
    if name not in parameters:
        raise ValueError(f"Missing required batch parameter: {name!r}")
    return parameters[name]
