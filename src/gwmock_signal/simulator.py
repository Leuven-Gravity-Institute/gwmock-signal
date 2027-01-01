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
"""Abstract base class and CBC concrete implementation for GW signal simulation."""

from __future__ import annotations

import json
import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from gwmock_signal.injection.core import _inject
from gwmock_signal.multichannel.stack import DetectorStrainStack
from gwmock_signal.projection.effects import ProjectionEffects
from gwmock_signal.projection.finite_arm import _fast_length
from gwmock_signal.projection.network import (
    MAX_LINEAR_SIDEREAL_SPAN_SECONDS,
    _project,
    _resolve_effects,
    use_projection_backend,
)
from gwmock_signal.projection.resampling import DEFAULT_KAISER_BETA, DEFAULT_SINC_TAPS, edge_padding
from gwmock_signal.projection.solar_system import SolarSystemEphemeris
from gwmock_signal.sampling_grid import SamplingGrid
from gwmock_signal.timeseries import TimeSeries, as_timeseries
from gwmock_signal.waveform import WaveformBackend, WaveformFactory

if TYPE_CHECKING:
    import gwpy.timeseries

    from gwmock_signal.detector import CustomDetector

logger = logging.getLogger("gwmock_signal.simulator")

_POLARIZATION_COUNT = 2
#: What a registered waveform callable returns: the package's or GWpy's series, as a pair or mapping.
type RegisteredWaveformOutput = (
    dict[str, TimeSeries | gwpy.timeseries.TimeSeries]
    | tuple[TimeSeries | gwpy.timeseries.TimeSeries, TimeSeries | gwpy.timeseries.TimeSeries]
)
type RegisteredWaveformFactory = Callable[..., RegisteredWaveformOutput] | WaveformBackend


def _json_default(obj: Any) -> Any:
    """Convert NumPy types to Python natives for JSON serialization."""
    if hasattr(obj, "tolist"):  # NumPy array
        return obj.tolist()
    if hasattr(obj, "item"):  # NumPy scalar
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _normalize_registered_waveform_output(
    result: RegisteredWaveformOutput,
) -> dict[str, TimeSeries | gwpy.timeseries.TimeSeries]:
    """Return one ``{"plus": ..., "cross": ...}`` mapping for a registered model."""
    if isinstance(result, tuple):
        if len(result) != _POLARIZATION_COUNT:
            raise TypeError("Registered waveform callables must return exactly two TimeSeries objects.")
        plus, cross = result
    elif isinstance(result, Mapping):
        try:
            plus = result["plus"]
            cross = result["cross"]
        except KeyError as exc:
            raise ValueError("Registered waveform callables must return 'plus' and 'cross' entries.") from exc
    else:
        raise TypeError("Registered waveform callables must return a ('plus', 'cross') tuple or mapping.")

    # Checked by coercing, but the objects themselves are passed on, so a model's own series are
    # what the factory returns.
    try:
        as_timeseries(plus)
        as_timeseries(cross)
    except TypeError as exc:
        raise TypeError(
            "Registered waveform callables must return gwmock_signal.TimeSeries or GWpy TimeSeries objects "
            "for both polarizations."
        ) from exc
    return {"plus": plus, "cross": cross}


def _wrap_registered_waveform_callable(
    factory: Callable[..., RegisteredWaveformOutput],
) -> Callable[..., dict[str, TimeSeries | gwpy.timeseries.TimeSeries]]:
    """Adapt one registered callable to the factory's ``{"plus", "cross"}`` contract."""

    def _call_registered_waveform(**kwargs: Any) -> dict[str, TimeSeries | gwpy.timeseries.TimeSeries]:
        return _normalize_registered_waveform_output(factory(**kwargs))

    return _call_registered_waveform


def _wrap_registered_waveform_backend(
    name: str,
    backend: WaveformBackend,
) -> Callable[..., dict[str, TimeSeries]]:
    """Expose one backend approximant through ``WaveformFactory.register_model``."""

    def _call_backend(
        *,
        waveform_model: str | None = None,
        approximant: str | None = None,
        tc: float,
        sampling_frequency: float,
        minimum_frequency: float,
        **params: Any,
    ) -> dict[str, TimeSeries]:
        for supplied_name in (waveform_model, approximant):
            if supplied_name is not None and supplied_name != name:
                raise ValueError(
                    f"Registered model {name!r} cannot be called with conflicting approximant {supplied_name!r}."
                )
        return backend.generate_td_waveform(
            approximant=name,
            tc=tc,
            sampling_frequency=sampling_frequency,
            minimum_frequency=minimum_frequency,
            **params,
        )

    return _call_backend


class GWSimulator(ABC):
    """Abstract base class for gravitational-wave signal simulators.

    Defines the stable, source-agnostic contract used across packages:
    subclasses must implement ``required_params`` and ``simulate`` and must
    return a ``DetectorStrainStack``. ``_validate_params`` is provided as a
    concrete helper.

    See ``docs/api/simulator/index.md`` for the API reference.
    """

    @property
    @abstractmethod
    def required_params(self) -> frozenset[str]:
        """Parameter keys that must be present in the params dict passed to ``simulate``."""

    def _validate_params(self, params: Mapping[str, Any]) -> None:
        """Raise ``ValueError`` naming any key in ``required_params`` missing from ``params``.

        Args:
            params: Source parameters to validate.

        Raises:
            ValueError: If any required key is absent, naming each missing key.
        """
        missing = self.required_params - set(params)
        if missing:
            raise ValueError(f"Missing required parameters: {sorted(missing)}")

    @abstractmethod
    def simulate(  # noqa: PLR0913
        self,
        params: Mapping[str, Any],
        detector_names: Sequence[str],
        background: Mapping[str, TimeSeries | gwpy.timeseries.TimeSeries] | None = None,
        *,
        sampling_frequency: float,
        minimum_frequency: float,
        effects: ProjectionEffects | None = None,
        interpolate_if_offset: bool = True,
        earth_rotation: bool | None = None,
        finite_arm_length: bool | None = None,
    ) -> DetectorStrainStack:
        """Return detector strain for one source realization as a ``DetectorStrainStack``.

        Args:
            params: Source parameters.
            detector_names: IFO codes (e.g. ``'H1'``, ``'L1'``, ``'V1'``).
            background: Optional mapping of detector name to existing background
                strain. Non-transient subclasses may use this to inject into
                pre-existing data; transient subclasses may ignore it and return
                signal-only strain directly.
            sampling_frequency: Sample rate in Hz.
            minimum_frequency: Low-frequency cutoff in Hz.
            effects: Which physical effects the projection includes, for a source projected onto
                detectors; see :class:`~gwmock_signal.projection.effects.ProjectionEffects`. ``None``
                means all of them.
            interpolate_if_offset: Optional backend-specific flag controlling
                how off-grid injections should be handled.
            earth_rotation: Deprecated; ``effects=ProjectionEffects(earth_rotation=...)``.
            finite_arm_length: Deprecated; ``effects=ProjectionEffects(finite_arm_length=...)``.

        Returns:
            ``DetectorStrainStack`` containing one aligned strain channel per
            detector in ``detector_names`` order.
        """


class TransientSimulator(GWSimulator):
    """Intermediate base class for transient GW source simulators.

    Provides the concrete ``simulate`` method that orchestrates the full
    transient injection pipeline: validation → polarizations → detector
    projection → strain injection → stacking. It also exposes
    ``register_waveform_model`` so each simulator instance can add custom
    waveform generators without poking private ``WaveformFactory`` attributes.
    Subclasses must implement ``generate_polarizations`` and ``required_params``.
    """

    #: Set by the ``__init__`` of a subclass that takes waveform models; :meth:`register_waveform_model`
    #: refuses a subclass that does not set it.
    _waveform_factory: WaveformFactory

    def polarizations_tapered(self, params: Mapping[str, Any], sampling_frequency: float) -> bool:
        """Whether the polarizations generated for *params* at *sampling_frequency* fall smoothly to zero at both ends.

        If so, the projection and the injection oversample them exactly and place them accurately up to
        Nyquist. False unless a subclass knows better; see
        :meth:`~gwmock_signal.waveform.backends.base.WaveformBackend.tapers_polarizations`.
        """
        return False

    #: Which implementation evaluates the ``earth_rotation=True`` projection, ``"numpy"`` or
    #: ``"jax"``.
    #:
    #: A class attribute rather than a ``simulate`` argument, and defaulting to the host path.
    #: Projection dominates the cost of a long transient -- measured at 97% of a single event at
    #: 1024 s and 8192 Hz across five detectors, where the device path is 2.7x faster on the same
    #: CPU -- so it is worth choosing, but it is a property of how a run is set up rather than of
    #: one call. The two agree to ~1e-10 of peak, so this is a substitution and not a different
    #: answer; see ``backend`` on
    #: :func:`~gwmock_signal.projection.network.project_polarizations_to_network`.
    #:
    #: Subclasses that accept it from their caller set the instance attribute in ``__init__`` from
    #: :func:`~gwmock_signal.projection.network.use_projection_backend`; one that does not inherits
    #: the host path, which needs no optional dependency.
    projection_backend: str = "numpy"

    #: Whether the device projection is compiled only for a few fixed lengths, the polarizations padded
    #: with zeros to the next one; see ``fixed_lengths`` on :func:`~gwmock_signal.projection.network._project`.
    #: For a simulator whose events come in many lengths, each of which would otherwise compile its own
    #: kernel. Off unless a subclass turns it on: it pads every event, and a source whose events share a
    #: length gains nothing for that.
    fixed_device_lengths: bool = False

    #: The Earth and Sun tables the solar-system delays are computed from; the LALPulsar DE405 tables
    #: unless a subclass is given others.
    ephemeris: SolarSystemEphemeris = SolarSystemEphemeris()

    def generate_window_polarizations(
        self,
        params: Mapping[str, Any],
        sampling_frequency: float,
        minimum_frequency: float,
        window: tuple[float, float],
    ) -> tuple[TimeSeries, TimeSeries]:
        """Return the polarizations over one GPS time window; see ``window`` on :meth:`simulate`.

        Raises:
            NotImplementedError: Unless a subclass generates windows.
        """
        raise NotImplementedError(f"{type(self).__name__} does not generate time windows")

    def _content_start(
        self, params: Mapping[str, Any], sampling_frequency: float, minimum_frequency: float
    ) -> float | None:
        """GPS time the content of the polarizations begins; ``None``, their buffer's start, unless a subclass knows better."""
        del params, sampling_frequency, minimum_frequency
        return None

    def _project_in_blocks(  # noqa: PLR0913 - the projection's settings, named at its two call sites
        self,
        *,
        span: tuple[float, float],
        content_start: float | None,
        piece: Callable[[float, int, int], tuple[TimeSeries, TimeSeries]],
        lattice: float,
        sampling_frequency: float,
        detector_names: Sequence[str | CustomDetector],
        params: Mapping[str, Any],
        effects: ProjectionEffects,
        output_grid: SamplingGrid | None,
    ) -> dict[str, TimeSeries]:
        """Project the part of a signal over *span* in blocks of at most :data:`MAX_PROJECTION_BLOCK_SAMPLES` samples.

        The rotating projection holds per-sample intermediates for its whole input, up to about 1.3 kB a sample
        with every effect on, so a signal hours long cannot be projected in one call. Each
        block is projected from its own piece of the polarizations: the block, the projection's margins
        (:meth:`window_padding`) and a raised-cosine taper to zero beyond them, so the piece is projected as a
        whole tapered signal is and the taper never reaches the samples the block keeps. A block is no longer
        than *span*, nor than lets its piece fit the rotating projection's
        :data:`~gwmock_signal.projection.network.MAX_LINEAR_SIDEREAL_SPAN_SECONDS`. Every piece of one call has
        the same length, so a compiled device kernel serves them all. ``piece(start, n, n_left)`` returns the
        polarizations' ``n`` samples from GPS ``start``, of the ``n_left`` that this and the later pieces read.

        The strain before *content_start*, where the polarizations' content begins, is zero: what the buffer holds
        there is padding. The blocks start at that time, less the projection's padding and what the solar-system delay
        can bring forward (:meth:`_solar_residual`). A block whose content allows
        it is projected at a reduced sampling rate (:func:`_project_at_reduced_rate`).

        The blocks lie on the lattice through *lattice* (the output grid's epoch, else the signal's), and the
        result is their samples from the lattice point at or before ``span[0]`` to the one at or after
        ``span[1]``, on ``output_grid`` when that is given.
        """
        fs = float(sampling_frequency)
        first = math.floor((span[0] - lattice) * fs + 1e-9)
        last = math.ceil((span[1] - lattice) * fs - 1e-9)
        padding = self.window_padding(params, span, fs)
        margin = math.ceil((padding + _WINDOW_TAPER_SECONDS) * fs)
        # No longer than the span, so a short window projects only what it returns, and short enough that a piece,
        # with its margins and the interpolation padding the projection adds at each end, stays within the rotating
        # projection's span (a concern at low sample rates).
        edge = math.ceil(edge_padding(fs, DEFAULT_SINC_TAPS, DEFAULT_KAISER_BETA))
        delay = max(padding - _KERNEL_PADDING_SECONDS - edge / fs, 0.0)  # what the padding holds for the solar system
        block = min(
            MAX_PROJECTION_BLOCK_SAMPLES,
            last - first,
            math.floor(MAX_LINEAR_SIDEREAL_SPAN_SECONDS * fs) - 2 * (margin + edge),
        )
        if block <= 0:
            raise ValueError(
                f"the projection's margins ({(margin + edge) / fs:.0f} s each) leave no room for a block within "
                f"{MAX_LINEAR_SIDEREAL_SPAN_SECONDS:.0f} s"
            )
        grid = output_grid if output_grid is not None else SamplingGrid(lattice, fs)
        begin = first
        if content_start is not None:
            content = content_start - self._solar_residual(params, content_start)
            begin = min(max(first, math.floor((content - lattice) * fs + 1e-9) - edge), last)
        names = [name if isinstance(name, str) else name.name for name in detector_names]
        blocks: dict[str, list[np.ndarray]] = {name: [np.zeros(begin - first)] for name in names}

        def project(
            plus: TimeSeries, cross: TimeSeries, grid: SamplingGrid, fixed_lengths: bool
        ) -> dict[str, TimeSeries]:
            return _project(
                {"plus": plus, "cross": cross},
                detector_names,
                right_ascension=params["right_ascension"],
                declination=params["declination"],
                polarization_angle=params["polarization_angle"],
                effects=effects,
                backend=self.projection_backend,
                sinc_taps=DEFAULT_SINC_TAPS,
                kaiser_beta=DEFAULT_KAISER_BETA,
                tapered=True,
                ephemeris=self.ephemeris,
                reference_time=self.timing_reference(params),
                output_grid=grid,
                fixed_lengths=fixed_lengths,
            )

        starts = range(begin, last, block)
        for number, start_index in enumerate(starts):
            start = lattice + start_index / fs
            n_left = (len(starts) - number) * block + 2 * margin
            hp, hc = piece(start - margin / fs, block + 2 * margin, n_left)
            hp, hc = _taper_ends(hp, _WINDOW_TAPER_SECONDS), _taper_ends(hc, _WINDOW_TAPER_SECONDS)
            projected = _project_at_reduced_rate(hp, hc, project=project, grid=grid, margin=margin, delay=delay)
            if projected is None:
                projected = project(hp, hc, grid, self.fixed_device_lengths)
            for name, series in projected.items():
                offset = round((start - float(series.t0)) * fs)
                blocks[name].append(np.asarray(series.data)[offset : offset + block])
        return {
            name: TimeSeries(np.concatenate(parts)[: last - first], t0=lattice + first / fs, sample_rate=fs, name=name)
            for name, parts in blocks.items()
        }

    def window_padding(
        self, params: Mapping[str, Any], window: tuple[float, float], sampling_frequency: float
    ) -> float:
        """Seconds of polarizations generated beyond each end of *window* for the projection.

        The projection reads its interpolation kernel's half-width and the geocentre-to-detector delay
        past each end (:func:`~gwmock_signal.projection.resampling.edge_padding`), the finite-arm response a
        further kernel and an arm's light time, and the solar-system delay what is left of it once its value
        and rate at :meth:`timing_reference` are absorbed: half the Earth's orbital acceleration over c
        times the squared distance from that time, at most 1e-11 s per s^2. One second covers the kernel and
        arm terms at any rate this package runs at.
        """
        reference = self.timing_reference(params)
        furthest = max(window, key=lambda time: abs(time - reference))
        return (
            _KERNEL_PADDING_SECONDS
            + edge_padding(sampling_frequency, DEFAULT_SINC_TAPS, DEFAULT_KAISER_BETA) / float(sampling_frequency)
            + self._solar_residual(params, furthest)
        )

    def _solar_residual(self, params: Mapping[str, Any], time: float) -> float:
        """The most seconds the solar-system delay at GPS *time* can differ from what :meth:`timing_reference` absorbs."""
        return _SOLAR_RESIDUAL_PER_SECOND_SQUARED * (time - self.timing_reference(params)) ** 2

    def timing_reference(self, params: Mapping[str, Any]) -> float:
        """Return the GPS time at which this source's solar-system delay is absorbed.

        The delay's value and rate there are taken out, so this time keeps its meaning at the geocentre:
        a compact binary's coalescence, ``coa_time``. A subclass whose signal is placed by another time
        overrides this.
        """
        return float(params["coa_time"])

    @abstractmethod
    def generate_polarizations(
        self,
        params: Mapping[str, Any],
        sampling_frequency: float,
        minimum_frequency: float,
    ) -> tuple[TimeSeries | gwpy.timeseries.TimeSeries, TimeSeries | gwpy.timeseries.TimeSeries]:
        """Generate plus and cross polarization time series.

        Args:
            params: Source parameters.
            sampling_frequency: Sample rate in Hz.
            minimum_frequency: Low-frequency cutoff in Hz.

        Returns:
            Tuple of ``(hp, hc)`` time series, each the package's or GWpy's.
        """

    def register_waveform_model(
        self,
        name: str,
        factory: RegisteredWaveformFactory,
    ) -> None:
        """Register a one-shot waveform generator under ``name`` for this instance.

        Re-registering the same name with an equal factory is a no-op. Reusing
        the name for a different factory raises ``ValueError``.

        Args:
            name: Waveform model name used later as ``waveform_model``.
            factory: Callable returning either ``(plus, cross)`` or a
                ``{"plus": ..., "cross": ...}`` mapping, or a ``WaveformBackend``
                whose ``generate_td_waveform`` method should serve that name.
        """
        if not hasattr(self, "_waveform_factory"):
            raise AttributeError(
                "TransientSimulator subclasses must initialize _waveform_factory before registering waveform models."
            )

        registered_factories = vars(self).setdefault("_registered_waveform_models", {})
        if name in registered_factories:
            if registered_factories[name] == factory:
                return
            raise ValueError(f"Waveform model {name!r} is already registered for this simulator instance.")

        try:
            self._waveform_factory.get_model(name)
        except ValueError:
            pass
        else:
            raise ValueError(f"Waveform model {name!r} is already registered for this simulator instance.")

        if not isinstance(factory, WaveformBackend) and not callable(factory):
            raise TypeError(f"Waveform model {name!r} must be registered with a callable or WaveformBackend.")

        wrapped_factory = (
            _wrap_registered_waveform_backend(name, factory)
            if isinstance(factory, WaveformBackend)
            else _wrap_registered_waveform_callable(factory)
        )
        self._waveform_factory.register_model(name, wrapped_factory)
        registered_factories[name] = factory

    def simulate(  # noqa: PLR0913
        self,
        params: Mapping[str, Any],
        detector_names: Sequence[str | CustomDetector],
        background: Mapping[str, TimeSeries | gwpy.timeseries.TimeSeries] | None = None,
        *,
        sampling_frequency: float,
        minimum_frequency: float,
        effects: ProjectionEffects | None = None,
        interpolate_if_offset: bool = True,
        earth_rotation: bool | None = None,
        finite_arm_length: bool | None = None,
        output_grid: SamplingGrid | None = None,
        window: tuple[float, float] | None = None,
    ) -> DetectorStrainStack:
        """Run the full injection pipeline and return a ``DetectorStrainStack``.

        Calls ``_validate_params`` and ``generate_polarizations``, projects the polarizations
        onto the network and injects them into the background, as
        ``project_polarizations_to_network`` and ``inject_strain`` do, then assembles the
        result into a ``DetectorStrainStack``.

        Args:
            params: Source parameters; must contain all ``required_params`` keys
                plus ``right_ascension``, ``declination``, and ``polarization_angle``
                for antenna-response projection.
            detector_names: IFO codes (e.g. ``'H1'``, ``'L1'``, ``'V1'``).
            background: Optional mapping of detector name to background
                ``TimeSeries`` (e.g. noise or zeros), the package's or GWpy's. If omitted, the projected
                detector response is returned directly on the waveform time grid, or on
                ``output_grid`` when that is given, extended at each
                end by the padding that keeps the geocentre-to-detector delay from pushing signal
                out of the buffer; see
                :func:`~gwmock_signal.projection.network.project_polarizations_to_network`.
            sampling_frequency: Sample rate in Hz.
            minimum_frequency: Low-frequency cutoff in Hz.
            effects: Which physical effects the projection includes; see
                :class:`~gwmock_signal.projection.effects.ProjectionEffects`. ``None``, the default,
                means all of them. The solar-system delays are absorbed at
                :meth:`timing_reference`, and use the tables in :attr:`ephemeris`.
            interpolate_if_offset: If ``True``, interpolate the injection
                when its start is not on a target sample boundary.
            earth_rotation: Deprecated; ``effects=ProjectionEffects(earth_rotation=...)``. Overrides
                that field when given.
            finite_arm_length: Deprecated; ``effects=ProjectionEffects(finite_arm_length=...)``. Overrides
                that field when given.
            window: GPS start and end of the only part of the signal wanted, for a source too long to
                generate whole (:meth:`generate_window_polarizations`, :meth:`CBCSimulator.needs_window`):
                the polarizations are generated for the window and the projection's margins only, projected
                with the solar-system delays absorbed at :meth:`timing_reference` as for the whole signal,
                in blocks of at most :data:`MAX_PROJECTION_BLOCK_SAMPLES`, and are zero before the signal's
                content begins. The strain returned runs from the sample
                at or before the window's start to the one at or after its end, on ``output_grid`` when that
                is given and on the lattice through the window's start otherwise. ``None``, the default,
                generates and returns the whole signal.
            output_grid: A lattice for the projected strain, such as the segment it will be added to;
                see :func:`~gwmock_signal.projection.network.project_polarizations_to_network`. Without
                ``background``, the returned strain then starts on it, so it is added to that segment
                without being resampled again.

        Returns:
            ``DetectorStrainStack`` containing the simulated strain for each
            detector in ``detector_names`` order.

        Note:
            With ``earth_rotation`` on, a signal generated whole whose buffer is longer than
            :data:`MAX_PROJECTION_BLOCK_SAMPLES` is projected in blocks of that length, from where its
            content begins (:meth:`~gwmock_signal.waveform.backends.lal.LALSimulationBackend.signal_start_duration`)
            to the buffer's end: the padding before the content is not projected, so the returned strain
            starts later than the polarizations' buffer and can be much shorter. A shorter buffer, or any
            buffer with ``earth_rotation`` off, is projected in one call.

            A block, of a whole signal or of a window, with no content near the Nyquist frequency is projected at a
            reduced sampling rate and interpolated back, when what that rate cannot carry is below
            :data:`REDUCED_RATE_TOLERANCE` of the polarizations' peak in the block.

            A window's polarizations are generated in one call for each :data:`MAX_WINDOW_PIECE_SAMPLES` samples or
            fewer, whatever the number of blocks they are projected in.

        Note:
            Which implementation projects is read from :attr:`projection_backend`, not taken
            here: it is a property of how the simulator was set up, and the two implementations
            agree to ~1e-10 of peak, so it is not a per-call decision about the answer.
        """
        self._validate_params(params)
        params = _with_mode_array_read(params)

        # Validate projection keys before direct params[...] access.
        # _validate_params only checks subclass-defined required_params. Non-CBC subclasses can pass validation and then fail mid-pipeline with KeyError.
        projection_keys = {"right_ascension", "declination", "polarization_angle"}
        missing_projection = projection_keys - set(params)
        if missing_projection:
            raise ValueError(f"Missing required parameters: {sorted(missing_projection)}")

        # Normalise detector entries so dict lookups use plain string keys.
        # An object without a name stays as it is, for the projection to refuse.
        given: Sequence[Any] = detector_names
        str_names: list[str] = [d if isinstance(d, str) else getattr(d, "name", d) for d in given]

        resolved_effects = _resolve_effects(
            effects,
            earth_rotation=earth_rotation,
            finite_arm_length=finite_arm_length,
            caller=f"{type(self).__name__}.simulate",
        )
        if window is not None and not float(window[1]) > float(window[0]):
            raise ValueError(f"empty window {window}")
        if window is not None and not resolved_effects.earth_rotation:
            # The fixed-antenna projection evaluates the response at a time it reads from the buffer, which a window
            # would move; a signal long enough to need windows rotates with the Earth anyway.
            raise ValueError("a time window is projected with earth_rotation on only")
        project = {
            "detector_names": detector_names,
            "params": params,
            "effects": resolved_effects,
            "output_grid": output_grid,
        }
        if window is None:
            hp, hc = self.generate_polarizations(params, sampling_frequency, minimum_frequency)
            tapered = self.polarizations_tapered(params, sampling_frequency)
            if resolved_effects.earth_rotation and _sample_count(hp) > MAX_PROJECTION_BLOCK_SAMPLES:
                # Too long to project in one call within bounded memory: in blocks, each from its slice of the
                # polarizations. The span is the projection's: from where the waveform's content begins (the
                # buffer before it is padding to a transform length, more than half of a long buffer) to the
                # buffer's end, and the projection's padding on both sides; and what the solar-system delay can
                # bring the content forward.
                hp, hc = as_timeseries(hp), as_timeseries(hc)
                _check_polarization_pair(hp, hc)
                edge = edge_padding(sampling_frequency, DEFAULT_SINC_TAPS, DEFAULT_KAISER_BETA) / float(
                    sampling_frequency
                )
                end = float(hp.t0) + hp.n_samples / float(hp.sample_rate)
                content_start = self._content_start(params, sampling_frequency, minimum_frequency)
                content_start = float(hp.t0) if content_start is None else max(float(hp.t0), content_start)
                projected = self._project_in_blocks(
                    span=(content_start - self._solar_residual(params, content_start) - edge, end + edge),
                    content_start=None,  # the span starts there
                    piece=lambda start, n, _: (_slice(hp, start, n), _slice(hc, start, n)),
                    lattice=output_grid.epoch if output_grid is not None else float(hp.t0),
                    sampling_frequency=sampling_frequency,
                    **project,
                )
                tapered = False  # a crop of the projection: its ends are not tapered to zero
            else:
                projected = _project(
                    {"plus": hp, "cross": hc},
                    detector_names,
                    right_ascension=params["right_ascension"],
                    declination=params["declination"],
                    polarization_angle=params["polarization_angle"],
                    effects=resolved_effects,
                    backend=self.projection_backend,
                    sinc_taps=DEFAULT_SINC_TAPS,
                    kaiser_beta=DEFAULT_KAISER_BETA,
                    tapered=tapered,
                    ephemeris=self.ephemeris,
                    reference_time=self.timing_reference(params),
                    output_grid=output_grid,
                    fixed_lengths=self.fixed_device_lengths,
                )
        else:
            projected = self._project_in_blocks(
                span=(float(window[0]), float(window[1])),
                content_start=self._content_start(params, sampling_frequency, minimum_frequency),
                piece=_WindowPieces(
                    lambda window: self.generate_window_polarizations(
                        params, sampling_frequency, minimum_frequency, window
                    ),
                    sampling_frequency,
                    merger=self.timing_reference(params),
                ),
                lattice=output_grid.epoch if output_grid is not None else float(window[0]),
                sampling_frequency=sampling_frequency,
                **project,
            )
            tapered = False  # a window can cut through the signal, so its ends are not tapered to zero
        if background is None:
            return DetectorStrainStack.from_mapping(str_names, projected)
        backgrounds = {name: as_timeseries(background[name]) for name in str_names}
        injected = {
            name: _inject(
                backgrounds[name],
                projected[name],
                interpolate_if_offset=interpolate_if_offset,
                tapered=tapered,
                # Built on `output_grid`, so on a background on that same lattice any fraction in its
                # offset is the rounding of its timestamps (up to half a float64 step: at 4000 Hz, 2.4e-4 of a sample at GPS 1e9), not a
                # shift: it is added by whole samples. A background on another lattice is placed as before.
                on_grid=output_grid is not None
                and backgrounds[name].sample_rate == output_grid.sampling_frequency
                and bool(output_grid.is_on_lattice(backgrounds[name].t0)),
            )
            for name in str_names
        }
        return DetectorStrainStack.from_mapping(str_names, injected)


#: Parameters the *projection* consumes, which the waveform backend must never be handed.
#:
#: One definition, because two code paths need the same answer: generation, and
#: :meth:`CBCSimulator.pre_coalescence_duration`, which must be callable with exactly the mapping
#: generation takes. They were filtered in one place and not the other, so a caller passing a
#: complete CBC mapping got a `ValueError` about unsupported LAL parameters from the duration query
#: while generation accepted the same input -- the query being unusable by its only intended caller.
_PROJECTION_ONLY_PARAMETERS = frozenset({"right_ascension", "declination", "polarization_angle", "coa_time"})


#: Seconds over which a window's polarizations are tapered to zero beyond the projection's margins; see
#: ``window`` on :meth:`TransientSimulator.simulate`. A raised cosine this long spreads the spectrum by
#: ~1 / (2 s), so only content within half a hertz of Nyquist could leak past it.
_WINDOW_TAPER_SECONDS = 2.0


#: Seconds of a window's padding for the finite-arm response, a further kernel and an arm's light time, and for the
#: wider kernels of a reduced rate: at the lowest, 256 Hz, the two kernels reach 0.6 s.
_KERNEL_PADDING_SECONDS = 1.0


def _taper_ends(series: TimeSeries, seconds: float) -> TimeSeries:
    """Return *series* multiplied by a raised cosine rising over its first *seconds* and falling over its last."""
    n = series.n_samples
    width = min(round(seconds * float(series.sample_rate)), n // 2)
    window = np.ones(n)
    if width > 0:
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(width) + 0.5) / width)
        window[:width] = ramp
        window[n - width :] = ramp[::-1]
    return series.with_data(np.asarray(series.data) * window)


def _check_polarization_pair(hp: TimeSeries, hc: TimeSeries) -> None:
    """Refuse plus and cross polarizations that are not one-dimensional or do not share one length, rate and epoch.

    The block path slices both to the same pieces, zero beyond their ends, so a mismatched pair the one-call
    projection rejects would otherwise be projected.
    """
    for name, series in (("plus", hp), ("cross", hc)):
        if np.ndim(series.data) != 1:
            raise ValueError(f"the {name} polarization must be one-dimensional, got shape {np.shape(series.data)}")
    if (
        hp.n_samples != hc.n_samples
        or float(hp.sample_rate) != float(hc.sample_rate)
        or not math.isclose(float(hp.t0), float(hc.t0), rel_tol=0.0, abs_tol=1e-9)
    ):
        raise ValueError(
            "plus and cross polarizations must share length, sample rate and t0; got "
            f"{hp.n_samples} and {hc.n_samples} samples at {float(hp.sample_rate)} and {float(hc.sample_rate)} Hz "
            f"from {float(hp.t0)} and {float(hc.t0)}"
        )


def _sample_count(series: TimeSeries | gwpy.timeseries.TimeSeries) -> int:
    """Return the number of samples in *series*, the package's ``TimeSeries`` or GWpy's."""
    return series.n_samples if isinstance(series, TimeSeries) else len(series)


def _slice(series: TimeSeries, start: float, n: int) -> TimeSeries:
    """Return *n* samples of *series* from the sample at or before GPS *start*, zero beyond its ends."""
    fs = float(series.sample_rate)
    first = math.floor((start - float(series.t0)) * fs + 1e-9)
    data = np.asarray(series.data)
    out = np.zeros(n)
    lo, hi = max(first, 0), min(first + n, data.size)
    if hi > lo:
        out[lo - first : hi - first] = data[lo:hi]
    return TimeSeries(out, t0=float(series.t0) + first / fs, sample_rate=fs)


#: The most samples one call of the rotating projection is given: a signal longer than this is projected in
#: blocks (:meth:`TransientSimulator.simulate`). With every effect on, the device projection holds about
#: 0.3 kB a sample on a CPU and 1.3 kB on an accelerator, so a block costs up to about 3 GB; at 8192 Hz it is 256 s.
MAX_PROJECTION_BLOCK_SAMPLES = 2**21


#: The most samples of a window whose polarizations are generated in one call and kept while its blocks are
#: projected: 2048 s at 8192 Hz, 0.3 GB. A call costs a light binary's window seconds whatever its length, since
#: the margins its frequency resolution needs are longer than a block.
MAX_WINDOW_PIECE_SAMPLES = 2**24


#: Seconds before a binary's coalescence at which a generated stretch of a window ends and the next one starts. A stretch
#: that reaches the merger costs a transform at the full bandwidth over its whole length, and holds traces of the cut at
#: the Nyquist frequency that make its blocks need the full rate. The LAL backend generates a margin beyond a stretch for
#: its frequency resolution, longer for a heavier binary and for an earlier end. From 2.5 Hz the latest end whose margin
#: stops short of the merger, its ringdown and taper included, is 179 s before the coalescence at 8 + 6.4 solar masses and
#: 296 s at 22 + 17.6, about the heaviest binary with a buffer above :data:`MAX_WHOLE_SIGNAL_SECONDS`. For a heavier
#: one, or a lower cutoff, the split may only cost time.
_MERGER_STRETCH_SECONDS = 320.0


#: The longest signal, with the projection's padding, that is generated whole although windows are available, in seconds,
#: and the shortest windows it is worth generating a longer one in; see :meth:`CBCSimulator.needs_window`. A window
#: costs a second or more whatever its length, and the cost of the whole waveform grows with its buffer. The LAL
#: backend's buffers hold a power of two of samples: at 8192 Hz one of 4096 s is cheaper whole, one of 8192 s in windows.
MAX_WHOLE_SIGNAL_SECONDS = 7200.0
MIN_WINDOW_SECONDS = 256.0


#: The sampling rates a block is projected at when its content allows it, tried in this order, in Hz. Only those
#: that divide the signal's own rate are used. At 256 Hz a block already costs less to project than to transform, so
#: a lower rate would gain nothing. The projection's margins hold its kernel at each.
_REDUCED_RATES_HZ = (256.0, 1024.0)


#: The largest sample of the polarizations' content above a reduced rate's Nyquist frequency, relative to the
#: polarizations' peak in the block (its margins left out), for which a block is projected at that rate. Every
#: detector's strain is then within twice this of the full-rate projection, relative to the same peak, except where the
#: solar-system tables' expansion steps between entries (up to 5e-8 s of delay,
#: :mod:`~gwmock_signal.projection.solar_system`): the reduced rate rounds the step off.
REDUCED_RATE_TOLERANCE = 1e-8

#: How much louder than the block its margins may be, as a ratio of the polarizations' peaks, for a reduced rate to be
#: used. The projection's kernel errs in proportion to what it reads (3e-9 of it at a reduced rate), and it reads the
#: margins, so beside a much louder signal that error would be large for the block.
_LOUDEST_MARGIN = 2.0


def _project_at_reduced_rate(  # noqa: PLR0913 - the block and how it is projected, from one call site
    hp: TimeSeries,
    hc: TimeSeries,
    *,
    project: Callable[[TimeSeries, TimeSeries, SamplingGrid, bool], dict[str, TimeSeries]],
    grid: SamplingGrid,
    margin: int,
    delay: float,
) -> dict[str, TimeSeries] | None:
    """Project polarizations that fall to zero at both ends at the lowest of :data:`_REDUCED_RATES_HZ` that carries them.

    Hours before its merger a light binary holds nothing above a few tens of hertz, and the projection costs the
    same for every sample. Being zero at both ends, the polarizations are reduced exactly by cutting their
    spectrum at the reduced rate's Nyquist frequency, projected onto every ``n``-th point of *grid*, and interpolated
    back onto *grid* by extending the strain's spectrum with zeros.

    What is cut is transformed back, over the samples the caller keeps and all that the projection reads beyond them
    (*delay*, and its kernels' reach), and compared with the peak of the samples kept. The tapers nearer the ends have a
    wider spectrum and are discarded. Beside margins more than :data:`_LOUDEST_MARGIN` times as loud, no reduced rate
    is used.

    Args:
        hp: Plus polarization.
        hc: Cross polarization, on the same samples.
        project: Projects ``(plus, cross, grid, fixed_lengths)``.
        grid: The lattice of the strain, at the polarizations' rate.
        margin: Samples at each end of the polarizations that the caller discards from the strain.
        delay: The longest timing delay, in seconds, by which the projection reads the polarizations away from a
            sample's own time, the detector's distance from the geocentre left out.

    Returns:
        Each detector's strain at the full rate, or ``None`` if every reduced rate would leave out more than
        :data:`REDUCED_RATE_TOLERANCE` of the polarizations' peak in the block, or the margins are too loud.
    """
    fs = float(hp.sample_rate)
    data = np.stack([np.asarray(hp.data, dtype=float), np.asarray(hc.data, dtype=float)])
    n = data.shape[1]
    peak = np.max(np.abs(data[:, margin : n - margin]))
    if np.max(np.abs(data)) > _LOUDEST_MARGIN * peak:
        return None
    for rate in _REDUCED_RATES_HZ:
        if rate >= fs or fs % rate:
            continue
        factor = round(fs / rate)
        n_low = 2 * _fast_length(math.ceil(n / (2 * factor)))
        spectrum = np.fft.rfft(data, n_low * factor)
        kept = spectrum[:, : n_low // 2].copy()  # the reduced rate's Nyquist bin is cut too
        spectrum[:, : n_low // 2] = 0.0
        # A kernel and the Earth's radius for the delays, and once more for the finite arms.
        reach = math.ceil(2 * edge_padding(rate, DEFAULT_SINC_TAPS, DEFAULT_KAISER_BETA) * factor + delay * fs)
        inner = slice(max(margin - reach, 0), n - max(margin - reach, 0))
        cut = np.fft.irfft(spectrum, n_low * factor)[:, inner]
        if not np.max(np.abs(cut)) <= REDUCED_RATE_TOLERANCE * peak:
            continue
        low = np.fft.irfft(kept, n_low) / factor
        projected = project(
            TimeSeries(low[0], t0=float(hp.t0), sample_rate=rate),
            TimeSeries(low[1], t0=float(hc.t0), sample_rate=rate),
            SamplingGrid(grid.epoch, rate),
            True,  # the margin, and so the length, differs from one signal to the next
        )
        # A delay of seconds moves the signal past an end of the array, so its tapers no longer end the strain. Only
        # what the caller discards is tapered.
        taper = min(_WINDOW_TAPER_SECONDS, margin / fs)
        return {name: _interpolated(_taper_ends(series, taper), factor) for name, series in projected.items()}
    return None


def _interpolated(series: TimeSeries, factor: int) -> TimeSeries:
    """Return *series*, which falls to zero at both ends, at *factor* times its rate, by extending its spectrum with zeros."""
    data = np.asarray(series.data)
    n = 2 * _fast_length(math.ceil(data.size / 2))
    spectrum = np.fft.rfft(data, n)
    spectrum[-1] /= 2.0  # the Nyquist bin of an even length stands for both signs of its frequency
    fine = np.fft.irfft(spectrum, n * factor)[: data.size * factor] * factor
    return TimeSeries(fine, t0=float(series.t0), sample_rate=float(series.sample_rate) * factor, name=series.name)


class _WindowPieces:
    """The pieces of a window's polarizations, cut from as few generated stretches as :data:`MAX_WINDOW_PIECE_SAMPLES` allows.

    A stretch also ends :data:`_MERGER_STRETCH_SECONDS` before *merger*, unless its first piece reaches further: a
    stretch with the merger is generated at the full bandwidth over its whole length.
    """

    def __init__(
        self,
        generate: Callable[[tuple[float, float]], tuple[TimeSeries, TimeSeries]],
        sampling_frequency: float,
        *,
        merger: float,
    ) -> None:
        self._generate = generate
        self._quiet_end = merger - _MERGER_STRETCH_SECONDS
        self._fs = float(sampling_frequency)
        self._held: tuple[TimeSeries, TimeSeries] | None = None

    def __call__(self, start: float, n: int, n_left: int) -> tuple[TimeSeries, TimeSeries]:
        """Return *n* samples from GPS *start*, of the *n_left* that this and the later pieces read."""
        if self._held is None or self._index(start) + n > self._held[0].n_samples:
            length = max(min(n_left, MAX_WINDOW_PIECE_SAMPLES), n)
            before_merger = math.floor((self._quiet_end - start) * self._fs)
            if n <= before_merger < length:
                length = before_merger
            self._held = self._generate((start, start + length / self._fs))
        first = self._index(start)
        return tuple(  # type: ignore[return-value]
            TimeSeries(np.asarray(series.data)[first : first + n], t0=start, sample_rate=self._fs)
            for series in self._held
        )

    def _index(self, start: float) -> int:
        """Return the sample of the held stretch at GPS *start*, a whole number of samples from its first."""
        return round((start - float(self._held[0].t0)) * self._fs)  # type: ignore[index]


#: Bound on the solar-system delay left once its value and rate at the reference time are absorbed, per
#: second squared from that time: half the Earth's orbital acceleration (5.9e-3 m/s^2) over c is 9.9e-12.
_SOLAR_RESIDUAL_PER_SECOND_SQUARED = 1.0e-11


@overload
def _projected_duration(buffer_duration: float, sampling_frequency: float) -> float: ...


@overload
def _projected_duration(buffer_duration: float | None, sampling_frequency: float) -> float | None: ...


def _projected_duration(buffer_duration: float | None, sampling_frequency: float) -> float | None:
    """Extend a polarization-buffer duration by the padding projection adds at that end.

    :meth:`TransientSimulator.simulate` projects with the default kernel, which pads the
    polarizations by :func:`~gwmock_signal.projection.resampling.edge_padding` samples at each end so
    the geocentre-to-detector delay cannot push signal out of the buffer. The projected strain a
    caller places therefore starts that much earlier and ends that much later than the waveform
    backend's buffer, and a placement query answering for the buffer alone would let a segment
    boundary crop the difference. ``None`` stays ``None``: unknown plus a constant is still unknown.
    """
    if buffer_duration is None:
        return None
    return float(buffer_duration) + edge_padding(sampling_frequency, DEFAULT_SINC_TAPS, DEFAULT_KAISER_BETA) / float(
        sampling_frequency
    )


def _with_mode_array_read(params: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return *params* with a ``ModeArray`` given as a one-shot iterable read into a tuple, the caller's mapping intact.

    One simulation reads the parameters several times (generation, the content's start, each block's
    window); an iterator would be empty after the first, and the later reads would fall back to the default
    harmonics.
    """
    arguments = params.get("waveform_arguments")
    if not isinstance(arguments, Mapping):
        return params
    modes = arguments.get("ModeArray")
    if modes is None or isinstance(modes, (tuple, list)):
        return params
    try:
        pairs = tuple((int(ell), int(m)) for ell, m in modes)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ModeArray must be an iterable of (l, m) pairs, got {modes!r}") from exc
    return {**params, "waveform_arguments": {**arguments, "ModeArray": pairs}}


def _waveform_parameters(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return *params* without the keys the projection owns, which the backend rejects."""
    return {key: value for key, value in params.items() if key not in _PROJECTION_ONLY_PARAMETERS}


class CBCSimulator(TransientSimulator):
    """Compact binary coalescence simulator backed by ``WaveformFactory``.

    Generates time-domain polarizations via a pluggable waveform backend,
    projects them onto the requested detectors, and injects them into background
    strain. ``waveform_model`` is a CBC concern and is supplied at construction
    time, keeping the base-class ``simulate`` interface source-agnostic.

    The public interface accepts **gwmock-pop canonical parameter names**
    (e.g. ``detector_frame_mass_1``, ``coa_time``, ``polarization_angle``).
    Backend-specific translation is handled internally and is invisible to callers.

    Args:
        waveform_model: Time-domain approximant name or any model
            registered with ``WaveformFactory`` (e.g. ``'IMRPhenomD'``).
        waveform_backend: Optional waveform backend instance. Defaults to
            ``LALSimulationBackend`` through ``WaveformFactory``.
        projection_backend: Which implementation projects the polarizations onto the network,
            ``"numpy"`` (the default) or ``"jax"``.
    """

    #: Minimum parameter keys required by the CBC pipeline (gwmock-pop canonical names).
    _REQUIRED: frozenset[str] = frozenset(
        {
            "detector_frame_mass_1",
            "detector_frame_mass_2",
            "coa_time",
            "distance",
            "inclination",
            "right_ascension",
            "declination",
            "polarization_angle",
        }
    )

    def __init__(
        self,
        waveform_model: str,
        waveform_backend: WaveformBackend | None = None,
        *,
        projection_backend: str = "numpy",
        ephemeris: SolarSystemEphemeris | None = None,
    ) -> None:
        """Initialise with the waveform model name.

        Args:
            waveform_model: Time-domain approximant name or any model
                registered with ``WaveformFactory``.
            waveform_backend: Optional waveform backend instance.
            projection_backend: Which implementation evaluates the ``earth_rotation=True``
                projection, ``"numpy"`` (the default) or ``"jax"``. The host path stays the
                default here, unlike on the continuous-wave simulator: a compact binary can be
                generated with LAL alone, so defaulting to the device path would make JAX a
                requirement of the ordinary configuration. ``"jax"`` needs JAX installed and is
                worth asking for on long segments, where projection is almost the whole cost --
                measured at 97% of a single 1024 s event at 8192 Hz across five detectors, and
                2.7x faster on the same CPU. It is refused with ``earth_rotation=False``, which
                has no device implementation, and for a span beyond
                :data:`~gwmock_signal.projection.network.MAX_LINEAR_SIDEREAL_SPAN_SECONDS`.
            ephemeris: The Earth and Sun tables for the solar-system delays; the LALPulsar DE405
                tables by default.

        Raises:
            ValueError: If *projection_backend* is not ``"numpy"`` or ``"jax"``.
        """
        # Checked before the factory is built, not after. `WaveformFactory` enumerates its
        # backend's approximants at construction, which imports the waveform library and can fail
        # on its own -- and then a run whose actual mistake is the name below would be told about
        # the waveform stack instead, with the documented ValueError never raised.
        self.projection_backend = use_projection_backend(projection_backend)
        self._waveform_model = waveform_model
        self._waveform_factory = WaveformFactory(backend=waveform_backend)
        if ephemeris is not None:
            self.ephemeris = ephemeris

    @property
    def waveform_model(self) -> str:
        """PyCBC approximant or custom model name."""
        return self._waveform_model

    def polarizations_tapered(self, params: Mapping[str, Any], sampling_frequency: float) -> bool:
        """Whether this model's buffers, with the options in *params* and at this rate, fall smoothly to zero at both ends.

        True where the backend's conditioning guarantees it for this approximant and these
        ``waveform_arguments`` (the LALSimulation backend, except IMRPhenomXPHM with its precession-angle
        multibanding on), and never for a custom registered model, which bypasses that conditioning.
        """
        return self._waveform_factory.tapers_polarizations(
            self._waveform_model, params.get("waveform_arguments"), sampling_frequency=sampling_frequency
        )

    @property
    def required_params(self) -> frozenset[str]:
        """Return the fixed set of required CBC parameter keys."""
        return self._REQUIRED

    def _content_start(
        self, params: Mapping[str, Any], sampling_frequency: float, minimum_frequency: float
    ) -> float | None:
        """GPS time the content of the polarizations begins, from the backend's plan; ``None`` if unknown."""
        lead = self._waveform_factory.signal_start_duration(
            self._waveform_model, sampling_frequency, minimum_frequency, **_waveform_parameters(params)
        )
        return None if lead is None else float(params["coa_time"]) - lead

    def strain_start_duration(
        self,
        params: Mapping[str, Any],
        sampling_frequency: float,
        minimum_frequency: float,
        *,
        earth_rotation: bool = True,
    ) -> float | None:
        """Return how long before ``coa_time`` the strain :meth:`simulate` returns starts, in seconds.

        :meth:`pre_coalescence_duration` is where the polarizations' buffer starts, which is rounded up to its sample
        count. A signal projected in blocks, whole or in windows, starts where its content begins, which can be much later:
        a caller that assigns events to segments by this time does not give a segment an event with no strain in it.
        For a signal projected in one call, or with *earth_rotation* off, the two are the same.

        Args:
            params: Source parameters, as :meth:`generate_polarizations` takes them.
            sampling_frequency: Sample rate in Hz.
            minimum_frequency: Low-frequency cutoff in Hz.
            earth_rotation: Whether the signal is projected with Earth rotation, as ``effects`` on :meth:`simulate`.

        Returns:
            Seconds between the returned strain's first sample and coalescence, to within two samples, including the
            projection's padding and, days before coalescence, the seconds by which the solar-system delay can bring
            the content forward; or ``None`` when the backend cannot say, as for :meth:`pre_coalescence_duration`.
            Also ``None`` where it cannot say how long the buffer is after coalescence and the answer depends on it;
            :meth:`pre_coalescence_duration` is then the one to go by, as no content lies before the buffer.
        """
        params = _with_mode_array_read(params)
        arguments = (self._waveform_model, sampling_frequency, minimum_frequency)
        waveform = _waveform_parameters(params)
        pre = self._waveform_factory.pre_coalescence_duration(*arguments, **waveform)
        if pre is None:
            return None
        if earth_rotation:
            post = self._waveform_factory.post_coalescence_duration(*arguments, **waveform)
            in_blocks = round((pre + (post or 0.0)) * sampling_frequency) > MAX_PROJECTION_BLOCK_SAMPLES
            if in_blocks or post is None:
                content = self._waveform_factory.signal_start_duration(*arguments, **waveform)
                start = pre if content is None else min(content, pre)
                start += self._solar_residual(params, float(params["coa_time"]) - start)
                if not in_blocks and abs(start - pre) * sampling_frequency > 1.0:
                    return None
                pre = start
        return _projected_duration(pre, sampling_frequency)

    def pre_coalescence_duration(
        self,
        params: Mapping[str, Any],
        sampling_frequency: float,
        minimum_frequency: float,
    ) -> float | None:
        """Return how long before ``coa_time`` this simulator's output starts, in seconds.

        Answered before generating, which is the point: a caller placing signals into segmented
        data needs to know that a compact binary's buffer begins well before its coalescence, so a
        ``coa_time`` just past a segment boundary belongs to an *earlier* segment. Choosing the
        claiming segment from ``coa_time`` alone crops the start away, and the loss is not marginal.

        **The size of that loss is not a single number** -- it moves by orders of magnitude with the
        low-frequency cutoff, the offset past the boundary, the backend, the approximant and the
        component spins, so no bare percentage is quoted here. The measured tables are in the user
        guide, under *How much signal a segment boundary costs*, together with what they are a proxy
        for and what they are not anchored against.

        Exposed here rather than left to callers to reach the backend through
        ``_waveform_factory``. Two private attributes across a package boundary would break
        silently on any internal rename, and a caller does not reliably own the backend instance --
        this class constructs one when none is supplied.

        Mirrors :meth:`generate_polarizations`, so the parameters, sample rate and cutoff are the
        same ones generation will be given and the answer describes the buffer it will produce.

        Args:
            params: Source parameters, as :meth:`generate_polarizations` takes them.
            sampling_frequency: Sample rate in Hz.
            minimum_frequency: Low-frequency cutoff in Hz.

        Returns:
            Seconds between the first sample and coalescence, always positive; or ``None`` when the
            backend cannot say. Treat ``None`` as *unknown*, never as zero -- see
            :meth:`~gwmock_signal.waveform.backends.base.WaveformBackend.pre_coalescence_duration`.
            Note the value is where the buffer starts, not where audible signal begins, which makes
            it safe for placement: a segment chosen from it never crops real signal. It includes
            the projection's padding (see :func:`_projected_duration`), because :meth:`simulate`
            returns the projected strain, which starts at most that much before the polarizations' buffer
            (later for a signal projected in blocks, which starts where its content begins).
        """
        return _projected_duration(
            self._waveform_factory.pre_coalescence_duration(
                self._waveform_model,
                sampling_frequency,
                minimum_frequency,
                **_waveform_parameters(params),
            ),
            sampling_frequency,
        )

    def post_coalescence_duration(
        self,
        params: Mapping[str, Any],
        sampling_frequency: float,
        minimum_frequency: float,
    ) -> float | None:
        """Return how long after ``coa_time`` this simulator's output runs, in seconds.

        The complement of :meth:`pre_coalescence_duration`, and the half that answers a different
        question: the pre side tells a caller an event *begins* before a segment, this one tells
        it an event has *finished* before one. Without it, a run whose population starts earlier
        than the run itself cannot distinguish an event whose content is entirely in the past from
        one whose tail lands in the segment being written, and must generate both to find out.

        **This is what the backend keeps after coalescence, not a physical ringdown time.** It
        depends on the backend's conditioning -- a fraction of the buffer on ripple, the remnant's
        merger and ringdown bounds plus a taper's time response on LAL -- and ranges from a fraction
        of a second to tens of seconds. A caller substituting a constant is not approximating it.

        Exposed here for the same reason as the pre side: reaching the backend through
        ``_waveform_factory`` means two private attributes across a package boundary, and a caller
        does not reliably own the backend instance.

        Args:
            params: Source parameters, as :meth:`generate_polarizations` takes them.
            sampling_frequency: Sample rate in Hz.
            minimum_frequency: Low-frequency cutoff in Hz.

        Returns:
            Seconds from coalescence to one sample past the buffer's end, always positive; or
            ``None`` when the backend cannot say. Treat ``None`` as *unknown*, never as zero --
            zero asserts the content stops at coalescence, which would discard exactly the events
            whose tail reaches into the segment being written. Includes the projection's padding,
            as :meth:`pre_coalescence_duration` does and for the same reason.
        """
        return _projected_duration(
            self._waveform_factory.post_coalescence_duration(
                self._waveform_model,
                sampling_frequency,
                minimum_frequency,
                **_waveform_parameters(params),
            ),
            sampling_frequency,
        )

    def generate_polarizations(
        self,
        params: Mapping[str, Any],
        sampling_frequency: float,
        minimum_frequency: float,
    ) -> tuple[TimeSeries | gwpy.timeseries.TimeSeries, TimeSeries | gwpy.timeseries.TimeSeries]:
        """Delegate waveform generation to ``WaveformFactory``.

        Projection-specific keys are excluded because they are consumed by
        ``TransientSimulator.simulate`` rather than by waveform generation.

        Args:
            params: CBC source parameters using gwmock-pop canonical names
                (e.g. ``detector_frame_mass_1``, ``coa_time``).
            sampling_frequency: Sample rate in Hz.
            minimum_frequency: Low-frequency cutoff in Hz.

        Returns:
            Tuple of ``(hp, hc)`` as the waveform model returns them: the package's
            ``TimeSeries`` from a backend, or either kind from a registered model.
        """
        waveform_params = _waveform_parameters(params)

        result = self._waveform_factory.generate(
            self._waveform_model,
            waveform_params,
            tc=params["coa_time"],
            sampling_frequency=sampling_frequency,
            minimum_frequency=minimum_frequency,
        )
        return result["plus"], result["cross"]

    def needs_window(
        self,
        params: Mapping[str, Any],
        sampling_frequency: float,
        minimum_frequency: float,
        *,
        window_duration: float | None = None,
    ) -> bool:
        """Whether the signal is to be generated in windows (``window`` on :meth:`simulate`) and not whole.

        The length that decides is that of the backend's buffer and the projection's padding at both ends
        (:meth:`pre_coalescence_duration` + :meth:`post_coalescence_duration`):

        - Above :data:`~gwmock_signal.projection.network.MAX_LINEAR_SIDEREAL_SPAN_SECONDS`, the longest signal the
          projection takes, always: a light binary from a low cutoff, which lasts days.
        - Above :data:`MAX_WHOLE_SIGNAL_SECONDS`, if *window_duration* is at least :data:`MIN_WINDOW_SECONDS` and the
          model can be generated in windows: that is faster and holds a window in memory instead of the buffer. Shorter
          windows can still pay for some signals, but each costs a second or more: a signal of three hours took longer
          in windows of 16 s than whole.
        - Otherwise not, nor when the backend cannot say how long its buffer is.

        Args:
            params: Source parameters, as :meth:`generate_polarizations` takes them.
            sampling_frequency: Sample rate in Hz.
            minimum_frequency: Low-frequency cutoff in Hz.
            window_duration: Seconds of each window the caller would ask for. ``None``, the default, leaves every
                signal whole that the projection takes.

        Raises:
            ValueError: If the signal is longer than the projection takes and the model cannot be generated in
                windows, or only with multibanding off and it is on.
        """
        pre = self.pre_coalescence_duration(params, sampling_frequency, minimum_frequency)
        post = self.post_coalescence_duration(params, sampling_frequency, minimum_frequency)
        if pre is None or post is None or pre + post <= MAX_WHOLE_SIGNAL_SECONDS:
            return False
        fits = pre + post <= MAX_LINEAR_SIDEREAL_SPAN_SECONDS
        if fits and (window_duration is None or window_duration < MIN_WINDOW_SECONDS):
            return False
        refusal = self._waveform_factory.window_refusal(self._waveform_model, params.get("waveform_arguments"))
        if refusal is not None and not fits:
            raise ValueError(
                f"{self._waveform_model} lasts {pre + post:.0f} s here, longer than the projection takes "
                f"({MAX_LINEAR_SIDEREAL_SPAN_SECONDS:.0f} s), so it must be generated in time windows: {refusal}"
            )
        return refusal is None

    def generate_window_polarizations(
        self,
        params: Mapping[str, Any],
        sampling_frequency: float,
        minimum_frequency: float,
        window: tuple[float, float],
    ) -> tuple[TimeSeries, TimeSeries]:
        """Return the polarizations over one GPS time window, from the waveform backend's window generation.

        The same waveform :meth:`generate_polarizations` produces whole, over *window* only; see
        ``generate_td_window`` on the LALSimulation backend.
        """
        result = self._waveform_factory.generate_window(
            self._waveform_model,
            _waveform_parameters(params),
            tc=float(params["coa_time"]),
            window=window,
            sampling_frequency=sampling_frequency,
            minimum_frequency=minimum_frequency,
        )
        return result["plus"], result["cross"]

    def write(  # noqa: PLR0913
        self,
        path: str | Path,
        params: Mapping[str, Any],
        detector_names: Sequence[str | CustomDetector],
        background: Mapping[str, TimeSeries | gwpy.timeseries.TimeSeries],
        *,
        sampling_frequency: float,
        minimum_frequency: float,
        format: Literal["gwf", "hdf5", "npy", "txt"] = "hdf5",  # noqa: A002
        effects: ProjectionEffects | None = None,
        interpolate_if_offset: bool = True,
        earth_rotation: bool | None = None,
        finite_arm_length: bool | None = None,
    ) -> DetectorStrainStack:
        """Simulate a CBC injection, write the result, and save the parameter dict.

        Calls :meth:`simulate`, writes the returned ``DetectorStrainStack`` to
        *path* via :meth:`DetectorStrainStack.write`, and saves *params* as a
        JSON sidecar at ``<stem>_params.json`` next to *path*.

        Args:
            path: Output file path.
            params: CBC source parameters (same as :meth:`simulate`).
            detector_names: IFO codes for the target network.
            background: Mapping of detector name to background ``TimeSeries``.
            sampling_frequency: Sample rate in Hz.
            minimum_frequency: Low-frequency cutoff in Hz.
            format: Output format for the strain data — one of ``'gwf'``,
                ``'hdf5'``, ``'npy'``, or ``'txt'``.  Defaults to ``'hdf5'``.
            effects: Passed through to :meth:`simulate`.
            interpolate_if_offset: Passed through to :meth:`simulate`.
            earth_rotation: Deprecated; passed through to :meth:`simulate`.
            finite_arm_length: Deprecated; passed through to :meth:`simulate`.

        Returns:
            The ``DetectorStrainStack`` that was written to disk.
        """
        result = self.simulate(
            params,
            detector_names,
            background,
            sampling_frequency=sampling_frequency,
            minimum_frequency=minimum_frequency,
            effects=effects,
            interpolate_if_offset=interpolate_if_offset,
            earth_rotation=earth_rotation,
            finite_arm_length=finite_arm_length,
        )
        result.write(path, format=format)

        params_path = Path(path).with_name(Path(path).stem + "_params.json")
        params_path.write_text(json.dumps(dict(params), default=_json_default, indent=4))

        return result
