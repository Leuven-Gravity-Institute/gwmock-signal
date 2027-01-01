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
"""Waveform backend abstraction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from gwmock_signal.timeseries import TimeSeries

_MISSING: Final[object] = object()


def _pop_alias(params: dict[str, object], canonical: str, *aliases: str, default: object = _MISSING) -> Any:
    """Pop one canonical parameter or legacy alias from ``params``.

    Raises ``ValueError`` when multiple aliases are provided simultaneously so the
    caller cannot accidentally pass conflicting values.
    """
    names = (canonical, *aliases)
    present = [name for name in names if name in params]
    if len(present) > 1:
        joined = ", ".join(present)
        raise ValueError(f"Do not mix aliases for '{canonical}': {joined}")
    if present:
        return params.pop(present[0])
    if default is _MISSING:
        raise ValueError(f"Missing required parameter: '{canonical}'")
    return default


class WaveformBackend(ABC):
    """Abstract interface for time-domain waveform generators."""

    def tapers_polarizations(
        self,
        approximant: str,
        waveform_arguments: Mapping[str, object] | None = None,
        *,
        sampling_frequency: float | None = None,
    ) -> bool:
        """Return whether every buffer generated with these settings falls smoothly to zero at both ends.

        When it does, the projection and the injection oversample it exactly before the resampling kernel
        reads it, and place it accurately up to its Nyquist frequency rather than to 0.8 of it. A backend
        answers True only where its conditioning guarantees it, for the approximant and the options
        given: the exact interpolation is global, so a buffer cut off abruptly -- or one with content its
        model places outside it -- would ring from its ends across its whole length. False here.

        Args:
            approximant: The approximant name.
            waveform_arguments: The options the waveform is generated with, as in the parameters'
                ``waveform_arguments``.
            sampling_frequency: The rate the waveform is generated at, in Hz, where the answer depends
                on it; ``None`` if unknown.
        """
        return False

    @abstractmethod
    def available_approximants(self) -> list[str]:
        """Return supported time-domain approximant names."""

    @abstractmethod
    def generate_td_waveform(
        self,
        approximant: str,
        tc: float,
        sampling_frequency: float,
        minimum_frequency: float,
        **params: object,
    ) -> dict[str, TimeSeries]:
        """Generate ``plus`` and ``cross`` time series."""

    def pre_coalescence_duration(
        self,
        approximant: str,
        sampling_frequency: float,
        minimum_frequency: float,
        **params: object,
    ) -> float | None:
        """Return how long before ``tc`` the generated waveform starts, in seconds.

        A caller placing a signal in segmented data needs this *before* generating: a compact
        binary's inspiral precedes its coalescence, so a buffer whose ``tc`` sits just past a
        segment boundary begins in an earlier segment. Deciding which segment claims an event
        without knowing this length means cropping the start away.

        **How much that costs is not a single number.** It moves by orders of magnitude with the
        low-frequency cutoff, with how far past ``tc`` lands beyond the boundary, and with the
        backend -- from under 1% to over 99% of a binary's unweighted strain-squared energy, for the
        same source. A percentage quoted without all three is not interpretable, so none is quoted
        here. The measured tables live in the user guide, under *How much signal a segment boundary
        costs*, together with what they are a proxy for and what they are not anchored against.

        Asked of the backend rather than computed by the caller on purpose. The length is a
        property of how each library conditions its output: the LAL backend sizes from the
        chirp time below its cutoff and the remnant's ringdown (see its ``generate_td_waveform``),
        the gwsignal backend inherits that because it overrides only the frequency-domain
        evaluation, ripple
        applies its own 5-smooth sizing, and PyCBC delegates to its library. A caller reproducing
        any of that would be a second implementation of a quantity that already exists, wrong
        differently per backend -- and wrong in the direction that silently truncates.

        **This is where the buffer starts, not where audible signal begins.** The buffer carries
        headroom beyond the estimated chirp time and is rounded up, so the first samples are
        near-silent: on the LAL backend at 20 Hz a 30+25 solar-mass binary reports 7.2 s while
        carrying roughly 1.1 s of inspiral. That is the safe direction for choosing a segment -- placing from this value
        never crops real signal -- but it is not a statement about signal duration.

        Returns:
            Seconds between the first sample and coalescence, always positive. ``None`` when this
            backend cannot say, which callers must treat as "unknown" rather than "zero": the
            default is deliberately unhelpful because a wrong number is worse than none. A caller
            that gets ``None`` should keep whatever conservative behaviour it had.

            Test for ``None`` explicitly. ``if duration:`` is a trap -- it is also false for
            ``0.0``, and treating an unknown length as zero places every event in the segment
            holding its coalescence, which is the behaviour this method exists to avoid.

            Of the backends here, only PyCBC returns ``None``.

        Args:
            approximant: The approximant that will be generated. Accepted because a backend may
                condition differently per family, even though the current ones do not.
            sampling_frequency: Sample rate in Hz, which sets the sample count.
            minimum_frequency: Low-frequency cutoff in Hz; the dominant term in the chirp time.
            **params: The source parameters that will be generated, in the same form
                ``generate_td_waveform`` takes.
        """
        del approximant, sampling_frequency, minimum_frequency, params
        return None

    def post_coalescence_duration(
        self,
        approximant: str,
        sampling_frequency: float,
        minimum_frequency: float,
        **params: object,
    ) -> float | None:
        """Return how long after ``tc`` the generated waveform runs, in seconds.

        The other half of :meth:`pre_coalescence_duration`, and needed for the decision that one
        cannot make: knowing where a buffer *starts* tells a caller that an event begins before a
        segment, never that it has finished before one. A caller placing signals from a
        population that begins earlier than its run has no way, from the start alone, to tell an
        event whose content is entirely in the past from one whose tail lands in the segment it is
        about to write -- so it must generate both.

        **The tail is what the backend's conditioning keeps after coalescence, not a physical
        ringdown time.** It depends on the backend: ripple reserves a fraction of the buffer, so its
        tail scales with the buffer (a fraction of a second for a stellar-mass binary at 20 Hz, tens
        of seconds for a binary neutron star); the LAL and gwsignal backends keep the remnant's
        merger and ringdown bounds plus the taper's time response, seconds for a heavy binary at a
        low cutoff. A caller substituting a constant -- "ringdown is milliseconds" -- is not
        approximating this quantity, it is discarding it.

        Asked of the backend for the same reason as the pre side: the length is a property of how
        each library conditions its output, and a caller reproducing that arithmetic would be a
        second implementation of it, wrong differently per backend.

        Returns:
            Seconds between coalescence and one sample past the buffer's end, always positive.
            ``None`` when this backend cannot say, which callers must treat as "unknown" rather
            than "zero".

            Test for ``None`` explicitly. Reading it as ``0.0`` asserts that an event's content
            stops at its coalescence, which would discard every event whose ``tc`` precedes a
            segment -- including the ones whose tail lands inside it, which is worse than the
            behaviour this method exists to enable.

        Args:
            approximant: The approximant that will be generated.
            sampling_frequency: Sample rate in Hz, which sets the sample count.
            minimum_frequency: Low-frequency cutoff in Hz; the dominant term in the buffer length.
            **params: The source parameters that will be generated, in the same form
                ``generate_td_waveform`` takes.
        """
        del approximant, sampling_frequency, minimum_frequency, params
        return None
