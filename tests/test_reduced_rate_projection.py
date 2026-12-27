"""Blocks with nothing near the Nyquist frequency are projected at a reduced sampling rate.

The reference is the same block projected at the full rate, which every block was before: the reduced rates are
switched off for it.
"""

from __future__ import annotations

import numpy as np
import pytest

from gwmock_signal import simulator as module
from gwmock_signal.projection.effects import ProjectionEffects
from gwmock_signal.projection.network import _project
from gwmock_signal.sampling_grid import SamplingGrid
from gwmock_signal.simulator import CBCSimulator, _WindowPieces
from gwmock_signal.timeseries import TimeSeries
from gwmock_signal.waveform.backends.lal import LALSimulationBackend

pytestmark = pytest.mark.requires_lalsuite

#: The solar-system tables' expansion steps at 3600 s into every 7200 s of GPS time; this coalescence is at 3200 s.
_TC = 1_400_000_000.0
_STEP = _TC + 400.0
_SKY = {"right_ascension": 1.2, "declination": -0.4, "polarization_angle": 0.7}
_MULTIBANDING_OFF = {"PhenomXPHMThresholdMband": 0.0, "PhenomXHMThresholdMband": 0.0}
_LIGHT = {
    **_SKY,
    "detector_frame_mass_1": 2.456,
    "detector_frame_mass_2": 2.449,
    "spin_1x": 0.3,
    "spin_2z": 0.1,
    "distance": 2800.0,
    "inclination": 0.5,
    "coa_time": _TC,
    "waveform_arguments": _MULTIBANDING_OFF,
}
_HEAVY = {**_LIGHT, "detector_frame_mass_1": 30.0, "detector_frame_mass_2": 24.0}
_TIDAL = {
    **_SKY,
    "detector_frame_mass_1": 9.0,
    "detector_frame_mass_2": 8.0,
    "lambda_1": 400.0,
    "lambda_2": 500.0,
    "distance": 20000.0,
    "inclination": 0.5,
    "coa_time": _TC,
}


def _simulator(model: str, projection_backend: str) -> CBCSimulator:
    if projection_backend == "jax":
        pytest.importorskip("jax")
    return CBCSimulator(model, waveform_backend=LALSimulationBackend(f_ref=2.0), projection_backend=projection_backend)


@pytest.fixture
def rates(monkeypatch) -> list[float]:
    """The sampling rate of each projection made, in order."""
    made: list[float] = []

    def record(polarizations, *args, **kwargs):
        made.append(float(polarizations["plus"].sample_rate))
        return _project(polarizations, *args, **kwargs)

    monkeypatch.setattr(module, "_project", record)
    return made


def _at_the_full_rate(monkeypatch, run):
    with monkeypatch.context() as patch:
        patch.setattr(module, "_REDUCED_RATES_HZ", ())
        return run()


def _worst_block(reduced: np.ndarray, full: np.ndarray, block: int) -> float:
    """The largest difference of any block, relative to that block's peak."""
    assert reduced.shape == full.shape
    return max(
        np.max(np.abs(reduced[i : i + block] - full[i : i + block])) / np.max(np.abs(full[i : i + block]))
        for i in range(0, full.size, block)
    )


@pytest.mark.parametrize(
    ("hours_before", "bound"), [(1.0, 2e-8), (None, 1e-6)], ids=["smooth-delay", "step-of-the-solar-system-tables"]
)
def test_a_window_of_a_long_signal_matches_the_full_rate(monkeypatch, rates, hours_before, bound):
    """128 s of a light IMRPhenomXPHM binary from 2.5 Hz at 8192 Hz, every effect on, projected at 256 Hz.

    Across a step of the solar-system tables, up to 5e-8 s of delay, the reduced rate rounds the step off.
    """
    fs = 8192.0
    middle = _TC - 3600.0 * hours_before if hours_before else _STEP - 7200.0
    simulator = _simulator("IMRPhenomXPHM", "jax")

    def run():
        return simulator.simulate(
            _LIGHT, ["E1"], sampling_frequency=fs, minimum_frequency=2.5, window=(middle - 64.0, middle + 64.0)
        )["E1"]

    reduced = run()
    assert rates == [256.0]
    full = _at_the_full_rate(monkeypatch, run)
    assert rates == [256.0, fs]
    assert float(reduced.t0) == float(full.t0)
    assert _worst_block(np.asarray(reduced.data), np.asarray(full.data), full.n_samples) < bound


@pytest.mark.slow
def test_a_whole_tidal_signal_matches_the_full_rate(monkeypatch, rates):
    """A whole IMRPhenomXP_NRTidalv3 signal from 2.5 Hz at 8192 Hz, every effect on, block by block."""
    fs = 8192.0
    simulator = _simulator("IMRPhenomXP_NRTidalv3", "jax")

    def run():
        return simulator.simulate(_TIDAL, ["E1"], sampling_frequency=fs, minimum_frequency=2.5)["E1"]

    reduced = run()
    made = list(rates)
    full = _at_the_full_rate(monkeypatch, run)
    assert made.count(256.0) + made.count(1024.0) > 4
    assert made.count(fs) <= 3  # where the conditioning starts the signal, and the merger
    assert float(reduced.t0) == float(full.t0)
    block = module.MAX_PROJECTION_BLOCK_SAMPLES
    assert _worst_block(np.asarray(reduced.data), np.asarray(full.data), block) < 2e-8


@pytest.mark.parametrize("projection_backend", ["numpy", "jax"])
def test_a_block_with_content_above_the_reduced_rate_is_projected_as_before(monkeypatch, rates, projection_backend):
    """The blocks a reduced rate would not carry are bit for bit those of the full rate; the others are not projected at it.

    A 30 + 24 binary from 8 Hz at 1024 Hz in 16 s blocks: the merger is above the 128 Hz that a rate of 256 Hz carries.
    The buffer rings from its cut at this low Nyquist frequency, 5e-4 to 2e-3 of the inspiral's blocks above 128 Hz, so
    the tolerance is raised for some blocks to pass it.
    """
    fs, block, tolerance = 1024.0, 2**14, 3e-3
    monkeypatch.setattr(module, "MAX_PROJECTION_BLOCK_SAMPLES", block)
    monkeypatch.setattr(module, "REDUCED_RATE_TOLERANCE", tolerance)
    simulator = _simulator("IMRPhenomXPHM", projection_backend)
    grid = SamplingGrid(_TC - 128.0 + 0.3 / fs, fs)

    def run():
        strain = simulator.simulate(
            _HEAVY, ["H1", "L1"], sampling_frequency=fs, minimum_frequency=8.0, output_grid=grid
        )
        return np.stack([np.asarray(strain[name].data) for name in ("H1", "L1")])

    mixed = run()
    made = list(rates)
    full = _at_the_full_rate(monkeypatch, run)
    assert set(made) == {256.0, fs}
    for i, rate in enumerate(made):
        here = slice(i * block, (i + 1) * block)
        if rate == fs:
            np.testing.assert_array_equal(mixed[:, here], full[:, here])
        else:
            assert np.max(np.abs(mixed[:, here] - full[:, here])) < 2 * tolerance * np.max(np.abs(full[:, here]))


def test_the_tolerance_decides_which_rate_a_block_gets(rates):
    """A tone just above a rate's Nyquist frequency is refused at that rate once it is over the tolerance."""
    fs, seconds, margin = 8192.0, 64, 3 * 8192
    t = np.arange(round(seconds * fs)) / fs
    taper = np.minimum(1.0, np.minimum(t, seconds - t) / 2.0)
    taper = 0.5 - 0.5 * np.cos(np.pi * taper)
    quiet = TimeSeries(np.zeros(t.size), t0=_TC, sample_rate=fs)

    def rate_for(frequency: float, amplitude: float) -> float:
        rates.clear()
        plus = np.sin(2 * np.pi * 10.0 * t) + amplitude * np.sin(2 * np.pi * frequency * t)

        def project(plus, cross, grid, _):
            rates.append(float(plus.sample_rate))
            assert grid.sampling_frequency == plus.sample_rate
            return {"plus": plus, "cross": cross}

        result = module._project_at_reduced_rate(
            TimeSeries(plus * taper, t0=_TC, sample_rate=fs),
            quiet,
            project=project,
            grid=SamplingGrid(_TC, fs),
            margin=margin,
            delay=0.0,
        )
        if result is None:
            return fs
        back = np.asarray(result["plus"].data)[margin : t.size - margin]
        assert np.max(np.abs(back - plus[margin : t.size - margin])) < 3e-8
        return rates[0]

    tolerance = module.REDUCED_RATE_TOLERANCE
    assert rate_for(60.0, 0.5) == 256.0
    assert rate_for(150.0, 0.3 * tolerance) == 256.0
    assert rate_for(150.0, 3.0 * tolerance) == 1024.0
    assert rate_for(600.0, 3.0 * tolerance) == fs


def test_a_loud_signal_in_the_margins_does_not_hide_what_a_block_loses(rates):
    """The margins are discarded, so the content cut is measured against the samples that are kept."""
    fs, seconds, margin = 8192.0, 64, 3 * 8192
    t = np.arange(round(seconds * fs)) / fs
    block = 0.6 * np.sin(2 * np.pi * 10.0 * t) + 0.85e-8 * np.sin(2 * np.pi * 150.0 * t)
    block *= np.sin(np.pi * t / seconds) ** 2
    loud = np.exp(-0.5 * ((t - 62.5) / 0.1) ** 2)
    assert np.max(loud[: t.size - margin]) < 1e-3
    quiet = TimeSeries(np.zeros(t.size), t0=_TC, sample_rate=fs)

    def project(plus, cross, grid, _):
        rates.append(float(plus.sample_rate))
        return {"plus": plus}

    module._project_at_reduced_rate(
        TimeSeries(block + loud, t0=_TC, sample_rate=fs),
        quiet,
        project=project,
        grid=SamplingGrid(_TC, fs),
        margin=margin,
        delay=0.0,
    )
    assert rates == [1024.0]


def test_a_short_margin_limits_the_taper_of_the_strain():
    """Only samples the caller discards are tapered before the strain is interpolated: none here."""
    fs, seconds = 2048.0, 16
    t = np.arange(round(seconds * fs)) / fs
    block = np.sin(2 * np.pi * 10.0 * t) * np.sin(np.pi * t / seconds) ** 2
    strain = module._project_at_reduced_rate(
        TimeSeries(block, t0=_TC, sample_rate=fs),
        TimeSeries(np.zeros(t.size), t0=_TC, sample_rate=fs),
        project=lambda plus, *_: {"plus": plus},
        grid=SamplingGrid(_TC, fs),
        margin=0,
        delay=0.0,
    )
    assert np.max(np.abs(np.asarray(strain["plus"].data)[: t.size] - block)) < 2 * module.REDUCED_RATE_TOLERANCE


class _PulseOutside(CBCSimulator):
    """A 10 Hz tone of amplitude *quiet*, and a smooth pulse of amplitude 1, all below 128 Hz, 4.5 s after the window."""

    middle, half, quiet = _TC - 864_000.0, 4.0, 1.0

    def _content_start(self, params, sampling_frequency, minimum_frequency):
        return None

    def generate_window_polarizations(self, params, sampling_frequency, minimum_frequency, window):
        t = (
            window[0]
            - self.middle
            + np.arange(round((window[1] - window[0]) * sampling_frequency)) / sampling_frequency
        )
        plus = self.quiet * np.sin(2 * np.pi * 10.0 * t) + np.exp(-0.5 * ((t - self.half - 4.5) / 0.3) ** 2)
        return tuple(TimeSeries(data, t0=window[0], sample_rate=sampling_frequency) for data in (plus, 0.0 * plus))


@pytest.mark.parametrize(("quiet", "rate"), [(1e-7, 2048.0), (1e-3, 2048.0), (1.1, 256.0)])
def test_a_quiet_block_beside_a_loud_margin_keeps_the_bound(monkeypatch, rates, quiet, rate):
    """Ten days from the coalescence the solar-system delay reads the pulse into the window, with the kernel's error."""
    simulator = _PulseOutside("IMRPhenomXPHM", waveform_backend=LALSimulationBackend(f_ref=2.0))
    simulator.quiet = quiet
    window = (simulator.middle - simulator.half, simulator.middle + simulator.half)

    def run() -> np.ndarray:
        strain = simulator.simulate(_LIGHT, ["E1"], sampling_frequency=2048.0, minimum_frequency=2.5, window=window)
        return np.asarray(strain["E1"].data)

    reduced = run()
    assert rates == [rate]
    full = _at_the_full_rate(monkeypatch, run)
    assert np.max(np.abs(reduced - full)) < 2 * module.REDUCED_RATE_TOLERANCE * quiet


class _Tones(CBCSimulator):
    """A window of a loud tone in the plus polarization and, at the tolerance, one that 256 Hz cuts in the cross."""

    loud = 60.0

    def generate_window_polarizations(self, params, sampling_frequency, minimum_frequency, window):
        t = window[0] - _TC + np.arange(round((window[1] - window[0]) * sampling_frequency)) / sampling_frequency
        plus = np.sin(2 * np.pi * self.loud * t)
        cross = 0.9 * module.REDUCED_RATE_TOLERANCE * np.sin(2 * np.pi * 150.0 * t)
        return tuple(TimeSeries(data, t0=window[0], sample_rate=sampling_frequency) for data in (plus, cross))


def test_a_detector_blind_to_the_loud_polarization_keeps_the_bound(monkeypatch, rates):
    """The bound is an amplitude: relative to the polarizations' peak it holds where the detector sees little of them."""
    fs, middle = 2048.0, _TC - 7000.0
    simulator = _Tones("IMRPhenomXPHM", waveform_backend=LALSimulationBackend(f_ref=2.0))

    def run(angle: float) -> np.ndarray:
        window = (middle - 32.0, middle + 32.0)
        strain = simulator.simulate(
            {**_LIGHT, "polarization_angle": angle}, ["H1"], sampling_frequency=fs, minimum_frequency=2.5, window=window
        )
        return np.asarray(strain["H1"].data)

    at = slice(round(32.0 * fs), round(32.1 * fs))
    upright, diagonal = run(0.0)[at], run(np.pi / 4)[at]
    blind = 0.5 * np.arctan2(-(upright @ upright), diagonal @ upright)
    rates.clear()
    reduced = run(blind)
    assert rates == [256.0]
    full = _at_the_full_rate(monkeypatch, lambda: run(blind))
    assert np.max(np.abs(full)) < 0.01  # of the polarizations' peak, 1
    assert 0.1 * module.REDUCED_RATE_TOLERANCE < np.max(np.abs(reduced - full)) < 2 * module.REDUCED_RATE_TOLERANCE


@pytest.mark.parametrize("frequency", [100.0, 127.0, 480.0, 1000.0])
def test_a_tone_near_the_nyquist_frequency_of_a_reduced_rate_keeps_the_bound(monkeypatch, rates, frequency):
    """The projection's kernel is worst there; the block's ends widen such a tone enough for the next rate to be taken."""
    middle = _TC - 7000.0
    simulator = _Tones("IMRPhenomXPHM", waveform_backend=LALSimulationBackend(f_ref=2.0))
    simulator.loud = frequency

    def run() -> np.ndarray:
        window = (middle - 32.0, middle + 32.0)
        strain = simulator.simulate(_LIGHT, ["E1"], sampling_frequency=4096.0, minimum_frequency=2.5, window=window)
        return np.asarray(strain["E1"].data)

    reduced = run()
    full = _at_the_full_rate(monkeypatch, run)
    assert np.max(np.abs(full)) > 0.05
    assert np.max(np.abs(reduced - full)) < 2 * module.REDUCED_RATE_TOLERANCE


class _HighTonesOutside(CBCSimulator):
    """A quiet 10 Hz tone, and from 0.6 s beyond the window on 150 Hz at *high* of it, which 256 Hz cuts."""

    middle, half, high = _TC, 4.0, 0.0

    def _content_start(self, params, sampling_frequency, minimum_frequency):
        return None

    def generate_window_polarizations(self, params, sampling_frequency, minimum_frequency, window):
        t = (
            window[0]
            - self.middle
            + np.arange(round((window[1] - window[0]) * sampling_frequency)) / sampling_frequency
        )
        beyond = np.clip(np.abs(t) - self.half - 0.6, 0.0, 1.0)
        data = np.sin(2 * np.pi * 10.0 * t)
        data += self.high * (0.5 - 0.5 * np.cos(np.pi * beyond)) * np.sin(2 * np.pi * 150.0 * t)
        return tuple(TimeSeries(part, t0=window[0], sample_rate=sampling_frequency) for part in (data, data))


@pytest.mark.parametrize("days", [-10.0, 10.0])
@pytest.mark.parametrize(("high", "rate"), [(0.0, 256.0), (3e-4, 1024.0)])
def test_what_the_solar_system_delay_reads_from_the_margins_is_checked_too(monkeypatch, rates, days, high, rate):
    """Ten days from the coalescence the delay left after its value and rate there are taken out reads seconds away.

    It also moves the strain past an end of the array that is interpolated back to the full rate.
    """
    simulator = _HighTonesOutside("IMRPhenomXPHM", waveform_backend=LALSimulationBackend(f_ref=2.0))
    simulator.middle, simulator.high = _TC + 86_400.0 * days, high
    window = (simulator.middle - simulator.half, simulator.middle + simulator.half)

    def run() -> np.ndarray:
        strain = simulator.simulate(_LIGHT, ["E1"], sampling_frequency=2048.0, minimum_frequency=2.5, window=window)
        return np.asarray(strain["E1"].data)

    reduced = run()
    assert rates == [rate]
    full = _at_the_full_rate(monkeypatch, run)
    spectrum = np.abs(np.fft.rfft(full * np.hanning(full.size)))
    # Above 125 Hz: the full rate reads some of the tone beyond the window.
    assert (np.max(spectrum[1000:]) > 1e-5 * np.max(spectrum)) == (high > 0.0)
    assert np.max(np.abs(reduced - full)) < 2 * module.REDUCED_RATE_TOLERANCE


@pytest.mark.parametrize("fs", [256.0, 1000.0, 1536.5])
def test_a_rate_the_reduced_ones_do_not_divide_is_left_as_it_is(rates, fs):
    """No block lattice of a reduced rate lies on such a grid, so the full rate is used."""
    zeros = TimeSeries(np.zeros(4096), t0=_TC, sample_rate=fs)
    assert (
        module._project_at_reduced_rate(
            zeros, zeros, project=_project, grid=SamplingGrid(_TC, fs), margin=500, delay=0.0
        )
        is None
    )
    assert rates == []


@pytest.mark.parametrize("case", ["one-call", "blocks", "no-earth-rotation"])
def test_the_strain_starts_where_the_query_says(monkeypatch, case):
    """strain_start_duration is the start of the strain simulate returns, whichever way it is projected."""
    fs, f_min = 1024.0, 8.0
    if case != "one-call":
        monkeypatch.setattr(module, "MAX_PROJECTION_BLOCK_SAMPLES", 2**15)
    rotation = case != "no-earth-rotation"
    simulator = _simulator("IMRPhenomXPHM", "numpy")
    strain = simulator.simulate(
        _HEAVY,
        ["H1"],
        sampling_frequency=fs,
        minimum_frequency=f_min,
        effects=ProjectionEffects() if rotation else ProjectionEffects.long_wavelength(),
    )["H1"]
    lead = simulator.strain_start_duration(_HEAVY, fs, f_min, earth_rotation=rotation)
    assert _TC - lead == pytest.approx(float(strain.t0), abs=2.0 / fs)
    buffer = simulator.pre_coalescence_duration(_HEAVY, fs, f_min)
    if case == "blocks":
        assert lead < buffer - 10.0
    else:
        assert lead == buffer


def test_the_start_of_the_strain_is_unknown_when_the_backend_cannot_say(monkeypatch):
    """An unknown buffer start stays unknown."""
    simulator = _simulator("IMRPhenomXPHM", "numpy")
    monkeypatch.setattr(simulator._waveform_factory, "pre_coalescence_duration", lambda *args, **kwargs: None)
    assert simulator.strain_start_duration(_HEAVY, 1024.0, 8.0) is None


def test_a_window_is_zero_before_the_content_of_the_signal(monkeypatch):
    """A window in the padding before the content is not generated, and one across its start is zero up to it."""
    fs, f_min = 1024.0, 8.0
    simulator = _simulator("IMRPhenomXPHM", "numpy")
    start = float(int(_TC - simulator._waveform_factory.signal_start_duration("IMRPhenomXPHM", fs, f_min, **{
        key: value for key, value in _HEAVY.items() if key not in {*_SKY, "coa_time"}
    })))  # fmt: skip
    asked = []
    generate = simulator.generate_window_polarizations
    monkeypatch.setattr(
        simulator, "generate_window_polarizations", lambda *args: asked.append(args[-1]) or generate(*args)
    )

    def window(begin, end):
        kwargs = {"sampling_frequency": fs, "minimum_frequency": f_min, "window": (begin, end)}
        return np.asarray(simulator.simulate(_HEAVY, ["H1"], **kwargs)["H1"].data)

    before = window(start - 30.0, start - 20.0)
    assert before.size == round(10.0 * fs)
    assert not before.any()
    assert asked == []
    across = window(start - 10.0, start + 6.0)
    assert across.size == round(16.0 * fs)
    assert not across[: round(9.0 * fs)].any()
    assert np.all(np.abs(across[round(12.0 * fs) :]).reshape(4, -1).max(axis=1) > 0.0)
    assert len(asked) == 1


class _SetsInDaysBefore(CBCSimulator):
    """A 10 Hz tone that sets in twelve days before the coalescence."""

    onset, told = _TC - 12 * 86_400.0, True

    def _content_start(self, params, sampling_frequency, minimum_frequency):
        return self.onset if self.told else None

    def generate_window_polarizations(self, params, sampling_frequency, minimum_frequency, window):
        t = window[0] - self.onset + np.arange(round((window[1] - window[0]) * sampling_frequency)) / sampling_frequency
        plus = np.sin(2 * np.pi * 10.0 * t) * np.sin(np.pi / 2 * np.clip(t, 0.0, 1.0)) ** 2
        return tuple(TimeSeries(data, t0=window[0], sample_rate=sampling_frequency) for data in (plus, 0.0 * plus))


def test_what_the_solar_system_delay_brings_forward_is_not_cut():
    """The strain can set in seconds before the polarizations do: for one of two opposite directions, it does."""
    fs, early = 1024.0, []
    simulator = _SetsInDaysBefore("IMRPhenomXPHM", waveform_backend=LALSimulationBackend(f_ref=2.0))
    window = (simulator.onset - 24.0, simulator.onset + 8.0)
    for sky in ({}, {"right_ascension": _SKY["right_ascension"] + np.pi, "declination": -_SKY["declination"]}):
        strains = []
        for simulator.told in (True, False):
            strain = simulator.simulate(
                {**_LIGHT, **sky}, ["E1"], sampling_frequency=fs, minimum_frequency=2.5, window=window
            )
            strains.append(np.asarray(strain["E1"].data))
        peak = np.max(np.abs(strains[1]))
        assert peak > 0.1
        assert np.max(np.abs(strains[0] - strains[1])) < 4 * module.REDUCED_RATE_TOLERANCE * peak
        early.append(np.max(np.abs(strains[1][: round(22.0 * fs)])) > 0.1 * peak)
    assert sorted(early) == [False, True]


def test_the_start_of_the_strain_allows_for_the_solar_system_delay(monkeypatch):
    """The query and the strain agree, seconds before the content of a signal that began twelve days ago."""
    simulator = _simulator("IMRPhenomXPHM", "numpy")
    days = 12 * 86_400.0
    for name in ("pre_coalescence_duration", "signal_start_duration"):
        monkeypatch.setattr(simulator._waveform_factory, name, lambda *args, **kwargs: days)
    assert 10.0 < simulator.strain_start_duration(_LIGHT, 1024.0, 2.5) - days < 12.0


def test_the_start_of_the_strain_reads_a_one_shot_mode_array_once():
    """As simulate does; read by the first of its queries only, it would describe another waveform."""
    modes = [(3, 3), (3, -3)]
    simulator = _simulator("IMRPhenomXPHM", "numpy")
    given, once = (
        {**_LIGHT, "waveform_arguments": {**_MULTIBANDING_OFF, "ModeArray": array}} for array in (modes, iter(modes))
    )
    assert simulator.strain_start_duration(once, 1024.0, 8.0) == simulator.strain_start_duration(given, 1024.0, 8.0)


def test_the_start_of_the_strain_when_the_end_of_the_buffer_is_unknown(monkeypatch):
    """The buffer before coalescence alone can be too long for one projection call."""
    simulator = _simulator("IMRPhenomXPHM", "numpy")
    known = simulator.strain_start_duration(_LIGHT, 1024.0, 8.0)
    assert known < simulator.pre_coalescence_duration(_LIGHT, 1024.0, 8.0) - 10.0
    monkeypatch.setattr(simulator._waveform_factory, "post_coalescence_duration", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "MAX_PROJECTION_BLOCK_SAMPLES", 2**17)
    assert simulator.strain_start_duration(_LIGHT, 1024.0, 8.0) == known


def test_the_start_of_the_strain_is_unknown_when_the_unknown_end_decides_it(monkeypatch):
    """The part before coalescence fits one projection call; whether the whole buffer does, nobody says."""
    fs, f_min = 1024.0, 8.0
    simulator = _simulator("IMRPhenomXPHM", "numpy")
    buffer = simulator.pre_coalescence_duration(_HEAVY, fs, f_min)
    monkeypatch.setattr(simulator._waveform_factory, "post_coalescence_duration", lambda *args, **kwargs: None)
    assert simulator.strain_start_duration(_HEAVY, fs, f_min) is None
    # Where the end makes no difference, the start is known: with no rotation, or content from the buffer's start.
    assert simulator.strain_start_duration(_HEAVY, fs, f_min, earth_rotation=False) == buffer
    monkeypatch.setattr(simulator._waveform_factory, "signal_start_duration", lambda *args, **kwargs: None)
    assert simulator.strain_start_duration(_HEAVY, fs, f_min) == pytest.approx(buffer, abs=1.0 / fs)


def test_window_pieces_are_cut_from_one_stretch_up_to_its_limit(monkeypatch):
    """Overlapping pieces come from one generated stretch, and a new one is generated where it ends."""
    monkeypatch.setattr(module, "MAX_WINDOW_PIECE_SAMPLES", 250)
    fs = 8.0
    asked = []

    def generate(window):
        asked.append(window)
        t = window[0] + np.arange(round((window[1] - window[0]) * fs)) / fs
        return TimeSeries(t, t0=window[0], sample_rate=fs), TimeSeries(-t, t0=window[0], sample_rate=fs)

    pieces = _WindowPieces(generate, fs, merger=1e6)
    n, step = 100, 80
    for k in range(5):
        start = 1000.0 + k * step / fs
        plus, cross = pieces(start, n, (5 - k) * step + 20)
        np.testing.assert_array_equal(np.asarray(plus.data), start + np.arange(n) / fs)
        np.testing.assert_array_equal(np.asarray(cross.data), -np.asarray(plus.data))
        assert float(plus.t0) == start
    assert [round((b - a) * fs) for a, b in asked] == [250, 250, 100]


def test_a_window_generates_the_minutes_before_the_merger_apart():
    """The stretch before them ends clear of the merger, and the pieces that reach further share the next one."""
    fs = 8.0
    merger = 2000.0
    quiet_end = merger - module._MERGER_STRETCH_SECONDS
    asked = []

    def generate(window):
        asked.append(window)
        t = window[0] + np.arange(round((window[1] - window[0]) * fs)) / fs
        return TimeSeries(t, t0=window[0], sample_rate=fs), TimeSeries(-t, t0=window[0], sample_rate=fs)

    pieces = _WindowPieces(generate, fs, merger=merger)
    seconds, count = 100.0, 12
    for k in range(count):
        start = 1000.0 + k * seconds
        plus, _ = pieces(start, round(seconds * fs), round((count - k) * seconds * fs))
        np.testing.assert_array_equal(np.asarray(plus.data), start + np.arange(round(seconds * fs)) / fs)
    assert asked == [(1000.0, quiet_end), (1600.0, 1000.0 + count * seconds)]


def test_the_stretch_before_the_merger_stays_clear_of_it(monkeypatch, rates):
    """It is generated on the inspiral's band, so its blocks need no full rate, as those of a stretch with the merger do.

    A 22 + 17.6 binary from 2.5 Hz, near the heaviest whose buffer exceeds ``MAX_WHOLE_SIGNAL_SECONDS``: its margins
    are the longest.
    """
    params = {**_LIGHT, "detector_frame_mass_1": 22.0, "detector_frame_mass_2": 17.6}
    fs = 2048.0
    simulator = _simulator("IMRPhenomXPHM", "jax")

    def of(seconds: float) -> list[float]:
        rates.clear()
        monkeypatch.setattr(module, "_MERGER_STRETCH_SECONDS", seconds)
        monkeypatch.setattr(module, "MAX_PROJECTION_BLOCK_SAMPLES", round(256.0 * fs))
        simulator.simulate(
            params, ["E1"], sampling_frequency=fs, minimum_frequency=2.5, window=(_TC - 1200.0, _TC + 40.0)
        )
        return list(rates)

    apart, together = of(module._MERGER_STRETCH_SECONDS), of(1e9)
    assert len(apart) == len(together)
    assert apart[:2] == [256.0, 256.0]
    assert apart.count(fs) < together.count(fs)
