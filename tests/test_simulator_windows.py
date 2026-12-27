"""``CBCSimulator`` simulates a source too long to project whole window by window.

A light binary from a low cutoff lasts longer than the projection takes
(:data:`~gwmock_signal.projection.network.MAX_LINEAR_SIDEREAL_SPAN_SECONDS`); ``needs_window`` says so,
and ``simulate(window=...)`` returns the projected strain of one window. The reference is the whole
signal's projected strain, for a binary short enough to project whole, at a rate well above its merger.
"""

from __future__ import annotations

import numpy as np
import pytest

from gwmock_signal.injection.core import _inject as simulator_inject
from gwmock_signal.projection.network import MAX_LINEAR_SIDEREAL_SPAN_SECONDS, _project, _resolve_effects
from gwmock_signal.projection.resampling import DEFAULT_KAISER_BETA, DEFAULT_SINC_TAPS
from gwmock_signal.sampling_grid import SamplingGrid
from gwmock_signal.simulator import (
    MAX_WHOLE_SIGNAL_SECONDS,
    MIN_WINDOW_SECONDS,
    CBCSimulator,
    _waveform_parameters,
)
from gwmock_signal.timeseries import TimeSeries
from gwmock_signal.waveform.backends.lal import LALSimulationBackend

pytestmark = pytest.mark.requires_lalsuite

_TC = 1_400_000_000.0
_DETECTORS = ["H1", "L1"]
_ARGUMENTS = {"PhenomXPHMThresholdMband": 0.0, "PhenomXHMThresholdMband": 0.0}
_SHORT = {
    "detector_frame_mass_1": 6.0,
    "detector_frame_mass_2": 4.0,
    "spin_1x": 0.3,
    "spin_1y": 0.1,
    "spin_1z": 0.2,
    "spin_2x": -0.1,
    "spin_2y": 0.2,
    "spin_2z": 0.1,
    "distance": 500.0,
    "inclination": 0.8,
    "coa_phase": 0.4,
    "coa_time": _TC,
    "right_ascension": 1.2,
    "declination": -0.4,
    "polarization_angle": 0.7,
    "waveform_arguments": _ARGUMENTS,
}
_LONG = {
    "detector_frame_mass_1": 2.456,
    "detector_frame_mass_2": 0.449,
    "distance": 2800.0,
    "inclination": 0.5,
    "coa_time": _TC,
    "right_ascension": 1.2,
    "declination": -0.4,
    "polarization_angle": 0.7,
    "waveform_arguments": _ARGUMENTS,
}


def _simulator(model: str = "IMRPhenomXPHM", projection_backend: str = "numpy") -> CBCSimulator:
    return CBCSimulator(model, waveform_backend=LALSimulationBackend(f_ref=2.0), projection_backend=projection_backend)


def test_needs_window_only_beyond_the_projection_limit():
    """Needs window only beyond the projection limit."""
    simulator = _simulator()
    assert not simulator.needs_window(_SHORT, 4096.0, 10.0)
    assert simulator.needs_window(_LONG, 8192.0, 2.5)
    pre = simulator.pre_coalescence_duration(_LONG, 8192.0, 2.5)
    post = simulator.post_coalescence_duration(_LONG, 8192.0, 2.5)
    assert pre + post > MAX_LINEAR_SIDEREAL_SPAN_SECONDS


def test_needs_window_refuses_a_long_signal_of_a_model_without_windows():
    """Needs window refuses a long signal of a model without windows."""
    params = {key: value for key, value in _LONG.items() if key != "waveform_arguments"}
    with pytest.raises(ValueError, match="cannot be generated in time windows"):
        _simulator("IMRPhenomD").needs_window(params, 8192.0, 2.5)


#: From 2.5 Hz: a buffer of 8192 s, the shortest above ``MAX_WHOLE_SIGNAL_SECONDS``, with content for 4184 s of it.
_HOURS = {**_SHORT, "detector_frame_mass_1": 22.0, "detector_frame_mass_2": 17.6}
#: From 2.5 Hz: a buffer of 4096 s, the longest below it.
_AN_HOUR = {**_SHORT, "detector_frame_mass_1": 28.0, "detector_frame_mass_2": 22.4}


def _length(simulator: CBCSimulator, params: dict, fs: float = 8192.0, f_min: float = 2.5) -> float:
    return simulator.pre_coalescence_duration(params, fs, f_min) + simulator.post_coalescence_duration(
        params, fs, f_min
    )


def test_a_signal_of_hours_needs_windows_if_they_are_long():
    """Windows are for a signal above the limit, and only for a caller whose windows are long enough to gain."""
    simulator = _simulator()
    assert 8192.0 <= _length(simulator, _HOURS) < 8200.0
    assert 4096.0 <= _length(simulator, _AN_HOUR) < 4100.0
    assert simulator.needs_window(_HOURS, 8192.0, 2.5, window_duration=2048.0)
    assert not simulator.needs_window(_AN_HOUR, 8192.0, 2.5, window_duration=2048.0)
    assert not simulator.needs_window(_HOURS, 8192.0, 2.5, window_duration=16.0)
    assert not simulator.needs_window(_HOURS, 8192.0, 2.5)
    # Above what the projection takes, windows of any length are needed.
    assert simulator.needs_window(_LONG, 8192.0, 2.5, window_duration=16.0)


def test_the_limits_of_the_choice_between_whole_and_windows(monkeypatch):
    """A signal at the limit stays whole, and a window at its limit is long enough."""
    simulator = _simulator()
    monkeypatch.setattr(simulator, "post_coalescence_duration", lambda *_: 0.0)

    def needs_window(length: float, window: float) -> bool:
        monkeypatch.setattr(simulator, "pre_coalescence_duration", lambda *_: length)
        return simulator.needs_window(_HOURS, 8192.0, 2.5, window_duration=window)

    above = np.nextafter(MAX_WHOLE_SIGNAL_SECONDS, np.inf)
    assert not needs_window(MAX_WHOLE_SIGNAL_SECONDS, MIN_WINDOW_SECONDS)
    assert needs_window(above, MIN_WINDOW_SECONDS)
    assert not needs_window(above, np.nextafter(MIN_WINDOW_SECONDS, 0.0))
    assert not needs_window(MAX_LINEAR_SIDEREAL_SPAN_SECONDS, 16.0)
    assert needs_window(np.nextafter(MAX_LINEAR_SIDEREAL_SPAN_SECONDS, np.inf), 16.0)


@pytest.mark.parametrize(
    ("model", "arguments"),
    [
        ("IMRPhenomPv2", {}),
        ("IMRPhenomXP_NRTidalv3", {}),
        ("IMRPhenomXPHM", {}),
        ("IMRPhenomXPHM", {"PhenomXPHMThresholdMband": 0.0}),
    ],
    ids=["no-windows", "tidal-multibanding", "multibanding", "half-of-the-multibanding"],
)
def test_a_signal_of_hours_that_windows_do_not_serve_stays_whole(model, arguments):
    """Without an error, although the caller's windows are long enough: the projection still takes it whole."""
    simulator = _simulator(model)
    params = {**_HOURS, "waveform_arguments": arguments}
    if model == "IMRPhenomPv2":
        params.update(detector_frame_mass_1=6.0, detector_frame_mass_2=5.0)
    if model == "IMRPhenomXP_NRTidalv3":
        params.update(detector_frame_mass_1=1.6, detector_frame_mass_2=1.4, lambda_1=300.0, lambda_2=500.0)
    f_min = 5.0 if model == "IMRPhenomXP_NRTidalv3" else 2.5
    assert MAX_WHOLE_SIGNAL_SECONDS < _length(simulator, params, f_min=f_min) <= MAX_LINEAR_SIDEREAL_SPAN_SECONDS
    assert simulator.needs_window(params, 8192.0, f_min, window_duration=2048.0) is False


#: Redshifted neutron stars from 2.5 Hz: a buffer of 8192 s.
_NEUTRON_STARS_OF_HOURS = {
    **_HOURS,
    "detector_frame_mass_1": 6.5,
    "detector_frame_mass_2": 5.5,
    "lambda_1": 100.0,
    "lambda_2": 300.0,
}


@pytest.mark.slow
@pytest.mark.parametrize(
    ("model", "params"),
    [("IMRPhenomXPHM", _HOURS), ("IMRPhenomXP_NRTidalv3", _NEUTRON_STARS_OF_HOURS)],
    ids=["black-holes", "neutron-stars"],
)
def test_the_joined_windows_of_a_signal_of_hours_are_the_whole_signal(model, params):
    """2048 s windows of a precessing binary from 2.5 Hz, merger included, joined, against the signal whole.

    Measured 2.2e-7 of the detector's peak at worst for the black holes, in the window with the merger.
    """
    pytest.importorskip("jax")
    simulator = _simulator(model, projection_backend="jax")
    fs, width = 2048.0, 2048.0
    grid = SamplingGrid(_TC - 500.0, fs)
    settings = {"sampling_frequency": fs, "minimum_frequency": 2.5, "output_grid": grid}
    assert simulator.needs_window(params, fs, 2.5, window_duration=width)
    whole = simulator.simulate(params, ["E1"], **settings)["E1"]
    # Four windows from before the content to after the buffer's end.
    start = grid.epoch - 3.0 * width
    joined = [
        simulator.simulate(params, ["E1"], window=(start + k * width, start + (k + 1) * width), **settings)["E1"]
        for k in range(4)
    ]
    assert float(joined[0].t0) == start < float(whole.t0)
    windows = np.concatenate([np.asarray(piece.data) for piece in joined])
    reference = np.zeros(windows.size)
    first = round((float(whole.t0) - start) * fs)
    reference[first : first + whole.n_samples] = np.asarray(whole.data)
    assert np.max(np.abs(windows - reference)) < 1e-6 * np.max(np.abs(reference))


def test_a_window_is_projected_with_earth_rotation_only():
    """A window is projected with earth rotation only."""
    from gwmock_signal.projection.effects import ProjectionEffects

    with pytest.raises(ValueError, match="earth_rotation on only"):
        _simulator().simulate(
            _SHORT,
            _DETECTORS,
            sampling_frequency=4096.0,
            minimum_frequency=10.0,
            window=(_TC - 20.0, _TC),
            effects=ProjectionEffects(earth_rotation=False),
        )


def test_without_a_window_simulate_is_the_whole_signal_path():
    """Bit for bit what the whole-signal path computed before windows existed: generation, then projection."""
    simulator = _simulator()
    fs, f_min = 1024.0, 20.0
    params = dict(_SHORT)
    grid = SamplingGrid(_TC - 64.0, fs)
    result = simulator.simulate(params, _DETECTORS, sampling_frequency=fs, minimum_frequency=f_min, output_grid=grid)
    hp, hc = simulator.generate_polarizations(params, fs, f_min)
    expected = _project(
        {"plus": hp, "cross": hc},
        _DETECTORS,
        right_ascension=params["right_ascension"],
        declination=params["declination"],
        polarization_angle=params["polarization_angle"],
        effects=_resolve_effects(None, earth_rotation=None, finite_arm_length=None, caller="test"),
        backend="numpy",
        sinc_taps=DEFAULT_SINC_TAPS,
        kaiser_beta=DEFAULT_KAISER_BETA,
        tapered=simulator.polarizations_tapered(params, fs),
        ephemeris=simulator.ephemeris,
        reference_time=simulator.timing_reference(params),
        output_grid=grid,
        fixed_lengths=simulator.fixed_device_lengths,
    )
    for name in _DETECTORS:
        assert result[name].t0 == expected[name].t0
        np.testing.assert_array_equal(np.asarray(result[name].data), np.asarray(expected[name].data))


@pytest.mark.slow
@pytest.mark.parametrize("projection_backend", ["numpy", "jax"])
def test_a_window_of_the_projected_strain_matches_the_whole_projection(projection_backend):
    """Windowed projected strain equals the whole signal's projection over each window.

    A 30 + 24 binary from 8 Hz at 1024 Hz, short enough to project whole: the inspiral, the merger, and the
    ringdown windows, each against the same samples of the whole projected signal. Measured 3e-5 of the
    detector's peak at worst, at a window's edge.
    """
    if projection_backend == "jax":
        pytest.importorskip("jax")
    simulator = _simulator(projection_backend=projection_backend)
    fs, f_min = 1024.0, 8.0
    params = {**_SHORT, "detector_frame_mass_1": 30.0, "detector_frame_mass_2": 24.0}
    grid = SamplingGrid(_TC - 128.0, fs)
    whole = simulator.simulate(params, _DETECTORS, sampling_frequency=fs, minimum_frequency=f_min, output_grid=grid)
    for start, end in ((-30.0, -10.0), (-10.0, 0.0), (-2.0, 2.0), (0.0, 16.0)):
        windowed = simulator.simulate(
            params,
            _DETECTORS,
            sampling_frequency=fs,
            minimum_frequency=f_min,
            output_grid=grid,
            window=(_TC + start, _TC + end),
        )
        for name in _DETECTORS:
            piece = windowed[name]
            assert piece.n_samples == round((end - start) * fs)
            assert piece.t0 == pytest.approx(_TC + start, abs=0.5 / fs)
            first = round((float(piece.t0) - float(whole[name].t0)) * fs)
            reference = np.asarray(whole[name].data)[first : first + piece.n_samples]
            reference = np.pad(reference, (0, piece.n_samples - reference.size))
            peak = np.max(np.abs(np.asarray(whole[name].data)))
            assert np.max(np.abs(np.asarray(piece.data) - reference)) < 1e-4 * peak, (name, start, end)


def test_an_empty_window_is_refused():
    """A window that ends where it starts holds no samples, and says so."""
    with pytest.raises(ValueError, match="empty window"):
        _simulator().simulate(
            _LONG, _DETECTORS, sampling_frequency=1024.0, minimum_frequency=2.5, window=(_TC - 10.0, _TC - 10.0)
        )


def test_needs_window_refuses_a_long_signal_with_multibanding_on():
    """A signal that needs windows with multibanding left on is refused, naming the thresholds to set."""
    params = {key: value for key, value in _LONG.items() if key != "waveform_arguments"}
    with pytest.raises(ValueError, match="PhenomXPHMThresholdMband=0"):
        _simulator().needs_window(params, 8192.0, 2.5)


@pytest.mark.slow
@pytest.mark.parametrize("projection_backend", ["numpy", "jax"])
def test_a_window_over_several_blocks_matches_the_window_in_one_block(monkeypatch, projection_backend):
    """A window projected in blocks, each from its own band-synthesized piece, matches it projected in one block.

    A 30 + 24 binary from 8 Hz at 1024 Hz, its last 60 s and ringdown: one block at the default length, then four
    at 2**14 samples (16 s), seams falling in the inspiral and through merger. At 16 s a piece is many times the
    merger's timescale and the blocks agree to 2.3e-5 of the detector's peak (measured); at 2**13 samples (8 s) a
    piece is barely longer than the merger and the agreement falls to 2e-3, so the length is not lowered further.
    """
    if projection_backend == "jax":
        pytest.importorskip("jax")
    simulator = _simulator(projection_backend=projection_backend)
    fs, f_min = 1024.0, 8.0
    params = {**_SHORT, "detector_frame_mass_1": 30.0, "detector_frame_mass_2": 24.0}
    grid = SamplingGrid(_TC - 128.0, fs)
    window = (_TC - 60.0, _TC + 4.0)
    kwargs = {"sampling_frequency": fs, "minimum_frequency": f_min, "output_grid": grid, "window": window}
    one = simulator.simulate(params, _DETECTORS, **kwargs)
    monkeypatch.setattr("gwmock_signal.simulator.MAX_PROJECTION_BLOCK_SAMPLES", 2**14)
    blocks = simulator.simulate(params, _DETECTORS, **kwargs)
    for name in _DETECTORS:
        whole, blocked = np.asarray(one[name].data), np.asarray(blocks[name].data)
        assert float(blocks[name].t0) == float(one[name].t0)
        assert blocked.size == whole.size == round(64.0 * fs)
        assert np.max(np.abs(blocked - whole)) < 5e-5 * np.max(np.abs(whole)), name


@pytest.mark.parametrize("projection_backend", ["numpy", "jax"])
def test_a_long_signal_is_projected_in_blocks_as_in_one_call(monkeypatch, projection_backend):
    """Block-wise projection matches the one-call projection, on an output lattice off the polarizations' own.

    The block length is lowered to 16 s so a 30 + 24 binary from 8 Hz at 1024 Hz (a 256 s buffer) is projected in
    blocks. They start where the waveform's content begins, so the padding at the head of the buffer is not
    projected. That padding holds the transform's wrap-around of the ringdown, largest at the
    buffer's first samples (1.1e-5 and 2.4e-5 of the detector's peak in H1 and L1) and below 1e-6 of it in the
    10 s before the blocks start. The rest agrees sample for sample to 1e-5 of the peak (measured 4e-6, at the end of the buffer).
    """
    if projection_backend == "jax":
        pytest.importorskip("jax")
    simulator = _simulator(projection_backend=projection_backend)
    fs, f_min = 1024.0, 8.0
    params = {**_SHORT, "detector_frame_mass_1": 30.0, "detector_frame_mass_2": 24.0}
    grid = SamplingGrid(_TC - 128.0 + 0.3 / fs, fs)
    one = simulator.simulate(params, _DETECTORS, sampling_frequency=fs, minimum_frequency=f_min, output_grid=grid)
    monkeypatch.setattr("gwmock_signal.simulator.MAX_PROJECTION_BLOCK_SAMPLES", 2**14)
    blocks = simulator.simulate(params, _DETECTORS, sampling_frequency=fs, minimum_frequency=f_min, output_grid=grid)
    lead = simulator._waveform_factory.signal_start_duration("IMRPhenomXPHM", fs, f_min, **_waveform_parameters(params))
    for name in _DETECTORS:
        whole, blocked = np.asarray(one[name].data), np.asarray(blocks[name].data)
        peak = np.max(np.abs(whole))
        skip = (float(blocks[name].t0) - float(one[name].t0)) * fs
        assert skip == pytest.approx(round(skip), abs=1e-6)
        skip = round(skip)
        # The padding is skipped: the blocks start within the projection's padding of where the content begins.
        assert skip > 0
        assert float(blocks[name].t0) == pytest.approx(_TC - lead, abs=2.0)
        assert abs(skip + blocked.size - whole.size) <= 1
        head = np.abs(whole[:skip])
        assert np.argmax(head) < fs, name  # the wrap-around sits at the buffer's first samples
        assert np.max(head) < 5e-5 * peak, name
        assert np.max(np.abs(whole[skip - round(10 * fs) : skip])) < 1e-6 * peak, name
        n = min(whole.size - skip, blocked.size)
        assert np.max(np.abs(blocked[:n] - whole[skip : skip + n])) < 1e-5 * peak, name


def _record_window_requests(monkeypatch) -> list[tuple[int, tuple]]:
    """Replace window generation by zeros, recording each request's sample count and the harmonics it reads."""
    calls: list[tuple[int, tuple]] = []

    def generate(self, params, sampling_frequency, minimum_frequency, window):
        n = round((window[1] - window[0]) * sampling_frequency)
        calls.append((n, tuple(params["waveform_arguments"].get("ModeArray") or ())))
        zeros = TimeSeries(np.zeros(n), t0=window[0], sample_rate=sampling_frequency)
        return zeros, zeros

    monkeypatch.setattr(CBCSimulator, "generate_window_polarizations", generate)
    return calls


def test_a_short_window_generates_only_a_little_more_than_itself(monkeypatch):
    """The block is no longer than the window: one second is not padded to a full block of 2**21 samples."""
    calls = _record_window_requests(monkeypatch)
    fs = 1024.0
    _simulator().simulate(_SHORT, _DETECTORS, sampling_frequency=fs, minimum_frequency=10.0, window=(_TC - 1.0, _TC))
    assert len(calls) == 1
    assert calls[0][0] < round(30.0 * fs)  # the second, the projection's margins and the tapers


def test_a_block_and_its_margins_stay_within_the_projection_span(monkeypatch):
    """At a low rate a block of 2**21 samples would outlast the rotating projection's span; it is cut to fit."""
    calls = _record_window_requests(monkeypatch)
    monkeypatch.setattr("gwmock_signal.simulator.MAX_WINDOW_PIECE_SAMPLES", 1)  # each piece generated on its own
    monkeypatch.setattr("gwmock_signal.simulator.MAX_LINEAR_SIDEREAL_SPAN_SECONDS", 100.0)
    fs = 64.0
    window = (_TC - 300.0, _TC)
    result = _simulator().simulate(_SHORT, _DETECTORS, sampling_frequency=fs, minimum_frequency=10.0, window=window)
    assert len(calls) > 3
    assert all(n <= round(100.0 * fs) for n, _ in calls)
    assert all(result[name].n_samples == round(300.0 * fs) for name in _DETECTORS)


@pytest.mark.parametrize("projection_backend", ["numpy", "jax"])
def test_a_capped_block_fits_the_projection_span_with_its_padding(monkeypatch, projection_backend):
    """The cap counts the interpolation padding the projection adds at each end, so the device path accepts it."""
    if projection_backend == "jax":
        pytest.importorskip("jax")
    calls = _record_window_requests(monkeypatch)
    monkeypatch.setattr("gwmock_signal.simulator.MAX_WINDOW_PIECE_SAMPLES", 1)  # each piece generated on its own
    monkeypatch.setattr("gwmock_signal.simulator.MAX_LINEAR_SIDEREAL_SPAN_SECONDS", 100.0)
    monkeypatch.setattr("gwmock_signal.projection.network.MAX_LINEAR_SIDEREAL_SPAN_SECONDS", 100.0)
    fs = 64.0
    window = (_TC - 300.0, _TC)
    result = _simulator(projection_backend=projection_backend).simulate(
        _SHORT, _DETECTORS, sampling_frequency=fs, minimum_frequency=10.0, window=window
    )
    assert len(calls) > 3
    assert all(result[name].n_samples == round(300.0 * fs) for name in _DETECTORS)


def test_a_one_shot_mode_array_reaches_every_block(monkeypatch):
    """An iterator of harmonics is read once per simulation, so every block gets the same harmonics."""
    calls = _record_window_requests(monkeypatch)
    monkeypatch.setattr("gwmock_signal.simulator.MAX_WINDOW_PIECE_SAMPLES", 1)  # each piece generated on its own
    monkeypatch.setattr("gwmock_signal.simulator.MAX_PROJECTION_BLOCK_SAMPLES", 2**12)
    modes = iter([(2, 2), (2, -2)])
    params = {**_SHORT, "waveform_arguments": {**_ARGUMENTS, "ModeArray": modes}}
    _simulator().simulate(
        params, _DETECTORS, sampling_frequency=1024.0, minimum_frequency=10.0, window=(_TC - 20.0, _TC)
    )
    assert len(calls) > 1
    assert all(harmonics == ((2, 2), (2, -2)) for _, harmonics in calls)
    assert params["waveform_arguments"]["ModeArray"] is modes  # the caller's mapping is left as it was


def test_a_window_is_injected_as_an_untapered_crop(monkeypatch):
    """A window can cut through the signal, so injection does not treat its ends as tapered to zero."""
    _record_window_requests(monkeypatch)
    flags = []
    inject = simulator_inject

    def record(*args, **kwargs):
        flags.append(kwargs["tapered"])
        return inject(*args, **kwargs)

    monkeypatch.setattr("gwmock_signal.simulator._inject", record)
    fs = 1024.0
    background = {
        name: TimeSeries(np.zeros(round(4.0 * fs)), t0=_TC - 4.0 + 0.5 / fs, sample_rate=fs) for name in _DETECTORS
    }
    _simulator().simulate(
        _SHORT, _DETECTORS, background, sampling_frequency=fs, minimum_frequency=10.0, window=(_TC - 4.0, _TC)
    )
    assert flags == [False, False]
