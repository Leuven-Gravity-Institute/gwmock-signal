"""``CBCSimulator`` simulates a source too long to project whole window by window.

A light binary from a low cutoff lasts longer than the projection takes
(:data:`~gwmock_signal.projection.network.MAX_LINEAR_SIDEREAL_SPAN_SECONDS`); ``needs_window`` says so,
and ``simulate(window=...)`` returns the projected strain of one window. The reference is the whole
signal's projected strain, for a binary short enough to project whole, at a rate well above its merger.
"""

from __future__ import annotations

import numpy as np
import pytest

from gwmock_signal.projection.network import MAX_LINEAR_SIDEREAL_SPAN_SECONDS, _project, _resolve_effects
from gwmock_signal.projection.resampling import DEFAULT_KAISER_BETA, DEFAULT_SINC_TAPS
from gwmock_signal.sampling_grid import SamplingGrid
from gwmock_signal.simulator import CBCSimulator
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
    import gwmock_signal.simulator as simulator_module

    simulator = _simulator(projection_backend=projection_backend)
    fs, f_min = 1024.0, 8.0
    params = {**_SHORT, "detector_frame_mass_1": 30.0, "detector_frame_mass_2": 24.0}
    grid = SamplingGrid(_TC - 128.0, fs)
    window = (_TC - 60.0, _TC + 4.0)
    kwargs = {"sampling_frequency": fs, "minimum_frequency": f_min, "output_grid": grid, "window": window}
    one = simulator.simulate(params, _DETECTORS, **kwargs)
    monkeypatch.setattr(simulator_module, "MAX_PROJECTION_BLOCK_SAMPLES", 2**14)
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
    import gwmock_signal.simulator as simulator_module

    simulator = _simulator(projection_backend=projection_backend)
    fs, f_min = 1024.0, 8.0
    params = {**_SHORT, "detector_frame_mass_1": 30.0, "detector_frame_mass_2": 24.0}
    grid = SamplingGrid(_TC - 128.0 + 0.3 / fs, fs)
    one = simulator.simulate(params, _DETECTORS, sampling_frequency=fs, minimum_frequency=f_min, output_grid=grid)
    monkeypatch.setattr(simulator_module, "MAX_PROJECTION_BLOCK_SAMPLES", 2**14)
    blocks = simulator.simulate(params, _DETECTORS, sampling_frequency=fs, minimum_frequency=f_min, output_grid=grid)
    lead = simulator._waveform_factory.signal_start_duration(
        "IMRPhenomXPHM", fs, f_min, **simulator_module._waveform_parameters(params)
    )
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
