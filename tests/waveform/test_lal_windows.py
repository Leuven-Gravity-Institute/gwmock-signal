"""The LAL backend's time windows must be the whole buffer's waveform over the window.

A light binary from a low cutoff lasts days and cannot be generated whole; ``generate_td_window``
synthesises one window of it harmonic by harmonic, each from the band its chirp passes through during
the window. The references are the whole buffers of binaries short enough to generate whole, at a rate
above their merger frequency, so that the whole buffer itself carries no ringing from a cut at Nyquist.
"""

from __future__ import annotations

import math

try:
    import lal
except ModuleNotFoundError as exc:  # Python 3.15: lalsuite does not install yet; its tests are skipped
    if exc.name != "lal":
        raise
    lal = None
try:
    import lalsimulation
except ModuleNotFoundError as exc:  # Python 3.15: lalsuite does not install yet; its tests are skipped
    if exc.name != "lalsimulation":
        raise
    lalsimulation = None
import numpy as np
import pytest

from gwmock_signal.waveform.backends import lal as lal_backend
from gwmock_signal.waveform.backends.lal import _WINDOW_MODES, LALSimulationBackend, window_refusal

_FS = 2048.0
_F_MIN = 5.0
_TC = 1_400_000_000.0
_TOLERANCE = 1e-6  # of the whole buffer's peak

#: A precessing stellar-mass binary: about 8000 s from 5 Hz, merging near 450 Hz, below 0.8 x Nyquist.
_PARAMS = {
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
    "waveform_arguments": {"PhenomXPHMThresholdMband": 0.0, "PhenomXHMThresholdMband": 0.0},
}

#: Windows relative to coalescence: in the inspiral, through the merger, and from before the buffer starts.
_WINDOWS = {"inspiral": (-700.0, -500.0), "late inspiral": (-400.0, -100.0), "merger": (-50.0, 2.0)}


def _params(approximant: str) -> dict:
    params = dict(_PARAMS)
    if approximant in ("IMRPhenomXAS", "IMRPhenomXHM"):  # aligned-spin models
        params.update(spin_1x=0.0, spin_1y=0.0, spin_2x=0.0, spin_2y=0.0)
    if approximant == "IMRPhenomXAS":
        params["waveform_arguments"] = {}
    return params


def _whole_and_window(approximant: str, window: tuple[float, float]):
    backend = LALSimulationBackend(f_ref=2.0)
    params = _params(approximant)
    whole = backend.generate_td_waveform(approximant, _TC, _FS, _F_MIN, **params)["plus"]
    piece = backend.generate_td_window(approximant, _TC, _FS, _F_MIN, (_TC + window[0], _TC + window[1]), **params)
    return whole, piece["plus"]


def _max_difference(whole, piece) -> float:
    """Largest difference over the window's samples inside the whole buffer, as a fraction of its peak."""
    reference = whole.crop(piece.t0, piece.t0 + piece.n_samples / _FS)
    offset = round((reference.t0 - piece.t0) * _FS)
    difference = np.asarray(piece.data)[offset : offset + reference.n_samples] - np.asarray(reference.data)
    return float(np.max(np.abs(difference)) / np.max(np.abs(np.asarray(whole.data))))


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("approximant", sorted(_WINDOW_MODES))
def test_frequency_sequence_matches_the_uniform_grid(approximant):
    """The window path's premise: the model evaluated at any frequency is what its uniform grid holds there."""
    params = _params(approximant)
    lal_params = lal.CreateDict()
    lal_backend._apply_waveform_arguments(lal_params, params["waveform_arguments"])
    approx = lalsimulation.GetApproximantFromString(approximant)
    masses = (params["detector_frame_mass_1"] * lal.MSUN_SI, params["detector_frame_mass_2"] * lal.MSUN_SI)
    spins = tuple(params[k] for k in ("spin_1x", "spin_1y", "spin_1z", "spin_2x", "spin_2y", "spin_2z"))
    distance = params["distance"] * 1e6 * lal.PC_SI
    delta_f = 1.0 / 64.0
    hp, _ = lalsimulation.SimInspiralChooseFDWaveform(
        *masses, *spins, distance, params["inclination"], params["coa_phase"], 0.0, 0.0, 0.0,
        delta_f, 10.0, 512.0, 2.0, lal_params, approx,
    )  # fmt: skip
    indices = np.arange(round(30 / delta_f), round(60 / delta_f))
    sequence = lal.CreateREAL8Vector(indices.size)
    sequence.data = indices * delta_f
    sp, _ = lalsimulation.SimInspiralChooseFDWaveformSequence(
        params["coa_phase"], *masses, *spins, 2.0, distance, params["inclination"], lal_params, approx, sequence
    )
    uniform = np.asarray(hp.data.data)[indices]
    assert np.max(np.abs(np.asarray(sp.data.data) - uniform)) <= 1e-12 * np.max(np.abs(uniform))


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("approximant", ["IMRPhenomXPHM", "IMRPhenomXHM"])
def test_harmonic_groups_sum_to_the_whole_model(approximant):
    """Harmonic groups sum to the whole model."""
    params = _params(approximant)
    approx = lalsimulation.GetApproximantFromString(approximant)
    masses = (params["detector_frame_mass_1"] * lal.MSUN_SI, params["detector_frame_mass_2"] * lal.MSUN_SI)
    spins = tuple(params[k] for k in ("spin_1x", "spin_1y", "spin_1z", "spin_2x", "spin_2y", "spin_2z"))
    sequence = lal.CreateREAL8Vector(500)
    sequence.data = np.linspace(20.0, 200.0, 500)

    def evaluate(modes):
        lal_params = lal.CreateDict()
        arguments = dict(params["waveform_arguments"])
        if modes is not None:
            arguments["ModeArray"] = modes
        lal_backend._apply_waveform_arguments(lal_params, arguments)
        hp, _ = lalsimulation.SimInspiralChooseFDWaveformSequence(
            0.4, *masses, *spins, 2.0, 500e6 * lal.PC_SI, 0.8, lal_params, approx, sequence
        )
        return np.asarray(hp.data.data)

    whole = evaluate(None)
    groups: dict[int, list[tuple[int, int]]] = {}
    for ell, m in _WINDOW_MODES[approximant]:
        groups.setdefault(m, []).extend([(ell, m), (ell, -m)])
    summed = sum(evaluate(tuple(group)) for group in groups.values())
    assert np.max(np.abs(summed - whole)) <= 1e-12 * np.max(np.abs(whole))


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("approximant", ["IMRPhenomXPHM", "IMRPhenomXHM", "IMRPhenomXAS"])
@pytest.mark.parametrize("name", sorted(_WINDOWS))
def test_window_matches_the_whole_buffer(approximant, name):
    """Window matches the whole buffer."""
    whole, piece = _whole_and_window(approximant, _WINDOWS[name])
    assert piece.t0 == _TC + _WINDOWS[name][0]
    assert piece.n_samples == round((_WINDOWS[name][1] - _WINDOWS[name][0]) * _FS)
    assert _max_difference(whole, piece) <= _TOLERANCE


@pytest.mark.requires_lalsuite
def test_window_before_the_buffer_is_zero_there_and_matches_inside():
    """Window before the buffer is zero there and matches inside."""
    backend = LALSimulationBackend(f_ref=2.0)
    whole = backend.generate_td_waveform("IMRPhenomXPHM", _TC, _FS, _F_MIN, **_PARAMS)["plus"]
    start = whole.t0 - 10.0
    piece = backend.generate_td_window("IMRPhenomXPHM", _TC, _FS, _F_MIN, (start, start + 200.0), **_PARAMS)["plus"]
    before = np.asarray(piece.data)[: round(10.0 * _FS)]
    assert np.all(before == 0.0)
    assert _max_difference(whole, piece) <= _TOLERANCE


@pytest.mark.requires_lalsuite
def test_window_outside_the_buffer_is_zero():
    """Window outside the buffer is zero."""
    backend = LALSimulationBackend(f_ref=2.0)
    piece = backend.generate_td_window("IMRPhenomXPHM", _TC, _FS, _F_MIN, (_TC + 100.0, _TC + 200.0), **_PARAMS)
    assert piece["plus"].n_samples == round(100.0 * _FS)
    assert not np.any(np.asarray(piece["plus"].data))
    assert not np.any(np.asarray(piece["cross"].data))


@pytest.mark.requires_lalsuite
def test_too_narrow_a_margin_is_detected(monkeypatch):
    """The comparison discriminates: a window synthesised with a margin of one resolution misses by far more."""
    monkeypatch.setattr(lal_backend, "WINDOW_RESOLUTION_MARGINS", 1.0)
    whole, piece = _whole_and_window("IMRPhenomXPHM", _WINDOWS["inspiral"])
    assert _max_difference(whole, piece) > 100 * _TOLERANCE


@pytest.mark.requires_lalsuite
def test_a_window_one_sample_off_is_detected():
    """A window one sample off is detected."""
    whole, piece = _whole_and_window("IMRPhenomXPHM", _WINDOWS["late inspiral"])
    shifted = piece.with_data(np.roll(np.asarray(piece.data), 1))
    assert _max_difference(whole, shifted) > 100 * _TOLERANCE


@pytest.mark.requires_lalsuite
def test_unsupported_approximant_and_empty_window_are_refused():
    """Unsupported approximant and empty window are refused."""
    backend = LALSimulationBackend(f_ref=2.0)
    with pytest.raises(ValueError, match="cannot be generated in windows"):
        backend.generate_td_window("IMRPhenomD", _TC, _FS, _F_MIN, (_TC - 10.0, _TC), **_params("IMRPhenomXAS"))
    with pytest.raises(ValueError, match="empty window"):
        backend.generate_td_window("IMRPhenomXPHM", _TC, _FS, _F_MIN, (_TC, _TC), **_PARAMS)
    assert backend.supports_windows("IMRPhenomXPHM")
    assert not backend.supports_windows("IMRPhenomD")


@pytest.mark.requires_lalsuite
@pytest.mark.slow
def test_windows_of_a_binary_too_long_to_generate_whole_stay_small():
    """Windows of a binary too long to generate whole are finite, nonzero, abut, and stay small.

    A 2.46 + 0.45 solar-mass binary (detector frame) from 2.5 Hz: its whole buffer is sized for the (4, 4)
    harmonic, 1.05e6 s, ~8.6e9 samples at 8192 Hz. The quadrupole enters the band ~81,000 s before merger, the
    (4, 4) harmonic ~514,000 s before. A window where only the (4, 4) harmonic is in band, and two consecutive
    windows of the quadrupole.
    """
    import resource

    backend = LALSimulationBackend(f_ref=2.0)
    params = {
        "detector_frame_mass_1": 2.456,
        "detector_frame_mass_2": 0.449,
        "distance": 2800.0,
        "inclination": 0.5,
        "waveform_arguments": {"PhenomXPHMThresholdMband": 0.0, "PhenomXHMThresholdMband": 0.0},
    }
    fs = 8192.0
    assert backend.buffer_duration("IMRPhenomXPHM", fs, 2.5, **params) > 1e6
    early = backend.generate_td_window("IMRPhenomXPHM", _TC, fs, 2.5, (_TC - 400_000.0, _TC - 397_952.0), **params)
    start = _TC - 60_000.0
    first = backend.generate_td_window("IMRPhenomXPHM", _TC, fs, 2.5, (start, start + 2048.0), **params)["plus"]
    second = backend.generate_td_window("IMRPhenomXPHM", _TC, fs, 2.5, (start + 2048.0, start + 4096.0), **params)
    for series in (early["plus"], first):
        data = np.asarray(series.data)
        assert series.n_samples == round(2048.0 * fs)
        assert np.all(np.isfinite(data))
        assert np.any(data)
    assert np.max(np.abs(np.asarray(early["plus"].data))) < np.max(np.abs(np.asarray(first.data)))
    # Consecutive windows abut: the step from the last sample of one to the first of the next is no larger
    # than the steps between adjacent samples inside a window.
    step = abs(float(second["plus"].data[0]) - float(first.data[-1]))
    assert step <= 2 * np.max(np.abs(np.diff(np.asarray(first.data)[-64:])))
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    assert peak_gb < 8.0, f"peak memory {peak_gb:.1f} GB"
    assert math.isfinite(peak_gb)


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize(
    ("approximant", "arguments", "named"),
    [
        ("IMRPhenomXPHM", {}, "PhenomXPHMThresholdMband=0, PhenomXHMThresholdMband=0"),
        ("IMRPhenomXPHM", {"PhenomXPHMThresholdMband": 0.0}, "PhenomXHMThresholdMband=0"),
        ("IMRPhenomXHM", {"PhenomXHMThresholdMband": 1e-3}, "PhenomXHMThresholdMband=0"),
    ],
)
def test_a_window_with_multibanding_on_is_refused(approximant, arguments, named):
    """A window is the exact model; with multibanding on the whole buffer is not, so the window is refused."""
    backend = LALSimulationBackend(f_ref=2.0)
    params = {**_params(approximant), "waveform_arguments": arguments}
    with pytest.raises(ValueError, match=f"multibanding off.*{named}"):
        backend.generate_td_window(approximant, _TC, _FS, _F_MIN, (_TC - 100.0, _TC - 50.0), **params)


@pytest.mark.parametrize("approximant", ["IMRPhenomXP", "IMRPhenomXAS"])
def test_a_model_without_multibanding_thresholds_is_never_refused_a_window(approximant):
    """IMRPhenomXP and IMRPhenomXAS read neither threshold, so a window needs none set."""
    assert window_refusal(approximant, None) is None
    assert window_refusal(approximant, {"PhenomXPHMThresholdMband": 1e-3}) is None
