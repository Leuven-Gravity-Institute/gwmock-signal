"""The LAL backend's time windows must be the whole buffer's waveform over the window.

A light binary from a low cutoff lasts days and cannot be generated whole; ``generate_td_window``
synthesises one window of it harmonic by harmonic, each from the band its chirp passes through during
the window. The references are the whole buffers of binaries short enough to generate whole, at a rate
above their merger frequency, so that the whole buffer itself carries no ringing from a cut at Nyquist.
"""

from __future__ import annotations

import math
import sys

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
from gwmock_signal.waveform.backends.lal import (
    _ALIGNED_AT_HIGHEST_FREQUENCY,
    _WINDOW_MODES,
    LALSimulationBackend,
    window_refusal,
)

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

#: Redshifted binary neutron stars, merging between 700 and 1000 Hz.
_NEUTRON_STARS = {
    "nearly equal": {"detector_frame_mass_1": 3.6, "detector_frame_mass_2": 3.3, "lambda_1": 300.0, "lambda_2": 500.0},
    "unequal and precessing": {
        "detector_frame_mass_1": 4.1,
        "detector_frame_mass_2": 2.6,
        "lambda_1": 150.0,
        "lambda_2": 2500.0,
    },
}
_NEUTRON_STARS["nearly equal"].update(spin_1x=0.0, spin_1y=0.0, spin_1z=0.02, spin_2x=0.0, spin_2y=0.0, spin_2z=0.01)

#: Windows relative to coalescence: in the inspiral, through the merger, and from before the buffer starts.
_WINDOWS = {"inspiral": (-700.0, -500.0), "late inspiral": (-400.0, -100.0), "merger": (-50.0, 2.0)}


def _params(approximant: str) -> dict:
    params = dict(_PARAMS)
    if approximant in ("IMRPhenomXAS", "IMRPhenomXHM"):  # aligned-spin models
        params.update(spin_1x=0.0, spin_1y=0.0, spin_2x=0.0, spin_2y=0.0)
    if approximant == "IMRPhenomXAS":
        params["waveform_arguments"] = {}
    if approximant == "IMRPhenomXP_NRTidalv3":
        params.update(_NEUTRON_STARS["unequal and precessing"])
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
    # A model placed by its highest frequency is asked for the grid's too, as the window path does.
    highest = [512.0] if approximant in _ALIGNED_AT_HIGHEST_FREQUENCY else []
    sequence = lal.CreateREAL8Vector(indices.size + len(highest))
    sequence.data = np.append(indices * delta_f, highest)
    sp, _ = lalsimulation.SimInspiralChooseFDWaveformSequence(
        params["coa_phase"], *masses, *spins, 2.0, distance, params["inclination"], lal_params, approx, sequence
    )
    uniform = np.asarray(hp.data.data)[indices]
    assert np.max(np.abs(np.asarray(sp.data.data)[: indices.size] - uniform)) <= 1e-12 * np.max(np.abs(uniform))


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
@pytest.mark.parametrize("name", sorted(_WINDOWS))
@pytest.mark.parametrize("stars", sorted(_NEUTRON_STARS))
def test_window_of_a_tidal_signal_matches_the_whole_buffer(stars, name):
    """Before the merger its band ends below the merger frequency, by which LALSimulation places the signal."""
    backend = LALSimulationBackend(f_ref=2.0)
    params = {**_PARAMS, **_NEUTRON_STARS[stars]}
    whole = backend.generate_td_waveform("IMRPhenomXP_NRTidalv3", _TC, _FS, _F_MIN, **params)["plus"]
    window = tuple(_TC + edge for edge in _WINDOWS[name])
    piece = backend.generate_td_window("IMRPhenomXP_NRTidalv3", _TC, _FS, _F_MIN, window, **params)["plus"]
    assert np.max(np.abs(np.asarray(piece.data))) > 1e-2 * np.max(np.abs(np.asarray(whole.data)))
    assert _max_difference(whole, piece) <= _TOLERANCE


@pytest.mark.requires_lalsuite
def test_a_band_of_a_tidal_signal_does_not_depend_on_where_it_ends():
    """The spectrum a window evaluates below the merger is that of a band up to the Nyquist frequency."""
    backend = LALSimulationBackend(f_ref=2.0)
    params = {**_PARAMS, **_NEUTRON_STARS["unequal and precessing"]}
    resolved = backend._resolve_parameters(_FS, _F_MIN, **params)
    freqs = np.arange(round(20.0 * 64), round(_FS / 2 * 64) + 1) / 64.0

    def spectrum(n_bins):
        group = [(2, 2), (2, -2)]
        return backend._window_spectrum(
            approximant="IMRPhenomXP_NRTidalv3",
            p=resolved,
            f_ref=2.0,
            freqs=freqs[:n_bins],
            k_first=0,
            bands=[(group, 0.0, 0.0, np.inf, np.inf, 0, n_bins - 1)],
            n_groups=1,
            cutoff_taper=(1.0, 2.0),
            nyquist=_FS / 2,
        )

    n_band = 30 * 64  # 20 to 50 Hz
    for band, full in zip(spectrum(n_band), spectrum(freqs.size), strict=True):
        assert band.size == n_band
        assert np.max(np.abs(band - full[:n_band])) <= 1e-12 * np.max(np.abs(full[:n_band]))


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("window", [(-3797.59375, -3597.59375), (-333.59375, -317.59375)], ids=["m3", "m1"])
def test_a_window_with_a_harmonic_at_one_frequency_matches_the_whole_buffer(monkeypatch, window):
    """A harmonic whose chirp has just passed the cutoff leaves one bin of the window's grid in its band."""
    bins = []
    bands = lal_backend._window_bands

    def recorded(**arguments):
        result = bands(**arguments)
        bins.extend(last - first + 1 for *_, first, last in result)
        return result

    monkeypatch.setattr(lal_backend, "_window_bands", recorded)
    whole, piece = _whole_and_window("IMRPhenomXPHM", window)
    assert min(bins) == 1, "the window no longer has a band of one bin"
    assert np.any(piece.data)
    assert _max_difference(whole, piece) < _TOLERANCE


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize(
    ("approximant", "order", "bin_frequency"),
    [
        (name, order, frequency)
        for name, modes in sorted(_WINDOW_MODES.items())
        for order in sorted({m for _, m in modes})
        for frequency in (5.0, 300.0, _FS / 2)
        # LALSimulation crashes for a band that starts above a tidal merger; a window's starts below it.
        if name not in _ALIGNED_AT_HIGHEST_FREQUENCY or frequency < _FS / 2
    ],
)
def test_a_band_of_one_bin_holds_the_value_of_a_wider_band(approximant, order, bin_frequency):
    """One bin alone, from the cutoff to Nyquist, is evaluated as it is among its neighbours."""
    backend = LALSimulationBackend(f_ref=2.0)
    delta_f, n_below = 1.0 / 64.0, 8
    k = round(bin_frequency / delta_f)
    modes = [pair for ell, m in _WINDOW_MODES[approximant] if m == order for pair in ((ell, m), (ell, -m))]

    def spectrum(k_first: int) -> np.ndarray:
        return np.array(
            backend._window_spectrum(
                approximant=approximant,
                p=backend._resolve_parameters(_FS, _F_MIN, **_params(approximant)),
                f_ref=2.0,
                freqs=np.arange(k_first, k + 1) * delta_f,
                k_first=k_first,
                bands=[(modes, 0.0, 0.0, _FS, _FS, k_first, k)],
                n_groups=len({m for _, m in _WINDOW_MODES[approximant]}),
                cutoff_taper=(1.0, 2.0),
                nyquist=_FS / 2,
            )
        )

    alone, among = spectrum(k), spectrum(k - n_below)
    assert alone.shape == (2, 1)
    assert np.all(alone != 0.0)
    np.testing.assert_allclose(alone[:, 0], among[:, -1], rtol=1e-12, atol=0.0)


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
    # ru_maxrss is in bytes on macOS and in KiB elsewhere.
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3 if sys.platform == "darwin" else 1024**2)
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


@pytest.mark.requires_lalsuite
def test_a_window_ending_off_the_sample_grid_holds_every_sample_before_its_end():
    """A window 1.25 samples long from a sample holds two samples: the end is excluded, never rounded."""
    backend = LALSimulationBackend(f_ref=2.0)
    start = _TC - 10.0
    piece = backend.generate_td_window(
        "IMRPhenomXAS", _TC, _FS, _F_MIN, (start, start + 1.25 / _FS), **_params("IMRPhenomXAS")
    )
    assert piece["plus"].n_samples == 2
    whole_samples = backend.generate_td_window(
        "IMRPhenomXAS", _TC, _FS, _F_MIN, (start, start + 2.0 / _FS), **_params("IMRPhenomXAS")
    )
    assert whole_samples["plus"].n_samples == 2


@pytest.mark.requires_lalsuite
def test_a_window_past_the_buffer_end_is_zero_there():
    """The whole buffer ends at tc + post; a window crossing that end is zero from there on, as before the start."""
    backend = LALSimulationBackend(f_ref=2.0)
    params = _params("IMRPhenomXAS")
    whole = backend.generate_td_waveform("IMRPhenomXAS", _TC, _FS, _F_MIN, **params)["plus"]
    end = float(whole.t0) + whole.n_samples / _FS
    piece = backend.generate_td_window("IMRPhenomXAS", _TC, _FS, _F_MIN, (end - 1.0, end + 1.0), **params)["plus"]
    data = np.asarray(piece.data)
    assert np.all(data[round(1.0 * _FS) :] == 0.0)
    # The buffer's last second holds only its alternating residue at Nyquist, 1.6e-27 (1.1e-6 of the peak); the
    # window holds it to within its own size. Starting the piece after coalescence gave 8.4e-4.
    assert _max_difference(whole, piece) < 2 * _TOLERANCE


@pytest.mark.requires_lalsuite
def test_a_window_through_the_merger_is_not_sized_by_reserved_padding(monkeypatch):
    """A ringdown_fraction reserving half the buffer after coalescence does not lengthen a merger window's transform."""
    lengths = []
    samples = lal_backend._window_samples

    def record(**kwargs):
        lengths.append(kwargs["n_piece"])
        return samples(**kwargs)

    monkeypatch.setattr(lal_backend, "_window_samples", record)
    backend = LALSimulationBackend(f_ref=2.0, ringdown_fraction=0.5)
    params = _params("IMRPhenomXAS")
    whole = backend.generate_td_waveform("IMRPhenomXAS", _TC, _FS, _F_MIN, **params)["plus"]
    post = float(whole.t0) + whole.n_samples / _FS - _TC
    assert post > 1000.0  # the reserved padding the window must not be sized by
    piece = backend.generate_td_window("IMRPhenomXAS", _TC, _FS, _F_MIN, (_TC - 50.0, _TC + 2.0), **params)["plus"]
    assert max(lengths) <= 2**20  # 2**22 when sized by the padding
    assert _max_difference(whole, piece) < _TOLERANCE


@pytest.mark.requires_lalsuite
def test_a_window_accepts_the_matching_approximant_selector_and_refuses_another(monkeypatch):
    """As the whole-waveform call does: a selector naming the model is consumed, a conflicting one refused."""
    from gwmock_signal.waveform import WaveformFactory

    received = {}

    def generate(self, *args, **params):
        received.update(params)
        return {}

    monkeypatch.setattr(LALSimulationBackend, "generate_td_window", generate)
    factory = WaveformFactory(backend=LALSimulationBackend(f_ref=2.0))
    kwargs = {"tc": _TC, "window": (_TC - 2.0, _TC), "sampling_frequency": _FS, "minimum_frequency": _F_MIN}
    factory.generate_window("IMRPhenomXAS", {**_params("IMRPhenomXAS"), "approximant": "IMRPhenomXAS"}, **kwargs)
    assert "approximant" not in received
    with pytest.raises(ValueError, match="conflicting approximant"):
        factory.generate_window("IMRPhenomXAS", {**_params("IMRPhenomXAS"), "approximant": "IMRPhenomXHM"}, **kwargs)
