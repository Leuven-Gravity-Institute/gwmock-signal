"""The ripple backend gives one signal for both labellings of a binary's two bodies.

ripple takes the chirp mass and the symmetric mass ratio, which do not tell which body is the
heavier one, and gives the spin and the tidal deformability of its body 1 to the heavier. The
tests name the lighter body first, and compare with the other labelling and with LALSimulation,
which is given the masses themselves.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ripplegw", reason="ripplegw not installed")

from gwmock_signal.projection.effects import ProjectionEffects
from gwmock_signal.waveform.backends import RippleBackend, ripple

_FS = 2048.0
_COMMON = {"luminosity_distance": 400.0, "inclination": 0.9, "coa_phase": 0.7}
_SKY = {"right_ascension": 1.375, "declination": -1.211, "polarization_angle": 2.659}


def _f_min(approximant: str) -> float:
    """Return where the signal starts: higher for neutron stars, which last for minutes from 20 Hz."""
    return 40.0 if approximant in ripple._TIDAL_MODELS else 20.0


def _heavier_first(approximant: str) -> dict[str, float]:
    """Return a binary whose two bodies differ in everything that the model takes."""
    if approximant in ripple._TIDAL_MODELS:
        return {
            "detector_frame_mass_1": 1.8,
            "detector_frame_mass_2": 1.3,
            "spin_1z": 0.05,
            "spin_2z": -0.03,
            "lambda_1": 300.0,
            "lambda_2": 900.0,
        }
    binary = {"detector_frame_mass_1": 40.0, "detector_frame_mass_2": 25.0, "spin_1z": 0.5, "spin_2z": -0.3}
    if approximant in ripple._PRECESSING_MODELS:
        binary |= {"spin_1x": 0.3, "spin_1y": 0.1, "spin_2x": -0.1, "spin_2y": 0.25}
    return binary


def _exchange(binary: dict[str, float]) -> dict[str, float]:
    """Return the same binary with the labels 1 and 2 of its bodies exchanged."""
    return {name.translate(str.maketrans("12", "21")): value for name, value in binary.items()}


def _overlap(one, other, f_min: float) -> float:
    """Return the overlap of two series from 1.25 f_min to 1000 Hz, at their own times and phases."""
    n = 2 ** int(np.ceil(np.log2(max(len(one.value), len(other.value)))))
    frequencies = np.fft.rfftfreq(n, d=1.0 / _FS)
    band = (frequencies > 1.25 * f_min) & (frequencies < 1000.0)
    shift = np.exp(-2j * np.pi * frequencies * (float(other.t0) - float(one.t0)))
    a, b = np.fft.rfft(one.value, n)[band], (np.fft.rfft(other.value, n) * shift)[band]
    return float(np.vdot(a, b).real / (np.linalg.norm(a) * np.linalg.norm(b)))


def _given_to_ripple(monkeypatch: pytest.MonkeyPatch, approximant: str, events: list[dict[str, float]]) -> list[dict]:
    """Return what ripple is given for each event, in one batch and then for each event alone."""
    given: list[dict] = []

    def record(frequencies, parameters: dict) -> dict:
        given.append(parameters)
        return {"p": frequencies, "c": frequencies}

    def record_batch(frequencies, _window, parameters: dict) -> tuple:
        given.extend({name: values[i] for name, values in parameters.items()} for i in range(len(events)))
        return frequencies, frequencies

    monkeypatch.setattr(ripple, "_build_ripple_waveform", lambda *_args, **_kwargs: record)
    monkeypatch.setattr(ripple, "_batched_polarization_kernel", lambda *_args: record_batch)
    backend = RippleBackend(segment_duration=4.0)
    grid = {"sampling_frequency": _FS, "minimum_frequency": _f_min(approximant)}
    batch = {name: np.array([event[name] for event in events]) for name in events[0]}
    backend.generate_fd_polarizations_batch(approximant, parameters=batch, **grid)
    for event in events:
        backend.generate_fd_polarizations(approximant, **grid, **event)
    return [{name: float(value) for name, value in parameters.items()} for parameters in given]


@pytest.mark.parametrize("approximant", ripple._SUPPORTED_APPROXIMANTS)
def test_ripple_gets_the_heavier_body_first(monkeypatch: pytest.MonkeyPatch, approximant: str) -> None:
    """Both labellings give ripple the same parameters, with body 1 the heavier, in a batch and alone."""
    binary = _heavier_first(approximant)
    given = _given_to_ripple(monkeypatch, approximant, [binary | _COMMON, _exchange(binary) | _COMMON])
    assert len(given) == 4
    names = {"s1_z": "spin_1z", "s2_z": "spin_2z"}
    if approximant in ripple._PRECESSING_MODELS:
        names |= {"s1_x": "spin_1x", "s1_y": "spin_1y", "s2_x": "spin_2x", "s2_y": "spin_2y"}
    if approximant in ripple._TIDAL_MODELS:
        names |= {"lambda_1": "lambda_1", "lambda_2": "lambda_2"}
    for parameters in given:
        assert parameters.keys() == {"M_c", "eta", "d_L", "phase_c", "iota"} | names.keys()
        assert {name: parameters[name] for name in names} == {name: binary[key] for name, key in names.items()}
    assert given[0] == given[1]
    assert given[2] == given[3]


def test_equal_masses_keep_the_labels_of_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    """With equal masses neither body is the heavier, and body 1 stays body 1."""
    binary = _heavier_first("TaylorF2") | {"detector_frame_mass_1": 1.4, "detector_frame_mass_2": 1.4}
    for parameters in _given_to_ripple(monkeypatch, "TaylorF2", [binary | _COMMON]):
        assert [parameters[name] for name in ("s1_z", "s2_z", "lambda_1", "lambda_2")] == [0.05, -0.03, 300.0, 900.0]


@pytest.mark.integration
@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("approximant", ripple._SUPPORTED_APPROXIMANTS)
def test_lighter_body_first_matches_lal(approximant: str) -> None:
    """The time-domain polarizations agree with LALSimulation when body 1 is the lighter one."""
    from gwmock_signal.waveform.backends import LALSimulationBackend

    call = {"tc": 0.0, "sampling_frequency": _FS, "minimum_frequency": _f_min(approximant)}
    binary = _exchange(_heavier_first(approximant))
    generated = RippleBackend().generate_td_waveform(approximant, **call, **binary, **_COMMON)
    lal = LALSimulationBackend().generate_td_waveform(approximant, **call, **binary, **_COMMON)
    for polarization in ("plus", "cross"):
        assert _overlap(generated[polarization], lal[polarization], _f_min(approximant)) > 0.9999


@pytest.mark.integration
@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("approximant", ["IMRPhenomD", "IMRPhenomXAS", "IMRPhenomD_NRTidalv2", "IMRPhenomXP"])
def test_catalogue_with_the_lighter_body_first_matches_lal(approximant: str) -> None:
    """The strain of a catalogue with both labellings agrees with LAL's projected polarizations."""
    from gwmock_signal.jax_batch import simulate_cbc_catalogue
    from gwmock_signal.projection.network import project_polarizations_to_network
    from gwmock_signal.waveform.backends import LALSimulationBackend

    ordered = _heavier_first(approximant)
    events = [
        binary | _COMMON | _SKY | {"coa_time": time}
        for binary, time in ((ordered, 1_000_000_060.0), (_exchange(ordered), 1_000_000_124.0))
    ]
    effects = ProjectionEffects.long_wavelength(earth_rotation=False)
    segments = simulate_cbc_catalogue(
        approximant,
        ["H1"],
        sampling_frequency=_FS,
        minimum_frequency=_f_min(approximant),
        parameters={name: np.array([event[name] for event in events]) for name in events[0]},
        segment_duration=64.0,
        start_time=1_000_000_000.0,
        end_time=1_000_000_128.0,
        effects=effects,
    )
    assert len(segments) == len(events)
    for segment, event in zip(segments, events, strict=True):
        source = {name: value for name, value in event.items() if name not in _SKY and name != "coa_time"}
        polarizations = LALSimulationBackend().generate_td_waveform(
            approximant, tc=event["coa_time"], sampling_frequency=_FS, minimum_frequency=_f_min(approximant), **source
        )
        lal = project_polarizations_to_network(polarizations, ["H1"], effects=effects, **_SKY)["H1"]
        assert _overlap(segment.to_dict()["H1"], lal, _f_min(approximant)) > 0.9999
