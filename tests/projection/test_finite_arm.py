"""The finite-arm detector response.

Pinned against references that share no code with the implementation: the published single-arm
transfer function as jim writes it, PyCBC's implementation where PyCBC is installed, and -- for the
projection as a whole -- the definition itself: the strain of an analytic wave averaged by quadrature
along each arm's light path, with Earth's orientation at every sample.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from gwmock_signal._detector_table import builtin_arm_lengths, builtin_detectors
from gwmock_signal.detector import CustomDetector
from gwmock_signal.network import Network
from gwmock_signal.projection import finite_arm, kernels
from gwmock_signal.projection.effects import ProjectionEffects
from gwmock_signal.projection.geometry import arm_lengths, reconstructed_geometry
from gwmock_signal.projection.network import _gmst_accurate_array, _midway_sky, project_polarizations_to_network
from gwmock_signal.projection.resampling import DEFAULT_KAISER_BETA, DEFAULT_SINC_TAPS, SPEED_OF_LIGHT_M_S, edge_padding
from gwmock_signal.timeseries import TimeSeries

C = SPEED_OF_LIGHT_M_S
T0 = 1_000_000_000.0
SKY = {"right_ascension": 1.3, "declination": -0.4, "polarization_angle": 0.7}


def _arms(*, earth_rotation=True):
    """The finite-arm response alone: no solar-system delays or precession, which the definition omits."""
    return dataclasses.replace(ProjectionEffects.long_wavelength(earth_rotation=earth_rotation), finite_arm_length=True)


def _jim_transfer(x, y):
    """Eq. (7) of Baral et al. 2023 as jim writes it: ``y`` projects the propagation direction on the arm."""
    return 0.5 * (
        np.exp(-1j * np.pi * x * (1 + y)) * np.sinc(x * (1 - y))
        + np.exp(1j * np.pi * x * (1 - y)) * np.sinc(x * (1 + y))
    )


def _triangle():
    """The ET triangle at the Meuse-Rhine site, from its preset."""
    return list(Network.from_preset("ET-Triangle-EMR").detector_names)


# --------------------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("code", ["H1", "L1", "V1", "K1", "E1", "E2", "E3"])
def test_arm_directions_rebuild_the_response_tensor(code):
    """Half the difference of the arms' outer products is the response tensor the projection uses."""
    fields = builtin_detectors()[code]
    x_arm, y_arm = kernels.arm_directions(fields, xp=np)
    response, _ = reconstructed_geometry(code)
    np.testing.assert_allclose(0.5 * (np.outer(x_arm, x_arm) - np.outer(y_arm, y_arm)), response, rtol=0, atol=1e-15)
    np.testing.assert_allclose([np.linalg.norm(x_arm), np.linalg.norm(y_arm)], 1.0, rtol=0, atol=1e-15)


def test_each_triangle_arm_ends_at_a_neighbouring_vertex():
    """The tensor cannot tell an arm from its reverse; the sense, which the response needs, can be."""
    detectors = _triangle()
    vertices = [reconstructed_geometry(d.geometry_fields())[1] for d in detectors]
    for index, detector in enumerate(detectors):
        others = [vertex for other, vertex in enumerate(vertices) if other != index]
        for arm in kernels.arm_directions(detector.geometry_fields(), xp=np):
            end = vertices[index] + detector.arm_length_m * arm
            assert min(np.linalg.norm(end - vertex) for vertex in others) < 0.01


def test_built_in_arm_lengths_are_twice_lals_midpoints():
    """LAL records an arm by its midpoint, and nothing for a bar."""
    assert builtin_arm_lengths()["E1"] == (10_000.0, 10_000.0)
    assert arm_lengths("H1") == pytest.approx((3995.08, 3995.04), abs=0.01)
    assert arm_lengths("A1") is None  # a resonant bar has no arms


def test_presets_carry_their_design_arm_lengths():
    """10 km for the triangle, 15 km for the 2L."""
    assert {d.arm_length_m for d in Network.from_preset("ET-Triangle-EMR").detector_names} == {10_000.0}
    assert {d.arm_length_m for d in Network.from_preset("ET-2L-Misaligned").detector_names} == {15_000.0}


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
def test_a_custom_detector_refuses_an_unphysical_arm_length(value):
    """A zero, negative or non-finite arm length is refused at construction."""
    with pytest.raises(ValueError, match="arm_length_m"):
        CustomDetector("X", 0.5, 0.1, 0.0, 0.0, math.pi / 2, arm_length_m=value)


def test_a_network_entry_gives_an_arm_length_only_to_a_custom_detector(tmp_path):
    """An arm length beside a built-in code would be ignored, so it is refused."""
    path = tmp_path / "net.yaml"
    path.write_text("name: n\ndetectors:\n  - name: H1\n    arm_length_m: 4000\n")
    with pytest.raises(ValueError, match="arm_length_m"):
        Network.from_file(path)


# --------------------------------------------------------------------------------------------------
# The transfer function
# --------------------------------------------------------------------------------------------------


def test_the_residual_is_the_published_transfer_function_less_the_midpoint_shift():
    """With the midpoint shift restored, the residual is Eq. (7) of Baral et al. as jim writes it."""
    rng = np.random.default_rng(1)
    x, mu = rng.uniform(0.0, 0.5, 2000), rng.uniform(-1.0, 1.0, 2000)
    published = _jim_transfer(x, -mu)  # jim's y is the propagation direction, -mu
    np.testing.assert_allclose(
        np.exp(1j * np.pi * x * mu) * kernels.finite_arm_residual(x, mu, xp=np), published, rtol=0, atol=1e-14
    )


def test_the_residual_agrees_with_pycbc():
    """PyCBC's single-arm response is the residual with the midpoint shift and one crossing's delay.

    Runs only where PyCBC is installed (``--extra pycbc``), which the continuous-integration jobs do not
    install, so there it is a check to run by hand. Run with PyCBC 2.11.0 when the response was added.
    """
    detector = pytest.importorskip("pycbc.detector")
    rng = np.random.default_rng(2)
    length = 10_000.0
    f, mu = rng.uniform(1.0, 4096.0, 2000), rng.uniform(-0.99, 0.99, 2000)
    x = f * length / C
    # PyCBC's n is the cosine to the source, as mu is, and it times the response a crossing later.
    ours = np.exp(1j * np.pi * x * mu) * kernels.finite_arm_residual(x, mu, xp=np) * np.exp(-2j * np.pi * x)
    np.testing.assert_allclose(detector.single_arm_frequency_response(f, mu, length), ours, rtol=0, atol=1e-12)


def test_the_residual_is_one_to_first_order():
    """The long-wavelength response is recovered at low frequency, to second order."""
    mu = np.linspace(-1.0, 1.0, 11)
    np.testing.assert_array_equal(kernels.finite_arm_residual(0.0, mu, xp=np), 1.0)
    small = kernels.finite_arm_residual(1e-4, mu, xp=np)
    assert np.max(np.abs(small - 1.0)) < 1e-7  # second order: (pi x)^2 / 6 is 1.6e-8


def test_alignment_nodes_interpolate_within_tolerance():
    """Interpolation between the nodes reproduces the residual at every alignment and frequency."""
    x_max = 0.5 * 8192 * 15_000.0 / C
    nodes = finite_arm.alignment_nodes(x_max)
    weights = finite_arm._chebyshev_points(len(nodes))[1]
    mu = np.linspace(-1.0, 1.0, 1001)
    for x in np.linspace(0.0, x_max, 7):
        basis = np.stack(list(finite_arm._interpolation_weights(mu, nodes, weights)))
        exact = kernels.finite_arm_residual(x, mu, xp=np)
        assert np.max(np.abs(kernels.finite_arm_residual(x, nodes, xp=np) @ basis - exact)) < 1e-13


def test_alignment_nodes_refuse_what_they_cannot_interpolate():
    """Arms far longer than any on the ground are refused rather than interpolated badly."""
    with pytest.raises(ValueError, match="cannot be interpolated"):
        finite_arm.alignment_nodes(50.0)


@pytest.mark.parametrize("x_max", [0.01, 0.27, 0.41, 0.82, 2.2, 10.0])
def test_the_residual_terms_add_up_to_the_residual(x_max):
    """The filters times the weights give the residual less one, at either sign of frequency and alignment."""
    parts = finite_arm.residual_terms(x_max)
    x, mu = np.linspace(-x_max, x_max, 333)[:, None], np.linspace(-1.0, 1.0, 777)
    total = sum(
        (1j if terms.odd else 1.0) * terms.response(k, x) * terms.weight(k, mu)
        for terms in parts
        for k in range(len(terms))
    )
    error = np.max(np.abs(1.0 + total - kernels.finite_arm_residual(x, mu, xp=np)))
    assert error < 1.1e-14 * max(1.0, x_max)


def test_ten_terms_are_enough_for_the_triangle():
    """The expansion is short: the cost of the projection is proportional to its length."""
    assert sum(map(len, finite_arm.residual_terms(8192 * 10_000.0 / C))) <= 10


def test_the_residual_terms_refuse_what_they_cannot_expand():
    """Arms far longer than any on the ground are refused rather than expanded badly."""
    with pytest.raises(ValueError, match="cannot be expanded"):
        finite_arm.residual_terms(50.0)


def test_an_arms_pattern_and_alignment_are_those_of_its_tensor():
    """The products of :func:`kernels.arm_pattern` equal the general pattern of half the arm's outer product."""
    rng = np.random.default_rng(7)
    sidereal, ra, dec = rng.uniform(0, 2 * np.pi, 50), rng.uniform(0, 2 * np.pi, 50), rng.uniform(-1.5, 1.5, 50)
    for psi in (0.0, 0.7):
        for arm in kernels.arm_directions(_triangle()[0].geometry_fields(), xp=np):
            f_plus, f_cross, mu = kernels.arm_pattern(arm, sidereal, ra, dec, psi, xp=np)
            expected = kernels.antenna_pattern(0.5 * np.outer(arm, arm), sidereal, ra, dec, psi, xp=np)
            np.testing.assert_allclose((f_plus, f_cross), expected, rtol=0, atol=1e-15)
            delay = kernels.time_delay_from_geocenter(arm, sidereal, ra, dec, xp=np)
            np.testing.assert_allclose(mu, -C * delay, rtol=0, atol=1e-15)


def test_a_sample_at_a_node_takes_that_nodes_value():
    """The barycentric form's division by zero at a node is avoided, not hit."""
    nodes, weights = finite_arm._chebyshev_points(5)
    rows = np.stack(list(finite_arm._interpolation_weights(nodes, nodes, weights)))
    np.testing.assert_array_equal(rows, np.eye(5))


def test_the_finite_residual_filter_matches_the_exact_one_below_its_band_edge():
    """The filter for a piece of a signal is as accurate as the resampling kernel, to 0.8 of Nyquist."""
    fs, length = 4096.0, 10_000.0
    t = np.arange(16384) / fs
    tone = np.sin(2 * np.pi * 1500.0 * t) * np.exp(-(((t - 2.0) / 0.4) ** 2))
    alignment = np.full(t.shape, 0.3)
    common = {"arm_length_m": length, "sample_rate": fs, "taps": DEFAULT_SINC_TAPS, "beta": DEFAULT_KAISER_BETA}
    exact = finite_arm.apply_residual(tone, alignment, tapered=True, **common)
    local = finite_arm.apply_residual(tone, alignment, tapered=False, **common)
    assert np.max(np.abs(exact - tone)) > 1e-2  # the residual is not negligible here
    assert np.max(np.abs(local - exact)) < 1e-7


# --------------------------------------------------------------------------------------------------
# The projection against the definition
# --------------------------------------------------------------------------------------------------

FS = 4096.0
N = int(4 * FS)
TC, WIDTH = 2.0, 0.05


def _wave(frequency):
    """An analytic, circularly polarised wave packet at ``frequency``, as functions of time after T0."""

    def plus(u):
        return np.exp(-(((u - TC) / WIDTH) ** 2)) * np.cos(2 * np.pi * frequency * (u - TC))

    def cross(u):
        return np.exp(-(((u - TC) / WIDTH) ** 2)) * np.sin(2 * np.pi * frequency * (u - TC))

    return plus, cross


def _polarizations(frequency):
    """Plus and cross of the analytic wave on the test grid."""
    plus, cross = _wave(frequency)
    t = np.arange(N) / FS
    return {"plus": TimeSeries(plus(t), t0=T0, sample_rate=FS), "cross": TimeSeries(cross(t), t0=T0, sample_rate=FS)}


def _by_definition(detector, frequency, times, *, frozen_at=None):
    """Return the detector's strain at ``times`` (seconds after T0), from the definition.

    The x arm's minus the y arm's, each the strain along its round trip averaged by quadrature, the light
    reflecting at each time. Earth's orientation is taken at every point of the trip, or held at
    ``frozen_at`` throughout when given.
    """
    plus, cross = _wave(frequency)
    fields = detector.geometry_fields()
    _, vertex = reconstructed_geometry(fields)
    crossing = detector.arm_length_m / C
    nodes, weights = np.polynomial.legendre.leggauss(40)
    elapsed = 0.5 * (nodes + 1.0) * crossing
    ra, dec, psi = SKY["right_ascension"], SKY["declination"], SKY["polarization_angle"]
    strain = 0.0
    for sign, arm in zip((1.0, -1.0), kernels.arm_directions(fields, xp=np), strict=True):
        for outward in (True, False):
            moment = times[:, None] + (elapsed - crossing if outward else elapsed)[None, :]
            sidereal = _gmst_accurate_array(T0 + (moment if frozen_at is None else np.full(moment.shape, frozen_at)))
            x, y = kernels._polarization_basis(np, sidereal, ra, dec, psi)
            pattern_plus = 0.5 * ((x @ arm) ** 2 - (y @ arm) ** 2)
            pattern_cross = (x @ arm) * (y @ arm)
            hour = sidereal - ra
            source = np.stack(
                [np.cos(dec) * np.cos(hour), -np.cos(dec) * np.sin(hour), np.full_like(hour, np.sin(dec))], -1
            )
            distance = (elapsed if outward else crossing - elapsed) * C
            position = vertex + distance[None, :, None] * arm
            geocentric = moment + np.einsum("kmi,kmi->km", source, position) / C
            leg = pattern_plus * plus(geocentric) + pattern_cross * cross(geocentric)
            strain = strain + sign * 0.5 * (leg * weights / 2.0).sum(axis=1)
    return strain


@pytest.mark.parametrize(
    ("frequency", "tolerance", "tapered"),
    # 1800 Hz is 0.88 of Nyquist, beyond the 0.8 an untapered piece is accurate to.
    [(100.0, 1e-10, True), (100.0, 1e-10, False), (700.0, 2e-9, True), (700.0, 2e-9, False), (1800.0, 1e-8, True)],
)
def test_the_rotating_projection_is_the_arm_average_along_the_light_path(frequency, tolerance, tapered):
    """The rotating projection is the strain averaged along each arm's light path, sample by sample.

    The difference left is bounded by the Doppler shift of Earth's rotation, 1.5e-6 at most, times the
    residual, as the residual is applied in detector time: 3e-11, 1.4e-9 and 9e-9 at these frequencies.
    The long-wavelength response is 1e-2 off.
    """
    detectors = _triangle()
    projected = project_polarizations_to_network(
        _polarizations(frequency), detectors, **SKY, effects=_arms(), tapered=tapered
    )
    pad = edge_padding(FS)
    samples = np.arange(pad + int((TC - 0.15) * FS), pad + int((TC + 0.15) * FS), 5)
    times = (samples - pad) / FS
    for detector in detectors:
        expected = _by_definition(detector, frequency, times)
        error = np.max(np.abs(projected[detector.name].data[samples] - expected)) / np.max(np.abs(expected))
        assert error < tolerance, detector.name


def _band_limited_reader(samples, sample_rate, pad):
    """Return ``read(positions, delays)``: the series' band-limited interpolant at ``positions - delays``.

    The interpolant the projection itself reads: ``samples`` zero-padded by ``pad`` at each end, and that
    zero-extended to twice its length. A signal with content up to Nyquist has no interpolant independent
    of that choice -- its tails reach the ends -- so the definition is evaluated on the projection's own.
    Each value is an exact Fourier sum: the delay split into whole samples, an index, and a remainder within
    half a sample, the Taylor series in the remainder summed one inverse transform per order.
    """
    padded = np.pad(samples, (pad, pad))
    period = 2 * padded.size
    spectrum = np.fft.rfft(padded, period)
    derivative = 2j * np.pi * np.arange(spectrum.size) * sample_rate / period
    orders = []
    for _ in range(40):  # |2 pi f eps| <= pi / 2, so 40 terms are far below roundoff
        orders.append(np.fft.irfft(spectrum, period))
        spectrum = spectrum * derivative

    def read(positions, delays):
        whole = np.rint(delays * sample_rate).astype(np.int64)
        remainder = delays - whole / sample_rate
        index = np.mod(positions + pad - whole, period)
        value, factor = np.zeros(positions.size), np.ones(positions.size)
        for order, series in enumerate(orders):
            value = value + factor * series[index]
            factor = factor * -remainder / (order + 1)
        return value

    return read


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_the_residual_does_not_alias_what_earth_carries_past_nyquist(backend):
    """A signal reaching Nyquist is still the arm average along the light path, with Earth turning.

    As Earth turns, each arm's delay changes by up to 1.5e-6 s per second, so the strain an arm reads holds
    frequencies up to that fraction above the polarizations' highest: past Nyquist, for a signal that
    reaches it. Filtered at the polarizations' rate, that part aliases and takes the residual of the
    frequency it aliases to, conj R for R: 1.3e-5 of peak here. Applied to the strain sampled twice as
    finely it is the definition to 1.2e-8, within the bound of applying the residual in detector time
    (the Doppler fraction times the residual, 4e-7 here).

    The signal is a packet centred 1 Hz below Nyquist (``(-1)^k`` times a tone of 1 Hz), so its spectrum
    is not small at Nyquist; its Nyquist bin is zero by symmetry, so it has no part the sampling makes
    ambiguous. 15 km arms, where the residual's imaginary part at Nyquist is largest.
    """
    if backend == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
    rate, n = 8192.0, 32768
    k = np.arange(n)
    centre = n // 2
    envelope = np.exp(-(((k - centre) / rate / 0.25) ** 2)) * np.where(k % 2 == 0, 1.0, -1.0)
    plus = envelope * np.sin(2 * np.pi * 1.0 * (k - centre) / rate)
    cross = envelope * np.sin(2 * np.pi * 1.5 * (k - centre) / rate)
    polarizations = {
        "plus": TimeSeries(plus, t0=T0, sample_rate=rate),
        "cross": TimeSeries(cross, t0=T0, sample_rate=rate),
    }
    detectors = list(Network.from_preset("ET-2L-Misaligned").detector_names)
    projected = project_polarizations_to_network(
        polarizations, detectors, **SKY, effects=_arms(), tapered=True, backend=backend
    )
    # The host and the device each pad once to keep the delayed samples and once more for the kernel.
    pad = 2 * edge_padding(rate)
    read = {"plus": _band_limited_reader(plus, rate, pad), "cross": _band_limited_reader(cross, rate, pad)}
    positions = np.arange(centre - int(0.75 * rate), centre + int(0.75 * rate), 7)
    times = positions / rate
    ra, dec, psi = SKY["right_ascension"], SKY["declination"], SKY["polarization_angle"]
    nodes, weights = np.polynomial.legendre.leggauss(16)
    elapsed, weights = 0.5 * (nodes + 1.0), 0.5 * weights
    for detector in detectors:
        fields = detector.geometry_fields()
        _, vertex = reconstructed_geometry(fields)
        crossing = detector.arm_length_m / C
        expected = 0.0
        for sign, arm in zip((1.0, -1.0), kernels.arm_directions(fields, xp=np), strict=True):
            for leg in (-1.0, 1.0):  # outward: before the reflection; return: after it
                for fraction, weight in zip(elapsed, weights, strict=True):
                    offset = leg * crossing * (1.0 - fraction)
                    sidereal = _gmst_accurate_array(T0 + times + offset)
                    x, y = kernels._polarization_basis(np, sidereal, ra, dec, psi)
                    hour = sidereal - ra
                    source = np.stack(
                        [np.cos(dec) * np.cos(hour), -np.cos(dec) * np.sin(hour), np.full_like(hour, np.sin(dec))], -1
                    )
                    delay = -(source @ (vertex + fraction * detector.arm_length_m * arm)) / C - offset
                    expected = expected + sign * 0.5 * weight * (
                        0.5 * ((x @ arm) ** 2 - (y @ arm) ** 2) * read["plus"](positions, delay)
                        + (x @ arm) * (y @ arm) * read["cross"](positions, delay)
                    )
        series = projected[detector.name]
        start = round((T0 - float(series.t0)) * rate)
        error = np.max(np.abs(np.asarray(series.data)[start + positions] - expected))
        assert error < 1e-7, detector.name


def test_the_half_sample_sidereal_angle_is_continuous_across_its_wrap():
    """The host's angle half a sample later lies between its neighbours' even where Astropy wraps to 0.

    Astropy returns GMST in ``[0, 2 pi)``; averaged across the wrap the two neighbours give an angle pi
    away, which turns the source through half a day for that one half sample.
    """
    rate = 7.29211579558565e-05 / 4096.0  # rad per sample at 4096 Hz
    gmst = np.mod(2 * np.pi - 5.5 * rate + rate * np.arange(12), 2 * np.pi)  # wraps between samples 5 and 6
    sky_line = (0.0, 1.3, -0.4, 0.0, 0.0)
    midway, _, _ = _midway_sky(gmst, sky_line, np.zeros(gmst.size))
    expected = np.unwrap(gmst) + 0.5 * rate
    np.testing.assert_allclose(np.cos(midway), np.cos(expected), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(np.sin(midway), np.sin(expected), rtol=0.0, atol=1e-12)
    single, _, _ = _midway_sky(gmst[:1], sky_line, np.zeros(1))
    assert single[0] == gmst[0]


def test_the_host_and_device_agree_across_the_sidereal_wrap_with_finite_arms():
    """A tapered finite-arm projection whose span holds Astropy's GMST wrap to 0 agrees host to device.

    The device forms the angle on an unwrapped line; the host reads Astropy, wrapped, and must not let the
    wrap reach the half samples its residual reads.
    """
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    wrap = 1_000_081_544.6497  # Astropy's GMST passes 2 pi here (to 1e-4 s)
    rate, n = 4096.0, 8192
    t = np.arange(n) / rate
    packet = np.exp(-(((t - 1.0) / 0.1) ** 2))
    polarizations = {
        "plus": TimeSeries(packet * np.cos(2 * np.pi * 300.0 * t), t0=wrap - 1.0, sample_rate=rate),
        "cross": TimeSeries(packet * np.sin(2 * np.pi * 300.0 * t), t0=wrap - 1.0, sample_rate=rate),
    }
    detectors = _triangle()
    common = {**SKY, "effects": _arms(), "tapered": True}
    host = project_polarizations_to_network(polarizations, detectors, **common)
    device = project_polarizations_to_network(polarizations, detectors, **common, backend="jax")
    for detector in detectors:
        peak = np.max(np.abs(host[detector.name].data))
        assert np.max(np.abs(host[detector.name].data - device[detector.name].data)) / peak < 1e-9, detector.name


def test_the_constant_projection_is_the_arm_average_with_earth_held_at_the_midpoint():
    """The constant branch is the same average with Earth's orientation fixed at the span's midpoint."""
    detectors = _triangle()
    projected = project_polarizations_to_network(
        _polarizations(700.0), detectors, **SKY, effects=_arms(earth_rotation=False)
    )
    pad = edge_padding(FS)
    samples = np.arange(pad + int((TC - 0.15) * FS), pad + int((TC + 0.15) * FS), 5)
    times = (samples - pad) / FS
    midpoint = 0.5 * ((N + 2 * pad - 1) / FS) - pad / FS
    for detector in detectors:
        expected = _by_definition(detector, 700.0, times, frozen_at=midpoint)
        error = np.max(np.abs(projected[detector.name].data[samples] - expected)) / np.max(np.abs(expected))
        assert error < 1e-11, detector.name


@pytest.mark.parametrize("earth_rotation", [True, False])
def test_the_triangle_null_stream_cancels_only_with_finite_arms(earth_rotation):
    """Each arm line is read by two interferometers; only finite arms read it at the same place."""
    detectors = _triangle()
    common = {**SKY, "tapered": True}
    finite = project_polarizations_to_network(
        _polarizations(100.0), detectors, **common, effects=_arms(earth_rotation=earth_rotation)
    )
    vertex = project_polarizations_to_network(
        _polarizations(100.0),
        detectors,
        **common,
        effects=ProjectionEffects.long_wavelength(earth_rotation=earth_rotation),
    )
    peak = np.max(np.abs(finite[detectors[0].name].data))
    assert np.max(np.abs(sum(finite[d.name].data for d in detectors))) / peak < 2e-6
    assert np.max(np.abs(sum(vertex[d.name].data for d in detectors))) / peak > 1e-2


@pytest.mark.parametrize("earth_rotation", [True, False])
def test_a_short_arm_recovers_the_long_wavelength_response(earth_rotation):
    """With the arm a micrometre long the finite response is the long-wavelength one, by a separate path.

    A millimetre is not short enough: each arm's midpoint then sits half a millimetre from the vertex, a
    real difference of 2 pi f L / (2c), 3e-9 at 300 Hz.
    """
    detector = CustomDetector("X1", 0.7, 0.16, 100.0, 1.23, 2.80, arm_length_m=1e-6)
    common = {**SKY, "tapered": True}
    finite = project_polarizations_to_network(
        _polarizations(300.0), [detector], **common, effects=_arms(earth_rotation=earth_rotation)
    )
    vertex = project_polarizations_to_network(
        _polarizations(300.0),
        [detector],
        **common,
        effects=ProjectionEffects.long_wavelength(earth_rotation=earth_rotation),
    )
    peak = np.max(np.abs(vertex["X1"].data))
    assert np.max(np.abs(finite["X1"].data - vertex["X1"].data)) / peak < 1e-10


def test_the_defaults_include_every_effect():
    """Every effect is on unless turned off, and leaving ``effects`` out means exactly that."""
    assert all(getattr(ProjectionEffects(), field.name) for field in dataclasses.fields(ProjectionEffects))
    detectors = _triangle()
    default = project_polarizations_to_network(_polarizations(300.0), detectors, **SKY, tapered=True)
    explicit = project_polarizations_to_network(
        _polarizations(300.0), detectors, **SKY, tapered=True, effects=ProjectionEffects()
    )
    for detector in detectors:
        np.testing.assert_array_equal(default[detector.name].data, explicit[detector.name].data)


# --------------------------------------------------------------------------------------------------
# What it refuses
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tapered", [True, False])
def test_the_device_backend_agrees_with_the_host_with_every_effect(tapered):
    """The device kernel includes every effect, and agrees with the host to the float64 floor of a 500 s delay."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    detectors = _triangle()
    common = {**SKY, "tapered": tapered, "effects": ProjectionEffects(earth_rotation=True)}
    host = project_polarizations_to_network(_polarizations(300.0), detectors, **common)
    device = project_polarizations_to_network(_polarizations(300.0), detectors, **common, backend="jax")
    for detector in detectors:
        peak = np.max(np.abs(host[detector.name].data))
        assert np.max(np.abs(host[detector.name].data - device[detector.name].data)) / peak < 1e-9


@pytest.mark.parametrize("finite_arm_length", [True, False])
@pytest.mark.parametrize("tapered", [True, False])
def test_the_device_projection_does_not_depend_on_its_block_length(tapered, finite_arm_length, monkeypatch):
    """Projected in blocks, the last one part-filled, or all at once, every sample is the same to rounding."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from gwmock_signal.projection import jax_projection, network

    effects = ProjectionEffects(finite_arm_length=finite_arm_length)
    projected = []
    try:
        for block in (1000, 2**30):
            monkeypatch.setattr(jax_projection, "_CPU_BLOCK_SAMPLES", block)
            network._compiled_rotating_projection.cache_clear()
            strain = project_polarizations_to_network(
                _polarizations(300.0), _triangle()[:1], **SKY, tapered=tapered, effects=effects, backend="jax"
            )
            projected.append(next(iter(strain.values())).data)
    finally:
        network._compiled_rotating_projection.cache_clear()
    assert projected[0].size % 1000
    assert np.max(np.abs(projected[0] - projected[1])) < 1e-13 * np.max(np.abs(projected[1]))


@pytest.mark.parametrize("detector", ["A1", CustomDetector("X1", 0.7, 0.16, 100.0, 1.23, 2.80)])
def test_a_detector_without_an_arm_length_is_refused(detector):
    """A bar, or a custom detector given no arm length, cannot have a finite-arm response."""
    with pytest.raises(ValueError, match="arm length"):
        project_polarizations_to_network(_polarizations(100.0), [detector], **SKY)


def test_a_midpoint_beyond_the_padding_is_refused():
    """A midpoint delay past the padding is refused, and one at its edge is accepted.

    The padding covers the largest vertex delay and one sample more; the projection reads an accepted
    delay whole, since the resampling kernel at a whole-sample shift is the sample itself.
    """
    from gwmock_signal.projection.network import _require_midpoint_within_padding
    from gwmock_signal.projection.resampling import EARTH_RADIUS_M

    shift = math.ceil(EARTH_RADIUS_M / C * FS) + 1
    for sign in (1.0, -1.0):
        _require_midpoint_within_padding(np.full(8, sign * shift / FS), FS)
        with pytest.raises(ValueError, match="edge padding"):
            _require_midpoint_within_padding(np.full(8, sign * 1.001 * shift / FS), FS)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_an_arm_beyond_the_padding_is_refused_by_every_backend(backend):
    """An arm long enough to put its midpoint past the padding is refused on the device as on the host.

    The bound is the midpoint's distance from the geocentre, and a level arm raises it slowly: the spare
    sample of padding at 4096 Hz takes an arm of about 2700 km.
    """
    if backend == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
    detector = CustomDetector("X1", 0.7, 0.16, 100.0, 1.23, 2.80, arm_length_m=3_000_000.0)
    with pytest.raises(ValueError, match="edge padding"):
        project_polarizations_to_network(_polarizations(100.0), [detector], **SKY, effects=_arms(), backend=backend)
