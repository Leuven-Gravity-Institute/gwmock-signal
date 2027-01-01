"""Unit tests for GWSimulator ABC and CBCSimulator."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

try:
    from gwpy.timeseries import TimeSeries
except ModuleNotFoundError as exc:  # Python 3.15: GWpy does not install yet; its tests are skipped
    if exc.name != "gwpy":
        raise
    TimeSeries = None

import gwmock_signal
from gwmock_signal import GWSimulator, register_simulator_backend, resolve_simulator_backend
from gwmock_signal.multichannel.stack import DetectorStrainStack
from gwmock_signal.projection.effects import ProjectionEffects
from gwmock_signal.projection.network import _project
from gwmock_signal.simulator import CBCSimulator, TransientSimulator, _json_default
from gwmock_signal.waveform import LALSimulationBackend

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _zeros(n: int = 128, fs: float = 4096.0, t0: float = 1_000_000.0) -> TimeSeries:
    return TimeSeries(np.zeros(n), t0=t0, sample_rate=fs)


_MINIMAL_PARAMS: dict = {
    "detector_frame_mass_1": 36.0,
    "detector_frame_mass_2": 29.0,
    "coa_time": 1_126_259_462.4,
    "distance": 410.0,
    "inclination": 0.0,
    "right_ascension": 1.375,
    "declination": -1.211,
    "polarization_angle": 0.0,
}


def _toy_registered_waveform(
    *,
    tc: float,
    sampling_frequency: float,
    waveform_model: str,
    **_: object,
) -> tuple[TimeSeries, TimeSeries]:
    dt = 1.0 / sampling_frequency
    hp = TimeSeries(np.ones(8), t0=tc, dt=dt, name=f"{waveform_model}-plus")
    hc = TimeSeries(np.zeros(8), t0=tc, dt=dt, name=f"{waveform_model}-cross")
    return hp, hc


# ---------------------------------------------------------------------------
# GWSimulator ABC
# ---------------------------------------------------------------------------


class TestGWSimulatorAbstract:
    """Tests that GWSimulator enforces abstract-class semantics."""

    def test_direct_instantiation_raises_type_error(self):
        """GWSimulator cannot be instantiated directly."""
        with pytest.raises(TypeError):
            GWSimulator()  # type: ignore[abstract]

    def test_concrete_subclass_without_simulate_raises(self):
        """Subclass missing simulate raises TypeError."""

        class Incomplete(GWSimulator):
            @property
            def required_params(self) -> frozenset[str]:
                return frozenset()

        with pytest.raises(TypeError):
            Incomplete()  # type: ignore[abstract]

    def test_stochastic_simulator_stub_no_transient_required(self):
        """A GWSimulator subclass implementing only simulate and required_params is valid."""

        class _StochasticStub(GWSimulator):
            @property
            def required_params(self):
                return frozenset()

            def simulate(self, params) -> DetectorStrainStack:  # type: ignore[override]
                raise NotImplementedError

        stub = _StochasticStub()
        assert isinstance(stub, GWSimulator)


# ---------------------------------------------------------------------------
# _validate_params
# ---------------------------------------------------------------------------


class TestValidateParams:
    """Tests for GWSimulator._validate_params."""

    def _make_concrete(self, required: frozenset[str]) -> GWSimulator:
        """Return a minimal concrete subclass with the given required_params."""

        class Concrete(GWSimulator):
            @property
            def required_params(self) -> frozenset[str]:
                return required

            def simulate(self, params) -> DetectorStrainStack:  # type: ignore[override]
                raise NotImplementedError

        return Concrete()

    def test_all_present_does_not_raise(self):
        """No exception when all required keys are present (extras are allowed)."""
        sim = self._make_concrete(frozenset({"a", "b"}))
        sim._validate_params({"a": 1, "b": 2, "c": 3})  # extra key is fine

    def test_missing_single_key_raises_value_error(self):
        """Single missing key names that key in the error."""
        sim = self._make_concrete(frozenset({"detector_frame_mass_1", "detector_frame_mass_2"}))
        with pytest.raises(ValueError, match="detector_frame_mass_2"):
            sim._validate_params({"detector_frame_mass_1": 10.0})

    def test_missing_multiple_keys_names_all(self):
        """All missing keys appear in the error message."""
        sim = self._make_concrete(frozenset({"a", "b", "c"}))
        with pytest.raises(ValueError, match="a") as exc_info:
            sim._validate_params({})
        msg = str(exc_info.value)
        assert "b" in msg
        assert "c" in msg


# ---------------------------------------------------------------------------
# CBCSimulator
# ---------------------------------------------------------------------------


class TestCBCSimulatorRequiredParams:
    """Tests for CBCSimulator.required_params."""

    @pytest.mark.requires_lalsuite
    def test_required_params_is_frozenset(self):
        """required_params returns a frozenset."""
        sim = CBCSimulator(waveform_model="IMRPhenomD")
        assert isinstance(sim.required_params, frozenset)

    @pytest.mark.requires_lalsuite
    def test_required_params_includes_cbc_keys(self):
        """CBC waveform keys are in required_params."""
        sim = CBCSimulator(waveform_model="IMRPhenomD")
        for key in ("detector_frame_mass_1", "detector_frame_mass_2", "coa_time", "distance", "inclination"):
            assert key in sim.required_params, f"Expected '{key}' in required_params"

    @pytest.mark.requires_lalsuite
    def test_required_params_includes_projection_keys(self):
        """Projection sky-position keys are in required_params."""
        sim = CBCSimulator(waveform_model="IMRPhenomD")
        for key in ("right_ascension", "declination", "polarization_angle"):
            assert key in sim.required_params, f"Expected '{key}' in required_params"

    @pytest.mark.requires_lalsuite
    def test_waveform_model_property_returns_constructor_value(self):
        """waveform_model property exposes the model passed at construction."""
        sim = CBCSimulator(waveform_model="IMRPhenomD")
        assert sim.waveform_model == "IMRPhenomD"

    @pytest.mark.requires_lalsuite
    @patch("gwmock_signal.simulator.WaveformFactory")
    def test_constructor_passes_waveform_backend_to_factory(self, mock_factory_cls):
        """An explicit waveform backend is forwarded into WaveformFactory."""
        backend = LALSimulationBackend()
        CBCSimulator(waveform_model="IMRPhenomD", waveform_backend=backend)
        mock_factory_cls.assert_called_once_with(backend=backend)


class TestRegisterWaveformModel:
    """Tests for the public per-instance waveform registration hook."""

    @staticmethod
    def _make_simulator() -> CBCSimulator:
        backend = MagicMock(spec=LALSimulationBackend)
        backend.available_approximants.return_value = []
        return CBCSimulator(waveform_model="toy_burst", waveform_backend=backend)

    def test_only_a_tapering_backend_approximant_is_declared_tapered(self) -> None:
        """The LALSimulation backend's approximants are tapered; a custom registration never is."""
        pytest.importorskip("lalsimulation")
        assert CBCSimulator("IMRPhenomD").polarizations_tapered({}, 8192.0) is True
        sim = CBCSimulator("toy_burst")
        sim.register_waveform_model("toy_burst", _toy_registered_waveform)
        assert sim.polarizations_tapered({}, 8192.0) is False

    @pytest.mark.parametrize(
        ("waveform_arguments", "tapered"),
        [
            (None, False),
            ({}, False),
            ({"PhenomXPHMThresholdMband": 1e-3}, False),
            ({"PhenomXPHMThresholdMband": 0.0}, True),
            ({"PhenomXPHMThresholdMband": 0}, True),
            ({"PhenomXPHMThresholdMband": np.float64(0.0)}, True),
            ({"PhenomXPHMThresholdMband": False}, True),
            ({"PhenomXPHMThresholdMband": "0"}, False),
        ],
    )
    def test_imrphenomxphm_is_tapered_only_with_its_precession_multibanding_off(self, waveform_arguments, tapered):
        """With its precession-angle multibanding on, IMRPhenomXPHM places content outside any buffer."""
        pytest.importorskip("lalsimulation")
        params = {} if waveform_arguments is None else {"waveform_arguments": waveform_arguments}
        assert CBCSimulator("IMRPhenomXPHM").polarizations_tapered(params, 8192.0) is tapered

    @pytest.mark.parametrize(
        ("approximant", "tapered"),
        [
            ("IMRPhenomNSBH", True),
            ("IMRPhenomPv2_NRTidalv2", True),
            ("IMRPhenomXAS", False),
            ("SpinTaylorT4", False),
            ("TaylorF2", False),
        ],
    )
    def test_only_a_measured_approximant_is_declared_tapered(self, approximant, tapered):
        """The 1e-4 line is measured per approximant; one not measured is not taken as tapered."""
        pytest.importorskip("lalsimulation")
        from gwmock_signal.waveform.backends.lal import LALSimulationBackend

        assert LALSimulationBackend().tapers_polarizations(approximant, {}, sampling_frequency=8192.0) is tapered

    @pytest.mark.parametrize(
        ("rate", "tapered"), [(8192.0, True), (16384.0, True), (4096.0, False), (1024.0, False), (None, False)]
    )
    def test_the_binary_neutron_star_model_is_tapered_only_at_the_rate_it_was_measured_at(self, rate, tapered):
        """Below 8192 Hz a binary neutron star's merger is cut at Nyquist, so its buffer is not tapered."""
        pytest.importorskip("lalsimulation")
        from gwmock_signal.waveform.backends.lal import LALSimulationBackend

        backend = LALSimulationBackend()
        assert backend.tapers_polarizations("IMRPhenomPv2_NRTidalv2", {}, sampling_frequency=rate) is tapered

    def test_the_declaration_does_not_need_lalsuite_to_say_no(self) -> None:
        """A custom model on a mocked backend is never tapered, whatever the backend could say."""
        backend = MagicMock(spec=LALSimulationBackend)
        backend.available_approximants.return_value = []
        backend.tapers_polarizations.return_value = True
        sim = CBCSimulator(waveform_model="toy_burst", waveform_backend=backend)
        sim.register_waveform_model("toy_burst", _toy_registered_waveform)
        assert sim.polarizations_tapered({}, 8192.0) is False

    def test_the_gwsignal_backend_inherits_the_lal_conditioning_and_its_taper(self) -> None:
        """GWSignalBackend replaces only the frequency-domain evaluation; the tapered conditioning is LAL's."""
        pytest.importorskip("lalsimulation")
        from gwmock_signal.waveform.backends.gwsignal import GWSignalBackend
        from gwmock_signal.waveform.backends.lal import LALSimulationBackend

        assert GWSignalBackend.generate_td_waveform is LALSimulationBackend.generate_td_waveform
        assert GWSignalBackend.tapers_polarizations is LALSimulationBackend.tapers_polarizations

    @pytest.mark.requires_gwpy
    def test_register_waveform_model_allows_custom_callable(self) -> None:
        """A registered callable waveform can be selected by ``waveform_model``."""
        sim = self._make_simulator()

        sim.register_waveform_model("toy_burst", _toy_registered_waveform)

        hp, hc = sim.generate_polarizations(
            _MINIMAL_PARAMS,
            sampling_frequency=512.0,
            minimum_frequency=20.0,
        )

        assert isinstance(hp, TimeSeries)
        assert isinstance(hc, TimeSeries)
        assert len(hp) == 8
        assert len(hc) == 8
        assert np.allclose(hp.value, 1.0)
        assert np.allclose(hc.value, 0.0)

    @pytest.mark.requires_gwpy
    def test_register_waveform_model_reregister_same_factory_is_noop(self) -> None:
        """Re-registering the same callable under the same name is harmless."""
        sim = self._make_simulator()

        sim.register_waveform_model("toy_burst", _toy_registered_waveform)
        sim.register_waveform_model("toy_burst", _toy_registered_waveform)

        hp, hc = sim.generate_polarizations(
            _MINIMAL_PARAMS,
            sampling_frequency=256.0,
            minimum_frequency=20.0,
        )

        assert len(hp) == 8
        assert len(hc) == 8

    @pytest.mark.requires_gwpy
    def test_register_waveform_model_conflicting_reregistration_raises(self) -> None:
        """Reusing a name for a different factory raises ``ValueError``."""

        def other_waveform(
            *,
            tc: float,
            sampling_frequency: float,
            waveform_model: str,
            **_: object,
        ) -> tuple[TimeSeries, TimeSeries]:
            dt = 1.0 / sampling_frequency
            hp = TimeSeries(np.full(8, 2.0), t0=tc, dt=dt, name=f"{waveform_model}-plus")
            hc = TimeSeries(np.full(8, -1.0), t0=tc, dt=dt, name=f"{waveform_model}-cross")
            return hp, hc

        sim = self._make_simulator()
        sim.register_waveform_model("toy_burst", _toy_registered_waveform)

        with pytest.raises(ValueError, match="already registered"):
            sim.register_waveform_model("toy_burst", other_waveform)


class TestCBCSimulatorMissingParam:
    """Tests that missing required params raise ValueError with the key named."""

    @pytest.mark.requires_lalsuite
    def test_missing_mass1_raises_value_error_naming_key(self):
        """Missing detector_frame_mass_1 raises ValueError that names the key."""
        sim = CBCSimulator(waveform_model="IMRPhenomD")
        incomplete = {k: v for k, v in _MINIMAL_PARAMS.items() if k != "detector_frame_mass_1"}
        with pytest.raises(ValueError, match="detector_frame_mass_1"):
            sim._validate_params(incomplete)


class TestCBCSimulatorSimulate:
    """Mock the full pipeline to test CBCSimulator.simulate returns DetectorStrainStack."""

    @pytest.mark.requires_gwpy
    @patch("gwmock_signal.simulator._project")
    @patch("gwmock_signal.simulator._inject")
    @patch("gwmock_signal.simulator.WaveformFactory")
    def test_simulate_returns_detector_strain_stack(
        self,
        mock_factory_cls,
        mock_inject,
        mock_project,
    ):
        """Simulate returns a DetectorStrainStack with the requested detector order."""
        fs = 4096.0
        n = 128
        t0 = _MINIMAL_PARAMS["coa_time"]

        hp = TimeSeries(np.ones(n), t0=t0, sample_rate=fs)
        hc = TimeSeries(np.zeros(n), t0=t0, sample_rate=fs)
        strain_h1 = _zeros(n, fs, t0)
        strain_l1 = _zeros(n, fs, t0)

        mock_factory_cls.return_value.generate.return_value = {"plus": hp, "cross": hc}
        mock_project.return_value = {"H1": strain_h1, "L1": strain_l1}
        mock_inject.side_effect = lambda target, injection, **kw: _zeros(n, fs, t0)

        detector_names = ["H1", "L1"]
        background = {name: _zeros(n, fs, t0) for name in detector_names}

        sim = CBCSimulator(waveform_model="IMRPhenomD")
        result = sim.simulate(
            _MINIMAL_PARAMS,
            detector_names,
            background,
            sampling_frequency=fs,
            minimum_frequency=20.0,
        )

        assert isinstance(result, DetectorStrainStack)
        assert result.detector_names == tuple(detector_names)

    @pytest.mark.requires_gwpy
    @patch("gwmock_signal.simulator._project")
    @patch("gwmock_signal.simulator._inject")
    @patch("gwmock_signal.simulator.WaveformFactory")
    def test_simulate_calls_pipeline_steps_in_order(
        self,
        mock_factory_cls,
        mock_inject,
        mock_project,
    ):
        """Verify _validate_params → generate_polarizations → project → inject order."""
        fs = 4096.0
        n = 64
        t0 = _MINIMAL_PARAMS["coa_time"]

        hp = TimeSeries(np.ones(n), t0=t0, sample_rate=fs)
        hc = TimeSeries(np.zeros(n), t0=t0, sample_rate=fs)
        projected_strain = _zeros(n, fs, t0)

        call_order: list[str] = []

        def _gen(*args, **kwargs):
            call_order.append("generate")
            return {"plus": hp, "cross": hc}

        def _project(*args, **kwargs):
            call_order.append("project")
            return {"H1": projected_strain}

        def _inject(*args, **kwargs):
            call_order.append("inject")
            return _zeros(n, fs, t0)

        mock_factory_cls.return_value.generate.side_effect = _gen
        mock_project.side_effect = _project
        mock_inject.side_effect = _inject

        background = {"H1": _zeros(n, fs, t0)}
        CBCSimulator(waveform_model="IMRPhenomD").simulate(
            _MINIMAL_PARAMS,
            ["H1"],
            background,
            sampling_frequency=fs,
            minimum_frequency=20.0,
        )

        mock_factory_cls.return_value.generate.assert_called_once()
        mock_project.assert_called_once()
        mock_inject.assert_called_once()
        assert call_order == ["generate", "project", "inject"]

    @pytest.mark.requires_gwpy
    @patch("gwmock_signal.simulator.WaveformFactory")
    def test_simulate_missing_param_raises_before_waveform(self, mock_factory_cls):
        """Missing required parameter raises ValueError before any waveform call."""
        incomplete = {k: v for k, v in _MINIMAL_PARAMS.items() if k != "coa_time"}
        sim = CBCSimulator(waveform_model="IMRPhenomD")
        with pytest.raises(ValueError, match="coa_time"):
            sim.simulate(
                incomplete,
                ["H1"],
                {"H1": _zeros()},
                sampling_frequency=4096.0,
                minimum_frequency=20.0,
            )
        mock_factory_cls.return_value.generate.assert_not_called()


# ---------------------------------------------------------------------------
# End-to-end pipeline (mocked only at get_td_waveform boundary)
# ---------------------------------------------------------------------------


class TestCBCSimulatorEndToEnd:
    """Non-mocked assembly test: the real projection and injection."""

    @pytest.mark.requires_gwpy
    @patch("gwmock_signal.waveform.pycbc_wrapper.get_td_waveform")
    def test_gw150914_like_params_on_two_detector_network(self, mock_get_td):
        """CBCSimulator.simulate returns a DetectorStrainStack for GW150914-like params.

        WaveformFactory/PyCBC waveform generation is mocked at the get_td_waveform
        boundary; the projection and the injection run unpatched,
        exercising the full assembled pipeline with real geometry and injection logic.
        The plus polarization is set to a unit-amplitude signal so that the antenna
        response at the GW150914 sky position produces a non-zero projected strain,
        confirming that the projection/injection path actually modifies the data.
        """
        pytest.importorskip("pycbc", reason="pycbc not installed")
        from pycbc.types import TimeSeries as PyCBCTimeSeries

        tc = _MINIMAL_PARAMS["coa_time"]
        fs = 4096.0
        n = 256

        # Non-zero plus polarization; pycbc_waveform_wrapper adds tc to start_time
        # so the resulting GWpy series starts at tc and overlaps the background fully.
        pycbc_hp = PyCBCTimeSeries(np.ones(n, dtype=float), delta_t=1.0 / fs, epoch=0.0)
        pycbc_hc = PyCBCTimeSeries(np.zeros(n, dtype=float), delta_t=1.0 / fs, epoch=0.0)
        mock_get_td.return_value = (pycbc_hp, pycbc_hc)

        # Zero-noise background covers the post-injection epoch [tc, tc + n/fs)
        detector_names = ["H1", "L1"]
        background = {name: TimeSeries(np.zeros(n), t0=tc, sample_rate=fs) for name in detector_names}

        result = CBCSimulator(waveform_model="IMRPhenomD").simulate(
            _MINIMAL_PARAMS,
            detector_names,
            background,
            sampling_frequency=fs,
            minimum_frequency=20.0,
        )

        assert isinstance(result, DetectorStrainStack)
        assert result.detector_names == tuple(detector_names)
        assert len(result) == len(detector_names)
        # Each channel should be a TimeSeries with the same length as the background.
        for name in detector_names:
            assert result[name].n_samples == n
        # The projected plus polarization at the GW150914 sky position is non-zero for
        # at least one detector; verify the injection path modified the background.
        assert any(np.any(result[name].value != 0.0) for name in detector_names), (
            "Expected non-zero strain in at least one detector after injection"
        )

    @pytest.mark.requires_gwpy
    def test_lal_backend_simulate_runs_without_pycbc_for_builtin_detectors(self) -> None:
        """The CBC+LAL backend path works when PyCBC imports are blocked."""
        code = """
import builtins
import numpy as np
from gwpy.timeseries import TimeSeries

original_import = builtins.__import__

def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.startswith("pycbc"):
        raise ModuleNotFoundError("No module named 'pycbc'")
    return original_import(name, globals, locals, fromlist, level)

builtins.__import__ = blocked_import

from gwmock_signal.simulator import CBCSimulator
from gwmock_signal.waveform.backends import LALSimulationBackend

params = {
    "detector_frame_mass_1": 36.0,
    "detector_frame_mass_2": 29.0,
    "coa_time": 1126259462.4,
    "distance": 410.0,
    "inclination": 0.0,
    "right_ascension": 1.375,
    "declination": -1.211,
    "polarization_angle": 0.0,
}
background = {
    "H1": TimeSeries(np.zeros(8192), t0=params["coa_time"] - 1.0, sample_rate=4096.0),
}
result = CBCSimulator("IMRPhenomD", waveform_backend=LALSimulationBackend()).simulate(
    params,
    ["H1"],
    background,
    sampling_frequency=4096.0,
    minimum_frequency=20.0,
)
assert result["H1"].n_samples == 8192
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        result = subprocess.run(  # noqa: S603
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            cwd=REPO_ROOT,
            env=env,
            text=True,
        )
        assert result.returncode == 0, result.stderr or result.stdout


# ---------------------------------------------------------------------------
# Public import contract
# ---------------------------------------------------------------------------


class TestPublicImport:
    """Tests that GWSimulator and CBCSimulator are importable from the top-level package."""

    def test_gw_simulator_importable_from_top_level(self):
        """GWSimulator is reachable via gwmock_signal.GWSimulator."""
        assert hasattr(gwmock_signal, "GWSimulator")

    def test_transient_simulator_importable_from_top_level(self):
        """TransientSimulator is reachable via gwmock_signal.TransientSimulator."""
        assert hasattr(gwmock_signal, "TransientSimulator")

    def test_cbc_simulator_importable_from_top_level(self):
        """CBCSimulator is reachable via gwmock_signal.CBCSimulator."""
        assert hasattr(gwmock_signal, "CBCSimulator")

    def test_source_type_registry_helpers_importable_from_top_level(self):
        """Source-type registry helpers are reachable via the top-level package."""
        assert hasattr(gwmock_signal, "resolve_simulator_backend")
        assert hasattr(gwmock_signal, "register_simulator_backend")
        assert hasattr(gwmock_signal, "list_registered_source_types")


class TestSourceTypeRegistry:
    """Tests for public source-type backend resolution."""

    @pytest.fixture(autouse=True)
    def _isolate_source_type_registry(self):
        import gwmock_signal.registry as registry_module

        snapshot = dict(registry_module._SOURCE_TYPE_REGISTRY)
        try:
            yield
        finally:
            registry_module._SOURCE_TYPE_REGISTRY.clear()
            registry_module._SOURCE_TYPE_REGISTRY.update(snapshot)

    def test_resolve_bbh_without_importing_cbc_simulator_at_call_site(self):
        """Downstream code can resolve the BBH backend without a direct CBC import."""
        backend = resolve_simulator_backend("bbh")
        assert issubclass(backend, GWSimulator)
        assert backend.__name__ == "CBCSimulator"

    def test_resolve_bns_returns_cbc_simulator(self):
        """BNS source type resolves to CBCSimulator."""
        backend = resolve_simulator_backend("bns")
        assert issubclass(backend, GWSimulator)
        assert backend.__name__ == "CBCSimulator"

    def test_resolve_nsbh_returns_cbc_simulator(self):
        """NSBH source type resolves to CBCSimulator."""
        backend = resolve_simulator_backend("nsbh")
        assert issubclass(backend, GWSimulator)
        assert backend.__name__ == "CBCSimulator"

    @pytest.mark.parametrize("source_type", ["bns", "nsbh"])
    def test_compact_binary_variants_case_insensitive(self, source_type: str):
        """BNS and NSBH lookups are case-insensitive."""
        assert resolve_simulator_backend(source_type.upper()) is resolve_simulator_backend(source_type)

    @pytest.mark.parametrize("source_type", ["bns", "nsbh"])
    def test_list_registered_source_types_includes_compact_binary_variants(self, source_type: str):
        """BNS and NSBH are present in the default public registry."""
        assert source_type in gwmock_signal.list_registered_source_types()

    def test_bns_and_nsbh_resolve_to_same_backend_as_bbh(self):
        """BNS and NSBH share the CBCSimulator backend with BBH."""
        assert resolve_simulator_backend("bns") is resolve_simulator_backend("bbh")
        assert resolve_simulator_backend("nsbh") is resolve_simulator_backend("bbh")

    def test_source_type_lookup_is_case_insensitive(self):
        """Source-type normalization is lowercase and trims whitespace."""
        assert resolve_simulator_backend("  BBH  ") is resolve_simulator_backend("bbh")

    def test_list_registered_source_types_includes_bbh(self):
        """The default public registry exposes the built-in BBH backend."""
        assert "bbh" in gwmock_signal.list_registered_source_types()

    def test_register_backend_allows_future_source_families_without_contract_change(self):
        """Future source families extend the registry by registration alone."""

        class _StubSimulator(GWSimulator):
            @property
            def required_params(self) -> frozenset[str]:
                return frozenset()

            def simulate(self, strain, params, detector) -> DetectorStrainStack:  # type: ignore[override]
                raise NotImplementedError

        register_simulator_backend("stochastic", _StubSimulator)

        assert resolve_simulator_backend("stochastic") is _StubSimulator

    def test_register_backend_rejects_conflicting_duplicate_mapping(self):
        """A registered source type cannot be silently rebound to a different backend."""

        class _FirstStub(GWSimulator):
            @property
            def required_params(self) -> frozenset[str]:
                return frozenset()

            def simulate(self, strain, params, detector) -> DetectorStrainStack:  # type: ignore[override]
                raise NotImplementedError

        class _SecondStub(GWSimulator):
            @property
            def required_params(self) -> frozenset[str]:
                return frozenset()

            def simulate(self, strain, params, detector) -> DetectorStrainStack:  # type: ignore[override]
                raise NotImplementedError

        register_simulator_backend("duplicate-check", _FirstStub)

        with pytest.raises(ValueError, match="already registered"):
            register_simulator_backend("duplicate-check", _SecondStub)

    def test_resolve_unknown_source_type_raises_key_error(self):
        """Unknown source types fail with a clear lookup error."""
        with pytest.raises(KeyError, match="source_type='unknown'"):
            resolve_simulator_backend("unknown")


class TestJsonDefault:
    """Unit tests for simulator JSON serialization helper."""

    def test_numpy_scalar_converts_to_python_scalar(self):
        """NumPy scalars are converted via item()."""
        value = np.float64(1.25)
        out = _json_default(value)
        assert isinstance(out, float)
        assert out == pytest.approx(1.25)

    def test_numpy_array_converts_to_list(self):
        """NumPy arrays are converted via tolist()."""
        out = _json_default(np.array([1.0, 2.0, 3.0]))
        assert out == [1.0, 2.0, 3.0]

    def test_unsupported_type_raises_type_error(self):
        """Non-NumPy objects without item()/tolist() raise TypeError."""
        with pytest.raises(TypeError, match="not JSON serializable"):
            _json_default({"not": "serializable by helper"})


class TestTransientProjectionValidation:
    """Tests for projection-key validation in TransientSimulator.simulate."""

    @pytest.mark.requires_gwpy
    def test_missing_projection_keys_raise_value_error(self):
        """Non-CBC transient subclasses still require sky-position projection keys."""

        class _TransientStub(TransientSimulator):
            @property
            def required_params(self) -> frozenset[str]:
                # Intentionally exclude projection keys to exercise the guard.
                return frozenset({"tc"})

            def generate_polarizations(
                self, params: dict, sampling_frequency: float, minimum_frequency: float
            ) -> tuple[TimeSeries, TimeSeries]:
                n = 8
                return (
                    TimeSeries(np.zeros(n), t0=float(params["tc"]), sample_rate=sampling_frequency),
                    TimeSeries(np.zeros(n), t0=float(params["tc"]), sample_rate=sampling_frequency),
                )

        sim = _TransientStub()
        params = {"tc": 100.0}  # right_ascension/declination/polarization_angle absent
        background = {"H1": _zeros(n=8, fs=8.0, t0=100.0)}
        with pytest.raises(ValueError, match="right_ascension"):
            sim.simulate(
                params,
                ["H1"],
                background,
                sampling_frequency=8.0,
                minimum_frequency=20.0,
            )

    def test_a_detector_object_without_a_name_is_refused(self):
        """The projection refuses an entry that is neither a code nor has a name, after the waveform is made."""
        generated = []

        class _Stub(TransientSimulator):
            @property
            def required_params(self) -> frozenset[str]:
                return frozenset()

            def generate_polarizations(
                self, params: dict, sampling_frequency: float, minimum_frequency: float
            ) -> tuple:
                del params, minimum_frequency
                generated.append(True)
                zeros = gwmock_signal.TimeSeries(np.zeros(8), t0=100.0, sample_rate=sampling_frequency)
                return zeros, zeros

        params = {"coa_time": 100.5, "right_ascension": 0.0, "declination": 0.0, "polarization_angle": 0.0}
        for background in (None, {"H1": gwmock_signal.TimeSeries(np.zeros(8), t0=100.0, sample_rate=8.0)}):
            with pytest.raises(AttributeError, match="has no attribute 'name'"):
                _Stub().simulate(params, [object()], background, sampling_frequency=8.0, minimum_frequency=2.0)
        assert len(generated) == 2


class TestCBCSimulatorWrite:
    """Tests for CBCSimulator.write side effects and return value."""

    @pytest.mark.requires_gwpy
    def test_write_saves_stack_and_json_sidecar(self, tmp_path):
        """write() calls simulate, writes output, and stores params JSON."""
        fs = 256.0
        n = 64
        t0 = _MINIMAL_PARAMS["coa_time"]
        params = {
            **_MINIMAL_PARAMS,
            "distance": np.float64(_MINIMAL_PARAMS["distance"]),
        }
        detector_names = ["H1", "L1"]
        background = {name: TimeSeries(np.zeros(n), t0=t0, sample_rate=fs) for name in detector_names}

        out_path = tmp_path / "simulated.hdf5"
        expected = DetectorStrainStack.from_mapping(detector_names, background)

        sim = CBCSimulator(waveform_model="IMRPhenomD")
        with patch.object(sim, "simulate", return_value=expected) as mock_simulate:
            result = sim.write(
                out_path,
                params,
                detector_names,
                background,
                sampling_frequency=fs,
                minimum_frequency=20.0,
                format="hdf5",
            )

        mock_simulate.assert_called_once()
        assert result is expected
        assert out_path.exists()

        params_sidecar = tmp_path / "simulated_params.json"
        assert params_sidecar.exists()
        saved = json.loads(params_sidecar.read_text())
        assert saved["distance"] == pytest.approx(_MINIMAL_PARAMS["distance"])


class TestTheProjectionBackend:
    """``projection_backend`` chooses an implementation, and must not choose a different answer."""

    #: Long enough that the rotating branch resamples at a delay that actually moves across the
    #: buffer, short enough that the host path's per-sample Astropy call stays affordable in a
    #: unit test. The device path's agreement over minutes-long spans is pinned separately, in
    #: ``tests/projection/test_projection_network.py``.
    _DURATION = 32.0
    _SAMPLING_FREQUENCY = 256.0

    @pytest.fixture
    def _sixty_four_bit(self):
        """Restore ``jax_enable_x64`` around a test that constructs a jax-backed simulator.

        The constructor turns x64 on deliberately and process-wide, which is right for a run and
        wrong to leave behind in a test session: tests run in random order and the flag changes
        the dtype of unrelated JAX work.
        """
        jax = pytest.importorskip("jax")
        previous = jax.config.jax_enable_x64
        yield
        jax.config.update("jax_enable_x64", previous)

    @classmethod
    def _simulator(cls, projection_backend: str) -> CBCSimulator:
        """Return a simulator whose polarizations are a deterministic chirp, not a waveform model.

        The projection is what is under test, so the generator is replaced by something cheap and
        reproducible; a real approximant would make the comparison depend on the waveform library
        as well.
        """
        sim = CBCSimulator(waveform_model="toy-chirp", projection_backend=projection_backend)
        sim.register_waveform_model("toy-chirp", cls._chirp)
        return sim

    @classmethod
    def _chirp(cls, *, tc: float, sampling_frequency: float, **_: object) -> tuple[TimeSeries, TimeSeries]:
        n = int(cls._DURATION * sampling_frequency)
        t = np.arange(n) / sampling_frequency
        phase = 2.0 * np.pi * (20.0 * t + 0.5 * t**2)
        envelope = np.hanning(n)
        return (
            TimeSeries(envelope * np.cos(phase), t0=tc, sample_rate=sampling_frequency),
            TimeSeries(envelope * np.sin(phase), t0=tc, sample_rate=sampling_frequency),
        )

    @pytest.mark.requires_lalsuite
    def test_it_defaults_to_the_host_path(self):
        """Unchanged behaviour for every caller that does not ask: no JAX, no device path."""
        assert CBCSimulator(waveform_model="IMRPhenomD").projection_backend == "numpy"

    def test_a_transient_subclass_that_never_sets_it_projects_on_the_host(self):
        """The attribute is inherited, so a third-party subclass needs no optional dependency."""
        assert TransientSimulator.projection_backend == "numpy"

    def test_an_unknown_name_is_refused_at_construction(self):
        """Named at construction and used much later, so an unchecked typo would surface far away."""
        with pytest.raises(ValueError, match="projection_backend must be 'numpy' or 'jax'"):
            CBCSimulator(waveform_model="IMRPhenomD", projection_backend="cuda")

    def test_an_unknown_name_is_refused_before_the_waveform_stack_loads(self):
        """Validated first, so the documented error survives a waveform library that cannot load.

        ``WaveformFactory`` enumerates its backend's approximants at construction, which imports
        the waveform library and can fail on its own. Validating after that would report the
        library's failure for a configuration whose actual mistake is the name given here, and the
        documented ``ValueError`` would never be raised.
        """

        class _UnusableBackend:
            def available_approximants(self):
                raise ImportError("the waveform library is not installed")

            def generate_td_waveform(self, **_):  # pragma: no cover - never reached
                raise NotImplementedError

        with pytest.raises(ValueError, match="projection_backend must be 'numpy' or 'jax'"):
            CBCSimulator(
                waveform_model="IMRPhenomD",
                waveform_backend=_UnusableBackend(),
                projection_backend="cuda",
            )

    @pytest.mark.requires_gwpy
    @pytest.mark.usefixtures("_sixty_four_bit")
    def test_the_device_backend_reproduces_the_host_backend(self):
        """Same strain out of ``simulate``, so selecting it is a substitution and not a new answer.

        Measured through the whole per-event path rather than through the projection alone: what
        this adds over the projection's own equivalence tests is that the simulator forwards the
        selection at all. A test that only compared the two projections would pass unchanged if
        ``simulate`` ignored the attribute.
        """
        pytest.importorskip("jax")
        detectors = ["H1", "L1"]

        host = self._simulator("numpy").simulate(
            _MINIMAL_PARAMS,
            detectors,
            sampling_frequency=self._SAMPLING_FREQUENCY,
            minimum_frequency=20.0,
        )
        with patch(
            "gwmock_signal.simulator._project",
            wraps=_project,
        ) as projection:
            device = self._simulator("jax").simulate(
                _MINIMAL_PARAMS,
                detectors,
                sampling_frequency=self._SAMPLING_FREQUENCY,
                minimum_frequency=20.0,
            )
        # Without this the comparison below is vacuous: a `simulate` that dropped the selection
        # would project on the host twice and agree with itself perfectly.
        assert projection.call_args.kwargs["backend"] == "jax"

        for index, name in enumerate(detectors):
            host_strain = np.asarray(host.data[index], dtype=float)
            device_strain = np.asarray(device.data[index], dtype=float)
            peak = float(np.max(np.abs(host_strain)))
            assert peak > 0.0, "a null response would make the comparison below vacuous"
            worst = float(np.max(np.abs(device_strain - host_strain))) / peak
            assert worst < 1e-10, f"{name} differs between backends by {worst:.3e} of peak"

    @pytest.mark.requires_gwpy
    @pytest.mark.usefixtures("_sixty_four_bit")
    def test_the_device_backend_refuses_a_constant_pattern(self):
        """``earth_rotation=False`` has no device implementation, and must not be served silently."""
        pytest.importorskip("jax")
        with pytest.raises(ValueError, match="only available with earth_rotation=True"):
            self._simulator("jax").simulate(
                _MINIMAL_PARAMS,
                ["H1"],
                sampling_frequency=self._SAMPLING_FREQUENCY,
                minimum_frequency=20.0,
                effects=ProjectionEffects.long_wavelength(earth_rotation=False),
            )
