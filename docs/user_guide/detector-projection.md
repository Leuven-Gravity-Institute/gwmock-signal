---
title: Detector projection examples
description:
    Example workflows for projecting GW polarizations onto ground-based detector
    networks.
---

# Detector projection examples

After generating **plus** and **cross** polarizations (see
[Waveforms](waveform.md)), the next step in many pipelines is to compute the
**strain in each interferometer** using the detector **antenna patterns**
$F_{+}$, $F_{\times}$ and **geometric time delays** relative to the geocenter.
This is required for **injection into multi-detector data**, **end-to-end
simulations**, and cross-checks with **matched filtering** that use the same sky
location and polarization as the search.

This page is **examples only**. **Signatures, parameter semantics, return types,
and exceptions** for `project_polarizations_to_network` live exclusively in the
**[Projection API](../api/projection/)** (generated from docstrings).

<!-- markdownlint-disable -->

!!! tip "API reference"

    Use **API → Projection** for the full contract; the sections below are
    narrative + runnable snippets.

<!-- markdownlint-restore -->

## Example 1 — Waveform then H1 / L1 / V1 projection

```python
from gwmock_signal.waveform import WaveformFactory
from gwmock_signal.projection import project_polarizations_to_network

tc = 1_400_000_000.0
factory = WaveformFactory()
pol = factory.generate(
    "IMRPhenomD",
    {
        "tc": tc,
        "detector_frame_mass_1": 36.0,
        "detector_frame_mass_2": 29.0,
        "spin_1z": 0.0,
        "spin_2z": 0.0,
        "distance": 410.0,
        "inclination": 0.0,
        "coa_phase": 0.0,
    },
    sampling_frequency=4096.0,
    minimum_frequency=20.0,
)

# Sky location and polarization (radians)
ra = 1.23
dec = -0.45
psi = 0.78

strains = project_polarizations_to_network(
    pol,
    ["H1", "L1", "V1"],
    right_ascension=ra,
    declination=dec,
    polarization_angle=psi,
)
for name, h in strains.items():
    print(name, h.shape, h.t0)
```

Each returned series is longer than the polarizations and starts earlier. The
projection delays the signal by the light-travel time from the geocentre to the
detector, up to about 21 ms, so the polarizations are zero-padded at both ends
by `edge_padding(sample_rate, sinc_taps, kaiser_beta)` samples (from
`gwmock_signal.projection.resampling`) before projecting, and the output covers
the padded span on the input's sample lattice. The padding is the bound for any
ground-based detector plus the resampling kernel's half-width, so every
detector, sky position and backend gets the same start time and length. Inside
the input's span the samples are those of a same-length projection, up to
rounding; outside it they hold the delayed signal a same-length projection would
drop. This matters most for signals shorter than the delay: a 0.1 ms burst, 17
samples at 8192 Hz, would otherwise be lost entirely. Crop to the input's span
if you need it, at the cost of that content; injecting the series into data
places it by its own start time.

When the strain will be added to a segment, pass that segment's lattice as
`output_grid=SamplingGrid(segment_start, sample_rate)` (from
`gwmock_signal.sampling_grid`). The returned series then starts on that lattice,
up to one sample before the padded span, and its samples are the detector strain
at the lattice times: the sub-sample offset is applied with the delay, in the
one resampling the projection already makes. Adding it to the segment is then an
add by whole samples. Without it, a series that starts between the segment's
samples must be resampled a second time to be added, and that second step cannot
reproduce what the polarizations' band-limited interpolant puts past the ends of
the buffer. The cost is largest at the buffer's ends, where it is of the order
of the strain's own value there, and grows as the signal's content approaches
Nyquist. Measured at 8192 Hz, it is 2e-10 of the peak at the ends of a 30 + 25
solar-mass binary black hole whose strain starts at 1.6e-10, and 1.6e-5 for a
binary neutron star whose 256 s buffer starts at 4.3e-6; at least 2 s from the
ends, 3e-10 to 4e-9 on the binary black holes and neutron star-black hole
binaries measured, almost all of it near Nyquist; the binary neutron star is
still near its peak there, and reached 3.6e-6. `TransientSimulator.simulate`
takes the same `output_grid`; with a `background` on that lattice the strain is
added to it by whole samples.

## Example 2 — Short segment, fixed antenna pattern

For very short waveforms where Earth rotation over the segment is negligible:

```python
from gwmock_signal.projection.effects import ProjectionEffects

strains = project_polarizations_to_network(
    pol,
    ["H1", "L1"],
    right_ascension=0.5,
    declination=0.3,
    polarization_angle=1.0,
    effects=ProjectionEffects(earth_rotation=False),
)
```

## Projection effects

Every source -- compact binaries, bursts and continuous waves -- is projected by
the same code, and `ProjectionEffects` says which physical effects it includes.
**All are on by default**, and each can be turned off on its own:

| Effect              | What it is                                                                                                                                                    |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `earth_rotation`    | The antenna pattern and delays follow the Earth's rotation sample by sample. Off, they are held at the span's midpoint, which suits only a signal of seconds. |
| `finite_arm_length` | Each arm responds to the strain averaged along the light's round trip; see [Finite-arm response](#finite-arm-response).                                       |
| `source_precession` | The J2000 source direction is precessed to the epoch of date before the Earth's orientation is applied, as LALPulsar's barycentring does.                     |
| `roemer_delay`      | The light-travel time between the geocentre and the solar-system barycentre, from the Earth's orbit.                                                          |
| `einstein_delay`    | The relativistic time dilation of the Earth's clock, TDB minus TT.                                                                                            |
| `shapiro_delay`     | The Sun's gravitational delay.                                                                                                                                |

```python
from gwmock_signal.projection.effects import ProjectionEffects

everything = ProjectionEffects()  # the default
no_solar_system = ProjectionEffects(roemer_delay=False, einstein_delay=False, shapiro_delay=False)
lal_convention = ProjectionEffects.long_wavelength()  # all off
lal_convention_rotating = ProjectionEffects.long_wavelength(earth_rotation=True)
```

`ProjectionEffects.long_wavelength()` is the convention of Bilby's and PyCBC's
default projection: a point detector at its vertex, a geocentre at rest and a
J2000 direction with sidereal time of date. An analysis using that convention
recovers a right ascension offset from an injection made with
`source_precession` on (about 0.43 degrees in 2030), and a slightly different
waveform for a long or loud signal; turn the effects off to match it exactly.

**The solar-system delays for a transient.** A compact binary's `coa_time` and a
burst's `peak_time` are geocentre times, and a catalogue's detector-frame masses
already include whatever constant Doppler shift the source has. So for a
transient the solar-system delay enters only through how it **changes** across
the signal: its value and its rate at the reference time are taken out. What
remains is the Earth's orbital acceleration -- for a binary neutron star in the
Einstein Telescope band from 5 Hz, about 4.5 hours long, up to 2.7 ms of timing
over the sky (2.5 ms at the sky position of the package's test) and 0.1 rad of
phase; for anything lasting minutes, microseconds or less. The simulators pass
the reference time themselves; `project_polarizations_to_network` takes
`reference_time`, and without it the time of the polarizations' peak power. A
continuous wave, whose parameters are defined at the barycentre, takes the
delays in full.

**The ephemeris.** The delays are LALPulsar's (`XLALBarycenter` in its original
time system, with the site term from the projection's own geometry), computed
from the JPL DE405 tables LALPulsar ships, `earth00-40-DE405.dat.gz` and
`sun00-40-DE405.dat.gz`. They agree with `lalpulsar.Barycenter` at the geocentre
to 1e-13 s. A table not found locally is downloaded once from the LALSuite
repository into the cache: `$GWMOCK_SIGNAL_CACHE_DIR/ephemeris` if that variable
is set, otherwise `~/.cache/gwmock-signal/ephemeris` (`$XDG_CACHE_HOME` when
set; `~/Library/Caches/gwmock-signal/ephemeris` on macOS). On a machine without
network access, copy the files there or pass their paths
(`ephemeris=SolarSystemEphemeris(earth=..., sun=...)` to the projection, the
simulators' `ephemeris` argument). A table named by its bare name is looked up
in the working directory, then in the cache. The package records the SHA-256 of
both default tables (compressed and not), and a table looked up by one of those
names must be byte-for-byte that one wherever it is found; a corrupt copy is
refused with a message saying so, and deleting it lets it download again. A path
with a directory, such as `tables/earth00-40-DE405.dat.gz`, is your own table
and is used as it is. The tables cover 2000 to 2040; a span outside them is
refused while any solar-system delay is on.

## Example 3 — Custom detectors (advanced)

For observatories not in the built-in LAL cache, pass
`gwmock_signal.detector.CustomDetector` instances (or load a YAML/JSON network
with [`Network.from_file`](../api/network/) or a bundled ET preset such as
`Network.from_preset("ET-Triangle-Sardinia")`) and use the same
`project_polarizations_to_network` call pattern as for `H1` / `L1` strings. See
the **[Projection API](../api/projection/)** for the supported `detector_names`
types.

Custom detectors, the ET presets included, project in double precision by
default. Earlier versions projected them through LAL in single precision, so
their strain now differs at that rounding, about 1.5e-7 of peak; see
[Custom detectors](custom-detectors.md) for the `precision` option that
reproduces it.

## Parameter and units checklist

| Quantity                                               | Unit        | Notes                                                   |
| ------------------------------------------------------ | ----------- | ------------------------------------------------------- |
| `right_ascension`, `declination`, `polarization_angle` | radians     | Same convention as PyCBC `Detector.antenna_pattern`.    |
| GW polarizations                                       | strain      | Dimensionless \(h\); output strains are dimensionless.  |
| Time bases                                             | GPS seconds | Input `plus`/`cross` must share a compatible time axis. |

## Edge cases and pitfalls

- **Misaligned arrays:** If `plus` and `cross` differ in length, sample rate, or
  epoch, the implementation should raise a clear error before projecting.
- **Unknown detector:** Invalid IFO names should fail with an actionable message
  listing supported or loaded detectors.
- **Unconfigured custom sites:** Custom interferometer configs must be loaded
  successfully; otherwise projection is undefined.
- **Numerics:** Off-grid injection resamples with a windowed-sinc kernel, which
  can ring at the edges of an injection that does not taper to zero; for
  production injections, prefer waveforms that are windowed or long enough that
  edge effects are negligible.
- **Content near Nyquist:** With `earth_rotation=True` the polarizations are
  resampled at the delayed times with the same kernel, accurate to 0.8 x
  Nyquist. For a whole signal tapered to zero at both ends, pass `tapered=True`:
  the polarizations are oversampled exactly first, and the projection is
  accurate up to their Nyquist frequency. Not for a piece cut from a longer
  signal, such as a continuous-wave segment, whose cut ends the global
  interpolation would ring from. `earth_rotation=False` shifts exactly in the
  frequency domain and ignores the option.

## Choosing the projection implementation

The `earth_rotation=True` branch has two implementations of the same algorithm,
selected by `backend` on `project_polarizations_to_network`, or by
`projection_backend` on a simulator that projects for you:

```python
from gwmock_signal import CBCSimulator

simulator = CBCSimulator(waveform_model="IMRPhenomD", projection_backend="jax")
```

- `"numpy"` — the default on `CBCSimulator` and on the projection function. Runs
  on the host, needs no optional dependency, and asks Astropy for sidereal time
  at every sample.
- `"jax"` — the same algorithm compiled into one fused kernel. Requires JAX
  (`pip install 'gwmock-signal[jax]'`), and **runs on whatever JAX backend is
  installed**: on a CPU with the plain wheel, on a GPU with a CUDA build. The
  continuous-wave simulator already defaults to it.

`BurstSimulator` takes the same argument; see
[Projecting on the device](burst-injections.md#projecting-on-the-device) for how
it keeps one kernel per few burst lengths.

**What it buys.** Projection is where a long transient spends its time: measured
at 1024 s and 8192 Hz across five ET detectors, it was 604 s of a 620 s
single-event run — 97% — and the device path did the same work in 225 s, **2.7x
faster on the same CPU**. A short segment will not show this, since the fixed
compilation cost is then a larger share.

**It is not a different answer.** The two agree to ~1e-10 of peak, and through
`CBCSimulator.simulate` at 32 s and 256 Hz the measured worst disagreement was
8.0e-13 of peak. The difference is floating-point reassociation.

Two constraints come with `"jax"`:

- It is only available with `earth_rotation=True`. The constant-pattern branch
  is a single frequency-domain phase shift with no device implementation, and it
  is already the cheap branch; asking for both is refused rather than silently
  served from the host.
- One call may span at most `MAX_LINEAR_SIDEREAL_SPAN_SECONDS` (86400 s). The
  device cannot call Astropy, so it takes sidereal time from the host as chords
  between Astropy values that bend at each UTC midnight; that model is validated
  to that span and refused beyond it. Consecutive segments are unaffected at any
  run length, because each one re-anchors.

It also requires JAX in 64-bit mode, which the simulators enable for you when
you select it. Calling the projection function directly does not: in 32-bit mode
it raises rather than returning a series that is wrong by ~1% of peak while
still looking like strain.

## Signals generated in windows

A light binary from a low cutoff lasts days: a 2.46 + 0.45 $M_\odot$ binary from
2.5 Hz has a $1.05 \times 10^6$ s buffer, about $8.6 \times 10^9$ samples at
8192 Hz. Such a signal is too long to generate in one buffer and longer than
one projection call may span. `CBCSimulator.needs_window(params, fs, f_min)`
says so: it is true when the buffer and the projection's padding at both ends
exceed `MAX_LINEAR_SIDEREAL_SPAN_SECONDS`, and for some shorter signals if you
tell it how long your windows are (below). The signal is then simulated one time
window at a time:

```python
strain = sim.simulate(
    params,
    ["H1", "L1"],
    sampling_frequency=8192.0,
    minimum_frequency=2.5,
    output_grid=grid,
    window=(segment_start, segment_end),
)
```

Windows also pay for a signal of hours. The cost of a whole waveform grows with
its buffer, which stays in memory, while a window away from the merger costs a
few seconds. Tell `needs_window` how long your windows are, with
`window_duration`, and it is also true above `MAX_WHOLE_SIGNAL_SECONDS` (two
hours) if they last at least `MIN_WINDOW_SECONDS` (256 s) and the model can be
generated in windows. Any other signal that the projection takes is generated
whole. For three detectors at 8192 Hz on one CPU core, with
`projection_backend="jax"` and every effect on, precessing IMRPhenomXPHM
binaries from 2.5 Hz took:

| Masses ($M_\odot$) | Buffer | Whole         | 2048 s windows | 512 s windows |
| ------------------ | ------ | ------------- | -------------- | ------------- |
| 22 + 17.6          | 8192 s | 156 s, 5.1 GB | 97 s, 2.5 GB   | 104 s, 1.8 GB |
| 15 + 12            | 8192 s | 253 s, 5.2 GB | 120 s, 2.5 GB  | 115 s, 1.8 GB |

A buffer of 4096 s took 108 s whole and 174 s in 2048 s windows.

For a binary neutron star the memory matters more. On a slower core, an
IMRPhenomXP_NRTidalv3 signal of 4 + 3.6 $M_\odot$ with multibanding off, whose
buffer lasts 16,384 s, took 393 s and 9.2 GB whole, and 236 s and 1.7 GB in
2048 s windows. One of 1.6 + 1.44 $M_\odot$ (65,536 s) took 667 s and 1.6 GB in
windows.

The LAL backend generates each window by band synthesis. For each co-precessing
harmonic group $|m|$ it evaluates the frequency-domain model only on the band
whose stationary-phase times cover the window plus margins, from
$m/2 \cdot f_{22}(\tau)$. It tapers the band edges, and transforms back at the
lowest rate the band allows. Memory and time scale with the window and its
band, so the buffer length no longer matters. The margins are 16 times the
time–frequency resolution $1/\sqrt{\dot f}$ at each edge. The polarizations
reach past the window by the projection's padding, then taper to zero, and are
projected as a whole tapered signal is. With `reference_time` at `coa_time`,
every window absorbs the solar-system delay at the same time.

Windows are available for the models whose harmonics are named per mode
(IMRPhenomXPHM, IMRPhenomXHM, IMRPhenomXP, IMRPhenomXAS) and for the tidal model
IMRPhenomXP_NRTidalv3. IMRPhenomXPHM and IMRPhenomXP_NRTidalv3 need both
multibanding thresholds set to 0 (`PhenomXPHMThresholdMband`,
`PhenomXHMThresholdMband` in `waveform_arguments`), IMRPhenomXHM the second;
IMRPhenomXP and IMRPhenomXAS read neither. A frequency sequence is
evaluated exactly, while multibanding interpolates the model on its uniform
grid, so with a threshold left on a window would differ from the whole buffer
by $\sim 10^{-3}$ of peak through merger (up to $1.6 \times 10^{-3}$ for
IMRPhenomXP_NRTidalv3, on five binaries). Such a request is refused, naming the
thresholds to set; a `ModeArray` does not turn multibanding off. Another model
refuses a signal that needs windows. A window is projected with
`earth_rotation` on only.

Measured accuracy against the whole signal, for binaries short enough to
generate both ways:

- polarizations: $\le 7 \times 10^{-7}$ of peak (6 + 4 $M_\odot$ precessing,
  2048 Hz), $\le 4 \times 10^{-6}$ (30 + 24 $M_\odot$, 1024 Hz), $\le 7 \times
  10^{-7}$ (IMRPhenomXP_NRTidalv3, five binaries of 3 to 11.4 $M_\odot$, 4096 and
  8192 Hz);
- projected strain: $\le 3 \times 10^{-5}$ of the detector's peak, the same for
  `projection_backend="numpy"` and `"jax"`.

Generating a 2048 s window of the twelve-day binary takes 1 to 10 s and peaks
at 1.3 GB. The time hardly depends on the window's length, because the margins are
hours long, so up to $2^{24}$ samples (2048 s at 8192 Hz) are generated in one
call and cut into the blocks that are projected (below). Generated in stretches
of another length, the same samples differ by about $2 \times 10^{-7}$ of their
peak, which is within the accuracy above.

A stretch that holds the merger is generated at the full bandwidth over its
whole length, and its blocks need a higher projection rate. The last few
minutes before the coalescence are therefore generated apart from the rest of
their window.

Before the signal's content begins, a window is zero, as the whole signal's strain
leaves out the padding there (below). Days before `reference_time` the delay that is
left can bring the content forward, by up to 11 s at twelve days, and the window is
zero before that.

## Long signals are projected in blocks

The rotating projection keeps per-sample intermediates for its whole input:
about 0.3 kB a sample with `projection_backend="jax"` on a CPU with every effect
on, and about 1.3 kB on an accelerator, as compiled. A binary neutron star from 2.5 Hz
has a buffer of $1.6 \times 10^4$ s or more, which one call cannot project in
bounded memory. With `earth_rotation` on, `simulate` therefore projects any
signal longer than `MAX_PROJECTION_BLOCK_SAMPLES` ($2^{21}$ samples, 256 s at
8192 Hz) in blocks of that length, and a window likewise. A block is never longer
than the span it covers, so a short window projects little more than itself, and
at low sample rates it is shortened so that it and its margins stay within the
rotating projection's 86,400 s. With `earth_rotation`
off the projection holds no per-sample rotation and stays one call. Each block is projected from its own piece
of the polarizations: the block, the projection's margins and a 2 s raised-cosine
taper to zero beyond them, projected as a whole tapered signal is. Every piece of
one call has the same length, so one compiled device kernel serves them all at one
sampling rate.
The strain a window or a block-wise projection returns is a crop of the
projection, so injection treats its ends as untapered. A signal
generated whole is sliced from its buffer.

The blocks of a signal generated whole start where its content begins, from the
waveform backend's plan (`signal_start_duration`), and run to the buffer's end.
The buffer before that is padding up to its sample count. It holds the
transform's wrap-around of the ringdown at its first samples and the residue of
the conditioning taper: below $10^{-4}$ of the peak for every model measured,
the bound used for content left outside a buffer ($7.2 \times 10^{-6}$ for IMRPhenomXPHM
with multibanding off, $6.4 \times 10^{-5}$ with it on, $3.9 \times 10^{-5}$
for IMRPhenomNSBH). Skipping it halves the projection of
a median binary neutron star from 2.5 Hz (8466 s of a 16,384 s buffer).
`CBCSimulator.strain_start_duration` gives the seconds before coalescence at which
the returned strain starts, for a caller that assigns events to segments;
`pre_coalescence_duration` gives where the buffer starts. The first is `None` when a
backend cannot say how long the buffer is and the answer depends on it; go by the
second then, as no content lies before the buffer.

Block-wise and one-call projection agree to $4 \times 10^{-6}$ of the
detector's peak where both run (30 + 24 $M_\odot$ from 8 Hz at 1024 Hz in 16 s
blocks, numpy and jax alike). A signal of at most `MAX_PROJECTION_BLOCK_SAMPLES`
takes the one-call path, unchanged, padding included.

### Blocks at a reduced sampling rate

Hours before its merger, a light binary holds nothing above a few tens of hertz,
and a sample costs the same to project whatever it holds. A block is therefore
projected at 256 Hz, or else at 1024 Hz, when its content allows it and the rate
divides the sampling frequency. The block's polarizations fall to zero at both ends,
so cutting their spectrum at the reduced rate's Nyquist frequency resamples them
exactly, and the projected strain is interpolated back onto the output lattice by
extending its spectrum with zeros. Before a rate is used, the content it would cut
is transformed back, over the block and everything the projection reads beyond it:
if its largest sample is above `REDUCED_RATE_TOLERANCE` ($10^{-8}$) of the
polarizations' peak in the block, the next rate is tried, and then the full one.
A block beside margins more than twice as loud as itself, as where a signal sets
in, is projected at the full rate: the projection's kernel errs in proportion to
all it reads, the margins included.
A block projected at the full rate is computed as if there were no reduced rate.
A signal that takes the one-call path is always projected at the full rate.

The content cut sets the error. Every detector's strain is within
$2 \times 10^{-8}$ of the full-rate projection, relative to the polarizations'
peak in the block, which is far below the $4 \times 10^{-6}$ between block-wise and
one-call projection. The error is an amplitude, the same for every detector: a
detector that is almost blind to the source has less strain to compare it with. In
256 s blocks at 8192 Hz with every effect on, the largest difference measured was
$4 \times 10^{-9}$ of the strain's own peak for IMRPhenomXPHM and
$1 \times 10^{-10}$ for IMRPhenomXP_NRTidalv3, which needed 1024 Hz.

A block in which the solar-system tables' expansion steps between two entries (up
to $5 \times 10^{-8}$ s of delay, every 7200 s) is the exception. The reduced rate
rounds the step off, and the strain near it differs by up to $10^{-6}$ of the peak
($5 \times 10^{-7}$ measured), no more than the step itself moves it.

The blocks bound the projection's working memory, not the generation's or the
output's. Generating a buffer whole peaks at about 68 bytes a sample (measured:
9.18 GB for the median binary neutron star's 16,384 s buffer at 8192 Hz,
$1.34 \times 10^8$ samples), from the one-sided spectra and the conditioning
copies; the projection adds nothing to that peak. Storing the result takes
8 bytes a sample per series. For a 65,536 s buffer at 8192 Hz that is about
37 GB to generate (an estimate, scaled from the measured peak) and 4.3 GB for
each polarization and 12.9 GB for three detectors' strain once generated.

## Finite-arm response

LAL, Bilby and PyCBC's default projection treat each detector as a point at its
vertex: the long-wavelength response. A real arm measures the strain averaged
along the light's round trip to its end mirror and back. For an arm of length
`L` the two differ at order `f L / c`: about 1e-2 at 100 Hz and 0.1 at 1 kHz for
a 10 km arm. The round-trip response is on by default (`finite_arm_length` in
`ProjectionEffects`):

```python
from gwmock_signal.network import Network
from gwmock_signal.projection import project_polarizations_to_network

triangle = Network.from_preset("ET-Triangle-EMR")
strain = project_polarizations_to_network(
    {"plus": hp, "cross": hc},
    triangle.detector_names,
    right_ascension=ra,
    declination=dec,
    polarization_angle=psi,
    tapered=True,
)
```

Each arm is weighted by the single-arm transfer function of Essick, Vitale &
Evans, "Frequency-dependent responses in third generation gravitational-wave
detectors",
[Phys. Rev. D 96, 084004 (2017)](https://doi.org/10.1103/PhysRevD.96.084004),
Eq. (4). PyCBC offers the same function as
`Detector.antenna_pattern(..., frequency=f)` and jim as
`finite_arm_length=True`; the formula is in the docstring of
`gwmock_signal.projection.kernels.finite_arm_residual`.

**Where it matters most: the triangle's null stream.** In a triangle each arm
line is read by two interferometers with opposite signs, so a signal cancels in
`E1 + E2 + E3` only if both read it as the same average. At their vertices they
read it 10 km apart. For a 100 Hz wave packet on the `ET-Triangle-EMR` preset,
at the sky position of `tests/projection/test_finite_arm.py`, the null stream
holds 1.9e-2 of a single detector's peak with the long-wavelength response and
7e-7 with the finite-arm one; at 700 Hz, 0.13 and 2.4e-4. What remains with
finite arms grows as `f^3`, from the difference between the two ends of each
round trip.

**How it follows Earth's rotation.** On the `earth_rotation=True` branch each
arm is resampled at its own midpoint delay, sample by sample, as the vertex is
for the long-wavelength response, and the rest of the round trip is applied as a
filter that follows the arm's changing angle to the source. Against the
definition -- the strain of an analytic wave averaged by quadrature along each
arm's light path, with Earth turning during the trip -- it agrees to 1e-11 of
peak at 100 Hz, 4e-10 at 700 Hz and 3e-9 at 1.8 kHz. The difference is bounded
by the Doppler shift of Earth's rotation (at most 1.5e-6) times the round trip's
own correction, since the filter is applied in detector time. With
`tapered=True` that filter is exact up to Nyquist; otherwise it is as accurate
as the resampling kernel, to 0.8 of Nyquist. The same Doppler shift carries what
lies within that fraction of Nyquist in the polarizations just past Nyquist in
an arm's strain. Sampled at the polarizations' rate it would alias and take the
filter's response at the frequency it aliases to -- `conj R` instead of `R`, a
difference of 13% of the response at Nyquist for 15 km arms at 8192 Hz -- so
with `tapered=True` the filter is applied to the arm's strain read also half a
sample after each sample, twice as finely, and read back at the samples. For a
signal whose spectrum reaches Nyquist that removed a line at Nyquist of 1.7e-10
of the peak, spread over hundreds of seconds around the merger; for a packet
centred 1 Hz below Nyquist, 1.3e-5 of its peak. The `earth_rotation=False`
branch applies the whole response exactly in the frequency domain, at the span's
midpoint.

**What it needs and costs.**

- An arm length for every detector. A built-in code has LAL's (twice the
  vertex-to-midpoint distance LAL records); the ET presets carry their design
  lengths, 10 km for the triangles and 15 km for the 2L; a `CustomDetector`
  takes `arm_length_m`. A detector without one is refused, as are LAL's resonant
  bars.
- Nothing of the backend: the device projection includes it too. The
  stochastic-background simulator projects nothing, and its detector response is
  the overlap reduction function it is given.
- About twice the time of the long-wavelength projection on the rotating branch,
  since each arm is resampled separately: 28.5 s against 14.0 s for 64 s of
  signal at 8192 Hz on a three-detector triangle.
- With `tapered=True`, each arm read a second time, half a sample later, for the
  residual. On the host that about doubles the finite-arm projection's time (421
  s against 216 s for 512 s at 8192 Hz on a triangle, two threads).

The device projection reads a tapered signal, which it has oversampled by two,
with a kernel of 47 taps in place of 127: with nothing above half its Nyquist
frequency to read, the shorter kernel is as accurate, to 2e-14 of the peak. It
takes the round trip's filter as a sum of about ten products of a function of
frequency and a function of the arm's angle, and on a CPU it works through the
samples in blocks that fit the processor's cache. For an ET triangle at 8192 Hz
with every effect on, one CPU thread projects 256 s of a day-long signal in 28 s
and 1.8 GB, compilation included, against 112 s and 5.0 GB in version 0.25.0.
Those are times at the full rate; far from the merger the
[reduced sampling rate](#blocks-at-a-reduced-sampling-rate) is faster.
Another `sinc_taps` or `kaiser_beta` than the default is used as given.

## Scientific notes

- Antenna patterns and delays follow **PyCBC/LAL** conventions, consistent with
  many **Bilby** and **PyCBC** analyses, except for sidereal time (next note).
  With `ProjectionEffects.long_wavelength()`, that is; by default the response
  is the finite-arm one and the direction is precessed (see
  [Projection effects](#projection-effects)).
- **Sidereal time follows the Earth's measured rotation (UT1), not UTC.** The
  orientation of a detector on the rotating Earth is set by the Earth Rotation
  Angle, which IAU 2000 Resolution B1.8 defines as a linear function of UT1;
  Greenwich Mean Sidereal Time is that angle plus the accumulated precession
  (Kaplan 2005, USNO Circular 179, eq. 2.12 and Resolution B1.8,
  [arXiv:astro-ph/0602086](https://arxiv.org/abs/astro-ph/0602086)). UT1 is
  measured and published by the IERS; UTC is kept within 0.9 s of it by leap
  seconds. gwmock-signal takes sidereal time from Astropy with the IERS UT1-UTC,
  so the detectors rotate with the Earth's measured rotation. (Sidereal time is
  the mean one: nutation is not modelled.) LAL's `GreenwichMeanSiderealTime`,
  which the PyCBC and Bilby analyses built on it use, converts GPS time to UTC
  and evaluates its own sidereal-time series with UTC in place of UT1. It agrees
  with the IAU 2006 series at UT1 = UTC to 1e-7 rad, so the difference from
  gwmock's is that substitution: LAL's exceeds it by minus UT1-UTC times the
  Earth's rotation rate (+2.2e-5 rad at GPS 1e9, where UT1-UTC = -0.305 s; at
  most 6.6e-5 rad either way), plus the 1e-7 rad between the two series.
- **What that difference does to an analysis.** Sidereal time enters the
  projection only through the hour angle, sidereal time minus right ascension.
  At any one time, then, strain simulated here is the strain a UTC-convention
  pipeline computes for the right ascension shifted by the whole sidereal-time
  difference: minus (UT1-UTC) times 7.29e-5 rad/s, to within the 1e-7 rad
  between the two series. An analysis with LAL, PyCBC or Bilby recovers the
  right ascension offset by that much (+2.2e-5 rad, about 5 arcsec, at GPS 1e9),
  and the waveform and the SNR are unchanged. The offset is fixed only as far as
  UT1-UTC is: it drifts with it, by about 0.7 ms a day near GPS 1e9 (5e-8 rad a
  day, so 4e-9 rad across a 1.8-hour signal, and from 2.2e-5 to 2.5e-5 rad over
  the following month), and it steps by 7.3e-5 rad at a leap second, where
  UT1-UTC changes by 1 s. With `source_precession` on the offset applies to the
  right ascension of date that the projection uses, not to the J2000 value
  passed in. Compare recovered and injected right ascensions with this offset in
  mind when the comparison is at arcsecond level.
- For long signals or high precision, keep **`earth_rotation=True`** unless you
  have verified the approximation.

## See also

- [User guide overview](index.md)
- [Waveforms](waveform.md) — produce `plus` / `cross`
- [Strain injection](strain-injection.md) — embed projected strain in a segment
- [Projection API](../api/projection/)
- [API overview](../api/index.md)
- [Documentation home](../index.md)
