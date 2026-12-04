# PTC Time Crystal Emulator

Reusable, method-first numerical tools for photonic time crystals. The first
target is a physically audited low-dimensional Maxwell/Floquet emulator that
can later bridge to qBIC and coupled-mode models.

This repository is the public code workspace for the emulator. Research
evidence and execution data are maintained separately from this codebase.

## Scope

- independent monodromy, Hill truncation, and direct-time checks;
- fixed-real-`k` Maxwell time-varying-medium controls;
- complex response and Floquet-pole preservation;
- convergence, residual, harmonic-tail, and energy-accounting reports;
- later, source-bounded qBIC/coupled-mode bridges.

Paper-specific reproduction of *Photonic time crystals assisted by quasi-bound
states in the continuum* is a downstream validation case. It does not define
the emulator's physical correctness.

## Provenance boundary

Research-specific source material and evidence are maintained outside this
public repository. Public code must carry source and configuration hashes for
each reproducible run.

## Development status

`ptc_emulator.lowdim` is the first landed module: the audited
low-dimensional Floquet engine (monodromy by direct integration, Hill
harmonic balance with differential-residual and harmonic-tail screening,
Jury-consistent stability verdicts, and a renormalised direct-time-domain
growth cross-check). The gate tests in `tests/` are the acceptance bar for
any quantity this engine reports.

`ptc_emulator.drude` (since 0.2.0) adds causal time-varying Drude response:
a memory-state `S/P` realization (Sdot = E - gamma S; Pdot = wp2 S),
factorized composite-Gauss quadrature of the causal two-time kernel, a
literal kernel evaluator, the equivalent `dlog(wp2)` current form, the
static Drude susceptibility, and the stationary-ADE variant kept only to
demonstrate that omitting the `dlog(wp2)/dt` term is a different model.
Gates: ODE vs kernel quadrature (<=1e-6), literal vs factorized kernel,
analytic stationary response, causality and bounded residual-DC semantics.

`ptc_emulator.drude_maxwell` (since 0.3.0) couples those states to Maxwell
at fixed real k: augmented 4-state integration (D, B, S, P), one-period
monodromy, the static Drude dispersion cubic, an independently derived
Floquet/Hill harmonic truncation whose multipliers are extracted from the
central strip (cluster averaging is deliberately avoided — it mixes
edge-polluted ladder copies), direct-time growth with per-period
renormalization, and the exact energy identity
dw/dt = 0.5 wp2'(t)|S|^2 - gamma(t) wp2(t)|S|^2 (modulation work minus
dissipation; P is bookkeeping and carries no independent energy, and the
residual dc polarization is the exactly neutral direction (D,0,0,P=D)).
Gates: static sets vs cubic, |det M| = exp(-int gamma), harmonic vs
monodromy multiplier sets with a convergence ladder, direct-time vs
multiplier growth, energy closure and no-modulation energy decay.

`ptc_emulator.drude_slab` (since 0.4.0) is the static Drude slab at normal
incidence: two independent derivations (stable admittance form and a
scaled boundary linear solve), volumetric absorption, the resistive-sheet
DC limit r(0) = -kappa/(2 + kappa) with kappa = d wp2/gamma, and the
zero-thickness, semi-infinite and lossless limits.

`ptc_emulator.drude_slab_mod` (since 0.5.0) is the periodically modulated
slab pilot: harmonic balance with exact matrix-exponential propagation, a
sponge-damped time-domain cross-check with reference subtraction, and the
steady-state energy identity O - 1 = 2W (modulation work minus
dissipation per period).

`ptc_emulator.drude_slab_pulse` (since 0.8.0) handles a slab whose plasma
frequency is modulated by a localized pulse. It provides:

- a two-frequency scattering operator on a half-offset frequency grid,
  with the stationary background on the diagonal (delta normalization),
  the transient mixing weighted by dw/(2 pi), and a branch-free
  matrix-exponential transfer;
- a multilayer-formula route (eigen square root, admittance operator)
  that must agree with that transfer;
- an exact periodized energy identity;
- an independent time-domain route with a trapezoidal slab interface and
  an exact semi-discrete energy identity;
- the low-frequency identity "reflected-field area = -1/2 residual sheet
  polarization".

`ptc_emulator.drude_slab_pulse_eq30` (since 0.9.0) extends the
pulse-modulated slab to a collision rate that also varies in time
(gamma(t) >= gamma_min > 0). It provides:

- the general two-frequency operator K2 = eps_inf Omega^2 +
  i Omega W_p (Gamma - i Omega)^-1, formed by linear solves (the
  memory propagator is strictly accretive, so it is invertible for
  every truncation and no branch choice is needed);
- an independent evaluation of the kernel columns by direct
  time-domain ODE integration (no matrix algebra);
- the periodized energy identity with the time-varying dissipation
  rate gamma(t) wp2(t) |S|^2, and an independent time-domain route
  with an exact semi-discrete energy identity.

Setting delta_g = 0 reduces the operator to `drude_slab_pulse`
exactly.

`ptc_emulator.drude_slab_pulse_eq31` provides the first-order (adiabatic)
two-frequency operator of the same slab at constant gamma,
K2 = eps_inf Omega^2 - Omega^2 W_p diag(1 / (w' (w' + i gamma))), as a
comparison control against the general operator. It is not a physical
model: its polarization carries an unphysical power term, so no energy
identity applies to it. For the validated case (modulation amplitude 0.4,
gamma = 0.1, one Gaussian incident pulse, tau_m the modulation width) it
reproduces the carrier-band spectra of the general operator within 0.8 %
of the peak amplitude for gamma tau_m >= 1, and its departure decays
roughly as tau_m^{-1.9} between tau_m = 40 and 10; for faster modulation
the departure grows to 8 % or less, reflected power is overestimated by up
to 18 %, and the boundary system becomes ill-conditioned. These numbers,
and the exponent interval [1.5, 2.5] used by the tests, are empirical:
they come from that one frozen case and its grid, not from the paper,
which states no exponent. The input-frequency pole 1/[w'(w' + i gamma)] is
excluded by the half-offset grid; no dw -> 0 extrapolation is meaningful.

Run the tests with:

    PYTHONPATH=src python -m pytest -q tests

The dedicated tier of the Eq.(31) tests (three slower cases) is opt-in:

    PTC_EMULATOR_DEDICATED=1 PYTHONPATH=src python -m pytest -q tests

Outputs of the current engine remain diagnostic until the independent gates
of the project handoff pass.
