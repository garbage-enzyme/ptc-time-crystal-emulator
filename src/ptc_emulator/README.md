# Emulator package

Reusable, method-first implementations. Paper-specific adapters and
digitization live under separate modules so the core solvers remain useful
when published parameters are incomplete.

## Modules

- `lowdim` — low-dimensional Floquet engine for
  `q'' + 2γq' + ω0²(1 + m(1 + cos ωm t))q = 0` (dimensionless units of a
  reference frequency): monodromy by direct integration, Hill harmonic
  balance with differential-residual/tail screening, Jury-consistent
  stability verdicts, renormalised time-domain growth. No I/O, no import
  side effects.
- `drude` — causal time-varying Drude response (memory state and kernel
  quadrature).
- `drude_maxwell` — the Drude medium coupled to Maxwell at fixed real k
  (monodromy, harmonic truncation, energy identity).
- `drude_slab` — static Drude slab scattering and its DC/thin/thick limits.
- `drude_slab_mod` — periodically modulated slab (harmonic balance and a
  time-domain cross-check).
- `drude_slab_pulse` — pulse-modulated slab (two-frequency operator,
  multilayer-formula route, exact energy identities, time-domain
  cross-check, low-frequency channel).
- `drude_slab_pulse_eq30` — pulse-modulated slab with a time-varying
  collision rate (general two-frequency operator, kernel columns by
  direct ODE integration, energy identities, time-domain
  cross-check).
- `drude_slab_pulse_eq31` — first-order (adiabatic) pulse-modulated slab
  at constant gamma: the two-frequency operator only, kept as a
  comparison control against the general operator (not a physical
  model).

Every module that backs reported quantities must have its numerical gates
encoded in `tests/`.
