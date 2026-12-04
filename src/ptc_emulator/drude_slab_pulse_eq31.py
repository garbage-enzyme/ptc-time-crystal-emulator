"""Pulse-modulated Drude slab, first-order (adiabatic) approximation with a
constant collision rate: the two-frequency operator of the leading adiabatic
term, kept as a comparison control against the general operator.

Geometry and units (c = eps0 = mu0 = 1): vacuum outside a slab 0 < z < d
of a Drude medium with eps_inf = 1 and a CONSTANT collision rate gamma. The
plasma frequency carries a transient Gaussian modulation:

    wp2(t) = 1 + delta * exp(-(t - t_m)^2 / (2 tau_m^2)).

Material law of the first-order model (constant gamma):

    Sdot + gamma S = E,   Xdot = S,   P1 = wp2(t) X,

so J1 = dP1/dt = wp2' X + wp2 S. The general law of ``drude_slab_pulse``
and ``drude_slab_pulse_eq30`` has Pdot = wp2 S.

Two-frequency constitutive operator on the half-offset grid w_k =
(k + 1/2) dw (output index i, input index j):

    K2[i, j] = eps_inf w_i^2 delta_ij - w_i^2 c_{i-j} / (w_j (w_j + i gamma)),

with c_n the periodized mixing coefficients of wp2(t) taken from
``drude_slab_pulse.modulation_harmonics``; in matrix form
K2 = Omega^2 (eps_inf I - W_p D) with D = diag(1 / (w_j (w_j + i gamma))).
With delta = 0 the operator equals ``drude_slab_pulse.pulse_k2`` exactly.
Off the diagonal, and with delta_g = 0 in ``drude_slab_pulse_eq30``,

    K2[i, j] = (w_i / w_j) K2_eq30[i, j],

and the two operators are equal on the diagonal.

The pole 1/[w'(w' + i gamma)] sits on the INPUT frequency. The half-offset
grid excludes w' = 0 with half-width dw / 2, and the operator is singular as
that half-width tends to zero: no dw -> 0 extrapolation is meaningful, and
the boundary system grows ill-conditioned as dw is refined.

Scope: a comparison control, NOT a physical model. The first-order
polarization carries an unphysical power term wp2'(t) X E, so no energy
identity applies to it; it has no low-frequency baseline; and it has no
counterpart for a time-varying collision rate. Propagation, scattering and
spectra are reused verbatim from ``drude_slab_pulse``.

Source: Ganfornina-Andrades et al., Phys. Rev. A 114, 043516 (2026),
Eq. (19), Eqs. (31), (33), (34).
"""

from __future__ import annotations

import numpy as np

from . import drude_slab_pulse as dsp

__all__ = [
    "EQ31_NOTE",
    "pulse_k2_first_order",
]

EQ31_NOTE = (
    "Eq.(31) first-order adiabatic Drude slab, CONSTANT gamma only; "
    "P1 = wp2(t) X with Xdot = S; input-frequency pole 1/[w'(w' + i gamma)] "
    "excluded by the half-offset grid; comparison control against Eq.(30), "
    "not a physical model (no energy identity); no dw -> 0 extrapolation"
)


def _check(delta, tau_m, t_m, gamma):
    delta, tau_m, t_m, gamma = (float(delta), float(tau_m), float(t_m),
                                float(gamma))
    if not (np.isfinite(delta) and np.isfinite(t_m)):
        raise ValueError("modulation parameters must be finite")
    if tau_m <= 0.0 or not np.isfinite(tau_m):
        raise ValueError("tau_m must be positive")
    if gamma <= 0.0 or not np.isfinite(gamma):
        raise ValueError("gamma must be positive")
    return delta, tau_m, t_m, gamma


def pulse_k2_first_order(w, dw, delta, tau_m, t_m, gamma, eps_inf=1.0,
                         return_parts=False):
    """Propagation matrix K2 of E'' + K2 E = 0 for Eq.(31) on grid ``w``:

        K2 = Omega^2 M,   M = eps_inf I - W_p D,
        D = diag(1 / (w_j (w_j + i gamma))),   (W_p)[i, j] = c_{i-j}.
    """
    w = np.asarray(w, dtype=float)
    if np.any(w == 0.0):
        raise ValueError("grid contains w = 0 (use the half-offset grid)")
    delta, tau_m, t_m, gamma = _check(delta, tau_m, t_m, gamma)
    eps_inf = float(eps_inf)
    if not (np.isfinite(eps_inf) and eps_inf > 0.0):
        raise ValueError("eps_inf must be positive")
    n = w.size
    idx = np.arange(n)
    c = dsp.modulation_harmonics(idx[:, None] - idx[None, :], dw, delta,
                                 tau_m, t_m)
    d = 1.0 / (w * (w + 1j * gamma))
    m = -c * d[None, :]
    m[idx, idx] += eps_inf
    k2 = (w[:, None] ** 2) * m
    if return_parts:
        return k2, c, d
    return k2
