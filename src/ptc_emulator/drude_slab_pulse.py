"""Pulsed-modulation Drude slab: two-frequency scattering operator and an
independent time-domain route.

Geometry and units (c = eps0 = mu0 = 1): vacuum outside a slab 0 < z < d
of a Drude medium with eps_inf = 1, CONSTANT collision rate gamma and a
transient (localized-in-time) plasma modulation

    wp2(t) = 1 + delta * exp(-(t - t_m)^2 / (2 tau_m^2)),

normalized to the background plasma frequency. The memory-state
material law (Sdot = E - gamma S, J = wp2(t) S) is exact for this model.
Fields use exp(-i w t); spectra use f~(w) = int f(t) e^{+i w t} dt.

Two-frequency constitutive operator
-----------------------------------
With S~(w') = E~(w')/(gamma - i w') and J = wp2 S,

    D~(w) = int dw'/(2 pi) eps(w, w') E~(w'),
    eps(w, w') = 2 pi eps_D(w') delta(w - w')
                 + dW~(w - w') / ((-i w)(gamma - i w')),

where eps_D(w) = 1 - 1/(w (w + i gamma)) is the stationary Drude
permittivity and dW~ is the Fourier transform of the transient part of
wp2. The stationary background is a DIAGONAL (delta) term; the transient
mixes frequencies. The 1/w factor of the transient term is an OUTPUT
pole of eps, but Maxwell multiplies D~(w) by w^2, so the propagation
operator below is regular at w -> 0 (and at w' -> 0 because gamma > 0).

Discretization (HALF-OFFSET grid w_k = (k + 1/2) dw, k = -K..K-1, which
excludes w = 0 where the vacuum relation B = E'/(i w) is singular):

    M_ij = eps_D(w_i) delta_ij
           + (dw / 2 pi) dW~((i - j) dw) / ((-i w_i)(gamma - i w_j)).

The stationary part is placed on the diagonal exactly (delta
normalization) and the transient part carries the quadrature weight
dw / (2 pi). This is identical to the harmonic balance of the
modulation periodized with period T_w = 2 pi / dw (fields
anti-periodic), so the finite-window error is the response tail beyond
one period.

Method A (branch-free). Maxwell gives E'' + K2 E = 0 with
K2 = Omega^2 M, where Omega = diag(w_i) acts on the OUTPUT (row) index
(derived from dB/dz = i Omega D and dE/dz = i Omega B). The slab transfer
is expm([[0, I], [-K2, 0]] d), which uses no matrix square root and
therefore needs no branch choice. Vacuum channels use the signed
wavenumber k = w; E and E' are continuous at both faces, which gives one
boundary linear solve.

Method A' (multilayer-formula structure). K = sqrt(K2) by
eigendecomposition with the Im >= 0 branch, admittance Y = Omega^{-1} K
(B = Y E for an internal forward wave), A+- = I +- Y,
Lam = e^{iKd} A- A+^{-1} e^{iKd},
R = (A- - A+ Lam)(A+ - A- Lam)^{-1} and
T = 4 A+^{-1} Y e^{iKd} (A+ - A- Lam)^{-1}. The finite-slab result does
not depend on the branch. :func:`pulse_k2` also offers the INPUT-side
ordering eps Omega^2, but only as a counterexample: it is not derived
from Maxwell and fails the independent checks.

Method B (time domain). Method of lines (DOP853) for (E, B, S) with
centered differences, distortionless sponges and a body-force source.
The slab is represented TRAPEZOIDALLY: material nodes z_j in [0, d] with
weight 1/2 at z = 0 and z = d, which requires both faces to be grid
nodes (checked). A reference run without the slab isolates the
scattered fields; spectra are de-embedded with the discrete vacuum
wavenumber arcsin(w h)/h.

Energy. Method A satisfies the periodized identity
<S_out> - <S_in> = <int (0.5 wp2' S^2 - gamma wp2 S^2) dz>
exactly for the truncated harmonic system. Method B satisfies an EXACT
semi-discrete identity on the node control volume [a, b] (the slab
faces), with half-node fluxes F_{j+1/2} = (E_j B_{j+1} + B_j E_{j+1})/2.

Low-frequency channel. Method B gives the exact w = 0 reflected value
int E_ref dt. In the continuum it equals -dP_sheet/2, where dP_sheet is
the residual (post-modulation) polarization per unit area: the reflected
field area is set by the accumulated carrier displacement.

Scope: constant gamma; Gaussian plasma pulse; slab scattering only (not
an infinite-medium bandgap statement); no gain claim.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import DOP853
from scipy.linalg import eig, expm, solve

__all__ = [
    "PULSE_NOTE",
    "half_offset_grid",
    "gaussian_ft",
    "incident_gaussian_spectrum",
    "gaussian_modulation",
    "modulation_harmonics",
    "pulse_k2",
    "pulse_slab_operator",
    "pulse_slab_operator_appendix_d",
    "periodized_energy",
    "numerical_wavenumber",
    "spectrum_from_samples",
    "half_node_flux",
    "trapezoid_weights",
    "material_rates",
    "residual_sheet_polarization",
    "control_volume_energy",
    "time_domain_pulse_slab",
]

PULSE_NOTE = (
    "pulsed-modulation Drude slab; constant gamma; half-offset frequency "
    "grid with delta-diagonal normalization; branch-free transfer; slab "
    "scattering only (NOT an infinite-medium bandgap claim); no gain "
    "claim")


def half_offset_grid(dw, w_max):
    """Symmetric grid w_k = (k + 1/2) dw, k = -K..K-1, K = round(w_max/dw).
    The grid never contains w = 0, and w[::-1] = -w (conjugate pairs)."""
    dw = float(dw)
    w_max = float(w_max)
    if not (np.isfinite(dw) and dw > 0.0 and np.isfinite(w_max)):
        raise ValueError("dw must be positive and w_max finite")
    K = int(round(w_max / dw))
    if K < 1:
        raise ValueError("w_max must be at least dw")
    return (np.arange(-K, K) + 0.5) * dw


def gaussian_ft(nu, tau, t0):
    """int exp(-(t - t0)^2 / (2 tau^2)) e^{i nu t} dt."""
    nu = np.asarray(nu, dtype=float)
    return (tau * np.sqrt(2.0 * np.pi) * np.exp(-0.5 * (nu * tau) ** 2)
            * np.exp(1j * nu * t0))


def incident_gaussian_spectrum(w, w_c, tau_p, t_c):
    """Spectrum of exp(-(t - t_c)^2/(2 tau_p^2)) cos(w_c (t - t_c))."""
    w = np.asarray(w, dtype=float)
    env = lambda nu: tau_p * np.sqrt(2.0 * np.pi) * np.exp(  # noqa: E731
        -0.5 * (nu * tau_p) ** 2)
    return 0.5 * (env(w - w_c) + env(w + w_c)) * np.exp(1j * w * t_c)


def gaussian_modulation(t, delta, tau_m, t_m):
    """wp2(t) = 1 + delta g(t - t_m) and its derivative wp2'(t)."""
    x = np.asarray(t, dtype=float) - t_m
    g = np.exp(-0.5 * (x / tau_m) ** 2)
    return 1.0 + delta * g, delta * g * (-x / tau_m ** 2)


def modulation_harmonics(n, dw, delta, tau_m, t_m):
    """Fourier coefficients c_n of the T_w-periodized wp2(t), with
    wp2(t) = sum_n c_n e^{-i n dw t}: c_n = [n == 0]
    + delta (dw / 2 pi) g~(n dw) e^{i n dw t_m}. The periodization tail
    of the Gaussian is neglected; it is below 1e-300 for the declared
    grids."""
    n = np.asarray(n)
    c = delta * (dw / (2.0 * np.pi)) * gaussian_ft(n * dw, tau_m, t_m)
    return np.where(n == 0, 1.0 + c, c)


def pulse_k2(w, dw, delta, tau_m, t_m, gamma, order="output"):
    """Propagation matrix K2 of E'' + K2 E = 0 on the grid ``w``.

    order='output' (derived from Maxwell): K2 = Omega^2 M, i.e.
    K2_ij = w_i^2 delta_ij + i w_i c_{i-j} / (gamma - i w_j).
    order='input' (COUNTEREXAMPLE ONLY): Omega^2 applied on the input
    (column) index of the transient part, K2 = diag(w^2) + X Omega^2,
    with X the transient-plus-stationary susceptibility block."""
    w = np.asarray(w, dtype=float)
    if np.any(w == 0.0):
        raise ValueError("grid contains w = 0 (use the half-offset grid)")
    N = w.size
    idx = np.arange(N)
    c = modulation_harmonics(idx[:, None] - idx[None, :], dw, delta,
                             tau_m, t_m)
    if order == "output":
        K2 = 1j * w[:, None] * c / (gamma - 1j * w[None, :])
    elif order == "input":
        X = (1j / w[:, None]) * c / (gamma - 1j * w[None, :])
        K2 = X * (w[None, :] ** 2)
    else:
        raise ValueError("order must be 'output' or 'input'")
    K2[idx, idx] += w ** 2
    return K2


def _transfer_matrix(k2, d):
    N = k2.shape[0]
    C = np.zeros((2 * N, 2 * N), dtype=complex)
    C[:N, N:] = np.eye(N)
    C[N:, :N] = -k2
    return C, expm(C * d)


def pulse_slab_operator(w, k2, d, incident=None):
    """Method A. Returns a dict with the reflected r (at z = 0) and
    transmitted t (at z = d) responses to ``incident`` (vector, or a
    matrix of column vectors; None gives the full N x N operators R, T),
    the boundary-system condition number, the initial state u0 = (E(0),
    E'(0)) and the first-order generator C (for :func:`periodized_energy`).
    """
    w = np.asarray(w, dtype=float)
    N = w.size
    a = (np.eye(N, dtype=complex) if incident is None
         else np.asarray(incident, dtype=complex))
    C, P = _transfer_matrix(np.asarray(k2, dtype=complex), d)
    dinv = 1.0 / (1j * w)
    R1, R2 = P[:N, :], P[N:, :]
    L = R2 - (1j * w)[:, None] * R1       # rows: E'(d) - i w E(d) = 0
    A_sys = L[:, N:] - L[:, :N] * dinv[None, :]
    b_sys = -2.0 * (L[:, :N] @ a)
    v = solve(A_sys, b_sys)               # v = E'(0)
    if v.ndim == 1:
        E0 = 2.0 * a - dinv * v
    else:
        E0 = 2.0 * a - dinv[:, None] * v
    r = E0 - a
    u0 = np.concatenate([E0, v], axis=0)
    t = (P @ u0)[:N]
    return {"r": r, "t": t, "cond": float(np.linalg.cond(A_sys)),
            "u0": u0, "C": C}


def pulse_slab_operator_appendix_d(w, k2, d):
    """Method A' (multilayer-formula structure, derived ordering).
    Returns R, T (N x N) and the eigenvector condition number."""
    w = np.asarray(w, dtype=float)
    N = w.size
    lam, V = eig(np.asarray(k2, dtype=complex))
    s = np.sqrt(lam)
    s = np.where(s.imag < 0.0, -s, s)       # Im >= 0 branch
    Kmat = solve(V.T, (V * s[None, :]).T).T          # V diag(s) V^-1
    Ed = solve(V.T, (V * np.exp(1j * s * d)[None, :]).T).T
    Y = Kmat / w[:, None]                    # Omega^{-1} K
    I = np.eye(N)
    Ap, Am = I + Y, I - Y
    Lam = Ed @ solve(Ap, Am) @ Ed
    M1 = Ap - Am @ Lam
    M2 = Am - Ap @ Lam
    R = solve(M1.T, M2.T).T                  # M2 M1^{-1}
    T = 4.0 * solve(Ap, Y @ Ed @ solve(M1, np.eye(N)))
    return {"R": R, "T": T, "cond_V": float(np.linalg.cond(V))}


def periodized_energy(w, dw, C, u0, a, r, t, d, delta, tau_m, t_m, gamma,
                      n_panels=40, order=10, n_samples=None, n_images=3):
    """Method A periodized energy identity for the response (r, t) to the
    two-sided incident coefficients ``a`` (real fields: conjugate-
    symmetric spectra). Returns S_in, S_out (period-averaged powers),
    W_mod, Diss (period-averaged slab work and dissipation rates) and
    closure = S_out - S_in - (W_mod - Diss). The z integral is composite
    Gauss-Legendre on the exact expm propagation; the time average uses
    uniform samples (exact for the band-limited periodic integrand);
    wp2(t) is the periodized Gaussian image sum, independent of the
    mixing coefficients."""
    w = np.asarray(w, dtype=float)
    N = w.size
    Tw = 2.0 * np.pi / dw
    M = 8 * N if n_samples is None else int(n_samples)
    xi, wq = np.polynomial.legendre.leggauss(order)
    H = d / n_panels
    xq = 0.5 * H * (xi + 1.0)
    Ex = [expm(C * x) for x in xq]
    PH = expm(C * H)
    tt = np.arange(M) * (Tw / M)
    phase = np.exp(-1j * np.outer(w, tt))
    wp2 = np.ones(M)
    dwp2 = np.zeros(M)
    for j in range(-n_images, n_images + 1):
        g, dg = gaussian_modulation(tt - j * Tw, delta, tau_m, t_m)
        wp2 += g - 1.0
        dwp2 += dg
    Wm = 0.0
    Di = 0.0
    imag_max = 0.0
    up = np.asarray(u0, dtype=complex).copy()
    for _ in range(n_panels):
        for q in range(order):
            uz = Ex[q] @ up
            St = (uz[:N] / (gamma - 1j * w)) @ phase
            imag_max = max(imag_max, float(np.max(np.abs(St.imag))))
            S2 = St.real ** 2
            Wm += 0.5 * H * wq[q] * float(np.mean(0.5 * dwp2 * S2))
            Di += 0.5 * H * wq[q] * float(np.mean(gamma * wp2 * S2))
        up = PH @ up
    S_in = float(np.sum(np.abs(a) ** 2))
    S_out = float(np.sum(np.abs(r) ** 2) + np.sum(np.abs(t) ** 2))
    return {"S_in": S_in, "S_out": S_out, "W_mod": Wm, "Diss": Di,
            "closure": S_out - S_in - (Wm - Di), "imag_max": imag_max}


def numerical_wavenumber(w, h):
    """Vacuum wavenumber of the centered stencil, arcsin(w h)/h."""
    w = np.asarray(w, dtype=float)
    if np.any(np.abs(w * h) > 1.0):
        raise ValueError("frequency outside the stencil band |w h| <= 1")
    return np.arcsin(w * h) / h


def spectrum_from_samples(t, f, w):
    """Trapezoid Fourier transform int f(t) e^{i w t} dt at frequencies
    ``w`` (uniform or not; the signal must have decayed at both ends)."""
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    return np.array([np.trapezoid(f * np.exp(1j * wi * t), t)
                     for wi in np.asarray(w, dtype=float)])


def half_node_flux(E_j, B_j, E_j1, B_j1):
    """Discrete Poynting flux of the centered scheme between nodes j and
    j + 1: (E_j B_{j+1} + B_j E_{j+1}) / 2."""
    return 0.5 * (np.asarray(E_j) * np.asarray(B_j1)
                  + np.asarray(B_j) * np.asarray(E_j1))


def trapezoid_weights(n):
    """Material weights of the trapezoidal slab: 1/2 at both faces."""
    if n < 2:
        raise ValueError("need at least two material nodes")
    c = np.ones(int(n))
    c[0] = c[-1] = 0.5
    return c


def material_rates(S, weights, h, t, delta, tau_m, t_m, gamma):
    """Slab work and dissipation rates of the semi-discrete scheme:
    sum_j h c_j (wp2'/2) S_j^2 and sum_j h c_j gamma wp2 S_j^2, with
    S[j, k] = S_j(t_k)."""
    S = np.asarray(S, dtype=float)
    cw = (h * np.asarray(weights, dtype=float))[:, None]
    wp2, dwp2 = gaussian_modulation(t, delta, tau_m, t_m)
    S2 = S ** 2
    work = np.sum(cw * (0.5 * dwp2)[None, :] * S2, axis=0)
    diss = np.sum(cw * (gamma * wp2)[None, :] * S2, axis=0)
    return work, diss


def residual_sheet_polarization(S, weights, h, t, delta, tau_m, t_m):
    """dP_sheet = sum_j h c_j int wp2(t) S_j(t) dt (net polarization
    change per unit area, i.e. the time integral of the sheet current)."""
    S = np.asarray(S, dtype=float)
    wp2, _ = gaussian_modulation(t, delta, tau_m, t_m)
    per_node = np.trapezoid(wp2[None, :] * S, np.asarray(t, dtype=float),
                            axis=1)
    return float(np.sum(h * np.asarray(weights, dtype=float) * per_node))


def control_volume_energy(E_cv, B_cv, S, weights, h, wp2_value):
    """Semi-discrete energy on the node control volume [a, b]: field
    energy with uniform weights h and material energy with weights
    h c_j (matched to the exact identity)."""
    E_cv = np.asarray(E_cv, dtype=float)
    B_cv = np.asarray(B_cv, dtype=float)
    S = np.asarray(S, dtype=float)
    return float(h * np.sum(0.5 * E_cv ** 2 + 0.5 * B_cv ** 2)
                 + h * np.sum(np.asarray(weights) * 0.5 * wp2_value * S ** 2))


def time_domain_pulse_slab(delta, tau_m, t_m, w_c, tau_p, t_s, gamma=0.1,
                           d=1.0, h=0.008, z_min=-8.0, z_max=10.0,
                           sigma_max=8.0, sponge_start=4.0,
                           sponge_width=4.0, z_lp=-3.0, z_rp=4.0,
                           t_end=310.0, dt_out=0.1, rtol=1e-10,
                           atol=1e-12):
    """Method B. Reference run (no slab) and slab run with identical
    source and numerics; records, at uniform output times, E and B at
    the probes, at the control-volume face nodes (a-1, a, b, b+1; a and
    b are the slab faces), the material state S on every material node,
    and the final control-volume state. Returns a dict of numpy arrays
    and grid metadata."""
    nz = int(round((z_max - z_min) / h)) + 1
    z = z_min + h * np.arange(nz)
    if abs(z[-1] - z_max) > 1e-9 * max(1.0, abs(z_max)):
        raise ValueError("(z_max - z_min)/h must be an integer")
    i_a = int(round((0.0 - z_min) / h))
    i_b = int(round((d - z_min) / h))
    if abs(z_min + i_a * h) > 1e-9 or abs(z_min + i_b * h - d) > 1e-9:
        raise ValueError("ALIGNMENT: z = 0 and z = d must be grid nodes")
    if i_a < 2 or i_b > nz - 3 or i_b - i_a < 2:
        raise ValueError("slab too close to the domain edge or too thin")
    mat = np.arange(i_a, i_b + 1)
    n_mat = mat.size
    cw = trapezoid_weights(n_mat)
    i_lp = int(round((z_lp - z_min) / h))
    i_rp = int(round((z_rp - z_min) / h))
    dist = np.abs(z - 0.5 * d)
    sponge = sigma_max * np.clip((dist - sponge_start) / sponge_width,
                                 0.0, 1.0) ** 2
    if sponge[i_lp] != 0.0 or sponge[i_rp] != 0.0:
        raise ValueError("a probe lies inside a sponge")
    g_src = np.exp(-0.5 * (z - (z_min + 1.5)) ** 2)
    n_out = int(round(t_end / dt_out)) + 1
    t_out = dt_out * np.arange(n_out)
    t_bound = float(t_out[-1])

    def s_of_t(t):
        x = t - t_s
        return np.exp(-0.5 * (x / tau_p) ** 2) * np.cos(w_c * x)

    def make_rhs(with_slab):
        def rhs(t, y):
            E = y[:nz]
            B = y[nz:2 * nz]
            dE = -(np.roll(B, -1) - np.roll(B, 1)) / (2.0 * h)
            dB = -(np.roll(E, -1) - np.roll(E, 1)) / (2.0 * h)
            dE[0] = dE[-1] = dB[0] = dB[-1] = 0.0
            dE -= sponge * E
            dB -= sponge * B
            dE += s_of_t(t) * g_src
            if with_slab:
                S = y[2 * nz:]
                wp2, _ = gaussian_modulation(t, delta, tau_m, t_m)
                dE[mat] -= cw * wp2 * S
                dS = E[mat] - gamma * S
            else:
                dS = np.zeros(n_mat)
            return np.concatenate([dE, dB, dS])
        return rhs

    probe_nodes = {"lp": i_lp, "rp": i_rp, "am1": i_a - 1, "a": i_a,
                   "b": i_b, "bp1": i_b + 1}
    out = {"t": t_out, "h": float(h), "i_a": i_a, "i_b": i_b,
           "i_lp": i_lp, "i_rp": i_rp, "z_lp": float(z[i_lp]),
           "z_rp": float(z[i_rp]), "z_mat": z[mat].copy(), "weights": cw,
           "nz": nz}
    for tag, with_slab in (("ref", False), ("slab", True)):
        solver = DOP853(make_rhs(with_slab), 0.0,
                        np.zeros(2 * nz + n_mat), t_bound, rtol=rtol,
                        atol=atol)
        rec = {}
        for key in probe_nodes:
            rec["E_" + key] = np.zeros(n_out)
            rec["B_" + key] = np.zeros(n_out)
        S_rec = np.zeros((n_mat, n_out)) if with_slab else None
        k = 1                      # t = 0: zero initial state (recorded)
        steps = 0
        y_last = None
        while solver.status == "running":
            solver.step()
            steps += 1
            if solver.status == "failed":
                raise RuntimeError("time-domain %s run failed" % tag)
            dense = solver.dense_output()
            while k < n_out and t_out[k] <= solver.t:
                y = dense(t_out[k])
                for key, node in probe_nodes.items():
                    rec["E_" + key][k] = y[node]
                    rec["B_" + key][k] = y[nz + node]
                if with_slab:
                    S_rec[:, k] = y[2 * nz:]
                y_last = y
                k += 1
        if k != n_out:
            raise RuntimeError("output sampling incomplete (%d of %d)"
                               % (k, n_out))
        rec["steps"] = steps
        if with_slab:
            rec["S"] = S_rec
            rec["E_cv_final"] = y_last[i_a:i_b + 1].copy()
            rec["B_cv_final"] = y_last[nz + i_a:nz + i_b + 1].copy()
            rec["S_final"] = y_last[2 * nz:].copy()
        out[tag] = rec
    return out
