"""Pulse-modulated Drude slab with a time-varying collision rate: the
general two-frequency operator and an independent time-domain route.

Geometry and units (c = eps0 = mu0 = 1): vacuum outside a slab 0 < z < d
of a Drude medium with eps_inf = 1 and a STRICTLY POSITIVE collision rate.
Both the plasma frequency and the collision rate carry transient
(localized-in-time) Gaussian modulations with independent amplitudes:

    wp2(t)   = 1      + delta_w * exp(-(t - t_m)^2 / (2 tau_m^2)),
    gamma(t) = gamma0 + delta_g * exp(-(t - t_m)^2 / (2 tau_m^2)).

Material law (memory-state realization of the causal time-varying Drude
kernel, momentum form):

    Sdot + gamma(t) S = E,      J = Pdot = wp2(t) S,      D = eps_inf E + P.

Two-frequency constitutive operator on the half-offset grid w_k =
(k + 1/2) dw (periodized with period T_w = 2 pi / dw):

    (-i Omega + Gamma) S~ = E~,       J~ = W_p S~,       P~ = (-i Omega)^-1 J~,
    M  = eps_inf I + (-i Omega)^-1 W_p (Gamma - i Omega)^-1,
    K2 = Omega^2 M = eps_inf Omega^2 + i Omega W_p (Gamma - i Omega)^-1,

where W_p and Gamma are the T_w-periodized Toeplitz matrices of wp2(t) and
gamma(t) (stationary diagonal with delta normalization, transient mixing
weighted dw / (2 pi)). Because gamma(t) >= gamma_min > 0, Gamma is Hermitian
positive definite and (Gamma - i Omega) is strictly accretive, hence
invertible for every truncation N; no matrix square root or branch choice is
needed and no explicit matrix inverse is formed. Setting delta_g = 0 reduces
the operator to ``drude_slab_pulse.pulse_k2`` exactly (the constant-gamma
case). When both wp2(t) and gamma(t) vary, the Galerkin energy identity
carries an out-of-band cross-term that decays with w_max.

``direct_kernel_columns_ode`` evaluates kernel columns of
W_p (Gamma - i Omega)^-1 independently by direct time-domain integration
(no matrix algebra). Propagation, the multilayer-formula route, spectra,
fluxes and the low-frequency identity are reused VERBATIM from
``drude_slab_pulse``; the time-domain route adds gamma(t) to the material
state equation and to the exact semi-discrete dissipation rate.

Scope: Gaussian wp2(t) and gamma(t) with gamma(t) >= gamma_min > 0; slab
scattering only (NOT an infinite-medium bandgap claim); no gain claim.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import DOP853, solve_ivp
from scipy.linalg import expm, solve

from . import drude_slab_pulse as dsp

__all__ = [
    "EQ30_NOTE",
    "gamma_gaussian",
    "gamma_harmonics",
    "gamma_operator_matrix",
    "pulse_k2_general",
    "direct_kernel_columns_ode",
    "periodized_energy_general",
    "material_rates_general",
    "time_domain_pulse_slab_general",
]

EQ30_NOTE = (
    "Eq.(30) general time-varying gamma(t) + wp2(t) Gaussian-pulse Drude "
    "slab; strictly positive gamma(t); nonseparable kernel W_p (Gamma - i "
    "Omega)^-1; branch-free transfer; slab scattering only (NOT an infinite-"
    "medium bandgap claim); no gain claim"
)


def _check_gamma_params(g0, dg, tau_m):
    g0 = float(g0)
    dg = float(dg)
    tau_m = float(tau_m)
    if not (np.isfinite(g0) and np.isfinite(dg) and np.isfinite(tau_m)):
        raise ValueError("gamma parameters must be finite")
    if tau_m <= 0.0:
        raise ValueError("tau_m must be positive")
    g_min = g0 + min(0.0, dg)
    if g0 <= 0.0 or g_min <= 0.0:
        raise ValueError("gamma(t) must stay strictly positive everywhere")
    return g0, dg, tau_m


def gamma_gaussian(t, g0, dg, tau_m, t_m):
    """gamma(t) = g0 + dg * exp(-(t - t_m)^2 / (2 tau_m^2)), strictly > 0."""
    g0, dg, tau_m = _check_gamma_params(g0, dg, tau_m)
    x = np.asarray(t, dtype=float) - float(t_m)
    return g0 + dg * np.exp(-0.5 * (x / tau_m) ** 2)


def gamma_harmonics(n, dw, g0, dg, tau_m, t_m):
    """Fourier coefficients of the T_w-periodized gamma(t):
    gamma(t) = sum_n g_n e^{-i n dw t}."""
    g0, dg, tau_m = _check_gamma_params(g0, dg, tau_m)
    n = np.asarray(n)
    c = dg * (float(dw) / (2.0 * np.pi)) * dsp.gaussian_ft(n * float(dw),
                                                           tau_m, float(t_m))
    return np.where(n == 0, g0 + c, c)


def gamma_operator_matrix(w, dw, g0, dg, tau_m, t_m):
    """Return the strictly accretive memory-state matrix A = Gamma - i Omega
    on the half-offset grid ``w``."""
    w = np.asarray(w, dtype=float)
    if np.any(w == 0.0):
        raise ValueError("grid contains w = 0 (use the half-offset grid)")
    N = w.size
    idx = np.arange(N)
    Gam = gamma_harmonics(idx[:, None] - idx[None, :], dw, g0, dg, tau_m, t_m)
    A = Gam.astype(complex, copy=True)
    A[idx, idx] -= 1j * w
    return A


def pulse_k2_general(w, dw, dw_amp, dg_amp, tau_m, t_m, g0=0.1, eps_inf=1.0,
                     order="output", return_parts=False):
    """Propagation matrix K2 of E'' + K2 E = 0 for Eq.(30) on grid ``w``.

    order='output' (derived from Maxwell):
        K2 = eps_inf Omega^2 + i Omega W_p (Gamma - i Omega)^-1.
    order='input' (COUNTEREXAMPLE ONLY):
        K2 = eps_inf Omega^2 + [(-i Omega)^-1 W_p (Gamma - i Omega)^-1] Omega^2.
    """
    w = np.asarray(w, dtype=float)
    if np.any(w == 0.0):
        raise ValueError("grid contains w = 0 (use the half-offset grid)")
    g0, dg_amp, tau_m = _check_gamma_params(g0, dg_amp, tau_m)
    dw_amp = float(dw_amp)
    eps_inf = float(eps_inf)
    if not (np.isfinite(dw_amp) and np.isfinite(eps_inf) and eps_inf > 0.0):
        raise ValueError("dw_amp must be finite and eps_inf positive")
    N = w.size
    idx = np.arange(N)
    diff = idx[:, None] - idx[None, :]
    Wp = dsp.modulation_harmonics(diff, dw, dw_amp, tau_m, t_m)
    A = gamma_operator_matrix(w, dw, g0, dg_amp, tau_m, t_m)
    # Solve A^T F^T = Wp^T  =>  F = Wp A^-1  (no explicit inverse)
    F = solve(A.T, Wp.T).T
    if order == "output":
        K2 = 1j * w[:, None] * F
    elif order == "input":
        X = (1j / w[:, None]) * F
        K2 = X * (w[None, :] ** 2)
    else:
        raise ValueError("order must be 'output' or 'input'")
    K2[idx, idx] += eps_inf * (w ** 2)
    if return_parts:
        return K2, A, F
    return K2


def direct_kernel_columns_ode(w, dw, dw_amp, dg_amp, tau_m, t_m, col_indices,
                              g0=0.1, n_warmup_periods=3, n_samples=4096,
                              n_images=2, rtol=1e-13, atol=1e-15):
    """Independent time-domain ODE evaluation of Eq.(26)/(30) kernel columns
    f(w_i - w_j, w_j) / T_w = (1/T_w) int_0^{T_w} wp2_per(t) I(t, w_j)
    exp(i (w_i - w_j) t) dt, where dI/dt + (gamma_per(t) - i w_j) I = 1.

    Uses zero matrix algebra; validates W_p (Gamma - i Omega)^-1 independently.
    """
    w = np.asarray(w, dtype=float)
    g0, dg_amp, tau_m = _check_gamma_params(g0, dg_amp, tau_m)
    dw = float(dw)
    dw_amp = float(dw_amp)
    t_m = float(t_m)
    Tw = 2.0 * np.pi / dw
    M_t = int(n_samples)
    tt = np.arange(M_t, dtype=float) * (Tw / M_t)

    wp2_t = np.ones(M_t, dtype=float)
    for jim in range(-n_images, n_images + 1):
        wp2_t += dw_amp * np.exp(-0.5 * ((tt - t_m - jim * Tw) / tau_m) ** 2)

    img_shifts = tuple(range(-n_images, n_images + 1))

    def gam_per_scalar(t):
        u = t % Tw
        s = g0
        for jim in img_shifts:
            x = u - t_m - jim * Tw
            s += dg_amp * np.exp(-0.5 * (x / tau_m) ** 2)
        return s

    t_start = -float(n_warmup_periods) * Tw
    out = {}
    for j in col_indices:
        j = int(j)
        wj = float(w[j])

        def rhs(t, y, _wj=wj):
            return [1.0 - (gam_per_scalar(t) - 1j * _wj) * y[0]]

        sol = solve_ivp(rhs, (t_start, Tw), np.array([0.0 + 0.0j]),
                        method="DOP853", t_eval=tt, rtol=rtol, atol=atol)
        if not sol.success or sol.y.shape[1] != M_t:
            raise RuntimeError("K0 ODE failed for column %d" % j)
        f_vals = wp2_t * sol.y[0]
        # Uniform DFT matches (1/T_w) int_0^{T_w} to spectral accuracy for
        # smooth T_w-periodic f_vals since (w_i - w_j) = (i - j) dw.
        shifts = w - wj
        col = np.array([np.mean(f_vals * np.exp(1j * nu * tt))
                        for nu in shifts], dtype=complex)
        out[j] = col
    return out


def periodized_energy_general(w, dw, C, u0, a, r, t, d, dw_amp, dg_amp, tau_m,
                              t_m, g0=0.1, A_op=None, n_panels=40, order=10,
                              n_samples=None, n_images=3):
    """Method A periodized energy identity for Eq.(30) with time-varying
    wp2(t) and gamma(t). Uses S~ = (Gamma - i Omega)^-1 E~ at each z node."""
    w = np.asarray(w, dtype=float)
    g0, dg_amp, tau_m = _check_gamma_params(g0, dg_amp, tau_m)
    N = w.size
    Tw = 2.0 * np.pi / float(dw)
    M = 8 * N if n_samples is None else int(n_samples)
    if A_op is None:
        A_op = gamma_operator_matrix(w, dw, g0, dg_amp, tau_m, t_m)
    xi, wq = np.polynomial.legendre.leggauss(order)
    H = float(d) / int(n_panels)
    xq = 0.5 * H * (xi + 1.0)
    Ex = [expm(C * x) for x in xq]
    PH = expm(C * H)
    tt = np.arange(M, dtype=float) * (Tw / M)
    phase = np.exp(-1j * np.outer(w, tt))
    wp2 = np.ones(M, dtype=float)
    dwp2 = np.zeros(M, dtype=float)
    gam = np.full(M, g0, dtype=float)
    for jim in range(-n_images, n_images + 1):
        g, dg_dt = dsp.gaussian_modulation(tt - jim * Tw, dw_amp, tau_m, t_m)
        wp2 += g - 1.0
        dwp2 += dg_dt
        gam += dg_amp * np.exp(-0.5 * ((tt - jim * Tw - t_m) / tau_m) ** 2)
    Wm = 0.0
    Di = 0.0
    imag_max = 0.0
    up = np.asarray(u0, dtype=complex).copy()
    for _ in range(int(n_panels)):
        for q in range(order):
            uz = Ex[q] @ up
            S_hat = solve(A_op, uz[:N])
            St = S_hat @ phase
            imag_max = max(imag_max, float(np.max(np.abs(St.imag))))
            S2 = St.real ** 2
            Wm += 0.5 * H * wq[q] * float(np.mean(0.5 * dwp2 * S2))
            Di += 0.5 * H * wq[q] * float(np.mean(gam * wp2 * S2))
        up = PH @ up
    S_in = float(np.sum(np.abs(a) ** 2))
    S_out = float(np.sum(np.abs(r) ** 2) + np.sum(np.abs(t) ** 2))
    return {"S_in": S_in, "S_out": S_out, "W_mod": Wm, "Diss": Di,
            "closure": S_out - S_in - (Wm - Di), "imag_max": imag_max}


def material_rates_general(S, weights, h, t, dw_amp, dg_amp, tau_m, t_m,
                           g0=0.1):
    """Semi-discrete slab work and dissipation rates with time-varying
    wp2(t) and gamma(t): sum_j h c_j (wp2'/2) S_j^2 and
    sum_j h c_j gamma(t) wp2(t) S_j^2."""
    g0, dg_amp, tau_m = _check_gamma_params(g0, dg_amp, tau_m)
    S = np.asarray(S, dtype=float)
    t = np.asarray(t, dtype=float)
    cw = (float(h) * np.asarray(weights, dtype=float))[:, None]
    wp2, dwp2 = dsp.gaussian_modulation(t, dw_amp, tau_m, t_m)
    gam = gamma_gaussian(t, g0, dg_amp, tau_m, t_m)
    S2 = S ** 2
    work = np.sum(cw * (0.5 * dwp2)[None, :] * S2, axis=0)
    diss = np.sum(cw * (gam * wp2)[None, :] * S2, axis=0)
    return work, diss


def time_domain_pulse_slab_general(dw_amp, dg_amp, tau_m, t_m, w_c, tau_p, t_s,
                                   g0=0.1, d=1.0, h=0.008, z_min=-8.0,
                                   z_max=10.0, sigma_max=8.0,
                                   sponge_start=4.0, sponge_width=4.0,
                                   z_lp=-3.0, z_rp=4.0, t_end=310.0,
                                   dt_out=0.1, rtol=1e-10, atol=1e-12,
                                   ref_cache=None):
    """Method B for Eq.(30): identical trapezoidal-interface DOP853 scheme to
    ``drude_slab_pulse.time_domain_pulse_slab``, with time-varying gamma(t)
    in ``dS = E[mat] - gamma(t) * S``.

    If ``ref_cache`` is supplied, its grid/source/sponge signature is verified
    before copying the vacuum reference record (avoiding redundant identical
    vacuum runs while keeping every returned dict self-contained)."""
    g0, dg_amp, tau_m = _check_gamma_params(g0, dg_amp, tau_m)
    dw_amp = float(dw_amp)
    t_m = float(t_m)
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
    cw = dsp.trapezoid_weights(n_mat)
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
                x = t - t_m
                gg = np.exp(-0.5 * (x / tau_m) ** 2)
                wp2 = 1.0 + dw_amp * gg
                gam = g0 + dg_amp * gg
                dE[mat] -= cw * wp2 * S
                dS = E[mat] - gam * S
            else:
                dS = np.zeros(n_mat)
            return np.concatenate([dE, dB, dS])
        return rhs

    probe_nodes = {"lp": i_lp, "rp": i_rp, "am1": i_a - 1, "a": i_a,
                   "b": i_b, "bp1": i_b + 1}
    ref_sig = (float(w_c), float(tau_p), float(t_s), float(d), float(h),
               float(z_min), float(z_max), float(sigma_max),
               float(sponge_start), float(sponge_width), float(z_lp),
               float(z_rp), float(t_end), float(dt_out), float(rtol),
               float(atol))
    out = {"t": t_out, "h": float(h), "i_a": i_a, "i_b": i_b,
           "i_lp": i_lp, "i_rp": i_rp, "z_lp": float(z[i_lp]),
           "z_rp": float(z[i_rp]), "z_mat": z[mat].copy(), "weights": cw,
           "nz": nz, "ref_sig": ref_sig}

    tags = [("slab", True)]
    if ref_cache is not None and ref_cache.get("ref_sig") == ref_sig:
        out["ref"] = {k: (v.copy() if isinstance(v, np.ndarray) else v)
                      for k, v in ref_cache["ref"].items()}
    else:
        tags.insert(0, ("ref", False))

    for tag, with_slab in tags:
        solver = DOP853(make_rhs(with_slab), 0.0,
                        np.zeros(2 * nz + n_mat), t_bound, rtol=rtol,
                        atol=atol)
        rec = {}
        for key in probe_nodes:
            rec["E_" + key] = np.zeros(n_out)
            rec["B_" + key] = np.zeros(n_out)
        S_rec = np.zeros((n_mat, n_out)) if with_slab else None
        k = 1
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
