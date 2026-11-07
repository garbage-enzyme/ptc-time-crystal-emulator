"""Gates for the pulsed-modulation Drude slab (two-frequency operator and
the independent time-domain route).

Static regression (delta = 0 is the accepted static slab, diagonal and
exactly uncoupled), conjugacy of the signed-frequency operator, the
multilayer-formula route agreeing with the branch-free transfer, the
exact periodized energy identity, the zero-thickness limit, the
time-domain cross-check with its exact semi-discrete energy identity,
and the low-frequency residual-polarization identity."""

import functools

import numpy as np
import pytest

from ptc_emulator import drude_slab as dsl
from ptc_emulator import drude_slab_pulse as dsp

D, GAMMA = 1.0, 0.1
T_S = 40.0
T_C = T_S + 6.5


def _operator(dw, w_max, delta, tau_m=1.0, t_m=T_C, d=D, order="output"):
    w = dsp.half_offset_grid(dw, w_max)
    k2 = dsp.pulse_k2(w, dw, delta, tau_m, t_m, GAMMA, order=order)
    return w, k2, dsp.pulse_slab_operator(w, k2, d)


def test_half_offset_grid():
    w = dsp.half_offset_grid(0.05, 2.0)
    assert w.size == 80
    assert np.all(w != 0.0)
    assert np.array_equal(w[::-1], -w)
    with pytest.raises(ValueError):
        dsp.half_offset_grid(0.0, 1.0)


def test_fourier_transforms_match_quadrature():
    t = np.linspace(-200.0, 300.0, 400001)
    for nu in (0.0, 0.3, -1.7):
        g = np.exp(-0.5 * ((t - 3.0) / 1.3) ** 2)
        num = np.trapezoid(g * np.exp(1j * nu * t), t)
        assert abs(num - dsp.gaussian_ft(nu, 1.3, 3.0)) <= 1e-12
    for wv in (0.9, -1.1, 2.0):
        e = np.exp(-0.5 * ((t - T_C) / 5.0) ** 2) * np.cos(1.0 * (t - T_C))
        num = np.trapezoid(e * np.exp(1j * wv * t), t)
        ana = dsp.incident_gaussian_spectrum(np.array([wv]), 1.0, 5.0, T_C)
        assert abs(num - ana[0]) <= 1e-10


def test_modulation_harmonics_reproduce_periodized_pulse():
    dw = 0.05
    Tw = 2 * np.pi / dw
    n = np.arange(-400, 401)
    c = dsp.modulation_harmonics(n, dw, 0.4, 1.0, T_C)
    for t in (T_C, T_C + 0.7, T_C - 2.3, T_C + Tw / 2):
        series = float(np.real(np.sum(c * np.exp(-1j * n * dw * t))))
        images = 1.0 + sum(0.4 * np.exp(-0.5 * (t - T_C - j * Tw) ** 2)
                           for j in range(-2, 3))
        assert abs(series - images) <= 1e-12


def test_static_regression_exact():
    w, _, op = _operator(0.05, 4.0, 0.0)
    r_st, t_st = dsl.slab_admittance(w, D, 1.0, GAMMA)
    assert np.max(np.abs(np.diag(op["r"]) - r_st)) <= 1e-12
    assert np.max(np.abs(np.diag(op["t"]) - t_st)) <= 1e-12
    off = op["r"] - np.diag(np.diag(op["r"]))
    assert np.max(np.abs(off)) == 0.0


def test_signed_frequency_conjugacy():
    _, _, op = _operator(0.05, 4.0, 0.4)
    R, T = op["r"], op["t"]
    assert np.max(np.abs(R[::-1, ::-1] - np.conj(R))) <= 1e-12
    assert np.max(np.abs(T[::-1, ::-1] - np.conj(T))) <= 1e-12
    assert op["cond"] <= 1e8


def test_multilayer_formula_matches_branch_free_transfer():
    w, k2, op = _operator(0.05, 4.0, 0.4)
    ad = dsp.pulse_slab_operator_appendix_d(w, k2, D)
    assert np.max(np.abs(ad["R"] - op["r"])) <= 1e-10
    assert np.max(np.abs(ad["T"] - op["t"])) <= 1e-10
    assert ad["cond_V"] <= 1e6


def test_periodized_energy_identity_exact():
    dw = 0.05
    w = dsp.half_offset_grid(dw, 4.0)
    k2 = dsp.pulse_k2(w, dw, 0.4, 1.0, T_C, GAMMA)
    a = dsp.incident_gaussian_spectrum(w, 1.0, 5.0, T_C) / (2 * np.pi / dw)
    op = dsp.pulse_slab_operator(w, k2, D, a)
    en = dsp.periodized_energy(w, dw, op["C"], op["u0"], a, op["r"],
                               op["t"], D, 0.4, 1.0, T_C, GAMMA,
                               n_panels=20)
    assert abs(en["closure"]) <= 1e-12 * en["S_in"]
    assert en["Diss"] > 0.0
    assert en["imag_max"] <= 1e-12


def test_zero_thickness_limit():
    w, _, op = _operator(0.05, 4.0, 0.4, d=1e-10)
    assert np.max(np.abs(op["r"])) <= 1e-8
    assert np.max(np.abs(op["t"] - np.eye(w.size))) <= 1e-8


def test_input_side_ordering_is_a_different_operator():
    _, _, out = _operator(0.05, 4.0, 0.4)
    _, _, inp = _operator(0.05, 4.0, 0.4, order="input")
    assert np.max(np.abs(inp["r"] - out["r"])) > 1e-2


def test_guards():
    with pytest.raises(ValueError):
        dsp.pulse_k2(np.array([-0.5, 0.0, 0.5]), 0.5, 0.4, 1.0, 0.0, GAMMA)
    with pytest.raises(ValueError):          # z = d not a grid node
        dsp.time_domain_pulse_slab(0.4, 1.0, T_C, 1.0, 5.0, T_S, h=0.016,
                                   t_end=1.0)
    with pytest.raises(ValueError):          # probe inside the sponge
        dsp.time_domain_pulse_slab(0.4, 1.0, T_C, 1.0, 5.0, T_S, h=0.02,
                                   z_rp=5.0, t_end=1.0)
    with pytest.raises(ValueError):
        dsp.numerical_wavenumber(np.array([60.0]), 0.02)


@functools.lru_cache(maxsize=1)
def _td():
    return dsp.time_domain_pulse_slab(0.4, 1.0, T_C, 1.0, 5.0, T_S,
                                      h=0.02, t_end=250.0)


def test_time_domain_matches_operator():
    td = _td()
    t = td["t"]
    dw = 0.025
    w = dsp.half_offset_grid(dw, 6.0)
    kn = dsp.numerical_wavenumber(w, td["h"])
    inc = dsp.spectrum_from_samples(t, td["ref"]["E_rp"], w) \
        * np.exp(-1j * kn * td["z_rp"])
    ref = dsp.spectrum_from_samples(
        t, td["slab"]["E_lp"] - td["ref"]["E_lp"], w) \
        * np.exp(1j * kn * td["z_lp"])
    tra = dsp.spectrum_from_samples(t, td["slab"]["E_rp"], w) \
        * np.exp(-1j * kn * (td["z_rp"] - D))
    k2 = dsp.pulse_k2(w, dw, 0.4, 1.0, T_C, GAMMA)
    op = dsp.pulse_slab_operator(w, k2, D, inc)
    scale = np.max(np.abs(inc))
    assert np.max(np.abs(op["r"] - ref)) <= 5e-3 * scale
    assert np.max(np.abs(op["t"] - tra)) <= 5e-3 * scale


def test_time_domain_exact_energy_identity():
    td = _td()
    t, s = td["t"], td["slab"]
    h = td["h"]
    fa = dsp.half_node_flux(s["E_am1"], s["B_am1"], s["E_a"], s["B_a"])
    fb = dsp.half_node_flux(s["E_b"], s["B_b"], s["E_bp1"], s["B_bp1"])
    work, diss = dsp.material_rates(s["S"], td["weights"], h, t, 0.4, 1.0,
                                    T_C, GAMMA)
    wp2_end, _ = dsp.gaussian_modulation(t[-1], 0.4, 1.0, T_C)
    u_end = dsp.control_volume_energy(s["E_cv_final"], s["B_cv_final"],
                                      s["S_final"], td["weights"], h,
                                      wp2_end)
    closure = (np.trapezoid(fb - fa, t)
               - (np.trapezoid(work, t) - np.trapezoid(diss, t)) + u_end)
    r = td["ref"]
    f_in = np.trapezoid(dsp.half_node_flux(r["E_am1"], r["B_am1"],
                                           r["E_a"], r["B_a"]), t)
    assert f_in > 0.0
    assert abs(closure) <= 1e-7 * f_in


def test_reflected_area_is_minus_half_residual_polarization():
    td = _td()
    t = td["t"]
    area = np.trapezoid(td["slab"]["E_lp"] - td["ref"]["E_lp"], t)
    dP = dsp.residual_sheet_polarization(td["slab"]["S"], td["weights"],
                                         td["h"], t, 0.4, 1.0, T_C)
    scale = np.max(np.abs(td["ref"]["E_rp"]))
    assert abs(area) > 1e-3 * scale          # a genuine DC feature
    # exact in the continuum; at this coarse test step (h = 0.02) the
    # discrete residual is ~5e-6 of the incident peak (O(h^2))
    assert abs(area + 0.5 * dP) <= 5e-5 * scale
