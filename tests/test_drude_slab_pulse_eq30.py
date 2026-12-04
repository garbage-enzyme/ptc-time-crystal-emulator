"""Gates for the pulse-modulated Drude slab with a time-varying collision
rate (general two-frequency operator and the independent time-domain
route): parameter guards, the periodized gamma(t) harmonics, the exact
constant-gamma regression, conjugacy, the multilayer route, the
zero-thickness limit, pure-loss passivity, the kernel columns evaluated by
direct ODE integration, the input-side ordering counterexample, and the
time-domain cross-check with its energy identity and low-frequency
sign reversal."""

import unittest

import numpy as np

from ptc_emulator import drude_slab_pulse as dsp
from ptc_emulator import drude_slab_pulse_eq30 as eq30

D, G0 = 1.0, 0.1
T_S, T_C = 40.0, 46.5


class TestEq30GeneralPulseSlab(unittest.TestCase):
    def test_01_guards(self):
        with self.assertRaises(ValueError):
            eq30.gamma_gaussian(0.0, 0.0, 0.1, 1.0, 0.0)
        with self.assertRaises(ValueError):
            eq30.gamma_gaussian(0.0, 0.1, -0.1, 1.0, 0.0)
        with self.assertRaises(ValueError):
            eq30.gamma_gaussian(0.0, 0.1, 0.05, 0.0, 0.0)
        with self.assertRaises(ValueError):
            eq30.pulse_k2_general(np.array([-0.5, 0.0, 0.5]), 0.5, 0.4, 0.1,
                                  1.0, 0.0, G0)
        with self.assertRaises(ValueError):
            eq30.pulse_k2_general(dsp.half_offset_grid(0.1, 1.0), 0.1, 0.4,
                                  0.1, 1.0, 0.0, G0, order="bad")

    def test_02_gamma_harmonics_reproduce_periodized_pulse(self):
        dw = 0.05
        Tw = 2.0 * np.pi / dw
        n = np.arange(-400, 401)
        c = eq30.gamma_harmonics(n, dw, G0, 0.2, 1.0, T_C)
        for t in (T_C, T_C + 0.7, T_C - 2.3, T_C + Tw / 2):
            series = float(np.real(np.sum(c * np.exp(-1j * n * dw * t))))
            images = G0 + sum(0.2 * np.exp(-0.5 * (t - T_C - j * Tw) ** 2)
                              for j in range(-2, 3))
            self.assertLessEqual(abs(series - images), 1e-12)

    def test_03_g0_regression_matches_accepted_eq32(self):
        dw = 0.05
        w = dsp.half_offset_grid(dw, 4.0)
        k2_32 = dsp.pulse_k2(w, dw, 0.4, 1.0, T_C, G0)
        k2_30 = eq30.pulse_k2_general(w, dw, 0.4, 0.0, 1.0, T_C, G0)
        self.assertLessEqual(float(np.max(np.abs(k2_30 - k2_32))), 1e-13)
        op_32 = dsp.pulse_slab_operator(w, k2_32, D)
        op_30 = dsp.pulse_slab_operator(w, k2_30, D)
        self.assertLessEqual(float(np.max(np.abs(op_30["r"] - op_32["r"]))),
                             1e-12)
        self.assertLessEqual(float(np.max(np.abs(op_30["t"] - op_32["t"]))),
                             1e-12)

    def test_04_conjugacy_and_appendix_d_and_zero_thickness(self):
        dw = 0.05
        w = dsp.half_offset_grid(dw, 4.0)
        k2 = eq30.pulse_k2_general(w, dw, 0.4, 0.2, 1.0, T_C, G0)
        op = dsp.pulse_slab_operator(w, k2, D)
        R, T = op["r"], op["t"]
        self.assertLessEqual(float(np.max(np.abs(R[::-1, ::-1] - np.conj(R)))),
                             1e-12)
        self.assertLessEqual(float(np.max(np.abs(T[::-1, ::-1] - np.conj(T)))),
                             1e-12)
        ad = dsp.pulse_slab_operator_appendix_d(w, k2, D)
        self.assertLessEqual(float(np.max(np.abs(ad["R"] - R))), 1e-10)
        self.assertLessEqual(float(np.max(np.abs(ad["T"] - T))), 1e-10)
        op0 = dsp.pulse_slab_operator(w, k2, 1e-10)
        self.assertLessEqual(float(np.max(np.abs(op0["r"]))), 1e-8)
        self.assertLessEqual(float(np.max(np.abs(op0["t"] - np.eye(w.size)))),
                             1e-8)

    def test_05_pure_loss_passivity_and_combined_energy(self):
        dw = 0.05
        w = dsp.half_offset_grid(dw, 8.0)
        Tw = 2.0 * np.pi / dw
        a = dsp.incident_gaussian_spectrum(w, 1.0, 5.0, T_C) / Tw
        # Pure loss G1
        k2_1, A1, _ = eq30.pulse_k2_general(w, dw, 0.0, 0.041, 1.0, T_C, G0,
                                            return_parts=True)
        op_1 = dsp.pulse_slab_operator(w, k2_1, D, a)
        en_1 = eq30.periodized_energy_general(
            w, dw, op_1["C"], op_1["u0"], a, op_1["r"], op_1["t"], D,
            0.0, 0.041, 1.0, T_C, G0, A_op=A1, n_panels=20)
        self.assertLessEqual(abs(en_1["W_mod"]), 1e-15 * en_1["S_in"])
        self.assertLess(en_1["S_out"], en_1["S_in"])
        self.assertGreater(en_1["Diss"], 0.0)
        self.assertLessEqual(abs(en_1["closure"]), 1e-12 * en_1["S_in"])
        # Combined G3
        k2_3, A3, _ = eq30.pulse_k2_general(w, dw, 0.4, 0.2, 1.0, T_C, G0,
                                            return_parts=True)
        op_3 = dsp.pulse_slab_operator(w, k2_3, D, a)
        en_3 = eq30.periodized_energy_general(
            w, dw, op_3["C"], op_3["u0"], a, op_3["r"], op_3["t"], D,
            0.4, 0.2, 1.0, T_C, G0, A_op=A3, n_panels=20)
        self.assertLessEqual(abs(en_3["closure"]), 1e-12 * en_3["S_in"])
        self.assertLessEqual(en_3["imag_max"], 1e-12)

    def test_06_k0_direct_ode_matches_matrix_operator(self):
        dw = 0.05
        w = dsp.half_offset_grid(dw, 8.0)
        _, _, F = eq30.pulse_k2_general(w, dw, 0.4, 0.2, 1.0, T_C, G0,
                                        return_parts=True)
        cols = [int(np.argmin(np.abs(w - wt))) for wt in (-0.025, 1.025)]
        direct = eq30.direct_kernel_columns_ode(w, dw, 0.4, 0.2, 1.0, T_C,
                                                cols, g0=G0)
        mask = np.abs(w) <= 3.0
        for j in cols:
            err = float(np.max(np.abs(direct[j][mask] - F[mask, j])))
            self.assertLessEqual(err, 1e-10)

    def test_07_input_ordering_counterexample(self):
        dw = 0.05
        w = dsp.half_offset_grid(dw, 4.0)
        k2_out = eq30.pulse_k2_general(w, dw, 0.4, 0.2, 1.0, T_C, G0,
                                       order="output")
        k2_in = eq30.pulse_k2_general(w, dw, 0.4, 0.2, 1.0, T_C, G0,
                                      order="input")
        op_out = dsp.pulse_slab_operator(w, k2_out, D)
        op_in = dsp.pulse_slab_operator(w, k2_in, D)
        self.assertGreater(float(np.max(np.abs(op_in["r"] - op_out["r"]))),
                           1e-2)

    def test_08_time_domain_cross_check_energy_and_sign_reversal(self):
        td0 = eq30.time_domain_pulse_slab_general(
            0.4, 0.0, 1.0, T_C, 1.0, 5.0, T_S, g0=G0, h=0.02, t_end=250.0)
        td3 = eq30.time_domain_pulse_slab_general(
            0.4, 0.2, 1.0, T_C, 1.0, 5.0, T_S, g0=G0, h=0.02, t_end=250.0,
            ref_cache=td0)
        t = td3["t"]
        dw = 0.025
        w = dsp.half_offset_grid(dw, 6.0)
        kn = dsp.numerical_wavenumber(w, td3["h"])
        inc = dsp.spectrum_from_samples(t, td3["ref"]["E_rp"], w) \
            * np.exp(-1j * kn * td3["z_rp"])
        ref = dsp.spectrum_from_samples(
            t, td3["slab"]["E_lp"] - td3["ref"]["E_lp"], w) \
            * np.exp(1j * kn * td3["z_lp"])
        tra = dsp.spectrum_from_samples(t, td3["slab"]["E_rp"], w) \
            * np.exp(-1j * kn * (td3["z_rp"] - D))
        k2 = eq30.pulse_k2_general(w, dw, 0.4, 0.2, 1.0, T_C, G0)
        op = dsp.pulse_slab_operator(w, k2, D, inc)
        scale = float(np.max(np.abs(inc)))
        self.assertLessEqual(float(np.max(np.abs(op["r"] - ref))),
                             5e-3 * scale)
        self.assertLessEqual(float(np.max(np.abs(op["t"] - tra))),
                             5e-3 * scale)
        # Exact semi-discrete energy identity on G3
        s = td3["slab"]
        h = td3["h"]
        fa = dsp.half_node_flux(s["E_am1"], s["B_am1"], s["E_a"], s["B_a"])
        fb = dsp.half_node_flux(s["E_b"], s["B_b"], s["E_bp1"], s["B_bp1"])
        work, diss = eq30.material_rates_general(
            s["S"], td3["weights"], h, t, 0.4, 0.2, 1.0, T_C, G0)
        wp2_end, _ = dsp.gaussian_modulation(t[-1], 0.4, 1.0, T_C)
        u_end = dsp.control_volume_energy(
            s["E_cv_final"], s["B_cv_final"], s["S_final"],
            td3["weights"], h, wp2_end)
        closure = (np.trapezoid(fb - fa, t)
                   - (np.trapezoid(work, t) - np.trapezoid(diss, t)) + u_end)
        r = td3["ref"]
        f_in = float(np.trapezoid(dsp.half_node_flux(
            r["E_am1"], r["B_am1"], r["E_a"], r["B_a"]), t))
        self.assertLessEqual(abs(closure), 1e-7 * f_in)
        # DC baseline sign reversal G0 vs G3 and residual-polarization identity
        area0 = float(np.trapezoid(td0["slab"]["E_lp"] - td0["ref"]["E_lp"], t))
        area3 = float(np.trapezoid(td3["slab"]["E_lp"] - td3["ref"]["E_lp"], t))
        self.assertLess(area0 * area3, 0.0)
        dP3 = dsp.residual_sheet_polarization(
            s["S"], td3["weights"], h, t, 0.4, 1.0, T_C)
        self.assertLessEqual(abs(area3 + 0.5 * dP3), 1e-5 * scale)


if __name__ == "__main__":
    unittest.main(verbosity=2)
