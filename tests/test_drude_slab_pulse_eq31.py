"""Gates for the first-order (adiabatic) pulse-modulated Drude slab at a
constant collision rate: parameter guards, the static regression, the
structural identity against the general operator, the operator formula, the
coarse ladder of modulation speeds, the slow-end decay exponent, the fast
end, and the missing low-frequency baseline.

The anchors come from the preserved data of one frozen validation case
(modulation amplitude 0.4, gamma = 0.1, one Gaussian incident pulse). They
are empirical: the paper states no exponent, and the interval [1.5, 2.5] of
the slow-end exponent was chosen before that validation run.

Default tier: eight fast cases. Dedicated tier, opt-in with
PTC_EMULATOR_DEDICATED=1: the full main-grid ladder, one grid refinement
and the band-limited incidence.
"""

import math
import os
import unittest

import numpy as np

from ptc_emulator import drude_slab_pulse as dsp
from ptc_emulator import drude_slab_pulse_eq30 as eq30
from ptc_emulator import drude_slab_pulse_eq31 as eq31

D, G0, DELTA = 1.0, 0.1, 0.4
T_M, W_C, TAU_P = 46.5, 1.0, 5.0
W_CMP = 3.0
LADDER = (40.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5)
RTOL = 1e-9
SLOW_EXPONENT = (1.8692625500511273, 1.8523719259415414)

# (tau_m, err_r_rel, err_t_rel): departure of the first-order operator from
# the general one, relative to the peak reflected / transmitted amplitude on
# the band |w| <= 3.
MAIN_LADDER = (
    (40.0, 0.0005724253465050488, 0.0004519664846165915),
    (20.0, 0.002199459583515067, 0.001725489884368927),
    (10.0, 0.0076405927207121044, 0.005893119622020989),
    (5.0, 0.020385451425374405, 0.014861874680345713),
    (2.0, 0.0392307047868648, 0.0260092076769062),
    (1.0, 0.04717358890938063, 0.029365106899504008),
    (0.5, 0.07784988574581127, 0.0386707676614752),
)
# Same quantities on the coarse grid dw = 0.05 (N = 320).
COARSE_LADDER = (
    (40.0, 0.0004917181151740469, 0.0003883312076654872),
    (20.0, 0.002186109012881558, 0.0017081802588041646),
    (10.0, 0.007602001678955068, 0.0058819457140558825),
    (5.0, 0.020373771721324246, 0.014895201061768741),
    (2.0, 0.03927773122772099, 0.026073983278904672),
    (1.0, 0.0472765799918931, 0.029429646781452316),
    (0.5, 0.07803863391038889, 0.03874568898530825),
)
MAIN = {row[0]: row[1:] for row in MAIN_LADDER}


def _incident(w, dw):
    """Coefficients of the incident Gaussian pulse on the grid."""
    return dsp.incident_gaussian_spectrum(w, W_C, TAU_P, T_M) \
        / (2.0 * np.pi / dw)


def _solve(w, dw, tau_m):
    """Both operators and their responses to the same pulse:
    (K2_general, K2_first_order, response_general, response_first_order)."""
    a = _incident(w, dw)
    k2_e = eq30.pulse_k2_general(w, dw, DELTA, 0.0, tau_m, T_M, G0)
    k2_f = eq31.pulse_k2_first_order(w, dw, DELTA, tau_m, T_M, G0)
    return (k2_e, k2_f, dsp.pulse_slab_operator(w, k2_e, D, a),
            dsp.pulse_slab_operator(w, k2_f, D, a))


def _band_error(e, f, w):
    """(err_r_rel, err_t_rel) on the comparison band."""
    band = np.abs(w) <= W_CMP
    return tuple(float(np.max(np.abs(f[q] - e[q])[band])
                       / np.max(np.abs(e[q][band]))) for q in ("r", "t"))


class TestEq31FirstOrderPulseSlab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w_coarse = dsp.half_offset_grid(0.05, 8.0)
        cls.coarse = [_band_error(*_solve(cls.w_coarse, 0.05, tau_m)[2:],
                                  cls.w_coarse) for tau_m in LADDER]
        cls.w_main = dsp.half_offset_grid(0.025, 8.0)
        cls.main = {tau_m: _solve(cls.w_main, 0.025, tau_m)
                    for tau_m in (40.0, 10.0, 0.5)}
        cls.main_err = {tau_m: _band_error(s[2], s[3], cls.w_main)
                        for tau_m, s in cls.main.items()}

    def _check_anchor(self, got, ref):
        for value, anchor in zip(got, ref):
            self.assertAlmostEqual(value, anchor, delta=RTOL * anchor)

    def test_01_guards(self):
        with self.assertRaises(ValueError):
            eq31.pulse_k2_first_order(np.array([-0.5, 0.0, 0.5]), 0.5,
                                      DELTA, 1.0, T_M, G0)
        w = dsp.half_offset_grid(0.1, 1.0)
        with self.assertRaises(ValueError):
            eq31.pulse_k2_first_order(w, 0.1, DELTA, 0.0, T_M, G0)
        with self.assertRaises(ValueError):
            eq31.pulse_k2_first_order(w, 0.1, DELTA, -1.0, T_M, G0)
        with self.assertRaises(ValueError):
            eq31.pulse_k2_first_order(w, 0.1, DELTA, float("nan"), T_M, G0)
        with self.assertRaises(ValueError):
            eq31.pulse_k2_first_order(w, 0.1, DELTA, 1.0, T_M, 0.0)
        with self.assertRaises(ValueError):
            eq31.pulse_k2_first_order(w, 0.1, DELTA, 1.0, T_M, G0,
                                      eps_inf=0.0)

    def test_02_static_regression_matches_constant_slab(self):
        dw = 0.05
        w = dsp.half_offset_grid(dw, 4.0)
        k2_0 = dsp.pulse_k2(w, dw, 0.0, 1.0, T_M, G0)
        k2_f = eq31.pulse_k2_first_order(w, dw, 0.0, 1.0, T_M, G0)
        self.assertLessEqual(float(np.max(np.abs(k2_f - k2_0))),
                             1e-12 * float(np.max(np.abs(k2_0))))

    def test_03_structural_identity_against_general_operator(self):
        dw = 0.05
        w = dsp.half_offset_grid(dw, 4.0)
        ratio = np.outer(w, 1.0 / w)
        np.fill_diagonal(ratio, 1.0)
        for tau_m in (10.0, 0.5):
            k2_e = eq30.pulse_k2_general(w, dw, DELTA, 0.0, tau_m, T_M, G0)
            k2_f = eq31.pulse_k2_first_order(w, dw, DELTA, tau_m, T_M, G0)
            self.assertLessEqual(float(np.max(np.abs(k2_f - ratio * k2_e))),
                                 1e-12 * float(np.max(np.abs(k2_e))))

    def test_04_operator_formula(self):
        dw, gamma, delta, tau_m, t_m, eps_inf = 0.2, 0.3, 0.25, 0.7, 1.1, 1.5
        w = np.array([-0.7, -0.3, 0.1, 0.5, 0.9])
        k2, c, d = eq31.pulse_k2_first_order(w, dw, delta, tau_m, t_m,
                                             gamma, eps_inf=eps_inf,
                                             return_parts=True)
        for i in range(w.size):
            self.assertAlmostEqual(d[i], 1.0 / (w[i] * (w[i] + 1j * gamma)),
                                   delta=1e-14)
            for j in range(w.size):
                n = i - j
                # closed form of the periodized mixing coefficient c_n
                c_n = delta * (dw / (2.0 * np.pi)) * tau_m * np.sqrt(2.0 * np.pi) \
                    * np.exp(-0.5 * (n * dw * tau_m) ** 2) * np.exp(1j * n * dw * t_m)
                if n == 0:
                    c_n += 1.0
                self.assertAlmostEqual(c[i, j], c_n, delta=1e-14)
                expected = (eps_inf * w[i] ** 2 if i == j else 0.0) \
                    - w[i] ** 2 * c_n / (w[j] * (w[j] + 1j * gamma))
                self.assertAlmostEqual(k2[i, j], expected, delta=1e-12)

    def test_05_coarse_ladder_matches_anchors_and_is_monotone(self):
        self.assertEqual([row[0] for row in COARSE_LADDER], list(LADDER))
        self.assertEqual(len(self.coarse), len(LADDER))
        for (_tau_m, ref_r, ref_t), got in zip(COARSE_LADDER, self.coarse):
            self._check_anchor(got, (ref_r, ref_t))
        r = [e[0] for e in self.coarse]
        t = [e[1] for e in self.coarse]
        self.assertTrue(all(r[i] < r[i + 1] for i in range(len(r) - 1)))
        self.assertTrue(all(t[i] < t[i + 1] for i in range(len(t) - 1)))

    def test_06_slow_end_decay_exponent(self):
        e_slow, e_mid = self.main_err[40.0], self.main_err[10.0]
        self._check_anchor(e_slow, MAIN[40.0])
        self._check_anchor(e_mid, MAIN[10.0])
        alpha_r = math.log(e_mid[0] / e_slow[0]) / math.log(40.0 / 10.0)
        alpha_t = math.log(e_mid[1] / e_slow[1]) / math.log(40.0 / 10.0)
        for alpha, anchor in zip((alpha_r, alpha_t), SLOW_EXPONENT):
            self.assertTrue(1.5 <= alpha <= 2.5)
            self.assertAlmostEqual(alpha, anchor, delta=0.02)

    def test_07_fast_end_separation_and_conditioning(self):
        e_fast, e_slow = self.main_err[0.5], self.main_err[40.0]
        self._check_anchor(e_fast, MAIN[0.5])
        self.assertGreaterEqual(e_fast[0] / e_slow[0], 10.0)
        self.assertGreaterEqual(e_fast[1] / e_slow[1], 10.0)
        cond_slow = float(self.main[40.0][3]["cond"])
        cond_fast = float(self.main[0.5][3]["cond"])
        self.assertLessEqual(cond_fast, 1e8)
        self.assertGreater(cond_fast, cond_slow)

    def test_08_no_low_frequency_baseline(self):
        period = 2.0 * np.pi / 0.025
        i0 = self.w_main.size // 2

        def dc(tau_m, which):
            return float((self.main[tau_m][which]["r"][i0] * period).real)

        self.assertGreaterEqual(abs(dc(0.5, 2)), 10.0 * abs(dc(0.5, 3)))
        self.assertLessEqual(abs(dc(40.0, 2)), 2.0 * abs(dc(40.0, 3)))


@unittest.skipUnless(os.environ.get("PTC_EMULATOR_DEDICATED") == "1",
                     "dedicated tier: set PTC_EMULATOR_DEDICATED=1")
class TestEq31FirstOrderDedicated(unittest.TestCase):
    def test_s1_full_main_grid_ladder(self):
        w = dsp.half_offset_grid(0.025, 8.0)
        errors = [_band_error(*_solve(w, 0.025, tau_m)[2:], w)
                  for tau_m in LADDER]
        for (tau_m, ref_r, ref_t), got in zip(MAIN_LADDER, errors):
            for value, anchor in zip(got, (ref_r, ref_t)):
                self.assertAlmostEqual(value, anchor, delta=RTOL * anchor)
        r = [e[0] for e in errors]
        t = [e[1] for e in errors]
        self.assertTrue(all(r[i] < r[i + 1] for i in range(len(r) - 1)))
        self.assertTrue(all(t[i] < t[i + 1] for i in range(len(t) - 1)))

    def test_s2_grid_refinement(self):
        w = dsp.half_offset_grid(0.0125, 8.0)
        r, t = _band_error(*_solve(w, 0.0125, 40.0)[2:], w)
        ref_r, ref_t = MAIN[40.0]
        self.assertLessEqual(abs(r - ref_r) / ref_r, 0.05)
        self.assertLessEqual(abs(t - ref_t) / ref_t, 0.05)

    def test_s3_band_limited_incidence(self):
        dw = 0.025
        w = dsp.half_offset_grid(dw, 8.0)
        a_full = _incident(w, dw)
        a_band = np.where(np.abs(w) <= W_CMP, a_full, 0.0)
        amp = float(np.max(np.abs(a_full)))
        band = np.abs(w) <= W_CMP
        operators = (eq30.pulse_k2_general(w, dw, DELTA, 0.0, 40.0, T_M, G0),
                     eq31.pulse_k2_first_order(w, dw, DELTA, 40.0, T_M, G0))
        for k2 in operators:
            full = dsp.pulse_slab_operator(w, k2, D, a_full)
            limited = dsp.pulse_slab_operator(w, k2, D, a_band)
            self.assertLessEqual(
                float(np.max(np.abs(limited["r"] - full["r"])[band])) / amp,
                1e-20)
