"""Head-to-head SOTA comparison benchmark suite for fold-mb v1.1.0."""

import multiprocessing
import platform
import queue as queue_module
import sys
import time
import sympy as sp

from fold_mb.diff_eq import build_diff_eq_system, build_sunset_diff_eq, verify_connection_flatness
from fold_mb.epsilon import fold_mb_epsilon_resolve
from fold_mb.feynman_to_mb import loop_by_loop_feynman_to_mb
from fold_mb.laporta import build_and_solve_sunset_laporta, reduce_mb_family, verify_sunset_numerical_d52
from fold_mb.minkowski import integrate_mb_numerical
from fold_mb.nbc_pfd import fold_mb_nbc_reduce
from fold_mb.nonlinear import fold_nonlinear_resultant_pfd, generate_baikov_cut_syzygies, gram_matrix_from_scalar_products


import subprocess


class _GroebnerRunner:
  def __init__(self, timeout=6.0):
    self.timeout = timeout

  def time(self, polys, vars_all, order, red_target=None):
    code = (
        "import time, sympy as sp\n"
        f"vars_all = sp.symbols({[str(v) for v in vars_all]!r})\n"
        f"loc = {{str(v): v for v in vars_all}}\n"
        f"polys = [sp.sympify(s, locals=loc) for s in {[str(p) for p in polys]!r}]\n"
        f"tgt = sp.sympify({str(red_target)!r}, locals=loc) if {red_target is not None!r} else None\n"
        "t0 = time.perf_counter()\n"
        f"G = sp.groebner(polys, *vars_all, order={order!r})\n"
        "if tgt is not None: _ = G.reduce(tgt)[1]\n"
        "print(time.perf_counter() - t0)\n"
    )
    try:
      res = subprocess.run(
          [sys.executable, "-c", code],
          capture_output=True, text=True, timeout=self.timeout, check=True,
      )
      return float(res.stdout.strip().splitlines()[-1])
    except Exception:
      return None

  def close(self):
    pass


def run_sota_comparison(mode="all"):
  print("=== System & Environment ===")
  print(f"Python  : {sys.version.split()[0]}")
  print(f"SymPy   : {sp.__version__}")
  print(f"Platform: {platform.platform()} ({platform.machine()})\n")

  z1, z2, z3, z4, z5, z6, z7, z8 = sp.symbols("z1 z2 z3 z4 z5 z6 z7 z8")
  d, nu1, nu2, nu3, nu4, nu5, nu6 = sp.symbols("d nu1 nu2 nu3 nu4 nu5 nu6")
  nu = nu1 + nu2 + nu3

  def fmt(v):
    return f"{v:.4f}s" if v is not None else ">4s (timeout)"

  if mode in ("all", "pfd"):
    # 1. Off-shell 3-mass sunset PFD (r=3, M=4)
    H1, H2, H3, H4 = -z1, -z2, -z3, -z4
    H4m = d / 2 - nu1 - z2 - 1
    H5m = d / 2 - nu2 - z3 - 1
    H6m = nu - d + z1 + z2 + z3 - 1
    H7m = nu1 + nu2 - d / 2 + z1 + z2 + z3 - 1
    denom_3 = [("H4m", H4m), ("H5m", H5m), ("H6m", H6m), ("H7m", H7m)]
    nbc_3, _, _, t_flint_3 = fold_mb_nbc_reduce(H1 * H2 * H3, denom_3, (z1, z2, z3), backend="flint")
    _, _, _, t_modp_3 = fold_mb_nbc_reduce(H1 * H2 * H3, denom_3, (z1, z2, z3), backend="modp")
    q4, q5, q6, q7 = sp.symbols("q4 q5 q6 q7")
    gb_eqs_3 = [q4 * H4m - 1, q5 * H5m - 1, q6 * H6m - 1, q7 * H7m - 1]
    t0 = time.perf_counter()
    sp.groebner(gb_eqs_3, z1, z2, z3, q4, q5, q6, q7, order="lex").reduce(H1 * H2 * H3 * q4 * q5 * q6 * q7)
    t_lex_3 = time.perf_counter() - t0
    t0 = time.perf_counter()
    sp.groebner(gb_eqs_3, z1, z2, z3, q4, q5, q6, q7, order="grevlex").reduce(H1 * H2 * H3 * q4 * q5 * q6 * q7)
    t_grv_3 = time.perf_counter() - t0

    # 2. Massive 2-loop planar box PFD (r=4, M=5)
    nu12, nu23 = nu1 + nu2, nu2 + nu3
    nu123, nu456 = nu1 + nu2 + nu3, nu4 + nu5 + nu6
    nu_box = nu123 + nu456
    H5b = d / 2 - nu12 - z1 - z3 - 1
    H6b = d / 2 - nu23 - z2 - z3 - 1
    H7b = nu123 - d / 2 + z1 + z2 + z3 - z4 - 1
    H8b = d - nu456 - z1 - z2 + z4 - 1
    H9b = nu_box - d + z1 + z2 + z3 - 1
    denom_4 = [("H5m", H5b), ("H6m", H6b), ("H7m", H7b), ("H8m", H8b), ("H9m", H9b)]
    nbc_4, _, _, t_flint_4 = fold_mb_nbc_reduce(H1 * H2 * H3 * H4, denom_4, (z1, z2, z3, z4), backend="flint")
    _, _, _, t_modp_4 = fold_mb_nbc_reduce(H1 * H2 * H3 * H4, denom_4, (z1, z2, z3, z4), backend="modp")
    q8, q9 = sp.symbols("q8 q9")
    gb_eqs_4 = [q5 * H5b - 1, q6 * H6b - 1, q7 * H7b - 1, q8 * H8b - 1, q9 * H9b - 1]
    gb_runner = _GroebnerRunner(timeout=4.0)
    t_lex_4 = gb_runner.time(gb_eqs_4, (z1, z2, z3, z4, q5, q6, q7, q8, q9), "lex", H1 * H2 * H3 * H4 * q5 * q6 * q7 * q8 * q9)
    t_grv_4 = gb_runner.time(gb_eqs_4, (z1, z2, z3, z4, q5, q6, q7, q8, q9), "grevlex", H1 * H2 * H3 * H4 * q5 * q6 * q7 * q8 * q9)

    # 3. Coupled 6-fold (r=6, M=8, 4 params) matching test_6fold_modp_pfd
    a1, a2, a3, a4 = sp.symbols("a1 a2 a3 a4")
    denom_6 = [
        ("D1", z1 + a1), ("D2", z2 + a2), ("D3", z3 + a3), ("D4", z4 + a4),
        ("D5", z5 + 1), ("D6", z6 + 2),
        ("D7", z1 + z2 + z3 + z4 + z5 + z6 + 3),
        ("D8", z1 + 2 * z2 - z3 + z4 + z5 - z6 + 4),
    ]
    num_6 = (z1 + 1) * (z2 + 2) * (z5 + 3)
    nbc_6, _, _, t_modp_6 = fold_mb_nbc_reduce(num_6, denom_6, (z1, z2, z3, z4, z5, z6), backend="modp")
    q_6 = sp.symbols("qa1:9")
    gb_eqs_6 = [qi * expr - 1 for qi, (_, expr) in zip(q_6, denom_6)]
    t_lex_6 = gb_runner.time(gb_eqs_6, (z1, z2, z3, z4, z5, z6, *q_6), "lex", num_6 * sp.Mul(*q_6))
    t_grv_6 = gb_runner.time(gb_eqs_6, (z1, z2, z3, z4, z5, z6, *q_6), "grevlex", num_6 * sp.Mul(*q_6))
    gb_runner.close()

    # 4. Sparse 7-fold & 8-fold
    denom_7 = [("H1", -z1), ("H2", -z2), ("H3", -z3), ("H4", -z4), ("H5", -z5), ("H6", -z6), ("H7", -z7),
               ("H8", a1 + z1 + z2), ("H9", a2 + z3 + z4 + z5 + z6 + z7)]
    nbc_7, _, _, t_modp_7 = fold_mb_nbc_reduce(z1 + z7 + 1, denom_7, (z1, z2, z3, z4, z5, z6, z7), backend="modp")
    denom_8 = denom_7 + [("H10", a3 + z7 + z8)]
    nbc_8, _, _, t_modp_8 = fold_mb_nbc_reduce(z1 + z8 + 1, denom_8, (z1, z2, z3, z4, z5, z6, z7, z8), backend="modp")

    print("=== Head-to-Head PFD Comparison (FOLD-MB vs Groebner) ===")
    print(f"3-var Sunset PFD (M=4)     | FLINT: {t_flint_3:.4f}s | CRT-61: {t_modp_3:.4f}s | Lex-GB: {fmt(t_lex_3)} | Grevlex-GB: {fmt(t_grv_3)} | {len(nbc_3)} NBC terms")
    print(f"4-var Planar Box PFD (M=5) | FLINT: {t_flint_4:.4f}s | CRT-61: {t_modp_4:.4f}s | Lex-GB: {fmt(t_lex_4)} | Grevlex-GB: {fmt(t_grv_4)} | {len(nbc_4)} NBC terms")
    print(f"6-fold Coupled PFD (M=8)   | CRT-61: {t_modp_6:.4f}s | Lex-GB: {fmt(t_lex_6)} | Grevlex-GB: {fmt(t_grv_6)} | {len(nbc_6)} NBC terms")
    print(f"7-fold Sparse PFD (M=9)    | CRT-61: {t_modp_7:.4f}s | {len(nbc_7)} NBC terms")
    print(f"8-fold Sparse PFD (M=10)   | CRT-61: {t_modp_8:.4f}s | {len(nbc_8)} NBC terms")

  if mode in ("all", "pipeline"):
    k1, p_ext, Q2, s_sym, m2_sym = sp.symbols("k1 p Q2 s m2")
    t0 = time.perf_counter()
    reduce_mb_family((k1,), [(k1, m2_sym, nu1), (k1 + p_ext, m2_sym, nu2)], d, kin_subs={p_ext**2: Q2}, targets=[("J", 2, 1)], max_extra_dots=0)
    t_bub_red = time.perf_counter() - t0
    t0 = time.perf_counter()
    A_bub, _, kvars_bub, _ = build_diff_eq_system((k1,), [(k1, m2_sym, nu1), (k1 + p_ext, m2_sym, nu2)], d, (Q2, m2_sym), kin_subs={p_ext**2: Q2}, max_extra_dots=0)
    verify_connection_flatness(A_bub, kvars_bub)
    t_bub_de = time.perf_counter() - t0

    red_sun, _, _, tg, ts = build_and_solve_sunset_laporta(max_extra_dots=2)
    max_err = max(verify_sunset_numerical_d52(red_sun).values())
    t_sun_num = tg + ts
    _, _, _, tg_s, ts_s = build_and_solve_sunset_laporta(max_extra_dots=2, symbolic=True)
    t_sun_sym = tg_s + ts_s

    t0 = time.perf_counter()
    a_dict, _, mass2, _ = build_sunset_diff_eq(symbolic=True)
    verify_connection_flatness(a_dict, mass2)
    t_sun_de = time.perf_counter() - t0

    eps = sp.Symbol("eps")
    _, _, t_eps = fold_mb_epsilon_resolve(
        [-z1, -z2, eps + z1, eps + z2, 1 - 2 * eps - z1 - z2, eps + z1 + z2], [], [], (z1, z2), eps,
        eta_init=(-0.125, -0.125), eta_fin=(-0.125, -0.125), eps_init=1.0 / 3.0, max_pole_shift=0, order_eps=0,
    )

    mb_bub = loop_by_loop_feynman_to_mb((k1,), [(k1, m2_sym, 1), (k1 + p_ext, m2_sym, 1)], 4 - 2 * eps, kin_subs={p_ext**2: s_sym}, signature="minkowski")
    t0 = time.perf_counter()
    integrate_mb_numerical(mb_bub["gamma_num"], mb_bub["gamma_den"], mb_bub["kin_factors"], mb_bub["vars_z"], {eps: 0.25, s_sym: 10.0, m2_sym: 1.0}, prefactor=mb_bub["prefactor"], timelike_vars=(s_sym,))
    t_mink = time.perf_counter() - t0

    x_v, y_v = sp.symbols("x y")
    t0 = time.perf_counter()
    fold_nonlinear_resultant_pfd(x_v**3 + y_v, [x_v**2 - y_v, (x_v - 1)**2 - 2, y_v**2 - 3], (x_v, y_v))
    t_nl = time.perf_counter() - t0

    bz1, bz2, bz3, bz4, bz5 = sp.symbols("bz1 bz2 bz3 bz4 bz5")
    g_sun = gram_matrix_from_scalar_products(2, 1, (bz1, bz2, bz3, bz4, bz5), {(0, 0): bz1, (0, 1): sp.Rational(1, 2) * (bz3 - bz1 - bz2 - s_sym - 2 * bz4 - 2 * bz5), (0, 2): bz4, (1, 1): bz2, (1, 2): bz5, (2, 2): s_sym})
    t0 = time.perf_counter()
    bsyz = generate_baikov_cut_syzygies(g_sun, (bz1, bz2, bz3, bz4, bz5), 2, (0, 1, 2), max_deg=1, param_subs={s_sym: 7})
    t_baikov = time.perf_counter() - t0

    print("\n=== End-to-End Multi-Loop & Determinantal Pipeline ===")
    print(f"1-loop Bubble General Laporta  : {t_bub_red:.4f}s")
    print(f"1-loop Bubble General DE (2x2) : {t_bub_de:.4f}s")
    print(f"3-mass Sunset Laporta (num/sym): {t_sun_num:.4f}s (err={max_err:.1e}) / {t_sun_sym:.4f}s")
    print(f"3-mass Sunset 4x4 DE           : {t_sun_de:.4f}s")
    print(f"Triple-pinch eps^-3 Laurent    : {t_eps:.4f}s")
    print(f"1-loop Minkowski bubble (s=10) : {t_mink:.4f}s")
    print(f"Nonlinear Sylvester PFD (3x)   : {t_nl:.4f}s")
    print(f"2-loop Sunrise Baikov F_p syz  : {t_baikov:.4f}s ({bsyz['n_syzygies']} syzygies)")


if __name__ == "__main__":
  import argparse
  ap = argparse.ArgumentParser()
  ap.add_argument("--mode", default="all", choices=["all", "pfd", "pipeline"])
  run_sota_comparison(mode=ap.parse_args().mode)
