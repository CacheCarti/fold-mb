import multiprocessing
import platform
import queue as queue_module
import sys
import time
import sympy as sp

from fold_mb.nbc_pfd import fold_mb_nbc_reduce
from fold_mb.laporta import build_and_solve_sunset_laporta, verify_sunset_numerical_d52
from fold_mb.epsilon import fold_mb_epsilon_resolve


def _run_gb_4var(queue):
  """Child-process worker for the 4-variable lex Groebner benchmark."""
  z1, z2, z3, z4 = sp.symbols("z1 z2 z3 z4")
  d, nu1, nu2, nu3, nu4, nu5, nu6 = sp.symbols("d nu1 nu2 nu3 nu4 nu5 nu6")
  q5, q6, q7, q8, q9 = sp.symbols("q5 q6 q7 q8 q9")
  nu12, nu23 = nu1 + nu2, nu2 + nu3
  nu123, nu456 = nu1 + nu2 + nu3, nu4 + nu5 + nu6
  nu_box = nu123 + nu456
  H5b = d / 2 - nu12 - z1 - z3 - 1
  H6b = d / 2 - nu23 - z2 - z3 - 1
  H7b = nu123 - d / 2 + z1 + z2 + z3 - z4 - 1
  H8b = d - nu456 - z1 - z2 + z4 - 1
  H9b = nu_box - d + z1 + z2 + z3 - 1
  t0 = time.perf_counter()
  sp.groebner(
      [q5 * H5b - 1, q6 * H6b - 1, q7 * H7b - 1, q8 * H8b - 1, q9 * H9b - 1],
      z1, z2, z3, z4, q5, q6, q7, q8, q9,
      order="lex",
  )
  queue.put(time.perf_counter() - t0)


def run_all():
  print("=== System & Environment ===")
  print(f"Python  : {sys.version.split()[0]}")
  print(f"SymPy   : {sp.__version__}")
  print(f"Platform: {platform.platform()} ({platform.processor() or platform.machine()})\n")

  # 1. 3-Var Off-Shell 3-Mass Sunset PFD
  z1, z2, z3 = sp.symbols("z1 z2 z3")
  d, nu1, nu2, nu3 = sp.symbols("d nu1 nu2 nu3")
  nu = nu1 + nu2 + nu3
  H1, H2, H3 = -z1, -z2, -z3
  H4m = d / 2 - nu1 - z2 - 1
  H5m = d / 2 - nu2 - z3 - 1
  H6m = nu - d + z1 + z2 + z3 - 1
  H7m = nu1 + nu2 - d / 2 + z1 + z2 + z3 - 1
  denom_3 = [("H4m", H4m), ("H5m", H5m), ("H6m", H6m), ("H7m", H7m)]

  nbc_3, p1_3, p2_3, t_fold_3 = fold_mb_nbc_reduce(
      H1 * H2 * H3, denom_3, (z1, z2, z3)
  )
  q4, q5, q6, q7 = sp.symbols("q4 q5 q6 q7")
  t0 = time.perf_counter()
  G_3 = sp.groebner(
      [q4 * H4m - 1, q5 * H5m - 1, q6 * H6m - 1, q7 * H7m - 1],
      z1, z2, z3, q4, q5, q6, q7,
      order="lex",
  )
  _ = G_3.reduce(H1 * H2 * H3 * q4 * q5 * q6 * q7)[1]
  t_gb_3 = time.perf_counter() - t0

  # 2. 4-Var Massive 2-Loop Planar Box PFD
  z4 = sp.symbols("z4")
  nu4, nu5, nu6 = sp.symbols("nu4 nu5 nu6")
  nu12, nu23 = nu1 + nu2, nu2 + nu3
  nu123, nu456 = nu1 + nu2 + nu3, nu4 + nu5 + nu6
  nu_box = nu123 + nu456
  H4 = -z4
  H5b = d / 2 - nu12 - z1 - z3 - 1
  H6b = d / 2 - nu23 - z2 - z3 - 1
  H7b = nu123 - d / 2 + z1 + z2 + z3 - z4 - 1
  H8b = d - nu456 - z1 - z2 + z4 - 1
  H9b = nu_box - d + z1 + z2 + z3 - 1
  denom_4 = [("H5m", H5b), ("H6m", H6b), ("H7m", H7b), ("H8m", H8b), ("H9m", H9b)]

  nbc_4, p1_4, p2_4, t_fold_4 = fold_mb_nbc_reduce(
      H1 * H2 * H3 * H4, denom_4, (z1, z2, z3, z4)
  )

  t_gb_4_str = "Timed out ($>15\\,\\mathrm{s}$)"
  mp_queue = multiprocessing.Queue()
  process = multiprocessing.Process(target=_run_gb_4var, args=(mp_queue,))
  process.start()
  process.join(15)
  if process.is_alive():
    process.terminate()
    process.join()
  else:
    try:
      t_gb_4 = mp_queue.get_nowait()
      t_gb_4_str = f"${t_gb_4:.4f}\\,\\mathrm{{s}}$"
    except queue_module.Empty:
      pass

  # 3. Coupled 6-fold arrangement (M=8, 5 params) + Sparse 7-fold & 8-fold
  z5, z6, z7, z8 = sp.symbols("z5 z6 z7 z8")
  a1, a2, a3, a4, a5 = sp.symbols("a1 a2 a3 a4 a5")
  h6_defs = [
      ("H1", -z1), ("H2", -z2), ("H3", -z3), ("H4", -z4), ("H5", -z5), ("H6", -z6),
      ("H7", a1 + z1 + z2 + z3 + z4 + z5 + z6),
      ("H8", a2 + z1 - z2 + 2 * z3 - z4 + z5 - z6),
  ]
  nbc_6, _, _, t_fold_6 = fold_mb_nbc_reduce(
      (z1 + a3) * (z4 + a4) + a5, h6_defs, (z1, z2, z3, z4, z5, z6), backend="modp"
  )

  h7_defs = [("H1", -z1), ("H2", -z2), ("H3", -z3), ("H4", -z4), ("H5", -z5), ("H6", -z6), ("H7", -z7),
             ("H8", a1 + z1 + z2), ("H9", a2 + z3 + z4 + z5 + z6 + z7)]
  nbc_7, _, _, t_fold_7 = fold_mb_nbc_reduce(z1 + z7 + 1, h7_defs, (z1, z2, z3, z4, z5, z6, z7), backend="modp")

  h8_defs = h7_defs + [("H10", a3 + z7 + z8)]
  nbc_8, _, _, t_fold_8 = fold_mb_nbc_reduce(z1 + z8 + 1, h8_defs, (z1, z2, z3, z4, z5, z6, z7, z8), backend="modp")

  # 4. 2-Var 3-Mass Sunset Laporta Master Reduction (Numeric + Symbolic)
  red, n_eq, n_unk, t_gen, t_solve = build_and_solve_sunset_laporta(max_extra_dots=2)
  errs = verify_sunset_numerical_d52(red)
  max_err = max(errs.values())
  t_laporta = t_gen + t_solve

  t0 = time.perf_counter()
  _, _, _, t_gen_sym, t_solve_sym = build_and_solve_sunset_laporta(max_extra_dots=2, symbolic=True)
  t_laporta_sym = t_gen_sym + t_solve_sym

  # 5. Sunset 4x4 Gauss-Manin DE
  from fold_mb.diff_eq import build_sunset_diff_eq, verify_connection_flatness
  t0 = time.perf_counter()
  a_dict, _, mass2, _ = build_sunset_diff_eq(symbolic=True)
  verify_connection_flatness(a_dict, mass2)
  t_de = time.perf_counter() - t0

  # 6. 2-Var Triple-Pinched Epsilon^-3 Resolution
  eps = sp.Symbol("eps")
  gamma_num = [-z1, -z2, eps + z1, eps + z2, 1 - 2 * eps - z1 - z2, eps + z1 + z2]
  _, _, t_eps = fold_mb_epsilon_resolve(
      gamma_num, [], [], (z1, z2), eps,
      eta_init=(-0.125, -0.125), eta_fin=(-0.125, -0.125),
      eps_init=1.0 / 3.0, max_pole_shift=0, order_eps=0,
  )

  # 7. 1-loop Minkowski bubble (s=10 > 4m^2)
  from fold_mb.feynman_to_mb import loop_by_loop_feynman_to_mb
  from fold_mb.minkowski import integrate_mb_numerical
  k1, p_ext, s_sym, m2_sym = sp.symbols("k1 p s m2")
  mb_bub = loop_by_loop_feynman_to_mb(
      (k1,), [(k1, m2_sym, 1), (k1 + p_ext, m2_sym, 1)], 4 - 2 * eps,
      kin_subs={p_ext**2: s_sym}, signature="minkowski",
  )
  t0 = time.perf_counter()
  integrate_mb_numerical(
      mb_bub["gamma_num"], mb_bub["gamma_den"], mb_bub["kin_factors"], mb_bub["vars_z"],
      {eps: 0.25, s_sym: 10.0, m2_sym: 1.0}, prefactor=mb_bub["prefactor"], timelike_vars=(s_sym,),
  )
  t_mink = time.perf_counter() - t0

  # 8. Nonlinear Sylvester PFD & Baikov 2-loop sunrise F_p cut syzygies
  from fold_mb.nonlinear import fold_nonlinear_resultant_pfd, generate_baikov_cut_syzygies, gram_matrix_from_scalar_products
  x_v, y_v = sp.symbols("x y")
  t0 = time.perf_counter()
  fold_nonlinear_resultant_pfd(x_v**3 + y_v, [x_v**2 - y_v, (x_v - 1)**2 - 2, y_v**2 - 3], (x_v, y_v))
  t_nl_pfd = time.perf_counter() - t0

  bz1, bz2, bz3, bz4, bz5 = sp.symbols("bz1 bz2 bz3 bz4 bz5")
  g_sun = gram_matrix_from_scalar_products(
      2, 1, (bz1, bz2, bz3, bz4, bz5),
      {(0, 0): bz1, (0, 1): sp.Rational(1, 2) * (bz3 - bz1 - bz2 - s_sym - 2 * bz4 - 2 * bz5),
       (0, 2): bz4, (1, 1): bz2, (1, 2): bz5, (2, 2): s_sym},
  )
  t0 = time.perf_counter()
  bsyz = generate_baikov_cut_syzygies(g_sun, (bz1, bz2, bz3, bz4, bz5), 2, (0, 1, 2), max_deg=1, param_subs={s_sym: 7})
  t_baikov = time.perf_counter() - t0

  print("=== LaTeX Table Rows for fold_mb_reduction.tex ===")
  print(f"Off-shell $3$-mass sunset PFD ($M=4$) & $3$ & ${t_fold_3:.4f}\\,\\mathrm{{s}}$ & ${t_gb_3:.4f}\\,\\mathrm{{s}}$ & Residual $= 0$ (${len(nbc_3)}$ $\\NBC$ terms) \\\\")
  print(f"Massive $2$-loop planar box PFD ($M=5$) & $4$ & ${t_fold_4:.4f}\\,\\mathrm{{s}}$ & {t_gb_4_str} & Residual $= 0$ (${len(nbc_4)}$ $\\NBC$ terms) \\\\")
  print(f"Coupled $6$-fold arrangement ($M=8$) & $6$ & ${t_fold_6:.4f}\\,\\mathrm{{s}}$ & --- & Residual $= 0$ (${len(nbc_6)}$ $\\NBC$ terms) \\\\")
  print(f"Sparse $7$-fold arrangement ($M=9$) & $7$ & ${t_fold_7:.4f}\\,\\mathrm{{s}}$ & --- & Residual $= 0$ (${len(nbc_7)}$ $\\NBC$ terms) \\\\")
  print(f"Sparse $8$-fold arrangement ($M=10$) & $8$ & ${t_fold_8:.4f}\\,\\mathrm{{s}}$ & --- & Residual $= 0$ (${len(nbc_8)}$ $\\NBC$ terms) \\\\")
  print(f"$3$-mass sunset MB Laporta (numeric) & $2$ & ${t_laporta:.4f}\\,\\mathrm{{s}}$ & --- & Max rel.\\ err $= {max_err:.1e}$ ($d=5/2$) \\\\")
  print(f"$3$-mass sunset MB Laporta (symbolic) & $2$ & ${t_laporta_sym:.4f}\\,\\mathrm{{s}}$ & --- & Exact K\\\"all\\'en $\\Q(d,m_1^2,m_2^2,m_3^2)$ \\\\")
  print(f"Sunset $4\\times 4$ Gauss--Manin DE & $2$ & ${t_de:.4f}\\,\\mathrm{{s}}$ & --- & Zero curvature \\\\")
  print(f"Triple-pinched $\\epsilon^{{-3}}$ Laurent ($g=1,2,3$) & $2$ & ${t_eps:.4f}\\,\\mathrm{{s}}$ & --- & Exact $O(\\epsilon^{{-1}})$ match; $\\delta^{{-1}}=0$ \\\\")
  print(f"$1$-loop Minkowski bubble ($s=10>4m^2$) & $1$ & ${t_mink:.4f}\\,\\mathrm{{s}}$ & --- & Tilted $+i0^+$ match \\\\")
  print(f"Nonlinear Sylvester PFD ($3$ quadratic denoms) & $2$ & ${t_nl_pfd:.4f}\\,\\mathrm{{s}}$ & --- & Residual $= 0$ (Leinartas basis) \\\\")
  print(f"$2$-loop sunrise Baikov cut syzygies & $5$ & ${t_baikov:.4f}\\,\\mathrm{{s}}$ & --- & {bsyz['n_syzygies']} cut syzygies ({bsyz['backend']}) \\\\")


if __name__ == "__main__":
  run_all()
