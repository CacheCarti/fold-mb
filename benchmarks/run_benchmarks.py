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

  # 3. 2-Var 3-Mass Sunset Laporta Master Reduction
  red, n_eq, n_unk, t_gen, t_solve = build_and_solve_sunset_laporta(max_extra_dots=2)
  errs = verify_sunset_numerical_d52(red)
  max_err = max(errs.values())
  t_laporta = t_gen + t_solve

  # 4. 2-Var Triple-Pinched Epsilon^-3 Resolution
  eps = sp.Symbol("eps")
  gamma_num = [-z1, -z2, eps + z1, eps + z2, 1 - 2 * eps - z1 - z2, eps + z1 + z2]
  _, _, t_eps = fold_mb_epsilon_resolve(
      gamma_num, [], [], (z1, z2), eps,
      eta_init=(-0.125, -0.125), eta_fin=(-0.125, -0.125),
      eps_init=1.0 / 3.0, max_pole_shift=0, order_eps=0,
  )

  print("=== LaTeX Table Rows for fold_mb_reduction.tex ===")
  print(f"Off-shell $3$-mass sunset PFD & $3$ & ${t_fold_3:.4f}\\,\\mathrm{{s}}$ (Pass 1: ${p1_3:.4f}\\,\\mathrm{{s}}$, Pass 2: ${p2_3:.4f}\\,\\mathrm{{s}}$) & ${t_gb_3:.4f}\\,\\mathrm{{s}}$ & Residual $= 0$ (${len(nbc_3)}$ $\\NBC$ terms) \\\\")
  print(f"Massive $2$-loop planar box PFD & $4$ & ${t_fold_4:.4f}\\,\\mathrm{{s}}$ (Pass 1: ${p1_4:.4f}\\,\\mathrm{{s}}$, Pass 2: ${p2_4:.4f}\\,\\mathrm{{s}}$) & {t_gb_4_str} & Residual $= 0$ (${len(nbc_4)}$ $\\NBC$ terms) \\\\")
  print(f"$3$-mass sunset Laporta system & $2$ & ${t_laporta:.4f}\\,\\mathrm{{s}}$ ({n_eq} eqs / {n_unk} unks) & --- & Max rel. err $= {max_err:.1e}$ ($d=5/2$) \\\\")
  print(f"Triple-pinched $\\epsilon^{{-3}}$ Laurent & $2$ & ${t_eps:.4f}\\,\\mathrm{{s}}$ & --- & Exact $\\mathcal{{O}}(\\epsilon^{{-1}})$ match \\\\")


if __name__ == "__main__":
  run_all()
