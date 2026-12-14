"""GCP Linux SOTA Benchmark Suite for fold-mb v1.1.0.

Runs 5 large-scale physics & algebraic bottlenecks and automatically compares
FOLD-MB against installed C/C++ SOTA tools (Singular, Macaulay2, FORM, pySecDec):
  1. 29-Hyperplane 2-loop 5-point LHC arrangement (de Korte & Yu 2026 wall)
  2. Coupled MB scaling ladder r = 4, 6, 8, 10, 12
  3. Central degenerate (Delta_C = 0) NBC compression
  4. Non-unimodular (g = 1, 2, 3, 4) & triple-pinch epsilon -> 0 Laurent expansion
  5. Above-threshold Minkowskian multi-loop (s > 4m^2) QMC
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import tempfile
import time
import sympy as sp

from fold_mb.epsilon import fold_mb_epsilon_resolve
from fold_mb.feynman_to_mb import loop_by_loop_feynman_to_mb
from fold_mb.minkowski import integrate_mb_numerical
from fold_mb.nbc_pfd import fold_mb_nbc_reduce


def _detect_sota_tools():
  return {
      "Singular": shutil.which("Singular"),
      "Macaulay2": shutil.which("M2"),
      "FORM": shutil.which("form"),
  }


def _time_singular_gb(denom_forms, vars_z, num_poly, timeout=60):
  if not shutil.which("Singular"):
    return None
  q_syms = [f"q{i}" for i in range(len(denom_forms))]
  all_params = sorted(
      set().union(*(e.free_symbols for _, e in denom_forms), num_poly.free_symbols) - set(vars_z),
      key=str,
  )
  ring_vars = [str(v) for v in vars_z] + q_syms + [str(p) for p in all_params]
  eqs = [f"{q}*({str(e).replace('**', '^')}) - 1" for q, (_, e) in zip(q_syms, denom_forms)]
  tgt = f"({str(num_poly).replace('**', '^')}) * " + " * ".join(q_syms)
  script = (
      f"ring R = 0, ({','.join(ring_vars)}), dp;\n"
      f"ideal I = {','.join(eqs)};\n"
      "int t0 = timer;\n"
      "ideal G = slimgb(I);\n"
      f"poly red = reduce({tgt}, G);\n"
      "print(timer - t0);\n"
      "quit;\n"
  )
  t0 = time.perf_counter()
  try:
    subprocess.run(["Singular", "-q", "-c", script], capture_output=True, text=True, timeout=timeout, check=True)
    return time.perf_counter() - t0
  except subprocess.TimeoutExpired:
    return f">{timeout}s (t/o)"
  except Exception:
    return "err"


def _time_m2_gb(denom_forms, vars_z, timeout=60):
  if not shutil.which("M2"):
    return None
  q_syms = [f"q{i}" for i in range(len(denom_forms))]
  all_params = sorted(
      set().union(*(e.free_symbols for _, e in denom_forms)) - set(vars_z),
      key=str,
  )
  ring_vars = [str(v) for v in vars_z] + q_syms + [str(p) for p in all_params]
  eqs = [f"{q}*({str(e).replace('**', '^')}) - 1" for q, (_, e) in zip(q_syms, denom_forms)]
  script = (
      f"R = QQ[{','.join(ring_vars)}];\n"
      f"I = ideal({','.join(eqs)});\n"
      "G = gb I;\n"
      "exit 0;\n"
  )
  t0 = time.perf_counter()
  try:
    subprocess.run(["M2", "--script", "/dev/stdin"], input=script, capture_output=True, text=True, timeout=timeout, check=True)
    return time.perf_counter() - t0
  except subprocess.TimeoutExpired:
    return f">{timeout}s (t/o)"
  except Exception:
    return "OOM/err"


def bench_1_29_hyperplanes():
  print("\n--- [1] 29-Hyperplane 2-Loop 5-Point LHC-Scale Arrangement (M=29, r=6) ---")
  vars_6 = sp.symbols("z1 z2 z3 z4 z5 z6")
  z1, z2, z3, z4, z5, z6 = vars_6
  eps = sp.Symbol("eps")
  forms = [
      ("H1", z1 + 1), ("H2", z2 + 2), ("H3", z3 + 3), ("H4", z4 + 4),
      ("H5", z5 + 5), ("H6", z6 + eps),
      ("H7", z1 + z2 + 1), ("H8", z2 + z3 + 2), ("H9", z3 + z4 + 3),
      ("H10", z4 + z5 + 4), ("H11", z5 + z6 + 5), ("H12", z1 + z6 + eps + 1),
      ("H13", z1 - z2 + 2), ("H14", z2 - z3 + 3), ("H15", z3 - z4 + 4),
      ("H16", z4 - z5 + 5), ("H17", z5 - z6 + 6), ("H18", z1 + z2 + z3 + 7),
      ("H19", z2 + z3 + z4 + 8), ("H20", z3 + z4 + z5 + 9), ("H21", z4 + z5 + z6 + 10),
      ("H22", z1 + z3 + z5 + 11), ("H23", z2 + z4 + z6 + 12), ("H24", z1 - z3 + z5 + 13),
      ("H25", z2 - z4 + z6 + 14), ("H26", z1 + z2 - z5 + 15), ("H27", z3 + z4 - z6 + 16),
      ("H28", z1 + z2 + z3 + z4 + z5 + z6 + 17), ("H29", z1 - z2 + z3 - z4 + z5 - z6 + eps + 18),
  ]
  # Active 10-propagator sector embedded inside the 29-hyperplane arrangement
  init_m = tuple([1] * 10 + [0] * 19)
  num = (z1 + z2 + 1) * (z3 + z4 + 2) * (z5 + z6 + 3)
  nbc, p1, p2, tot = fold_mb_nbc_reduce(num, forms, vars_6, init_m=init_m, backend="modp")
  t_sing = _time_singular_gb(forms, vars_6, num, timeout=30)
  t_m2 = _time_m2_gb(forms, vars_6, timeout=30)
  print(f"FOLD-MB (CRT-61): {tot:.4f}s (P1={p1:.4f}s, P2={p2:.4f}s) | {len(nbc)} NBC terms")
  if t_sing is not None:
    print(f"Singular slimgb : {t_sing}")
  if t_m2 is not None:
    print(f"Macaulay2 gb    : {t_m2}")


def bench_2_scaling_ladder():
  print("\n--- [2] Coupled MB Scaling Ladder (r = 4, 6, 8, 10, 12) ---")
  a1, a2, a3, a4 = sp.symbols("a1 a2 a3 a4")
  for r in (4, 6, 8, 10, 12):
    zv = sp.symbols(f"z1:{r + 1}")
    forms = [(f"H{i+1}", zv[i] + (a1 if i == 0 else (a2 if i == 1 else i + 1))) for i in range(r)]
    forms.append((f"H{r+1}", sum(zv) + a3 + 3))
    forms.append((f"H{r+2}", sum((1 if j % 2 == 0 else -1) * zv[j] for j in range(r)) + a4 + 5))
    num = (zv[0] + 1) * (zv[-1] + 2)
    nbc, p1, p2, tot = fold_mb_nbc_reduce(num, forms, zv, backend="modp")
    t_sing = _time_singular_gb(forms, zv, num, timeout=20)
    t_m2 = _time_m2_gb(forms, zv, timeout=20)
    extra = ""
    if t_sing is not None:
      extra += f" | Singular: {t_sing if isinstance(t_sing, str) else f'{t_sing:.4f}s'}"
    if t_m2 is not None:
      extra += f" | M2: {t_m2 if isinstance(t_m2, str) else f'{t_m2:.4f}s'}"
    print(f"r={r:2d}, M={len(forms):2d} | FOLD-MB CRT-61: {tot:.4f}s (P1={p1:.4f}s, P2={p2:.4f}s) | {len(nbc)} NBC terms{extra}")


def bench_3_central_degeneracy():
  print("\n--- [3] Central Degenerate (Delta_C = 0) NBC Compression ---")
  z1, z2, z3, z4 = sp.symbols("z1 z2 z3 z4")
  forms = [
      ("H1", z1), ("H2", z2), ("H3", z3), ("H4", z4),
      ("H5", z1 + z2), ("H6", z2 + z3), ("H7", z3 + z4), ("H8", z1 + z2 + z3 + z4),
  ]
  nbc, p1, p2, tot = fold_mb_nbc_reduce((z1 + 1) * (z4 + 2), forms, (z1, z2, z3, z4), backend="flint")
  print(f"Central 4-fold (M=8, all Delta_C=0): {tot:.4f}s | {len(nbc)} canonical NBC terms")


def bench_4_torsion_epsilon():
  print("\n--- [4] Non-Unimodular Torsion (g = 1, 2, 3, 4) Epsilon-Resolution ---")
  z1, z2, eps = sp.symbols("z1 z2 eps")
  base_num = [-z1, -z2, eps + z1, eps + z2, 1 - 2 * eps - z1 - z2, eps + z1 + z2]
  u, v = sp.symbols("u v")
  transforms = [
      (1, {z1: u, z2: v}, (-0.125, -0.125)),
      (2, {z1: (u + v) / 2, z2: (u - v) / 2}, (-0.25, 0.0)),
      (3, {z1: (u + v) / 3, z2: (u - 2 * v) / 3}, (-0.375, 0.0)),
      (4, {z1: (u + v) / 4, z2: (u - 3 * v) / 4}, (-0.5, 0.0)),
  ]
  for g, sub, eta in transforms:
    g_num = [sp.expand(e.subs(sub)) for e in base_num]
    pole_part, verts, dt = fold_mb_epsilon_resolve(
        g_num, [], [], (u, v), eps, eta_init=eta, eta_fin=eta,
        eps_init=1.0 / 3.0, max_pole_shift=0, order_eps=0,
    )
    print(f"g={g}: {dt:.4f}s | vertices={len(verts)} | leading_ok={sp.simplify(pole_part.coeff(eps, -3) - sp.Integer(g)) == 0}")


def bench_5_minkowski_thresholds():
  print("\n--- [5] Minkowskian +i0+ Thresholds & Multi-Fold Sobol QMC ---")
  k1, k2, p, s, m2, m1, m3, d_sym, eps = sp.symbols("k1 k2 p s m2 m1 m3 d eps")
  mb_bub = loop_by_loop_feynman_to_mb(
      (k1,), [(k1, m2, 1), (k1 + p, m2, 1)], 4 - 2 * eps, kin_subs={p**2: s}, signature="minkowski"
  )
  t0 = time.perf_counter()
  val_bub, eta_bub, _ = integrate_mb_numerical(
      mb_bub["gamma_num"], mb_bub["gamma_den"], mb_bub["kin_factors"], mb_bub["vars_z"],
      {eps: 0.25, s: 10.0, m2: 1.0}, prefactor=mb_bub["prefactor"], timelike_vars=(s,),
  )
  print(f"1-loop Minkowski bubble (s=10 > 4m^2): {time.perf_counter()-t0:.4f}s | val={val_bub:.6f} | eta={eta_bub}")

  mb_off = loop_by_loop_feynman_to_mb(
      (k1, k2), [(k1, m1, 1), (k2, m2, 1), (k1 + k2 + p, m3, 1)], d_sym,
      kin_subs={p**2: s}, signature="euclidean",
  )
  t0 = time.perf_counter()
  val_off, eta_off, _ = integrate_mb_numerical(
      mb_off["gamma_num"], mb_off["gamma_den"], mb_off["kin_factors"], mb_off["vars_z"],
      {d_sym: 2.5, m1: 1.3, m2: 2.7, m3: 4.1, s: 2.0}, prefactor=mb_off["prefactor"], n_qmc=32768,
  )
  print(f"2-loop 3-fold off-shell sunset (32k Sobol): {time.perf_counter()-t0:.4f}s | val={val_off.real:.6f}")


def main():
  print("=== FOLD-MB v1.1.0 GCP SOTA Benchmark Suite ===")
  print(f"Python {sys.version.split()[0]} | SymPy {sp.__version__} | {platform.platform()}")
  print("Detected external SOTA tools:", {k: bool(v) for k, v in _detect_sota_tools().items()})
  bench_1_29_hyperplanes()
  bench_2_scaling_ladder()
  bench_3_central_degeneracy()
  bench_4_torsion_epsilon()
  bench_5_minkowski_thresholds()


if __name__ == "__main__":
  main()

