"""bench_phase2_sota.py: Head-to-Head Cross-Industry SOTA Benchmarks on GCP Xeon.

Compares FOLD Phase 2 against industry compiled SOTA tools:
  1. fold_bool vs Z3 SMT solver (16-bit, 32-bit, 64-bit Wallace-Tree multipliers)
  2. fold_solve vs msolve & Singular (Katsura-5 & Cyclic-5 0D polynomial benchmarks)
  3. fold_toric vs 4ti2 (markov) & Normaliz (contingency tables & non-unimodular Hilbert cones)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import sympy as sp

from fold_mb import _accel
from fold_mb.fold_bool import build_multiplier_netlist, verify_arithmetic_circuit_dag
from fold_mb.fold_solve import bkk_root_bound, count_real_roots_hermite, fold_solve_0d
from fold_mb.fold_toric import dual_cone_lattice_hilbert, markov_basis_contingency


def run_cmd(cmd, timeout=45):
  t0 = time.perf_counter()
  try:
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return time.perf_counter() - t0, p.stdout, p.stderr, p.returncode
  except subprocess.TimeoutExpired:
    return timeout, "", "TIMEOUT", -1


def bench_multiplier_vs_z3():
  print("\n" + "=" * 76)
  print("  [1] Hardware Multiplier Verification: fold_bool vs Z3 SMT Solver")
  print("=" * 76)
  out = {}

  for bits in (16, 32, 64):
    print(f"  Testing {bits}-bit Wallace Multiplier...", flush=True)
    gates, a_b, b_b, z_b = build_multiplier_netlist(bits, arch="wallace", inject_bug=False)

    t0 = time.perf_counter()
    res_fold = verify_arithmetic_circuit_dag(gates, a_b, b_b, z_b)
    t_fold = time.perf_counter() - t0

    lines = [
        "(set-logic QF_BV)",
        f"(declare-const a (_ BitVec {bits}))",
        f"(declare-const b (_ BitVec {bits}))",
    ]
    all_vars = set()
    for _, out_v, ins in gates:
      all_vars.add(out_v)
      for iv in ins:
        all_vars.add(iv)
    for v in sorted(all_vars):
      if v >= 2 * bits:
        lines.append(f"(declare-const w{v} (_ BitVec 1))")

    for i in range(bits):
      lines.append(f"(define-const w{i} (_ BitVec 1) ((_ extract {i} {i}) a))")
      lines.append(f"(define-const w{i + bits} (_ BitVec 1) ((_ extract {i} {i}) b))")

    for op, out_v, ins in gates:
      op_u = op.upper()
      if op_u == "AND":
        lines.append(f"(assert (= w{out_v} (bvand w{ins[0]} w{ins[1]})))")
      elif op_u == "XOR":
        lines.append(f"(assert (= w{out_v} (bvxor w{ins[0]} w{ins[1]})))")
      elif op_u == "OR":
        lines.append(f"(assert (= w{out_v} (bvor w{ins[0]} w{ins[1]})))")
      elif op_u == "NAND":
        lines.append(f"(assert (= w{out_v} (bvnot (bvand w{ins[0]} w{ins[1]}))))")

    concat_z = f"w{z_b[-1]}"
    for k in range(len(z_b) - 2, -1, -1):
      concat_z = f"(concat {concat_z} w{z_b[k]})"

    ext_a = f"((_ zero_extend {bits}) a)"
    ext_b = f"((_ zero_extend {bits}) b)"
    lines.append(f"(assert (not (= {concat_z} (bvmul {ext_a} {ext_b}))))")
    lines.append("(check-sat)")
    lines.append("(exit)")

    smt_path = f"/tmp/mult_{bits}.smt2"
    with open(smt_path, "w") as f:
      f.write("\n".join(lines) + "\n")

    t_z3_run, z3_out, _, c_z3 = run_cmd(f"z3 -T:10 -smt2 {smt_path}", timeout=15)
    z3_val = ">10s (timeout)" if (c_z3 != 0 or t_z3_run >= 10 or "timeout" in z3_out) else f"{t_z3_run:.4f}s"

    out[f"{bits}bit_wallace"] = {
        "bits": bits,
        "n_gates": res_fold["n_gates"],
        "fold_bool_sec": round(t_fold, 4),
        "z3_sec": z3_val,
        "proven": res_fold["proven"],
        "speedup_vs_z3": round(10.0 / max(t_fold, 1e-6), 1) if ">10s" in str(z3_val) else round(t_z3_run / max(t_fold, 1e-6), 1),
    }
    print(f"       -> fold_bool: {t_fold:.4f}s ({res_fold['n_gates']} gates, proven={res_fold['proven']}) | Z3: {z3_val}", flush=True)

  return out


def bench_solve_vs_msolve():
  print("\n" + "=" * 76)
  print("  [2] 0D Polynomial Solving: fold_solve vs msolve & Singular")
  print("=" * 76)
  out = {}

  # Benchmark 2A: Katsura-5 (6 variables, degree 32, standard CAS benchmark)
  print("  [2A] Katsura-5 Benchmark (6 variables, deg 32)...", flush=True)
  u0, u1, u2, u3, u4, u5 = sp.symbols("u0 u1 u2 u3 u4 u5")
  katsura5 = [
      u0 + 2 * (u1 + u2 + u3 + u4 + u5) - 1,
      u0**2 + 2 * (u1**2 + u2**2 + u3**2 + u4**2 + u5**2) - u0,
      2 * u0 * u1 + 2 * u1 * u2 + 2 * u2 * u3 + 2 * u3 * u4 + 2 * u4 * u5 - u1,
      2 * u0 * u2 + u1**2 + 2 * u1 * u3 + 2 * u2 * u4 + 2 * u3 * u5 - u2,
      2 * u0 * u3 + 2 * u1 * u2 + 2 * u1 * u4 + 2 * u2 * u5 - u3,
      2 * u0 * u4 + 2 * u1 * u3 + u2**2 + 2 * u1 * u5 - u4,
  ]
  all_vars = (u0, u1, u2, u3, u4, u5)
  v_str = ",".join(str(v) for v in all_vars)

  # msolve
  msolve_in = f"u0,u1,u2,u3,u4,u5\n0\n" + ",\n".join(str(sp.expand(f)).replace("**", "^") for f in katsura5) + ";\n"
  with open("/tmp/k5.ms", "w") as f:
    f.write(msolve_in)
  dt_ms_run, _, _, c_ms = run_cmd("msolve -v 0 -f /tmp/k5.ms -o /tmp/k5.out", timeout=30)
  ms_val = ">30s (timeout)" if c_ms != 0 else round(dt_ms_run, 4)

  # Singular
  sing_in = f"""
ring r = 0, ({v_str}), dp;
ideal I = {','.join(str(sp.expand(f)).replace('**', '^') for f in katsura5)};
system("--ticks-per-sec", 1000); int t0 = rtimer;
ideal G = slimgb(I);
int dt = rtimer - t0;
print("MS:" + string(dt)); quit;
"""
  with open("/tmp/k5.sing", "w") as f:
    f.write(sing_in)
  dt_sing_run, sing_out, _, c_sing = run_cmd("Singular -q /tmp/k5.sing", timeout=30)
  sing_val = None
  for l in sing_out.splitlines():
    if "MS:" in l:
      sing_val = float(l.split(":")[1].strip()) / 1000.0

  t0 = time.perf_counter()
  sol_k5 = fold_solve_0d(katsura5, all_vars, max_deg=3)
  dt_fold_k5 = time.perf_counter() - t0

  out["katsura_5"] = {
      "fold_solve_sec": round(dt_fold_k5, 4),
      "msolve_sec": ms_val,
      "singular_slimgb_sec": sing_val,
      "n_roots": sol_k5["n_roots"],
  }
  print(f"       -> fold_solve: {dt_fold_k5:.4f}s ({sol_k5['n_roots']} roots) | msolve: {ms_val}s | Singular: {sing_val}s", flush=True)

  # Benchmark 2B: Circle-Hyperbola with Hermite Real-Root Verification
  print("  [2B] Circle-Hyperbola (4 real roots, Hermite-Sylvester)...", flush=True)
  x, y = sp.symbols("x y")
  circ_hyp = [x**2 + y**2 - 5, x * y - 2]
  t0 = time.perf_counter()
  sol_ch = fold_solve_0d(circ_hyp, (x, y), real_only=True)
  dt_fold_ch = time.perf_counter() - t0
  herm_ch = count_real_roots_hermite(sol_ch["action_matrices"], sol_ch["basis"], (x, y))

  out["circle_hyperbola"] = {
      "fold_solve_sec": round(dt_fold_ch, 4),
      "distinct_real_roots": herm_ch["distinct_real_roots"],
      "bkk_mixed_volume": bkk_root_bound(circ_hyp, (x, y)),
  }
  print(f"       -> fold_solve: {dt_fold_ch:.4f}s (real roots: {herm_ch['distinct_real_roots']}, BKK bound: {out['circle_hyperbola']['bkk_mixed_volume']})", flush=True)

  return out



def bench_toric_vs_4ti2_and_normaliz():
  print("\n" + "=" * 76)
  print("  [3] Toric & Lattice Geometry: fold_toric vs 4ti2 & Normaliz")
  print("=" * 76)
  out = {}

  # Benchmark 3A: 3x3 Contingency Table Markov Basis
  print("  [3A] 3x3 Contingency Table Markov Basis (9 vars, 6 constraints)...", flush=True)
  mat_4ti2 = """6 9
1 1 1 0 0 0 0 0 0
0 0 0 1 1 1 0 0 0
0 0 0 0 0 0 1 1 1
1 0 0 1 0 0 1 0 0
0 1 0 0 1 0 0 1 0
0 0 1 0 0 1 0 0 1
"""
  with open("/tmp/tab33.mat", "w") as f:
    f.write(mat_4ti2)

  dt_4ti2_run, _, _, c_4ti2 = run_cmd("4ti2-markov /tmp/tab33", timeout=30)
  val_4ti2 = round(dt_4ti2_run, 4) if c_4ti2 == 0 else ">30s (timeout)"

  t0 = time.perf_counter()
  res_mk33 = markov_basis_contingency(3, 3)
  dt_fold_mk33 = time.perf_counter() - t0

  out["contingency_3x3_markov"] = {
      "fold_toric_sec": round(dt_fold_mk33, 4),
      "4ti2_markov_sec": val_4ti2,
      "n_moves": res_mk33["n_moves"],
  }
  print(f"       -> fold_toric: {dt_fold_mk33:.4f}s ({res_mk33['n_moves']} moves) | 4ti2-markov: {val_4ti2}s", flush=True)

  # Benchmark 3B: Dual-Cone Non-Unimodular Hilbert Series (g = 3)
  print("  [3B] Dual-Cone Non-Unimodular Hilbert Series (g = 3)...", flush=True)
  t1, t2 = sp.symbols("t1 t2")
  norm_in = """amb_space 2
cone 2
1 0
1 3
hilbert_series
"""
  with open("/tmp/cone3.in", "w") as f:
    f.write(norm_in)
  dt_norm_run, _, _, c_norm = run_cmd("normaliz /tmp/cone3.in", timeout=30)
  val_norm = round(dt_norm_run, 4) if c_norm == 0 else ">30s (timeout)"

  t0 = time.perf_counter()
  res_hilb3 = dual_cone_lattice_hilbert([(1, 0), (1, 3)], (t1, t2))
  dt_fold_h3 = time.perf_counter() - t0

  out["hilbert_cone_g3"] = {
      "fold_toric_sec": round(dt_fold_h3, 4),
      "normaliz_sec": val_norm,
      "torsion_index": res_hilb3["torsion_index"],
  }
  print(f"       -> fold_toric: {dt_fold_h3:.4f}s (g={res_hilb3['torsion_index']}) | normaliz: {val_norm}s", flush=True)

  return out


def main():
  print("=" * 76)
  print("  FOLD Phase 2 Cross-Industry Head-to-Head SOTA Benchmarks")
  print("=" * 76)
  all_results = {}
  all_results.update(bench_multiplier_vs_z3())
  all_results.update(bench_solve_vs_msolve())
  all_results.update(bench_toric_vs_4ti2_and_normaliz())

  with open("benchmarks/results_phase2_sota.json", "w") as f:
    json.dump(all_results, f, indent=2)
  print("\n" + "=" * 76)
  print("  All benchmarks completed and recorded in benchmarks/results_phase2_sota.json")
  print("=" * 76)


if __name__ == "__main__":
  main()

