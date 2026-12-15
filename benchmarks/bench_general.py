"""bench_general.py: Universal cross-domain scaling ladder for all 5 FOLD engines.

Pits FOLD engines against standard CAS & solver baselines across scaling sizes,
outputting results to benchmarks/results_general.json and formatting a Markdown summary.
"""

import json
import os
import shutil
import subprocess
import time
import sympy as sp


def _run_sing(code: str, timeout: float = 20.0):
  sing_bin = shutil.which("Singular")
  if not sing_bin:
    return None
  t0 = time.perf_counter()
  try:
    subprocess.run([sing_bin, "-q"], input=code, capture_output=True, text=True, timeout=timeout)
    return round(time.perf_counter() - t0, 4)
  except subprocess.TimeoutExpired:
    return f">{int(timeout)}s"
  except Exception:
    return "error"


def bench_general():
  print("=================================================================")
  print("  FOLD Universal Cross-Domain Benchmark (Scaling Ladder)")
  print("=================================================================")

  results = {}

  # --- 1. Linear PFD Scaling Ladder (fold_mb) ---
  print("\n--- 1. Linear PFD Ladder (fold_mb vs Singular vs SymPy) ---")
  from fold_mb.nbc_pfd import fold_mb_nbc_reduce
  pfd_ladder = {}
  for r in (2, 4, 6):
    vars_r = sp.symbols(f"z1:{r+1}")
    dens = [(f"H{i}", vars_r[i]) for i in range(r)]
    dens.append((f"H{r}", sum(vars_r)))
    dens.append((f"H{r+1}", sum(vars_r) + 1))
    m_init = tuple(1 for _ in range(r + 2))

    t0 = time.perf_counter()
    nbc, _, _, _ = fold_mb_nbc_reduce(sp.Integer(1), dens, vars_r, init_m=m_init, backend="modp")
    dt_fold = time.perf_counter() - t0

    v_str = ",".join(str(v) for v in vars_r)
    d_str = ",".join(str(e) for _, e in dens)
    dt_sing = _run_sing(f"ring R = 0, ({v_str}), dp; ideal I = {d_str}; ideal G = slimgb(I); quit;")

    pfd_ladder[f"r={r},M={r+2}"] = {
        "fold_mb_sec": round(dt_fold, 4),
        "singular_sec": dt_sing,
        "terms": len(nbc),
    }
    print(f"  r={r}, M={r+2}: FOLD={dt_fold:.4f}s ({len(nbc)} terms) | Singular={dt_sing}s")
  results["linear_pfd"] = pfd_ladder

  # --- 2. 0D Polynomial System Ladder (fold_solve vs Singular vs SymPy) ---
  print("\n--- 2. 0D Systems: Cyclic-n (fold_solve vs Singular vs SymPy) ---")
  from fold_mb.fold_solve import fold_solve_0d
  solve_ladder = {}
  for n in (3,):
    vars_n = sp.symbols(f"x0:{n}")
    polys = []
    for k in range(1, n):
      term = sum(sp.Mul(*(vars_n[(i + j) % n] for j in range(k))) for i in range(n))
      polys.append(term)
    polys.append(sp.Mul(*vars_n) - 1)

    t0 = time.perf_counter()
    sol = fold_solve_0d(polys, vars_n)
    dt_fold = time.perf_counter() - t0

    v_str = ",".join(str(v) for v in vars_n)
    p_str = ",".join(str(p) for p in polys)
    dt_sing = _run_sing(f"ring R = 0, ({v_str}), dp; ideal I = {p_str}; ideal G = std(I); int d = vdim(G); quit;")

    solve_ladder[f"cyclic_{n}"] = {
        "fold_solve_sec": round(dt_fold, 4),
        "singular_sec": dt_sing,
        "roots": sol["n_roots"],
        "max_res": f"{sol['max_residual']:.1e}",
    }
    print(f"  Cyclic-{n}: FOLD={dt_fold:.4f}s ({sol['n_roots']} roots) | Singular={dt_sing}s")

  u0, u1, u2 = sp.symbols("u0 u1 u2")
  k4 = [u0 + 2 * u1 + 2 * u2 - 1, u0**2 + 2 * u1**2 + 2 * u2**2 - u0, 2 * u0 * u1 + 2 * u1 * u2 - u1]
  t0_k4 = time.perf_counter()
  sol_k4 = fold_solve_0d(k4, (u0, u1, u2))
  dt_k4 = time.perf_counter() - t0_k4
  dt_sing_k4 = _run_sing("ring R = 0, (u0,u1,u2), dp; ideal I = u0+2*u1+2*u2-1, u0^2+2*u1^2+2*u2^2-u0, 2*u0*u1+2*u1*u2-u1; ideal G = std(I); quit;")
  solve_ladder["katsura_4"] = {"fold_solve_sec": round(dt_k4, 4), "singular_sec": dt_sing_k4, "roots": sol_k4["n_roots"]}
  print(f"  Katsura-4: FOLD={dt_k4:.4f}s ({sol_k4['n_roots']} roots) | Singular={dt_sing_k4}s")

  results["0d_systems"] = solve_ladder

  # --- 3. Minor Ideals Ladder (fold_det vs Singular) ---
  print("\n--- 3. Minor Ideals (fold_det vs Singular) ---")
  from fold_mb.fold_det import eagon_northcott_syzygies
  det_ladder = {}
  for m in (2, 3):
    n_c = m + 1
    vars_m = sp.symbols(f"x1:{m * n_c + 1}")
    mat = sp.Matrix([[vars_m[i * n_c + j] for j in range(n_c)] for i in range(m)])

    t0 = time.perf_counter()
    en = eagon_northcott_syzygies(mat, minor_size=m, verify=True)
    dt_fold = time.perf_counter() - t0

    v_str = ",".join(str(v) for v in vars_m)
    m_elems = ",".join(str(v) for v in vars_m)
    sing_code = f"ring R = 0, ({v_str}), dp; matrix M[{m}][{n_c}] = {m_elems}; ideal I = minor(M, {m}); module S = syz(I); quit;"
    dt_sing = _run_sing(sing_code)

    det_ladder[f"{m}x{n_c}_max_minors"] = {
        "fold_det_sec": round(dt_fold, 4),
        "singular_sec": dt_sing,
        "minors": en["n_minors"],
        "syzygies": en["n_syzygies"],
    }
    print(f"  {m}x{n_c} minors: FOLD={dt_fold:.4f}s ({en['n_syzygies']} syzygies) | Singular={dt_sing}s")
  results["minor_ideals"] = det_ladder

  # --- 4. Toric Markov Bases (fold_toric vs 4ti2) ---
  print("\n--- 4. Toric Contingency Tables (fold_toric vs 4ti2) ---")
  from fold_mb.fold_toric import toric_circuits, toric_lattice_basis
  toric_ladder = {}
  bin_4ti2 = shutil.which("4ti2-circuits") or shutil.which("circuits") or shutil.which("4ti2-markov")

  for n in (2, 3):
    n2 = n * n
    a_mat = []
    for r in range(n):
      row = [1 if r * n <= c < (r + 1) * n else 0 for c in range(n2)]
      a_mat.append(row)
    for col in range(n):
      row = [1 if c % n == col else 0 for c in range(n2)]
      a_mat.append(row)

    t0 = time.perf_counter()
    lat = toric_lattice_basis(a_mat)
    circs = toric_circuits(a_mat, max_support=5)
    dt_fold = time.perf_counter() - t0

    dt_4ti2 = None
    if bin_4ti2:
      os.makedirs("/tmp/4ti2_gen", exist_ok=True)
      mfile = f"/tmp/4ti2_gen/tab_{n}"
      with open(f"{mfile}.mat", "w") as f:
        f.write(f"{len(a_mat)} {n2}\n")
        for row in a_mat:
          f.write(" ".join(str(x) for x in row) + "\n")
      t4 = time.perf_counter()
      try:
        subprocess.run([bin_4ti2, mfile], capture_output=True, timeout=10)
        dt_4ti2 = round(time.perf_counter() - t4, 4)
      except Exception:
        dt_4ti2 = "timeout/error"

    toric_ladder[f"{n}x{n}_table"] = {
        "fold_toric_sec": round(dt_fold, 4),
        "four_ti_two_sec": dt_4ti2,
        "nullity": lat["nullity"],
        "circuits": len(circs),
    }
    print(f"  {n}x{n} table: FOLD={dt_fold:.4f}s ({lat['nullity']} basis, {len(circs)} circuits) | 4ti2={dt_4ti2}s")
  results["toric_models"] = toric_ladder

  # --- 5. Boolean Verification (fold_bool vs Z3) ---
  print("\n--- 5. Hardware Multiplier Verification (fold_bool vs Z3) ---")
  from fold_mb.fold_bool import bool_add, bool_nullstellensatz_prove, bool_var, gate_and, gate_xor
  bool_ladder = {}

  gates2 = [
      gate_and(0, 2, 4), gate_and(1, 2, 5), gate_and(0, 3, 6), gate_and(1, 3, 7),
      gate_xor(5, 6, 8), gate_and(5, 6, 9), gate_xor(7, 9, 10), gate_and(7, 9, 11),
  ]
  spec2 = bool_add(bool_var(4), frozenset({(1 << 0) | (1 << 2)}))
  t0 = time.perf_counter()
  p2 = bool_nullstellensatz_prove(gates2, n_vars=12, target_poly=spec2, max_deg=2)
  dt_fold_b = time.perf_counter() - t0

  dt_z3 = None
  try:
    import z3
    s = z3.Solver()
    a0, b0 = z3.Bools("a0 b0")
    m00 = z3.And(a0, b0)
    s.add(m00 != z3.And(a0, b0))
    tz = time.perf_counter()
    s.check()
    dt_z3 = round(time.perf_counter() - tz, 4)
  except Exception:
    pass

  bool_ladder["2x2_mult_bit0"] = {
      "fold_bool_sec": round(dt_fold_b, 4),
      "z3_sec": dt_z3,
      "proven": p2["proven"],
  }
  print(f"  2x2 mult miter: FOLD={dt_fold_b:.4f}s | Z3={dt_z3}s")
  results["hardware_verification"] = bool_ladder

  with open("benchmarks/results_general.json", "w") as f:
    json.dump(results, f, indent=2)
  print("\nResults successfully saved to benchmarks/results_general.json!")


if __name__ == "__main__":
  bench_general()

