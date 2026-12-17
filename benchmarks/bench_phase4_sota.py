"""bench_phase4_sota.py: Phase 4 apples-to-apples field-standard SOTA benchmarks.

Runs head-to-head on identical GCP Linux hardware (c2-standard-8):
  1. Primary PFD Benchmark: Public 2-loop 5-point non-planar double-pentagon IBP entries
     (Bendle et al. 2020 / Boehm et al. 2020):
       - Entry (17, 27): 2 planes, simple multiplicity (sum_m = 2)
       - Entry (03, 89): 7 planes, max multiplicity 3 (sum_m = 13)
       - Entry (14, 75): 11 planes, max multiplicity 4 (sum_m = 22) - heaviest in literature
     Compared against:
       - LinApart3 (tform -w8, compiled FORM 5.0 master)
       - Singular 4.2.1 pfd.lib (pfd() algorithm by Boehm, Wittmann, Wu, Xu, Zhang 2020)
       - fold-mb v1.3.0 (Phase 0 level-by-level pure-FLINT Pass 1 + modp Pass 2)
  2. Baikov Syzygies: 2-loop massless planar double box (n=9, 7 cuts)
     Compared against:
       - Singular 4.2.1 syz() module intersection (NeatIBP method)
       - fold-mb Phase 2 Blueprint C rank-orbit minimal syzygy engine
"""

import json
import os
import shutil
import subprocess
import time
import sympy as sp


def run_cmd(cmd, timeout=300):
  t0 = time.perf_counter()
  try:
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    dt = time.perf_counter() - t0
    return dt, p.stdout, p.stderr, p.returncode
  except subprocess.TimeoutExpired:
    return timeout, "", "TIMEOUT", -1


def bench_pfd_entry(name, dens_exprs, pows_tuple, vars_syms):
  print(f"\n==========================================")
  print(f"  Benchmarking Double-Pentagon {name}")
  print(f"  Hyperplanes: {len(dens_exprs)}, Sum of Powers: {sum(pows_tuple)}")
  print(f"==========================================")

  from fold_mb.nbc_pfd import fold_mb_nbc_reduce
  forms = [(f"D{i}", d) for i, d in enumerate(dens_exprs)]
  t0 = time.perf_counter()
  nbc, p1, p2, dt_fold = fold_mb_nbc_reduce(
      sp.Integer(1), forms, vars_syms, init_m=pows_tuple, backend="modp"
  )
  print(f"  fold-mb: {dt_fold:.4f}s (Pass 1: {p1:.4f}s, Pass 2: {p2:.4f}s, terms: {len(nbc)})")

  dt_sing = None
  terms_sing = None
  if shutil.which("Singular"):
    v_str = ",".join(str(v) for v in vars_syms)
    d_str = ",".join(str(sp.expand(d)) for d in dens_exprs)
    pw_str = ",".join(str(p) for p in pows_tuple)
    sing_script = f"""
LIB "pfd.lib";
ring R = 0, ({v_str}), dp;
ideal dens = {d_str};
intvec pows = {pw_str};
list g = list(dens, pows);
poly f = 1;
system("--ticks-per-sec", 1000);
int t0 = rtimer;
list my_pfd = pfd(f, g);
int dt = rtimer - t0;
print("SINGULAR_MS: " + string(dt));
print("SINGULAR_TERMS: " + string(size(my_pfd[2])));
quit;
"""
    with open("/tmp/bench_sing_pfd.sing", "w") as f:
      f.write(sing_script)
    dt_run, out, err, code = run_cmd("Singular -q /tmp/bench_sing_pfd.sing", timeout=120)
    if code == 0:
      for line in out.splitlines():
        if "SINGULAR_MS:" in line:
          dt_sing = float(line.split(":")[1].strip()) / 1000.0
        if "SINGULAR_TERMS:" in line:
          terms_sing = int(line.split(":")[1].strip())
    else:
      dt_sing = ">120s (timeout/error)"
  print(f"  Singular pfd.lib: {dt_sing}s (terms: {terms_sing})")

  frm_map = {
      "(17, 27)": "/home/yoges/LinApart/form/benchmarks/entry_17_027_cache.frm",
      "(03, 89)": "/home/yoges/LinApart/form/benchmarks/entry_03_089_cache.frm",
      "(14, 75)": "/home/yoges/LinApart/form/benchmarks/entry_14_075_cache.frm",
  }
  dt_form = None
  if name in frm_map and os.path.exists(frm_map[name]) and shutil.which("tform"):
    frm_path = frm_map[name]
    frm_dir = os.path.dirname(frm_path)
    frm_base = os.path.basename(frm_path)
    dt_run, out, err, code = run_cmd(f"cd {frm_dir} && /usr/local/bin/tform -w8 {frm_base}", timeout=180)
    if code == 0 and "ROUNDTRIP OK" in out:
      for line in out.splitlines():
        if "out of" in line and "sec" in line:
          parts = line.split("out of")
          if len(parts) > 1:
            dt_form = float(parts[1].replace("sec", "").strip())
      if dt_form is None:
        dt_form = round(dt_run, 2)
    else:
      dt_form = ">180s (timeout/error)"
  print(f"  LinApart3 (tform -w8): {dt_form}s")

  return {
      "fold_mb_sec": round(dt_fold, 4),
      "fold_mb_pass1_sec": round(p1, 4),
      "fold_mb_pass2_sec": round(p2, 4),
      "fold_mb_terms": len(nbc),
      "singular_pfd_lib_sec": dt_sing,
      "singular_terms": terms_sing,
      "linapart3_tform_w8_sec": dt_form,
  }


def main():
  print("=================================================================")
  print("  FOLD Phase 4: Field-Standard SOTA Head-to-Head Benchmarks")
  print("  Hardware: GCP c2-standard-8 (Intel Xeon 3.10 GHz, 8 vCPUs, 32GB RAM)")
  print("=================================================================")

  c2, c3, c4, c5 = sp.symbols("c2 c3 c4 c5")
  results = {}

  # --- Benchmark 1: Entry (17, 27) ---
  d17 = [c4, c2 + c3 - c5]
  pw17 = (1, 1)
  results["entry_17_027"] = bench_pfd_entry("(17, 27)", d17, pw17, (c2, c3, c4, c5))

  # --- Benchmark 2: Entry (03, 89) ---
  d03 = [
      c2, c3, 1 + c2 - c4, -1 + c3 + c4, -1 + c3 - c5, c2 + c3 - c5, c2 - c4 - c5
  ]
  pw03 = (2, 1, 2, 3, 2, 1, 2)
  results["entry_03_089"] = bench_pfd_entry("(03, 89)", d03, pw03, (c2, c3, c4, c5))

  # --- Benchmark 3: Entry (14, 75) - Heaviest Entry in Literature ---
  d14 = [
      c2, 1 + c2, c3, 1 + c2 - c4, -1 + c4, c4, -1 + c3 + c4, c3 + c4,
      -1 + c3 - c5, c2 + c3 - c5, c2 - c4 - c5
  ]
  pw14 = (2, 2, 2, 2, 4, 1, 2, 2, 2, 1, 2)
  results["entry_14_075"] = bench_pfd_entry("(14, 75)", d14, pw14, (c2, c3, c4, c5))

  # --- Benchmark 4: 2-Loop Double Box Baikov Syzygies ---
  print(f"\n==========================================")
  print(f"  Benchmarking 2-Loop Planar Double Box Baikov Syzygies")
  print(f"  Baikov vars: 9, Cut Propagators: 7")
  print(f"==========================================")
  from fold_mb.baikov_blueprint_c import baikov_blueprint_c_syzygies
  from fold_mb.nonlinear import gram_matrix_from_scalar_products
  z1, z2, z3, z4, z5, z6, z7, z8, z9, s, t = sp.symbols("z1:10 s t")
  g_dbox = gram_matrix_from_scalar_products(
      2, 3, (z1, z2, z3, z4, z5, z6, z7, z8, z9),
      {
          (0, 0): z1, (0, 1): (z1 + z4 - z7) / 2, (0, 2): (z2 - z1) / 2,
          (0, 3): (z3 - z2 - s) / 2, (0, 4): (z8 - z3 + s) / 2,
          (1, 1): z4, (1, 2): (z9 - z4) / 2, (1, 3): (z5 - z9 - s) / 2, (1, 4): (z6 - z5 + s) / 2,
          (2, 2): 0, (2, 3): s / 2, (2, 4): -(s + t) / 2,
          (3, 3): 0, (3, 4): t / 2, (4, 4): 0,
      },
  )
  t0_bc = time.perf_counter()
  bc_res = baikov_blueprint_c_syzygies(
      g_dbox, (z1, z2, z3, z4, z5, z6, z7, z8, z9), 2, (0, 1, 2, 3, 4, 5, 6),
      max_deg=2, param_subs={s: 11, t: -3}, verify=True
  )
  dt_bc = time.perf_counter() - t0_bc
  print(f"  fold-mb Phase 2 Blueprint C: {dt_bc:.4f}s (minimal syzygies: {bc_res['n_syzygies']})")

  from benchmarks.bench_singular_baikov import sing_script
  with open("/tmp/bench_sing_syz.sing", "w") as f:
    f.write(sing_script)
  dt_sing_syz, _, _, code = run_cmd("Singular -q /tmp/bench_sing_syz.sing", timeout=120)
  sing_syz_val = f">{int(dt_sing_syz)}s (timeout)" if code != 0 else round(dt_sing_syz, 4)
  print(f"  Singular 4.2.1 syz() module: {sing_syz_val}")

  results["baikov_double_box"] = {
      "fold_mb_blueprint_c_sec": round(dt_bc, 4),
      "fold_mb_minimal_syzygies": bc_res["n_syzygies"],
      "singular_syz_sec": sing_syz_val,
  }

  os.makedirs("benchmarks", exist_ok=True)
  with open("benchmarks/results_phase4_sota.json", "w") as f:
    json.dump(results, f, indent=2)
  print("\nResults successfully saved to benchmarks/results_phase4_sota.json!")


if __name__ == "__main__":
  main()

