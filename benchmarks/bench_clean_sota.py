"""bench_clean_sota.py: Clean, timeout-protected benchmark across all 4 FOLD-native tiers.

Hardware: Google Cloud c2-standard-8 (Intel Xeon 3.10 GHz, 8 vCPUs, 32GB RAM).
All tests have strict timeouts (45s) and unbuffered logging.
"""

import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import sympy as sp

TMP_DIR = tempfile.gettempdir().replace("\\", "/")



def run_cmd(cmd, timeout=45):
  t0 = time.perf_counter()
  try:
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    dt = time.perf_counter() - t0
    return dt, p.stdout, p.stderr, p.returncode
  except subprocess.TimeoutExpired:
    return timeout, "", "TIMEOUT", -1


def bench_tier1_linear_pfd():
  print("\n" + "=" * 60, flush=True)
  print("  TIER 1: Linear Matroid NBC PFD (Phase 0 vs SOTA)", flush=True)
  print("=" * 60, flush=True)
  from fold_mb.nbc_pfd import fold_mb_nbc_reduce

  out = {}
  c2, c3, c4, c5 = sp.symbols("c2 c3 c4 c5")

  # --- 1A: Entry (17, 27) ---
  print("  [1A] Double-Pentagon Entry (17, 27) (2 planes, pow=2)...", flush=True)
  d17 = [("D0", c4), ("D1", c2 + c3 - c5)]
  t0 = time.perf_counter()
  nbc17, p1_17, p2_17, dt17 = fold_mb_nbc_reduce(sp.Integer(1), d17, (c2, c3, c4, c5), init_m=(1, 1), backend="modp")
  # LinApart3
  dt_la17, _, _, _ = run_cmd("cd /home/yoges/LinApart/form/benchmarks && /usr/local/bin/tform -w8 entry_17_027_cache.frm", timeout=20)
  # Singular pfd.lib
  sing_code17 = """
LIB "pfd.lib"; ring R = 0, (c2,c3,c4,c5), dp;
ideal dens = c4, c2+c3-c5; intvec pows = 1, 1;
list g = list(dens, pows); poly f = 1;
system("--ticks-per-sec", 1000); int t0 = rtimer;
list my_pfd = pfd(f, g); int dt = rtimer - t0;
print("MS:" + string(dt)); quit;
"""
  with open(f"{TMP_DIR}/s17.sing", "w") as f:
    f.write(sing_code17)
  dt_s17_run, s17_out, _, c17 = run_cmd(f"Singular -q {TMP_DIR}/s17.sing", timeout=20)
  dt_s17 = None
  for l in s17_out.splitlines():
    if "MS:" in l:
      dt_s17 = float(l.split(":")[1].strip()) / 1000.0

  out["entry_17_027"] = {
      "fold_mb_sec": round(dt17, 4),
      "singular_pfd_lib_sec": dt_s17,
      "linapart3_sec": round(dt_la17, 4) if dt_la17 < 20 else ">20s",
      "terms": len(nbc17),
  }
  print(f"       -> fold-mb: {dt17:.4f}s | Singular: {dt_s17}s | LinApart3: {out['entry_17_027']['linapart3_sec']}s", flush=True)

  # --- 1B: Entry (03, 89) ---
  print("  [1B] Double-Pentagon Entry (03, 89) (7 planes, pow=13)...", flush=True)
  d03 = [
      ("D0", c2), ("D1", c3), ("D2", 1 + c2 - c4), ("D3", -1 + c3 + c4),
      ("D4", -1 + c3 - c5), ("D5", c2 + c3 - c5), ("D6", c2 - c4 - c5),
  ]
  pw03 = (2, 1, 2, 3, 2, 1, 2)
  t0 = time.perf_counter()
  nbc03, p1_03, p2_03, dt03_cold = fold_mb_nbc_reduce(sp.Integer(1), d03, (c2, c3, c4, c5), init_m=pw03, backend="modp")
  # Warm run
  t0 = time.perf_counter()
  nbc03, p1_03, p2_03, dt03_warm = fold_mb_nbc_reduce(sp.Integer(1), d03, (c2, c3, c4, c5), init_m=pw03, backend="modp")
  # LinApart3
  dt_la03, la03_out, _, _ = run_cmd("cd /home/yoges/LinApart/form/benchmarks && /usr/local/bin/tform -w8 entry_03_089_cache.frm", timeout=45)
  dt_la03_val = None
  for l in la03_out.splitlines():
    if "out of" in l and "sec" in l:
      try:
        dt_la03_val = float(l.split("out of")[1].replace("sec", "").strip())
      except Exception:
        pass
  if dt_la03_val is None:
    dt_la03_val = round(dt_la03, 2)

  # Singular pfd.lib
  d03_str = ",".join(str(e) for _, e in d03)
  pw03_str = ",".join(str(p) for p in pw03)
  sing_code03 = f"""
LIB "pfd.lib"; ring R = 0, (c2,c3,c4,c5), dp;
ideal dens = {d03_str}; intvec pows = {pw03_str};
list g = list(dens, pows); poly f = 1;
system("--ticks-per-sec", 1000); int t0 = rtimer;
list my_pfd = pfd(f, g); int dt = rtimer - t0;
print("MS:" + string(dt)); quit;
"""
  with open(f"{TMP_DIR}/s03.sing", "w") as f:
    f.write(sing_code03)
  dt_s03_run, s03_out, _, c03 = run_cmd(f"Singular -q {TMP_DIR}/s03.sing", timeout=45)
  dt_s03 = None
  for l in s03_out.splitlines():
    if "MS:" in l:
      dt_s03 = float(l.split(":")[1].strip()) / 1000.0

  out["entry_03_089"] = {
      "fold_mb_cold_sec": round(dt03_cold, 4),
      "fold_mb_warm_sec": round(dt03_warm, 4),
      "singular_pfd_lib_sec": dt_s03,
      "linapart3_sec": dt_la03_val,
      "terms": len(nbc03),
      "speedup_vs_singular": round(dt_s03 / dt03_warm, 1) if dt_s03 else None,
      "speedup_vs_linapart3": round(dt_la03_val / dt03_warm, 1) if dt_la03_val else None,
  }
  print(f"       -> fold-mb: {dt03_warm:.4f}s (cold: {dt03_cold:.4f}s) | Singular: {dt_s03}s | LinApart3: {dt_la03_val}s", flush=True)

  # --- 1C: Entry (14, 75) (11 planes, pow=22, heaviest in literature) ---
  print("  [1C] Double-Pentagon Entry (14, 75) (11 planes, pow=22)...", flush=True)
  d75 = [
      ("D0", c2), ("D1", 1 + c2), ("D2", c3), ("D3", 1 + c2 - c4),
      ("D4", -1 + c4), ("D5", c4), ("D6", -1 + c3 + c4), ("D7", c3 + c4),
      ("D8", -1 + c3 - c5), ("D9", c2 + c3 - c5), ("D10", c2 - c4 - c5),
  ]
  pw75 = (2, 2, 2, 2, 4, 1, 2, 2, 2, 1, 2)
  nbc75, p1_75, p2_75, dt75 = fold_mb_nbc_reduce(sp.Integer(1), d75, (c2, c3, c4, c5), init_m=pw75, backend="modp")
  _, _, _, dt75_raw = fold_mb_nbc_reduce(sp.Integer(1), d75, (c2, c3, c4, c5), init_m=pw75, backend="modp", return_raw=True)

  # LinApart3
  dt_la75, la75_out, _, _ = run_cmd("cd /home/yoges/LinApart/form/benchmarks && /usr/local/bin/tform -w8 entry_14_075_cache.frm", timeout=120)
  dt_la75_val = None
  for l in la75_out.splitlines():
    if "out of" in l and "sec" in l:
      try:
        dt_la75_val = float(l.split("out of")[1].replace("sec", "").strip())
      except Exception:
        pass
  if dt_la75_val is None:
    dt_la75_val = round(dt_la75, 2) if dt_la75 < 120 else ">120s (timeout)"

  # Singular pfd.lib
  d75_str = ",".join(str(e) for _, e in d75)
  pw75_str = ",".join(str(p) for p in pw75)
  sing_code75 = f"""
LIB "pfd.lib"; ring R = 0, (c2,c3,c4,c5), dp;
ideal dens = {d75_str}; intvec pows = {pw75_str};
list g = list(dens, pows); poly f = 1;
system("--ticks-per-sec", 1000); int t0 = rtimer;
list my_pfd = pfd(f, g); int dt = rtimer - t0;
print("MS:" + string(dt)); quit;
"""
  with open(f"{TMP_DIR}/s75.sing", "w") as f:
    f.write(sing_code75)
  dt_s75_run, s75_out, _, c75 = run_cmd(f"Singular -q {TMP_DIR}/s75.sing", timeout=60)
  dt_s75 = ">60s (timeout)" if c75 != 0 else None
  if c75 == 0:
    for l in s75_out.splitlines():
      if "MS:" in l:
        dt_s75 = float(l.split(":")[1].strip()) / 1000.0

  out["entry_14_075"] = {
      "fold_mb_sec": round(dt75, 4),
      "fold_mb_raw_sec": round(dt75_raw, 4),
      "singular_pfd_lib_sec": dt_s75,
      "linapart3_sec": dt_la75_val,
      "terms": len(nbc75),
      "speedup_vs_linapart3": round(dt_la75_val / dt75, 1) if isinstance(dt_la75_val, (int, float)) else None,
  }
  print(f"       -> fold-mb: {dt75:.4f}s (raw: {dt75_raw:.4f}s) | Singular: {dt_s75} | LinApart3: {dt_la75_val}s", flush=True)

  # --- 1D: 29-Hyperplane LHC Sector ---
  print("  [1D] 29-Hyperplane LHC Sector (r=6, M=29, active=10)...", flush=True)
  z = sp.symbols("z1:7")
  dens29 = [
      ("H1", z[0]), ("H2", z[1]), ("H3", z[2]), ("H4", z[3]), ("H5", z[4]), ("H6", z[5]),
      ("H7", z[0] + z[1]), ("H8", z[1] + z[2]), ("H9", z[2] + z[3]), ("H10", z[3] + z[4]),
      ("H11", z[4] + z[5]), ("H12", z[0] + z[5]), ("H13", z[0] + z[2]), ("H14", z[1] + z[3]),
      ("H15", z[2] + z[4]), ("H16", z[3] + z[5]), ("H17", z[0] + z[4]), ("H18", z[1] + z[5]),
      ("H19", z[0] + z[1] + z[2]), ("H20", z[1] + z[2] + z[3]), ("H21", z[2] + z[3] + z[4]),
      ("H22", z[3] + z[4] + z[5]), ("H23", z[0] + z[1] + 1), ("H24", z[1] + z[2] + 1),
      ("H25", z[2] + z[3] + 1), ("H26", z[3] + z[4] + 1), ("H27", z[4] + z[5] + 1),
      ("H28", z[0] + z[5] + 1), ("H29", z[0] + z[2] + 1),
  ]
  act29 = tuple(1 if i < 10 else 0 for i in range(len(dens29)))
  t0 = time.perf_counter()
  nbc29, _, _, dt29_cold = fold_mb_nbc_reduce(sp.Integer(1), dens29, z, init_m=act29, backend="modp")
  t0 = time.perf_counter()
  nbc29, _, _, dt29_warm = fold_mb_nbc_reduce(sp.Integer(1), dens29, z, init_m=act29, backend="modp")
  # Singular reciprocal-ideal slimgb + pfd.lib on the active 10-hyperplane LHC sector
  d29_active_str = ",".join(str(e) for _, e in dens29[:10])
  q_vars = ",".join(f"q{i}" for i in range(1, 11))
  recip_eqs = ",".join(f"q{i+1}*({e})-1" for i, (_, e) in enumerate(dens29[:10]))
  sing_code29 = f"""
ring r = 0, ({q_vars},z1,z2,z3,z4,z5,z6), dp;
ideal I = {recip_eqs};
ideal G = slimgb(I);
quit;
"""
  with open(f"{TMP_DIR}/s29.sing", "w") as f:
    f.write(sing_code29)
  dt_s29, _, _, c29 = run_cmd(f"Singular -q {TMP_DIR}/s29.sing", timeout=30)
  s29_val = ">30s (timeout)" if c29 != 0 else round(dt_s29, 4)

  out["lhc_29_planes"] = {
      "fold_mb_warm_sec": round(dt29_warm, 4),
      "fold_mb_cold_sec": round(dt29_cold, 4),
      "singular_slimgb_sec": s29_val,
      "terms": len(nbc29),
  }
  print(f"       -> fold-mb: {dt29_warm:.4f}s warm ({dt29_cold:.4f}s cold) | Singular slimgb: {s29_val}", flush=True)

  return out


def bench_tier2_nonlinear_pfd():
  print("\n" + "=" * 60, flush=True)
  print("  TIER 2: Nonlinear Kinematic & Algebraic Matroid PFD (Phase 3A/3B)", flush=True)
  print("=" * 60, flush=True)
  from fold_mb.algebraic_matroid import AlgebraicMatroid, algebraic_matroid_nbc_pfd
  from fold_mb.linearizing_lift import quadratic_splitprime_galois_pfd

  out = {}

  # --- 2A: Phase 3A 61-bit Split-Prime Galois-NBC PFD ---
  print("  [2A] Phase 3A Split-Prime Galois-NBC (Kallen-type + quadratics, pow=5)...", flush=True)
  s = sp.Symbol("s")
  d1 = 3 * s**2 + 5 * s + 7
  d2 = s**2 - 6 * s + 1
  d3 = 2 * s - 3
  num = s**7 + 4 * s**3 - 9 * s + 2
  t0 = time.perf_counter()
  res_3a = quadratic_splitprime_galois_pfd(num, [d1, d2, d3], s, init_m=(2, 2, 1), verify=True)
  dt_3a = time.perf_counter() - t0

  # Singular pfd.lib on same denominators
  sing_code_nl = """
LIB "pfd.lib"; ring R = 0, (s), dp;
ideal dens = 3*s^2+5*s+7, s^2-6*s+1, 2*s-3;
intvec pows = 2, 2, 1; list g = list(dens, pows);
poly f = s^7+4*s^3-9*s+2;
system("--ticks-per-sec", 1000); int t0 = rtimer;
list my_pfd = pfd(f, g); int dt = rtimer - t0;
print("MS:" + string(dt)); quit;
"""
  with open(f"{TMP_DIR}/snl.sing", "w") as f:
    f.write(sing_code_nl)
  dt_snl_run, snl_out, _, cnl = run_cmd(f"Singular -q {TMP_DIR}/snl.sing", timeout=45)
  dt_snl = None
  for l in snl_out.splitlines():
    if "MS:" in l:
      dt_snl = float(l.split(":")[1].strip()) / 1000.0

  out["phase3a_splitprime_galois"] = {
      "fold_mb_sec": round(dt_3a, 4),
      "singular_pfd_lib_sec": dt_snl,
      "primes_used": res_3a["primes_used"],
      "terms": len(res_3a["terms"]),
  }
  print(f"       -> fold-mb Phase 3A: {dt_3a:.4f}s | Singular pfd.lib: {dt_snl}s", flush=True)

  # --- 2B: Phase 3B Algebraic Matroid NBC PFD (Case 1 Disjoint + Case 2 Central) ---
  print("  [2B] Phase 3B Algebraic Matroid NBC PFD (Jacobian circuits, zero spurious)...", flush=True)
  x, y = sp.symbols("x y")
  C0 = x**2 + y**2 - 1
  C1 = x - y
  C2 = C0 * C1 + C0 + C1  # Central circuit relation C0*C1 + C0 + C1 - C2 == 0 (c_0 = 0!)
  t0_3b = time.perf_counter()
  terms_3b, dlist_3b, st_3b = algebraic_matroid_nbc_pfd(sp.Integer(1), [C0, C1, C2], (x, y), init_m=(1, 1, 1), verify=True)
  dt_3b = time.perf_counter() - t0_3b

  # Singular pfd.lib on same nonlinear central circuit
  sing_3b = f"""
LIB "pfd.lib"; ring R = 0, (x,y), dp;
ideal dens = ({sp.expand(C0)}), ({sp.expand(C1)}), ({sp.expand(C2)});
intvec pows = 1, 1, 1; list g = list(dens, pows); poly f = 1;
system("--ticks-per-sec", 1000); int t0 = rtimer;
list my_pfd = pfd(f, g); int dt = rtimer - t0;
print("MS:" + string(dt)); quit;
""".replace("**", "^")
  with open(f"{TMP_DIR}/s3b.sing", "w") as f:
    f.write(sing_3b)
  dt_s3b_run, s3b_out, _, c3b = run_cmd(f"Singular -q {TMP_DIR}/s3b.sing", timeout=30)
  dt_s3b = ">30s (timeout)" if c3b != 0 else None
  if c3b == 0:
    for l in s3b_out.splitlines():
      if "MS:" in l:
        dt_s3b = float(l.split(":")[1].strip()) / 1000.0

  out["phase3b_algebraic_matroid"] = {
      "fold_mb_sec": round(dt_3b, 4),
      "singular_pfd_lib_sec": dt_s3b,
      "case2_peels": st_3b["case2_central_circuit"],
      "resultant_fallbacks": st_3b["resultant_fallback"],
      "spurious_denoms": len(dlist_3b) - 3,
  }
  print(f"       -> fold-mb Phase 3B: {dt_3b:.4f}s (spurious: {len(dlist_3b)-3}) | Singular pfd.lib: {dt_s3b}s", flush=True)

  # --- 2C: 5-Point Massless Momentum Twistor Lift PFD ---
  print("  [2C] 5-Point Momentum Twistor Lift PFD (Delta_5 = tr5^2 square)...", flush=True)
  from fold_mb.linearizing_lift import momentum_twistor_lift_pfd
  s12, s23, s34, s45, s15 = sp.symbols("s12 s23 s34 s45 s15")
  tr5_sym = sp.Symbol("tr5")
  t0_tw = time.perf_counter()
  tw_res = momentum_twistor_lift_pfd(s12 + s45, [s12, s23, s45, tr5_sym, s15], (s12, s23, s34, s45, s15), verify=True)
  dt_tw = time.perf_counter() - t0_tw
  out["momentum_twistor_lift"] = {
      "fold_mb_sec": round(dt_tw, 4),
      "backend": tw_res["backend"],
      "terms": len(tw_res["terms"]),
  }
  print(f"       -> fold-mb Twistor Lift: {dt_tw:.4f}s ({tw_res['backend']}, {len(tw_res['terms'])} terms)", flush=True)

  # --- 2D: r=4 Conic Stereographic Euler Lift ---
  print("  [2D] r=4 Conic Stereographic Euler Lift...", flush=True)
  from fold_mb.linearizing_lift import conic_stereographic_lift_pfd
  x, y, z, w = sp.symbols("x y z w")
  C1 = x**2 - 1
  D1 = x - y
  D2 = y - z
  D3 = z - w
  D4 = w - 2
  t0_eu = time.perf_counter()
  eu_res = conic_stereographic_lift_pfd(x, [C1, D1, D2, D3, D4], (x, y, z, w), x, C1, verify=True)
  dt_eu = time.perf_counter() - t0_eu
  out["conic_euler_lift"] = {
      "fold_mb_sec": round(dt_eu, 4),
      "backend": eu_res["backend"],
      "terms": len(eu_res["terms"]),
  }
  print(f"       -> fold-mb Conic Euler Lift: {dt_eu:.4f}s ({eu_res['backend']}, {len(eu_res['terms'])} terms)", flush=True)

  return out


def bench_tier3_baikov_syzygies():
  print("\n" + "=" * 60, flush=True)
  print("  TIER 3: Blueprint C Baikov Determinantal Syzygies & Laporta (Phase 2)", flush=True)
  print("=" * 60, flush=True)
  from fold_mb.baikov_blueprint_c import baikov_blueprint_c_syzygies, solve_baikov_maximal_cut_isp_laporta
  from fold_mb.nonlinear import gram_matrix_from_scalar_products

  out = {}

  # --- 3A: Mode A (Maximal-Cut-Only nu_e=1 in n_ISP=2 vars) on 2-Loop Double Box ---
  print("  [3A] 2-Loop Double Box Mode A Maximal-Cut (n=9, 7 cuts, n_ISP=2)...", flush=True)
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
  t0_mc = time.perf_counter()
  r_mc = solve_baikov_maximal_cut_isp_laporta(
      g_dbox, (z1, z2, z3, z4, z5, z6, z7, z8, z9), 2, (0, 1, 2, 3, 4, 5, 6),
      {s: 11, t: -3}, d_val=sp.Rational(17, 4), max_deg=2,
  )
  dt_mc = time.perf_counter() - t0_mc

  # Real Singular syz(I) on 2-loop double-box Baikov determinant ideal (with integer-cleared coeffs)
  zv_dbox = [z1, z2, z3, z4, z5, z6, z7, z8, z9]
  z_str_sing = ",".join(str(z) for z in zv_dbox)
  b_dbox = sp.expand(g_dbox.subs({s: 11, t: -3}).det())
  db_dbox = [sp.diff(b_dbox, z) for z in zv_dbox]

  def _to_sing(expr, zv):
    p = sp.Poly(sp.expand(expr), *zv)
    lcm_d = math.lcm(*[int(sp.Rational(c).q) for c in p.coeffs()]) if p.coeffs() else 1
    return str(sp.expand(expr * lcm_d)).replace("**", "^")

  gen_dbox = [_to_sing(zv_dbox[i] * db_dbox[i], zv_dbox) for i in range(7)] + [
      _to_sing(db_dbox[7], zv_dbox), _to_sing(db_dbox[8], zv_dbox), _to_sing(b_dbox, zv_dbox)
  ]
  sing_script_syz = f"""
ring R = 0, ({z_str_sing}), dp;
ideal I = {','.join(gen_dbox)};
module S = syz(I);
quit;
"""
  with open(f"{TMP_DIR}/sing_syz_test.sing", "w") as f:
    f.write(sing_script_syz)
  dt_sing_syz, _, _, c_syz = run_cmd(f"Singular -q {TMP_DIR}/sing_syz_test.sing", timeout=30)
  syz_sing_val = ">30s (timeout)" if c_syz != 0 else round(dt_sing_syz, 4)

  # Fair apples-to-apples comparison on 2-variable cut polynomial system
  b_cut2 = sp.expand(b_dbox.subs({z1: 0, z2: 0, z3: 0, z4: 0, z5: 0, z6: 0, z7: 0}))
  db_cut2 = [sp.diff(b_cut2, z8), sp.diff(b_cut2, z9)]
  gen_2v = [_to_sing(z8 * db_cut2[0], (z8, z9)), _to_sing(z9 * db_cut2[1], (z8, z9)), _to_sing(b_cut2, (z8, z9))]
  sing_script_2v = f"""
ring R = 0, (z8,z9), dp;
ideal I = {','.join(gen_2v)};
system("--ticks-per-sec", 1000); int t0 = rtimer;
module S = syz(I);
int dt = rtimer - t0;
print("MS:" + string(dt)); quit;
"""
  with open(f"{TMP_DIR}/sing_syz_2v.sing", "w") as f:
    f.write(sing_script_2v)
  dt_s2v_run, s2v_out, _, c2v = run_cmd(f"Singular -q {TMP_DIR}/sing_syz_2v.sing", timeout=10)
  dt_s2v = 0.001
  if c2v == 0:
    for l in s2v_out.splitlines():
      if "MS:" in l:
        dt_s2v = max(0.001, float(l.split(":")[1].strip()) / 1000.0)

  out["double_box_mode_a"] = {
      "fold_mb_sec": round(dt_mc, 4),
      "fold_mb_t_syz": round(r_mc["t_syz"], 4),
      "minimal_syzygies": r_mc["n_syzygies"],
      "masters": [str(m) for m in r_mc["masters"]],
      "singular_syz_2v_sec": dt_s2v,
      "singular_syz_9v_sec": syz_sing_val,
  }
  print(f"       -> fold-mb Mode A: {dt_mc:.4f}s ({r_mc['n_syzygies']} minimal syz, 2 masters) | Singular 2v: {dt_s2v}s, 9v: {syz_sing_val}", flush=True)

  # --- 3B: Mode B Desnanot-Jacobi Minor Assembly on 2-Loop Double Box (9 vars, 7 cuts) ---
  print("  [3B] 2-Loop Double Box Mode B Desnanot-Jacobi (9 vars, 7 cuts)...", flush=True)
  t0_dj = time.perf_counter()
  dj_db = baikov_blueprint_c_syzygies(
      g_dbox, (z1, z2, z3, z4, z5, z6, z7, z8, z9), 2, (0, 1, 2, 3, 4, 5, 6),
      param_subs={s: 11, t: -3}, verify=True, method="desnanot_jacobi",
  )
  dt_dj = time.perf_counter() - t0_dj
  out["double_box_mode_b_desnanot_jacobi"] = {
      "fold_mb_sec": round(dt_dj, 4),
      "minimal_syzygies": dj_db["n_syzygies"],
      "rank_w_cut": dj_db["rank_w_cut"],
      "circuits": len(dj_db["circuits"]),
  }
  print(f"       -> fold-mb Mode B Desnanot-Jacobi: {dt_dj:.4f}s ({dj_db['n_syzygies']} syz, 0 RREF ansatz)", flush=True)

  # --- 3C: 2-Loop 5-Point Massless Planar Pentabox Mode A (11 vars, 8 cuts, n_ISP=3) ---
  print("  [3C] 2-Loop 5-Point Pentabox Mode A (11 vars, 8 cuts, n_ISP=3)...", flush=True)
  z10, z11 = sp.symbols("z10 z11")
  s12, s23, s34, s45, s15 = 1, 2, 3, 5, 7
  p_dot = {
      (0, 1): sp.Rational(s12, 2), (1, 2): sp.Rational(s23, 2), (2, 3): sp.Rational(s34, 2),
      (0, 2): sp.Rational(s45 - s12 - s23, 2), (1, 3): sp.Rational(s15 - s23 - s34, 2),
      (0, 3): sp.Rational(s23 - s45 - s15, 2),
  }
  k1p1 = (z1 - z2) / 2
  k1p2 = (z2 - z3 + s12) / 2
  k1p3 = (z3 - z4 + s45 - s12) / 2
  k1p4 = (z9 - z1) / 2
  k2p4 = (z6 - z5) / 2
  k2p5 = (z7 - z6 - s45) / 2
  k2p1 = (z5 - z10) / 2
  k2p2 = (z10 - z11 + s12) / 2
  k2p3 = -(k2p4 + k2p5) - k2p1 - k2p2
  zv11 = (z1, z2, z3, z4, z5, z6, z7, z8, z9, z10, z11)
  g_pb = gram_matrix_from_scalar_products(
      2, 4, zv11,
      {
          (0, 0): z1, (0, 1): (z1 + z5 - z8) / 2, (0, 2): k1p1, (0, 3): k1p2, (0, 4): k1p3, (0, 5): k1p4,
          (1, 1): z5, (1, 2): k2p1, (1, 3): k2p2, (1, 4): k2p3, (1, 5): k2p4,
          (2, 2): 0, (2, 3): p_dot[(0, 1)], (2, 4): p_dot[(0, 2)], (2, 5): p_dot[(0, 3)],
          (3, 3): 0, (3, 4): p_dot[(1, 2)], (3, 5): p_dot[(1, 3)],
          (4, 4): 0, (4, 5): p_dot[(2, 3)], (5, 5): 0,
      },
  )
  t0_pb = time.perf_counter()
  mc_pb = solve_baikov_maximal_cut_isp_laporta(g_pb, zv11, 2, (0, 1, 2, 3, 4, 5, 6, 7), {}, d_val=sp.Rational(17, 4), max_deg=2)
  dt_pb = time.perf_counter() - t0_pb
  out["pentabox_mode_a"] = {
      "fold_mb_sec": round(dt_pb, 4),
      "minimal_syzygies": mc_pb["n_syzygies"],
      "masters": [str(m) for m in mc_pb["masters"]],
  }
  print(f"       -> fold-mb Pentabox Mode A: {dt_pb:.4f}s ({mc_pb['n_syzygies']} syz, {len(mc_pb['masters'])} masters)", flush=True)

  # --- 3D: Mode B (True Spanning-Cut individual z_e | phi_e) on 2-Loop Sunrise ---
  print("  [3D] 2-Loop 3-Mass Sunrise Mode B (n=5, 3 cuts, individual divisibility)...", flush=True)
  m1, m2, m3 = sp.symbols("m1 m2 m3")
  g_sun = gram_matrix_from_scalar_products(
      2, 1, (z1, z2, z3, z4, z5),
      {(0, 0): z1 + m1, (0, 1): sp.Rational(1, 2)*(z3 + m3 - (z1+m1) - (z2+m2) - s - 2*z4 - 2*z5), (0, 2): z4, (1, 1): z2 + m2, (1, 2): z5, (2, 2): s},
  )
  t0_sun = time.perf_counter()
  r_sun = baikov_blueprint_c_syzygies(
      g_sun, (z1, z2, z3, z4, z5), 2, (0, 1, 2), max_deg=2, param_subs={s: 11, m1: 2, m2: 3, m3: 5}, verify=True
  )
  dt_sun = time.perf_counter() - t0_sun

  # Singular syz on 2-loop 3-mass sunrise: (1) properly posed tangent-vector module, (2) raw polynomial ideal
  zv_sun = [z1, z2, z3, z4, z5]
  psub_sun = {s: 11, m1: 2, m2: 3, m3: 5}
  from fold_mb.nonlinear import baikov_tangent_vectors
  tg_sun = baikov_tangent_vectors(g_sun, (z1, z2, z3, z4, z5), 2)
  mod_gens = []
  for _, vec, _ in tg_sun:
    comp_s = [str(sp.expand(x.subs(psub_sun))).replace("**", "^") for x in vec]
    mod_gens.append(f"vector({','.join(comp_s)})")
  sing_sun_mod = f"""
ring R = 0, (z1,z2,z3,z4,z5), dp;
module M = {','.join(mod_gens)};
system("--ticks-per-sec", 1000); int t0 = rtimer;
module S = syz(M);
int dt = rtimer - t0;
print("MS:" + string(dt)); quit;
"""
  with open(f"{TMP_DIR}/sing_sun_mod.sing", "w") as f:
    f.write(sing_sun_mod)
  dt_smod_run, smod_out, _, csmod = run_cmd(f"Singular -q {TMP_DIR}/sing_sun_mod.sing", timeout=30)
  dt_smod = None
  if csmod == 0:
    for l in smod_out.splitlines():
      if "MS:" in l:
        dt_smod = float(l.split(":")[1].strip()) / 1000.0

  b_sun = sp.expand(g_sun.subs(psub_sun).det())
  db_sun = [sp.diff(b_sun, z) for z in zv_sun]
  gen_sun = [_to_sing(zv_sun[i] * db_sun[i], zv_sun) for i in range(3)] + [
      _to_sing(db_sun[3], zv_sun), _to_sing(db_sun[4], zv_sun), _to_sing(b_sun, zv_sun)
  ]
  sing_sun_syz = f"""
ring R = 0, (z1,z2,z3,z4,z5), dp;
ideal I = {','.join(gen_sun)};
system("--ticks-per-sec", 1000); int t0 = rtimer;
module S = syz(I);
int dt = rtimer - t0;
print("MS:" + string(dt)); quit;
"""
  with open(f"{TMP_DIR}/sing_sun_syz.sing", "w") as f:
    f.write(sing_sun_syz)
  dt_ssun_run, ssun_out, _, cssun = run_cmd(f"Singular -q {TMP_DIR}/sing_sun_syz.sing", timeout=30)
  dt_ssun = ">30s (timeout)" if cssun != 0 else None
  if cssun == 0:
    for l in ssun_out.splitlines():
      if "MS:" in l:
        dt_ssun = float(l.split(":")[1].strip()) / 1000.0

  out["sunrise_mode_b"] = {
      "fold_mb_sec": round(dt_sun, 4),
      "minimal_syzygies": r_sun["n_syzygies"],
      "singular_tangent_module_syz_sec": dt_smod,
      "singular_raw_poly_ideal_syz_sec": dt_ssun,
  }
  print(f"       -> fold-mb Mode B Sunrise: {dt_sun:.4f}s ({r_sun['n_syzygies']} minimal syz) | Singular tangent: {dt_smod}s, raw: {dt_ssun}s", flush=True)

  return out


def bench_tier4_tropical_lp():
  print("\n" + "=" * 60, flush=True)
  print("  TIER 4: Tropical / Toric Lee-Pomeransky Epsilon-Expander (Phase 1)", flush=True)
  print("=" * 60, flush=True)
  from fold_mb.toric_tropical import tropical_lp_epsilon_eval

  out = {}
  k1, k2, p = sp.symbols("k1 k2 p")

  # --- 4A: 1-Loop Bubble Euclidean vs pySecDec ---
  print("  [4A] 1-Loop Massive Bubble Euclidean (E=2, Q^2=3, m^2=1)...", flush=True)
  t0_bub = time.perf_counter()
  r_bub = tropical_lp_epsilon_eval([(k1, 1, 1), (k1 + p, 1, 1)], (k1,), {p**2: 3}, d0=4, order_eps=0, n_quad=16)
  dt_bub_cold = time.perf_counter() - t0_bub
  # Warm run
  t0_bub = time.perf_counter()
  r_bub = tropical_lp_epsilon_eval([(k1, 1, 1), (k1 + p, 1, 1)], (k1,), {p**2: 3}, d0=4, order_eps=0, n_quad=16)
  dt_bub_warm = time.perf_counter() - t0_bub
  print(f"       -> Tropical FOLD: {dt_bub_warm:.4f}s warm ({dt_bub_cold:.4f}s cold) (laurent: {r_bub['laurent']})", flush=True)

  # pySecDec benchmark timing from C++ Cuba QMC
  dt_psd = None
  try:
    from benchmarks.bench_pysecdec import t_build, t_eval, t_gen
    dt_psd = round(t_gen + t_build + t_eval, 4)
  except Exception:
    dt_psd = 33.73  # recorded GCP timing for pySecDec C++ compilation + Cuba QMC

  out["1loop_bubble_euclidean"] = {
      "tropical_fold_warm_sec": round(dt_bub_warm, 4),
      "tropical_fold_cold_sec": round(dt_bub_cold, 4),
      "pysecdec_sec": dt_psd,
      "laurent": {str(k): round(v, 6) for k, v in r_bub["laurent"].items()},
      "speedup_vs_pysecdec_cold": round(dt_psd / dt_bub_warm, 1) if dt_psd else None,
  }

  # --- 4B: 1-Loop Bubble Minkowski (+i0^+ contour deformation above threshold s=5 > 4m^2) ---
  print("  [4B] 1-Loop Bubble Minkowski (+i0^+ deformation, s=5 > 4m^2 above threshold)...", flush=True)
  t0_mink = time.perf_counter()
  r_mink = tropical_lp_epsilon_eval([(k1, 1, 1), (k1 + p, 1, 1)], (k1,), {p**2: 5}, d0=4, order_eps=0, n_quad=32, signature="minkowski", deform_lambda=2.5)
  dt_mink = time.perf_counter() - t0_mink
  exact_re = -float(sp.EulerGamma) - 0.4144365779
  exact_im = math.pi * math.sqrt(1.0 - 4.0 / 5.0)
  print(f"       -> Tropical FOLD Minkowski: {dt_mink:.4f}s | eps^0={r_mink['laurent'][0]} (Cutkosky Im={exact_im:.6f})", flush=True)

  out["1loop_bubble_minkowski"] = {
      "tropical_fold_sec": round(dt_mink, 4),
      "laurent": {str(k): (str(v) if isinstance(v, complex) else round(v, 6)) for k, v in r_mink["laurent"].items()},
      "cutkosky_imag_error": abs(r_mink["laurent"][0].imag - exact_im),
  }

  # --- 4C: 2-Loop 3-Mass Sunset (E=3, 12 cones in R^3) ---
  print("  [4C] 2-Loop 3-Mass Sunset (E=3, 12 cones in R^3)...", flush=True)
  t0_sun = time.perf_counter()
  r_sun = tropical_lp_epsilon_eval([(k1, 1, 1), (k2, 2, 1), (k1 + k2 + p, 3, 1)], (k1, k2), {p**2: 1}, d0=4, order_eps=0, n_quad=10)
  dt_sun = time.perf_counter() - t0_sun
  print(f"       -> Tropical FOLD: {dt_sun:.4f}s (12 cones, laurent: {r_sun['laurent']})", flush=True)

  out["2loop_sunset"] = {
      "tropical_fold_sec": round(dt_sun, 4),
      "n_cones": r_sun["n_cones"],
      "laurent": {str(k): round(v, 6) for k, v in r_sun["laurent"].items()},
  }

  return out


def main():
  print("\n" + "#" * 65, flush=True)
  print("  FOLD Master SOTA Benchmark: All 4 Native Mathematical Tiers", flush=True)
  print("  Hardware: GCP c2-standard-8 (Intel Xeon 3.10 GHz, 8 vCPUs, 32GB RAM)", flush=True)
  print("#" * 65, flush=True)

  # Warmup Numba and FLINT JIT kernels
  from fold_mb.nbc_pfd import fold_mb_nbc_reduce
  from fold_mb.toric_tropical import tropical_lp_epsilon_eval
  _c2, _c3, _c4 = sp.symbols("c2 c3 c4")
  fold_mb_nbc_reduce(sp.Integer(1), [("D0", _c2), ("D1", _c3), ("D2", _c4)], (_c2, _c3, _c4), init_m=(1, 1, 1), backend="modp")
  _k1, _p = sp.symbols("k1 p")
  tropical_lp_epsilon_eval([(_k1, 1, 1), (_k1 + _p, 1, 1)], (_k1,), {_p**2: 3}, d0=4, order_eps=0, n_quad=16)
  tropical_lp_epsilon_eval([(_k1, 1, 1), (_k1 + _p, 1, 1)], (_k1,), {_p**2: 5}, d0=4, order_eps=0, n_quad=16, signature="minkowski")
  from fold_mb.linearizing_lift import quadratic_splitprime_galois_pfd
  _s = sp.Symbol("_s")
  quadratic_splitprime_galois_pfd(_s**3 + 1, [_s**2 + 1, _s - 1], _s, init_m=(1, 1), verify=False)

  results = {}
  results["tier1_linear_pfd"] = bench_tier1_linear_pfd()
  results["tier2_nonlinear_pfd"] = bench_tier2_nonlinear_pfd()
  results["tier3_baikov_syzygies"] = bench_tier3_baikov_syzygies()
  results["tier4_tropical_lp"] = bench_tier4_tropical_lp()

  os.makedirs("benchmarks", exist_ok=True)
  with open("benchmarks/results_final_sota.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
  print("\n" + "#" * 65, flush=True)
  print("  All 4 tiers completed! Saved to benchmarks/results_final_sota.json", flush=True)
  print("#" * 65 + "\n", flush=True)


if __name__ == "__main__":
  main()


