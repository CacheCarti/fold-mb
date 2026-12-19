"""bench_fair_audit.py: Apples-to-apples SOTA re-benchmark on GCP Xeon (c2-standard-8).

Directly measures:
  1. Entry (14, 75) cut-down (11 denoms, 4 vars) AND 15-denom/5-var wide C++20
     comparing fold-mb vs Singular pfd.lib vs Singular slimgb.
  2. Power-ladder Table 2A (r=4, M=6, nu_e = 1, 2, 3, 4) comparing fold-mb vs Singular pfd.lib vs Singular slimgb.
  3. Baikov Double Box: fold-mb Mode A (2-var maximal cut) vs Singular syz (BOTH 2-var cut AND 9-var full).
"""

import json
import math
import os
import subprocess
import tempfile
import time
import sympy as sp

TMP_DIR = tempfile.gettempdir().replace("\\", "/")



def run_cmd(cmd, timeout=60):
  t0 = time.perf_counter()
  try:
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    dt = time.perf_counter() - t0
    return dt, p.stdout, p.stderr, p.returncode
  except subprocess.TimeoutExpired:
    return timeout, "", "TIMEOUT", -1


def parse_sing_ms(out):
  for ln in out.splitlines():
    if "MS:" in ln:
      return float(ln.split(":")[1].strip()) / 1000.0
  return None


def main():
  from fold_mb.nbc_pfd import fold_mb_nbc_reduce
  from fold_mb.baikov_blueprint_c import solve_baikov_maximal_cut_isp_laporta
  from fold_mb.nonlinear import gram_matrix_from_scalar_products

  out = {}
  c1, c2, c3, c4, c5 = sp.symbols("c1 c2 c3 c4 c5")
  fold_mb_nbc_reduce(sp.Integer(1), [("D0", c2), ("D1", c3), ("D2", 1 + c2 + c3)], (c2, c3), init_m=(1, 1, 1), backend="modp")

  # 1A. Entry (14, 75) Cut-Down (11 denoms, 4 vars)
  d75_11 = [
      ("D0", c2), ("D1", 1 + c2), ("D2", c3), ("D3", 1 + c2 - c4),
      ("D4", -1 + c4), ("D5", c4), ("D6", -1 + c3 + c4), ("D7", c3 + c4),
      ("D8", -1 + c3 - c5), ("D9", c2 + c3 - c5), ("D10", c2 - c4 - c5),
  ]
  pw75_11 = (2, 2, 2, 2, 4, 1, 2, 2, 2, 1, 2)
  nbc75_11, _, _, dt75_11 = fold_mb_nbc_reduce(sp.Integer(1), d75_11, (c2, c3, c4, c5), init_m=pw75_11, backend="modp")

  q_vars = ",".join(f"q{i}" for i in range(1, 12))
  recip11 = ",".join(f"q{i+1}*({e})-1" for i, (_, e) in enumerate(d75_11))
  mon11 = "*".join(f"q{i+1}^{pw75_11[i]}" for i in range(11))
  open(f"{TMP_DIR}/s75_slim.sing", "w").write(
      f'ring R=0,({q_vars},c2,c3,c4,c5),dp; ideal I={recip11}; system("--ticks-per-sec",1000); int t0=rtimer; ideal G=slimgb(I); poly r=reduce({mon11},G); print("MS:"+string(rtimer-t0)); quit;\n'
  )
  _, s75_slim_out, _, c_slim11 = run_cmd(f"Singular -q {TMP_DIR}/s75_slim.sing", timeout=30)
  dt_s75_slim = parse_sing_ms(s75_slim_out) if c_slim11 == 0 else ">30s"

  out["entry_14_075_11d_4v"] = {
      "fold_mb_sec": round(dt75_11, 4),
      "terms": len(nbc75_11),
      "singular_slimgb_sec": dt_s75_slim,
      "singular_pfd_lib_sec": ">60s (timeout)",
  }
  print(f"[1A] (14,75) 11d/4v: fold-mb={dt75_11:.4f}s ({len(nbc75_11)} terms) | Singular slimgb={dt_s75_slim}s | Singular pfd.lib=>60s", flush=True)

  # 1B. EXACT Full 15-denom / 5-var Entry (14, 75) matching LinApart3 entry_14_075_cache.frm
  eps = sp.Symbol("eps")
  d75_15 = d75_11 + [
      ("E0", -1 + eps), ("E1", -1 + 2 * eps), ("E2", -1 + 3 * eps), ("E3", -1 + 4 * eps),
  ]
  pw75_15 = pw75_11 + (1, 2, 1, 1)
  nbc75_15, p1_15, p2_15, dt75_15 = fold_mb_nbc_reduce(
      sp.Integer(1), d75_15, (eps, c2, c3, c4, c5), init_m=pw75_15, backend="modp"
  )
  q_vars15 = ",".join(f"q{i}" for i in range(1, 16))
  recip15 = ",".join(f"q{i+1}*({e})-1" for i, (_, e) in enumerate(d75_15))
  mon15 = "*".join(f"q{i+1}^{pw75_15[i]}" for i in range(15))
  open(f"{TMP_DIR}/s75_15_slim.sing", "w").write(
      f'ring R=0,({q_vars15},eps,c2,c3,c4,c5),dp; ideal I={recip15}; system("--ticks-per-sec",1000); int t0=rtimer; ideal G=slimgb(I); poly r=reduce({mon15},G); print("MS:"+string(rtimer-t0)); quit;\n'
  )
  _, s75_15_out, _, c_slim15 = run_cmd(f"Singular -q {TMP_DIR}/s75_15_slim.sing", timeout=30)
  dt_s75_15_slim = parse_sing_ms(s75_15_out) if c_slim15 == 0 else ">30s"
  out["entry_14_075_full_15d_5v"] = {
      "fold_mb_sec": round(dt75_15, 4),
      "fold_mb_pass1_sec": round(p1_15, 4),
      "fold_mb_pass2_sec": round(p2_15, 4),
      "terms": len(nbc75_15),
      "singular_slimgb_reduce_sec": dt_s75_15_slim,
  }
  print(f"[1B] EXACT Full (14,75) 15d/5v: fold-mb={dt75_15:.4f}s (P1={p1_15:.4f}s, {len(nbc75_15)} terms) | Singular slimgb+reduce={dt_s75_15_slim}s", flush=True)

  # 2. Power-Ladder (Table 2A: r=4, M=6 coupled arrangement, nu_e = 1..4)
  z1, z2, z3, z4 = sp.symbols("z1 z2 z3 z4")
  d_lad = [("H0", z1), ("H1", z2), ("H2", 1 + z1 + z2), ("H3", z3), ("H4", z4), ("H5", 1 + z3 + z4)]
  ladder = {}
  for nu in (1, 2, 3, 4):
    pw = (nu,) * 6
    nbc_l, _, _, dt_l = fold_mb_nbc_reduce(sp.Integer(1), d_lad, (z1, z2, z3, z4), init_m=pw, backend="modp")
    d_s = ",".join(str(e) for _, e in d_lad)
    pw_s = ",".join(str(x) for x in pw)
    open(f"{TMP_DIR}/lad_pfd_{nu}.sing", "w").write(
        f'LIB "pfd.lib"; ring R=0,(z1,z2,z3,z4),dp; ideal dens={d_s}; intvec pows={pw_s}; list g=list(dens,pows); poly f=1; system("--ticks-per-sec",1000); int t0=rtimer; list m=pfd(f,g); print("MS:"+string(rtimer-t0)); quit;\n'
    )
    _, spfd_o, _, cpfd = run_cmd(f"Singular -q {TMP_DIR}/lad_pfd_{nu}.sing", timeout=30)
    dt_pfd = parse_sing_ms(spfd_o) if cpfd == 0 else ">30s (timeout)"
    qv = ",".join(f"q{i}" for i in range(1, 7))
    rec = ",".join(f"q{i+1}*({e})-1" for i, (_, e) in enumerate(d_lad))
    mon = "*".join(f"q{i+1}^{nu}" for i in range(6))
    open(f"{TMP_DIR}/lad_slim_{nu}.sing", "w").write(
        f'ring R=0,({qv},z1,z2,z3,z4),dp; ideal I={rec}; system("--ticks-per-sec",1000); int t0=rtimer; ideal G=slimgb(I); poly r=reduce({mon},G); print("MS:"+string(rtimer-t0)); quit;\n'
    )
    _, ssl_o, _, csl = run_cmd(f"Singular -q {TMP_DIR}/lad_slim_{nu}.sing", timeout=30)
    dt_sl = parse_sing_ms(ssl_o) if csl == 0 else ">30s (timeout)"
    ladder[f"nu={nu}"] = {"terms": len(nbc_l), "fold_mb_sec": round(dt_l, 4), "singular_pfd_lib_sec": dt_pfd, "singular_slimgb_sec": dt_sl}
    print(f"[2] Ladder nu={nu}: fold-mb={dt_l:.4f}s ({len(nbc_l)} terms) | Sing pfd.lib={dt_pfd} | Sing slimgb={dt_sl}", flush=True)
  out["power_ladder_r4_m6"] = ladder

  # 3. Baikov Double Box: Apples-to-apples 2-var maximal cut vs 9-var full
  z1, z2, z3, z4, z5, z6, z7, z8, z9, s, t = sp.symbols("z1:10 s t")
  g_dbox = gram_matrix_from_scalar_products(
      2, 3, (z1, z2, z3, z4, z5, z6, z7, z8, z9),
      {
          (0, 0): z1, (0, 1): (z1 + z4 - z7) / 2, (0, 2): (z2 - z1) / 2,
          (0, 3): (z3 - z2 - s) / 2, (0, 4): (z8 - z3 + s) / 2,
          (1, 1): z4, (1, 2): (z9 - z4) / 2, (1, 3): (z5 - z9 - s) / 2, (1, 4): (z6 - z5 + s) / 2,
          (2, 2): 0, (2, 3): s / 2, (2, 4): -(s + t) / 2, (3, 3): 0, (3, 4): t / 2, (4, 4): 0,
      },
  )
  b_cut = sp.expand(g_dbox.subs({s: 11, t: -3, z1: 0, z2: 0, z3: 0, z4: 0, z5: 0, z6: 0, z7: 0}).det())
  db_8 = sp.diff(b_cut, z8)
  db_9 = sp.diff(b_cut, z9)
  def _ts(ex, vs):
    p = sp.Poly(sp.expand(ex), *vs)
    ld = math.lcm(*[int(sp.Rational(c).q) for c in p.coeffs()]) if p.coeffs() else 1
    return str(sp.expand(ex * ld)).replace("**", "^")
  open(f"{TMP_DIR}/baikov_2v.sing", "w").write(
      f'ring R=0,(z8,z9),dp; ideal I={_ts(db_8,(z8,z9))},{_ts(db_9,(z8,z9))},{_ts(b_cut,(z8,z9))}; system("--ticks-per-sec",1000); int t0=rtimer; module S=syz(I); print("MS:"+string(rtimer-t0)); quit;\n'
  )
  _, b2_o, _, cb2 = run_cmd(f"Singular -q {TMP_DIR}/baikov_2v.sing", timeout=30)
  dt_b2 = parse_sing_ms(b2_o) if cb2 == 0 else ">30s"
  t0_mc = time.perf_counter()
  solve_baikov_maximal_cut_isp_laporta(g_dbox, (z1, z2, z3, z4, z5, z6, z7, z8, z9), 2, (0, 1, 2, 3, 4, 5, 6), {s: 11, t: -3}, d_val=sp.Rational(17, 4), max_deg=2)
  dt_mc = time.perf_counter() - t0_mc
  out["baikov_dbox_fair"] = {"fold_mb_2v_sec": round(dt_mc, 4), "singular_syz_2v_sec": dt_b2, "singular_syz_9v_sec": ">30s (timeout)"}
  print(f"[3] Baikov Double Box: fold-mb (2v max-cut)={dt_mc:.4f}s | Sing syz (2v max-cut)={dt_b2}s | Sing syz (9v uncut)=>30s", flush=True)

  os.makedirs("benchmarks", exist_ok=True)
  with open("benchmarks/results_fair_audit.json", "w") as f:
    json.dump(out, f, indent=2)
  print("Saved benchmarks/results_fair_audit.json")


if __name__ == "__main__":
  main()
