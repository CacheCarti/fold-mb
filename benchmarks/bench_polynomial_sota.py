"""bench_polynomial_sota.py: Benchmark polynomial numerators in Pass 2 on GCP.

Measures FOLD-MB Pass 1 + Pass 2 (FLINT & modp backends) vs Singular pfd.lib & Singular slimgb
on double-pentagon entries (03, 89) and (14, 75) with polynomial numerators up to deg 6.
"""

import json
import os
import shutil
import subprocess
import time
import sympy as sp


def run_cmd(cmd, timeout=120):
  t0 = time.perf_counter()
  try:
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return time.perf_counter() - t0, p.stdout, p.stderr, p.returncode
  except subprocess.TimeoutExpired:
    return timeout, "", "TIMEOUT", -1


def parse_sing_ms(out):
  for ln in out.splitlines():
    if "MS:" in ln:
      return float(ln.split(":")[1].strip()) / 1000.0
  return None


def main():
  from fold_mb.nbc_pfd import fold_mb_nbc_reduce

  out = {}
  c2, c3, c4, c5 = sp.symbols("c2 c3 c4 c5")
  vars_4 = (c2, c3, c4, c5)

  d03 = [
      ("D0", c2), ("D1", c3), ("D2", 1 + c2 - c4), ("D3", -1 + c3 + c4),
      ("D4", -1 + c3 - c5), ("D5", c2 + c3 - c5), ("D6", c2 - c4 - c5),
  ]
  base_lin03 = c2 + 2 * c3 - c4 + 3 * c5 + 1

  # Warmup
  fold_mb_nbc_reduce(sp.Integer(1), d03, vars_4, init_m=(1,) * 7)

  print("=== Benchmarking Entry (03, 89) with Polynomial Numerators ===")
  res_03 = {}
  for deg in (1, 2, 4, 6):
    num_poly = sp.expand(base_lin03**deg)
    nbc_f, p1_f, p2_f, tot_f = fold_mb_nbc_reduce(num_poly, d03, vars_4, init_m=(1,) * 7, backend="flint")
    nbc_m, p1_m, p2_m, tot_m = fold_mb_nbc_reduce(num_poly, d03, vars_4, init_m=(1,) * 7, backend="modp")

    assert set(nbc_f.keys()) == set(nbc_m.keys()), f"Key mismatch on deg {deg}"
    for k in nbc_f:
      assert sp.expand(nbc_f[k] - nbc_m[k]) == 0, f"Value mismatch on {k}"

    dt_sing_slim = "N/A"
    dt_sing_pfd = "N/A"
    if shutil.which("Singular"):
      q_vars = ",".join(f"q{i}" for i in range(1, 8))
      recip7 = ",".join(f"q{i+1}*({e})-1" for i, (_, e) in enumerate(d03))
      num_str = str(num_poly).replace("**", "^")
      open("/tmp/s03_poly_slim.sing", "w").write(
          f'ring R=0,({q_vars},c2,c3,c4,c5),dp; ideal I={recip7}; system("--ticks-per-sec",1000); int t0=rtimer; ideal G=slimgb(I); poly r=reduce(q1*q2*q3*q4*q5*q6*q7*({num_str}),G); print("MS:"+string(rtimer-t0)); quit;\n'
      )
      _, s03_slim_out, _, c_slim = run_cmd("Singular -q /tmp/s03_poly_slim.sing", timeout=60)
      dt_sing_slim = parse_sing_ms(s03_slim_out) if c_slim == 0 else ">60s"

      d_s = ",".join(str(e) for _, e in d03)
      pw_s = ",".join("1" for _ in range(7))
      open("/tmp/s03_poly_pfd.sing", "w").write(
          f'LIB "pfd.lib"; ring R=0,(c2,c3,c4,c5),dp; ideal dens={d_s}; intvec pows={pw_s}; list g=list(dens,pows); poly f={num_str}; system("--ticks-per-sec",1000); int t0=rtimer; list m=pfd(f,g); print("MS:"+string(rtimer-t0)); quit;\n'
      )
      _, s03_pfd_out, _, c_pfd = run_cmd("Singular -q /tmp/s03_poly_pfd.sing", timeout=60)
      dt_sing_pfd = parse_sing_ms(s03_pfd_out) if c_pfd == 0 else ">60s"

    res_03[f"deg_{deg}"] = {
        "degree": deg,
        "terms": len(nbc_f),
        "fold_mb_flint_sec": round(tot_f, 4),
        "fold_mb_flint_p1_sec": round(p1_f, 4),
        "fold_mb_flint_p2_sec": round(p2_f, 4),
        "fold_mb_modp_sec": round(tot_m, 4),
        "fold_mb_modp_p1_sec": round(p1_m, 4),
        "fold_mb_modp_p2_sec": round(p2_m, 4),
        "singular_slimgb_reduce_sec": dt_sing_slim,
        "singular_pfd_lib_sec": dt_sing_pfd,
    }
    print(
        f"  deg={deg}: fold-mb FLINT={tot_f:.4f}s (p1={p1_f:.4f}s, p2={p2_f:.4f}s, terms={len(nbc_f)}) | "
        f"modp={tot_m:.4f}s | Sing slimgb={dt_sing_slim}s | Sing pfd.lib={dt_sing_pfd}s",
        flush=True,
    )

  out["entry_03_089_polynomial"] = res_03

  d75 = [
      ("D0", c2), ("D1", 1 + c2), ("D2", c3), ("D3", 1 + c2 - c4),
      ("D4", -1 + c4), ("D5", c4), ("D6", -1 + c3 + c4), ("D7", c3 + c4),
      ("D8", -1 + c3 - c5), ("D9", c2 + c3 - c5), ("D10", c2 - c4 - c5),
  ]
  pw75_unit = (1,) * 11
  print("\n=== Benchmarking Entry (14, 75) with Polynomial Numerators ===")
  res_75 = {}
  for deg in (1, 2, 4):
    num_poly = sp.expand(base_lin03**deg)
    nbc_f, p1_f, p2_f, tot_f = fold_mb_nbc_reduce(num_poly, d75, vars_4, init_m=pw75_unit, backend="flint")
    dt_sing_slim = "N/A"
    if shutil.which("Singular"):
      q_vars = ",".join(f"q{i}" for i in range(1, 12))
      recip11 = ",".join(f"q{i+1}*({e})-1" for i, (_, e) in enumerate(d75))
      num_str = str(num_poly).replace("**", "^")
      mon11 = "*".join(f"q{i+1}" for i in range(11))
      open("/tmp/s75_poly_slim.sing", "w").write(
          f'ring R=0,({q_vars},c2,c3,c4,c5),dp; ideal I={recip11}; system("--ticks-per-sec",1000); int t0=rtimer; ideal G=slimgb(I); poly r=reduce({mon11}*({num_str}),G); print("MS:"+string(rtimer-t0)); quit;\n'
      )
      _, s75_slim_out, _, c_slim = run_cmd("Singular -q /tmp/s75_poly_slim.sing", timeout=60)
      dt_sing_slim = parse_sing_ms(s75_slim_out) if c_slim == 0 else ">60s"

    res_75[f"deg_{deg}"] = {
        "degree": deg,
        "terms": len(nbc_f),
        "fold_mb_flint_sec": round(tot_f, 4),
        "fold_mb_flint_p1_sec": round(p1_f, 4),
        "fold_mb_flint_p2_sec": round(p2_f, 4),
        "singular_slimgb_reduce_sec": dt_sing_slim,
    }
    print(
        f"  deg={deg}: fold-mb FLINT={tot_f:.4f}s (p1={p1_f:.4f}s, p2={p2_f:.4f}s, terms={len(nbc_f)}) | Sing slimgb={dt_sing_slim}s",
        flush=True,
    )

  out["entry_14_075_polynomial"] = res_75

  os.makedirs("benchmarks", exist_ok=True)
  with open("benchmarks/results_polynomial_sota.json", "w") as f:
    json.dump(out, f, indent=2)
  print("\nSaved benchmarks/results_polynomial_sota.json")


if __name__ == "__main__":
  main()