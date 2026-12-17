"""bench_amulet_vs_fold.py: Head-to-head formal hardware multiplier verification.

Compares:
  1. AMulet 2.2 / 2.3 (Kaufmann, Biere et al. 2021/2022) - Gröbner-basis SOTA EDA tool
  2. fold_bool (C++20 DAG gate-cone multimodular peeling with FLINT 61-bit CRT)
Across standard Wallace and Ripple architectures up to 128-bit / 256-bit.
"""

import json
import os
import subprocess
import time
from fold_mb.fold_bool import build_multiplier_netlist, verify_arithmetic_circuit_dag


def netlist_to_aag(gates, a_bits, b_bits, z_bits):
  var_map = {}
  next_id = 1
  for b in a_bits + b_bits:
    var_map[b] = 2 * next_id
    next_id += 1
  n_in = len(a_bits) + len(b_bits)
  and_gates = []

  for op, out_v, ins in gates:
    if op == "AND":
      v_id = next_id
      next_id += 1
      l_out = 2 * v_id
      and_gates.append((l_out, var_map[ins[0]], var_map[ins[1]]))
      var_map[out_v] = l_out
    elif op == "NOT":
      var_map[out_v] = var_map[ins[0]] ^ 1
    elif op == "NAND":
      v_id = next_id
      next_id += 1
      l_w = 2 * v_id
      and_gates.append((l_w, var_map[ins[0]], var_map[ins[1]]))
      var_map[out_v] = l_w ^ 1
    elif op == "OR":
      v_id = next_id
      next_id += 1
      l_w = 2 * v_id
      and_gates.append((l_w, var_map[ins[0]] ^ 1, var_map[ins[1]] ^ 1))
      var_map[out_v] = l_w ^ 1
    elif op == "XOR":
      w1 = next_id
      next_id += 1
      w2 = next_id
      next_id += 1
      w3 = next_id
      next_id += 1
      l_in0 = var_map[ins[0]]
      l_in1 = var_map[ins[1]]
      and_gates.append((2 * w1, l_in0, l_in1 ^ 1))
      and_gates.append((2 * w2, l_in0 ^ 1, l_in1))
      and_gates.append((2 * w3, (2 * w1) ^ 1, (2 * w2) ^ 1))
      var_map[out_v] = (2 * w3) ^ 1

  M = next_id - 1
  I = n_in
  L = 0
  O = len(z_bits)
  A = len(and_gates)

  lines = [f"aag {M} {I} {L} {O} {A}"]
  for b in a_bits + b_bits:
    lines.append(str(var_map[b]))
  for z in z_bits:
    lines.append(str(var_map[z]))
  for out_lit, r0, r1 in and_gates:
    lines.append(f"{out_lit} {r0} {r1}")
  return "\n".join(lines) + "\n"


def run_amulet(amulet_bin, aig_path, timeout=90):
  cmd = [amulet_bin, "-verify", aig_path]
  t0 = time.perf_counter()
  try:
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout
    )
    dt = time.perf_counter() - t0
    out = proc.stdout + proc.stderr
    correct = "CORRECT MULTIPLIER" in out
    return {"time_sec": round(dt, 4), "proven": correct, "timeout": False}
  except subprocess.TimeoutExpired:
    return {"time_sec": f">{timeout}s", "proven": False, "timeout": True}


def main():
  amulet_bin = "/home/yoges/amulet2/amulet"
  aigtoaig_bin = "/home/yoges/aiger_tools/aigtoaig"
  out_dir = "/tmp/mult_bench"
  os.makedirs(out_dir, exist_ok=True)

  results = {}
  print("=" * 76)
  print("  FOLD-BOOL (C++20 DAG Gate-Cone) vs AMulet 2.2 (Gröbner Basis SOTA)")
  print("  Head-to-Head Multiplier Verification on GCP Xeon (c2-standard-8)")
  print("=" * 76 + "\n")

  for arch in ["wallace", "ripple"]:
    print(f"--- Architecture: {arch.upper()} MULTIPLIER ---")
    results[arch] = {}
    for n in [16, 32, 64, 128]:
      gates, a_bits, b_bits, z_bits = build_multiplier_netlist(n, arch=arch)
      aag_str = netlist_to_aag(gates, a_bits, b_bits, z_bits)
      aag_path = os.path.join(out_dir, f"{arch}_{n}.aag")
      aig_path = os.path.join(out_dir, f"{arch}_{n}.aig")
      with open(aag_path, "w") as f:
        f.write(aag_str)
      subprocess.run([aigtoaig_bin, aag_path, aig_path], check=True)

      # 1. Run AMulet 2.2
      amulet_res = run_amulet(amulet_bin, aig_path, timeout=90)

      # 2. Run FOLD-BOOL C++20 DAG
      t0 = time.perf_counter()
      fold_res = verify_arithmetic_circuit_dag(
          gates, a_bits, b_bits, z_bits, exact_integer=True
      )
      dt_fold = time.perf_counter() - t0

      t_am = amulet_res["time_sec"]
      p_am = amulet_res["proven"]
      p_fd = fold_res["proven"]
      n_gates = fold_res["n_gates"]

      speedup = (
          f"{t_am / dt_fold:.1f}x"
          if isinstance(t_am, (int, float)) and dt_fold > 0
          else "N/A"
      )
      results[arch][f"{n}bit"] = {
          "n_bits": n,
          "n_gates": n_gates,
          "fold_time_sec": round(dt_fold, 4),
          "fold_proven": p_fd,
          "amulet_time_sec": t_am,
          "amulet_proven": p_am,
          "speedup_vs_amulet": speedup,
      }
      print(
          f"  [{n:3d}-bit] ({n_gates:5d} gates) -> fold-bool: {dt_fold:.4f}s"
          f" (proven={p_fd}) | AMulet 2.2: {t_am}s (proven={p_am}) | speedup:"
          f" {speedup}"
      )
    print()

  res_path = "/home/yoges/fold-mb/benchmarks/results_amulet_vs_fold.json"
  with open(res_path, "w") as f:
    json.dump(results, f, indent=2)
  print(f"Results saved to {res_path}")


if __name__ == "__main__":
  main()
