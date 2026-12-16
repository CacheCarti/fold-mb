"""Command-line interface for fold-mb."""

from __future__ import annotations

import argparse
import sys
import sympy as sp

from . import __version__
from .exporters import export_nbc_pfd
from .nbc_pfd import fold_mb_nbc_reduce


def main(argv=None):
  parser = argparse.ArgumentParser(
      prog="fold-mb",
      description="Groebner-free multi-loop Mellin-Barnes integral reduction via FOLD-MB.",
  )
  sub = parser.add_subparsers(dest="cmd", required=True)

  sub.add_parser("info", help="Print package version and installed acceleration backends.")
  sub.add_parser("bench", help="Run the FOLD-MB vs SOTA comparison benchmark suite.")

  p_pfd = sub.add_parser("pfd", help="Compute canonical NBC partial-fraction decomposition.")
  p_pfd.add_argument("--num", default=None, help="Numerator polynomial in vars.")
  p_pfd.add_argument("--denoms", default=None, help="Comma-separated linear denominators (e.g. '-z1,-z2,1+z1+z2').")
  p_pfd.add_argument("--denom", action="append", default=[], help="Linear denominator (repeatable; use --denom=-z1 for leading minus).")
  p_pfd.add_argument("--vars", default=None, help="Comma-separated variable names (e.g. z1,z2).")
  p_pfd.add_argument("--file", default=None, help="JSON file path or '-' for stdin ({num, denoms, vars, powers}).")
  p_pfd.add_argument("--backend", default="auto", choices=["auto", "flint", "modp", "sympy"])
  p_pfd.add_argument("--fmt", default="mathematica", choices=["mathematica", "form", "maple", "json"])

  p_vm = sub.add_parser("verify-mult", help="Verify an ASCII AIGER (.aag) multiplier netlist via FOLD DAG peeling.")
  p_vm.add_argument("aag_file", help="Path to .aag file.")
  p_vm.add_argument("--mod2w", action="store_true", help="Verify modulo 2^W instead of exact integer.")

  args = parser.parse_args(argv)
  if args.cmd == "info":
    try:
      import flint
      flint_ver = getattr(flint, "__version__", "installed")
    except ImportError:
      flint_ver = "not installed"
    from . import _accel
    print(f"fold-mb {__version__} | Python {sys.version.split()[0]} | SymPy {sp.__version__} | python-flint {flint_ver} | accel {_accel.BACKEND}")
    return 0

  if args.cmd == "bench":
    try:
      from benchmarks.reproduce_benchmarks import run_reproduction_suite
      run_reproduction_suite()
    except ImportError:
      from .benchmarks_embedded import run_reproduction_suite
      run_reproduction_suite()
    return 0

  if args.cmd == "verify-mult":
    from .fold_bool import parse_aiger, verify_arithmetic_circuit_dag
    with open(args.aag_file, "r", encoding="utf-8") as f:
      gates, ins, outs = parse_aiger(f.read())
    half = len(ins) // 2
    res = verify_arithmetic_circuit_dag(gates, ins[:half], ins[half:], outs, exact_integer=not args.mod2w)
    print(f"proven={res['proven']} | gates={res['n_gates']} | bits={res['n_bits']} | residual={res['residual_terms']} | time={res['t_total']:.4f}s | backend={res['backend']}")
    return 0 if res["proven"] else 2

  if args.cmd == "pfd":
    init_m = None
    if args.file is not None:
      import json
      raw_txt = sys.stdin.read() if args.file == "-" else open(args.file, "r", encoding="utf-8").read()
      payload = json.loads(raw_txt)
      vars_z = tuple(sp.Symbol(str(v).strip()) for v in payload["vars"])
      locals_map = {str(v): v for v in vars_z}
      num_expr = sp.sympify(str(payload["num"]), locals=locals_map)
      raw_denoms = [str(d) for d in payload["denoms"]]
      if "powers" in payload and payload["powers"] is not None:
        init_m = tuple(int(p) for p in payload["powers"])
    else:
      if not args.vars or args.num is None:
        p_pfd.error("Provide --num and --vars, or pass --file.")
      vars_z = tuple(sp.Symbol(v.strip()) for v in args.vars.split(",") if v.strip())
      locals_map = {str(v): v for v in vars_z}
      num_expr = sp.sympify(args.num, locals=locals_map)
      raw_denoms = list(args.denom)
      if args.denoms:
        raw_denoms.extend(x.strip() for x in args.denoms.split(",") if x.strip())
    if not raw_denoms:
      p_pfd.error("Provide at least one denominator via --denoms or --denom.")
    denoms = [(f"H{i+1}", sp.sympify(d_str, locals=locals_map)) for i, d_str in enumerate(raw_denoms)]
    nbc, p1, p2, total = fold_mb_nbc_reduce(num_expr, denoms, vars_z, init_m=init_m, backend=args.backend)
    print(export_nbc_pfd(nbc, denom_map=dict(denoms), fmt=args.fmt))
    print(f"# terms={len(nbc)}, pass1={p1:.4f}s, pass2={p2:.4f}s, total={total:.4f}s", file=sys.stderr)
    return 0

  return 1


if __name__ == "__main__":
  raise SystemExit(main())
