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
  p_pfd.add_argument("--num", required=True, help="Numerator polynomial in vars.")
  p_pfd.add_argument("--denoms", default=None, help="Comma-separated linear denominators (e.g. '-z1,-z2,1+z1+z2').")
  p_pfd.add_argument("--denom", action="append", default=[], help="Linear denominator (repeatable; use --denom=-z1 for leading minus).")
  p_pfd.add_argument("--vars", required=True, help="Comma-separated variable names (e.g. z1,z2).")
  p_pfd.add_argument("--backend", default="auto", choices=["auto", "flint", "modp", "sympy"])
  p_pfd.add_argument("--fmt", default="mathematica", choices=["mathematica", "form", "maple", "json"])

  args = parser.parse_args(argv)
  if args.cmd == "info":
    try:
      import flint
      flint_ver = getattr(flint, "__version__", "installed")
    except ImportError:
      flint_ver = "not installed"
    print(f"fold-mb {__version__} | Python {sys.version.split()[0]} | SymPy {sp.__version__} | python-flint {flint_ver}")
    return 0

  if args.cmd == "bench":
    try:
      from benchmarks.reproduce_benchmarks import run_reproduction_suite
      run_reproduction_suite()
    except ImportError:
      from .benchmarks_embedded import run_reproduction_suite
      run_reproduction_suite()
    return 0

  if args.cmd == "pfd":
    vars_z = tuple(sp.Symbol(v.strip()) for v in args.vars.split(",") if v.strip())
    locals_map = {str(v): v for v in vars_z}
    num_expr = sp.sympify(args.num, locals=locals_map)
    raw_denoms = list(args.denom)
    if args.denoms:
      raw_denoms.extend(x.strip() for x in args.denoms.split(",") if x.strip())
    if not raw_denoms:
      p_pfd.error("Provide at least one denominator via --denoms or --denom.")
    denoms = [(f"H{i+1}", sp.sympify(d_str, locals=locals_map)) for i, d_str in enumerate(raw_denoms)]
    nbc, p1, p2, total = fold_mb_nbc_reduce(num_expr, denoms, vars_z, backend=args.backend)
    print(export_nbc_pfd(nbc, denom_map=dict(denoms), fmt=args.fmt))
    print(f"# terms={len(nbc)}, pass1={p1:.4f}s, pass2={p2:.4f}s, total={total:.4f}s", file=sys.stderr)
    return 0

  return 1


if __name__ == "__main__":
  raise SystemExit(main())
