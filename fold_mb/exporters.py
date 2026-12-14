"""Symbolic and numeric exporters for Mathematica, FORM, Maple, and JSON."""

from __future__ import annotations

import json
import re
from typing import Dict, Mapping, Sequence, Tuple

import sympy as sp


def _to_mathematica_expr(expr: sp.Expr) -> str:
  return sp.mathematica_code(sp.sympify(expr))


def _to_form_expr(expr: sp.Expr) -> str:
  s = str(sp.expand(expr))
  s = s.replace("**", "^")
  return s


def _to_maple_expr(expr: sp.Expr) -> str:
  s = str(sp.expand(expr))
  s = re.sub(r"\*\*", "^", s)
  return s


def export_nbc_pfd(
    nbc_dict: Mapping[Tuple[Tuple[str, int], ...], sp.Expr],
    denom_map: Mapping[str, sp.Expr] | None = None,
    fmt: str = "mathematica",
) -> str:
  """Export an NBC partial-fraction decomposition dict to Mathematica, FORM, Maple, or JSON."""
  fmt_l = fmt.lower().strip()
  items = sorted(nbc_dict.items(), key=lambda kv: (len(kv[0]), kv[0]))

  if fmt_l == "json":
    payload = []
    for key, num in items:
      names_tup, pows_tup = key if key else ((), ())
      payload.append({
          "denominators": [
              {"name": name, "power": int(power)}
              for name, power in zip(names_tup, pows_tup)
          ],
          "numerator": str(sp.expand(num)),
      })
    return json.dumps(payload, indent=2)

  terms = []
  for key, num in items:
    if not key:
      den_expr = sp.Integer(1)
      names_tup, pows_tup = (), ()
    else:
      names_tup, pows_tup = key
      den_factors = []
      for name, power in zip(names_tup, pows_tup):
        base = denom_map[name] if (denom_map and name in denom_map) else sp.Symbol(name)
        den_factors.append(base ** int(power))
      den_expr = sp.Mul(*den_factors)
    term_expr = sp.sympify(num) / den_expr
    if fmt_l in ("mathematica", "wl", "mma"):
      terms.append(_to_mathematica_expr(term_expr))
    elif fmt_l == "form":
      num_s = _to_form_expr(num)
      if not names_tup:
        terms.append(f"({num_s})")
      else:
        den_s = " * ".join(
            f"den({name})^{int(power)}"
            if denom_map is None
            else f"({_to_form_expr(denom_map[name])})^(-{int(power)})"
            for name, power in zip(names_tup, pows_tup)
        )
        if denom_map is None:
          terms.append(f"({num_s}) / ({den_s})")
        else:
          terms.append(f"({num_s}) * {den_s}")
    elif fmt_l == "maple":
      terms.append(_to_maple_expr(term_expr))
    else:
      raise ValueError(f"Unsupported export format '{fmt}'. Use mathematica, form, maple, or json.")

  if not terms:
    return "0" if fmt_l != "form" else "Local FOLDNBC = 0;\n.end"

  joined = " + ".join(terms)
  if fmt_l == "form":
    return f"Local FOLDNBC =\n  {joined};\n.end"
  return joined


def export_laurent_series(
    expr: sp.Expr,
    eps_sym: sp.Symbol,
    fmt: str = "mathematica",
) -> str:
  """Export an epsilon-expanded Laurent polynomial/series to Mathematica, FORM, Maple, or JSON."""
  fmt_l = fmt.lower().strip()
  collected = sp.collect(sp.expand(expr), eps_sym)
  if fmt_l == "json":
    poly_dict = sp.expand(expr).as_coefficients_dict(eps_sym)
    out = {}
    for term, coeff in poly_dict.items():
      if not term.has(eps_sym):
        deg = 0
      elif term == eps_sym:
        deg = 1
      elif term.is_Pow and term.base == eps_sym:
        deg = int(term.exp)
      else:
        _, exp = term.as_coeff_exponent(eps_sym)
        deg = int(exp)
      out[str(deg)] = str(coeff)
    return json.dumps({"eps_symbol": str(eps_sym), "coefficients": out}, indent=2)
  if fmt_l in ("mathematica", "wl", "mma"):
    return _to_mathematica_expr(collected)
  if fmt_l == "form":
    return f"Local FOLDLaurent = {_to_form_expr(collected)};\n.end"
  if fmt_l == "maple":
    return _to_maple_expr(collected)
  raise ValueError(f"Unsupported export format '{fmt}'.")


def export_diff_eq(
    A_dict: Mapping[sp.Symbol, sp.Matrix],
    masters: Sequence[object],
    fmt: str = "mathematica",
) -> str:
  """Export Gauss-Manin connection matrices A_x(X, eps) in Mathematica or JSON format."""
  fmt_l = fmt.lower().strip()
  if fmt_l == "json":
    payload = {
        "masters": [str(m) for m in masters],
        "connections": {
            str(var): [[str(mat[i, j]) for j in range(mat.cols)] for i in range(mat.rows)]
            for var, mat in A_dict.items()
        },
    }
    return json.dumps(payload, indent=2)
  if fmt_l in ("mathematica", "wl", "mma"):
    lines = [f"masters = {{{', '.join(str(m) for m in masters)}}};"]
    for var, mat in A_dict.items():
      rows = [
          "{" + ", ".join(_to_mathematica_expr(mat[i, j]) for j in range(mat.cols)) + "}"
          for i in range(mat.rows)
      ]
      lines.append(f"A[{_to_mathematica_expr(var)}] = {{{', '.join(rows)}}};")
    return "\n".join(lines)
  if fmt_l == "maple":
    lines = [f"masters := [{', '.join(str(m) for m in masters)}]:"]
    for var, mat in A_dict.items():
      rows = [
          "[" + ", ".join(_to_maple_expr(mat[i, j]) for j in range(mat.cols)) + "]"
          for i in range(mat.rows)
      ]
      lines.append(f"A_{var} := Matrix([{', '.join(rows)}]):")
    return "\n".join(lines)
  raise ValueError(f"Unsupported diff_eq export format '{fmt}'. Use mathematica, maple, or json.")
