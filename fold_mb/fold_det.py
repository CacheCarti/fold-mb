"""FOLD-Det: Gröbner-free Eagon-Northcott Minor Syzygies & MIMO Control PFD.

Phase 2 of the universal FOLD roadmap:
  1. Generalizes square symmetric Gram syzygies to arbitrary m x n rectangular
     and skew-symmetric rank-t minor ideals I_t(M(x)) via exact Eagon-Northcott
     / Laplace-expansion identities (zero Buchberger S-polynomials).
  2. Provides MIMO Control Theory multivariate rational transfer-matrix PFD and
     Bezout coprimeness certification via NBC + F_p Nullstellensatz.
"""

from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp


def _submatrix_minors(
    mat: sp.Matrix, t_size: int
) -> Tuple[List[Tuple[Tuple[int, ...], Tuple[int, ...]]], List[sp.Expr]]:
  """Compute all t_size x t_size minors of mat, indexed by (row_tuple, col_tuple)."""
  m_rows, n_cols = mat.rows, mat.cols
  if t_size < 1 or t_size > min(m_rows, n_cols):
    raise ValueError(f"minor size {t_size} out of bounds for {m_rows}x{n_cols} matrix.")

  keys: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
  exprs: List[sp.Expr] = []
  for r_tup in combinations(range(m_rows), t_size):
    for c_tup in combinations(range(n_cols), t_size):
      sub = mat[list(r_tup), list(c_tup)]
      keys.append((r_tup, c_tup))
      exprs.append(sp.expand(sub.det()))
  return keys, exprs


def eagon_northcott_syzygies(
    mat: sp.Matrix,
    minor_size: Optional[int] = None,
    verify: bool = True,
) -> Dict[str, object]:
  """Construct exact Eagon-Northcott / Laplace-expansion syzygies for t-minors of mat."""
  m_rows, n_cols = mat.rows, mat.cols
  t_size = min(m_rows, n_cols) if minor_size is None else int(minor_size)
  minor_keys, minor_exprs = _submatrix_minors(mat, t_size)
  key_to_idx = {k: idx for idx, k in enumerate(minor_keys)}

  syzygies: List[Dict[int, sp.Expr]] = []

  if n_cols >= t_size + 1:
    for r_tup in combinations(range(m_rows), t_size):
      for c_ext in combinations(range(n_cols), t_size + 1):
        for r_rep in r_tup:
          syz: Dict[int, sp.Expr] = {}
          for pos, c_drop in enumerate(c_ext):
            c_sub = tuple(c for c in c_ext if c != c_drop)
            m_idx = key_to_idx[(r_tup, c_sub)]
            sign = -1 if (pos % 2) else 1
            coeff = sp.expand(sign * mat[r_rep, c_drop])
            if coeff != 0:
              syz[m_idx] = sp.expand(syz.get(m_idx, sp.Integer(0)) + coeff)
          syz = {k: v for k, v in syz.items() if v != 0}
          if syz:
            if verify:
              res = sum(c * minor_exprs[idx] for idx, c in syz.items())
              if sp.expand(res) != 0:
                raise RuntimeError("Eagon-Northcott row syzygy identity failed.")
            syzygies.append(syz)

  if m_rows >= t_size + 1:
    for r_ext in combinations(range(m_rows), t_size + 1):
      for c_tup in combinations(range(n_cols), t_size):
        for c_rep in c_tup:
          syz = {}
          for pos, r_drop in enumerate(r_ext):
            r_sub = tuple(r for r in r_ext if r != r_drop)
            m_idx = key_to_idx[(r_sub, c_tup)]
            sign = -1 if (pos % 2) else 1
            coeff = sp.expand(sign * mat[r_drop, c_rep])
            if coeff != 0:
              syz[m_idx] = sp.expand(syz.get(m_idx, sp.Integer(0)) + coeff)
          syz = {k: v for k, v in syz.items() if v != 0}
          if syz:
            if verify:
              res = sum(c * minor_exprs[idx] for idx, c in syz.items())
              if sp.expand(res) != 0:
                raise RuntimeError("Eagon-Northcott column syzygy identity failed.")
            syzygies.append(syz)

  return {
      "minor_size": t_size,
      "minor_keys": minor_keys,
      "minors": minor_exprs,
      "n_minors": len(minor_exprs),
      "n_syzygies": len(syzygies),
      "syzygies": syzygies,
  }


def mimo_transfer_pfd(
    transfer_matrix: sp.Matrix,
    vars_s: Sequence[sp.Symbol],
    max_null_deg: int = 3,
) -> Dict[str, object]:
  """MIMO Control Theory multivariate rational transfer-matrix PFD & coprimeness check."""
  from .nbc_pfd import fold_mb_nbc_reduce
  from .nonlinear import stratified_nonlinear_pfd

  vars_t = tuple(vars_s)
  rows, cols = transfer_matrix.rows, transfer_matrix.cols
  decomposed = [[None for _ in range(cols)] for _ in range(rows)]
  stats = {"linear_entries": 0, "nonlinear_entries": 0, "spurious_denoms": 0}

  for i in range(rows):
    for j in range(cols):
      entry = sp.together(transfer_matrix[i, j])
      num, den = sp.fraction(entry)
      num = sp.expand(num)
      den = sp.expand(den)
      if num == 0:
        decomposed[i][j] = {"type": "zero", "terms": {(): sp.Integer(0)}, "denoms": []}
        continue
      if not (den.free_symbols & set(vars_t)):
        decomposed[i][j] = {"type": "poly", "terms": {(): sp.expand(num / den)}, "denoms": []}
        continue

      fac_const, fac_list = sp.factor_list(den, *vars_t)
      den_exprs = []
      den_pows = []
      const_factor = fac_const
      for base, exp in fac_list:
        if not (base.free_symbols & set(vars_t)):
          const_factor *= base**exp
        else:
          den_exprs.append(sp.expand(base))
          den_pows.append(int(exp))

      num_adj = sp.expand(num / const_factor)
      all_linear = all(sp.Poly(d, *vars_t).total_degree() <= 1 for d in den_exprs)

      if all_linear and len(den_exprs) > 0:
        forms = [(f"P{k}", d) for k, d in enumerate(den_exprs)]
        nbc, _, _, _ = fold_mb_nbc_reduce(num_adj, forms, vars_t, init_m=tuple(den_pows))
        decomposed[i][j] = {"type": "linear_nbc", "terms": nbc, "denoms": forms}
        stats["linear_entries"] += 1
      else:
        terms_nl, dlist_nl, nl_stats = stratified_nonlinear_pfd(
            num_adj, den_exprs, vars_t, init_m=den_pows, max_null_deg=max_null_deg
        )
        decomposed[i][j] = {"type": "nonlinear_pfd", "terms": terms_nl, "denoms": dlist_nl}
        stats["nonlinear_entries"] += 1
        stats["spurious_denoms"] += nl_stats["spurious_denoms"]

  return {"shape": (rows, cols), "entries": decomposed, "stats": stats}
