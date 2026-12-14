"""Determinantal nonlinear resultant PFD and Groebner-free Baikov syzygies."""

from __future__ import annotations

from itertools import combinations_with_replacement
from math import prod
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp
from sympy.polys.matrices import DomainMatrix

try:
  import flint

  HAS_FLINT = True
except ImportError:
  HAS_FLINT = False


def _sylvester_matrix_expr(
    f_poly: sp.Poly, g_poly: sp.Poly, var: sp.Symbol
) -> sp.Matrix:
  """Construct the (deg_f + deg_g) x (deg_f + deg_g) Sylvester matrix in var."""
  df = f_poly.degree(var)
  dg = g_poly.degree(var)
  if df <= 0 or dg <= 0:
    raise ValueError(f"Both polynomials must have positive degree in {var}.")

  f_coeffs = [sp.expand(f_poly.nth(df - k)) for k in range(df + 1)]
  g_coeffs = [sp.expand(g_poly.nth(dg - k)) for k in range(dg + 1)]

  rows = []
  for r in range(dg):
    rows.append([sp.Integer(0)] * r + f_coeffs + [sp.Integer(0)] * (dg - 1 - r))
  for r in range(df):
    rows.append([sp.Integer(0)] * r + g_coeffs + [sp.Integer(0)] * (df - 1 - r))
  return sp.Matrix(rows)


def sylvester_circuit_peel(
    d1: sp.Expr, d2: sp.Expr, var: sp.Symbol
) -> Tuple[sp.Expr, sp.Expr, sp.Expr]:
  """Compute exact cofactors (A1, A2, res) with A1*D1 + A2*D2 = res (free of var) via Cramer."""
  p1 = sp.Poly(sp.expand(d1), var)
  p2 = sp.Poly(sp.expand(d2), var)
  deg1 = p1.degree(var)
  deg2 = p2.degree(var)
  if deg1 <= 0 or deg2 <= 0:
    raise ValueError(f"Both denominators must depend on {var}.")

  s_mat = _sylvester_matrix_expr(p1, p2, var)
  res = sp.factor(s_mat.det())
  if res == 0:
    raise ValueError(f"Denominators share a non-trivial common factor in {var}.")

  size = deg1 + deg2
  rhs = sp.Matrix([sp.Integer(0)] * (size - 1) + [sp.Integer(1)])
  sol = s_mat.T.LUsolve(rhs)
  a1 = sp.expand(sum(sp.simplify(sol[r] * res) * var ** (deg2 - 1 - r) for r in range(deg2)))
  a2 = sp.expand(sum(sp.simplify(sol[deg2 + r] * res) * var ** (deg1 - 1 - r) for r in range(deg1)))

  if sp.expand(a1 * d1 + a2 * d2 - res) != 0:
    raise RuntimeError("Sylvester Cramer identity verification failed.")
  return a1, a2, sp.expand(res)


def fold_nonlinear_resultant_pfd(
    numerator: sp.Expr,
    denoms: Sequence[sp.Expr],
    vars_x: Sequence[sp.Symbol],
) -> Tuple[Dict[Tuple[Tuple[int, int], ...], sp.Expr], List[sp.Expr]]:
  """Groebner-free Leinartas PFD via hierarchical Sylvester resultant peeling."""
  vars_tuple = tuple(vars_x)
  denom_list: List[sp.Expr] = [sp.expand(d) for d in denoms]
  denom_index: Dict[sp.Expr, int] = {d: i for i, d in enumerate(denom_list)}

  def register_denom(expr: sp.Expr) -> int:
    expr = sp.expand(expr)
    if expr in denom_index:
      return denom_index[expr]
    for idx, existing in enumerate(denom_list):
      if sp.expand(expr - existing) == 0:
        denom_index[expr] = idx
        return idx
    idx = len(denom_list)
    denom_list.append(expr)
    denom_index[expr] = idx
    return idx

  init_powers: Dict[int, int] = {}
  for idx in range(len(denom_list)):
    init_powers[idx] = init_powers.get(idx, 0) + 1

  def _split_const_factor(expr: sp.Expr) -> Tuple[sp.Expr, List[Tuple[sp.Expr, int]]]:
    expr = sp.expand(expr)
    if not any(v in expr.free_symbols for v in vars_tuple):
      return expr, []
    fac = sp.factor_list(expr, *vars_tuple)
    const = fac[0]
    factors = []
    for base, exp in fac[1]:
      if not any(v in base.free_symbols for v in vars_tuple):
        const = const * (base ** exp)
      else:
        factors.append((sp.expand(base), int(exp)))
    return const, factors

  work: List[Tuple[Dict[int, int], sp.Expr]] = [(init_powers, sp.expand(numerator))]
  finished: Dict[Tuple[Tuple[int, int], ...], sp.Expr] = {}

  while work:
    pows, num = work.pop()
    num = sp.expand(num)
    if num == 0:
      continue

    active = [idx for idx, m in sorted(pows.items()) if m > 0]
    if not active:
      key = ()
      finished[key] = sp.simplify(finished.get(key, sp.Integer(0)) + num)
      continue

    peeled = False
    for v_pos, var in enumerate(vars_tuple):
      earlier_vars = set(vars_tuple[:v_pos])
      with_var = [
          idx
          for idx in active
          if var in denom_list[idx].free_symbols
          and not (denom_list[idx].free_symbols & earlier_vars)
      ]
      if len(with_var) >= 2:
        i1, i2 = with_var[0], with_var[1]
        a1, a2, res = sylvester_circuit_peel(denom_list[i1], denom_list[i2], var)
        const_res, res_factors = _split_const_factor(res)

        for branch_drop, cofactor in ((i1, a1), (i2, a2)):
          new_pows = dict(pows)
          new_pows[branch_drop] -= 1
          if new_pows[branch_drop] <= 0:
            del new_pows[branch_drop]
          for rf, r_exp in res_factors:
            r_idx = register_denom(rf)
            new_pows[r_idx] = new_pows.get(r_idx, 0) + r_exp
          new_num = sp.expand(num * cofactor) / const_res
          work.append((new_pows, new_num))
        peeled = True
        break

    if peeled:
      continue

    reduced_poly = False
    for idx in active:
      d_expr = denom_list[idx]
      # Only divide out purely univariate denominators (never re-introducing earlier vars)
      d_vars = d_expr.free_symbols & set(vars_tuple)
      if len(d_vars) == 1:
        var = next(iter(d_vars))
        if var in num.free_symbols:
          p_num = sp.Poly(num, var)
          p_den = sp.Poly(d_expr, var)
          if p_num.degree(var) >= p_den.degree(var) and p_den.LC().is_number:
            q_poly, r_poly = sp.div(p_num, p_den, var)
            if q_poly.as_expr() != 0:
              pows_q = dict(pows)
              pows_q[idx] -= 1
              if pows_q[idx] <= 0:
                del pows_q[idx]
              work.append((pows_q, sp.expand(q_poly.as_expr())))
              if r_poly.as_expr() != 0:
                work.append((dict(pows), sp.expand(r_poly.as_expr())))
              reduced_poly = True
              break

    if reduced_poly:
      continue

    key = tuple((idx, pows[idx]) for idx in sorted(pows) if pows[idx] > 0)
    finished[key] = sp.simplify(finished.get(key, sp.Integer(0)) + num)
    if finished[key] == 0:
      del finished[key]

  return finished, denom_list


def gram_matrix_from_scalar_products(
    n_loops: int,
    n_ext: int,
    z_vars: Sequence[sp.Symbol],
    scalar_product_map: Dict[Tuple[int, int], sp.Expr],
) -> sp.Matrix:
  """Build symmetric K x K Gram matrix G(z) where K = n_loops + n_ext."""
  k_dim = n_loops + n_ext
  g_mat = sp.zeros(k_dim, k_dim)
  for i in range(k_dim):
    for j in range(i, k_dim):
      if (i, j) in scalar_product_map:
        val = scalar_product_map[(i, j)]
      elif (j, i) in scalar_product_map:
        val = scalar_product_map[(j, i)]
      else:
        raise KeyError(f"Missing Gram entry for pair ({i}, {j}).")
      g_mat[i, j] = sp.expand(val)
      g_mat[j, i] = sp.expand(val)
  return g_mat


def _invert_gram_to_z_coeffs(
    g_mat: sp.Matrix,
    z_vars: Sequence[sp.Symbol],
    n_loops: int,
) -> List[sp.Matrix]:
  """Extract matrices C^(a) such that z_a = sum_{R,S} C^(a)_{RS} G_{RS}(z) + const."""
  k_dim = g_mat.rows
  n_z = len(z_vars)
  sym_pairs: List[Tuple[int, int]] = []
  for r in range(k_dim):
    for s in range(r, k_dim):
      if r < n_loops:
        sym_pairs.append((r, s))
  if len(sym_pairs) != n_z:
    raise ValueError(
        f"Expected {len(sym_pairs)} loop scalar products for L={n_loops}, K={k_dim}; got {n_z}."
    )

  m_rows = [[sp.expand(g_mat[r, s]).coeff(z) for z in z_vars] for r, s in sym_pairs]
  m_inv = sp.Matrix(m_rows).inv()

  c_mats: List[sp.Matrix] = []
  for a in range(n_z):
    c_a = sp.zeros(k_dim, k_dim)
    for p_idx, (r, s) in enumerate(sym_pairs):
      coeff = sp.simplify(m_inv[a, p_idx])
      if r == s:
        c_a[r, s] = coeff
      else:
        c_a[r, s] = coeff / 2
        c_a[s, r] = coeff / 2
    c_mats.append(c_a)
  return c_mats


def baikov_tangent_vectors(
    g_mat: sp.Matrix,
    z_vars: Sequence[sp.Symbol],
    n_loops: int,
    verify: bool = True,
) -> List[Tuple[Tuple[int, int], List[sp.Expr], sp.Expr]]:
  """Construct exact degree-1 Baikov IBP syzygy generators psi^(I,J)."""
  k_dim = g_mat.rows
  n_z = len(z_vars)
  c_mats = _invert_gram_to_z_coeffs(g_mat, z_vars, n_loops)

  b_det = sp.expand(g_mat.det()) if verify else None
  db_dz = [sp.diff(b_det, z) for z in z_vars] if verify else None

  generators: List[Tuple[Tuple[int, int], List[sp.Expr], sp.Expr]] = []
  for i_idx in range(n_loops):
    for j_idx in range(k_dim):
      psi_vec: List[sp.Expr] = []
      for a in range(n_z):
        c_a = c_mats[a]
        expr_a = sum(
            (c_a[i_idx, s_idx] + c_a[s_idx, i_idx]) * g_mat[j_idx, s_idx]
            for s_idx in range(k_dim)
        )
        psi_vec.append(sp.expand(expr_a))
      psi_0 = sp.Integer(-2 if i_idx == j_idx else 0)
      if verify:
        res = sum(psi_vec[a] * db_dz[a] for a in range(n_z)) + psi_0 * b_det
        if sp.expand(res) != 0:
          raise RuntimeError(f"Baikov syzygy identity failed for (I={i_idx}, J={j_idx}).")
      generators.append(((i_idx, j_idx), psi_vec, psi_0))
  return generators


def _monomials_up_to_deg(vars_z: Sequence[sp.Symbol], max_deg: int) -> List[sp.Expr]:
  monoms = [sp.Integer(1)]
  for deg in range(1, max_deg + 1):
    for comb in combinations_with_replacement(vars_z, deg):
      monoms.append(prod(comb))
  return monoms


def generate_baikov_cut_syzygies(
    g_mat: sp.Matrix,
    z_vars: Sequence[sp.Symbol],
    n_loops: int,
    cut_indices: Sequence[int],
    max_deg: int = 1,
    param_subs: Optional[Dict[sp.Symbol, sp.Rational]] = None,
    mod_prime: int = (1 << 61) - 1,
) -> Dict[str, object]:
  """Generate cut-compatible Baikov syzygies (z_e | phi_e for e in cut_indices)."""
  gens = baikov_tangent_vectors(g_mat, z_vars, n_loops, verify=False)
  monoms = _monomials_up_to_deg(z_vars, max_deg)
  n_gens = len(gens)
  n_monoms = len(monoms)
  n_cols = n_gens * n_monoms

  sub = param_subs or {}
  cut_list = list(cut_indices)
  eq_rows_sym: List[List[sp.Expr]] = []
  for e in cut_list:
    z_e = z_vars[e]
    other_z = [z for idx, z in enumerate(z_vars) if idx != e]
    monom_map: Dict[Tuple[int, ...], List[sp.Expr]] = {}

    for g_idx, (_, psi_vec, _) in enumerate(gens):
      psi_e_cut = sp.expand(psi_vec[e].subs(sub).subs(z_e, 0))
      if psi_e_cut == 0:
        continue
      for m_idx, mon in enumerate(monoms):
        mon_cut = sp.expand(mon.subs(z_e, 0))
        if mon_cut == 0:
          continue
        term = sp.expand(mon_cut * psi_e_cut)
        poly = sp.Poly(term, *other_z) if other_z else None
        col = g_idx * n_monoms + m_idx
        if poly is None:
          row = monom_map.setdefault((), [sp.Integer(0)] * n_cols)
          row[col] += term
        else:
          for exp_tup, c_val in poly.terms():
            row = monom_map.setdefault(exp_tup, [sp.Integer(0)] * n_cols)
            row[col] += c_val

    for row in monom_map.values():
      if any(v != 0 for v in row):
        eq_rows_sym.append(row)

  if not eq_rows_sym:
    return {
        "n_syzygies": n_cols,
        "syzygies": [
            ([sp.expand(mon * v) for v in psi_vec], sp.expand(mon * psi_0))
            for _, psi_vec, psi_0 in gens
            for mon in monoms
        ],
        "rank": 0,
        "backend": "trivial",
    }

  is_numeric = all(v.is_number for row in eq_rows_sym for v in row)
  backend = "sympy_dm"
  rank_fp = None
  if is_numeric and HAS_FLINT:
    n_rows = len(eq_rows_sym)
    flat_mod = []
    for row in eq_rows_sym:
      for v in row:
        q_v = sp.Rational(v)
        num_m = int(q_v.p) % mod_prime
        den_m = pow(int(q_v.q) % mod_prime, mod_prime - 2, mod_prime)
        flat_mod.append((num_m * den_m) % mod_prime)
    nm = flint.nmod_mat(n_rows, n_cols, flat_mod, mod_prime)
    _, nullity_fp = nm.nullspace()
    rank_fp = n_cols - nullity_fp
    backend = "flint_nmod_mat"

  dm = DomainMatrix.from_Matrix(sp.Matrix(eq_rows_sym))
  null_mat = dm.nullspace().to_Matrix()

  syzygies = []
  b_det = sp.expand(g_mat.subs(sub).det())
  db_dz = [sp.diff(b_det, z) for z in z_vars]

  for r_idx in range(null_mat.rows):
    coeffs = [null_mat[r_idx, c] for c in range(n_cols)]
    phi_vec = [sp.Integer(0)] * len(z_vars)
    phi_0 = sp.Integer(0)
    for g_idx, (_, psi_vec, psi_0) in enumerate(gens):
      p_ij = sp.expand(sum(coeffs[g_idx * n_monoms + m_idx] * monoms[m_idx] for m_idx in range(n_monoms)))
      if p_ij == 0:
        continue
      for a in range(len(z_vars)):
        phi_vec[a] = sp.expand(phi_vec[a] + p_ij * psi_vec[a].subs(sub))
      phi_0 = sp.expand(phi_0 + p_ij * psi_0)

    for e in cut_list:
      if sp.expand(phi_vec[e].subs(z_vars[e], 0)) != 0:
        raise RuntimeError(f"Cut divisibility failed for z_{e} in syzygy {r_idx}.")
    if is_numeric:
      id_res = sum(phi_vec[a] * db_dz[a] for a in range(len(z_vars))) + phi_0 * b_det
      if sp.expand(id_res) != 0:
        raise RuntimeError(f"Baikov syzygy identity failed on cut syzygy {r_idx}.")
    syzygies.append((phi_vec, phi_0))

  return {
      "n_syzygies": len(syzygies),
      "syzygies": syzygies,
      "rank": rank_fp if rank_fp is not None else len(eq_rows_sym),
      "backend": backend,
  }

