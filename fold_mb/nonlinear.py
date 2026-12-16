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
  if HAS_FLINT and all(v.is_Rational for row in m_rows for v in row):
    import flint

    flat = [flint.fmpq(int(sp.Rational(v).p), int(sp.Rational(v).q)) for row in m_rows for v in row]
    fm_inv = flint.fmpq_mat(n_z, n_z, flat).inv()
    m_inv_vals = [
        [sp.Rational(int(fm_inv[i, j].p), int(fm_inv[i, j].q)) for j in range(n_z)]
        for i in range(n_z)
    ]
  else:
    m_inv = sp.Matrix(m_rows).inv()
    m_inv_vals = [[sp.simplify(m_inv[i, j]) for j in range(n_z)] for i in range(n_z)]

  c_mats: List[sp.Matrix] = []
  for a in range(n_z):
    c_a = sp.zeros(k_dim, k_dim)
    for p_idx, (r, s) in enumerate(sym_pairs):
      coeff = m_inv_vals[a][p_idx]
      if coeff != 0:
        val = coeff if r == s else coeff / 2
        c_a[r, s] = val
        c_a[s, r] = val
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
  null_rows_q = None

  if is_numeric:
    from .finite_field import (
        PRIMES_61,
        crt_pair,
        rref_nullspace_modp_flint,
        wang_rational_reconstruct,
    )

    rat_rows = [[sp.Rational(v) for v in row] for row in eq_rows_sym]

    def _rows_modp(p):
      out_r = []
      for row in rat_rows:
        out_r.append([(int(q.p) * pow(int(q.q) % p, p - 2, p)) % p for q in row])
      return out_r

    p_idx = 0
    p0 = PRIMES_61[p_idx]
    p_idx += 1
    piv0, free0, bas0 = rref_nullspace_modp_flint(_rows_modp(p0), n_cols, p0)
    rank_fp = len(piv0)
    n_null = len(bas0)

    if n_null == 0:
      null_rows_q = []
    else:
      crt_bas = [list(vec) for vec in bas0]
      crt_mod = p0
      p_ver = PRIMES_61[p_idx]
      p_idx += 1
      piv_v, free_v, bas_v = rref_nullspace_modp_flint(_rows_modp(p_ver), n_cols, p_ver)
      while True:
        all_ok = (piv_v == piv0 and free_v == free0)
        cands = []
        if all_ok:
          for b_i in range(n_null):
            row_q = []
            for c_j in range(n_cols):
              rec = wang_rational_reconstruct(crt_bas[b_i][c_j], crt_mod)
              if rec is None:
                all_ok = False
                break
              rn, rd = rec
              if rd % p_ver == 0 or (rn * pow(rd % p_ver, p_ver - 2, p_ver)) % p_ver != bas_v[b_i][c_j]:
                all_ok = False
                break
              row_q.append(sp.Rational(rn, rd))
            if not all_ok:
              break
            cands.append(row_q)
        if all_ok:
          null_rows_q = cands
          break
        if p_idx >= len(PRIMES_61):
          raise RuntimeError("Exhausted 61-bit primes lifting Baikov RREF nullspace.")
        for b_i in range(n_null):
          for c_j in range(n_cols):
            crt_bas[b_i][c_j], _ = crt_pair(crt_bas[b_i][c_j], crt_mod, bas_v[b_i][c_j], p_ver)
        crt_mod *= p_ver
        p_ver = PRIMES_61[p_idx]
        p_idx += 1
        piv_v, free_v, bas_v = rref_nullspace_modp_flint(_rows_modp(p_ver), n_cols, p_ver)
    backend = "flint_nmod_rref_crt" if HAS_FLINT else "modp_rref_crt"
  else:
    dm = DomainMatrix.from_Matrix(sp.Matrix(eq_rows_sym))
    null_mat = dm.nullspace().to_Matrix()
    null_rows_q = [[null_mat[r_i, c] for c in range(n_cols)] for r_i in range(null_mat.rows)]

  syzygies = []
  if len(z_vars) <= 5:
    b_det = sp.expand(g_mat.subs(sub).det())
    db_dz = [sp.diff(b_det, z) for z in z_vars]
  else:
    b_det = None
    db_dz = None

  for r_idx, coeffs in enumerate(null_rows_q):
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
    if is_numeric and b_det is not None:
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


def nullstellensatz_peel_modp(
    denoms: Sequence[sp.Expr],
    vars_x: Sequence[sp.Symbol],
    max_deg: int = 3,
) -> Optional[List[sp.Expr]]:
  """Step 4 Tier 2: Spurious-pole-free F_p Nullstellensatz peel sum_i A_i(x) D_i(x) = 1.

  Uses canonical flint.nmod_mat.rref() (setting free variables to 0) + CRT/Wang
  lifting across 61-bit primes. Returns [A_1, ..., A_k] with zero spurious
  denominators, or None if 1 is not in <D_1, ..., D_k> up to max_deg.
  """
  from .finite_field import (
      PRIMES_61,
      crt_pair,
      rref_solve_modp_flint,
      wang_rational_reconstruct,
  )

  vars_t = tuple(vars_x)
  d_polys = [sp.Poly(sp.expand(d), *vars_t) for d in denoms]
  # Only supports numeric/rational coefficients over Q[vars_x]
  for dp in d_polys:
    if any(not c.is_Rational for _, c in dp.terms()):
      return None

  k_den = len(d_polys)
  d_terms = [[(exp_t, sp.Rational(c)) for exp_t, c in dp.terms()] for dp in d_polys]
  zero_exp = (0,) * len(vars_t)

  for deg_a in range(max_deg + 1):
    monoms = _monomials_up_to_deg(vars_t, deg_a)
    monom_exps = [
        sp.Poly(m, *vars_t).terms()[0][0] if m != 1 else zero_exp for m in monoms
    ]
    n_mon = len(monoms)
    n_cols = k_den * n_mon

    row_map: Dict[Tuple[int, ...], Dict[int, sp.Rational]] = {zero_exp: {}}
    for d_idx in range(k_den):
      for m_idx, m_exp in enumerate(monom_exps):
        col = d_idx * n_mon + m_idx
        for d_exp, d_coeff in d_terms[d_idx]:
          tot_exp = tuple(m_exp[j] + d_exp[j] for j in range(len(vars_t)))
          rdict = row_map.setdefault(tot_exp, {})
          rdict[col] = rdict.get(col, sp.Rational(0)) + d_coeff

    all_exps = sorted(row_map.keys())
    rhs_q = [sp.Rational(1) if e == zero_exp else sp.Rational(0) for e in all_exps]

    def _build_modp(p):
      a_rows = []
      b_vec = [int(r.p) % p for r in rhs_q]
      for e in all_exps:
        rdict = row_map[e]
        row = [0] * n_cols
        for col, qv in rdict.items():
          row[col] = (int(qv.p) * pow(int(qv.q) % p, p - 2, p)) % p
        a_rows.append(row)
      return a_rows, b_vec

    p_idx = 0
    p0 = PRIMES_61[p_idx]
    p_idx += 1
    a0, b0 = _build_modp(p0)
    sol0 = rref_solve_modp_flint(a0, b0, p0)
    if sol0 is None:
      continue

    crt_vals = list(sol0)
    crt_mod = p0
    p_ver = PRIMES_61[p_idx]
    p_idx += 1
    av, bv = _build_modp(p_ver)
    sol_ver = rref_solve_modp_flint(av, bv, p_ver)
    if sol_ver is None:
      continue

    rec_q = None
    while True:
      cands = []
      all_ok = True
      for idx in range(n_cols):
        rec = wang_rational_reconstruct(crt_vals[idx], crt_mod)
        if rec is None:
          all_ok = False
          break
        rn, rd = rec
        if rd % p_ver == 0 or (rn * pow(rd % p_ver, p_ver - 2, p_ver)) % p_ver != sol_ver[idx]:
          all_ok = False
          break
        cands.append(sp.Rational(rn, rd))
      if all_ok:
        rec_q = cands
        break
      if p_idx >= len(PRIMES_61):
        break
      crt_vals = [crt_pair(crt_vals[i], crt_mod, sol_ver[i], p_ver)[0] for i in range(n_cols)]
      crt_mod *= p_ver
      p_ver = PRIMES_61[p_idx]
      p_idx += 1
      av, bv = _build_modp(p_ver)
      sol_ver = rref_solve_modp_flint(av, bv, p_ver)
      if sol_ver is None:
        break

    if rec_q is not None:
      a_polys = []
      for d_idx in range(k_den):
        expr_a = sp.expand(
            sum(rec_q[d_idx * n_mon + m_idx] * monoms[m_idx] for m_idx in range(n_mon))
        )
        a_polys.append(expr_a)
      if sp.expand(sum(a_polys[i] * denoms[i] for i in range(k_den)) - 1) == 0:
        return a_polys
  return None


def adjugate_sylvester_peel(
    d1: sp.Expr, d2: sp.Expr, var: sp.Symbol
) -> Tuple[sp.Expr, sp.Expr, sp.Expr]:
  """Step 4 Tier 3: Pure polynomial Sylvester cofactor peel via last column of adj(S^T)."""
  p1 = sp.Poly(sp.expand(d1), var)
  p2 = sp.Poly(sp.expand(d2), var)
  deg1, deg2 = p1.degree(var), p2.degree(var)
  if deg1 <= 0 or deg2 <= 0:
    raise ValueError(f"Both denominators must depend on {var}.")

  s_mat = _sylvester_matrix_expr(p1, p2, var)
  size = deg1 + deg2
  res = sp.expand(s_mat.det())
  if res == 0:
    raise ValueError(f"Denominators share a non-trivial common factor in {var}.")

  # Last column of adj(S^T) has entry r = (-1)^(r + size - 1) * det(S^T minor dropping row size-1, col r)
  s_t = s_mat.T
  w_col = []
  for r_idx in range(size):
    minor = s_t.minor_submatrix(size - 1, r_idx)
    sign = -1 if ((size - 1 + r_idx) % 2) else 1
    w_col.append(sp.expand(sign * minor.det()))

  a1 = sp.expand(sum(w_col[r] * var ** (deg2 - 1 - r) for r in range(deg2)))
  a2 = sp.expand(sum(w_col[deg2 + r] * var ** (deg1 - 1 - r) for r in range(deg1)))
  if sp.expand(a1 * d1 + a2 * d2 - res) != 0:
    raise RuntimeError("Adjugate Sylvester identity verification failed.")
  return a1, a2, res


def stratified_nonlinear_pfd(
    numerator: sp.Expr,
    denoms: Sequence[sp.Expr],
    vars_x: Sequence[sp.Symbol],
    init_m: Optional[Sequence[int]] = None,
    max_null_deg: int = 3,
) -> Tuple[Dict[Tuple[Tuple[int, int], ...], sp.Expr], List[sp.Expr], Dict[str, int]]:
  """Step 4: 3-tier stratified nonlinear PFD (Tier 1 Linear NBC -> Tier 2 F_p Nullstellensatz -> Tier 3 Adjugate Sylvester)."""
  from .nbc_pfd import fold_mb_nbc_reduce

  vars_t = tuple(vars_x)
  r = len(vars_t)
  denom_list: List[sp.Expr] = [sp.expand(d) for d in denoms]
  denom_index: Dict[sp.Expr, int] = {d: i for i, d in enumerate(denom_list)}

  def _register(expr: sp.Expr) -> Tuple[sp.Expr, int]:
    expr = sp.expand(expr)
    if expr in denom_index:
      return sp.Integer(1), denom_index[expr]
    for idx, existing in enumerate(denom_list):
      if sp.expand(expr - existing) == 0:
        denom_index[expr] = idx
        return sp.Integer(1), idx
      if sp.expand(expr + existing) == 0:
        return sp.Integer(-1), idx
    idx = len(denom_list)
    denom_list.append(expr)
    denom_index[expr] = idx
    return sp.Integer(1), idx

  def _is_linear(expr: sp.Expr) -> bool:
    return sp.Poly(expr, *vars_t).total_degree() <= 1

  def _split_factors(expr: sp.Expr) -> Tuple[sp.Expr, List[Tuple[sp.Expr, int]]]:
    expr = sp.expand(expr)
    if not any(v in expr.free_symbols for v in vars_t):
      return expr, []
    fac = sp.factor_list(expr, *vars_t)
    const = fac[0]
    factors = []
    for base, exp in fac[1]:
      if not any(v in base.free_symbols for v in vars_t):
        const = const * (base ** exp)
      else:
        factors.append((sp.expand(base), int(exp)))
    return const, factors

  start_pows = (
      {i: 1 for i in range(len(denom_list))}
      if init_m is None
      else {i: int(m) for i, m in enumerate(init_m) if int(m) > 0}
  )

  work: List[Tuple[Dict[int, int], sp.Expr]] = [(start_pows, sp.expand(numerator))]
  finished: Dict[Tuple[Tuple[int, int], ...], sp.Expr] = {}
  stats = {"tier1_peels": 0, "tier2_peels": 0, "tier3_peels": 0, "spurious_denoms": 0}
  null_cache: Dict[Tuple[int, ...], Optional[List[sp.Expr]]] = {}

  while work:
    pows, num = work.pop()
    num = sp.expand(num)
    if num == 0:
      continue
    active = [idx for idx, m in sorted(pows.items()) if m > 0]
    if not active:
      finished[()] = sp.simplify(finished.get((), sp.Integer(0)) + num)
      continue

    lin_idx = [idx for idx in active if _is_linear(denom_list[idx])]
    if len(lin_idx) > 1:
      from .arrangement import HyperplaneArrangement

      lin_forms = [(f"L{idx}", denom_list[idx]) for idx in lin_idx]
      arr_lin = HyperplaneArrangement(lin_forms, vars_t)
      if arr_lin.find_circuit_mask((1 << len(lin_idx)) - 1) is not None:
        lin_m = tuple(pows[idx] for idx in lin_idx)
        nbc_lin, _, _, _ = fold_mb_nbc_reduce(sp.Integer(1), lin_forms, vars_t, init_m=lin_m)
        lbl_to_orig = {f"L{idx}": idx for idx in lin_idx}
        base_nonlin = {idx: pows[idx] for idx in active if idx not in lin_idx}
        for key_l, coeff_l in nbc_lin.items():
          new_p = dict(base_nonlin)
          if key_l not in ((), ((), ())):
            for lbl, pw in zip(key_l[0], key_l[1]):
              orig_i = lbl_to_orig[lbl]
              new_p[orig_i] = new_p.get(orig_i, 0) + int(pw)
          work.append((new_p, sp.expand(num * coeff_l)))
        stats["tier1_peels"] += 1
        continue

    if len(active) > r:
      act_key = tuple(active)
      if act_key not in null_cache:
        null_cache[act_key] = nullstellensatz_peel_modp(
            [denom_list[i] for i in active], vars_t, max_deg=max_null_deg
        )
      a_polys = null_cache[act_key]
      if a_polys is not None:
        for pos, drop_i in enumerate(active):
          if a_polys[pos] == 0:
            continue
          new_p = dict(pows)
          new_p[drop_i] -= 1
          if new_p[drop_i] <= 0:
            del new_p[drop_i]
          work.append((new_p, sp.expand(num * a_polys[pos])))
        stats["tier2_peels"] += 1
        continue

    if len(active) <= r:
      jac = sp.Matrix([[sp.diff(denom_list[i], v) for v in vars_t] for i in active])
      if jac.rank() == len(active):
        key = tuple((idx, pows[idx]) for idx in sorted(pows) if pows[idx] > 0)
        finished[key] = sp.simplify(finished.get(key, sp.Integer(0)) + num)
        if finished[key] == 0:
          del finished[key]
        continue

    peeled_t3 = False
    for v_pos, var in enumerate(vars_t):
      earlier = set(vars_t[:v_pos])
      with_var = [
          idx
          for idx in active
          if var in denom_list[idx].free_symbols
          and not (denom_list[idx].free_symbols & earlier)
      ]
      if len(with_var) >= 2:
        i1, i2 = with_var[0], with_var[1]
        a1, a2, res = adjugate_sylvester_peel(denom_list[i1], denom_list[i2], var)
        const_r, res_facs = _split_factors(res)
        for drop_i, cof in ((i1, a1), (i2, a2)):
          new_p = dict(pows)
          new_p[drop_i] -= 1
          if new_p[drop_i] <= 0:
            del new_p[drop_i]
          sign_acc = sp.Integer(1)
          for rf, rexp in res_facs:
            sgn, r_idx = _register(rf)
            if r_idx >= len(denoms):
              stats["spurious_denoms"] += 1
            if rexp % 2 == 1:
              sign_acc *= sgn
            new_p[r_idx] = new_p.get(r_idx, 0) + rexp
          work.append((new_p, sp.expand(num * cof * sign_acc) / const_r))
        stats["tier3_peels"] += 1
        peeled_t3 = True
        break

    if peeled_t3:
      continue

    key = tuple((idx, pows[idx]) for idx in sorted(pows) if pows[idx] > 0)
    finished[key] = sp.simplify(finished.get(key, sp.Integer(0)) + num)
    if finished[key] == 0:
      del finished[key]

  return finished, denom_list, stats


def _syzygy_templates(phi_vec, phi_0, z_vars, cut_set):
  """Precompute polynomial/rational templates for fast Baikov IBP instantiation at any seed."""
  n_z = len(z_vars)
  div_phi = sp.expand(sum(sp.diff(phi_vec[a], z_vars[a]) for a in range(n_z)))
  phi0_exp = sp.expand(phi_0)

  q_poly, r_const = [], []
  for a, z_a in enumerate(z_vars):
    if a in cut_set:
      q_poly.append(sp.Poly(sp.expand(phi_vec[a]), *z_vars).quo(sp.Poly(z_a, *z_vars)).as_expr())
      r_const.append(sp.Integer(0))
    else:
      rem = sp.expand(phi_vec[a].subs(z_a, 0))
      quo = sp.Poly(sp.expand(phi_vec[a] - rem), *z_vars).quo(sp.Poly(z_a, *z_vars)).as_expr()
      q_poly.append(sp.expand(quo))
      r_const.append(rem)
  return div_phi, phi0_exp, q_poly, r_const


def _instantiate_baikov_ibp(
    tmpl, z_vars, nu_seed, gamma_val, cut_set, drop_subsectors=True
):
  """Instantiate one exact Baikov IBP equation {nu': coeff} at nu_seed."""
  div_phi, phi0_exp, q_poly, r_const = tmpl
  n_z = len(z_vars)

  poly_part = sp.expand(
      div_phi - gamma_val * phi0_exp - sum(nu_seed[a] * q_poly[a] for a in range(n_z) if nu_seed[a] != 0)
  )
  eq: Dict[Tuple[int, ...], sp.Rational] = {}

  if poly_part != 0:
    p_obj = sp.Poly(poly_part, *z_vars)
    for exp_t, c in p_obj.terms():
      nu_t = tuple(nu_seed[j] - exp_t[j] for j in range(n_z))
      if drop_subsectors and any(nu_t[e] <= 0 for e in cut_set):
        continue
      eq[nu_t] = eq.get(nu_t, sp.Rational(0)) + sp.Rational(c)

  for a in range(n_z):
    if nu_seed[a] != 0 and r_const[a] != 0:
      p_r = sp.Poly(sp.expand(-nu_seed[a] * r_const[a]), *z_vars)
      for exp_t, c in p_r.terms():
        nu_t = tuple(
            (nu_seed[j] + 1 if j == a else nu_seed[j] - exp_t[j]) for j in range(n_z)
        )
        if drop_subsectors and any(nu_t[e] <= 0 for e in cut_set):
          continue
        eq[nu_t] = eq.get(nu_t, sp.Rational(0)) + sp.Rational(c)

  return {k: v for k, v in eq.items() if v != 0}


def solve_baikov_spanning_cut_laporta(
    g_mat: sp.Matrix,
    z_vars: Sequence[sp.Symbol],
    n_loops: int,
    cut_indices: Sequence[int],
    param_subs: Dict[sp.Symbol, sp.Rational],
    d_val: sp.Rational = sp.Rational(17, 4),
    seeds: Optional[Sequence[Tuple[int, ...]]] = None,
    targets: Optional[Sequence[Tuple[int, ...]]] = None,
    max_deg: int = 1,
) -> Dict[str, object]:
  """Step C: Finite-field Spanning-Cut Baikov Laporta reducer via flint.nmod_mat.rref() + CRT/Wang."""
  import time
  from .finite_field import (
      PRIMES_61,
      crt_pair,
      rref_nullspace_modp_flint,
      wang_rational_reconstruct,
  )

  t0 = time.perf_counter()
  z_vars = tuple(z_vars)
  n_z = len(z_vars)
  cut_set = set(cut_indices)
  k_dim = g_mat.rows
  gamma_val = sp.Rational(d_val - k_dim - 1, 2)

  syz_res = generate_baikov_cut_syzygies(
      g_mat, z_vars, n_loops, cut_indices, max_deg=max_deg, param_subs=param_subs
  )
  t_syz = time.perf_counter() - t0
  if syz_res["n_syzygies"] == 0:
    return {"reductions": {}, "masters": [], "n_syzygies": 0, "n_eqs": 0, "t_syz": t_syz, "t_solve": 0.0}

  t1 = time.perf_counter()
  tmpls = [_syzygy_templates(phi, phi0, z_vars, cut_set) for phi, phi0 in syz_res["syzygies"]]

  if seeds is None:
    base = tuple(1 if i in cut_set else 0 for i in range(n_z))
    seeds_list = [base]
    for i in range(n_z):
      s_p = list(base)
      s_p[i] = s_p[i] + 1 if i in cut_set else -1
      seeds_list.append(tuple(s_p))
  else:
    seeds_list = [tuple(s) for s in seeds]

  eqs = []
  all_integrals = set()
  for sd in seeds_list:
    for tmpl in tmpls:
      eq = _instantiate_baikov_ibp(tmpl, z_vars, sd, gamma_val, cut_set)
      if eq:
        eqs.append(eq)
        all_integrals.update(eq.keys())

  if not eqs:
    return {"reductions": {}, "masters": [], "n_syzygies": syz_res["n_syzygies"], "n_eqs": 0, "t_syz": t_syz, "t_solve": 0.0}

  def _complexity(nu_t):
    dots = sum(max(0, nu_t[i] - 1) for i in range(n_z) if i in cut_set) + sum(
        max(0, nu_t[i]) for i in range(n_z) if i not in cut_set
    )
    isps = sum(max(0, -nu_t[i]) for i in range(n_z) if i not in cut_set)
    return (dots + isps, sum(abs(x) for x in nu_t), nu_t)

  ordered_ints = sorted(all_integrals, key=_complexity, reverse=True)
  col_of = {nu_t: idx for idx, nu_t in enumerate(ordered_ints)}
  n_cols = len(ordered_ints)

  def _get_rref(p):
    rows_m = []
    for eq in eqs:
      row = [0] * n_cols
      for nu_t, qv in eq.items():
        row[col_of[nu_t]] = (int(qv.p) * pow(int(qv.q) % p, p - 2, p)) % p
      rows_m.append(row)
    if HAS_FLINT:
      m_fp = flint.nmod_mat(len(rows_m), n_cols, [x for r in rows_m for x in r], p)
      rf, rk = m_fp.rref()
      return [[int(rf[i, j]) for j in range(n_cols)] for i in range(rk)]
    piv_t, _, _ = rref_nullspace_modp_flint(rows_m, n_cols, p)
    raise RuntimeError("python-flint required for fast RREF Laporta lifting.")

  p0 = PRIMES_61[0]
  rref0 = _get_rref(p0)
  piv_cols = []
  for r_i in range(len(rref0)):
    for c_j in range(n_cols):
      if rref0[r_i][c_j] != 0:
        piv_cols.append(c_j)
        break
  piv_set = set(piv_cols)
  master_cols = [c for c in range(n_cols) if c not in piv_set]
  masters = [ordered_ints[c] for c in master_cols]

  crt_coeffs = [[(p0 - rref0[r_i][mc]) % p0 for mc in master_cols] for r_i in range(len(piv_cols))]
  crt_mod = p0
  p_idx = 1
  p_ver = PRIMES_61[p_idx]
  p_idx += 1
  rref_v = _get_rref(p_ver)
  ver_coeffs = [[(p_ver - rref_v[r_i][mc]) % p_ver for mc in master_cols] for r_i in range(len(piv_cols))]

  lifted_q = None
  while True:
    all_ok = len(rref_v) == len(piv_cols)
    cands = []
    if all_ok:
      for r_i in range(len(piv_cols)):
        row_q = []
        for m_pos in range(len(master_cols)):
          rec = wang_rational_reconstruct(crt_coeffs[r_i][m_pos], crt_mod)
          if rec is None:
            all_ok = False
            break
          rn, rd = rec
          if rd % p_ver == 0 or (rn * pow(rd % p_ver, p_ver - 2, p_ver)) % p_ver != ver_coeffs[r_i][m_pos]:
            all_ok = False
            break
          row_q.append(sp.Rational(rn, rd))
        if not all_ok:
          break
        cands.append(row_q)
    if all_ok:
      lifted_q = cands
      break
    if p_idx >= len(PRIMES_61):
      raise RuntimeError("Exhausted 61-bit primes in Baikov Laporta CRT reconstruction.")
    for r_i in range(len(piv_cols)):
      for m_pos in range(len(master_cols)):
        crt_coeffs[r_i][m_pos], _ = crt_pair(crt_coeffs[r_i][m_pos], crt_mod, ver_coeffs[r_i][m_pos], p_ver)
    crt_mod *= p_ver
    p_ver = PRIMES_61[p_idx]
    p_idx += 1
    rref_v = _get_rref(p_ver)
    ver_coeffs = [[(p_ver - rref_v[r_i][mc]) % p_ver for mc in master_cols] for r_i in range(len(piv_cols))]

  reductions = {m: {m: sp.Integer(1)} for m in masters}
  for r_i, p_col in enumerate(piv_cols):
    rmap = {ordered_ints[master_cols[m_pos]]: lifted_q[r_i][m_pos] for m_pos in range(len(master_cols)) if lifted_q[r_i][m_pos] != 0}
    reductions[ordered_ints[p_col]] = rmap
  if targets is not None:
    reductions = {t: reductions[t] for t in targets if t in reductions}

  return {
      "reductions": reductions,
      "masters": masters,
      "n_syzygies": syz_res["n_syzygies"],
      "n_eqs": len(eqs),
      "n_integrals": n_cols,
      "t_syz": t_syz,
      "t_solve": time.perf_counter() - t1,
      "backend": "flint_nmod_rref_crt",
  }


def _lift_glued_sector_rref(eqs_glued, ordered_cols, n_in_sector, sparse="auto"):
  """Lift RREF of one glued sector across 61-bit primes via sparse Markowitz/Wiedemann or FLINT."""
  from .finite_field import (
      PRIMES_61,
      SparseModPMatrix,
      crt_pair,
      rref_solve_modp_flint,
      sparse_markowitz_solve_modp,
      wang_rational_reconstruct,
      wiedemann_solve_modp,
  )

  col_of = {nu_t: idx for idx, nu_t in enumerate(ordered_cols)}
  n_cols = len(ordered_cols)

  def _get_rref_flint(p):
    rows_m = []
    for eq in eqs_glued:
      row = [0] * n_cols
      for nu_t, qv in eq.items():
        row[col_of[nu_t]] = (int(qv.p) * pow(int(qv.q) % p, p - 2, p)) % p
      rows_m.append(row)
    if HAS_FLINT:
      m_fp = flint.nmod_mat(len(rows_m), n_cols, [x for r in rows_m for x in r], p)
      rf, rk = m_fp.rref()
      return [[int(rf[i, j]) for j in range(n_cols)] for i in range(rk)]
    raise RuntimeError("python-flint required for multi-cut gluing RREF lifting.")

  def _solve_free_coeffs_sparse(p, piv_cols, free_cols, piv_rows_idx):
    # Extract square r_piv x r_piv sparse matrix P on piv_rows_idx x piv_cols
    r_piv = len(piv_cols)
    p_map = {c: idx for idx, c in enumerate(piv_cols)}
    p_row_dicts = []
    for r_orig in piv_rows_idx:
      eq = eqs_glued[r_orig]
      rd = {}
      for nu_t, qv in eq.items():
        c = col_of[nu_t]
        if c in p_map:
          vm = (int(qv.p) * pow(int(qv.q) % p, p - 2, p)) % p
          if vm != 0:
            rd[p_map[c]] = vm
      p_row_dicts.append(rd)

    smat = SparseModPMatrix(r_piv, r_piv, p_row_dicts, p)
    # Solve P * x_fc = -M[:, fc] mod p for each free column using Wiedemann/Markowitz
    cols_out = [[] for _ in range(r_piv)]
    for fc in free_cols:
      nu_fc = ordered_cols[fc]
      rhs_neg = [
          (p - (int(eqs_glued[r_orig][nu_fc].p) * pow(int(eqs_glued[r_orig][nu_fc].q) % p, p - 2, p)) % p) % p
          if nu_fc in eqs_glued[r_orig] else 0
          for r_orig in piv_rows_idx
      ]
      sol_fc = sparse_markowitz_solve_modp(
          [dict(rd) for rd in p_row_dicts], rhs_neg, r_piv, p
      )
      if sol_fc is None:
        sol_fc = wiedemann_solve_modp(smat, rhs_neg, p)
      for r_i in range(r_piv):
        cols_out[r_i].append(sol_fc[r_i] % p)
    return cols_out

  use_sparse = (sparse is True) or (sparse == "auto" and n_cols > 150)

  p0 = PRIMES_61[0]
  rref0 = _get_rref_flint(p0)
  piv_cols = []
  for r_i in range(len(rref0)):
    for c_j in range(n_cols):
      if rref0[r_i][c_j] != 0:
        piv_cols.append(c_j)
        break
  piv_set = set(piv_cols)
  free_cols = [c for c in range(n_cols) if c not in piv_set]
  new_sec_masters = [ordered_cols[c] for c in free_cols if c < n_in_sector]

  # Pick independent pivot rows if using sparse Wiedemann/Markowitz lifting on subsequent primes
  piv_rows_idx = None
  if use_sparse and HAS_FLINT and len(piv_cols) > 0:
    # Transpose to find independent row indices via flint.nmod_mat.rref
    p_map = {c: idx for idx, c in enumerate(piv_cols)}
    t_rows = [[0] * len(eqs_glued) for _ in range(len(piv_cols))]
    for r_orig, eq in enumerate(eqs_glued):
      for nu_t, qv in eq.items():
        c = col_of[nu_t]
        if c in p_map:
          t_rows[p_map[c]][r_orig] = (int(qv.p) * pow(int(qv.q) % p0, p0 - 2, p0)) % p0
    t_mat = flint.nmod_mat(len(piv_cols), len(eqs_glued), [x for r in t_rows for x in r], p0)
    trf, trk = t_mat.rref()
    if trk == len(piv_cols):
      piv_rows_idx = [next(j for j in range(len(eqs_glued)) if int(trf[i, j]) != 0) for i in range(trk)]

  crt_coeffs = [[(p0 - rref0[r_i][fc]) % p0 for fc in free_cols] for r_i in range(len(piv_cols))]
  crt_mod = p0
  p_idx = 1
  p_ver = PRIMES_61[p_idx]
  p_idx += 1

  if piv_rows_idx is not None:
    ver_coeffs = _solve_free_coeffs_sparse(p_ver, piv_cols, free_cols, piv_rows_idx)
    len_match = True
  else:
    rref_v = _get_rref_flint(p_ver)
    ver_coeffs = [[(p_ver - rref_v[r_i][fc]) % p_ver for fc in free_cols] for r_i in range(len(piv_cols))]
    len_match = (len(rref_v) == len(piv_cols))

  while True:
    all_ok = len_match
    cands = []
    if all_ok:
      for r_i in range(len(piv_cols)):
        row_q = []
        for f_pos in range(len(free_cols)):
          rec = wang_rational_reconstruct(crt_coeffs[r_i][f_pos], crt_mod)
          if rec is None:
            all_ok = False
            break
          rn, rd = rec
          if rd % p_ver == 0 or (rn * pow(rd % p_ver, p_ver - 2, p_ver)) % p_ver != ver_coeffs[r_i][f_pos]:
            all_ok = False
            break
          row_q.append(sp.Rational(rn, rd))
        if not all_ok:
          break
        cands.append(row_q)
    if all_ok:
      return piv_cols, free_cols, new_sec_masters, cands
    if p_idx >= len(PRIMES_61):
      raise RuntimeError("Exhausted 61-bit primes in multi-cut spanning-cut gluing.")
    for r_i in range(len(piv_cols)):
      for f_pos in range(len(free_cols)):
        crt_coeffs[r_i][f_pos], _ = crt_pair(crt_coeffs[r_i][f_pos], crt_mod, ver_coeffs[r_i][f_pos], p_ver)
    crt_mod *= p_ver
    p_ver = PRIMES_61[p_idx]
    p_idx += 1
    if piv_rows_idx is not None:
      ver_coeffs = _solve_free_coeffs_sparse(p_ver, piv_cols, free_cols, piv_rows_idx)
      len_match = True
    else:
      rref_v = _get_rref_flint(p_ver)
      ver_coeffs = [[(p_ver - rref_v[r_i][fc]) % p_ver for fc in free_cols] for r_i in range(len(piv_cols))]
      len_match = (len(rref_v) == len(piv_cols))


def _expr_to_exp_dict(expr, z_vars):
  """Convert a SymPy Expr or flint.fmpq_mpoly into {exp_tuple: sp.Rational}."""
  if hasattr(expr, "to_dict"):
    return {
        tuple(int(e) for e in mon): sp.Rational(int(cq.p), int(cq.q))
        for mon, cq in expr.to_dict().items()
        if cq != 0
    }
  if expr == 0:
    return {}
  p = sp.Poly(sp.expand(expr), *z_vars)
  return {tuple(int(e) for e in m): sp.Rational(c) for m, c in p.terms() if c != 0}


def _syzygy_templates_fast(phi_vec, phi_0, z_vars, cut_set):
  """Zero-SymPy-loop tuple-dict templates for Baikov IBP instantiation."""
  n_z = len(z_vars)
  base_dict: Dict[Tuple[int, ...], sp.Rational] = {}
  phi0_d = _expr_to_exp_dict(phi_0, z_vars)

  q_dicts: List[List[Tuple[Tuple[int, ...], sp.Rational]]] = [[] for _ in range(n_z)]
  r_dicts: List[List[Tuple[Tuple[int, ...], sp.Rational]]] = [[] for _ in range(n_z)]

  for a in range(n_z):
    pa_d = _expr_to_exp_dict(phi_vec[a], z_vars)
    for exp_t, c in pa_d.items():
      ea = exp_t[a]
      if ea > 0:
        e_dec = list(exp_t)
        e_dec[a] = ea - 1
        e_dec_t = tuple(e_dec)
        base_dict[e_dec_t] = base_dict.get(e_dec_t, sp.Rational(0)) + ea * c
        q_dicts[a].append((e_dec_t, c))
      elif a not in cut_set:
        r_dicts[a].append((exp_t, c))

  return base_dict, phi0_d, q_dicts, r_dicts


def _instantiate_baikov_ibp_fast(
    tmpl_fast, nu_seed, gamma_val, cut_set, drop_subsectors=True
):
  """Instantiate one Baikov IBP equation {nu': coeff} purely via tuple arithmetic."""
  base_dict, phi0_d, q_dicts, r_dicts = tmpl_fast
  n_z = len(nu_seed)
  eq: Dict[Tuple[int, ...], sp.Rational] = {}

  for exp_t, c in base_dict.items():
    if c != 0:
      nu_t = tuple(nu_seed[j] - exp_t[j] for j in range(n_z))
      if drop_subsectors and any(nu_t[e] <= 0 for e in cut_set):
        continue
      eq[nu_t] = eq.get(nu_t, sp.Rational(0)) + c

  if gamma_val != 0:
    for exp_t, c in phi0_d.items():
      if c != 0:
        nu_t = tuple(nu_seed[j] - exp_t[j] for j in range(n_z))
        if drop_subsectors and any(nu_t[e] <= 0 for e in cut_set):
          continue
        eq[nu_t] = eq.get(nu_t, sp.Rational(0)) - gamma_val * c

  for a in range(n_z):
    nua = nu_seed[a]
    if nua == 0:
      continue
    for exp_t, c in q_dicts[a]:
      nu_t = tuple(nu_seed[j] - exp_t[j] for j in range(n_z))
      if drop_subsectors and any(nu_t[e] <= 0 for e in cut_set):
        continue
      eq[nu_t] = eq.get(nu_t, sp.Rational(0)) - nua * c
    for exp_t, c in r_dicts[a]:
      nu_t = tuple((nu_seed[j] + 1 if j == a else nu_seed[j] - exp_t[j]) for j in range(n_z))
      if drop_subsectors and any(nu_t[e] <= 0 for e in cut_set):
        continue
      eq[nu_t] = eq.get(nu_t, sp.Rational(0)) - nua * c

  return {k: v for k, v in eq.items() if v != 0}


def solve_baikov_multicut_gluing(
    g_mat: sp.Matrix,
    z_vars: Sequence[sp.Symbol],
    n_loops: int,
    prop_indices: Sequence[int],
    param_subs: Dict[sp.Symbol, sp.Rational],
    d_val: sp.Rational = sp.Rational(17, 4),
    target_sector: Optional[Sequence[int]] = None,
    min_cut_size: int = 1,
    max_deg: int = 1,
    seeds_per_sector: Optional[Dict[Tuple[int, ...], Sequence[Tuple[int, ...]]]] = None,
    targets: Optional[Sequence[Tuple[int, ...]]] = None,
    sparse: object = "auto",
    syzygy_method: str = "auto",
    sector_symmetries: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
  """Automated Multi-Cut Spanning-Cut Gluing for full uncut Baikov IBP reduction.

  Enumerates all sub-sectors S <= target_sector bottom-up, generates cut-compatible
  syzygies on each sector S without raising propagator powers, retains pinched
  sub-sector terms (drop_subsectors=False), and glues sub-sector reductions upward
  via canonical multi-prime F_p RREF + CRT/Wang.
  """
  import time
  from itertools import combinations

  t_start = time.perf_counter()
  z_vars = tuple(z_vars)
  n_z = len(z_vars)
  prop_set = tuple(sorted(prop_indices))
  prop_lookup = set(prop_set)
  top_sector = tuple(sorted(target_sector)) if target_sector is not None else prop_set
  k_dim = g_mat.rows
  gamma_val = sp.Rational(d_val - k_dim - 1, 2)

  def _sector_of(nu_t):
    return tuple(i for i in prop_set if nu_t[i] > 0)

  def _complexity(nu_t):
    sec = _sector_of(nu_t)
    dots = sum(max(0, nu_t[i] - 1) for i in sec) + sum(
        max(0, nu_t[i]) for i in range(n_z) if i not in prop_lookup
    )
    isps = sum(max(0, -nu_t[i]) for i in range(n_z) if i not in prop_lookup)
    return (len(sec), dots + isps, sum(abs(x) for x in nu_t), nu_t)

  sectors = []
  for sz in range(max(1, min_cut_size), len(top_sector) + 1):
    for comb in combinations(top_sector, sz):
      sectors.append(comb)

  zero_sector_set = set(sector_symmetries.get("zero_sectors", ())) if sector_symmetries else set()
  sym_maps = sector_symmetries.get("symmetry_maps", {}) if sector_symmetries else {}

  global_reductions: Dict[Tuple[int, ...], Dict[Tuple[int, ...], sp.Rational]] = {}
  global_masters: List[Tuple[int, ...]] = []
  sector_masters: Dict[Tuple[int, ...], List[Tuple[int, ...]]] = {}
  sector_stats: Dict[Tuple[int, ...], Dict[str, object]] = {}

  for sec in sectors:
    if sec in zero_sector_set:
      sector_masters[sec] = []
      sector_stats[sec] = {"n_syzygies": 0, "n_eqs": 0, "masters": [], "scaleless": True}
      continue

    # Pure-propagator fast orbit mapping if no ISPs exist (n_z == len(prop_set)) and sec != rep_sec
    if n_z == len(prop_set) and sec in sym_maps:
      rep_sec, prop_map = sym_maps[sec]
      if rep_sec != sec and rep_sec in sector_masters:
        inv_map = {v: k for k, v in prop_map.items()}
        # If only 1 propagator lies outside sec/rep_sec, complete the full E-bijection uniquely
        rem_rep = [idx for idx in prop_set if idx not in inv_map]
        rem_loc = [idx for idx in prop_set if idx not in prop_map]
        if len(rem_rep) == 1 and len(rem_loc) == 1:
          inv_map[rem_rep[0]] = rem_loc[0]

        if len(inv_map) == n_z:
          def _map_vec(vt):
            out_v = [0] * n_z
            for r_idx, l_idx in inv_map.items():
              out_v[l_idx] = vt[r_idx]
            return tuple(out_v)

          mapped_masters = [_map_vec(rep_m) for rep_m in sector_masters[rep_sec]]
          for m_tup in mapped_masters:
            if m_tup not in global_masters:
              global_masters.append(m_tup)
            global_reductions[m_tup] = {m_tup: sp.Integer(1)}
          for nu_rep, rmap_rep in list(global_reductions.items()):
            if _sector_of(nu_rep) == rep_sec:
              global_reductions[_map_vec(nu_rep)] = {
                  _map_vec(m_r): q_r for m_r, q_r in rmap_rep.items()
              }
          sector_masters[sec] = mapped_masters
          sector_stats[sec] = {"n_syzygies": 0, "n_eqs": 0, "masters": mapped_masters, "mapped_from": rep_sec}
          continue
        else:
          # Partial orbit mapping: only map integrals supported strictly inside rep_sec (no unmapped pinched powers)
          if all(all(rm[j] == 0 for j in range(n_z) if j not in inv_map) for rm in sector_masters[rep_sec]):
            mapped_masters = []
            for rep_m in sector_masters[rep_sec]:
              m_loc = [0] * n_z
              for r_idx, l_idx in inv_map.items():
                m_loc[l_idx] = rep_m[r_idx]
              m_tup = tuple(m_loc)
              mapped_masters.append(m_tup)
              if m_tup not in global_masters:
                global_masters.append(m_tup)
              global_reductions[m_tup] = {m_tup: sp.Integer(1)}
            for nu_rep, rmap_rep in list(global_reductions.items()):
              if _sector_of(nu_rep) == rep_sec and all(nu_rep[j] == 0 for j in range(n_z) if j not in inv_map):
                if all(all(m_r[j] == 0 for j in range(n_z) if j not in inv_map) for m_r in rmap_rep):
                  nu_loc = [0] * n_z
                  for r_idx, l_idx in inv_map.items():
                    nu_loc[l_idx] = nu_rep[r_idx]
                  rmap_loc = {}
                  for m_r, q_r in rmap_rep.items():
                    m_l = [0] * n_z
                    for r_idx, l_idx in inv_map.items():
                      m_l[l_idx] = m_r[r_idx]
                    rmap_loc[tuple(m_l)] = q_r
                  global_reductions[tuple(nu_loc)] = rmap_loc
            sector_masters[sec] = mapped_masters
            sector_stats[sec] = {"n_syzygies": 0, "n_eqs": 0, "masters": mapped_masters, "mapped_from": rep_sec}
            continue

    sec_set = set(sec)
    use_dj = (syzygy_method == "desnanot_jacobi") or (syzygy_method == "auto" and len(sec) >= 3)
    syz_res = None
    if use_dj:
      from .baikov_blueprint_c import desnanot_jacobi_cut_syzygies
      syz_res = desnanot_jacobi_cut_syzygies(
          g_mat, z_vars, n_loops, sec, param_subs=param_subs, verify=False, return_flint=HAS_FLINT
      )
      if syz_res["n_syzygies"] == 0:
        syz_res = None
    if syz_res is None:
      syz_res = generate_baikov_cut_syzygies(
          g_mat, z_vars, n_loops, sec, max_deg=max_deg, param_subs=param_subs
      )
    if syz_res["n_syzygies"] == 0:
      sector_masters[sec] = []
      sector_stats[sec] = {"n_syzygies": 0, "n_eqs": 0, "masters": []}
      continue

    tmpls = [_syzygy_templates_fast(phi, phi0, z_vars, sec_set) for phi, phi0 in syz_res["syzygies"]]
    if seeds_per_sector and sec in seeds_per_sector:
      seeds_list = [tuple(s) for s in seeds_per_sector[sec]]
    else:
      base = tuple(1 if i in sec_set else 0 for i in range(n_z))
      seeds_list = [base]
      for i in sec:
        s_p = list(base)
        s_p[i] += 1
        seeds_list.append(tuple(s_p))
      for i in range(n_z):
        if i not in prop_lookup:
          s_p = list(base)
          s_p[i] = -1
          seeds_list.append(tuple(s_p))

    eqs_glued = []
    in_sec_ints = set()
    used_sub_masters = set()

    for sd in seeds_list:
      for tmpl in tmpls:
        raw_eq = _instantiate_baikov_ibp_fast(
            tmpl, sd, gamma_val, sec_set, drop_subsectors=False
        )
        if not raw_eq:
          continue
        glued_eq: Dict[Tuple[int, ...], sp.Rational] = {}
        for nu_t, coeff in raw_eq.items():
          nu_sec = _sector_of(nu_t)
          if not nu_sec or nu_sec in zero_sector_set:
            continue
          if nu_sec == sec:
            glued_eq[nu_t] = glued_eq.get(nu_t, sp.Rational(0)) + coeff
            in_sec_ints.add(nu_t)
          elif nu_t in global_reductions:
            for m_sub, c_sub in global_reductions[nu_t].items():
              glued_eq[m_sub] = glued_eq.get(m_sub, sp.Rational(0)) + coeff * c_sub
              used_sub_masters.add(m_sub)
          else:
            glued_eq[nu_t] = glued_eq.get(nu_t, sp.Rational(0)) + coeff
            used_sub_masters.add(nu_t)
        glued_eq = {k: v for k, v in glued_eq.items() if v != 0}
        if glued_eq and any(_sector_of(k) == sec for k in glued_eq):
          eqs_glued.append(glued_eq)

    if not eqs_glued:
      base = tuple(1 if i in sec_set else 0 for i in range(n_z))
      sector_masters[sec] = [base]
      global_masters.append(base)
      global_reductions[base] = {base: sp.Integer(1)}
      sector_stats[sec] = {"n_syzygies": syz_res["n_syzygies"], "n_eqs": 0, "masters": [base]}
      continue

    ordered_in = sorted(in_sec_ints, key=_complexity, reverse=True)
    ordered_sub = sorted(used_sub_masters - in_sec_ints, key=_complexity, reverse=True)
    ordered_cols = ordered_in + ordered_sub

    piv_cols, free_cols, new_sec_masters, lifted_q = _lift_glued_sector_rref(
        eqs_glued, ordered_cols, len(ordered_in), sparse=sparse
    )

    for m_new in new_sec_masters:
      if m_new not in global_masters:
        global_masters.append(m_new)
      global_reductions[m_new] = {m_new: sp.Integer(1)}
    sector_masters[sec] = new_sec_masters

    for r_i, p_col in enumerate(piv_cols):
      nu_piv = ordered_cols[p_col]
      rmap = {}
      for f_pos, fc in enumerate(free_cols):
        qv = lifted_q[r_i][f_pos]
        if qv != 0:
          rmap[ordered_cols[fc]] = qv
      global_reductions[nu_piv] = rmap

    sector_stats[sec] = {
        "n_syzygies": syz_res["n_syzygies"],
        "n_eqs": len(eqs_glued),
        "masters": new_sec_masters,
    }

  out_reds = global_reductions
  if targets is not None:
    out_reds = {t: global_reductions[t] for t in targets if t in global_reductions}

  return {
      "reductions": out_reds,
      "masters": global_masters,
      "sector_masters": sector_masters,
      "sector_stats": sector_stats,
      "t_total": time.perf_counter() - t_start,
      "backend": "multicut_flint_nmod_rref_crt",
  }



