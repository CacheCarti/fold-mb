"""FOLD-Solve: Gröbner-free 0-dimensional polynomial system solver via Macaulay Action Matrices.

Replaces Buchberger's algorithm for 0D systems (Robotics inverse kinematics,
Computer Vision 3D pose estimation, Chemical kinetics steady states) with:
  1. Sparse Macaulay resultant matrix M_D in grlex-descending order.
  2. Canonical C-level flint.nmod_mat.rref() mod 61-bit primes.
  3. Border-closure + commutativity + ideal-annihilation certification of the
     quotient basis B and multiplication (action) matrices M_{x_k}.
  4. Multi-prime CRT + Wang rational lifting to Q[B x B].
  5. Simultaneous eigendecomposition for all complex/real roots.
"""

import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy as sp

from .finite_field import (
    HAS_FLINT_MODP,
    PRIMES_61,
    crt_pair,
    wang_rational_reconstruct,
)

if HAS_FLINT_MODP:
  from flint import nmod_mat


def _monomial_exps_deg(n_vars: int, deg: int) -> List[Tuple[int, ...]]:
  """Generate all exponent tuples of length n_vars with total degree == deg."""
  if n_vars == 1:
    return [(deg,)]
  out: List[Tuple[int, ...]] = []
  for first in range(deg, -1, -1):
    for rest in _monomial_exps_deg(n_vars - 1, deg - first):
      out.append((first,) + rest)
  return out


def _all_monomials_grlex_desc(n_vars: int, max_deg: int) -> List[Tuple[int, ...]]:
  """All exponent tuples up to max_deg ordered by grlex descending (highest deg first, 1 last)."""
  exps: List[Tuple[int, ...]] = []
  for d in range(max_deg, -1, -1):
    exps.extend(_monomial_exps_deg(n_vars, d))
  return exps


def _mat_mul_modp(a: List[List[int]], b: List[List[int]], p: int) -> List[List[int]]:
  n = len(a)
  if HAS_FLINT_MODP and n >= 4:
    fa = nmod_mat(n, n, [x % p for r in a for x in r], p)
    fb = nmod_mat(n, n, [x % p for r in b for x in r], p)
    fc = fa * fb
    return [[int(fc[i, j]) for j in range(n)] for i in range(n)]
  out = [[0] * n for _ in range(n)]
  for i in range(n):
    ai = a[i]
    oi = out[i]
    for k in range(n):
      aik = ai[k]
      if aik:
        bk = b[k]
        for j in range(n):
          oi[j] = (oi[j] + aik * bk[j]) % p
  return out


def _mat_add_scaled_modp(acc: List[List[int]], mat: List[List[int]], scale: int, p: int) -> None:
  n = len(acc)
  s = scale % p
  if s == 0:
    return
  for i in range(n):
    ai = acc[i]
    mi = mat[i]
    for j in range(n):
      ai[j] = (ai[j] + s * mi[j]) % p


def _eval_poly_on_mats_modp(
    poly_terms: List[Tuple[Tuple[int, ...], int]],
    action_mats: List[List[List[int]]],
    b_size: int,
    p: int,
) -> List[List[int]]:
  """Evaluate f(M_{x_1}, ..., M_{x_n}) mod p for commuting action matrices."""
  acc = [[0] * b_size for _ in range(b_size)]
  eye = [[1 if i == j else 0 for j in range(b_size)] for i in range(b_size)]
  pow_cache: Dict[Tuple[int, int], List[List[int]]] = {}

  def _mat_pow(k: int, e: int) -> List[List[int]]:
    if e == 0:
      return eye
    if e == 1:
      return action_mats[k]
    if (k, e) not in pow_cache:
      half = _mat_pow(k, e // 2)
      sq = _mat_mul_modp(half, half, p)
      pow_cache[(k, e)] = _mat_mul_modp(sq, action_mats[k], p) if (e % 2) else sq
    return pow_cache[(k, e)]

  for exp_t, coeff in poly_terms:
    if coeff % p == 0:
      continue
    term_mat = eye
    for k, e in enumerate(exp_t):
      if e > 0:
        mk_e = _mat_pow(k, e)
        term_mat = mk_e if term_mat is eye else _mat_mul_modp(term_mat, mk_e, p)
    _mat_add_scaled_modp(acc, term_mat, coeff, p)
  return acc


def _bkk_minkowski_hull(
    poly_terms_q: List[Tuple[int, List[Tuple[Tuple[int, ...], sp.Rational]]]],
    n_vars: int,
    deg: int,
):
  """Compute BKK Minkowski-sum halfspace constraints A x <= b for sparse shift pruning."""
  try:
    from scipy.spatial import ConvexHull
    import numpy as np

    if len(poly_terms_q) < 2 or n_vars < 2:
      return None
    tot_fdeg = sum(fd for fd, _ in poly_terms_q)
    if tot_fdeg == 0:
      return None

    # Use extremal vertices of each Newt(f_i) instead of all interior monomials
    pts_sum = [(0,) * n_vars]
    for _, terms_q in poly_terms_q:
      supp = [m for m, c in terms_q if c != 0]
      if not supp:
        continue
      if len(supp) >= n_vars + 2:
        try:
          p_arr = np.array(supp, dtype=np.float64)
          v_idx = ConvexHull(p_arr).vertices
          v_pts = [supp[v] for v in v_idx]
        except Exception:
          v_pts = supp
      else:
        v_pts = supp

      nxt = set()
      for p0 in pts_sum:
        for s0 in v_pts:
          nxt.add(tuple(p0[j] + s0[j] for j in range(n_vars)))
      pts_sum = list(nxt)
      if len(pts_sum) > 800:
        break

    scale = max(1.0, float(deg) / float(tot_fdeg))
    if len(pts_sum) <= 500:
      arr = np.array([[c * scale for c in pt] for pt in pts_sum], dtype=np.float64)
      hull = ConvexHull(arr)
      return hull.equations

    # High-density fallback: coordinate bounding box + simplex bound halfspaces (never drop to dense Macaulay)
    eqs = []
    for j in range(n_vars):
      max_j = max(pt[j] for pt in pts_sum) * scale
      row = [0.0] * (n_vars + 1)
      row[j] = 1.0
      row[n_vars] = -max_j
      eqs.append(row)
    # Total degree halfspace
    eqs.append([1.0] * n_vars + [-float(deg)])
    return np.array(eqs, dtype=np.float64)
  except Exception:
    return None


def _eval_poly_on_flint_mats_modp(
    poly_terms: List[Tuple[Tuple[int, ...], int]],
    flint_mats: List["nmod_mat"],
    b_size: int,
    p: int,
) -> "nmod_mat":
  """Evaluate f(M_{x_1}, ..., M_{x_n}) mod p natively in C-level flint.nmod_mat."""
  acc = nmod_mat(b_size, b_size, [0] * (b_size * b_size), p)
  eye_flat = [1 if i == j else 0 for i in range(b_size) for j in range(b_size)]
  eye = nmod_mat(b_size, b_size, eye_flat, p)
  pow_cache: Dict[Tuple[int, int], "nmod_mat"] = {}

  def _mat_pow(k: int, e: int) -> "nmod_mat":
    if e == 0:
      return eye
    if e == 1:
      return flint_mats[k]
    if (k, e) not in pow_cache:
      half = _mat_pow(k, e // 2)
      sq = half * half
      pow_cache[(k, e)] = (sq * flint_mats[k]) if (e % 2) else sq
    return pow_cache[(k, e)]

  for exp_t, coeff in poly_terms:
    c_mod = coeff % p
    if c_mod == 0:
      continue
    term_mat = None
    for k, e in enumerate(exp_t):
      if e > 0:
        mk_e = _mat_pow(k, e)
        term_mat = mk_e if term_mat is None else (term_mat * mk_e)
    if term_mat is None:
      term_mat = eye
    acc = acc + (c_mod * term_mat)
  return acc


def _macaulay_rref_modp(
    poly_terms_q: List[Tuple[int, List[Tuple[Tuple[int, ...], sp.Rational]]]],
    n_vars: int,
    deg: int,
    p: int,
    hull_eqs=None,
    struct_cache: Optional[Dict] = None,
) -> Tuple[List[Tuple[int, ...]], Dict[Tuple[int, ...], int], List[int], List[int], Dict[int, List[int]]]:
  """Build sparse/BKK-pruned Macaulay matrix M_deg mod p and compute canonical RREF."""
  cache_key = (deg, None if hull_eqs is None else id(hull_eqs))
  if struct_cache is not None and cache_key in struct_cache:
    monoms, col_of, raw_rows_q = struct_cache[cache_key]
    raw_rows = [
        [(col_idx, (int(q.p) * pow(int(q.q) % p, p - 2, p)) % p) for col_idx, q in nz_q]
        for nz_q in raw_rows_q
    ]
  else:
    raw_rows_q = []
    used_monoms = {(0,) * n_vars}
    for f_deg, f_terms in poly_terms_q:
      if f_deg > deg:
        continue
      max_shift = deg - f_deg
      for shift_deg in range(max_shift, -1, -1):
        for sh in _monomial_exps_deg(n_vars, shift_deg):
          if hull_eqs is not None:
            ok_sh = True
            for exp_t, _ in f_terms:
              tot = tuple(exp_t[j] + sh[j] for j in range(n_vars))
              for eq in hull_eqs:
                if sum(eq[j] * tot[j] for j in range(n_vars)) + eq[n_vars] > 1e-6:
                  ok_sh = False
                  break
              if not ok_sh:
                break
            if not ok_sh:
              continue
          row_map_q: Dict[Tuple[int, ...], sp.Rational] = {}
          for exp_t, c_q in f_terms:
            if c_q == 0:
              continue
            tot = tuple(exp_t[j] + sh[j] for j in range(n_vars))
            row_map_q[tot] = row_map_q.get(tot, sp.Integer(0)) + c_q
          nz_q = [(m, v) for m, v in row_map_q.items() if v != 0]
          if nz_q:
            raw_rows_q.append(nz_q)
            for m, _ in nz_q:
              used_monoms.add(m)

    monoms = sorted(used_monoms, key=lambda m: (sum(m), m), reverse=True)
    col_of = {m: idx for idx, m in enumerate(monoms)}
    raw_rows_indexed = [[(col_of[m], v) for m, v in nz_q] for nz_q in raw_rows_q]
    if struct_cache is not None:
      struct_cache[cache_key] = (monoms, col_of, raw_rows_indexed)
    raw_rows = [
        [(col_idx, (int(q.p) * pow(int(q.q) % p, p - 2, p)) % p) for col_idx, q in nz_q]
        for nz_q in raw_rows_indexed
    ]

  n_cols = len(monoms)
  if not raw_rows:
    return monoms, col_of, [], list(range(n_cols)), {}

  if HAS_FLINT_MODP:
    n_rows_m = len(raw_rows)
    flat = [0] * (n_rows_m * n_cols)
    for r_i, nz in enumerate(raw_rows):
      base_off = r_i * n_cols
      for col_idx, v in nz:
        if v != 0:
          flat[base_off + col_idx] = v
    mat = nmod_mat(n_rows_m, n_cols, flat, p)
    rmat, rank = mat.rref()
    rref_rows = [[int(x) for x in r] for r in rmat.tolist()[:rank]]
  else:
    rows_mod: List[List[int]] = []
    for nz in raw_rows:
      row = [0] * n_cols
      for col_idx, v in nz:
        row[col_idx] = v
      rows_mod.append(row)
    a = rows_mod
    rank = 0
    for col in range(n_cols):
      piv = next((r_i for r_i in range(rank, len(a)) if a[r_i][col] != 0), None)
      if piv is None:
        continue
      a[rank], a[piv] = a[piv], a[rank]
      inv_p = pow(a[rank][col], p - 2, p)
      a[rank] = [(v * inv_p) % p for v in a[rank]]
      for r_i in range(len(a)):
        if r_i != rank and a[r_i][col] != 0:
          fac = a[r_i][col]
          a[r_i] = [(a[r_i][c] - fac * a[rank][c]) % p for c in range(n_cols)]
      rank += 1
    rref_rows = a[:rank]

  piv_cols: List[int] = []
  piv_row_map: Dict[int, List[int]] = {}
  for r_i in range(len(rref_rows)):
    row = rref_rows[r_i]
    for c_j in range(n_cols):
      if row[c_j] != 0:
        piv_cols.append(c_j)
        piv_row_map[c_j] = row
        break
  piv_set = set(piv_cols)
  free_cols = [c for c in range(n_cols) if c not in piv_set]
  return monoms, col_of, piv_cols, free_cols, piv_row_map


def _extract_action_matrices_modp(
    monoms: List[Tuple[int, ...]],
    col_of: Dict[Tuple[int, ...], int],
    free_cols: List[int],
    piv_row_map: Dict[int, List[int]],
    n_vars: int,
    d_cut: int,
    p: int,
    poly_terms_q: List[Tuple[int, List[Tuple[Tuple[int, ...], sp.Rational]]]],
    verify_checks: bool = True,
) -> Optional[Tuple[List[int], List[List[List[int]]]]]:
  """Check if non-pivot monomials of deg <= d_cut form a border-closed commuting basis."""
  b_cols = [c for c in free_cols if sum(monoms[c]) <= d_cut]
  if not b_cols:
    return None
  b_set = set(b_cols)
  b_pos = {c: idx for idx, c in enumerate(b_cols)}
  b_size = len(b_cols)
  outside_free = [c for c in free_cols if c not in b_set]

  action_mats: List[List[List[int]]] = []
  for k in range(n_vars):
    mk = [[0] * b_size for _ in range(b_size)]
    for j, c_b in enumerate(b_cols):
      exp_b = monoms[c_b]
      shifted = tuple(exp_b[i] + (1 if i == k else 0) for i in range(n_vars))
      if shifted not in col_of:
        return None
      c_sh = col_of[shifted]
      if c_sh in b_set:
        mk[b_pos[c_sh]][j] = 1
      elif c_sh in piv_row_map:
        row = piv_row_map[c_sh]
        if any(row[c_out] != 0 for c_out in outside_free):
          return None
        for i, c_bi in enumerate(b_cols):
          val = row[c_bi]
          if val != 0:
            mk[i][j] = (p - val) % p
      else:
        return None
    action_mats.append(mk)

  if verify_checks:
    if HAS_FLINT_MODP:
      flint_mats = [nmod_mat(b_size, b_size, [x for r in mk for x in r], p) for mk in action_mats]
      for i in range(n_vars):
        for j in range(i + 1, n_vars):
          if flint_mats[i] * flint_mats[j] != flint_mats[j] * flint_mats[i]:
            return None
      zero_mat = nmod_mat(b_size, b_size, [0] * (b_size * b_size), p)
      for _, f_terms in poly_terms_q:
        f_mod = [
            (exp_t, (int(q.p) * pow(int(q.q) % p, p - 2, p)) % p)
            for exp_t, q in f_terms
        ]
        if _eval_poly_on_flint_mats_modp(f_mod, flint_mats, b_size, p) != zero_mat:
          return None
    else:
      for i in range(n_vars):
        for j in range(i + 1, n_vars):
          if _mat_mul_modp(action_mats[i], action_mats[j], p) != _mat_mul_modp(action_mats[j], action_mats[i], p):
            return None

      for _, f_terms in poly_terms_q:
        f_mod = [
            (exp_t, (int(q.p) * pow(int(q.q) % p, p - 2, p)) % p)
            for exp_t, q in f_terms
        ]
        eval_m = _eval_poly_on_mats_modp(f_mod, action_mats, b_size, p)
        if any(eval_m[r][c] != 0 for r in range(b_size) for c in range(b_size)):
          return None

  return b_cols, action_mats


def build_macaulay_action_matrices(
    polys: Sequence[sp.Expr],
    vars_x: Sequence[sp.Symbol],
    max_deg: Optional[int] = None,
    min_deg: Optional[int] = None,
    sparse_bkk: bool = True,
    linear_elim: bool = True,
) -> Dict[str, object]:
  """Gröbner-free Macaulay Action-Matrix builder over Q via multi-prime F_p RREF + CRT/Wang.

  Applies FOLD Axiom II linear pre-elimination (eliminating degree-1 equations directly)
  and sparse BKK Minkowski-hull shift pruning when `sparse_bkk=True`.
  """
  vars_orig = tuple(vars_x)
  cur_polys = [sp.expand(f) for f in polys if sp.expand(f) != 0]
  if not cur_polys:
    raise ValueError("All input polynomials are identically zero.")

  elim_subs: List[Tuple[sp.Symbol, sp.Expr]] = []
  rem_vars = list(vars_orig)
  if linear_elim and len(rem_vars) > 1:
    changed = True
    while changed and len(rem_vars) >= 1:
      changed = False
      for idx_p, fp in enumerate(cur_polys):
        if fp == 0:
          continue
        p_obj = sp.Poly(fp, *rem_vars)
        if p_obj.total_degree() == 0:
          return {
              "basis": [],
              "action_matrices": {v: sp.zeros(0, 0) for v in vars_orig},
              "macaulay_deg": 0,
              "d_cut": 0,
              "n_roots": 0,
              "primes_used": 1,
          }
        if p_obj.total_degree() == 1:
          # Pick first variable with nonzero coeff
          for v_cand in rem_vars:
            c_v = sp.Rational(fp.coeff(v_cand))
            if c_v != 0:
              expr_v = sp.expand(-(fp - c_v * v_cand) / c_v)
              elim_subs.append((v_cand, expr_v))
              rem_vars.remove(v_cand)
              cur_polys = [sp.expand(f.subs(v_cand, expr_v)) for j, f in enumerate(cur_polys) if j != idx_p]
              cur_polys = [f for f in cur_polys if f != 0]
              changed = True
              break
          if changed:
            break

  if not rem_vars and not cur_polys:
    # Purely linear unique 1-root system!
    pt_vals: Dict[sp.Symbol, sp.Rational] = {}
    for v_e, expr_e in reversed(elim_subs):
      pt_vals[v_e] = sp.Rational(expr_e.subs(pt_vals))
    return {
        "basis": [(0,) * len(vars_orig)],
        "action_matrices": {v: sp.Matrix([[pt_vals[v]]]) for v in vars_orig},
        "macaulay_deg": 1,
        "d_cut": 0,
        "n_roots": 1,
        "primes_used": 1,
    }

  vars_t = tuple(rem_vars)
  n_vars = len(vars_t)
  poly_objs = [sp.Poly(sp.expand(f), *vars_t) for f in cur_polys if sp.expand(f) != 0]
  if not poly_objs:
    raise ValueError("Residual polynomial system is degenerate (positive-dimensional).")

  poly_terms_q: List[Tuple[int, List[Tuple[Tuple[int, ...], sp.Rational]]]] = []
  for p_obj in poly_objs:
    terms_q = [(tuple(m), sp.Rational(c)) for m, c in p_obj.terms()]
    f_deg = max(sum(m) for m, _ in terms_q)
    if f_deg == 0:
      return {
          "basis": [],
          "action_matrices": {v: sp.zeros(0, 0) for v in vars_orig},
          "macaulay_deg": 0,
          "d_cut": 0,
          "n_roots": 0,
          "primes_used": 1,
      }
    poly_terms_q.append((f_deg, terms_q))

  d_max_in = max(fd for fd, _ in poly_terms_q)
  d_start = min_deg if min_deg is not None else d_max_in
  d_limit = max_deg if max_deg is not None else (sum(fd for fd, _ in poly_terms_q) + 2)

  p0 = PRIMES_61[0]
  found_deg = None
  found_dcut = None
  found_bcols = None
  found_monoms = None
  found_pivs0 = None
  found_mats0 = None
  found_hull = None
  struct_cache: Dict = {}

  for deg in range(d_start, d_limit + 1):
    trial_hulls = []
    if sparse_bkk:
      h_eqs = _bkk_minkowski_hull(poly_terms_q, n_vars, deg)
      if h_eqs is not None:
        trial_hulls.append(h_eqs)
    trial_hulls.append(None)

    for h_eq in trial_hulls:
      monoms, col_of, piv_cols, free_cols, piv_row_map = _macaulay_rref_modp(
          poly_terms_q, n_vars, deg, p0, hull_eqs=h_eq, struct_cache=struct_cache
      )
      const_col = col_of[(0,) * n_vars]
      if const_col not in free_cols:
        return {
            "basis": [],
            "action_matrices": {v: sp.zeros(0, 0) for v in vars_orig},
            "macaulay_deg": deg,
            "d_cut": 0,
            "n_roots": 0,
            "primes_used": 1,
        }
      for d_cut in range(0, deg):
        ext = _extract_action_matrices_modp(
            monoms, col_of, free_cols, piv_row_map, n_vars, d_cut, p0, poly_terms_q
        )
        if ext is not None:
          found_deg = deg
          found_dcut = d_cut
          found_bcols, found_mats0 = ext
          found_monoms = monoms
          found_pivs0 = piv_cols
          found_hull = h_eq
          break
      if found_deg is not None:
        break
    if found_deg is not None:
      break

  if found_deg is None:
    raise RuntimeError(
        f"Could not find border-closed 0D action matrices up to Macaulay degree {d_limit}."
    )

  b_size = len(found_bcols)
  basis_exps_red = [found_monoms[c] for c in found_bcols]
  orig_pos = {v: i for i, v in enumerate(vars_orig)}
  basis_exps_full = []
  for exp_r in basis_exps_red:
    full_e = [0] * len(vars_orig)
    for k, vr in enumerate(vars_t):
      full_e[orig_pos[vr]] = exp_r[k]
    basis_exps_full.append(tuple(full_e))

  crt_mats = [[list(row) for row in mat] for mat in found_mats0]
  crt_mod = p0
  p_idx = 1

  def _mats_at_prime(p: int):
    ms, co, pv, fr, prm = _macaulay_rref_modp(poly_terms_q, n_vars, found_deg, p, hull_eqs=found_hull, struct_cache=struct_cache)
    if pv != found_pivs0:
      return None
    ext = _extract_action_matrices_modp(
        ms, co, fr, prm, n_vars, found_dcut, p, poly_terms_q, verify_checks=False
    )
    return ext[1] if ext is not None else None

  p_ver = PRIMES_61[p_idx]
  p_idx += 1
  ver_mats = _mats_at_prime(p_ver)
  while ver_mats is None:
    p_ver = PRIMES_61[p_idx]
    p_idx += 1
    ver_mats = _mats_at_prime(p_ver)

  while True:
    all_ok = True
    lifted = []
    for k in range(n_vars):
      mat_q = sp.zeros(b_size, b_size)
      for i in range(b_size):
        for j in range(b_size):
          rec = wang_rational_reconstruct(crt_mats[k][i][j], crt_mod)
          if rec is None:
            all_ok = False
            break
          rn, rd = rec
          if rd % p_ver == 0 or (rn * pow(rd % p_ver, p_ver - 2, p_ver)) % p_ver != ver_mats[k][i][j]:
            all_ok = False
            break
          mat_q[i, j] = sp.Rational(rn, rd)
        if not all_ok:
          break
      if not all_ok:
        break
      lifted.append(mat_q)
    if all_ok:
      act_map = {vars_t[k]: lifted[k] for k in range(n_vars)}
      eye_q = sp.eye(b_size)
      for v_e, expr_e in reversed(elim_subs):
        p_e = sp.Poly(expr_e, *act_map.keys()) if act_map else None
        m_e = sp.zeros(b_size, b_size)
        if p_e is not None:
          for m_t, c_t in p_e.terms():
            cq = sp.Rational(c_t)
            if sum(m_t) == 0:
              m_e += cq * eye_q
            else:
              for kv_idx, pw in enumerate(m_t):
                if pw == 1:
                  m_e += cq * act_map[list(act_map.keys())[kv_idx]]
        else:
          m_e = sp.Rational(expr_e) * eye_q
        act_map[v_e] = m_e
      return {
          "basis": basis_exps_full,
          "action_matrices": {v: act_map[v] for v in vars_orig},
          "macaulay_deg": found_deg,
          "d_cut": found_dcut,
          "n_roots": b_size,
          "primes_used": p_idx + 1,
          "bkk_pruned": found_hull is not None,
      }
    if p_idx >= len(PRIMES_61):
      raise RuntimeError("Exhausted 61-bit primes lifting Macaulay action matrices.")
    for k in range(n_vars):
      for i in range(b_size):
        for j in range(b_size):
          crt_mats[k][i][j], _ = crt_pair(crt_mats[k][i][j], crt_mod, ver_mats[k][i][j], p_ver)
    crt_mod *= p_ver
    p_ver = PRIMES_61[p_idx]
    p_idx += 1
    ver_mats = _mats_at_prime(p_ver)
    while ver_mats is None:
      if p_idx >= len(PRIMES_61):
        raise RuntimeError("Exhausted 61-bit primes lifting Macaulay action matrices.")
      p_ver = PRIMES_61[p_idx]
      p_idx += 1
      ver_mats = _mats_at_prime(p_ver)


def fold_solve_0d(
    polys: Sequence[sp.Expr],
    vars_x: Sequence[sp.Symbol],
    max_deg: Optional[int] = None,
    min_deg: Optional[int] = None,
    real_only: bool = False,
    tol: float = 1e-7,
    seed: int = 1234,
    sparse_bkk: bool = True,
    linear_elim: bool = True,
) -> Dict[str, object]:
  """Solve a 0-dimensional polynomial system f_1=...=f_m=0 without Gröbner bases.

  Extracts exact rational Macaulay action matrices M_{x_k} via multi-prime F_p RREF + CRT,
  and computes all complex/real roots via simultaneous eigendecomposition of M_{x_k}^T.
  """
  t0 = time.perf_counter()
  vars_t = tuple(vars_x)
  n_vars = len(vars_t)
  res = build_macaulay_action_matrices(
      polys, vars_t, max_deg=max_deg, min_deg=min_deg, sparse_bkk=sparse_bkk, linear_elim=linear_elim
  )
  n_roots = res["n_roots"]
  if n_roots == 0:
    return {
        "roots": [],
        "n_roots": 0,
        "basis": [],
        "action_matrices": res["action_matrices"],
        "macaulay_deg": res["macaulay_deg"],
        "max_residual": 0.0,
        "t_total": time.perf_counter() - t0,
    }

  m_t_np = [np.array(res["action_matrices"][v].tolist(), dtype=np.float64).T for v in vars_t]
  rng = random.Random(seed)
  weights = [rng.uniform(0.5, 2.5) * rng.choice([-1, 1]) for _ in range(n_vars)]
  m_comb = sum(w * m for w, m in zip(weights, m_t_np))
  eigvals, eigvecs = np.linalg.eig(m_comb)

  f_funcs = [sp.lambdify(vars_t, sp.expand(f), "numpy") for f in polys]
  roots: List[Dict[sp.Symbol, complex]] = []
  max_res = 0.0

  for j in range(n_roots):
    vj = eigvecs[:, j]
    norm2 = np.vdot(vj, vj)
    if abs(norm2) < 1e-18:
      continue
    pt_vals = [complex(np.vdot(vj, m_t_np[k] @ vj) / norm2) for k in range(n_vars)]
    if real_only:
      if any(abs(val.imag) > tol for val in pt_vals):
        continue
      pt_vals = [complex(val.real, 0.0) for val in pt_vals]

    res_j = max(abs(complex(fn(*pt_vals))) for fn in f_funcs)
    max_res = max(max_res, float(res_j))
    root_dict = {
        vars_t[k]: (pt_vals[k].real if abs(pt_vals[k].imag) < tol else pt_vals[k])
        for k in range(n_vars)
    }
    roots.append(root_dict)

  return {
      "roots": roots,
      "n_roots": len(roots),
      "basis": res["basis"],
      "action_matrices": res["action_matrices"],
      "macaulay_deg": res["macaulay_deg"],
      "primes_used": res["primes_used"],
      "max_residual": max_res,
      "t_total": time.perf_counter() - t0,
  }




def count_real_roots_hermite(
    action_matrices: Dict[sp.Symbol, sp.Matrix],
    basis: Sequence[Tuple[int, ...]],
    vars_x: Sequence[sp.Symbol],
    tol: float = 1e-9,
) -> Dict[str, int]:
  """Exact real & distinct complex root count via Hermite-Sylvester quadratic form.

  Forms H_{ij} = tr(M_{b_i} * M_{b_j}) from the quotient-ring action matrices.
  By Hermite's theorem, rank(H) equals the number of distinct complex roots,
  and the signature (n_pos - n_neg) equals the exact number of distinct real roots.
  """
  vars_t = tuple(vars_x)
  b_size = len(basis)
  if b_size == 0:
    return {"distinct_complex_roots": 0, "distinct_real_roots": 0, "signature": 0}

  m_np = [np.array(action_matrices[v].tolist(), dtype=np.float64) for v in vars_t]
  eye = np.eye(b_size, dtype=np.float64)
  pow_cache: Dict[Tuple[int, int], np.ndarray] = {}

  def _mat_pow(k: int, e: int) -> np.ndarray:
    if e == 0:
      return eye
    if e == 1:
      return m_np[k]
    if (k, e) not in pow_cache:
      pow_cache[(k, e)] = np.linalg.matrix_power(m_np[k], e)
    return pow_cache[(k, e)]

  b_mats: List[np.ndarray] = []
  for exp_t in basis:
    bm = eye
    for k, e in enumerate(exp_t):
      if e > 0:
        mk = _mat_pow(k, e)
        bm = mk if bm is eye else (bm @ mk)
    b_mats.append(bm)

  # Accelerated O(N^2) trace-form construction: H_{ij} = sum_k (M_{b_i})_{k, j} * tr(M_{b_k})
  traces = np.array([float(np.trace(bm)) for bm in b_mats], dtype=np.float64)
  h_mat = np.zeros((b_size, b_size), dtype=np.float64)
  for i in range(b_size):
    bm_i = b_mats[i]
    for j in range(b_size):
      h_mat[i, j] = float(np.dot(bm_i[:, j], traces))

  h_mat = 0.5 * (h_mat + h_mat.T)
  eigs = np.linalg.eigvalsh(h_mat)
  max_abs_eig = float(np.max(np.abs(eigs))) if len(eigs) > 0 else 1.0
  dyn_tol = max(tol * 1e-4, max_abs_eig * np.finfo(np.float64).eps * b_size * 20.0)

  n_pos = int(np.sum(eigs > dyn_tol))
  n_neg = int(np.sum(eigs < -dyn_tol))
  return {
      "distinct_complex_roots": n_pos + n_neg,
      "distinct_real_roots": n_pos - n_neg,
      "signature": n_pos - n_neg,
  }


def bkk_root_bound(polys: Sequence[sp.Expr], vars_x: Sequence[sp.Symbol]) -> int:
  """Compute the exact BKK mixed-volume bound on isolated torus roots (C*)^r."""
  from .algebraic_matroid import compute_bkk_mixed_volume
  return compute_bkk_mixed_volume(polys, vars_x)


