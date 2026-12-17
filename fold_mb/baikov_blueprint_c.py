"""FOLD Phase 2: Blueprint C Determinantal Rank-Orbit Baikov Cut Syzygies.

Replaces fixed-degree dense D_max RREF ansatzes with FOLD-native Blueprint C
combinatorial orbit stratification on the symmetric Gram matrix G(z):
  1. Cut-Induced Vanishing-Minor Poset: tracks rank drops and factorizations of
     principal/bordered minors of G(z) restricted to z_e = 0 (e in S_cut).
  2. Incremental Koszul-Free Orbit Lifting: solves degree-by-degree (d = 0, 1, ...)
     with lower-degree multiples z_k * phi^{(d-1)} projected out over 61-bit F_p
     (flint.nmod_mat.rref) + CRT/Wang lifting, yielding a minimal generating set.
"""

import time
from itertools import combinations, combinations_with_replacement
from math import prod
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

from .finite_field import (
    HAS_FLINT_MODP,
    PRIMES_61,
    crt_pair,
    rref_nullspace_modp_flint,
    wang_rational_reconstruct,
)
from .nonlinear import baikov_tangent_vectors


def cut_induced_minor_lattice(
    g_mat: sp.Matrix,
    z_vars: Sequence[sp.Symbol],
    cut_indices: Sequence[int],
    param_subs: Optional[Dict[sp.Symbol, sp.Rational]] = None,
    max_minor_size: int = 2,
) -> Dict[str, object]:
  """Analyze the GL_K rank-orbit and vanishing-minor poset of G(z) on z_e = 0."""
  k_dim = g_mat.rows
  sub = dict(param_subs or {})
  for e in cut_indices:
    sub[z_vars[e]] = sp.Integer(0)

  g_cut = sp.Matrix(k_dim, k_dim, lambda i, j: sp.expand(g_mat[i, j].subs(sub)))
  vanishing_minors: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
  factored_minors: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], sp.Expr] = {}

  for sz in range(1, min(max_minor_size, k_dim) + 1):
    for r_tup in combinations(range(k_dim), sz):
      for c_tup in combinations(range(k_dim), sz):
        if c_tup < r_tup:
          continue
        det_m = sp.expand(g_cut[list(r_tup), list(c_tup)].det())
        if det_m == 0:
          vanishing_minors.append((r_tup, c_tup))
        else:
          factored_minors[(r_tup, c_tup)] = det_m

  return {
      "g_cut": g_cut,
      "vanishing_minors": vanishing_minors,
      "nonzero_minors": factored_minors,
  }


def _lift_nullspace_crt(eq_rows_q, n_cols):
  """Canonical F_p RREF nullspace + CRT/Wang lifting over Q."""
  def _rows_modp(p):
    return [
        [(int(qv.p) * pow(int(qv.q) % p, p - 2, p)) % p for qv in row]
        for row in eq_rows_q
    ]

  p0 = PRIMES_61[0]
  piv0, free0, bas0 = rref_nullspace_modp_flint(_rows_modp(p0), n_cols, p0)
  if not bas0:
    return [], []

  crt_bas = [list(vec) for vec in bas0]
  crt_mod = p0
  p_idx = 1
  p_ver = PRIMES_61[p_idx]
  p_idx += 1
  piv_v, free_v, bas_v = rref_nullspace_modp_flint(_rows_modp(p_ver), n_cols, p_ver)

  while True:
    all_ok = (piv_v == piv0 and free_v == free0)
    cands = []
    if all_ok:
      for b_i in range(len(bas0)):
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
      return cands, bas0
    if p_idx >= len(PRIMES_61):
      raise RuntimeError("Exhausted 61-bit primes in Blueprint C Baikov lifting.")
    for b_i in range(len(bas0)):
      for c_j in range(n_cols):
        crt_bas[b_i][c_j], _ = crt_pair(crt_bas[b_i][c_j], crt_mod, bas_v[b_i][c_j], p_ver)
    crt_mod *= p_ver
    p_ver = PRIMES_61[p_idx]
    p_idx += 1
    piv_v, free_v, bas_v = rref_nullspace_modp_flint(_rows_modp(p_ver), n_cols, p_ver)


def _filter_minimal_generators_fp(null_q, bas0, redundant_rows_modp, n_cols, p0):
  """Filter out lower-degree polynomial multiples z_a * phi^{(d-1)} over F_{p0} via incremental echelon reduction."""
  if not redundant_rows_modp or not HAS_FLINT_MODP:
    return null_q
  from flint import nmod_mat

  cur_span = list(redundant_rows_modp)
  m_base = nmod_mat(len(cur_span), n_cols, [x for r in cur_span for x in r], p0)
  rf_mat, rk_cur = m_base.rref()

  # Build pivot map: piv_col -> row_index in rf_mat
  piv_rows = {}
  for r_i in range(rk_cur):
    for c_j in range(n_cols):
      if rf_mat[r_i, c_j] != 0:
        piv_rows[c_j] = r_i
        break

  minimal_q = []
  echelon_rows = {piv: [int(rf_mat[r_idx, c]) for c in range(n_cols)] for piv, r_idx in piv_rows.items()}

  for vec_q, vec_mod in zip(null_q, bas0):
    v = list(vec_mod)
    # Reduce v against current echelon rows
    for piv_c in sorted(echelon_rows.keys()):
      lead = v[piv_c]
      if lead != 0:
        p_row = echelon_rows[piv_c]
        for c in range(piv_c, n_cols):
          v[c] = (v[c] - lead * p_row[c]) % p0

    # Find new pivot if v is non-zero
    new_piv = None
    for c in range(n_cols):
      if v[c] != 0:
        new_piv = c
        break

    if new_piv is not None:
      inv_lead = pow(v[new_piv], p0 - 2, p0)
      v = [(x * inv_lead) % p0 for x in v]
      echelon_rows[new_piv] = v
      minimal_q.append(vec_q)

  return minimal_q


def baikov_blueprint_c_syzygies(
    g_mat: sp.Matrix,
    z_vars: Sequence[sp.Symbol],
    n_loops: int,
    cut_indices: Sequence[int],
    max_deg: int = 1,
    param_subs: Optional[Dict[sp.Symbol, sp.Rational]] = None,
    verify: bool = True,
    method: str = "rref",
    return_flint: bool = False,
) -> Dict[str, object]:
  """Generate minimal-degree cut-compatible Baikov syzygies via Blueprint C orbit stratification."""
  if method == "desnanot_jacobi":
    return desnanot_jacobi_cut_syzygies(
        g_mat, z_vars, n_loops, cut_indices, param_subs=param_subs, verify=verify, return_flint=return_flint
    )
  t0 = time.perf_counter()
  z_vars = tuple(z_vars)
  n_z = len(z_vars)
  cut_list = tuple(sorted(cut_indices))
  sub = param_subs or {}

  minor_poset = cut_induced_minor_lattice(g_mat, z_vars, cut_list, param_subs=sub, max_minor_size=2)
  gens = baikov_tangent_vectors(g_mat, z_vars, n_loops, verify=False)
  n_gens = len(gens)

  psi_sub = [[sp.expand(psi_vec[a].subs(sub)) for a in range(n_z)] for _, psi_vec, _ in gens]
  psi0_sub = [sp.expand(psi_0.subs(sub)) for _, _, psi_0 in gens]
  psi_cut = {}
  for g_idx in range(n_gens):
    for e in cut_list:
      val = sp.expand(psi_sub[g_idx][e].subs(z_vars[e], 0))
      if val != 0:
        psi_cut[(g_idx, e)] = val

  def _monoms_deg(d: int) -> List[sp.Expr]:
    if d == 0:
      return [sp.Integer(1)]
    return [prod(c) for c in combinations_with_replacement(z_vars, d)]

  all_syzygies: List[Tuple[List[sp.Expr], sp.Expr]] = []
  syz_coeffs_by_deg: Dict[int, List[Tuple[int, List[sp.Rational]]]] = {}
  monoms_up_to: List[sp.Expr] = []
  monom_to_idx: Dict[sp.Expr, int] = {}

  b_det = sp.expand(g_mat.subs(sub).det()) if (verify and n_z <= 5) else None
  db_dz = [sp.diff(b_det, z) for z in z_vars] if b_det is not None else None

  p0 = PRIMES_61[0]
  for cur_deg in range(0, max_deg + 1):
    new_mons = _monoms_deg(cur_deg)
    for m in new_mons:
      monom_to_idx[m] = len(monoms_up_to)
      monoms_up_to.append(m)
    n_mon = len(monoms_up_to)
    n_cols = n_gens * n_mon

    eq_rows_q: List[List[sp.Rational]] = []
    for e in cut_list:
      z_e = z_vars[e]
      other_z = [z for idx, z in enumerate(z_vars) if idx != e]
      monom_map: Dict[Tuple[int, ...], List[sp.Rational]] = {}
      for g_idx in range(n_gens):
        psi_e_cut = psi_cut.get((g_idx, e), sp.Integer(0))
        if psi_e_cut == 0:
          continue
        for m_idx, mon in enumerate(monoms_up_to):
          mon_cut = sp.expand(mon.subs(z_e, 0))
          if mon_cut == 0:
            continue
          term = sp.expand(mon_cut * psi_e_cut)
          col = g_idx * n_mon + m_idx
          if not other_z:
            row = monom_map.setdefault((), [sp.Rational(0)] * n_cols)
            row[col] += sp.Rational(term)
          else:
            poly = sp.Poly(term, *other_z)
            for exp_tup, c_val in poly.terms():
              row = monom_map.setdefault(exp_tup, [sp.Rational(0)] * n_cols)
              row[col] += sp.Rational(c_val)
      for row in monom_map.values():
        if any(v != 0 for v in row):
          eq_rows_q.append(row)

    null_q, bas0 = _lift_nullspace_crt(eq_rows_q, n_cols)
    if not null_q:
      syz_coeffs_by_deg[cur_deg] = []
      continue

    redundant_rows_modp = []
    for prev_deg, prev_items in syz_coeffs_by_deg.items():
      if not prev_items:
        continue
      shift_d = cur_deg - prev_deg
      for sh_mon in _monoms_deg(shift_d) if shift_d >= 1 else [sp.Integer(1)]:
        for p_nmon, pvec in prev_items:
          r_red = [0] * n_cols
          for g_idx in range(n_gens):
            for pm_idx in range(p_nmon):
              qv = pvec[g_idx * p_nmon + pm_idx]
              if qv != 0:
                prod_m = sp.expand(sh_mon * monoms_up_to[pm_idx])
                new_m_idx = monom_to_idx[prod_m]
                r_red[g_idx * n_mon + new_m_idx] = (
                    int(qv.p) * pow(int(qv.q) % p0, p0 - 2, p0)
                ) % p0
          if any(r_red):
            redundant_rows_modp.append(r_red)

    minimal_q = _filter_minimal_generators_fp(null_q, bas0, redundant_rows_modp, n_cols, p0)
    syz_coeffs_by_deg[cur_deg] = [(n_mon, v) for v in minimal_q]

    for coeffs in minimal_q:
      phi_vec = [sp.Integer(0)] * n_z
      phi_0 = sp.Integer(0)
      for g_idx in range(n_gens):
        p_ij = sp.expand(sum(coeffs[g_idx * n_mon + m_idx] * monoms_up_to[m_idx] for m_idx in range(n_mon)))
        if p_ij == 0:
          continue
        for a in range(n_z):
          phi_vec[a] = sp.expand(phi_vec[a] + p_ij * psi_sub[g_idx][a])
        phi_0 = sp.expand(phi_0 + p_ij * psi0_sub[g_idx])
      if verify:
        for e in cut_list:
          if sp.expand(phi_vec[e].subs(z_vars[e], 0)) != 0:
            raise RuntimeError(f"Blueprint C cut divisibility failed on z_{e}.")
        if b_det is not None and sp.expand(sum(phi_vec[a] * db_dz[a] for a in range(n_z)) + phi_0 * b_det) != 0:
          raise RuntimeError("Blueprint C Baikov syzygy identity failed.")
      all_syzygies.append((phi_vec, phi_0))

  return {
      "n_syzygies": len(all_syzygies),
      "syzygies": all_syzygies,
      "syzygies_by_degree": {d: len(v) for d, v in syz_coeffs_by_deg.items()},
      "vanishing_minors": len(minor_poset["vanishing_minors"]),
      "t_total": time.perf_counter() - t0,
      "backend": "blueprint_c_orbit_rref_crt",
      "completeness": "full_syzygy_module",
  }


def baikov_maximal_cut_isp_syzygies(
    g_mat: sp.Matrix,
    z_vars: Sequence[sp.Symbol],
    n_loops: int,
    cut_indices: Sequence[int],
    max_deg: int = 2,
    param_subs: Optional[Dict[sp.Symbol, sp.Rational]] = None,
    verify: bool = True,
) -> Dict[str, object]:
  """Mode A (Maximal-Cut-Only, nu_e = 1): n_ISP-variable cut syzygies on B_cut(z_ISP).

  Restricts tangent generators psi^{(I,J)} to z_e = 0 (e in cut_indices) so all
  monomial ansatzes live strictly in n_ISP = n - |S_cut| variables (e.g. 2 vars
  for the 2-loop double box instead of 9), enforcing sum phi_a dB_cut/dz_a + phi_0 B_cut = 0.
  """
  t0 = time.perf_counter()
  z_vars = tuple(z_vars)
  n_z = len(z_vars)
  cut_set = set(cut_indices)
  isp_indices = [i for i in range(n_z) if i not in cut_set]
  isp_vars = [z_vars[i] for i in isp_indices]

  sub = dict(param_subs or {})
  for e in cut_set:
    sub[z_vars[e]] = sp.Integer(0)

  gens = baikov_tangent_vectors(g_mat, z_vars, n_loops, verify=False)
  n_gens = len(gens)

  w_cut = [[sp.expand(psi_vec[e].subs(sub)) for _, psi_vec, _ in gens] for e in sorted(cut_set)]
  psi_isp_sub = [[sp.expand(psi_vec[a].subs(sub)) for a in isp_indices] for _, psi_vec, _ in gens]
  psi0_sub = [sp.expand(psi_0.subs(sub)) for _, _, psi_0 in gens]
  n_isp = len(isp_vars)

  def _to_exp_dict(expr):
    if expr == 0:
      return {}
    if n_isp == 0:
      return {(): sp.Rational(expr)}
    p_obj = sp.Poly(expr, *isp_vars)
    return {tuple(int(e) for e in m): sp.Rational(c) for m, c in p_obj.terms() if c != 0}

  w_terms = [[_to_exp_dict(w_cut[r][g]) for g in range(n_gens)] for r in range(len(cut_set))]
  use_flint_ver = verify and HAS_FLINT_MODP and n_isp > 0
  b_cut = None
  db_cut = None
  if use_flint_ver:
    try:
      import flint
      isp_ctx = flint.fmpq_mpoly_ctx.get(tuple(str(z) for z in isp_vars), "degrevlex")
      isp_zero = isp_ctx.from_dict({})
      isp_one = isp_ctx.constant(flint.fmpq(1))
      k_dim = g_mat.rows
      g_cut_mp = [
          [_sympy_to_flint_mpoly(g_mat[i, j].subs(sub), isp_ctx, isp_vars) for j in range(k_dim)]
          for i in range(k_dim)
      ]
      b_cut_mp = _sparse_memo_det(g_cut_mp, tuple(range(k_dim)), tuple(range(k_dim)), {}, isp_zero, isp_one)
      db_cut_mp = [b_cut_mp.derivative(k) for k in range(n_isp)]
      psi_isp_mp = [[_sympy_to_flint_mpoly(psi_isp_sub[g][k], isp_ctx, isp_vars) for k in range(n_isp)] for g in range(n_gens)]
      psi0_mp = [_sympy_to_flint_mpoly(psi0_sub[g], isp_ctx, isp_vars) for g in range(n_gens)]
    except Exception:
      use_flint_ver = False
  if verify and not use_flint_ver:
    b_cut = sp.expand(g_mat.subs(sub).det())
    db_cut = [sp.diff(b_cut, z) for z in isp_vars]

  def _isp_monom_exps_deg(d: int) -> List[Tuple[int, ...]]:
    if n_isp == 0:
      return [()] if d == 0 else []
    if d == 0:
      return [(0,) * n_isp]
    out_e = []
    for comb in combinations_with_replacement(range(n_isp), d):
      ex = [0] * n_isp
      for idx in comb:
        ex[idx] += 1
      out_e.append(tuple(ex))
    return out_e

  all_syzygies: List[Tuple[List[sp.Expr], sp.Expr]] = []
  syz_coeffs_by_deg: Dict[int, List[Tuple[int, List[sp.Rational]]]] = {}
  monoms_up_to: List[Tuple[int, ...]] = []
  monom_to_idx: Dict[Tuple[int, ...], int] = {}
  p0 = PRIMES_61[0]

  for cur_deg in range(0, max_deg + 1):
    new_mons = _isp_monom_exps_deg(cur_deg)
    for m_e in new_mons:
      monom_to_idx[m_e] = len(monoms_up_to)
      monoms_up_to.append(m_e)
    n_mon = len(monoms_up_to)
    n_cols = n_gens * n_mon

    eq_rows_q: List[List[sp.Rational]] = []
    for r_cut_idx in range(len(cut_set)):
      monom_map: Dict[Tuple[int, ...], List[sp.Rational]] = {}
      for g_idx in range(n_gens):
        wt_dict = w_terms[r_cut_idx][g_idx]
        if not wt_dict:
          continue
        for m_idx, m_e in enumerate(monoms_up_to):
          col = g_idx * n_mon + m_idx
          for w_exp, w_c in wt_dict.items():
            tot_e = tuple(m_e[k] + w_exp[k] for k in range(n_isp))
            row = monom_map.setdefault(tot_e, [sp.Rational(0)] * n_cols)
            row[col] += w_c
      for row in monom_map.values():
        if any(v != 0 for v in row):
          eq_rows_q.append(row)

    null_q, bas0 = _lift_nullspace_crt(eq_rows_q, n_cols)
    if not null_q:
      syz_coeffs_by_deg[cur_deg] = []
      continue

    redundant_rows_modp = []
    for prev_deg, prev_items in syz_coeffs_by_deg.items():
      if not prev_items:
        continue
      shift_d = cur_deg - prev_deg
      for sh_e in _isp_monom_exps_deg(shift_d) if shift_d >= 1 else [(0,) * n_isp if n_isp else ()]:
        for p_nmon, pvec in prev_items:
          r_red = [0] * n_cols
          for g_idx in range(n_gens):
            for pm_idx in range(p_nmon):
              qv = pvec[g_idx * p_nmon + pm_idx]
              if qv != 0:
                pm_e = monoms_up_to[pm_idx]
                prod_e = tuple(sh_e[k] + pm_e[k] for k in range(n_isp))
                new_m_idx = monom_to_idx[prod_e]
                r_red[g_idx * n_mon + new_m_idx] = (
                    int(qv.p) * pow(int(qv.q) % p0, p0 - 2, p0)
                ) % p0
          if any(r_red):
            redundant_rows_modp.append(r_red)

    minimal_q = _filter_minimal_generators_fp(null_q, bas0, redundant_rows_modp, n_cols, p0)
    syz_coeffs_by_deg[cur_deg] = [(n_mon, v) for v in minimal_q]

    for coeffs in minimal_q:
      if use_flint_ver:
        phi_isp_mp = [isp_zero] * n_isp
        phi0_mp = isp_zero
        for g_idx in range(n_gens):
          p_dict = {}
          for m_idx in range(n_mon):
            qv = coeffs[g_idx * n_mon + m_idx]
            if qv != 0:
              p_dict[monoms_up_to[m_idx]] = flint.fmpq(int(qv.p), int(qv.q))
          if not p_dict:
            continue
          p_mp = isp_ctx.from_dict(p_dict)
          for k_pos in range(n_isp):
            if psi_isp_mp[g_idx][k_pos] != isp_zero:
              phi_isp_mp[k_pos] = phi_isp_mp[k_pos] + p_mp * psi_isp_mp[g_idx][k_pos]
          if psi0_mp[g_idx] != isp_zero:
            phi0_mp = phi0_mp + p_mp * psi0_mp[g_idx]
        id_mp = phi0_mp * b_cut_mp
        for k_pos in range(n_isp):
          id_mp = id_mp + phi_isp_mp[k_pos] * db_cut_mp[k_pos]
        if not id_mp.is_zero():
          raise RuntimeError("Maximal-cut ISP Baikov syzygy identity failed on B_cut.")
        phi_isp = [_flint_mpoly_to_sympy(pm, isp_vars) for pm in phi_isp_mp]
        phi_0 = _flint_mpoly_to_sympy(phi0_mp, isp_vars)
      else:
        phi_isp_dicts = [{} for _ in range(n_isp)]
        phi0_d = {}
        psi_isp_terms = [[_to_exp_dict(psi_isp_sub[g][k]) for k in range(n_isp)] for g in range(n_gens)]
        psi0_terms = [_to_exp_dict(psi0_sub[g]) for g in range(n_gens)]
        for g_idx in range(n_gens):
          for m_idx in range(n_mon):
            qv = coeffs[g_idx * n_mon + m_idx]
            if qv == 0:
              continue
            m_e = monoms_up_to[m_idx]
            for k_pos in range(n_isp):
              for pe, pc in psi_isp_terms[g_idx][k_pos].items():
                te = tuple(m_e[j] + pe[j] for j in range(n_isp))
                phi_isp_dicts[k_pos][te] = phi_isp_dicts[k_pos].get(te, sp.Rational(0)) + qv * pc
            for pe, pc in psi0_terms[g_idx].items():
              te = tuple(m_e[j] + pe[j] for j in range(n_isp))
              phi0_d[te] = phi0_d.get(te, sp.Rational(0)) + qv * pc

        def _dict_to_sp(d):
          terms_sp = []
          for ex, cq in d.items():
            if cq == 0:
              continue
            facs = [sp.Rational(cq.p, cq.q)]
            for j, pw in enumerate(ex):
              if pw == 1:
                facs.append(isp_vars[j])
              elif pw > 1:
                facs.append(isp_vars[j] ** pw)
            terms_sp.append(facs[0] if len(facs) == 1 else sp.Mul(*facs, evaluate=False))
          return sp.Integer(0) if not terms_sp else (terms_sp[0] if len(terms_sp) == 1 else sp.Add(*terms_sp, evaluate=False))

        phi_isp = [_dict_to_sp(d) for d in phi_isp_dicts]
        phi_0 = _dict_to_sp(phi0_d)
        if verify and b_cut is not None:
          id_res = sum(phi_isp[k] * db_cut[k] for k in range(n_isp)) + phi_0 * b_cut
          if sp.expand(id_res) != 0:
            raise RuntimeError("Maximal-cut ISP Baikov syzygy identity failed on B_cut.")

      # Eliminate duplicate or proportional syzygies for strict minimality
      norm_phi = tuple(sp.expand(x) for x in phi_isp)
      if all(x == 0 for x in norm_phi):
        continue
      is_redundant = False
      for prev_phi, _ in all_syzygies:
        prev_norm = tuple(sp.expand(x) for x in prev_phi)
        ratio = None
        proportional = True
        for a, b in zip(norm_phi, prev_norm):
          a_exp = sp.expand(a)
          b_exp = sp.expand(b)
          if (a_exp == 0) != (b_exp == 0):
            proportional = False
            break
          if a_exp != 0:
            r = sp.cancel(a_exp / b_exp)
            if not r.is_Rational:
              proportional = False
              break
            if ratio is None:
              ratio = r
            elif ratio != r:
              proportional = False
              break
        if proportional:
          is_redundant = True
          break

      if not is_redundant:
        all_syzygies.append((phi_isp, phi_0))

  return {
      "n_syzygies": len(all_syzygies),
      "syzygies": all_syzygies,
      "isp_indices": isp_indices,
      "isp_vars": isp_vars,
      "syzygies_by_degree": {d: len(v) for d, v in syz_coeffs_by_deg.items()},
      "t_total": time.perf_counter() - t0,
      "backend": "blueprint_c_maximal_cut_isp",
  }


def solve_baikov_maximal_cut_isp_laporta(
    g_mat: sp.Matrix,
    z_vars: Sequence[sp.Symbol],
    n_loops: int,
    cut_indices: Sequence[int],
    param_subs: Dict[sp.Symbol, sp.Rational],
    d_val: sp.Rational = sp.Rational(17, 4),
    isp_seeds: Optional[Sequence[Tuple[int, ...]]] = None,
    max_deg: int = 2,
) -> Dict[str, object]:
  """Mode A (Maximal-Cut-Only, nu_e = 1): Fast n_ISP-variable Laporta reduction on B_cut(z_ISP)."""
  import flint

  t0 = time.perf_counter()
  z_vars = tuple(z_vars)
  n_z = len(z_vars)
  cut_set = set(cut_indices)
  k_dim = g_mat.rows
  gamma_val = sp.Rational(d_val - k_dim - 1, 2)

  syz_res = baikov_maximal_cut_isp_syzygies(
      g_mat, z_vars, n_loops, cut_indices, max_deg=max_deg, param_subs=param_subs, verify=True
  )
  t_syz = syz_res["t_total"]
  isp_vars = syz_res["isp_vars"]
  n_isp = len(isp_vars)
  isp_indices = syz_res["isp_indices"]

  if isp_seeds is None:
    isp_seeds = [(0,) * n_isp] + [tuple(-1 if j == i else 0 for j in range(n_isp)) for i in range(n_isp)]

  eqs = []
  all_integrals = set()

  def _poly_terms_isp(expr):
    if expr == 0:
      return []
    if n_isp == 0:
      return [((), sp.Rational(expr))]
    return [(tuple(int(e) for e in m), sp.Rational(c)) for m, c in sp.Poly(expr, *isp_vars).terms() if c != 0]

  for phi_isp, phi_0 in syz_res["syzygies"]:
    base_terms: Dict[Tuple[int, ...], sp.Rational] = {}
    for exp_t, c in _poly_terms_isp(phi_0):
      base_terms[exp_t] = base_terms.get(exp_t, sp.Rational(0)) - gamma_val * c

    q_terms: List[List[Tuple[Tuple[int, ...], sp.Rational]]] = [[] for _ in range(n_isp)]
    r_terms: List[List[Tuple[Tuple[int, ...], sp.Rational]]] = [[] for _ in range(n_isp)]
    for k in range(n_isp):
      for exp_t, c in _poly_terms_isp(phi_isp[k]):
        ek = exp_t[k]
        if ek > 0:
          e_dec = list(exp_t)
          e_dec[k] = ek - 1
          e_dec_t = tuple(e_dec)
          base_terms[e_dec_t] = base_terms.get(e_dec_t, sp.Rational(0)) + ek * c
          q_terms[k].append((e_dec_t, c))
        else:
          r_terms[k].append((exp_t, c))

    for sd in isp_seeds:
      eq: Dict[Tuple[int, ...], sp.Rational] = {}
      for exp_t, c in base_terms.items():
        if c != 0:
          nu_t = tuple(sd[j] - exp_t[j] for j in range(n_isp))
          eq[nu_t] = eq.get(nu_t, sp.Rational(0)) + c
      for k in range(n_isp):
        sdk = sd[k]
        if sdk == 0:
          continue
        for exp_t, c in q_terms[k]:
          nu_t = tuple(sd[j] - exp_t[j] for j in range(n_isp))
          eq[nu_t] = eq.get(nu_t, sp.Rational(0)) - sdk * c
        for exp_t, c in r_terms[k]:
          nu_t = tuple((sd[j] + 1 if j == k else sd[j] - exp_t[j]) for j in range(n_isp))
          eq[nu_t] = eq.get(nu_t, sp.Rational(0)) - sdk * c
      eq = {k: v for k, v in eq.items() if v != 0}
      if eq:
        eqs.append(eq)
        all_integrals.update(eq.keys())

  ordered_ints = sorted(all_integrals, key=lambda nt: (sum(max(0, x) for x in nt) + sum(max(0, -x) for x in nt), sum(abs(x) for x in nt), nt), reverse=True)
  col_of = {nu_t: idx for idx, nu_t in enumerate(ordered_ints)}
  n_cols = len(ordered_ints)

  def _get_rref(p):
    rows_m = [[0] * n_cols for _ in range(len(eqs))]
    for r_i, eq in enumerate(eqs):
      for nu_t, qv in eq.items():
        rows_m[r_i][col_of[nu_t]] = (int(qv.p) * pow(int(qv.q) % p, p - 2, p)) % p
    m_fp = flint.nmod_mat(len(rows_m), n_cols, [x for r in rows_m for x in r], p)
    rf, rk = m_fp.rref()
    return [[int(rf[i, j]) for j in range(n_cols)] for i in range(rk)]

  def _solve_sparse_masters(p, piv_cols, master_cols, piv_rows_idx):
    from .finite_field import SparseModPMatrix, sparse_markowitz_solve_modp, wiedemann_solve_modp
    r_piv = len(piv_cols)
    p_map = {c: idx for idx, c in enumerate(piv_cols)}
    p_row_dicts = []
    for r_orig in piv_rows_idx:
      rd = {}
      for nu_t, qv in eqs[r_orig].items():
        c = col_of[nu_t]
        if c in p_map:
          vm = (int(qv.p) * pow(int(qv.q) % p, p - 2, p)) % p
          if vm != 0:
            rd[p_map[c]] = vm
      p_row_dicts.append(rd)
    smat = SparseModPMatrix(r_piv, r_piv, p_row_dicts, p)
    cols_out = [[] for _ in range(r_piv)]
    for mc in master_cols:
      nu_mc = ordered_ints[mc]
      rhs_neg = [
          (p - (int(eqs[r_orig][nu_mc].p) * pow(int(eqs[r_orig][nu_mc].q) % p, p - 2, p)) % p) % p
          if nu_mc in eqs[r_orig] else 0
          for r_orig in piv_rows_idx
      ]
      sol_mc = sparse_markowitz_solve_modp([dict(rd) for rd in p_row_dicts], rhs_neg, r_piv, p)
      if sol_mc is None:
        sol_mc = wiedemann_solve_modp(smat, rhs_neg, p)
      for r_i in range(r_piv):
        cols_out[r_i].append(sol_mc[r_i] % p)
    return cols_out

  p0 = PRIMES_61[0]
  rref0 = _get_rref(p0)
  piv_cols = [next(c for c in range(n_cols) if rref0[r][c] != 0) for r in range(len(rref0))]
  piv_set = set(piv_cols)
  master_cols = [c for c in range(n_cols) if c not in piv_set]
  masters_isp = [ordered_ints[c] for c in master_cols]

  piv_rows_idx = None
  if n_cols > 100 and len(piv_cols) > 0:
    p_map = {c: idx for idx, c in enumerate(piv_cols)}
    t_rows = [[0] * len(eqs) for _ in range(len(piv_cols))]
    for r_orig, eq in enumerate(eqs):
      for nu_t, qv in eq.items():
        c = col_of[nu_t]
        if c in p_map:
          t_rows[p_map[c]][r_orig] = (int(qv.p) * pow(int(qv.q) % p0, p0 - 2, p0)) % p0
    trf, trk = flint.nmod_mat(len(piv_cols), len(eqs), [x for r in t_rows for x in r], p0).rref()
    if trk == len(piv_cols):
      piv_rows_idx = [next(j for j in range(len(eqs)) if int(trf[i, j]) != 0) for i in range(trk)]

  crt_coeffs = [[(p0 - rref0[r_i][mc]) % p0 for mc in master_cols] for r_i in range(len(piv_cols))]
  crt_mod = p0
  p_idx = 1
  p_ver = PRIMES_61[p_idx]
  p_idx += 1
  if piv_rows_idx is not None:
    ver_coeffs = _solve_sparse_masters(p_ver, piv_cols, master_cols, piv_rows_idx)
    len_match = True
  else:
    rref_v = _get_rref(p_ver)
    ver_coeffs = [[(p_ver - rref_v[r_i][mc]) % p_ver for mc in master_cols] for r_i in range(len(piv_cols))]
    len_match = (len(rref_v) == len(piv_cols))

  while True:
    all_ok = len_match
    cands = []
    if all_ok:
      for r_i in range(len(piv_cols)):
        row_q = []
        for m_pos in range(len(master_cols)):
          rec = wang_rational_reconstruct(crt_coeffs[r_i][m_pos], crt_mod)
          if rec is None or rec[1] % p_ver == 0 or (rec[0] * pow(rec[1] % p_ver, p_ver - 2, p_ver)) % p_ver != ver_coeffs[r_i][m_pos]:
            all_ok = False
            break
          row_q.append(sp.Rational(rec[0], rec[1]))
        if not all_ok:
          break
        cands.append(row_q)
    if all_ok:
      lifted_q = cands
      break
    for r_i in range(len(piv_cols)):
      for m_pos in range(len(master_cols)):
        crt_coeffs[r_i][m_pos], _ = crt_pair(crt_coeffs[r_i][m_pos], crt_mod, ver_coeffs[r_i][m_pos], p_ver)
    crt_mod *= p_ver
    p_ver = PRIMES_61[p_idx]
    p_idx += 1
    if piv_rows_idx is not None:
      ver_coeffs = _solve_sparse_masters(p_ver, piv_cols, master_cols, piv_rows_idx)
      len_match = True
    else:
      rref_v = _get_rref(p_ver)
      ver_coeffs = [[(p_ver - rref_v[r_i][mc]) % p_ver for mc in master_cols] for r_i in range(len(piv_cols))]
      len_match = (len(rref_v) == len(piv_cols))

  def _to_full(nu_isp):
    out_full = [1 if i in cut_set else 0 for i in range(n_z)]
    for pos, i_idx in enumerate(isp_indices):
      out_full[i_idx] = nu_isp[pos]
    return tuple(out_full)

  masters_full = [_to_full(m) for m in masters_isp]
  reductions = {_to_full(m): {_to_full(m): sp.Integer(1)} for m in masters_isp}
  for r_i, p_col in enumerate(piv_cols):
    rmap = {_to_full(masters_isp[mp]): lifted_q[r_i][mp] for mp in range(len(masters_isp)) if lifted_q[r_i][mp] != 0}
    reductions[_to_full(ordered_ints[p_col])] = rmap

  return {
      "reductions": reductions,
      "masters": masters_full,
      "n_syzygies": syz_res["n_syzygies"],
      "n_eqs": len(eqs),
      "t_syz": t_syz,
      "t_total": time.perf_counter() - t0,
      "backend": "blueprint_c_maximal_cut_isp",
  }



def _sparse_memo_det(mat_vals: List[List], rows: Tuple[int, ...], cols: Tuple[int, ...], cache: Dict, zero_val, one_val):
  """Memoized sparse minor determinant (Laplace/Schur-complement with shared sub-minor cache)."""
  key = (rows, cols)
  if key in cache:
    return cache[key]
  k = len(rows)
  if k == 0:
    return one_val
  if k == 1:
    val = mat_vals[rows[0]][cols[0]]
    cache[key] = val
    return val
  if k == 2:
    r0, r1 = rows
    c0, c1 = cols
    val = mat_vals[r0][c0] * mat_vals[r1][c1] - mat_vals[r0][c1] * mat_vals[r1][c0]
    cache[key] = val
    return val

  best_r_pos = 0
  best_nnz = k + 1
  for rp, r_idx in enumerate(rows):
    nnz = sum(1 for c_idx in cols if mat_vals[r_idx][c_idx] != zero_val)
    if nnz == 0:
      cache[key] = zero_val
      return zero_val
    if nnz < best_nnz:
      best_nnz = nnz
      best_r_pos = rp
      if nnz == 1:
        break

  r_piv = rows[best_r_pos]
  rem_rows = rows[:best_r_pos] + rows[best_r_pos + 1 :]
  acc = zero_val
  for cp, c_idx in enumerate(cols):
    entry = mat_vals[r_piv][c_idx]
    if entry == zero_val:
      continue
    sub_d = _sparse_memo_det(mat_vals, rem_rows, cols[:cp] + cols[cp + 1 :], cache, zero_val, one_val)
    if sub_d != zero_val:
      term = entry * sub_d
      acc = acc - term if ((best_r_pos + cp) % 2) else acc + term
  cache[key] = acc
  return acc


def _sympy_to_flint_mpoly(expr: sp.Expr, ctx, sym_list: Sequence[sp.Symbol]):
  import flint
  if expr == 0:
    return ctx.from_dict({})
  p = sp.Poly(sp.expand(expr), *sym_list)
  return ctx.from_dict({tuple(int(e) for e in m): flint.fmpq(int(sp.Rational(c).p), int(sp.Rational(c).q)) for m, c in p.terms()})


def _flint_mpoly_to_sympy(mp, sym_list: Sequence[sp.Symbol]) -> sp.Expr:
  if mp.is_zero():
    return sp.Integer(0)
  terms = []
  for mon, cq in mp.to_dict().items():
    num_c = int(cq.p)
    den_c = int(cq.q)
    facs = [sp.Integer(num_c)] if den_c == 1 else [sp.Rational(num_c, den_c)]
    for idx, pw in enumerate(mon):
      if pw == 1:
        facs.append(sym_list[idx])
      elif pw > 1:
        facs.append(sym_list[idx] ** pw)
    terms.append(facs[0] if len(facs) == 1 else sp.Mul(*facs, evaluate=False))
  return terms[0] if len(terms) == 1 else sp.Add(*terms, evaluate=False)


def desnanot_jacobi_cut_syzygies(
    g_mat: sp.Matrix,
    z_vars: Sequence[sp.Symbol],
    n_loops: int,
    cut_indices: Sequence[int],
    param_subs: Optional[Dict[sp.Symbol, sp.Rational]] = None,
    verify: bool = True,
    seed: int = 2026,
    return_flint: bool = False,
) -> Dict[str, object]:
  """Mode B (Combinatorial Schur-Complement / Desnanot-Jacobi): Zero-RREF-ansatz cut syzygies.

  Computes the algebraic matroid circuits of W_cut(z) = [psi^(g)_e|_{z_e=0}] via O(1)
  F_p rank probing (flint.nmod_mat), then assembles exact polynomial cut syzygies purely
  from memoized Desnanot-Jacobi / Laplace minors + multivariate GCD reduction — completely
  bypassing degree-D_max polynomial ansatz RREF matrices.
  """
  import random

  t0 = time.perf_counter()
  z_vars = tuple(z_vars)
  n_z = len(z_vars)
  cut_list = tuple(sorted(cut_indices))
  n_cut = len(cut_list)
  sub = dict(param_subs or {})

  gens = baikov_tangent_vectors(g_mat, z_vars, n_loops, verify=False)
  n_gens = len(gens)
  psi_sub = [[sp.expand(psi_vec[a].subs(sub)) for a in range(n_z)] for _, psi_vec, _ in gens]
  psi0_sub = [sp.expand(psi_0.subs(sub)) for _, _, psi_0 in gens]

  w_mat: List[List[sp.Expr]] = [
      [sp.expand(psi_sub[g][e].subs(z_vars[e], 0)) for g in range(n_gens)]
      for e in cut_list
  ]

  p0 = PRIMES_61[0]
  rng = random.Random(seed)
  z_sub_fp = {z: rng.randint(3, p0 - 3) for z in z_vars}

  def _expr_modp(expr):
    if expr == 0:
      return 0
    val = sp.Rational(expr.subs(z_sub_fp))
    return (int(val.p) * pow(int(val.q) % p0, p0 - 2, p0)) % p0

  w_fp = [[_expr_modp(w_mat[r][c]) for c in range(n_gens)] for r in range(n_cut)]
  piv_cols, free_cols, _ = rref_nullspace_modp_flint(w_fp, n_gens, p0)

  w_fp_t = [[w_fp[r][c] for r in range(n_cut)] for c in range(n_gens)]
  piv_rows, _, _ = rref_nullspace_modp_flint(w_fp_t, n_cut, p0)

  syzygies: List[Tuple[List[sp.Expr], sp.Expr]] = []
  circuit_records: List[Tuple[int, ...]] = []
  b_det = sp.expand(g_mat.subs(sub).det()) if (verify and n_z <= 5) else None
  db_dz = [sp.diff(b_det, z) for z in z_vars] if b_det is not None else None

  minor_cache: Dict = {}
  use_flint_mp = HAS_FLINT_MODP and all(
      c.is_Rational for row in w_mat for expr in row if expr != 0 for _, c in sp.Poly(expr, *z_vars).terms()
  )
  if use_flint_mp:
    import flint
    mp_ctx = flint.fmpq_mpoly_ctx.get(tuple(str(z) for z in z_vars), "degrevlex")
    mp_zero = mp_ctx.from_dict({})
    mp_one = mp_ctx.constant(1)
    w_flint = [[_sympy_to_flint_mpoly(expr, mp_ctx, z_vars) for expr in row] for row in w_mat]
    psi_flint = [[_sympy_to_flint_mpoly(expr, mp_ctx, z_vars) for expr in row] for row in psi_sub]
    psi0_flint = [_sympy_to_flint_mpoly(expr, mp_ctx, z_vars) for expr in psi0_sub]

  for f_col in free_cols:
    cand_cols = list(piv_cols) + [f_col]
    sub_fp = [[w_fp[r][c] for c in cand_cols] for r in piv_rows]
    _, _, ns_c = rref_nullspace_modp_flint(sub_fp, len(cand_cols), p0)
    if not ns_c:
      continue
    v_fp = ns_c[0]
    circuit_cols = tuple(cand_cols[idx] for idx, val in enumerate(v_fp) if val != 0)
    circuit_records.append(circuit_cols)

    k_need = len(circuit_cols) - 1
    if k_need == 0:
      g_only = circuit_cols[0]
      if use_flint_mp and return_flint:
        syzygies.append((list(psi_flint[g_only]), psi0_flint[g_only]))
      else:
        syzygies.append((list(psi_sub[g_only]), psi0_sub[g_only]))
      continue

    c_fp = [[w_fp[r][c] for r in piv_rows] for c in circuit_cols]
    r_piv_local, _, _ = rref_nullspace_modp_flint(c_fp, len(piv_rows), p0)
    use_rows = tuple(piv_rows[i] for i in r_piv_local[:k_need])

    if use_flint_mp:
      raw_mp = []
      for pos in range(len(circuit_cols)):
        cols_ex = circuit_cols[:pos] + circuit_cols[pos + 1 :]
        det_m = _sparse_memo_det(w_flint, use_rows, cols_ex, minor_cache, mp_zero, mp_one)
        raw_mp.append(-det_m if (pos % 2) else det_m)
      nz_mp = [c for c in raw_mp if not c.is_zero()]
      if not nz_mp:
        continue
      g_com = nz_mp[0]
      for nxt in nz_mp[1:]:
        g_com = g_com.gcd(nxt)
      min_mp = [c / g_com if (not c.is_zero() and g_com != mp_one) else c for c in raw_mp]
      # Scale by LCM of denominators and leading sign so integer coeffs are clean
      all_dens = [int(cq.q) for c in min_mp if not c.is_zero() for cq in c.to_dict().values()]
      lcm_d = sp.ilcm(*(all_dens or [1]))
      phi_mp = [mp_zero] * n_z
      phi0_mp = mp_zero
      for g_idx, p_g in zip(circuit_cols, min_mp):
        if p_g.is_zero():
          continue
        p_scaled = p_g * lcm_d
        for a in range(n_z):
          if not psi_flint[g_idx][a].is_zero():
            phi_mp[a] = phi_mp[a] + p_scaled * psi_flint[g_idx][a]
        if not psi0_flint[g_idx].is_zero():
          phi0_mp = phi0_mp + p_scaled * psi0_flint[g_idx]
      if return_flint:
        syzygies.append((phi_mp, phi0_mp))
      else:
        phi_vec = [_flint_mpoly_to_sympy(pm, z_vars) for pm in phi_mp]
        phi_0 = _flint_mpoly_to_sympy(phi0_mp, z_vars)
        syzygies.append((phi_vec, phi_0))
    else:
      raw_coeffs = []
      for pos in range(len(circuit_cols)):
        cols_ex = circuit_cols[:pos] + circuit_cols[pos + 1 :]
        det_m = _sparse_memo_det(w_mat, use_rows, cols_ex, minor_cache, sp.Integer(0), sp.Integer(1))
        raw_coeffs.append(sp.expand(-det_m if (pos % 2) else det_m))
      nz_c = [c for c in raw_coeffs if c != 0]
      if not nz_c:
        continue
      g_common = sp.gcd_list(nz_c) if len(nz_c) > 1 else nz_c[0]
      if g_common != 0 and g_common != 1:
        min_coeffs = [sp.Poly(c, *z_vars).quo(sp.Poly(g_common, *z_vars)).as_expr() if c != 0 else sp.Integer(0) for c in raw_coeffs]
      else:
        min_coeffs = raw_coeffs
      lcm_d = sp.ilcm(*[int(sp.fraction(sp.together(co))[1]) for co in min_coeffs if co != 0 and sp.fraction(sp.together(co))[1].is_Integer] or [1])
      min_coeffs = [sp.expand(co * lcm_d) for co in min_coeffs]
      phi_vec = [sp.Integer(0)] * n_z
      phi_0 = sp.Integer(0)
      for g_idx, p_g in zip(circuit_cols, min_coeffs):
        if p_g == 0:
          continue
        for a in range(n_z):
          phi_vec[a] = sp.expand(phi_vec[a] + p_g * psi_sub[g_idx][a])
        phi_0 = sp.expand(phi_0 + p_g * psi0_sub[g_idx])
      syzygies.append((phi_vec, phi_0))

    if verify:
      if use_flint_mp:
        for e in cut_list:
          if any(mon[e] == 0 for mon in phi_mp[e].to_dict()):
            raise RuntimeError(f"Desnanot-Jacobi cut divisibility failed on z_{e}.")
      else:
        for e in cut_list:
          if sp.expand(phi_vec[e].subs(z_vars[e], 0)) != 0:
            raise RuntimeError(f"Desnanot-Jacobi cut divisibility failed on z_{e}.")
      if b_det is not None and not return_flint and sp.expand(sum(phi_vec[a] * db_dz[a] for a in range(n_z)) + phi_0 * b_det) != 0:
        raise RuntimeError("Desnanot-Jacobi Baikov syzygy identity failed.")

  # For single-cut sectors (n_cut == 1), include exact Koszul-free z_{e0} * psi^{(p)} for pivot generators
  if n_cut == 1:
    e0 = cut_list[0]
    if use_flint_mp:
      z_e0_mp = mp_ctx.gen(e0)
      for p_col in piv_cols:
        p_vec_mp = [z_e0_mp * psi_flint[p_col][a] for a in range(n_z)]
        p0_mp = z_e0_mp * psi0_flint[p_col]
        if return_flint:
          syzygies.append((p_vec_mp, p0_mp))
        else:
          syzygies.append(([_flint_mpoly_to_sympy(pm, z_vars) for pm in p_vec_mp], _flint_mpoly_to_sympy(p0_mp, z_vars)))
    else:
      z_e0 = z_vars[e0]
      for p_col in piv_cols:
        syzygies.append(([sp.expand(z_e0 * psi_sub[p_col][a]) for a in range(n_z)], sp.expand(z_e0 * psi0_sub[p_col])))

  return {
      "n_syzygies": len(syzygies),
      "syzygies": syzygies,
      "circuits": circuit_records,
      "rank_w_cut": len(piv_cols),
      "t_total": time.perf_counter() - t0,
      "backend": "blueprint_c_desnanot_jacobi",
      "completeness": "combinatorial_circuit_submodule",
  }


