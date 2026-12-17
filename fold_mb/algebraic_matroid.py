"""FOLD Phase 3B: Algebraic Matroid NBC Partial-Fraction Decomposition.

Generalizes FOLD's linear matroid circuit engine to coupled irreducible
nonlinear denominators D_1(x), ..., D_M(x) in Q[x_1, ..., x_r]:
  1. Algebraic Matroid M_alg via O(1) F_p Jacobian Rank:
     Evaluates J_ij(x_0) = dD_i/dx_j(x_0) mod p at a random point x_0 in F_p^r.
     Minimal dependent row subsets C (rk J_C = |C| - 1) are the exact minimal
     algebraic circuits (found via flint.nmod_mat.nullspace).
  2. NBC(M_alg) Termination:
     Any denominator support with no broken circuit of M_alg has |S| <= r and
     full Jacobian rank -> automatically an algebraically independent Leinartas basis.
  3. Minimal-Circuit Peeling (Zero Global Macaulay Blowup):
     Peels strictly along a minimal circuit C (size <= r + 1):
       - Case 1 (V(C) = empty): Nullstellensatz sum_{j in C} A_j D_j = 1 on C alone.
       - Case 2 (V(C) != empty, c_0 = 0): Reconstructs the central algebraic
         relation F_C(D) = sum_{beta != 0} gamma_beta D^beta == 0 from F_p probes
         in D-space and peels via 1/D^m = -sum (gamma_beta/gamma_beta*) D^beta / D^{m+beta*}.
"""

import random
from itertools import combinations, combinations_with_replacement
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

from .finite_field import (
    PRIMES_61,
    crt_pair,
    rref_nullspace_modp_flint,
    wang_rational_reconstruct,
)


class AlgebraicMatroid:
  """Algebraic matroid M_alg(D_1, ..., D_M) computed via F_p Jacobian rank."""

  def __init__(
      self,
      denoms: Sequence[sp.Expr],
      vars_x: Sequence[sp.Symbol],
      p: Optional[int] = None,
      seed: int = 4242,
  ):
    self.denoms = [sp.expand(d) for d in denoms]
    self.vars_x = tuple(vars_x)
    self.M = len(self.denoms)
    self.r = len(self.vars_x)
    self.p = p or PRIMES_61[0]

    # Evaluate Jacobian J_{ij}(x_0) mod p at a generic point x_0 in F_p^r
    rng = random.Random(seed)
    x0 = [rng.randint(2, self.p - 2) for _ in range(self.r)]
    sub = {v: x0[j] for j, v in enumerate(self.vars_x)}

    self.jac_modp: List[List[int]] = []
    for d_expr in self.denoms:
      row = []
      for v in self.vars_x:
        dv = sp.Rational(sp.expand(sp.diff(d_expr, v)).subs(sub))
        row.append((int(dv.p) * pow(int(dv.q) % self.p, self.p - 2, self.p)) % self.p)
      self.jac_modp.append(row)

    self._circuit_masks: List[Tuple[int, int, Tuple[int, ...]]] = []
    self._no_circuit_cache: set = set()
    if self.M <= 14:
      self._precompute_circuits()

  def _is_dependent_subset(self, sub: Tuple[int, ...]) -> bool:
    """Check if rows `sub` of jac_modp are linearly dependent (rk < |sub|)."""
    if len(sub) > self.r:
      return True
    # Columns of submatrix = rows of J_sub -> transpose to r x |sub|
    rows_t = [[self.jac_modp[i][col] for i in sub] for col in range(self.r)]
    pivs, _, _ = rref_nullspace_modp_flint(rows_t, len(sub), self.p)
    return len(pivs) < len(sub)

  def _precompute_circuits(self) -> None:
    max_sz = min(self.r + 1, self.M)
    found_masks: List[int] = []
    for sz in range(1, max_sz + 1):
      for sub in combinations(range(self.M), sz):
        smask = 0
        for i in sub:
          smask |= 1 << i
        if any((cm & smask) == cm for cm in found_masks):
          continue
        if self._is_dependent_subset(sub):
          found_masks.append(smask)
          bc_mask = smask ^ (1 << sub[-1])
          self._circuit_masks.append((smask, bc_mask, sub))

  def find_circuit_mask(self, supp_mask: int) -> Optional[Tuple[int, ...]]:
    """Return minimal algebraic circuit C <= supp(m), or None if algebraically independent."""
    for smask, _, sub in self._circuit_masks:
      if (supp_mask & smask) == smask:
        return sub
    if self.M <= 14 or supp_mask in self._no_circuit_cache:
      return None

    active = [i for i in range(self.M) if (supp_mask >> i) & 1]
    if len(active) <= 1:
      self._no_circuit_cache.add(supp_mask)
      return None
    if not self._is_dependent_subset(tuple(active)):
      self._no_circuit_cache.add(supp_mask)
      return None

    # Minimalize active subset greedily in O(|active|) RREF checks
    cur = list(active)
    for idx_drop in list(active):
      if len(cur) <= 1:
        break
      cand = [x for x in cur if x != idx_drop]
      if self._is_dependent_subset(tuple(cand)):
        cur = cand
    sub_t = tuple(cur)
    smask = 0
    for i in sub_t:
      smask |= 1 << i
    self._circuit_masks.append((smask, smask ^ (1 << sub_t[-1]), sub_t))
    return sub_t


def _nonconst_monomial_exps(k: int, max_deg: int) -> List[Tuple[int, ...]]:
  """All exponent tuples beta in Z_{>=0}^k with 1 <= sum(beta) <= max_deg."""
  out: List[Tuple[int, ...]] = []

  def _rec(pos, rem, cur):
    if pos == k - 1:
      for e in range(rem + 1):
        tup = tuple(cur + [e])
        if any(tup):
          out.append(tup)
      return
    for e in range(rem + 1):
      _rec(pos + 1, rem - e, cur + [e])

  for d in range(1, max_deg + 1):
    # Filter exact degree d
    tmp: List[Tuple[int, ...]] = []
    def _rec_d(pos, rem, cur):
      if pos == k - 1:
        tmp.append(tuple(cur + [rem]))
        return
      for e in range(rem + 1):
        _rec_d(pos + 1, rem - e, cur + [e])
    _rec_d(0, d, [])
    out.extend(tmp)
  return out


def _find_central_circuit_relation(
    circuit_denoms: Sequence[sp.Expr],
    vars_x: Sequence[sp.Symbol],
    max_rel_deg: int = 3,
    seed: int = 777,
) -> Optional[Dict[Tuple[int, ...], sp.Rational]]:
  """Find central algebraic relation F_C(D) = sum_{beta != 0} gamma_beta D^beta == 0 over Q.

  Reconstructs F_C purely from F_p evaluations in D-space + CRT/Wang lifting.
  """
  k = len(circuit_denoms)
  r = len(vars_x)
  d_funcs = [sp.lambdify(vars_x, sp.expand(d), "math") for d in circuit_denoms]

  # Fast rational polynomial evaluation mod p
  d_polys = [sp.Poly(sp.expand(d), *vars_x) for d in circuit_denoms]
  d_terms_q = [[(exp_t, sp.Rational(c)) for exp_t, c in dp.terms()] for dp in d_polys]

  def _eval_d_modp(x_pt, p):
    vals = []
    for terms_q in d_terms_q:
      acc = 0
      for exp_t, qv in terms_q:
        cm = (int(qv.p) * pow(int(qv.q) % p, p - 2, p)) % p
        if cm == 0:
          continue
        mon = 1
        for j, pw in enumerate(exp_t):
          if pw:
            mon = (mon * pow(x_pt[j], pw, p)) % p
        acc = (acc + cm * mon) % p
      vals.append(acc)
    return vals

  d_deg_bounds = [
      (min(sum(e) for e, _ in tq), max(sum(e) for e, _ in tq)) if tq else (0, 0)
      for tq in d_terms_q
  ]

  for rel_deg in range(1, max_rel_deg + 1):
    raw_monoms = _nonconst_monomial_exps(k, rel_deg)
    # Newton-polytope degree-overlap pruning: a monomial D^beta cannot appear alone at an extreme degree
    deg_intervals = [
        (
            sum(beta[j] * d_deg_bounds[j][0] for j in range(k)),
            sum(beta[j] * d_deg_bounds[j][1] for j in range(k)),
        )
        for beta in raw_monoms
    ]
    monoms = [
        beta
        for idx_b, beta in enumerate(raw_monoms)
        if any(
            idx_o != idx_b and not (deg_intervals[idx_b][1] < deg_intervals[idx_o][0] or deg_intervals[idx_b][0] > deg_intervals[idx_o][1])
            for idx_o in range(len(raw_monoms))
        )
    ]
    if len(monoms) < 2:
      continue
    n_cols = len(monoms)
    n_rows = n_cols + 4

    def _build_mat_modp(p):
      rng = random.Random(seed)
      rows = []
      for _ in range(n_rows):
        x_pt = [rng.randint(2, p - 2) for _ in range(r)]
        dv = _eval_d_modp(x_pt, p)
        row = []
        for beta in monoms:
          val = 1
          for j, bp in enumerate(beta):
            if bp:
              val = (val * pow(dv[j], bp, p)) % p
          row.append(val)
        rows.append(row)
      return rows

    p0 = PRIMES_61[0]
    piv0, free0, bas0 = rref_nullspace_modp_flint(_build_mat_modp(p0), n_cols, p0)
    if not bas0:
      continue

    # Pick the nullspace vector with smallest support
    best_idx = min(range(len(bas0)), key=lambda i: sum(1 for x in bas0[i] if x != 0))
    crt_vec = list(bas0[best_idx])
    crt_mod = p0
    p_idx = 1
    p_ver = PRIMES_61[p_idx]
    p_idx += 1
    piv_v, free_v, bas_v = rref_nullspace_modp_flint(_build_mat_modp(p_ver), n_cols, p_ver)
    if piv_v != piv0 or free_v != free0:
      continue

    rel_q = None
    while True:
      all_ok = (piv_v == piv0 and free_v == free0)
      cands = []
      if all_ok:
        for c_j in range(n_cols):
          rec = wang_rational_reconstruct(crt_vec[c_j], crt_mod)
          if rec is None or rec[1] % p_ver == 0 or (rec[0] * pow(rec[1] % p_ver, p_ver - 2, p_ver)) % p_ver != bas_v[best_idx][c_j]:
            all_ok = False
            break
          cands.append(sp.Rational(rec[0], rec[1]))
      if all_ok:
        rel_q = {monoms[j]: cands[j] for j in range(n_cols) if cands[j] != 0}
        break
      if p_idx >= len(PRIMES_61):
        break
      for c_j in range(n_cols):
        crt_vec[c_j], _ = crt_pair(crt_vec[c_j], crt_mod, bas_v[best_idx][c_j], p_ver)
      crt_mod *= p_ver
      p_ver = PRIMES_61[p_idx]
      p_idx += 1
      piv_v, free_v, bas_v = rref_nullspace_modp_flint(_build_mat_modp(p_ver), n_cols, p_ver)

    if rel_q:
      # Exact symbolic verification
      check_expr = sum(
          c * sp.Mul(*(circuit_denoms[j] ** bp for j, bp in enumerate(beta) if bp > 0))
          for beta, c in rel_q.items()
      )
      if sp.expand(check_expr) == 0:
        return rel_q
  return None


def compute_bkk_mixed_volume(
    polys: Sequence[sp.Expr],
    vars_elim: Sequence[sp.Symbol],
) -> int:
  """Compute the exact normalized BKK mixed volume MV(Delta_1, ..., Delta_n) via inclusion-exclusion.

  Returns the normalized integer mixed volume n! * MV, which equals the generic
  BKK root count (for n equations in n variables) and bounds sparse resultant degrees.
  """
  import math
  import numpy as np
  from itertools import combinations
  from scipy.spatial import ConvexHull

  vt = tuple(vars_elim)
  n = len(vt)
  if n == 0 or len(polys) != n:
    raise ValueError(f"Expected {n} polynomials in {n} variables for mixed volume.")

  supports: List[List[Tuple[int, ...]]] = []
  for p_expr in polys:
    p_obj = sp.Poly(sp.expand(p_expr), *vt)
    pts = sorted({tuple(int(e) for e in m) for m, c in p_obj.terms() if c != 0})
    if not pts:
      return 0
    supports.append(pts)

  if n == 1:
    pts = supports[0]
    return max(p[0] for p in pts) - min(p[0] for p in pts)

  def _minkowski_sum(sup_list):
    cur = {tuple([0] * n)}
    for s in sup_list:
      nxt = set()
      for a in cur:
        for b in s:
          nxt.add(tuple(a[i] + b[i] for i in range(n)))
      cur = nxt
    return list(cur)

  mv_sum = 0.0
  for sz in range(1, n + 1):
    sign = 1.0 if ((n - sz) % 2 == 0) else -1.0
    for comb in combinations(range(n), sz):
      msum = _minkowski_sum([supports[i] for i in comb])
      if len(msum) <= n:
        vol = 0.0
      else:
        arr = np.array(msum, dtype=float)
        centered = arr - arr[0]
        _, svals, _ = np.linalg.svd(centered, full_matrices=False)
        if np.sum(svals > 1e-10) < n:
          vol = 0.0
        else:
          vol = float(ConvexHull(arr).volume)
      mv_sum += sign * vol
  return max(0, int(round(mv_sum)))


def bkk_sparse_resultant_peel(
    circuit_denoms: Sequence[sp.Expr],
    vars_elim: Sequence[sp.Symbol],
    all_vars: Sequence[sp.Symbol],
) -> Optional[Tuple[List[sp.Expr], sp.Expr, int]]:
  """Compute sparse BKK Minkowski-polytope resultant peel sum_j A_j D_j = R_BKK(vars_rem).

  Restricts the elimination Macaulay/Canny-Emiris matrix strictly to the
  sparse Minkowski-sum Newton polytope and prunes isolated singleton columns before
  exact sparse nullspace extraction. Returns (A_list, R_BKK, mixed_volume) or None.
  """
  from sympy.polys.matrices import DomainMatrix

  elim = tuple(vars_elim)
  n_elim = len(elim)
  k = len(circuit_denoms)
  if n_elim == 0 or k != n_elim + 1:
    return None

  d_polys = [sp.Poly(sp.expand(d), *elim) for d in circuit_denoms]
  supports = [[tuple(int(e) for e in m) for m, c in dp.terms() if c != 0] for dp in d_polys]
  if any(len(s) <= 1 for s in supports):
    return None

  mv = compute_bkk_mixed_volume(circuit_denoms[:n_elim], elim)
  max_tot = sum(max(sum(pt) for pt in s) for s in supports) - n_elim
  if max_tot < 0:
    max_tot = 0

  shift_sets: List[List[Tuple[int, ...]]] = []
  for s in supports:
    d_max_j = max(sum(pt) for pt in s)
    rem_d = max(0, max_tot - d_max_j)
    s_j: List[Tuple[int, ...]] = []
    def _rec_s(pos, rem, cur):
      if pos == n_elim - 1:
        for e in range(rem + 1):
          s_j.append(tuple(cur + [e]))
        return
      for e in range(rem + 1):
        _rec_s(pos + 1, rem - e, cur + [e])
    _rec_s(0, rem_d, [])
    shift_sets.append(sorted(s_j, key=lambda t: (sum(t), t)))

  d_terms_expr = [[(tuple(int(e) for e in m), sp.expand(c)) for m, c in dp.terms() if c != 0] for dp in d_polys]
  cols_meta: List[Tuple[int, Tuple[int, ...]]] = []
  col_entries: List[Dict[Tuple[int, ...], sp.Expr]] = []
  zero_b = (0,) * n_elim

  for j in range(k):
    for alpha in shift_sets[j]:
      cmap: Dict[Tuple[int, ...], sp.Expr] = {}
      for d_exp, d_coeff in d_terms_expr[j]:
        beta = tuple(alpha[p] + d_exp[p] for p in range(n_elim))
        cmap[beta] = cmap.get(beta, sp.Integer(0)) + d_coeff
      cols_meta.append((j, alpha))
      col_entries.append(cmap)

  active_cols = set(range(len(col_entries)))
  changed = True
  while changed and active_cols:
    changed = False
    row_to_cols: Dict[Tuple[int, ...], List[int]] = {}
    for c_idx in active_cols:
      for beta, cv in col_entries[c_idx].items():
        if beta != zero_b and cv != 0:
          row_to_cols.setdefault(beta, []).append(c_idx)
    to_drop = {clist[0] for clist in row_to_cols.values() if len(clist) == 1}
    if to_drop:
      active_cols -= to_drop
      changed = True

  kept_cols = sorted(active_cols)
  if not kept_cols:
    return None

  nz_rows = sorted({
      beta for c_idx in kept_cols for beta, cv in col_entries[c_idx].items() if beta != zero_b and cv != 0
  })
  row_of = {b: r for r, b in enumerate(nz_rows)}

  if not nz_rows:
    null_vecs = [[sp.Integer(1) if i == j else sp.Integer(0) for j in range(len(kept_cols))] for i in range(len(kept_cols))]
  else:
    mat_rows = [[sp.Integer(0)] * len(kept_cols) for _ in range(len(nz_rows))]
    for new_c, old_c in enumerate(kept_cols):
      for beta, cv in col_entries[old_c].items():
        if beta != zero_b and cv != 0:
          mat_rows[row_of[beta]][new_c] = cv
    is_num_mat = all(v.is_Rational for r_m in mat_rows for v in r_m)
    if is_num_mat:
      n_kc = len(kept_cols)
      def _bkk_modp(p):
        return [[(int(sp.Rational(v).p) * pow(int(sp.Rational(v).q) % p, p - 2, p)) % p for v in r_m] for r_m in mat_rows]
      p0 = PRIMES_61[0]
      piv0, free0, bas0 = rref_nullspace_modp_flint(_bkk_modp(p0), n_kc, p0)
      if not bas0:
        null_vecs = []
      else:
        crt_b = [list(vec) for vec in bas0]
        crt_m = p0
        pi = 1
        pv = PRIMES_61[pi]
        pi += 1
        piv_v, free_v, bas_v = rref_nullspace_modp_flint(_bkk_modp(pv), n_kc, pv)
        null_vecs = []
        while True:
          ok = (piv_v == piv0 and free_v == free0)
          cands = []
          if ok:
            for bi in range(len(bas0)):
              rq = []
              for cj in range(n_kc):
                rec = wang_rational_reconstruct(crt_b[bi][cj], crt_m)
                if rec is None or rec[1] % pv == 0 or (rec[0] * pow(rec[1] % pv, pv - 2, pv)) % pv != bas_v[bi][cj]:
                  ok = False
                  break
                rq.append(sp.Rational(rec[0], rec[1]))
              if not ok:
                break
              cands.append(rq)
          if ok:
            null_vecs = cands
            break
          if pi >= len(PRIMES_61):
            break
          for bi in range(len(bas0)):
            for cj in range(n_kc):
              crt_b[bi][cj], _ = crt_pair(crt_b[bi][cj], crt_m, bas_v[bi][cj], pv)
          crt_m *= pv
          pv = PRIMES_61[pi]
          pi += 1
          piv_v, free_v, bas_v = rref_nullspace_modp_flint(_bkk_modp(pv), n_kc, pv)
    else:
      dm = DomainMatrix.from_Matrix(sp.Matrix(mat_rows))
      ns_m = dm.nullspace().to_Matrix()
      null_vecs = [[sp.expand(ns_m[r, c]) for c in range(len(kept_cols))] for r in range(ns_m.rows)]

  for vec in sorted(null_vecs, key=lambda v: sum(1 for x in v if x != 0)):
    res_expr = sp.Integer(0)
    for new_c, coeff_v in enumerate(vec):
      if coeff_v != 0:
        c_const = col_entries[kept_cols[new_c]].get(zero_b, sp.Integer(0))
        if c_const != 0:
          res_expr += coeff_v * c_const
    res_expr = sp.expand(res_expr)
    if res_expr == 0:
      continue

    a_list = [sp.Integer(0)] * k
    for new_c, coeff_v in enumerate(vec):
      if coeff_v == 0:
        continue
      j, alpha = cols_meta[kept_cols[new_c]]
      mon = sp.Mul(*(elim[p] ** alpha[p] for p in range(n_elim) if alpha[p] > 0))
      a_list[j] += coeff_v * mon
    a_list = [sp.expand(a) for a in a_list]
    if sp.expand(sum(a_list[j] * circuit_denoms[j] for j in range(k)) - res_expr) == 0:
      return a_list, res_expr, mv
  return None


def algebraic_matroid_nbc_pfd(
    numerator: sp.Expr,
    denoms: Sequence[sp.Expr],
    vars_x: Sequence[sp.Symbol],
    init_m: Optional[Sequence[int]] = None,
    max_rel_deg: int = 3,
    verify: bool = True,
) -> Tuple[Dict[Tuple[Tuple[int, int], ...], sp.Expr], List[sp.Expr], Dict[str, int]]:
  """Phase 3B: Algebraic Matroid NBC PFD for coupled irreducible nonlinear denominators."""
  from .nonlinear import adjugate_sylvester_peel, nullstellensatz_peel_modp

  vars_t = tuple(vars_x)
  denom_list = [sp.expand(d) for d in denoms]
  matroid = AlgebraicMatroid(denom_list, vars_t)
  denom_index = {d: i for i, d in enumerate(denom_list)}

  def _register(expr: sp.Expr) -> Tuple[sp.Expr, int]:
    expr = sp.expand(expr)
    if expr in denom_index:
      return sp.Integer(1), denom_index[expr]
    for idx, ex in enumerate(denom_list):
      if sp.expand(expr - ex) == 0:
        return sp.Integer(1), idx
      if sp.expand(expr + ex) == 0:
        return sp.Integer(-1), idx
    idx = len(denom_list)
    denom_list.append(expr)
    denom_index[expr] = idx
    return sp.Integer(1), idx

  start_pows = (
      {i: 1 for i in range(len(denom_list))}
      if init_m is None
      else {i: int(m) for i, m in enumerate(init_m) if int(m) > 0}
  )

  work: List[Tuple[Dict[int, int], sp.Expr]] = [(start_pows, sp.expand(numerator))]
  finished: Dict[Tuple[Tuple[int, int], ...], sp.Expr] = {}
  stats = {
      "case1_nullstellensatz": 0,
      "case2_central_circuit": 0,
      "bkk_resultant_peels": 0,
      "resultant_fallback": 0,
  }
  c1_cache: Dict[Tuple[int, ...], Optional[List[sp.Expr]]] = {}
  c2_cache: Dict[Tuple[int, ...], Optional[Dict[Tuple[int, ...], sp.Rational]]] = {}
  seen_central_states = set()

  while work:
    pows, num = work.pop()
    num = sp.expand(num)
    if num == 0:
      continue
    active = [idx for idx, m in sorted(pows.items()) if m > 0]
    if not active:
      finished[()] = sp.cancel(finished.get((), sp.Integer(0)) + num)
      continue

    supp_mask = 0
    for idx in active:
      supp_mask |= 1 << idx

    if all(idx < matroid.M for idx in active):
      circuit = matroid.find_circuit_mask(supp_mask)
    else:
      circuit = AlgebraicMatroid(denom_list, vars_t).find_circuit_mask(supp_mask)

    if circuit is None:
      key = tuple((idx, pows[idx]) for idx in active)
      finished[key] = sp.cancel(finished.get(key, sp.Integer(0)) + num)
      if finished[key] == 0:
        del finished[key]
      continue

    c_denoms = [denom_list[i] for i in circuit]
    if circuit not in c1_cache:
      tot_cdeg = sum(
          max(sum(m) for m, _ in sp.Poly(d, *vars_t).terms()) if not d.is_number else 0
          for d in c_denoms
      )
      eff_null_deg = max(max_rel_deg, min(6, tot_cdeg - len(vars_t) + 1))
      c1_cache[circuit] = nullstellensatz_peel_modp(c_denoms, vars_t, max_deg=eff_null_deg)
    a_pols = c1_cache[circuit]

    if a_pols is not None:
      for pos, drop_i in enumerate(circuit):
        if a_pols[pos] == 0:
          continue
        new_p = dict(pows)
        new_p[drop_i] -= 1
        if new_p[drop_i] <= 0:
          del new_p[drop_i]
        work.append((new_p, sp.expand(num * a_pols[pos])))
      stats["case1_nullstellensatz"] += 1
      continue
    if circuit not in c2_cache:
      eff_c2_deg = max(max_rel_deg, 4)
      c2_cache[circuit] = _find_central_circuit_relation(c_denoms, vars_t, max_rel_deg=eff_c2_deg)
    rel = c2_cache[circuit]

    state_sig = tuple((i, pows[i]) for i in active)
    if rel is not None and state_sig not in seen_central_states:
      seen_central_states.add(state_sig)
      beta_star = min(rel.keys(), key=lambda b: (sum(b), -b[-1], b))
      g_star = rel[beta_star]
      new_branches = []
      for beta, gamma in rel.items():
        if beta == beta_star:
          continue
        new_p = dict(pows)
        num_mul = -gamma / g_star
        for pos, idx in enumerate(circuit):
          net = new_p.get(idx, 0) + beta_star[pos] - beta[pos]
          if net > 0:
            new_p[idx] = net
          elif net == 0:
            new_p.pop(idx, None)
          else:
            new_p.pop(idx, None)
            num_mul = num_mul * (denom_list[idx] ** (-net))
        new_branches.append((new_p, sp.expand(num * num_mul)))
      if new_branches:
        work.extend(new_branches)
        stats["case2_central_circuit"] += 1
        continue

    # Case 3: Sparse BKK Mixed-Volume Resultant Peel across the full circuit C (before dense Sylvester)
    peeled_res = False
    n_elim = len(circuit) - 1
    if 1 <= n_elim <= len(vars_t):
      for elim_sub in combinations(vars_t, n_elim):
        bkk_res = bkk_sparse_resultant_peel(c_denoms, elim_sub, vars_t)
        if bkk_res is None:
          continue
        a_list, res, _mv = bkk_res
        fac_c, fac_l = sp.factor_list(res, *vars_t)
        for pos, drop_i in enumerate(circuit):
          if a_list[pos] == 0:
            continue
          new_p = dict(pows)
          new_p[drop_i] -= 1
          if new_p[drop_i] <= 0:
            del new_p[drop_i]
          sgn_acc = sp.Integer(1)
          c_rem = fac_c
          for rf, rexp in fac_l:
            if not any(v in rf.free_symbols for v in vars_t):
              c_rem *= rf ** rexp
            else:
              sg, r_idx = _register(rf)
              if rexp % 2 == 1:
                sgn_acc *= sg
              new_p[r_idx] = new_p.get(r_idx, 0) + int(rexp)
          work.append((new_p, sp.expand(num * a_list[pos] * sgn_acc) / c_rem))
        stats["bkk_resultant_peels"] += 1
        peeled_res = True
        break

    if not peeled_res:
      for var in vars_t:
        if var in denom_list[circuit[0]].free_symbols and var in denom_list[circuit[1]].free_symbols:
          i1, i2 = circuit[0], circuit[1]
          a1, a2, res = adjugate_sylvester_peel(denom_list[i1], denom_list[i2], var)
          fac_c, fac_l = sp.factor_list(res, *vars_t)
          for drop_i, cof in ((i1, a1), (i2, a2)):
            new_p = dict(pows)
            new_p[drop_i] -= 1
            if new_p[drop_i] <= 0:
              del new_p[drop_i]
            sgn_acc = sp.Integer(1)
            c_rem = fac_c
            for rf, rexp in fac_l:
              if not any(v in rf.free_symbols for v in vars_t):
                c_rem *= rf ** rexp
              else:
                sg, r_idx = _register(rf)
                if rexp % 2 == 1:
                  sgn_acc *= sg
                new_p[r_idx] = new_p.get(r_idx, 0) + int(rexp)
            work.append((new_p, sp.expand(num * cof * sgn_acc) / c_rem))
          stats["resultant_fallback"] += 1
          peeled_res = True
          break
    if not peeled_res:
      key = tuple((idx, pows[idx]) for idx in active)
      finished[key] = sp.cancel(finished.get(key, sp.Integer(0)) + num)

  finished = {k: v for k, v in finished.items() if v != 0}
  if verify:
    recon = sum(
        val if not k else val / sp.Mul(*(denom_list[i] ** pw for i, pw in k))
        for k, val in finished.items()
    )
    orig = numerator / sp.Mul(*(denom_list[i] ** m for i, m in start_pows.items()))
    if sp.cancel(recon - orig) != 0:
      raise RuntimeError("Phase 3B AlgebraicMatroid NBC PFD round-trip verification failed.")

  return finished, denom_list, stats



