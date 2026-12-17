import time
import sympy as sp
from sympy.polys.matrices import DomainMatrix
from scipy import integrate
import numpy as np
import scipy.linalg
from .nbc_pfd import fold_mb_nbc_reduce
from .mb_shift_algebra import generate_sunset_mb_shift_equations


MASTERS = [
    ("J", 1, 1, 1),
    ("J", 1, 1, 0),
    ("J", 1, 0, 1),
    ("J", 0, 1, 1),
]


def reduce_sunset_mb_rhs_fold(num_poly, nu1, nu2, nu3, d, z1, z2):
  """Reduce a sunset Mellin-Barnes rational multiplier via FOLD-MB NBC PFD."""
  nu = nu1 + nu2 + nu3
  H3m = d / 2 - nu1 - z1 - 1
  H4m = d / 2 - nu2 - z2 - 1
  H6m = nu - d + z1 + z2 - 1
  H7m = nu1 + nu2 - d / 2 + z1 + z2 - 1
  denom_forms = [("H3m", H3m), ("H4m", H4m), ("H6m", H6m), ("H7m", H7m)]
  nbc_dict, _, _, _ = fold_mb_nbc_reduce(num_poly, denom_forms, (z1, z2))
  return nbc_dict


def _positive_compositions(n, k):
  if k == 1:
    yield (n,)
    return
  for x in range(1, n - k + 2):
    for rest in _positive_compositions(n - x, k - 1):
      yield (x,) + rest


def _tadpole_ratio(n, mass2, d):
  out = sp.Integer(1)
  for q in range(1, n):
    out *= (q - d / 2) / (q * mass2)
  return sp.cancel(out)


def _boundary_to_master(nu, mass2, d):
  pos = [i for i, x in enumerate(nu) if x > 0]
  if len(pos) < 2:
    return sp.Integer(0), None
  if len(pos) == 3:
    return sp.Integer(1), nu
  master = tuple(1 if i in pos else 0 for i in range(3))
  coeff = sp.Integer(1)
  for idx in pos:
    coeff *= _tadpole_ratio(nu[idx], mass2[idx], d)
  return sp.cancel(coeff), master


def _independent_columns_numeric(mat):
  q, r, piv = scipy.linalg.qr(mat, pivoting=True, mode="economic")
  rank = int(
      np.sum(np.abs(np.diag(r)) > max(mat.shape) * np.finfo(float).eps * abs(r[0, 0]))
  )
  return sorted(int(x) for x in piv[:rank]), rank



def build_and_solve_sunset_laporta(
    max_extra_dots=2, symbolic=False, d_val=None, mass2_vals=None
):
  """Generate and solve the sparse Laporta system from pure MB shift algebra.

  Uses Lemma 2.1 Mellin-Barnes parameter/contour shift identities reduced onto
  the canonical NBC basis via ``fold_mb_nbc_reduce``.

  Parameters:
      max_extra_dots: Maximum total extra propagator dots above (1, 1, 1).
      symbolic: If True, solves over symbolic QQ(d, m1_sq, m2_sq, m3_sq) via
          DomainMatrix. If False, solves at exact rational point ``d_val``,
          ``mass2_vals`` (defaults to d=5/2, m^2=(13/10, 27/10, 41/10)).
  """
  t0 = time.perf_counter()
  if symbolic:
    d = sp.Symbol("d")
    mass2 = sp.symbols("m1_sq m2_sq m3_sq")
  else:
    d = sp.Rational(5, 2) if d_val is None else d_val
    mass2 = (
        (sp.Rational(13, 10), sp.Rational(27, 10), sp.Rational(41, 10))
        if mass2_vals is None
        else tuple(mass2_vals)
    )

  target_total = 3 + max_extra_dots

  seeds = []
  for total in range(3, target_total + 1):
    seeds.extend(tuple(x) for x in _positive_compositions(total, 3))
  positive = []
  for total in range(4, target_total + 2):
    positive.extend(tuple(x) for x in _positive_compositions(total, 3))

  internal_masters = [(1, 1, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
  unknowns = positive + internal_masters
  col = {u: i for i, u in enumerate(unknowns)}
  rows = []

  for seed in seeds:
    for eq in generate_sunset_mb_shift_equations(seed, d, mass2):
      row = [sp.Integer(0) for _ in unknowns]
      for tt, val in eq.items():
        bc, bm = _boundary_to_master(tt, mass2, d)
        if bm is None:
          continue
        if len([x for x in tt if x > 0]) == 2:
          key = bm
          val = val * bc
        else:
          key = tt
        row[col[key]] = sp.expand(row[col[key]] + val)
      rows.append(row)

  t_gen = time.perf_counter() - t0
  t1 = time.perf_counter()
  mat = sp.Matrix(rows)
  npos = len(positive)
  B = mat[:, :npos]
  C = mat[:, npos:]

  if symbolic:
    probe = {d: 2.5, mass2[0]: 1.3, mass2[1]: 2.7, mass2[2]: 4.1}
    Bnp = np.array(
        [[float(x.subs(probe)) for x in row] for row in B.tolist()], dtype=float
    )
  else:
    Bnp = np.array([[float(x) for x in row] for row in B.tolist()], dtype=float)

  eq_rows, rank = _independent_columns_numeric(Bnp.T)
  Bsel = B[eq_rows, :]
  Csel = C[eq_rows, :]

  reductions = {}
  if symbolic:
    dm_B = DomainMatrix.from_Matrix(Bsel).to_field()
    dm_C = DomainMatrix.from_Matrix(Csel).to_field()
    dm_B, dm_C = dm_B.unify(dm_C)
    sol_dm = dm_B.lu_solve(-dm_C)
    for total in range(4, target_total + 1):
      for target in _positive_compositions(total, 3):
        target = tuple(target)
        ti = positive.index(target)
        expr_map = {}
        for j, public in enumerate(MASTERS):
          coeff = sol_dm[ti, j].element.as_expr()
          if coeff != 0:
            expr_map[public] = sp.factor(coeff)
        reductions[("J", *target)] = expr_map
  else:
    Bsel_np = np.array(
        [[float(x) for x in row] for row in Bsel.tolist()], dtype=float
    )
    pos_rows, rank2 = _independent_columns_numeric(Bsel_np)
    if rank2 != rank:
      raise RuntimeError("inconsistent independent-row ranks in Laporta lattice")

    for total in range(4, target_total + 1):
      for target in _positive_compositions(total, 3):
        target = tuple(target)
        ti = unknowns.index(target)
        e = sp.zeros(npos, 1)
        e[ti] = 1
        square = Bsel.T[pos_rows, :]
        rhs = e[pos_rows, :]
        w = square.LUsolve(rhs)
        residual = Bsel.T * w - e
        if any(sp.expand(x) != 0 for x in residual):
          raise RuntimeError(f"target {target} outside Laporta row space")
        coeffs = -(Csel.T * w)
        expr_map = {}
        for internal, public in zip(internal_masters, MASTERS):
          j = internal_masters.index(internal)
          coeff = sp.cancel(coeffs[j])
          if coeff != 0:
            expr_map[public] = coeff
        reductions[("J", *target)] = expr_map

  t_solve = time.perf_counter() - t1
  build_and_solve_sunset_laporta.last_domain_matrix = DomainMatrix.from_Matrix(mat)
  return reductions, len(rows), len(unknowns), t_gen, t_solve



def verify_sunset_numerical_d52(reductions):
  """Compare reductions against 2D Schwinger integration at d = 5/2."""
  d_val = 2.5
  m1_sq, m2_sq, m3_sq = 1.3, 2.7, 4.1
  cache = {}

  def J_num(n1, n2, n3):
    key = (n1, n2, n3)
    if key in cache:
      return cache[key]
    if n3 == 0:
      t1 = float(sp.gamma(n1 - d_val / 2) / sp.gamma(n1)) * (m1_sq ** (d_val / 2 - n1))
      t2 = float(sp.gamma(n2 - d_val / 2) / sp.gamma(n2)) * (m2_sq ** (d_val / 2 - n2))
      out = t1 * t2
    elif n2 == 0:
      t1 = float(sp.gamma(n1 - d_val / 2) / sp.gamma(n1)) * (m1_sq ** (d_val / 2 - n1))
      t3 = float(sp.gamma(n3 - d_val / 2) / sp.gamma(n3)) * (m3_sq ** (d_val / 2 - n3))
      out = t1 * t3
    elif n1 == 0:
      t2 = float(sp.gamma(n2 - d_val / 2) / sp.gamma(n2)) * (m2_sq ** (d_val / 2 - n2))
      t3 = float(sp.gamma(n3 - d_val / 2) / sp.gamma(n3)) * (m3_sq ** (d_val / 2 - n3))
      out = t2 * t3
    else:
      nu = n1 + n2 + n3
      pref = float(sp.gamma(nu - d_val) / (sp.gamma(n1) * sp.gamma(n2) * sp.gamma(n3)))

      def integrand(x2, x1):
        x3 = 1.0 - x1 - x2
        U = x1 * x2 + x2 * x3 + x3 * x1
        F = x1 * m1_sq + x2 * m2_sq + x3 * m3_sq
        return (
            (x1 ** (n1 - 1))
            * (x2 ** (n2 - 1))
            * (x3 ** (n3 - 1))
            * (U ** (-d_val / 2))
            * (F ** (d_val - nu))
        )

      val, _ = integrate.dblquad(
          integrand, 0.0, 1.0, 0.0, lambda x1: 1.0 - x1,
          epsabs=2e-14, epsrel=2e-14,
      )
      out = pref * val
    cache[key] = out
    return out

  errors = {}
  for target in [("J", 2, 1, 1), ("J", 2, 2, 1), ("J", 3, 1, 1)]:
    direct_val = J_num(*target[1:])
    recon_val = sum(float(coeff) * J_num(*m[1:]) for m, coeff in reductions[target].items())
    errors[target] = abs(direct_val - recon_val) / abs(direct_val)
  return errors


def _match_boundary_to_tadpoles(boundary_expr, propagators, d_sym):
  """Decompose a 0-fold Gamma boundary expression onto 1-propagator tadpole masters."""
  if sp.expand(boundary_expr) == 0:
    return {}
  tad_exprs = []
  for idx, (_, m2_e, _) in enumerate(propagators):
    if m2_e != 0:
      mask = tuple(1 if i == idx else 0 for i in range(len(propagators)))
      t_val = sp.gamma(1 - d_sym / 2) * (m2_e ** (d_sym / 2 - 1))
      tad_exprs.append((mask, t_val))

  out = {}
  rem = sp.expand(boundary_expr)
  for term in sp.Add.make_args(rem):
    matched = False
    for mask, t_val in tad_exprs:
      ratio = sp.gammasimp(term / t_val)
      if not ratio.has(sp.gamma):
        pows_ok = all(not p.exp.has(d_sym) for p in ratio.atoms(sp.Pow))
        if pows_ok:
          key = ("J",) + mask
          out[key] = sp.cancel(out.get(key, sp.Integer(0)) + sp.factor(ratio))
          matched = True
          break
    if not matched:
      raise RuntimeError(f"Unmatched 0-fold boundary residue term: {term}")
  return {k: v for k, v in out.items() if v != 0}


def _solve_sparse_laporta_system(
    B_rows, C_rows, top_unknowns, all_masters, targets, sub_reductions, top_master, d_sym
):
  """Select independent rows via pivoted QR and solve B * x = -C * M over Q(d, kin)."""
  B_mat = sp.Matrix(B_rows)
  C_mat = sp.Matrix(C_rows)
  free_syms = sorted(
      (B_mat.free_symbols | C_mat.free_symbols) - {d_sym}, key=lambda s: s.name
  )
  probe_sub = {d_sym: 2.37} if isinstance(d_sym, sp.Symbol) else {}
  for idx, sym in enumerate(free_syms):
    probe_sub[sym] = 1.13 + 0.37 * idx
  B_np = np.array([[float(x.subs(probe_sub)) for x in row] for row in B_mat.tolist()], dtype=float)
  eq_rows, _ = _independent_columns_numeric(B_np.T)
  Bsel = B_mat[eq_rows, :]
  Csel = C_mat[eq_rows, :]

  dm_B = DomainMatrix.from_Matrix(Bsel).to_field()
  dm_C = DomainMatrix.from_Matrix(Csel).to_field()
  dm_B, dm_C = dm_B.unify(dm_C)
  n_unk = len(top_unknowns)
  n_mas = len(all_masters)
  col_unk = {u: i for i, u in enumerate(top_unknowns)}
  reductions = {("J",) + top_master: {("J",) + top_master: sp.Integer(1)}}

  # Use exact RREF on [Bsel | -Csel] so underdetermined higher-dot Laporta systems
  # still extract every uniquely solved target integral cleanly without lu_solve failure.
  aug_mat = sp.Matrix.hstack(Bsel, -Csel)
  dm_aug = DomainMatrix.from_Matrix(aug_mat).to_field()
  rref_dm, pivots = dm_aug.rref()
  piv_row_by_col = {col: row for row, col in enumerate(pivots) if col < n_unk}

  for tgt in targets:
    t_nu = tgt[1:]
    if t_nu == top_master:
      continue
    if t_nu in col_unk:
      ti = col_unk[t_nu]
      if ti not in piv_row_by_col:
        raise NotImplementedError(f"Target {tgt} underdetermined by Laporta equations (increase max_extra_dots)")
      r_idx = piv_row_by_col[ti]
      # Check if target depends on any non-master unknown
      if any(rref_dm[r_idx, c_k].element != 0 for c_k in range(n_unk) if c_k != ti):
        raise NotImplementedError(f"Target {tgt} still coupled to unreduced integrals")
      expr_map = {}
      for j, m_key in enumerate(all_masters):
        coeff = rref_dm[r_idx, n_unk + j].element.as_expr()
        if coeff != 0:
          expr_map[m_key] = sp.factor(coeff)
      reductions[tgt] = expr_map
    elif ("J",) + t_nu in sub_reductions:
      reductions[tgt] = sub_reductions[("J",) + t_nu]
  return reductions

def _is_vacuum_sunset(loop_momenta, propagators):
  """Check if propagators form a genuine 2-loop 3-mass vacuum sunset topology."""
  if len(loop_momenta) != 2 or len(propagators) != 3:
    return False
  k1, k2 = loop_momenta
  loop_set = {k1, k2}
  q_list = [sp.expand(p[0]) for p in propagators]
  if any(q.free_symbols - loop_set for q in q_list):
    return False
  coeffs = []
  for q in q_list:
    c1 = q.coeff(k1, 1)
    c2 = q.coeff(k2, 1)
    if sp.expand(q - c1 * k1 - c2 * k2) != 0:
      return False
    coeffs.append((int(c1), int(c2)))
  abs_coeffs = sorted(tuple(sorted((abs(c1), abs(c2)))) for c1, c2 in coeffs)
  return abs_coeffs == [(0, 1), (0, 1), (1, 1)]


def reduce_mb_family(
    loop_momenta,
    propagators,
    d_sym,
    kin_subs=None,
    signature="euclidean",
    targets=None,
    max_extra_dots=1,
    symbolic=True,
    backend="auto",
):
  """Topology-agnostic Mellin-Barnes Laporta master reduction for arbitrary Feynman families."""
  from .feynman_to_mb import loop_by_loop_feynman_to_mb
  from .mb_shift_algebra import generate_mb_shift_equations

  t0 = time.perf_counter()
  loop_momenta = tuple(loop_momenta)
  kin_subs = kin_subs or {}
  propagators = [
      (q, sp.sympify(m2).subs(kin_subs) if kin_subs else m2, pw)
      for q, m2, pw in propagators
  ]
  E = len(propagators)

  if (
      _is_vacuum_sunset(loop_momenta, propagators)
      and not kin_subs
      and all(p[1] != 0 for p in propagators)
      and len({p[1] for p in propagators}) == 3
  ):
    m_vals = tuple(p[1] for p in propagators)
    if symbolic:
      red, n_eq, n_unk, t_gen, t_solve = build_and_solve_sunset_laporta(
          max_extra_dots=max_extra_dots, symbolic=True
      )
      m_sub = dict(zip(sp.symbols("m1_sq m2_sq m3_sq"), m_vals))
      m_sub[sp.Symbol("d")] = d_sym
      mapped_red = {
          tgt: {m: sp.factor(c.subs(m_sub)) for m, c in rmap.items()}
          for tgt, rmap in red.items()
      }
    else:
      red, n_eq, n_unk, t_gen, t_solve = build_and_solve_sunset_laporta(
          max_extra_dots=max_extra_dots, symbolic=False, d_val=d_sym, mass2_vals=m_vals
      )
      mapped_red = red
    return mapped_red, list(MASTERS), n_eq, n_unk, t_gen, t_solve

  nu_syms = tuple(
      p[2] if isinstance(p[2], sp.Symbol) else sp.Symbol(f"nu_{i+1}")
      for i, p in enumerate(propagators)
  )
  sym_props = [(q, m2, nu_syms[i]) for i, (q, m2, _) in enumerate(propagators)]
  mb_top = loop_by_loop_feynman_to_mb(
      loop_momenta, sym_props, d_sym, kin_subs=kin_subs, signature=signature
  )
  if mb_top["prefactor"] == 0:
    return {}, [], 0, 0, 0.0, 0.0

  if E == 1:
    m2_0 = propagators[0][1]
    master = ("J", 1)
    reds = {master: {master: sp.Integer(1)}}
    if targets is None:
      targets = [("J", 1 + k) for k in range(1, max_extra_dots + 1)]
    for tgt in targets:
      n_val = tgt[1]
      reds[tgt] = {master: _tadpole_ratio(n_val, m2_0, d_sym)} if n_val >= 1 else {}
    return reds, [master], 0, 1, 0.0, 0.0

  seeds = [
      tuple(comp)
      for extra in range(max_extra_dots + 1)
      for comp in _positive_compositions(E + extra, E)
  ]
  raw_eqs = []
  for seed in seeds:
    for eq_nu, b_expr in generate_mb_shift_equations(
        mb_top, nu_syms, seed, d_sym=d_sym, backend=backend
    ):
      raw_eqs.append((eq_nu, _match_boundary_to_tadpoles(b_expr, propagators, d_sym)))

  top_set, sub_integrals = set(), set()
  for eq_nu, b_map in raw_eqs:
    for nu_t in eq_nu:
      (top_set if all(x >= 1 for x in nu_t) else sub_integrals).add(nu_t)
    for bk in b_map:
      sub_integrals.add(bk[1:])

  sub_reductions, sub_masters, by_mask = {}, [], {}
  for s_nu in sub_integrals:
    mask = tuple(1 if x > 0 else 0 for x in s_nu)
    if sum(mask) > 0:
      by_mask.setdefault(mask, set()).add(s_nu)

  for mask, s_set in sorted(by_mask.items()):
    active_idx = [i for i, b in enumerate(mask) if b == 1]
    sub_props = [sym_props[i] for i in active_idx]
    sub_targets = [("J",) + tuple(s_nu[i] for i in active_idx) for s_nu in sorted(s_set)]
    max_ex = max(sum(t[1:]) - len(active_idx) for t in sub_targets)
    s_red, s_mast, _, _, _, _ = reduce_mb_family(
        loop_momenta,
        sub_props,
        d_sym,
        kin_subs=kin_subs,
        signature=signature,
        targets=sub_targets,
        max_extra_dots=max(0, max_ex),
        symbolic=symbolic,
        backend=backend,
    )
    for sm in s_mast:
      full_m = ["J"] + [0] * E
      for pos, ai in enumerate(active_idx):
        full_m[1 + ai] = sm[1 + pos]
      full_m_t = tuple(full_m)
      if full_m_t not in sub_masters:
        sub_masters.append(full_m_t)
    for s_nu in s_set:
      sub_t = ("J",) + tuple(s_nu[i] for i in active_idx)
      full_map = {}
      for sm, coeff in s_red.get(sub_t, {}).items():
        full_m = ["J"] + [0] * E
        for pos, ai in enumerate(active_idx):
          full_m[1 + ai] = sm[1 + pos]
        full_map[tuple(full_m)] = coeff
      sub_reductions[("J",) + s_nu] = full_map

  top_master = tuple([1] * E)
  top_unknowns = sorted(top_set - {top_master}, key=lambda t: (sum(t), t))
  if targets is None:
    targets = [("J",) + t for t in top_unknowns if sum(t) <= E + max_extra_dots]

  all_masters = [("J",) + top_master] + sub_masters
  t_gen = time.perf_counter() - t0
  t1 = time.perf_counter()
  if not top_unknowns:
    return {("J",) + top_master: {("J",) + top_master: sp.Integer(1)}}, all_masters, len(raw_eqs), len(all_masters), t_gen, 0.0

  col_unk = {u: i for i, u in enumerate(top_unknowns)}
  col_mas = {m: i for i, m in enumerate(all_masters)}
  B_rows, C_rows = [], []
  for eq_nu, b_map in raw_eqs:
    b_row = [sp.Integer(0)] * len(top_unknowns)
    c_row = [sp.Integer(0)] * len(all_masters)
    for nu_t, coeff in eq_nu.items():
      if nu_t == top_master:
        c_row[col_mas[("J",) + top_master]] += coeff
      elif all(x >= 1 for x in nu_t):
        b_row[col_unk[nu_t]] += coeff
      else:
        for sm, sc in sub_reductions.get(("J",) + nu_t, {}).items():
          c_row[col_mas[sm]] += coeff * sc
    for bk, bc in b_map.items():
      for sm, sc in sub_reductions.get(bk, {}).items():
        c_row[col_mas[sm]] += bc * sc
    if any(x != 0 for x in b_row) or any(x != 0 for x in c_row):
      B_rows.append(b_row)
      C_rows.append(c_row)

  reductions = _solve_sparse_laporta_system(
      B_rows, C_rows, top_unknowns, all_masters, targets, sub_reductions, top_master, d_sym
  )
  t_solve = time.perf_counter() - t1
  return reductions, all_masters, len(B_rows), len(top_unknowns) + len(all_masters), t_gen, t_solve
