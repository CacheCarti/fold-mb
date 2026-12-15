import sympy as sp
from .laporta import MASTERS, build_and_solve_sunset_laporta


def mb_differentiate_kinematic(
    gamma_num, gamma_den, kin_factors, vars_z, x_var, prefactor=sp.Integer(1)
):
  """Differentiate an MB integrand with respect to kinematic parameter x_var.

  Applies d/dx [pref(x) * prod_k base_k(x)^{l_k(z)}] to produce the exact
  numerator multiplier polynomial in vars_z (and updated prefactor/kin_factors)
  ready for reduction via fold_mb_nbc_reduce.
  """
  pref = sp.sympify(prefactor)
  num_mult = sp.Integer(0)

  if x_var in pref.free_symbols and pref != 0:
    num_mult += sp.cancel(sp.diff(pref, x_var) / pref)

  for base, exp_z in kin_factors:
    if x_var in base.free_symbols:
      num_mult += exp_z * sp.cancel(sp.diff(base, x_var) / base)

  return {
      "num_multiplier": sp.expand(num_mult),
      "gamma_num": list(gamma_num),
      "gamma_den": list(gamma_den),
      "kin_factors": list(kin_factors),
      "vars_z": tuple(vars_z),
      "prefactor": pref,
  }


def gauge_transform_connection(A_mat, T_mat, x_var, subs_derivs=None):
  """Apply gauge transformation I = T * J to dI/dx = A * I.

  Returns A' = T^{-1} (A * T - dT/dx) so that dJ/dx = A' * J.
  """
  Tp = sp.diff(T_mat, x_var)
  if subs_derivs:
    Tp = Tp.subs(subs_derivs)
  A_new = T_mat.inv() * (A_mat * T_mat - Tp)
  n, m = A_new.shape
  return sp.Matrix(n, m, lambda i, j: sp.simplify(A_new[i, j]))


def verify_connection_flatness(A_dict, vars_x):
  """Verify integrability (zero curvature) d_i A_j - d_j A_i + [A_j, A_i] == 0.

  Returns a dict {(x_i, x_j): max_abs_nonzero_flag_or_0_matrix}.
  """
  vars_x = list(vars_x)
  curvatures = {}
  for i in range(len(vars_x)):
    for j in range(i + 1, len(vars_x)):
      xi, xj = vars_x[i], vars_x[j]
      Ai, Aj = A_dict[xi], A_dict[xj]
      Fij = sp.diff(Aj, xi) - sp.diff(Ai, xj) + (Aj * Ai - Ai * Aj)
      Fij_simp = sp.Matrix(
          Fij.rows, Fij.cols, lambda r, c: sp.cancel(Fij[r, c])
      )
      curvatures[(xi, xj)] = Fij_simp
  return curvatures


def build_sunset_diff_eq(symbolic=True, d_val=None, mass2_vals=None):
  """Build exact 4x4 Gauss-Manin differential equation matrices for 3-mass sunset masters.

  Masters order: I = [J(1,1,1), J(1,1,0), J(1,0,1), J(0,1,1)]^T.
  Uses exact MB kinematic derivatives d/d(m_i^2) J(nu) = -nu_i J(nu + e_i)
  reduced onto the master basis via the pure MB-shift Laporta solver.

  Returns:
      (A_matrices_dict, masters, vars_mass2, d_sym)
      where dI / d(m_i^2) = A_matrices_dict[m_i^2] * I.
  """
  reductions, _, _, _, _ = build_and_solve_sunset_laporta(
      max_extra_dots=1, symbolic=symbolic, d_val=d_val, mass2_vals=mass2_vals
  )
  if symbolic:
    d_sym = sp.Symbol("d")
    mass2 = sp.symbols("m1_sq m2_sq m3_sq")
  else:
    d_sym = sp.Rational(5, 2) if d_val is None else d_val
    mass2 = (
        (sp.Rational(13, 10), sp.Rational(27, 10), sp.Rational(41, 10))
        if mass2_vals is None
        else tuple(mass2_vals)
    )

  targets = [("J", 2, 1, 1), ("J", 1, 2, 1), ("J", 1, 1, 2)]
  A_dict = {}

  for idx, m_var in enumerate(mass2):
    A = sp.zeros(4, 4)
    # Row 0: d/d(m_i^2) J(1,1,1) = -1 * J(1 + e_i)
    tgt = targets[idx]
    for col_j, master in enumerate(MASTERS):
      if master in reductions[tgt]:
        A[0, col_j] = -sp.cancel(reductions[tgt][master])

    # Rows 1..3: tadpole products J(1,1,0), J(1,0,1), J(0,1,1)
    # Each J_tad(n1,n2,n3) with n_k=1 has d/d(m_k^2) = (d/2 - 1)/m_k^2
    for row_r, m_tuple in enumerate(MASTERS[1:], start=1):
      if m_tuple[1 + idx] == 1:
        A[row_r, row_r] = sp.cancel((d_sym / 2 - 1) / m_var)

    A_dict[m_var] = A

  return A_dict, MASTERS, mass2, d_sym


def _is_order2_reducible_over_qx(c0, c1, x_var):
  """Check if y'' - c1*y' - c0*y = 0 factors over Q(x) via rational Riccati test."""
  p1 = sp.cancel(-c1)
  p0 = sp.cancel(-c0)
  if p0 == 0:
    return True
  # Check if Riccati ODE r' + r^2 + p1*r + p0 = 0 has a simple rational solution
  # Candidate poles are roots of denominators of p1, p0 plus 0
  den1 = sp.denom(p1)
  den0 = sp.denom(p0)
  den_lcm = sp.lcm(den1, den0)
  if den_lcm.is_number:
    return False
  try:
    facs = sp.factor_list(den_lcm, x_var)[1]
  except Exception:
    return False
  # Build candidate rational ansatz from linear denominator factors: sum a_i / f_i
  lin_poles = [f for f, _ in facs if sp.Poly(f, x_var).degree() == 1]
  if not lin_poles:
    return False
  from itertools import product
  cand_exps = []
  for f in lin_poles:
    root = sp.solve(f, x_var)[0]
    a_res = sp.limit((x_var - root) * p1, x_var, root)
    b_res = sp.limit(((x_var - root) ** 2) * p0, x_var, root)
    if a_res.is_Rational and b_res.is_Rational:
      # rho*(rho - 1) + a_res*rho + b_res = 0
      disc = (a_res - 1) ** 2 - 4 * b_res
      if disc >= 0:
        sq = sp.sqrt(disc)
        if sq.is_Rational:
          r1 = sp.Rational(-(a_res - 1) + sq, 2)
          r2 = sp.Rational(-(a_res - 1) - sq, 2)
          cand_exps.append(list({r1, r2, sp.Integer(0)}))
          continue
    cand_exps.append([sp.Integer(0)])
  for combo in product(*cand_exps):
    r_cand = sum(c / f for c, f in zip(combo, lin_poles))
    if sp.cancel(sp.diff(r_cand, x_var) + r_cand**2 + p1 * r_cand + p0) == 0:
      return True
  return False


def extract_sector_picard_fuchs(A_mat, x_var, eps=None):
  """Extract scalar Picard-Fuchs operator via cyclic-vector elimination at eps=0.

  Tests irreducibility over Q(x) for order-2 operators so reducible 2-master
  polylogarithmic systems (e.g. bubbles) are never misclassified as elliptic.
  """
  n = A_mat.rows
  A0 = A_mat.subs(eps, 0) if eps is not None else A_mat
  u = sp.zeros(1, n)
  u[0, 0] = sp.Integer(1)

  rows = [u]
  for k in range(1, n + 1):
    u_next = sp.diff(u, x_var) + u * A0
    u_next = sp.Matrix(1, n, lambda r, c: sp.cancel(u_next[r, c]))
    mat_prev = sp.Matrix.vstack(*rows)
    if k <= n:
      test_mat = sp.Matrix.vstack(mat_prev, u_next)
      if test_mat.rank() == mat_prev.rank():
        coeffs_vec = mat_prev.T.LUsolve(u_next.T)
        coeffs = [sp.cancel(coeffs_vec[j, 0]) for j in range(k)]
        order = k
        if order == 1:
          sector = "polylog"
        elif order == 2:
          is_tri = (n == 2 and (A0[0, 1] == 0 or A0[1, 0] == 0))
          if is_tri or _is_order2_reducible_over_qx(coeffs[0], coeffs[1], x_var):
            sector = "polylog"
          else:
            sector = "elliptic"
        elif order == 3:
          sector = "k3"
        else:
          sector = "calabi_yau"
        return {
            "order": order,
            "coeffs": coeffs,
            "sector": sector,
            "cyclic_matrix": mat_prev,
        }
    rows.append(u_next)
    u = u_next

  raise RuntimeError("Cyclic vector elimination exceeded system dimension")


def polylog_canonical_eps_form(A_mat, x_var, eps, eps_weights=None):
  """Transform a Fuchsian triangular/diagonalizable DE dI/dx = A(x, eps) I into canonical eps-form.

  Applies:
    1. Optional diagonal epsilon rescaling D_eps = diag(eps^{w_i}),
    2. Diagonal integrating-factor stripping D_0(x) = diag(exp(int A_0[i,i] dx)),
    3. Triangular Dyson/Magnus stripping T_tri(x) solving dT_tri/dx = A_0_rem * T_tri,
  producing A_can(x, eps) = eps * A_tilde(x) strictly proportional to eps.

  Returns:
      (A_can, T_total, A_tilde)
  """
  n = A_mat.rows
  T_total = sp.eye(n)
  A_cur = A_mat

  if eps_weights is not None:
    D_eps = sp.diag(*[eps ** w for w in eps_weights])
    A_cur = gauge_transform_connection(A_cur, D_eps, x_var)
    T_total = T_total * D_eps

  # Step 1: Strip diagonal eps^0 entries
  A0 = sp.Matrix(n, n, lambda i, j: sp.cancel(A_cur[i, j].subs(eps, 0)))
  diag_factors = []
  for i in range(n):
    if A0[i, i] != 0:
      integ = sp.integrate(A0[i, i], x_var)
      diag_factors.append(sp.simplify(sp.exp(integ)))
    else:
      diag_factors.append(sp.Integer(1))

  if any(f != 1 for f in diag_factors):
    D_0 = sp.diag(*diag_factors)
    A_cur = gauge_transform_connection(A_cur, D_0, x_var)
    T_total = T_total * D_0

  # Step 2: Strip strictly lower- or upper-triangular eps^0 entries iteratively
  A0 = sp.Matrix(n, n, lambda i, j: sp.cancel(A_cur[i, j].subs(eps, 0)))
  is_lower = all(A0[i, j] == 0 for i in range(n) for j in range(i, n))
  is_upper = all(A0[i, j] == 0 for i in range(n) for j in range(0, i + 1))

  if (is_lower or is_upper) and any(A0[i, j] != 0 for i in range(n) for j in range(n)):
    T_tri = sp.eye(n)
    if is_lower:
      for col in range(n):
        for row in range(col + 1, n):
          rhs = sum(A0[row, k] * T_tri[k, col] for k in range(col, row))
          if rhs != 0:
            T_tri[row, col] = sp.simplify(sp.integrate(rhs, x_var))
    else:
      for col in range(n - 1, -1, -1):
        for row in range(col - 1, -1, -1):
          rhs = sum(A0[row, k] * T_tri[k, col] for k in range(row + 1, col + 1))
          if rhs != 0:
            T_tri[row, col] = sp.simplify(sp.integrate(rhs, x_var))
    A_cur = gauge_transform_connection(A_cur, T_tri, x_var)
    T_total = T_total * T_tri

  A_tilde = sp.Matrix(n, n, lambda i, j: sp.cancel(A_cur[i, j] / eps))
  return A_cur, T_total, A_tilde


def blueprint_c_elliptic_eps_form(A_mat, x_var, eps):
  """Apply FOLD Blueprint C Wronskian stripping + quasi-period shift to a 2x2 elliptic block.

  Given a 2x2 system dI/dx = A(x, eps) I with irreducible 2nd-order Picard-Fuchs
  operator at eps=0, constructs the exact gauge transformation T_full(x, eps)
  in terms of holomorphic period w0(x), Abel Wronskian W(x), and quasi-period g(x)
  so that A_eps = eps * A_tilde is strictly proportional to eps.

  Returns:
      (A_eps, T_full, A_tilde, pf_data)
  """
  if A_mat.shape != (2, 2):
    raise ValueError("blueprint_c_elliptic_eps_form requires a 2x2 maximal-cut matrix")

  # 1. Transform A(x, eps) to exact companion basis via full-eps cyclic matrix
  u0 = sp.Matrix([[1, 0]])
  u1 = sp.diff(u0, x_var) + u0 * A_mat
  M_comp = sp.Matrix.vstack(u0, u1)
  T_to_comp = M_comp.inv()
  A_comp = gauge_transform_connection(A_mat, T_to_comp, x_var)

  # Extract eps=0 companion coefficients: y'' = c0*y + c1*y' => y'' + a1*y' + a0*y = 0
  A0_comp = A_comp.subs(eps, 0)
  a1_0 = -sp.cancel(A0_comp[1, 1])
  a0_0 = -sp.cancel(A0_comp[1, 0])

  # 2. Abel Wronskian W(x) = exp(-int a1_0 dx)
  W_x = sp.simplify(sp.exp(sp.integrate(-a1_0, x_var)))

  # 3. Blueprint C Wronskian gauge T1
  w0 = sp.Function("w0")(x_var)
  w0p = sp.diff(w0, x_var)
  w0pp = -a1_0 * w0p - a0_0 * w0
  T1 = sp.Matrix([[w0, 0], [w0p, eps * W_x / w0]])
  A1 = gauge_transform_connection(
      A_comp, T1, x_var, subs_derivs={sp.diff(w0, x_var, 2): w0pp}
  )

  # 4. Quasi-period shift T2 eliminating remaining eps^0 term in A1[1, 0]
  g = sp.Function("g")(x_var)
  gp = sp.cancel(A1[1, 0].subs(eps, 0))
  T2 = sp.Matrix([[1, 0], [g, 1]])
  A_eps = gauge_transform_connection(
      A1,
      T2,
      x_var,
      subs_derivs={sp.diff(w0, x_var, 2): w0pp, sp.diff(g, x_var): gp},
  )

  T_full = T_to_comp * T1 * T2
  A_tilde = sp.Matrix(2, 2, lambda i, j: sp.cancel(A_eps[i, j] / eps))
  pf_data = {
      "a1_0": a1_0,
      "a0_0": a0_0,
      "wronskian": W_x,
      "g_prime": gp,
      "w0_ode": w0pp,
  }
  return A_eps, T_full, A_tilde, pf_data

def _differentiate_mb_master_by_nbc(
    loop_momenta, sub_props, d_sym, kin_subs, signature, seed_sub, x_var
):
  """Express d/d(x_var) J(seed_sub) as shifted integrals + boundary via NBC projection."""
  import numpy as np
  from sympy.polys.matrices import DomainMatrix
  from .feynman_to_mb import loop_by_loop_feynman_to_mb
  from .laporta import _independent_columns_numeric
  from .mb_shift_algebra import (
      _eval_1d_strip_residue,
      _is_strip_valid,
      mb_operator_ratio,
  )
  from .nbc_pfd import fold_mb_nbc_reduce

  E_sub = len(sub_props)
  kin_has_x = any(x_var in sp.sympify(v).free_symbols for v in (kin_subs or {}).values())
  mass_indices = [i for i, (_, m2, _) in enumerate(sub_props) if m2 == x_var]
  if mass_indices and not kin_has_x and all(
      x_var not in (sp.sympify(m2).free_symbols - {x_var}) for _, m2, _ in sub_props
  ):
    shifts = {}
    for i in mass_indices:
      t = list(seed_sub)
      t[i] += 1
      shifts[tuple(t)] = sp.Integer(-seed_sub[i])
    return shifts, sp.Integer(0)

  nu_syms = tuple(sp.Symbol(f"_nu_de_{i+1}") for i in range(E_sub))
  sym_props = [(q, m2, nu_syms[i]) for i, (q, m2, _) in enumerate(sub_props)]
  mb_sym = loop_by_loop_feynman_to_mb(
      loop_momenta, sym_props, d_sym, kin_subs=kin_subs, signature=signature
  )
  vars_z = tuple(mb_sym["vars_z"])
  r = len(vars_z)
  mb_at_seed = {
      "gamma_num": [g.subs(dict(zip(nu_syms, seed_sub))) for g in mb_sym["gamma_num"]],
      "gamma_den": [g.subs(dict(zip(nu_syms, seed_sub))) for g in mb_sym["gamma_den"]],
      "kin_factors": [(b, e.subs(dict(zip(nu_syms, seed_sub)))) for b, e in mb_sym["kin_factors"]],
      "vars_z": vars_z,
      "prefactor": sp.sympify(mb_sym["prefactor"]).subs(dict(zip(nu_syms, seed_sub))),
  }
  deriv = mb_differentiate_kinematic(
      mb_at_seed["gamma_num"],
      mb_at_seed["gamma_den"],
      mb_at_seed["kin_factors"],
      vars_z,
      x_var,
      prefactor=mb_at_seed["prefactor"],
  )
  num_mult = sp.expand(deriv["num_multiplier"])
  if num_mult == 0:
    return {}, sp.Integer(0)
  if r == 0:
    return {tuple(seed_sub): num_mult}, sp.Integer(0)

  dnus = [tuple([0] * E_sub)] + [
      tuple(1 if k == i else 0 for k in range(E_sub)) for i in range(E_sub)
  ]
  dzs = [tuple([0] * r)] + [
      tuple(sgn if j == k else 0 for j in range(r)) for k in range(r) for sgn in (-1, 1)
  ]
  ops, op_bnds = [], []
  for dn in dnus:
    t_nu = tuple(seed_sub[i] + dn[i] for i in range(E_sub))
    for dz in dzs:
      if all(v == 0 for v in dz) or _is_strip_valid(mb_sym, nu_syms, t_nu, dz, d_sym):
        ops.append((dn, dz))
        op_bnds.append(sp.Integer(0))
      elif r == 1:
        ok_r, r_expr = _eval_1d_strip_residue(mb_sym, nu_syms, t_nu, dz, d_sym)
        if ok_r:
          ops.append((dn, dz))
          op_bnds.append(r_expr)

  ratios = [mb_operator_ratio(mb_sym, nu_syms, dn, dz, seed=seed_sub) for dn, dz in ops]
  global_denoms = []
  for _, _, _, uden, _ in ratios:
    for u in uden:
      if all(sp.expand(u - gd) != 0 and sp.expand(u + gd) != 0 for gd in global_denoms):
        global_denoms.append(u)

  rows_dict, all_basis, col_kin_scales = [], set(), []
  for kf, dp, ne, uden, im in ratios:
    col_kin_scales.append(kf)
    if uden:
      mapped, eff_dp = [], dp
      for u, m_u in zip(uden, im):
        found = next(idx for idx, gd in enumerate(global_denoms) if sp.expand(u - gd) == 0 or sp.expand(u + gd) == 0)
        if sp.expand(u + global_denoms[found]) == 0 and m_u % 2 == 1:
          eff_dp = -eff_dp
        mapped.append((found, global_denoms[found], m_u))
      mapped.sort(key=lambda t: t[0])
      nbc, _, _, _ = fold_mb_nbc_reduce(
          ne, [(f"D{t[0]}", t[1]) for t in mapped], vars_z, init_m=[t[2] for t in mapped]
      )
    else:
      eff_dp = dp
      nbc = {(): sp.expand(ne)}
    vec = {}
    for k, expr in nbc.items():
      nk = () if k in ((), ((), ())) else k
      for mon_exp, coeff in sp.Poly(sp.expand(expr), *vars_z).terms():
        bkey = (nk, mon_exp)
        vec[bkey] = vec.get(bkey, sp.Integer(0)) + sp.cancel(eff_dp * coeff)
        all_basis.add(bkey)
    rows_dict.append(vec)

  d_vec = {}
  for mon_exp, coeff in sp.Poly(num_mult, *vars_z).terms():
    bkey = ((), mon_exp)
    d_vec[bkey] = d_vec.get(bkey, sp.Integer(0)) + coeff
    all_basis.add(bkey)

  basis_list = sorted(all_basis, key=lambda x: (str(x[0]), x[1]))
  M_ops = sp.Matrix([[v.get(b, sp.Integer(0)) for v in rows_dict] for b in basis_list])
  rhs_d = sp.Matrix([[d_vec.get(b, sp.Integer(0))] for b in basis_list])

  free_s = sorted((M_ops.free_symbols | rhs_d.free_symbols) - {d_sym}, key=lambda s: s.name)
  psub = {d_sym: 2.37} if isinstance(d_sym, sp.Symbol) else {}
  for idx, sym in enumerate(free_s):
    psub[sym] = 1.13 + 0.37 * idx
  M_np = np.array([[float(x.subs(psub)) for x in row] for row in M_ops.tolist()], dtype=float)
  ind_cols, _ = _independent_columns_numeric(M_np)
  ind_rows, _ = _independent_columns_numeric(M_np[:, ind_cols].T)
  M_sq = DomainMatrix.from_Matrix(M_ops[ind_rows, ind_cols]).to_field()
  r_sq = DomainMatrix.from_Matrix(rhs_d[ind_rows, :]).to_field()
  M_sq, r_sq = M_sq.unify(r_sq)
  w_sol = M_sq.lu_solve(r_sq)

  shifts, b_total = {}, sp.Integer(0)
  for pos, c_idx in enumerate(ind_cols):
    w_val = w_sol[pos, 0].element.as_expr()
    if w_val == 0:
      continue
    coeff = sp.cancel(w_val / col_kin_scales[c_idx])
    dn, _ = ops[c_idx]
    t_nu = tuple(seed_sub[i] + dn[i] for i in range(E_sub))
    shifts[t_nu] = sp.cancel(shifts.get(t_nu, sp.Integer(0)) + coeff)
    if op_bnds[c_idx] != 0:
      b_total = sp.cancel(b_total + coeff * op_bnds[c_idx])
  return {k: sp.factor(v) for k, v in shifts.items() if v != 0}, sp.factor(b_total)


def build_diff_eq_system(
    loop_momenta,
    propagators,
    d_sym,
    kin_vars,
    kin_subs=None,
    signature="euclidean",
    max_extra_dots=1,
    symbolic=True,
    backend="auto",
):
  """Topology-agnostic Gauss-Manin differential equation builder dI/dx = A_x(X, d) I.

  Automatically discovers masters via ``reduce_mb_family``, differentiates each
  master w.r.t. every parameter in ``kin_vars`` via MB kinematic differentiation +
  NBC projection, and reduces all RHS integrals onto the master basis.

  Returns:
      ``(A_dict, masters, kin_vars, d_sym)``
  """
  from .laporta import _match_boundary_to_tadpoles, reduce_mb_family

  loop_momenta = tuple(loop_momenta)
  propagators = list(propagators)
  kin_vars = tuple(kin_vars)
  kin_subs = kin_subs or {}
  E = len(propagators)

  # Fast path if 2-loop 3-mass vacuum sunset with mass vars
  if (
      len(loop_momenta) == 2
      and E == 3
      and not kin_subs
      and len({p[1] for p in propagators}) == 3
      and tuple(p[1] for p in propagators) == kin_vars
  ):
    A_s, mas_s, m2_s, d_s = build_sunset_diff_eq(symbolic=symbolic)
    sub = dict(zip(m2_s, kin_vars))
    sub[d_s] = d_sym
    A_mapped = {
        kv: sp.Matrix(4, 4, lambda i, j: sp.factor(A_s[m_old][i, j].subs(sub)))
        for kv, m_old in zip(kin_vars, m2_s)
    }
    return A_mapped, mas_s, kin_vars, d_sym

  # Discover master list + initial reduction
  red_top, masters, _, _, _, _ = reduce_mb_family(
      loop_momenta,
      propagators,
      d_sym,
      kin_subs=kin_subs,
      signature=signature,
      max_extra_dots=max_extra_dots,
      symbolic=symbolic,
      backend=backend,
  )
  n_m = len(masters)
  col_m = {m: j for j, m in enumerate(masters)}
  A_dict = {xv: sp.zeros(n_m, n_m) for xv in kin_vars}

  # Collect additional RHS shifted targets needed across all (master, x_var)
  deriv_terms = {}
  extra_targets_by_mask = {}
  for row_i, m_key in enumerate(masters):
    nu_full = m_key[1:]
    active_idx = [i for i, v in enumerate(nu_full) if v > 0]
    sub_props = [propagators[i] for i in active_idx]
    seed_sub = tuple(nu_full[i] for i in active_idx)
    mask = tuple(1 if v > 0 else 0 for v in nu_full)
    for xv in kin_vars:
      shifts, b_expr = _differentiate_mb_master_by_nbc(
          loop_momenta, sub_props, d_sym, kin_subs, signature, seed_sub, xv
      )
      b_map = _match_boundary_to_tadpoles(b_expr, sub_props, d_sym)
      # Lift subsector shifts/boundaries back to full E-tuple keys
      full_shifts = {}
      for s_nu, coeff in shifts.items():
        full_k = ["J"] + [0] * E
        for pos, ai in enumerate(active_idx):
          full_k[1 + ai] = s_nu[pos]
        full_t = tuple(full_k)
        full_shifts[full_t] = sp.cancel(full_shifts.get(full_t, sp.Integer(0)) + coeff)
        if full_t not in red_top:
          sub_mask = tuple(1 if v > 0 else 0 for v in full_t[1:])
          extra_targets_by_mask.setdefault(sub_mask, set()).add(full_t)
      for bk, bc in b_map.items():
        full_k = ["J"] + [0] * E
        for pos, ai in enumerate(active_idx):
          full_k[1 + ai] = bk[1 + pos]
        full_t = tuple(full_k)
        full_shifts[full_t] = sp.cancel(full_shifts.get(full_t, sp.Integer(0)) + bc)
        if full_t not in red_top:
          sub_mask = tuple(1 if v > 0 else 0 for v in full_t[1:])
          extra_targets_by_mask.setdefault(sub_mask, set()).add(full_t)
      deriv_terms[(row_i, xv)] = full_shifts

  # Reduce any extra RHS targets per subsector mask
  extra_reds = dict(red_top)
  for sub_mask, tgt_set in extra_targets_by_mask.items():
    act = [i for i, b in enumerate(sub_mask) if b == 1]
    if not act:
      continue
    s_props = [propagators[i] for i in act]
    s_tgts = [("J",) + tuple(t[1 + ai] for ai in act) for t in sorted(tgt_set)]
    max_ex = max(sum(t[1:]) - len(act) for t in s_tgts)
    s_red, _, _, _, _, _ = reduce_mb_family(
        loop_momenta,
        s_props,
        d_sym,
        kin_subs=kin_subs,
        signature=signature,
        targets=s_tgts,
        max_extra_dots=max(0, max_ex),
        symbolic=symbolic,
        backend=backend,
    )
    for t_full, t_sub in zip(sorted(tgt_set), s_tgts):
      rmap = s_red.get(t_sub, {})
      lifted = {}
      for sm, coeff in rmap.items():
        fk = ["J"] + [0] * E
        for pos, ai in enumerate(act):
          fk[1 + ai] = sm[1 + pos]
        lifted[tuple(fk)] = coeff
      extra_reds[t_full] = lifted

  for (row_i, xv), full_shifts in deriv_terms.items():
    for tgt_k, coeff in full_shifts.items():
      rmap = extra_reds.get(tgt_k, {tgt_k: sp.Integer(1)} if tgt_k in col_m else {})
      for m_key, mc in rmap.items():
        if m_key in col_m:
          j = col_m[m_key]
          A_dict[xv][row_i, j] = sp.factor(A_dict[xv][row_i, j] + coeff * mc)

  return A_dict, masters, kin_vars, d_sym


