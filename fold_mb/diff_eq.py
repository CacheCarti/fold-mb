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


def extract_sector_picard_fuchs(A_mat, x_var, eps=None):
  """Extract scalar Picard-Fuchs operator via cyclic-vector elimination at eps=0.

  Returns dict with keys:
      'order': minimal order m <= n of the scalar ODE for I_0
      'coeffs': [c_0, ..., c_{m-1}] for y^{(m)} - sum c_k y^{(k)} = 0
      'sector': 'polylog' | 'elliptic' | 'k3' | 'calabi_yau'
      'cyclic_matrix': M_m transforming I -> [y, y', ..., y^{(m-1)}]^T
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
        # Express u_next as linear combination of rows[0..k-1]
        # Solve mat_prev.T * c = u_next.T
        coeffs_vec = mat_prev.T.LUsolve(u_next.T)
        coeffs = [sp.cancel(coeffs_vec[j, 0]) for j in range(k)]
        order = k
        sector_map = {1: "polylog", 2: "elliptic", 3: "k3"}
        return {
            "order": order,
            "coeffs": coeffs,
            "sector": sector_map.get(order, "calabi_yau"),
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

