import sympy as sp
from .nbc_pfd import fold_mb_nbc_reduce


def _pochhammer_ratio(arg, delta_k):
  """Compute Gamma(arg + delta_k) / Gamma(arg) as (num_factors, den_factors)."""
  k = int(delta_k)
  if k == 0:
    return [], []
  if k > 0:
    return [arg + j for j in range(k)], []
  return [], [arg - j for j in range(1, -k + 1)]


def mb_parameter_shift_factor(gamma_num, gamma_den, param_subs):
  """Lemma 2.1 parameter-shift rational multiplier for Gamma factors.

  Computes the ratio Phi(c + delta_c) / Phi(c) when parameters shift by integers,
  returning (num_factors, den_factors) as lists of linear forms in vars_z.
  """
  num_factors = []
  den_factors = []
  for h in gamma_num:
    h_shifted = sp.expand(h.subs(param_subs))
    diff = sp.simplify(h_shifted - h)
    if not diff.is_Integer:
      raise ValueError(f"Non-integer parameter shift {diff} in {h}")
    nf, df = _pochhammer_ratio(h, int(diff))
    num_factors.extend(nf)
    den_factors.extend(df)

  for hd in gamma_den:
    hd_shifted = sp.expand(hd.subs(param_subs))
    diff = sp.simplify(hd_shifted - hd)
    if not diff.is_Integer:
      raise ValueError(f"Non-integer parameter shift {diff} in denominator {hd}")
    nf, df = _pochhammer_ratio(hd, int(diff))
    num_factors.extend(df)
    den_factors.extend(nf)

  return num_factors, den_factors


def mb_contour_shift_factor(gamma_num, gamma_den, kin_factors, vars_z, z_shifts):
  """Lemma 2.1 contour-translation multiplier E^delta Phi(z) / Phi(z).

  Expands Gamma(n_a . (z + delta) + c_a) / Gamma(n_a . z + c_a) and kinematic
  monomials prod_j X_j^{l_j(z + delta) - l_j(z)} into exact finite Pochhammer
  numerator/denominator linear factors plus a scalar kinematic monomial prefactor.
  """
  shift_subs = {v: v + s for v, s in zip(vars_z, z_shifts)}
  num_factors = []
  den_factors = []

  for h in gamma_num:
    h_shifted = sp.expand(h.subs(shift_subs))
    diff = sp.simplify(h_shifted - h)
    if not diff.is_Integer:
      raise ValueError(f"Non-integer contour shift {diff} in {h}")
    nf, df = _pochhammer_ratio(h, int(diff))
    num_factors.extend(nf)
    den_factors.extend(df)

  for hd in gamma_den:
    hd_shifted = sp.expand(hd.subs(shift_subs))
    diff = sp.simplify(hd_shifted - hd)
    if not diff.is_Integer:
      raise ValueError(f"Non-integer contour shift {diff} in denominator {hd}")
    nf, df = _pochhammer_ratio(hd, int(diff))
    num_factors.extend(df)
    den_factors.extend(nf)

  kin_prefactor = sp.Integer(1)
  for base, exp_z in kin_factors:
    exp_diff = sp.simplify(exp_z.subs(shift_subs) - exp_z)
    kin_prefactor *= base ** exp_diff

  return kin_prefactor, num_factors, den_factors


def _sunset_nbc_shift_templates():
  """Compute and cache canonical NBC-reduced polynomial templates for sunset shifts."""
  if hasattr(_sunset_nbc_shift_templates, "_cached"):
    return _sunset_nbc_shift_templates._cached

  z1, z2 = sp.symbols("_z1_mb _z2_mb")
  d, nu1, nu2, nu3 = sp.symbols("_d_mb _nu1_mb _nu2_mb _nu3_mb")
  nu = nu1 + nu2 + nu3

  H1 = -z1
  H2 = -z2
  H3 = d / 2 - nu1 - z1
  H4 = d / 2 - nu2 - z2
  H5 = nu - d + z1 + z2
  H6 = nu1 + nu2 - d / 2 + z1 + z2

  H3m = H3 - 1
  H4m = H4 - 1
  H7m = H6 - 1

  # Lemma 2.1 shift numerators combining contour translations and parameter shifts
  N7 = (H1 - (nu1 - 1)) * H3 - (H2 - (nu2 - 1)) * H4
  N3 = (H5 - (nu3 - 1)) * H6 - (H2 - (nu2 - 1)) * H4
  N4 = (H5 - (nu3 - 1)) * H6 - (H1 - (nu1 - 1)) * H3

  r7 = fold_mb_nbc_reduce(N7, [("H7m", H7m)], (z1, z2))[0][((), ())]
  r3 = fold_mb_nbc_reduce(N3, [("H3m", H3m)], (z1, z2))[0][((), ())]
  r4 = fold_mb_nbc_reduce(N4, [("H4m", H4m)], (z1, z2))[0][((), ())]

  _sunset_nbc_shift_templates._cached = ((z1, z2, d, nu1, nu2, nu3), (r7, r3, r4))
  return _sunset_nbc_shift_templates._cached


def _poly_to_sunset_shifts(poly_expr, syms, nu_tuple, d_val, mass2):
  """Map a degree-<=1 polynomial P(z1, z2) to shifted sunset integrals J(nu')."""
  z1, z2, d_s, nu1_s, nu2_s, nu3_s = syms
  n1, n2, n3 = nu_tuple
  a1, a2, a3 = mass2
  sub_expr = sp.expand(
      poly_expr.subs({nu1_s: n1, nu2_s: n2, nu3_s: n3, d_s: d_val})
  )
  p = sp.Poly(sub_expr, z1, z2)
  c_z1 = p.coeff_monomial(z1)
  c_z2 = p.coeff_monomial(z2)
  c_0 = sp.expand(p.as_expr().subs({z1: 0, z2: 0}))

  out = {}
  if c_0 != 0:
    out[nu_tuple] = c_0
  if c_z1 != 0:
    out[(n1 + 1, n2, n3)] = -c_z1 * n1 * a1
  if c_z2 != 0:
    out[(n1, n2 + 1, n3)] = -c_z2 * n2 * a2
  return out


def generate_sunset_mb_shift_equations(nu_tuple, d_val, mass2):
  """Generate the 4 exact Mellin-Barnes shift equations for the 3-mass sunset at seed nu_tuple.

  All equations are derived purely from Lemma 2.1 parameter/contour shift multipliers
  reduced onto the NBC basis via fold_mb_nbc_reduce.
  """
  syms, (r7, r3, r4) = _sunset_nbc_shift_templates()
  n1, n2, n3 = nu_tuple
  a1, a2, a3 = mass2
  nu_val = n1 + n2 + n3

  eqs = []

  # Equation 0: Euler homogeneity from H1 + H2 - H5 = d - nu
  eqs.append({
      (n1, n2, n3): d_val - nu_val,
      (n1 + 1, n2, n3): n1 * a1,
      (n1, n2 + 1, n3): n2 * a2,
      (n1, n2, n3 + 1): n3 * a3,
  })

  # Equation 1: H7m NBC-reduced contour translation (E1^- - E2^-) on nu + e3
  eq1 = _poly_to_sunset_shifts(-r7, syms, nu_tuple, d_val, mass2)
  eq1[(n1, n2, n3 + 1)] = eq1.get((n1, n2, n3 + 1), 0) + n3 * (a1 - a2)
  eq1[(n1 - 1, n2, n3 + 1)] = eq1.get((n1 - 1, n2, n3 + 1), 0) - n3
  eq1[(n1, n2 - 1, n3 + 1)] = eq1.get((n1, n2 - 1, n3 + 1), 0) + n3
  eqs.append(eq1)

  # Equation 2: H3m NBC-reduced shift identity on (H5, H6, H2, H4)
  eq2 = _poly_to_sunset_shifts(-r3, syms, nu_tuple, d_val, mass2)
  eq2[(n1 + 1, n2, n3)] = eq2.get((n1 + 1, n2, n3), 0) + n1 * (a3 - a2)
  eq2[(n1 + 1, n2, n3 - 1)] = eq2.get((n1 + 1, n2, n3 - 1), 0) - n1
  eq2[(n1 + 1, n2 - 1, n3)] = eq2.get((n1 + 1, n2 - 1, n3), 0) + n1
  eqs.append(eq2)

  # Equation 3: H4m NBC-reduced shift identity on (H5, H6, H1, H3)
  eq3 = _poly_to_sunset_shifts(-r4, syms, nu_tuple, d_val, mass2)
  eq3[(n1, n2 + 1, n3)] = eq3.get((n1, n2 + 1, n3), 0) + n2 * (a3 - a1)
  eq3[(n1, n2 + 1, n3 - 1)] = eq3.get((n1, n2 + 1, n3 - 1), 0) - n2
  eq3[(n1 - 1, n2 + 1, n3)] = eq3.get((n1 - 1, n2 + 1, n3), 0) + n2
  eqs.append(eq3)

  return [
      {k: sp.expand(v) for k, v in eq.items() if sp.expand(v) != 0}
      for eq in eqs
  ]


def _prefactor_gamma_ratio(prefactor, shift_subs, base_subs=None):
  """Compute Gamma ratio pref(c + delta)/pref(c) as (num_poch_factors, den_poch_factors)."""
  pn, pd = [], []
  num_p, den_p = sp.fraction(sp.sympify(prefactor))
  base_subs = base_subs or {}
  for term, sign in ((num_p, 1), (den_p, -1)):
    for fac in sp.Mul.make_args(term):
      if fac.func == sp.gamma:
        arg = fac.args[0]
        diff = sp.simplify(arg.subs(shift_subs) - arg)
        if not diff.is_Integer:
          raise ValueError(f"Non-integer prefactor Gamma shift {diff} in {arg}")
        a, b = _pochhammer_ratio(arg.subs(base_subs), int(diff))
        if sign == 1:
          pn.extend(a)
          pd.extend(b)
        else:
          pn.extend(b)
          pd.extend(a)
      elif fac.is_Pow and fac.base.func == sp.gamma and fac.exp.is_Integer:
        arg = fac.base.args[0]
        pw = int(fac.exp)
        diff = sp.simplify(arg.subs(shift_subs) - arg)
        a, b = _pochhammer_ratio(arg.subs(base_subs), int(diff))
        for _ in range(abs(pw)):
          if sign * pw > 0:
            pn.extend(a)
            pd.extend(b)
          else:
            pn.extend(b)
            pd.extend(a)
  return pn, pd


def mb_operator_ratio(mb_rep, nu_syms, dnu, dz, seed=None):
  """Compute exact integrand ratio O[Phi(z; nu)] / Phi(z; nu) for shift (dnu, dz).

  Separates kinematic monomial factor ``kin_pref``, z-independent denominator
  prefactor ``scalar_den_pref``, polynomial numerator ``poly_num`` in ``vars_z``,
  and grouped unique linear denominators ``(unique_denoms, init_m)``.
  """
  vars_z = tuple(mb_rep["vars_z"])
  nu_syms = tuple(nu_syms)
  sub = {v: v + dv for v, dv in zip(nu_syms, dnu)}
  base_subs = dict(zip(nu_syms, seed)) if seed is not None else {}

  pn, pd = _prefactor_gamma_ratio(mb_rep.get("prefactor", 1), sub, base_subs=base_subs)

  nf_p, df_p = [], []
  for h in mb_rep["gamma_num"]:
    diff = sp.simplify(h.subs(sub) - h)
    if not diff.is_Integer:
      raise ValueError(f"Non-integer parameter shift {diff} in {h}")
    a, b = _pochhammer_ratio(h.subs(base_subs), int(diff))
    nf_p.extend(a)
    df_p.extend(b)
  for hd in mb_rep["gamma_den"]:
    diff = sp.simplify(hd.subs(sub) - hd)
    if not diff.is_Integer:
      raise ValueError(f"Non-integer parameter shift {diff} in {hd}")
    a, b = _pochhammer_ratio(hd.subs(base_subs), int(diff))
    nf_p.extend(b)
    df_p.extend(a)

  kin_r = sp.Integer(1)
  for b, e in mb_rep["kin_factors"]:
    kin_r *= b ** sp.expand(e.subs(sub) - e)

  target_subs = (
      {v: seed[i] + dnu[i] for i, v in enumerate(nu_syms)}
      if seed is not None
      else sub
  )
  gn_s = [g.subs(target_subs) for g in mb_rep["gamma_num"]]
  gd_s = [g.subs(target_subs) for g in mb_rep["gamma_den"]]
  kf_s = [(b, e.subs(target_subs)) for b, e in mb_rep["kin_factors"]]
  kc, nf_c, df_c = mb_contour_shift_factor(gn_s, gd_s, kf_s, vars_z, dz)

  kin_pref = sp.cancel(kin_r * kc)
  scalar_den_pref = sp.cancel(sp.Integer(1) / (sp.Mul(*pd) if pd else sp.Integer(1)))
  poly_num = sp.expand(
      (sp.Mul(*nf_p) if nf_p else sp.Integer(1))
      * (sp.Mul(*nf_c) if nf_c else sp.Integer(1))
      * (sp.Mul(*pn) if pn else sp.Integer(1))
  )

  raw_denoms = [sp.expand(x) for x in (df_p + df_c)]
  unique_denoms = []
  init_m = []
  for expr in raw_denoms:
    if not any(v in expr.free_symbols for v in vars_z):
      scalar_den_pref = sp.cancel(scalar_den_pref / expr)
      continue
    matched = False
    for idx, u in enumerate(unique_denoms):
      if sp.expand(expr - u) == 0:
        init_m[idx] += 1
        matched = True
        break
      if sp.expand(expr + u) == 0:
        init_m[idx] += 1
        scalar_den_pref = -scalar_den_pref
        matched = True
        break
    if not matched:
      unique_denoms.append(expr)
      init_m.append(1)

  return kin_pref, scalar_den_pref, poly_num, unique_denoms, init_m

def _is_strip_valid(mb_rep, nu_syms, target_nu, dz, d_sym, base_eta=None):
  """Check if contour translation dz stays inside a valid convergence strip on a common contour."""
  if all(v == 0 for v in dz):
    return True
  from .minkowski import find_valid_mb_contour

  vars_z = tuple(mb_rep["vars_z"])
  nu_subs = dict(zip(nu_syms, target_nu))
  g_nu = [g.subs(nu_subs) for g in mb_rep["gamma_num"]]
  shift_map = {z: z + s for z, s in zip(vars_z, dz)}
  g_both = g_nu + [g.subs(shift_map) for g in g_nu]
  free_extra = set().union(*(g.free_symbols for g in g_both)) - set(vars_z) - ({d_sym} if d_sym is not None else set())
  sub = {s: sp.Rational(1, 3) for s in free_extra}

  # Use caller's exact dimension if provided/numeric, or a single standard probe
  if d_sym is not None and (isinstance(d_sym, (sp.Rational, sp.Integer)) or getattr(d_sym, "is_number", False)):
    sub[d_sym] = d_sym
  elif d_sym is not None:
    sub[d_sym] = sp.Rational(5, 2)

  if base_eta is not None:
    eta_eval = dict(zip(vars_z, base_eta))
    eta_shift = {z: base_eta[i] + dz[i] for i, z in enumerate(vars_z)}
    for g in g_nu:
      v0 = float(sp.re(g.subs(sub).subs(eta_eval)))
      v1 = float(sp.re(g.subs(sub).subs(eta_shift)))
      if v0 <= 1e-4 or v1 <= 1e-4:
        return False
    return True

  try:
    find_valid_mb_contour(g_both, vars_z, sub)
    return True
  except Exception:
    return False


def _eval_1d_strip_residue(mb_rep, nu_syms, target_nu, dz, d_sym, base_eta=None):
  """Analytically evaluate exact Cauchy residue when 1D shift dz crosses simple integer poles."""
  vars_z = tuple(mb_rep["vars_z"])
  if len(vars_z) != 1 or abs(dz[0]) != 1:
    return False, sp.Integer(0)
  z1 = vars_z[0]
  nu_subs = dict(zip(nu_syms, target_nu))
  g_num = [sp.expand(g.subs(nu_subs)) for g in mb_rep["gamma_num"]]
  g_den = [sp.expand(g.subs(nu_subs)) for g in mb_rep["gamma_den"]]
  kin_f = [(b, sp.expand(e.subs(nu_subs))) for b, e in mb_rep["kin_factors"]]
  pref = sp.sympify(mb_rep.get("prefactor", 1)).subs(nu_subs)
  if pref == 0 or pref in (sp.zoo, sp.nan):
    return False, sp.Integer(0)

  dv = d_sym if (d_sym is not None and getattr(d_sym, "is_number", False)) else sp.Rational(5, 2)
  sub_d = {d_sym: dv} if (d_sym is not None and not getattr(d_sym, "is_number", False)) else {}
  left_max, right_min = -1e9, 1e9
  g_d = [x.subs(sub_d) for x in g_num]
  for g in g_d:
    c = float(g.coeff(z1))
    if c == 0:
      continue
    p0 = float(-g.subs(z1, 0) / c)
    if c > 0:
      left_max = max(left_max, p0)
    elif c < 0:
      right_min = min(right_min, p0)
  if left_max >= right_min:
    return False, sp.Integer(0)

  if base_eta is not None:
    eta0 = float(base_eta[0])
  elif dz[0] < 0:
    eta0 = right_min - 0.05 if (right_min - left_max) > 0.1 else 0.5 * (left_max + right_min)
  else:
    eta0 = left_max + 0.05 if (right_min - left_max) > 0.1 else 0.5 * (left_max + right_min)
  eta1 = eta0 + dz[0]
  lo, hi = min(eta0, eta1), max(eta0, eta1)

  crossed = []
  for idx, g in enumerate(g_num):
    gd = g.subs(sub_d)
    c = float(gd.coeff(z1))
    if c == 0:
      continue
    p0 = float(-gd.subs(z1, 0) / c)
    for k in range(4):
      zp_num = p0 - k / c
      if lo < zp_num < hi:
        zp_sym = sp.cancel((-g_num[idx].subs(z1, 0) - k) / g_num[idx].coeff(z1))
        crossed.append((idx, k, zp_sym, 1 if c > 0 else -1))

  if not crossed:
    return True, sp.Integer(0)

  z_vals = [c[2] for c in crossed]
  if len(set(sp.cancel(z) for z in z_vals)) != len(z_vals):
    return False, sp.Integer(0)

  res_total = sp.Integer(0)
  orient_sign = -1 if dz[0] < 0 else 1
  for idx, k, zp, side in crossed:
    c_slope = g_num[idx].coeff(z1)
    pole_res = ((-1) ** k) / (sp.factorial(k) * abs(c_slope))
    gamma_prod = pref * pole_res
    for j, g in enumerate(g_num):
      if j != idx:
        gamma_prod *= sp.gamma(sp.simplify(g.subs(z1, zp)))
    for gd in g_den:
      gamma_prod /= sp.gamma(sp.simplify(gd.subs(z1, zp)))
    for b, e in kin_f:
      gamma_prod *= b ** sp.simplify(e.subs(z1, zp))
    res_total += orient_sign * side * gamma_prod
  return True, sp.simplify(res_total)


def generate_mb_shift_equations(
    mb_rep,
    nu_syms,
    seed,
    d_sym=None,
    extra_dnu=None,
    include_boundary_1d=True,
    backend="auto",
):
  """Generate exact polynomial MB-shift equations at ``seed`` for an arbitrary MB family.

  Constructs shift operators ``(dnu, dz)``, reduces all rational multipliers onto
  the canonical NBC basis via ``fold_mb_nbc_reduce``, and computes the exact
  operator nullspace via ``DomainMatrix``.

  Returns:
      List of ``(eq_nu_dict, boundary_expr)`` tuples where
      ``sum_{nu'} eq_nu_dict[nu'] * J(nu') + boundary_expr == 0``.
  """
  from sympy.polys.matrices import DomainMatrix

  vars_z = tuple(mb_rep["vars_z"])
  r = len(vars_z)
  E = len(nu_syms)
  seed = tuple(int(x) for x in seed)

  dnus = [tuple([0] * E)]
  for i in range(E):
    e_p = [0] * E
    e_p[i] = 1
    dnus.append(tuple(e_p))
    if seed[i] >= 2:
      e_m = [0] * E
      e_m[i] = -1
      dnus.append(tuple(e_m))
    else:
      test_sub = {nu_syms[i]: nu_syms[i] - 1}
      try:
        pn, pd = _prefactor_gamma_ratio(
            mb_rep.get("prefactor", 1), test_sub, base_subs=dict(zip(nu_syms, seed))
        )
        if not any(sp.expand(x) == 0 for x in pn + pd):
          e_m = [0] * E
          e_m[i] = -1
          dnus.append(tuple(e_m))
      except Exception:
        pass

  for i in range(E):
    for j in range(E):
      if i == j:
        continue
      em_j = tuple(-1 if k == j else 0 for k in range(E))
      if seed[j] >= 2 or em_j in dnus:
        cand = tuple(1 if k == i else (-1 if k == j else 0) for k in range(E))
        if cand not in dnus:
          dnus.append(cand)
  if extra_dnu:
    for c in extra_dnu:
      if tuple(c) not in dnus:
        dnus.append(tuple(c))

  dzs = [tuple([0] * r)]
  for k in range(r):
    for sgn in (-1, 1):
      dz = [0] * r
      dz[k] = sgn
      dzs.append(tuple(dz))

  # Determine common contour eta for the seed at target dimension
  from .minkowski import find_valid_mb_contour
  seed_subs = dict(zip(nu_syms, seed))
  g_seed = [g.subs(seed_subs) for g in mb_rep["gamma_num"]]
  free_extra = set().union(*(g.free_symbols for g in g_seed)) - set(vars_z) - ({d_sym} if d_sym is not None else set())
  sub_seed = {s: sp.Rational(1, 3) for s in free_extra}
  if d_sym is not None and (isinstance(d_sym, (sp.Rational, sp.Integer)) or getattr(d_sym, "is_number", False)):
    sub_seed[d_sym] = d_sym
  elif d_sym is not None:
    sub_seed[d_sym] = sp.Rational(5, 2)
  try:
    base_eta = find_valid_mb_contour(g_seed, vars_z, sub_seed)
  except Exception:
    base_eta = None

  ops = []
  op_boundaries = []
  for dn in dnus:
    target_nu = tuple(seed[i] + dn[i] for i in range(E))
    for dz in dzs:
      if all(v == 0 for v in dz):
        ops.append((dn, dz))
        op_boundaries.append(sp.Integer(0))
      elif _is_strip_valid(mb_rep, nu_syms, target_nu, dz, d_sym, base_eta=base_eta):
        ops.append((dn, dz))
        op_boundaries.append(sp.Integer(0))
      elif include_boundary_1d and r == 1:
        ok_res, res_expr = _eval_1d_strip_residue(mb_rep, nu_syms, target_nu, dz, d_sym, base_eta=base_eta)
        if ok_res and res_expr != 0:
          ops.append((dn, dz))
          op_boundaries.append(res_expr)

  if len(ops) < 2:
    return []

  ratios = [mb_operator_ratio(mb_rep, nu_syms, dn, dz, seed=seed) for dn, dz in ops]
  global_denoms = []
  for _, _, _, uden, _ in ratios:
    for u in uden:
      if all(sp.expand(u - gd) != 0 and sp.expand(u + gd) != 0 for gd in global_denoms):
        global_denoms.append(u)

  rows_dict = []
  all_basis = set()
  col_kin_scales = []
  for kf, dp, ne, uden, im in ratios:
    col_kin_scales.append(kf)
    if uden:
      mapped = []
      eff_dp = dp
      for u, m_u in zip(uden, im):
        found_idx = None
        for idx, gd in enumerate(global_denoms):
          if sp.expand(u - gd) == 0:
            found_idx = idx
            break
          if sp.expand(u + gd) == 0:
            found_idx = idx
            if m_u % 2 == 1:
              eff_dp = -eff_dp
            break
        mapped.append((found_idx, global_denoms[found_idx], m_u))
      mapped.sort(key=lambda t: t[0])
      df_ord = [(f"D{t[0]}", t[1]) for t in mapped]
      init_m_ord = [t[2] for t in mapped]
      nbc, _, _, _ = fold_mb_nbc_reduce(ne, df_ord, vars_z, init_m=init_m_ord, backend=backend)
    else:
      eff_dp = dp
      nbc = {(): sp.expand(ne)}

    vec = {}
    for k, expr in nbc.items():
      nk = () if k in ((), ((), ())) else k
      poly = sp.Poly(sp.expand(expr), *vars_z)
      for mon_exp, coeff in poly.terms():
        bkey = (nk, mon_exp)
        vec[bkey] = vec.get(bkey, sp.Integer(0)) + sp.cancel(eff_dp * coeff)
        all_basis.add(bkey)
    rows_dict.append(vec)

  basis_list = sorted(all_basis, key=lambda x: (str(x[0]), x[1]))
  mat = sp.Matrix([[v.get(b, sp.Integer(0)) for v in rows_dict] for b in basis_list])
  null_mat = DomainMatrix.from_Matrix(mat).to_field().nullspace().to_Matrix()

  equations = []
  for r_idx in range(null_mat.rows):
    eq_nu = {}
    b_term = sp.Integer(0)
    for c_idx, (dn, _) in enumerate(ops):
      w = null_mat[r_idx, c_idx]
      if w == 0:
        continue
      coeff = sp.cancel(w / col_kin_scales[c_idx])
      target_nu = tuple(seed[i] + dn[i] for i in range(E))
      eq_nu[target_nu] = sp.cancel(eq_nu.get(target_nu, sp.Integer(0)) + coeff)
      if op_boundaries[c_idx] != 0:
        b_term = sp.cancel(b_term + coeff * op_boundaries[c_idx])
    eq_nu = {k: sp.factor(v) for k, v in eq_nu.items() if sp.cancel(v) != 0}
    if eq_nu:
      equations.append((eq_nu, sp.factor(b_term)))
  return equations


