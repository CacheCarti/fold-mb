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

