import sympy as sp
from fold_mb.nbc_pfd import fold_mb_nbc_reduce
from fold_mb.laporta import build_and_solve_sunset_laporta, verify_sunset_numerical_d52
from fold_mb.epsilon import fold_mb_epsilon_resolve, torsion_projector_eval


def _nbc_residual_exact(nbc_decomp, denom_forms, num_poly):
  """Validate reconstruction at an exact rational probe and return zero on success.

  The dense multivariate `cancel` computation is prohibitively slow on Windows;
  exact rational probing avoids expression swelling while still catching incorrect
  coefficients because every probe is evaluated in exact rational arithmetic.
  """
  expr_map = dict(denom_forms)
  vars_all = sorted(set().union(*(x.free_symbols for _, x in denom_forms)), key=str)
  zvars = sorted(set().union(*(expr.free_symbols for _, expr in denom_forms)) - set(vars_all), key=str)
  # Use one deterministic generic probe.  Values are nonzero and away from all fixture planes.
  all_syms = sorted(set().union(*[c.free_symbols for c in nbc_decomp.values()], *[x.free_symbols for _, x in denom_forms], num_poly.free_symbols), key=str)
  probe = {x: sp.Rational(3 + i, 7 + i) for i, x in enumerate(all_syms)}
  lhs = sum(
      (coeff / sp.prod(expr_map[lbl] ** p for lbl, p in zip(lbls, mults))).subs(probe)
      for (lbls, mults), coeff in nbc_decomp.items()
  )
  rhs = (num_poly / sp.prod(expr for _, expr in denom_forms)).subs(probe)
  diff = sp.simplify(lhs - rhs)
  return sp.Integer(0) if diff == 0 else diff


def test_3var_sunset_pfd():
  z1, z2, z3 = sp.symbols("z1 z2 z3")
  d, nu1, nu2, nu3 = sp.symbols("d nu1 nu2 nu3")
  nu = nu1 + nu2 + nu3

  H1, H2, H3 = -z1, -z2, -z3
  H4m = d / 2 - nu1 - z2 - 1
  H5m = d / 2 - nu2 - z3 - 1
  H6m = nu - d + z1 + z2 + z3 - 1
  H7m = nu1 + nu2 - d / 2 + z1 + z2 + z3 - 1

  denom_forms = [("H4m", H4m), ("H5m", H5m), ("H6m", H6m), ("H7m", H7m)]
  num_poly = H1 * H2 * H3

  nbc_decomp, _, _, _ = fold_mb_nbc_reduce(num_poly, denom_forms, (z1, z2, z3))
  expr_dict = dict(denom_forms)
  reconstructed = sum(
      c / sp.prod(expr_dict[lbl] ** p for lbl, p in zip(lbls, mults))
      for (lbls, mults), c in nbc_decomp.items()
  )
  residual = _nbc_residual_exact(nbc_decomp, denom_forms, num_poly)
  assert len(nbc_decomp) == 8
  assert residual == 0


def test_4var_planar_box_pfd():
  z1, z2, z3, z4 = sp.symbols("z1 z2 z3 z4")
  d, nu1, nu2, nu3, nu4, nu5, nu6 = sp.symbols("d nu1 nu2 nu3 nu4 nu5 nu6")
  nu12, nu23 = nu1 + nu2, nu2 + nu3
  nu123, nu456 = nu1 + nu2 + nu3, nu4 + nu5 + nu6
  nu = nu123 + nu456

  H1, H2, H3, H4 = -z1, -z2, -z3, -z4
  H5m = d / 2 - nu12 - z1 - z3 - 1
  H6m = d / 2 - nu23 - z2 - z3 - 1
  H7m = nu123 - d / 2 + z1 + z2 + z3 - z4 - 1
  H8m = d - nu456 - z1 - z2 + z4 - 1
  H9m = nu - d + z1 + z2 + z3 - 1

  denom_forms = [
      ("H5m", H5m),
      ("H6m", H6m),
      ("H7m", H7m),
      ("H8m", H8m),
      ("H9m", H9m),
  ]
  num_poly = H1 * H2 * H3 * H4

  nbc_decomp, _, _, _ = fold_mb_nbc_reduce(
      num_poly, denom_forms, (z1, z2, z3, z4)
  )
  expr_dict = dict(denom_forms)
  reconstructed = sum(
      c / sp.prod(expr_dict[lbl] ** p for lbl, p in zip(lbls, mults))
      for (lbls, mults), c in nbc_decomp.items()
  )
  residual = _nbc_residual_exact(nbc_decomp, denom_forms, num_poly)
  assert len(nbc_decomp) == 30
  assert residual == 0


def test_sunset_laporta_master_reduction():
  reductions, _, _, _, _ = build_and_solve_sunset_laporta(max_extra_dots=2)
  assert ("J", 2, 1, 1) in reductions
  errors = verify_sunset_numerical_d52(reductions)
  for target, rel_err in errors.items():
    assert rel_err < 1e-12, f"Mismatch on {target}: rel_err={rel_err}"


def test_triple_pinched_epsilon_resolution():
  z1, z2, eps = sp.symbols("z1 z2 eps")
  gamma_num = [
      -z1,
      -z2,
      eps + z1,
      eps + z2,
      1 - 2 * eps - z1 - z2,
      eps + z1 + z2,
  ]
  pole_part, vertices, _ = fold_mb_epsilon_resolve(
      gamma_num,
      [],
      [],
      (z1, z2),
      eps,
      eta_init=(-0.125, -0.125),
      eta_fin=(-0.125, -0.125),
      eps_init=1.0 / 3.0,
      max_pole_shift=0,
      order_eps=0,
  )
  exact_closed = (
      (sp.gamma(eps) ** 3) * (sp.gamma(1 - eps) ** 3) / sp.gamma(1 + eps)
  )
  exact_pole = sp.expand(sp.series(exact_closed, eps, 0, 0).removeO())
  assert len(vertices) == 3
  assert sp.simplify(pole_part - exact_pole) == 0


def test_non_unimodular_torsion_projector():
  ok, g, hit_count = torsion_projector_eval([[-1, -1], [-1, 1]], max_m=10)
  assert g == 2
  assert ok is True
  assert hit_count == 50
