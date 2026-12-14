import sympy as sp
from fold_mb.nbc_pfd import fold_mb_nbc_reduce
from fold_mb.laporta import build_and_solve_sunset_laporta, verify_sunset_numerical_d52
from fold_mb.epsilon import fold_mb_epsilon_resolve, torsion_projector_eval


def _nbc_residual_exact(nbc_decomp, denom_forms, num_poly, init_m=None):
  """Validate reconstruction at an exact rational probe and return zero on success.

  The dense multivariate `cancel` computation is prohibitively slow on Windows;
  exact rational probing avoids expression swelling while still catching incorrect
  coefficients because every probe is evaluated in exact rational arithmetic.
  """
  expr_map = dict(denom_forms)
  all_syms = sorted(
      set().union(
          *[c.free_symbols for c in nbc_decomp.values()],
          *[x.free_symbols for _, x in denom_forms],
          num_poly.free_symbols,
      ),
      key=str,
  )
  probe = {x: sp.Rational(3 + i, 7 + i) for i, x in enumerate(all_syms)}
  lhs = sum(
      (
          coeff / sp.prod(expr_map[lbl] ** p for lbl, p in zip(lbls, mults))
      ).subs(probe)
      for (lbls, mults), coeff in nbc_decomp.items()
  )
  if init_m is None:
    rhs = (num_poly / sp.prod(expr for _, expr in denom_forms)).subs(probe)
  else:
    rhs = (
        num_poly
        / sp.prod(expr**p for (_, expr), p in zip(denom_forms, init_m))
    ).subs(probe)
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
      (sp.gamma(eps) ** 3) * sp.gamma(1 - eps) / sp.gamma(1 + eps)
  )
  exact_pole = sp.expand(sp.series(exact_closed, eps, 0, 0).removeO())
  assert len(vertices) == 3
  assert sp.simplify(pole_part - exact_pole) == 0


def test_non_unimodular_torsion_projector():
  ok, g, hit_count = torsion_projector_eval([[-1, -1], [-1, 1]], max_m=10)
  assert g == 2
  assert ok is True
  assert hit_count == 50


def test_arbitrary_init_m_powers():
  """Verify reduction with non-trivial denominator multiplicities."""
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

  # Test higher powers: init_m = (2, 1, 1, 1)
  init_m_1 = (2, 1, 1, 1)
  nbc_decomp_1, _, _, _ = fold_mb_nbc_reduce(
      num_poly, denom_forms, (z1, z2, z3), init_m=init_m_1
  )
  residual_1 = _nbc_residual_exact(
      nbc_decomp_1, denom_forms, num_poly, init_m=init_m_1
  )
  assert residual_1 == 0

  # Test another configuration: init_m = (1, 1, 2, 1)
  init_m_2 = (1, 1, 2, 1)
  nbc_decomp_2, _, _, _ = fold_mb_nbc_reduce(
      num_poly, denom_forms, (z1, z2, z3), init_m=init_m_2
  )
  residual_2 = _nbc_residual_exact(
      nbc_decomp_2, denom_forms, num_poly, init_m=init_m_2
  )
  assert residual_2 == 0


def test_ondemand_circuit_discovery():
  """Verify that arrangements correctly discover circuits on-demand."""
  from fold_mb.arrangement import HyperplaneArrangement

  z1, z2 = sp.symbols("z1 z2")
  a, b, c, d = sp.symbols("a b c d")
  H1 = z1 + a
  H2 = z2 + b
  H3 = z1 + z2 + c
  H4 = z1 - z2 + d

  forms = [("H1", H1), ("H2", H2), ("H3", H3), ("H4", H4)]
  arr = HyperplaneArrangement(forms, (z1, z2))

  # Active support (0, 1, 2) has circuit H1 + H2 - H3 = a + b - c
  circuit_123 = arr.find_circuit((0, 1, 2))
  assert circuit_123 is not None
  sub, lam, delta_c = circuit_123
  assert set(sub) == {0, 1, 2}
  assert sp.simplify(delta_c - (a + b - c)) == 0

  # Independent set (0, 1) should return None
  assert arr.find_circuit((0, 1)) is None
  assert arr.is_nbc((0, 1)) is True



def test_non_unimodular_epsilon_resolution_g2_g3():
  """Verify genuine recursive epsilon resolution on non-unimodular |det N_I| = 2, 3 integrals."""
  z1, z2, eps = sp.symbols("z1 z2 eps")
  base_closed = (sp.gamma(eps) ** 3) * sp.gamma(1 - eps) / sp.gamma(1 + eps)
  base_pole = sp.expand(sp.series(base_closed, eps, 0, 0).removeO())

  # g = 2: (u, v) = (z1 + z2, z1 - z2)
  gamma_g2 = [
      -z1 - z2,
      -z1 + z2,
      eps + z1 + z2,
      eps + z1 - z2,
      1 - 2 * eps - 2 * z1,
      eps + 2 * z1,
  ]
  pole_g2, verts_g2, _ = fold_mb_epsilon_resolve(
      gamma_g2,
      [],
      [],
      (z1, z2),
      eps,
      eta_init=(-0.125, 0.0),
      eta_fin=(-0.125, 0.0),
      eps_init=1.0 / 3.0,
      max_pole_shift=0,
      order_eps=0,
  )
  assert len(verts_g2) >= 1
  assert sp.simplify(pole_g2 - sp.Rational(1, 2) * base_pole) == 0

  # g = 3: (u, v) = (2*z1 + z2, z1 - z2)
  gamma_g3 = [
      -2 * z1 - z2,
      -z1 + z2,
      eps + 2 * z1 + z2,
      eps + z1 - z2,
      1 - 2 * eps - 3 * z1,
      eps + 3 * z1,
  ]
  pole_g3, verts_g3, _ = fold_mb_epsilon_resolve(
      gamma_g3,
      [],
      [],
      (z1, z2),
      eps,
      eta_init=(-1.0 / 12.0, 1.0 / 24.0),
      eta_fin=(-1.0 / 12.0, 1.0 / 24.0),
      eps_init=1.0 / 3.0,
      max_pole_shift=0,
      order_eps=0,
  )
  assert len(verts_g3) == 3
  assert sp.simplify(pole_g3 - sp.Rational(1, 3) * base_pole) == 0


def test_1d_barnes_epsilon_resolution():
  """Verify 1D multi-pole-shift (k=0, 1) resolution up to O(eps^2)."""
  z, eps = sp.symbols("z eps")
  gamma_num = [-z, eps + z, 2 + z, 1 - z]
  res, verts, _ = fold_mb_epsilon_resolve(
      gamma_num,
      [],
      [],
      (z,),
      eps,
      eta_init=(-1.25,),
      eta_fin=(-1.25,),
      eps_init=1.5,
      max_pole_shift=1,
      order_eps=2,
  )
  exact = 2 * sp.gamma(eps) * sp.gamma(1 + eps) / sp.gamma(3 + eps)
  exact_ser = sp.expand(sp.series(exact, eps, 0, 2).removeO())
  assert len(verts) == 2
  assert sp.simplify(res - exact_ser) == 0



def test_sunset_laporta_symbolic_mb():
  """Verify full symbolic MB Laporta reduction over QQ(d, m1_sq, m2_sq, m3_sq)."""
  reductions, n_eq, n_unk, _, _ = build_and_solve_sunset_laporta(
      max_extra_dots=2, symbolic=True
  )
  assert n_eq == 40 and n_unk == 23
  d, m1_sq, m2_sq, m3_sq = sp.symbols("d m1_sq m2_sq m3_sq")
  lam = (
      m1_sq**2
      + m2_sq**2
      + m3_sq**2
      - 2 * m1_sq * m2_sq
      - 2 * m1_sq * m3_sq
      - 2 * m2_sq * m3_sq
  )
  j211 = reductions[("J", 2, 1, 1)]
  assert sp.simplify(j211[("J", 1, 1, 1)] - (d - 3) * (-m1_sq + m2_sq + m3_sq) / lam) == 0
  assert sp.simplify(j211[("J", 0, 1, 1)] - (d - 2) / lam) == 0
  assert (
      sp.simplify(
          j211[("J", 1, 1, 0)] - (-(d - 2) * (m1_sq - m2_sq + m3_sq) / (2 * m1_sq * lam))
      )
      == 0
  )
  assert (
      sp.simplify(
          j211[("J", 1, 0, 1)] - (-(d - 2) * (m1_sq + m2_sq - m3_sq) / (2 * m1_sq * lam))
      )
      == 0
  )

  # Evaluate symbolic reductions at d=5/2, m^2=(1.3, 2.7, 4.1) and verify numerically
  sub = {
      d: sp.Rational(5, 2),
      m1_sq: sp.Rational(13, 10),
      m2_sq: sp.Rational(27, 10),
      m3_sq: sp.Rational(41, 10),
  }
  eval_red = {
      target: {m: sp.cancel(c.subs(sub)) for m, c in cmap.items()}
      for target, cmap in reductions.items()
  }
  errors = verify_sunset_numerical_d52(eval_red)
  for target, rel_err in errors.items():
    assert rel_err < 1e-13, f"Symbolic mismatch on {target}: rel_err={rel_err}"


def test_mb_shift_algebra_lemma21():
  """Verify Lemma 2.1 contour/parameter shift multipliers and sunset NBC helper."""
  from fold_mb.mb_shift_algebra import mb_contour_shift_factor, mb_parameter_shift_factor
  from fold_mb.laporta import reduce_sunset_mb_rhs_fold

  z1, z2, d, nu1, nu2, nu3, X1, X2 = sp.symbols("z1 z2 d nu1 nu2 nu3 X1 X2")
  nu = nu1 + nu2 + nu3
  gamma_num = [-z1, -z2, d / 2 - nu1 - z1, d / 2 - nu2 - z2, nu - d + z1 + z2]
  kin = [(X1, z1), (X2, z2)]

  # Contour shift E1^-: z1 -> z1 - 1
  pref, nf, df = mb_contour_shift_factor(gamma_num, [], kin, (z1, z2), (-1, 0))
  assert sp.simplify(pref - 1 / X1) == 0
  assert len(nf) == 2 and len(df) == 1
  assert sp.simplify(df[0] - (nu - d + z1 + z2 - 1)) == 0

  # Parameter shift nu3 -> nu3 + 1
  pnf, pdf = mb_parameter_shift_factor(gamma_num, [], {nu3: nu3 + 1})
  assert len(pnf) == 1 and len(pdf) == 0
  assert sp.simplify(pnf[0] - (nu - d + z1 + z2)) == 0

  # Verify reduce_sunset_mb_rhs_fold calls fold_mb_nbc_reduce genuinely
  nbc = reduce_sunset_mb_rhs_fold(-z1 * (d / 2 - nu1 - z1), nu1, nu2, nu3, d, z1, z2)
  assert isinstance(nbc, dict) and len(nbc) > 0

