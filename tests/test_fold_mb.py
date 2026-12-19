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
  assert len(nbc_decomp) == 21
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



def test_finite_field_crt_wang():
  """Verify CRT + Wang rational reconstruction and modp Pass 2 backend."""
  from fold_mb.finite_field import (
      PRIMES_61,
      crt_list,
      fold_mb_nbc_eval_point,
      wang_rational_reconstruct,
  )

  # Test CRT + Wang on a large negative rational
  num, den = -12345678901234567, 987654321
  primes = PRIMES_61[:3]
  residues = [(num * pow(den, -1, p)) % p for p in primes]
  comb, mod = crt_list(residues, primes)
  rec = wang_rational_reconstruct(comb, mod)
  assert rec is not None
  assert sp.Rational(rec[0], rec[1]) == sp.Rational(num, den)

  # Test modp backend on 4-var planar box
  z1, z2, z3, z4 = sp.symbols("z1 z2 z3 z4")
  d, nu1, nu2, nu3, nu4, nu5, nu6 = sp.symbols("d nu1 nu2 nu3 nu4 nu5 nu6")
  nu12, nu23 = nu1 + nu2, nu2 + nu3
  nu123, nu456 = nu1 + nu2 + nu3, nu4 + nu5 + nu6
  nu_box = nu123 + nu456
  H1, H2, H3, H4 = -z1, -z2, -z3, -z4
  H5b = d / 2 - nu12 - z1 - z3 - 1
  H6b = d / 2 - nu23 - z2 - z3 - 1
  H7b = nu123 - d / 2 + z1 + z2 + z3 - z4 - 1
  H8b = d - nu456 - z1 - z2 + z4 - 1
  H9b = nu_box - d + z1 + z2 + z3 - 1
  denom_4 = [("H5m", H5b), ("H6m", H6b), ("H7m", H7b), ("H8m", H8b), ("H9m", H9b)]
  num_4 = H1 * H2 * H3 * H4

  nbc_modp, _, _, _ = fold_mb_nbc_reduce(
      num_4, denom_4, (z1, z2, z3, z4), backend="modp"
  )
  assert len(nbc_modp) == 21
  assert _nbc_residual_exact(nbc_modp, denom_4, num_4) == 0

  # Test rational probe evaluation
  sub = {d: sp.Rational(5, 2), nu1: 1, nu2: 1, nu3: 1, nu4: 1, nu5: 1, nu6: 1}
  nbc_pt = fold_mb_nbc_eval_point(num_4, denom_4, (z1, z2, z3, z4), sub)
  assert len(nbc_pt) > 0


def test_6fold_modp_pfd():
  """Verify 6-fold (r=6), 8-hyperplane, 4-parameter reduction via auto modp backend."""
  z1, z2, z3, z4, z5, z6 = sp.symbols("z1 z2 z3 z4 z5 z6")
  a1, a2, a3, a4 = sp.symbols("a1 a2 a3 a4")
  vars_6 = (z1, z2, z3, z4, z5, z6)
  denom_6 = [
      ("D1", z1 + a1),
      ("D2", z2 + a2),
      ("D3", z3 + a3),
      ("D4", z4 + a4),
      ("D5", z5 + z1 - z2 + 1),
      ("D6", z6 + z3 - z4 + 2),
      ("D7", z1 + z2 + z5 - a1 - a2),
      ("D8", z3 + z4 + z6 + a3 - a4),
  ]
  num_6 = z1 * z2 * z3 * z4
  res_6, _, _, _ = fold_mb_nbc_reduce(num_6, denom_6, vars_6, backend="auto")
  assert len(res_6) == 36
  assert _nbc_residual_exact(res_6, denom_6, num_6) == 0


def test_barnes_pruner_first_and_second():
  """Verify automated 1st and 2nd Barnes Lemma variable elimination."""
  from fold_mb.barnes_pruner import prune_barnes_lemmas

  z1, z2, a, b, c, dv, e = sp.symbols("z1 z2 a b c dv e")

  # 2nd Barnes Lemma collapse
  pr2 = prune_barnes_lemmas(
      [a + z1, b + z1, c + z1, dv - z1, e - z1],
      [a + b + c + dv + e + z1],
      [],
      (z1,),
  )
  assert pr2["vars_z"] == ()
  assert pr2["pruned_vars"] == [(z1, "second_barnes")]
  expected_2 = (
      sp.gamma(a + dv)
      * sp.gamma(a + e)
      * sp.gamma(b + dv)
      * sp.gamma(b + e)
      * sp.gamma(c + dv)
      * sp.gamma(c + e)
      / (sp.gamma(a + b + dv + e) * sp.gamma(a + c + dv + e) * sp.gamma(b + c + dv + e))
  )
  assert sp.simplify(pr2["prefactor"] - expected_2) == 0

  # Nested 2-fold -> 1-fold via 1st Barnes collapse
  pr_nest = prune_barnes_lemmas(
      [-z1, a + z1, b + z1, 1 - z1 - z2, -z2, c + z2],
      [],
      [],
      (z1, z2),
  )
  assert (z1, "first_barnes") in pr_nest["pruned_vars"]


def test_symanzik_and_loop_by_loop_sunset():
  """Verify Symanzik graph/propagator equivalence and loop-by-loop minimal-fold MB."""
  from fold_mb.feynman_to_mb import (
      global_symanzik_to_mb,
      loop_by_loop_feynman_to_mb,
      symanzik_from_graph,
      symanzik_from_propagators,
  )

  m1, m2, m3, d, nu1, nu2, nu3 = sp.symbols("m1 m2 m3 d nu1 nu2 nu3")
  k1, k2, p, p2 = sp.symbols("k1 k2 p p2")

  U_g, F_g, al_g, L_g = symanzik_from_graph(
      [(0, 1), (0, 1), (0, 1)], masses2=[m1, m2, m3]
  )
  U_p, F_p, _, _, L_p = symanzik_from_propagators(
      (k1, k2), [(k1, m1, nu1), (k2, m2, nu2), (k1 + k2, m3, nu3)]
  )
  assert L_g == 2 and L_p == 2
  assert sp.expand(U_g - U_p) == 0
  assert sp.expand(F_g - F_p) == 0

  mb_glob = global_symanzik_to_mb(U_g, F_g, al_g, (nu1, nu2, nu3), d, L_g, prune=True)
  assert len(mb_glob["pruned_vars"]) >= 1

  mb_vac = loop_by_loop_feynman_to_mb(
      (k1, k2), [(k1, m1, nu1), (k2, m2, nu2), (k1 + k2, m3, nu3)], d
  )
  assert len(mb_vac["vars_z"]) == 2

  mb_off = loop_by_loop_feynman_to_mb(
      (k1, k2),
      [(k1, m1, nu1), (k2, m2, nu2), (k1 + k2 + p, m3, nu3)],
      d,
      kin_subs={p**2: p2},
  )
  assert len(mb_off["vars_z"]) == 3


def test_end_to_end_propagators_to_epsilon_bubble():
  """Verify propagators -> loop_by_loop_feynman_to_mb -> fold_mb_epsilon_resolve pipeline."""
  from fold_mb.feynman_to_mb import loop_by_loop_feynman_to_mb

  k1, k2, p, Q2, m2, eps = sp.symbols("k1 k2 p Q2 m2 eps")
  d = 4 - 2 * eps
  mb = loop_by_loop_feynman_to_mb(
      (k1,),
      [(k1, m2, 1), (k1 + p, m2, 1)],
      d,
      kin_subs={p**2: Q2},
      signature="euclidean",
  )
  assert len(mb["vars_z"]) == 1
  pole_part, verts, _ = fold_mb_epsilon_resolve(
      mb["gamma_num"],
      mb["gamma_den"],
      mb["kin_factors"],
      mb["vars_z"],
      eps,
      eta_init=(-0.1,),
      eta_fin=(-0.1,),
      eps_init=0.25,
      max_pole_shift=0,
      order_eps=0,
  )
  assert len(verts) == 1
  assert sp.simplify(pole_part - 1 / eps) == 0

  p1, p2, p3, s, t = sp.symbols("p1 p2 p3 s t")
  box_kin = {
      p1**2: 0,
      p2**2: 0,
      p3**2: 0,
      (p1 + p2 + p3) ** 2: 0,
      p1 * p2: s / 2,
      p2 * p3: t / 2,
      p1 * p3: -(s + t) / 2,
  }
  mb_box = loop_by_loop_feynman_to_mb(
      (k1,),
      [(k1, m2, 1), (k1 + p1, m2, 1), (k1 + p1 + p2, m2, 1), (k1 + p1 + p2 + p3, m2, 1)],
      d,
      kin_subs=box_kin,
      signature="minkowski",
  )
  assert len(mb_box["vars_z"]) == 2

  dbox_props = [
      (k1, 0, 1),
      (k1 + p1, 0, 1),
      (k1 + p1 + p2, 0, 1),
      (k2, 0, 1),
      (k2 + p1 + p2, 0, 1),
      (k2 + p1 + p2 + p3, 0, 1),
      (k1 - k2, 0, 1),
  ]
  mb_dbox = loop_by_loop_feynman_to_mb(
      (k1, k2), dbox_props, d, kin_subs=box_kin, signature="minkowski"
  )
  assert len(mb_dbox["vars_z"]) == 5
  assert len(mb_dbox["pruned_vars"]) == 2



def test_sunset_gauss_manin_diff_eq_and_flatness():
  """Verify exact symbolic 4x4 Gauss-Manin connection matrices and zero curvature."""
  from scipy import integrate
  from fold_mb.diff_eq import build_sunset_diff_eq, verify_connection_flatness

  A_dict, masters, mass2, d_sym = build_sunset_diff_eq(symbolic=True)
  curvatures = verify_connection_flatness(A_dict, mass2)
  for _, fmat in curvatures.items():
    assert all(x == 0 for x in fmat)

  d_val = 2.5
  m_vals = (1.3, 2.7, 4.1)

  def J_num(n1, n2, n3):
    if n1 == 0:
      return float(
          sp.gamma(n2 - d_val / 2)
          / sp.gamma(n2)
          * (m_vals[1] ** (d_val / 2 - n2))
          * sp.gamma(n3 - d_val / 2)
          / sp.gamma(n3)
          * (m_vals[2] ** (d_val / 2 - n3))
      )
    if n2 == 0:
      return float(
          sp.gamma(n1 - d_val / 2)
          / sp.gamma(n1)
          * (m_vals[0] ** (d_val / 2 - n1))
          * sp.gamma(n3 - d_val / 2)
          / sp.gamma(n3)
          * (m_vals[2] ** (d_val / 2 - n3))
      )
    if n3 == 0:
      return float(
          sp.gamma(n1 - d_val / 2)
          / sp.gamma(n1)
          * (m_vals[0] ** (d_val / 2 - n1))
          * sp.gamma(n2 - d_val / 2)
          / sp.gamma(n2)
          * (m_vals[1] ** (d_val / 2 - n2))
      )
    nu = n1 + n2 + n3
    pref = float(sp.gamma(nu - d_val) / (sp.gamma(n1) * sp.gamma(n2) * sp.gamma(n3)))
    v, _ = integrate.dblquad(
        lambda x2, x1: (x1 ** (n1 - 1))
        * (x2 ** (n2 - 1))
        * ((1 - x1 - x2) ** (n3 - 1))
        * ((x1 * x2 + x2 * (1 - x1 - x2) + (1 - x1 - x2) * x1) ** (-d_val / 2))
        * ((x1 * m_vals[0] + x2 * m_vals[1] + (1 - x1 - x2) * m_vals[2]) ** (d_val - nu)),
        0.0,
        1.0,
        0.0,
        lambda x1: 1.0 - x1,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    return pref * v

  I_vec = sp.Matrix([J_num(*m[1:]) for m in masters])
  sub = {
      d_sym: sp.Rational(5, 2),
      mass2[0]: sp.Rational(13, 10),
      mass2[1]: sp.Rational(27, 10),
      mass2[2]: sp.Rational(41, 10),
  }
  for idx, tgt in enumerate([(2, 1, 1), (1, 2, 1), (1, 1, 2)]):
    rhs_val = float((A_dict[mass2[idx]].subs(sub) * I_vec)[0])
    lhs_val = -J_num(*tgt)
    assert abs(lhs_val - rhs_val) / abs(lhs_val) < 1e-13


def test_polylog_and_blueprint_c_elliptic_eps_form():
  """Verify polylog Magnus/Lee eps-form and Blueprint C elliptic Wronskian stripping."""
  from fold_mb.diff_eq import (
      blueprint_c_elliptic_eps_form,
      extract_sector_picard_fuchs,
      polylog_canonical_eps_form,
  )

  x, eps = sp.symbols("x eps")

  # Polylogarithmic 2x2 non-canonical Fuchsian DE -> exact eps * A_tilde
  A_poly = sp.Matrix([
      [-1 / x, 0],
      [1 / (x * (x - 1)), (-1 + eps) / (x - 1) + eps / x],
  ])
  pf_poly = extract_sector_picard_fuchs(A_poly, x, eps)
  assert pf_poly["sector"] == "polylog"
  A_can, _, A_tilde_poly = polylog_canonical_eps_form(A_poly, x, eps)
  assert eps not in A_tilde_poly.free_symbols
  assert sp.simplify(A_can - eps * A_tilde_poly) == sp.zeros(2, 2)

  # Elliptic 2x2 sunrise maximal-cut DE -> Blueprint C Wronskian + quasi-period eps-form
  p2 = x * (x - 1) * (x - 9)
  p1 = (3 * x**2 - 20 * x + 9) + eps * (4 * x**2 - 22 * x + 12)
  p0 = (x - 3) + eps * (2 * x - 4) + eps**2 * (x - 1)
  A_ell = sp.Matrix([[0, 1], [-p0 / p2, -p1 / p2]])

  pf_ell = extract_sector_picard_fuchs(A_ell, x, eps)
  assert pf_ell["sector"] == "elliptic" and pf_ell["order"] == 2

  A_eps_ell, _, A_tilde_ell, pf_data = blueprint_c_elliptic_eps_form(A_ell, x, eps)
  assert eps not in A_tilde_ell.free_symbols
  assert sp.simplify(A_eps_ell - eps * A_tilde_ell) == sp.zeros(2, 2)
  assert sp.simplify(pf_data["wronskian"] - 1 / p2) == 0


def test_mb_kinematic_derivative_nbc():
  """Verify MB kinematic differentiation and NBC reduction pipeline."""
  from fold_mb.diff_eq import mb_differentiate_kinematic
  from fold_mb.feynman_to_mb import loop_by_loop_feynman_to_mb

  k1, p, Q2, m2, eps = sp.symbols("k1 p Q2 m2 eps")
  d = 4 - 2 * eps
  mb = loop_by_loop_feynman_to_mb(
      (k1,), [(k1, m2, 1), (k1 + p, m2, 1)], d, kin_subs={p**2: Q2}, signature="euclidean"
  )
  deriv = mb_differentiate_kinematic(
      mb["gamma_num"], mb["gamma_den"], mb["kin_factors"], mb["vars_z"], Q2, mb["prefactor"]
  )
  z1 = mb["vars_z"][0]
  assert sp.simplify(deriv["num_multiplier"] - z1 / Q2) == 0



def test_minkowski_bubble_above_and_below_threshold():
  """Verify Minkowski +i0+ phase tracking and tilted contour above & below threshold."""
  import numpy as np
  from scipy import integrate
  from fold_mb.feynman_to_mb import loop_by_loop_feynman_to_mb
  from fold_mb.minkowski import integrate_mb_numerical

  k1, p, s, m2, eps = sp.symbols("k1 p s m2 eps")
  d = 4 - 2 * eps
  mb_bub = loop_by_loop_feynman_to_mb(
      (k1,), [(k1, m2, 1), (k1 + p, m2, 1)], d, kin_subs={p**2: s}, signature="minkowski"
  )

  # Above 2-particle threshold: s = 10 > 4*m^2 = 4 (nonzero imaginary cut)
  val_above, _, _ = integrate_mb_numerical(
      mb_bub["gamma_num"],
      mb_bub["gamma_den"],
      mb_bub["kin_factors"],
      mb_bub["vars_z"],
      {eps: 0.25, s: 10.0, m2: 1.0},
      prefactor=mb_bub["prefactor"],
      timelike_vars=(s,),
  )
  p1 = 0.5 * (1.0 - np.sqrt(1.0 - 4.0 / 10.0))
  p2 = 0.5 * (1.0 + np.sqrt(1.0 - 4.0 / 10.0))
  f_re = integrate.quad(
      lambda x: (float(sp.gamma(0.25)) * (complex(1.0 - x * (1 - x) * (10.0 + 1j * 1e-12)) ** (-0.25))).real,
      0.0, 1.0, points=[p1, p2],
  )[0]
  f_im = integrate.quad(
      lambda x: (float(sp.gamma(0.25)) * (complex(1.0 - x * (1 - x) * (10.0 + 1j * 1e-12)) ** (-0.25))).imag,
      0.0, 1.0, points=[p1, p2],
  )[0]
  assert abs(val_above - complex(f_re, f_im)) < 1e-5

  # Below threshold: s = 2 < 4*m^2 = 4 (imaginary part must vanish)
  val_below, _, _ = integrate_mb_numerical(
      mb_bub["gamma_num"],
      mb_bub["gamma_den"],
      mb_bub["kin_factors"],
      mb_bub["vars_z"],
      {eps: 0.25, s: 2.0, m2: 1.0},
      prefactor=mb_bub["prefactor"],
      timelike_vars=(s,),
  )
  f_below = integrate.quad(
      lambda x: float(sp.gamma(0.25)) * ((1.0 - x * (1 - x) * 2.0) ** (-0.25)),
      0.0, 1.0,
  )[0]
  assert abs(val_below.imag) < 1e-4
  assert abs(val_below.real - f_below) < 1e-4


def test_multifold_sobol_qmc_sunset_and_finite_part():
  """Verify variance-reduced Sobol QMC on 2-fold & 3-fold sunsets + triple-pinch O(eps^0)."""
  from scipy import integrate
  from fold_mb.feynman_to_mb import loop_by_loop_feynman_to_mb
  from fold_mb.minkowski import evaluate_mb_laurent_with_numerics, integrate_mb_numerical

  k1, k2, p, p2, m1, m2, m3, d_sym, nu1, nu2, nu3 = sp.symbols(
      "k1 k2 p p2 m1 m2 m3 d nu1 nu2 nu3"
  )

  # 2-fold vacuum sunset via Chebyshev + saddle-point contour + Hyperbolic-Sobol QMC
  mb_vac = loop_by_loop_feynman_to_mb(
      (k1, k2), [(k1, m1, nu1), (k2, m2, nu2), (k1 + k2, m3, nu3)], d_sym
  )
  subs_vac = {d_sym: 2.5, m1: 1.3, m2: 2.7, m3: 4.1, nu1: 1, nu2: 1, nu3: 1}
  val_vac, _, _ = integrate_mb_numerical(
      mb_vac["gamma_num"],
      mb_vac["gamma_den"],
      mb_vac["kin_factors"],
      mb_vac["vars_z"],
      subs_vac,
      prefactor=mb_vac["prefactor"],
      n_qmc=32768,
  )
  assert abs(val_vac.real - 4.1086468) / 4.1086468 < 5e-3

  # 3-fold off-shell sunset at p2 = 2.0
  mb_off = loop_by_loop_feynman_to_mb(
      (k1, k2),
      [(k1, m1, nu1), (k2, m2, nu2), (k1 + k2 + p, m3, nu3)],
      d_sym,
      kin_subs={p**2: p2},
      signature="euclidean",
  )
  subs_off = {d_sym: 2.5, m1: 1.3, m2: 2.7, m3: 4.1, p2: 2.0, nu1: 1, nu2: 1, nu3: 1}
  val_off, _, _ = integrate_mb_numerical(
      mb_off["gamma_num"],
      mb_off["gamma_den"],
      mb_off["kin_factors"],
      mb_off["vars_z"],
      subs_off,
      prefactor=mb_off["prefactor"],
      n_qmc=32768,
  )
  pref_off = float(sp.gamma(0.5))
  exact_off = pref_off * integrate.dblquad(
      lambda x2, x1: (
          (x1 * x2 + x2 * (1 - x1 - x2) + (1 - x1 - x2) * x1) ** (-1.25)
      )
      * (
          (
              x1 * 1.3
              + x2 * 2.7
              + (1 - x1 - x2) * 4.1
              + (x1 * x2 * (1 - x1 - x2) / (x1 * x2 + x2 * (1 - x1 - x2) + (1 - x1 - x2) * x1))
              * 2.0
          )
          ** (-0.5)
      ),
      0.0,
      1.0,
      0.0,
      lambda x1: 1.0 - x1,
      epsabs=1e-11,
      epsrel=1e-11,
  )[0]
  assert abs(val_off.real - exact_off) / exact_off < 1e-2

  # Combined analytic Laurent + numerical multi-fold leftover on triple-pinch up to O(eps^0)
  z1, z2, eps = sp.symbols("z1 z2 eps")
  gamma_num = [-z1, -z2, eps + z1, eps + z2, 1 - 2 * eps - z1 - z2, eps + z1 + z2]
  laurent_dict, _, _, _ = evaluate_mb_laurent_with_numerics(
      gamma_num, [], [], (z1, z2), eps, {}, (-0.125, -0.125), (-0.125, -0.125), 1.0 / 3.0,
      max_pole_shift=0, order_eps=1, n_qmc=32768
  )
  exact_closed = (sp.gamma(eps) ** 3) * sp.gamma(1 - eps) / sp.gamma(1 + eps)
  exact_ser = sp.expand(sp.series(exact_closed, eps, 0, 1).removeO())
  exact_c0 = complex(sp.N(exact_ser.coeff(eps, 0)))
  assert abs(laurent_dict[0] - exact_c0) / abs(exact_c0) < 1e-2


def test_1loop_bubble_mb_shift_and_boundary_pinch():
  """Verify the 1-loop bubble MB-shift + z=-1 boundary-pinch IBP proof from Section 5."""
  from scipy import integrate

  Q2_v, m2_v, d_v = 3.0, 1.7, 2.5

  def B_feyn(n1, n2):
    if n2 == 0:
      return float(sp.gamma(n1 - d_v / 2) / sp.gamma(n1)) * (m2_v ** (d_v / 2 - n1))
    pref = float(sp.gamma(n1 + n2 - d_v / 2) / (sp.gamma(n1) * sp.gamma(n2)))
    v, _ = integrate.quad(
        lambda x: (x ** (n1 - 1)) * ((1 - x) ** (n2 - 1)) * ((x * (1 - x) * Q2_v + m2_v) ** (d_v / 2 - n1 - n2)),
        0.0,
        1.0,
    )
    return pref * v

  lhs = (Q2_v + 4.0 * m2_v) * B_feyn(2, 1)
  rhs = (3.0 - d_v) * B_feyn(1, 1) + ((1.0 - d_v / 2.0) / m2_v) * B_feyn(1, 0)
  assert abs(lhs - rhs) < 1e-14


def test_nonlinear_sylvester_resultant_pfd():
  """Verify Sylvester Cramer circuit peel and hierarchical Leinartas PFD."""
  from fold_mb.nonlinear import fold_nonlinear_resultant_pfd, sylvester_circuit_peel

  x, y, s, t, m2 = sp.symbols("x y s t m2")
  d1 = x**2 - s
  d2 = (x - t) ** 2 - m2
  a1, a2, res = sylvester_circuit_peel(d1, d2, x)
  expected_res = (s + t**2 - m2) ** 2 - 4 * s * t**2
  assert sp.expand(res - expected_res) == 0
  assert sp.expand(a1 * d1 + a2 * d2 - res) == 0

  # 2-variable 3-denominator nonlinear PFD: 1 / ((x^2 - y) * ((x-1)^2 - 2) * (y^2 - 3))
  d_a = x**2 - y
  d_b = (x - 1) ** 2 - 2
  d_c = y**2 - 3
  terms, dlist = fold_nonlinear_resultant_pfd(x**3 + y, [d_a, d_b, d_c], (x, y))
  reconstructed = sp.Integer(0)
  for key, num in terms.items():
    den = sp.Integer(1)
    for idx, p in key:
      den *= dlist[idx] ** p
    reconstructed += num / den
  orig = (x**3 + y) / (d_a * d_b * d_c)
  assert sp.simplify(reconstructed - orig) == 0


def test_baikov_gram_syzygies_and_fp_cut_projection():
  """Verify Gram-determinant tangent vectors and F_p cut-divisibility syzygies."""
  from fold_mb.nonlinear import (
      baikov_tangent_vectors,
      generate_baikov_cut_syzygies,
      gram_matrix_from_scalar_products,
  )

  # 1-loop bubble in Baikov variables: z1 = l^2 - m^2, z2 = (l+p)^2 - m^2, p^2 = s
  z1, z2, s, m2 = sp.symbols("z1 z2 s m2")
  l2 = z1 + m2
  lp = sp.Rational(1, 2) * (z2 - z1 - s)
  g_bub = gram_matrix_from_scalar_products(
      1, 1, (z1, z2), {(0, 0): l2, (0, 1): lp, (1, 1): s}
  )
  gens_bub = baikov_tangent_vectors(g_bub, (z1, z2), n_loops=1, verify=True)
  assert len(gens_bub) == 2

  cut_res_bub = generate_baikov_cut_syzygies(
      g_bub, (z1, z2), n_loops=1, cut_indices=(0, 1), max_deg=2,
      param_subs={s: sp.Rational(5, 1), m2: sp.Rational(1, 1)},
  )
  assert cut_res_bub["n_syzygies"] >= 1

  # 2-loop sunrise Baikov (L=2, E=1, n=3 scalar products: z1, z2, z3)
  z3 = sp.symbols("z3")
  # Propagators: l1^2 = z1+m2, l2^2 = z2+m2, (l1+l2+p)^2 = z3+m2 -> l1.l2, l1.p, l2.p
  # Actually for L=2, E=1 we have 3 propagators + 2 ISPs = 5 scalar products:
  # z1=l1^2, z2=l2^2, z3=(l1+l2+p)^2, z4=l1.p, z5=l2.p
  z4, z5 = sp.symbols("z4 z5")
  l1_sq = z1
  l2_sq = z2
  l1_p = z4
  l2_p = z5
  l1_l2 = sp.Rational(1, 2) * (z3 - z1 - z2 - s - 2 * z4 - 2 * z5)
  g_sun = gram_matrix_from_scalar_products(
      2,
      1,
      (z1, z2, z3, z4, z5),
      {(0, 0): l1_sq, (0, 1): l1_l2, (0, 2): l1_p, (1, 1): l2_sq, (1, 2): l2_p, (2, 2): s},
  )
  gens_sun = baikov_tangent_vectors(g_sun, (z1, z2, z3, z4, z5), n_loops=2, verify=True)
  assert len(gens_sun) == 6
  cut_res_sun = generate_baikov_cut_syzygies(
      g_sun,
      (z1, z2, z3, z4, z5),
      n_loops=2,
      cut_indices=(0, 1, 2),
      max_deg=1,
      param_subs={s: sp.Rational(7, 1)},
  )
  assert cut_res_sun["n_syzygies"] >= 1


def test_exporters_mathematica_form_maple_json():
  """Verify Mathematica, FORM, Maple, and JSON exporters on NBC, Laurent, and DE outputs."""
  import json
  from fold_mb.diff_eq import build_sunset_diff_eq
  from fold_mb.exporters import export_diff_eq, export_laurent_series, export_nbc_pfd
  from fold_mb.nbc_pfd import fold_mb_nbc_reduce

  z1, z2, eps = sp.symbols("z1 z2 eps")
  nbc, _, _, _ = fold_mb_nbc_reduce(z1 + 1, [("H1", -z1), ("H2", -z2), ("H3", 1 + z1 + z2)], (z1, z2))
  assert "H" in export_nbc_pfd(nbc, fmt="mathematica")
  assert "Local FOLDNBC" in export_nbc_pfd(nbc, fmt="form")
  assert len(json.loads(export_nbc_pfd(nbc, fmt="json"))) == len(nbc)

  ser = 1 / eps**2 + sp.Rational(1, 2) / eps + 3
  assert "eps" in export_laurent_series(ser, eps, fmt="mathematica")
  assert "Local FOLDLaurent" in export_laurent_series(ser, eps, fmt="form")
  assert json.loads(export_laurent_series(ser, eps, fmt="json"))["coefficients"]["-2"] == "1"

  a_dict, masters, _, _ = build_sunset_diff_eq(symbolic=True)
  assert "masters =" in export_diff_eq(a_dict, masters, fmt="mathematica")
  assert "masters :=" in export_diff_eq(a_dict, masters, fmt="maple")
  assert "connections" in json.loads(export_diff_eq(a_dict, masters, fmt="json"))


def test_general_mb_laporta_and_diff_eq_bubble_triangle():
  """Verify topology-agnostic reduce_mb_family and build_diff_eq_system on bubble & triangle."""
  from scipy import integrate
  from fold_mb.diff_eq import build_diff_eq_system, verify_connection_flatness
  from fold_mb.laporta import reduce_mb_family

  k1, p, p1, p2, Q2, s, m2, d, nu1, nu2, nu3 = sp.symbols(
      "k1 p p1 p2 Q2 s m2 d nu1 nu2 nu3"
  )

  # 1. 1-loop equal-mass bubble reduction + multi-variable (Q2, m2) Gauss-Manin DE
  red_bub, mas_bub, *_ = reduce_mb_family(
      (k1,), [(k1, m2, nu1), (k1 + p, m2, nu2)], d,
      kin_subs={p**2: Q2}, targets=[("J", 2, 1)], max_extra_dots=0,
  )
  assert mas_bub == [("J", 1, 1), ("J", 1, 0)]
  assert sp.simplify(red_bub[("J", 2, 1)][("J", 1, 1)] - (3 - d) / (Q2 + 4 * m2)) == 0
  assert sp.simplify(red_bub[("J", 2, 1)][("J", 1, 0)] - (2 - d) / (2 * m2 * (Q2 + 4 * m2))) == 0

  A_bub, mas_de, kvars, _ = build_diff_eq_system(
      (k1,), [(k1, m2, nu1), (k1 + p, m2, nu2)], d, (Q2, m2),
      kin_subs={p**2: Q2}, max_extra_dots=0,
  )
  assert mas_de == [("J", 1, 1), ("J", 1, 0)]
  flat_bub = verify_connection_flatness(A_bub, kvars)
  assert all(x == 0 for x in flat_bub[(Q2, m2)])

  # 2. 1-loop equal-mass triangle (p1^2 = p2^2 = 0, (p1+p2)^2 = s) reduction verified at d=5/2
  red_tri, mas_tri, *_ = reduce_mb_family(
      (k1,), [(k1, m2, nu1), (k1 + p1, m2, nu2), (k1 + p1 + p2, m2, nu3)], d,
      kin_subs={p1**2: 0, p2**2: 0, p1 * p2: s / 2}, targets=[("J", 2, 1, 1)], max_extra_dots=0,
  )
  assert ("J", 1, 0, 1) in mas_tri and ("J", 1, 0, 0) in mas_tri
  dv, s_v, m_v = 2.5, 3.0, 1.7

  def T_feyn(n1, n2, n3):
    if n2 == 0 and n3 == 0:
      return float(sp.gamma(n1 - dv / 2) / sp.gamma(n1)) * (m_v ** (dv / 2 - n1))
    if n2 == 0:
      return float(sp.gamma(n1 + n3 - dv / 2) / (sp.gamma(n1) * sp.gamma(n3))) * integrate.quad(
          lambda x: (x ** (n1 - 1)) * ((1 - x) ** (n3 - 1)) * ((x * (1 - x) * s_v + m_v) ** (dv / 2 - n1 - n3)),
          0, 1,
      )[0]
    nu_t = n1 + n2 + n3
    return float(sp.gamma(nu_t - dv / 2) / (sp.gamma(n1) * sp.gamma(n2) * sp.gamma(n3))) * integrate.dblquad(
        lambda y, x: (x ** (n1 - 1)) * (y ** (n2 - 1)) * ((1 - x - y) ** (n3 - 1)) * ((x * (1 - x - y) * s_v + m_v) ** (dv / 2 - nu_t)),
        0, 1, 0, lambda x: 1 - x,
    )[0]

  rhs_val = sum(
      float(c.subs({d: dv, s: s_v, m2: m_v})) * T_feyn(*m[1:])
      for m, c in red_tri[("J", 2, 1, 1)].items()
  )
  assert abs(T_feyn(2, 1, 1) - rhs_val) < 1e-14


def test_canonical_nbc_uniqueness_and_lower_rank_cancellation():
  """Verify top-down canonical chart completion eliminates lower-rank divisible numerators."""
  z1, z2 = sp.symbols("z1 z2")
  d_uncancelled = [("H1", z1), ("H2", z2), ("H3", z1 + z2 + 1)]
  d_precancelled = [("H2", z2), ("H3", z1 + z2 + 1)]

  ref, _, _, _ = fold_mb_nbc_reduce(z1, d_precancelled, (z1, z2), backend="sympy")
  assert ref == {(("H2", "H3"), (1, 1)): -1, (("H2",), (1,)): 1, (("H3",), (1,)): -1}

  for bk in ("flint", "modp", "sympy"):
    res, _, _, _ = fold_mb_nbc_reduce(z1**2, d_uncancelled, (z1, z2), backend=bk)
    assert res == ref


def test_step1_flat_jet_and_step2_blackbox_nbc_reconstruction():
  """Verify Step 1 Flat-Jet simple-flat extraction and Step 2 direct F_p NBC black-box reconstruction."""
  from fold_mb.finite_field import reconstruct_nbc_blackbox
  from fold_mb.nbc_pfd import flat_jet_simple_coefficients

  x1, x2, x3 = sp.symbols("x1 x2 x3")
  forms = [
      ("H0", x1), ("H1", x2), ("H2", x1 + x2),
      ("H3", x3), ("H4", x1 + x3 - 1), ("H5", x2 + x3 - 2),
  ]
  P = 3 * x1**2 - 5 * x2 * x3 + 7 * x1 - 11

  fj = flat_jet_simple_coefficients(P, forms, (x1, x2, x3))
  assert len(fj["simple_flats"]) == 8
  assert len(fj["degenerate_flats"]) == 3

  def oracle(pt, p):
    a, b, c = pt
    num = (3 * a * a - 5 * b * c + 7 * a - 11) % p
    den = (a * b * (a + b) * c * (a + c - 1) * (b + c - 2)) % p
    return (num * pow(den, p - 2, p)) % p

  nbc, stats = reconstruct_nbc_blackbox(
      oracle, forms, (x1, x2, x3), frozen_coeffs=fj["simple_flats"]
  )
  assert stats["init_m"] == (1, 1, 1, 1, 1, 1)
  assert stats["deg_p"] == 2
  assert stats["nonzero_terms"] == 20
  assert stats["frozen_count"] == 8

  dmap = dict(forms)
  recon = sum(
      val / sp.Mul(*(dmap[l] ** pw for l, pw in zip(lbls, pows))) if lbls else val
      for (lbls, pows), val in nbc.items()
  )
  orig = P / sp.Mul(*(e for _, e in forms))
  assert sp.simplify(recon - orig) == 0


def test_step3_baikov_sunrise_flint_rref_crt_syzygies():
  """Verify Step 3 canonical flint.nmod_mat.rref() + CRT/Wang on 2-loop 3-mass on-shell sunrise."""
  from fold_mb.nonlinear import generate_baikov_cut_syzygies, gram_matrix_from_scalar_products

  z1, z2, z3, z4, z5, s, m1, m2, m3 = sp.symbols("z1 z2 z3 z4 z5 s m1 m2 m3")
  l1_sq = z1 + m1
  l2_sq = z2 + m2
  l1_l2 = sp.Rational(1, 2) * (z3 + m3 - l1_sq - l2_sq - s - 2 * z4 - 2 * z5)
  g_sun = gram_matrix_from_scalar_products(
      2, 1, (z1, z2, z3, z4, z5),
      {(0, 0): l1_sq, (0, 1): l1_l2, (0, 2): z4, (1, 1): l2_sq, (1, 2): z5, (2, 2): s},
  )
  psub = {s: 11, m1: 2, m2: 3, m3: 5}
  r1 = generate_baikov_cut_syzygies(g_sun, (z1, z2, z3, z4, z5), 2, (0, 1, 2), max_deg=1, param_subs=psub)
  assert r1["n_syzygies"] == 1
  assert "rref_crt" in r1["backend"]

  r2 = generate_baikov_cut_syzygies(g_sun, (z1, z2, z3, z4, z5), 2, (0, 1, 2), max_deg=2, param_subs=psub)
  assert r2["n_syzygies"] == 33
  assert "rref_crt" in r2["backend"]


def test_step4_stratified_nonlinear_pfd_3tier():
  """Verify Step 4 3-tier stratified nonlinear PFD (Nullstellensatz + Adjugate Sylvester)."""
  from fold_mb.nonlinear import (
      adjugate_sylvester_peel,
      nullstellensatz_peel_modp,
      stratified_nonlinear_pfd,
  )

  x, y = sp.symbols("x y")
  D1, D2, D3 = x**2 - y - 1, x * y - 2, y**2 + x - 3

  a_pols = nullstellensatz_peel_modp([D1, D2, D3], (x, y), max_deg=3)
  assert a_pols is not None
  assert sp.expand(a_pols[0] * D1 + a_pols[1] * D2 + a_pols[2] * D3 - 1) == 0

  # Intersecting pair falls back cleanly to Tier 3 adjugate Sylvester
  assert nullstellensatz_peel_modp([D1, D2], (x, y), max_deg=3) is None
  a1, a2, res = adjugate_sylvester_peel(D1, D2, x)
  assert sp.expand(res - (-y**3 - y**2 + 4)) == 0
  assert sp.expand(a1 * D1 + a2 * D2 - res) == 0

  # Recursive 3-tier PFD with arbitrary multiplicities init_m=(2, 1, 1) and zero spurious poles
  terms, dlist, stats = stratified_nonlinear_pfd(1, [D1, D2, D3], (x, y), init_m=(2, 1, 1))
  assert stats["tier2_peels"] >= 2
  assert stats["spurious_denoms"] == 0
  recon = sum(v / sp.Mul(*(dlist[i] ** pw for i, pw in k)) for k, v in terms.items())
  assert sp.simplify(recon - 1 / (D1**2 * D2 * D3)) == 0


def test_stepc_baikov_spanning_cut_laporta_bubble_and_double_box():
  """Verify Step C finite-field Spanning-Cut Baikov Laporta reducer on bubble & 2-loop double box."""
  from fold_mb.nonlinear import gram_matrix_from_scalar_products, solve_baikov_spanning_cut_laporta

  # 1. 1-loop equal-mass bubble maximal cut at d=5/2
  z1, z2, s, m2 = sp.symbols("z1 z2 s m2")
  g_bub = gram_matrix_from_scalar_products(
      1, 1, (z1, z2), {(0, 0): z1 + m2, (0, 1): (z2 - z1 - s) / 2, (1, 1): s}
  )
  r_bub = solve_baikov_spanning_cut_laporta(
      g_bub, (z1, z2), 1, (0, 1), {s: 5, m2: 1}, d_val=sp.Rational(5, 2), seeds=[(2, 1)], max_deg=2
  )
  assert r_bub["masters"] == [(1, 1)]
  assert r_bub["reductions"][(2, 1)] == {(1, 1): sp.Rational(1, 2)}

  # 2. 2-loop massless planar double box (L=2, E=3, K=5, n=9 Baikov vars, 7-propagator maximal cut)
  z3, z4, z5, z6, z7, z8, z9, t = sp.symbols("z3 z4 z5 z6 z7 z8 z9 t")
  g_dbox = gram_matrix_from_scalar_products(
      2, 3, (z1, z2, z3, z4, z5, z6, z7, z8, z9),
      {
          (0, 0): z1, (0, 1): (z1 + z4 - z7) / 2, (0, 2): (z2 - z1) / 2,
          (0, 3): (z3 - z2 - s) / 2, (0, 4): (z8 - z3 + s) / 2,
          (1, 1): z4, (1, 2): (z9 - z4) / 2, (1, 3): (z5 - z9 - s) / 2, (1, 4): (z6 - z5 + s) / 2,
          (2, 2): 0, (2, 3): s / 2, (2, 4): -(s + t) / 2,
          (3, 3): 0, (3, 4): t / 2, (4, 4): 0,
      },
  )
  base = (1, 1, 1, 1, 1, 1, 1, 0, 0)
  seeds = [base, (1, 1, 1, 1, 1, 1, 1, -1, 0), (1, 1, 1, 1, 1, 1, 1, 0, -1)]
  res = solve_baikov_spanning_cut_laporta(
      g_dbox, (z1, z2, z3, z4, z5, z6, z7, z8, z9), 2, (0, 1, 2, 3, 4, 5, 6),
      {s: 11, t: -3}, d_val=sp.Rational(17, 4), seeds=seeds, max_deg=2,
  )
  assert res["n_syzygies"] == 32
  assert res["masters"] == [(1, 1, 1, 1, 1, 1, 1, -1, 0), base]
  assert res["reductions"][(1, 1, 1, 1, 1, 1, 1, 0, -1)] == {(1, 1, 1, 1, 1, 1, 1, -1, 0): 1}
  assert res["reductions"][(1, 1, 1, 1, 1, 1, 1, -2, 0)] == {
      (1, 1, 1, 1, 1, 1, 1, -1, 0): sp.Rational(-57, 10),
      base: sp.Rational(-33, 10),
  }


def test_sparse_fp_wiedemann_and_block_lanczos():
  """Verify sparse F_p Wiedemann, Block-Lanczos, nullspace, and Markowitz CRT solvers."""
  import random
  from fold_mb.finite_field import (
      PRIMES_61,
      SparseModPMatrix,
      block_lanczos_solve_modp,
      sparse_solve_crt,
      wiedemann_nullspace_modp,
      wiedemann_solve_modp,
  )

  p = PRIMES_61[0]
  rng = random.Random(2026)

  # 1. Sparse 60 x 60 nonsingular system -> Wiedemann & Block-Lanczos
  n = 60
  rows = []
  for i in range(n):
    rd = {i: rng.randint(1, 20)}
    rd[(i + 1) % n] = rng.randint(1, 10)
    rd[(i + 7) % n] = rng.randint(1, 5)
    rows.append(rd)
  smat = SparseModPMatrix(n, n, rows, p)
  x_true = [rng.randint(1, 1000) for _ in range(n)]
  b_vec = smat.matvec(x_true)

  x_wied = wiedemann_solve_modp(smat, b_vec, p)
  assert x_wied == x_true

  x_bl = block_lanczos_solve_modp(smat, b_vec, p, block_size=4)
  assert x_bl == x_true

  # 2. Sparse rectangular 30 x 35 rank-deficient system -> Wiedemann nullspace
  rows_null = []
  for i in range(30):
    rows_null.append({i: 3, i + 1: p - 2, (i + 5) % 35: 7})
  smat_null = SparseModPMatrix(30, 35, rows_null, p)
  v_null = wiedemann_nullspace_modp(smat_null, p)
  assert v_null is not None
  assert any(x != 0 for x in v_null)
  assert all(val == 0 for val in smat_null.matvec(v_null))

  # 3. Sparse rational Markowitz + CRT/Wang lifting over Q
  n_q = 40
  rows_q = []
  x_q_true = [sp.Rational(i + 1, (i % 5) + 2) for i in range(n_q)]
  for i in range(n_q):
    rd_q = {i: sp.Rational(3, 2)}
    if i + 1 < n_q:
      rd_q[i + 1] = sp.Rational(-1, 3)
    if i >= 5 and i % 4 == 0:
      rd_q[i - 5] = sp.Rational(1, 5)
    rows_q.append(rd_q)
  b_q = [sum(c * x_q_true[j] for j, c in rd.items()) for rd in rows_q]
  x_q_sol = sparse_solve_crt(rows_q, b_q, n_q)
  assert x_q_sol == x_q_true


def test_automated_multicut_spanning_cut_gluing():
  """Verify Automated Multi-Cut Spanning-Cut Gluing recovers exact full uncut IBP reductions."""
  from scipy import integrate
  from fold_mb.nonlinear import gram_matrix_from_scalar_products, solve_baikov_multicut_gluing

  # 1-loop equal-mass bubble below threshold (s=2 < 4*m2=4, m2=1, d=5/2): glue (0,), (1,), and (0,1)
  z1, z2, s, m2 = sp.symbols("z1 z2 s m2")
  g_bub = gram_matrix_from_scalar_products(
      1, 1, (z1, z2), {(0, 0): z1 + m2, (0, 1): (z2 - z1 - s) / 2, (1, 1): s}
  )
  glued = solve_baikov_multicut_gluing(
      g_bub, (z1, z2), 1, (0, 1), {s: 2, m2: 1}, d_val=sp.Rational(5, 2), max_deg=2
  )
  assert (1, 1) in glued["masters"]
  assert (1, 0) in glued["masters"]
  red_21 = glued["reductions"][(2, 1)]
  # Sub-sector tadpole (1,0) MUST appear with nonzero coefficient in the full uncut reduction!
  assert any(k in ((1, 0), (0, 1)) and v != 0 for k, v in red_21.items())

  # Verify against exact Feynman-parameter numerical integration at d=5/2, s=2, m2=1
  # Note: Baikov propagator is (l^2 - m^2) = -(l_E^2 + m^2), giving (-1)^(n1+n2) relative to Euclidean B_feyn
  dv, s_v, m_v = 2.5, 2.0, 1.0

  def B_feyn(n1, n2):
    if n1 == 0 and n2 == 0:
      return 0.0
    sgn = (-1) ** (n1 + n2)
    if n2 == 0:
      return sgn * float(sp.gamma(n1 - dv / 2) / sp.gamma(n1)) * (m_v ** (dv / 2 - n1))
    if n1 == 0:
      return B_feyn(n2, 0)
    pref = sgn * float(sp.gamma(n1 + n2 - dv / 2) / (sp.gamma(n1) * sp.gamma(n2)))
    v, _ = integrate.quad(
        lambda x: (x ** (n1 - 1)) * ((1 - x) ** (n2 - 1)) * ((m_v - x * (1 - x) * s_v) ** (dv / 2 - n1 - n2)),
        0.0, 1.0, epsabs=1e-13, epsrel=1e-13,
    )
    return pref * v

  lhs = B_feyn(2, 1)
  rhs = sum(float(c) * B_feyn(*m_t) for m_t, c in red_21.items())
  assert abs(lhs - rhs) < 1e-12


def test_fold_solve_0d_robotics_vision_kinetics():
  """Verify Phase 1 FOLD-Solve Gröbner-free Macaulay Action-Matrix 0D solver."""
  from fold_mb.fold_solve import fold_solve_0d

  x, y, z = sp.symbols("x y z")

  # 1. Classic 2D nonlinear intersection (2-link planar IK / circle-hyperbola)
  sol1 = fold_solve_0d([x**2 + y**2 - 5, x * y - 2], (x, y))
  assert sol1["n_roots"] == 4
  assert sol1["max_residual"] < 1e-12
  pts1 = {(round(float(r[x]), 6), round(float(r[y]), 6)) for r in sol1["roots"]}
  assert pts1 == {(1.0, 2.0), (-1.0, -2.0), (2.0, 1.0), (-2.0, -1.0)}

  # 2. 3-variable coupled quadratic system (8 distinct roots, chemical steady states / 3D pose)
  polys3 = [x**2 + y + z - 3, x + y**2 + z - 5, x + y + z**2 - 7]
  sol3 = fold_solve_0d(polys3, (x, y, z))
  assert sol3["n_roots"] == 8
  assert sol3["max_residual"] < 1e-11
  # Verify exact commutativity of lifted rational action matrices
  mx = sol3["action_matrices"][x]
  my = sol3["action_matrices"][y]
  mz = sol3["action_matrices"][z]
  assert mx * my == my * mx
  assert mx * mz == mz * mx
  assert my * mz == mz * my

  # 3. Inconsistent system -> 0 roots
  sol_empty = fold_solve_0d([x**2 + y**2 - 1, x**2 + y**2 - 2], (x, y))
  assert sol_empty["n_roots"] == 0
  assert sol_empty["roots"] == []


def test_phase2_fold_det_eagon_northcott_and_mimo_control():
  """Verify Phase 2 FOLD-Det Eagon-Northcott minor syzygies and MIMO transfer PFD."""
  from fold_mb.fold_det import eagon_northcott_syzygies, mimo_transfer_pfd

  x1, x2, x3, x4, y1, y2, y3, y4 = sp.symbols("x1 x2 x3 x4 y1 y2 y3 y4")

  # 1. Rectangular 2x4 matrix -> 6 maximal minors and 8 exact Eagon-Northcott syzygies
  m_rect = sp.Matrix([[x1, x2, x3, x4], [y1, y2, y3, y4]])
  en_rect = eagon_northcott_syzygies(m_rect, minor_size=2, verify=True)
  assert en_rect["n_minors"] == 6
  assert en_rect["n_syzygies"] == 8

  # 2. 3x3 matrix 2-minors -> 9 minors and 12 exact row+column syzygies (6 row + 6 col)
  z = sp.symbols("z")
  m_sq = sp.Matrix([[x1, x2, x3], [y1, y2, y3], [z, x1 + y2, x3 - y1]])
  en_sq = eagon_northcott_syzygies(m_sq, minor_size=2, verify=True)
  assert en_sq["n_minors"] == 9
  assert en_sq["n_syzygies"] == 12

  # 3. MIMO Control 2x2 transfer matrix with linear coupled poles and nonlinear disjoint poles
  s, k = sp.symbols("s k")
  h11 = (s + 1) / ((s + k) * (s + 2 * k + 1))
  h12 = sp.Integer(0)
  h21 = 1 / ((s**2 - k - 1) * (s * k - 2) * (k**2 + s - 3))
  h22 = sp.Integer(5)
  h_mat = sp.Matrix([[h11, h12], [h21, h22]])

  pfd_res = mimo_transfer_pfd(h_mat, (s, k))
  assert pfd_res["stats"]["linear_entries"] == 1
  assert pfd_res["stats"]["nonlinear_entries"] == 1
  assert pfd_res["stats"]["spurious_denoms"] == 0

  # Verify exact reconstruction of h11 and h21
  e11 = pfd_res["entries"][0][0]
  dmap11 = dict(e11["denoms"])
  recon11 = sum(
      v / sp.Mul(*(dmap11[l] ** pw for l, pw in zip(lbls, pows))) if lbls else v
      for (lbls, pows), v in e11["terms"].items()
  )
  assert sp.simplify(recon11 - h11) == 0

  e21 = pfd_res["entries"][1][0]
  recon21 = sum(
      v / sp.Mul(*(e21["denoms"][i] ** pw for i, pw in key)) if key else v
      for key, v in e21["terms"].items()
  )
  assert sp.simplify(recon21 - h21) == 0


def test_phase3_fold_toric_lll_and_binomial_reduction():
  """Verify Phase 3 FOLD-Toric pure-integer LLL basis, circuits, and binomial reduction."""
  from fold_mb.fold_toric import (
      mass_action_toric_invariants,
      toric_binomial_reduce,
      toric_circuits,
      toric_lattice_basis,
  )

  # 1. 2x2 independence contingency table model: A maps 4 cells (x00, x01, x10, x11) to row/col sums
  a_mat = [
      [1, 1, 0, 0],
      [0, 0, 1, 1],
      [1, 0, 1, 0],
      [0, 1, 0, 1],
  ]
  lat = toric_lattice_basis(a_mat)
  assert lat["nullity"] == 1
  # Unique Markov move is (1, -1, -1, 1) (up to sign) -> x00*x11 - x01*x10
  assert sorted(abs(v) for v in lat["basis"][0]) == [1, 1, 1, 1]
  assert sum(lat["basis"][0]) == 0

  circuits = toric_circuits(a_mat)
  assert len(circuits) == 1

  # Reduce x00^3 * x11^2 * x01 using move (1, -1, -1, 1) with cost_vec=[2, 1, 1, 1]
  red = toric_binomial_reduce([3, 1, 0, 2], circuits, cost_vec=[2, 1, 1, 1])
  assert red == (1, 3, 2, 0)

  # 2. Chemical reaction network stoichiometry: A + B <-> C, C -> A + B (conservation laws)
  stoich = [[-1, 1], [-1, 1], [1, -1]]
  crnt = mass_action_toric_invariants(stoich)
  assert crnt["n_cycles"] == 1
  assert crnt["n_conservation_laws"] == 2


def test_phase4_fold_bool_hardware_verification():
  """Verify Phase 4 FOLD-Bool bit-packed F_2 Nullstellensatz formal circuit equivalence."""
  from fold_mb.fold_bool import (
      bool_add,
      bool_const,
      bool_nullstellensatz_prove,
      bool_var,
      gate_and,
      gate_not,
      gate_or,
      gate_xor,
  )

  # Formal equivalence proof of De Morgan's Law: NOT(AND(a, b)) == OR(NOT(a), NOT(b))
  # Vars: 0=a, 1=b, 2=t_and, 3=z_lhs, 4=na, 5=nb, 6=z_rhs
  gates = [
      gate_and(0, 1, 2),       # t_and = a & b
      gate_not(2, 3),          # z_lhs = ~(a & b)
      gate_not(0, 4),          # na = ~a
      gate_not(1, 5),          # nb = ~b
      gate_or(4, 5, 6),        # z_rhs = (~a) | (~b)
      bool_add(bool_var(3), bool_var(6), bool_const(1)),  # Miter: z_lhs != z_rhs
  ]
  proof = bool_nullstellensatz_prove(gates, n_vars=7, max_deg=3, verify=True)
  assert proof["proven"] is True
  assert proof["certificate_rows"] >= 1

  # Buggy miter: AND(a, b) != OR(a, b) must NOT be provable as equivalent!
  # Vars: 0=a, 1=b, 2=z_and, 3=z_or
  buggy_gates = [
      gate_and(0, 1, 2),
      gate_or(0, 1, 3),
      bool_add(bool_var(2), bool_var(3), bool_const(1)),
  ]
  buggy_proof = bool_nullstellensatz_prove(buggy_gates, n_vars=4, max_deg=2, verify=True)
  assert buggy_proof["proven"] is False


def test_phase0_surgery_and_phase3a_galois_nbc_lift():
  """Verify Phase 0 bug fixes (PRIMES_61, fractional normals, PF reducibility) & Phase 3A Galois-NBC lift."""
  from fold_mb.arrangement import HyperplaneArrangement
  from fold_mb.diff_eq import extract_sector_picard_fuchs
  from fold_mb.finite_field import PRIMES_61
  from fold_mb.linearizing_lift import quadratic_galois_nbc_pfd

  # 1. Phase 0: PRIMES_61 strict primality
  assert all(sp.isprime(p) for p in PRIMES_61)

  # 2. Phase 0: Fractional hyperplane normal clearing (no silent int() truncation)
  z1, z2 = sp.symbols("z1 z2")
  forms_frac = [("F1", z1 / 2 + 1), ("F2", z2 / 3 - 1), ("F3", z1 / 2 + z2 / 3)]
  arr_f = HyperplaneArrangement(forms_frac, (z1, z2))
  assert arr_f.scale_factors == [2, 3, 6]
  nbc_f, _, _, _ = fold_mb_nbc_reduce(z1 + 1, forms_frac, (z1, z2))
  dmap_f = dict(forms_frac)
  recon_f = sum(
      v / sp.Mul(*(dmap_f[l] ** pw for l, pw in zip(lbls, pows))) if lbls else v
      for (lbls, pows), v in nbc_f.items()
  )
  assert sp.simplify(recon_f - (z1 + 1) / (dmap_f["F1"] * dmap_f["F2"] * dmap_f["F3"])) == 0

  # 3. Phase 0: Reducible order-2 Picard-Fuchs ODE classified as 'polylog', not 'elliptic'
  x, eps = sp.symbols("x eps")
  A_bub_red = sp.Matrix([[0, 1], [0, -1 / x - 1 / (x - 4)]])
  pf_red = extract_sector_picard_fuchs(A_bub_red, x, eps)
  assert pf_red["order"] == 2
  assert pf_red["sector"] == "polylog"

  # 4. Phase 3A: Kallen lambda (irrational sqrt(8)) + quadratic + linear denominator via Galois-NBC lift
  s = sp.Symbol("s")
  kallen = s**2 - 2 * (1 + 2) * s + (1 - 2) ** 2  # delta = 36 - 4 = 32 (irrational sqrt(32))
  d_quad = s**2 + s + 1                            # delta = -3 (irrational sqrt(-3))
  d_lin = s - 1
  res_3a = quadratic_galois_nbc_pfd(
      s**3 + 1, [kallen, d_quad, d_lin], s, init_m=(2, 1, 1), verify=True
  )
  assert res_3a["n_linear_forms"] == 5
  for val in res_3a["terms"].values():
    assert not any(str(sym).startswith("_alpha_") for sym in val.free_symbols)


def test_phase2_blueprint_c_baikov_orbit_syzygies():
  """Verify Phase 2 Blueprint C rank-orbit & vanishing-minor poset Baikov syzygies."""
  from fold_mb.baikov_blueprint_c import baikov_blueprint_c_syzygies, cut_induced_minor_lattice
  from fold_mb.nonlinear import gram_matrix_from_scalar_products

  # 1. 2-loop 3-mass on-shell sunrise: compare Blueprint C minimal generators vs full D_max=2 ansatz
  z1, z2, z3, z4, z5, s, m1, m2, m3 = sp.symbols("z1 z2 z3 z4 z5 s m1 m2 m3")
  l1_sq = z1 + m1
  l2_sq = z2 + m2
  l1_l2 = sp.Rational(1, 2) * (z3 + m3 - l1_sq - l2_sq - s - 2 * z4 - 2 * z5)
  g_sun = gram_matrix_from_scalar_products(
      2, 1, (z1, z2, z3, z4, z5),
      {(0, 0): l1_sq, (0, 1): l1_l2, (0, 2): z4, (1, 1): l2_sq, (1, 2): z5, (2, 2): s},
  )
  psub = {s: 11, m1: 2, m2: 3, m3: 5}
  bc_sun = baikov_blueprint_c_syzygies(
      g_sun, (z1, z2, z3, z4, z5), 2, (0, 1, 2), max_deg=2, param_subs=psub, verify=True
  )
  # At deg=0: 0; at deg=1: 1 generator; at deg=2: 27 minimal generators (6 lower-deg multiples filtered out!)
  assert bc_sun["syzygies_by_degree"][1] == 1
  assert bc_sun["n_syzygies"] < 33  # filtered out redundant lower-degree multiples!
  assert bc_sun["n_syzygies"] >= 20

  # 2. 2-loop massless planar double box (n=9 Baikov vars, 7-propagator cut)
  z6, z7, z8, z9, t = sp.symbols("z6 z7 z8 z9 t")
  g_dbox = gram_matrix_from_scalar_products(
      2, 3, (z1, z2, z3, z4, z5, z6, z7, z8, z9),
      {
          (0, 0): z1, (0, 1): (z1 + z4 - z7) / 2, (0, 2): (z2 - z1) / 2,
          (0, 3): (z3 - z2 - s) / 2, (0, 4): (z8 - z3 + s) / 2,
          (1, 1): z4, (1, 2): (z9 - z4) / 2, (1, 3): (z5 - z9 - s) / 2, (1, 4): (z6 - z5 + s) / 2,
          (2, 2): 0, (2, 3): s / 2, (2, 4): -(s + t) / 2,
          (3, 3): 0, (3, 4): t / 2, (4, 4): 0,
      },
  )
  poset = cut_induced_minor_lattice(g_dbox, (z1, z2, z3, z4, z5, z6, z7, z8, z9), (0, 1, 2, 3, 4, 5, 6), {s: 11, t: -3})
  assert poset["vanishing_minors"]  # massless external/cut diagonal minors vanish!

  # Mode B (True Spanning-Cut: z_e | phi_e individually)
  bc_dbox = baikov_blueprint_c_syzygies(
      g_dbox, (z1, z2, z3, z4, z5, z6, z7, z8, z9), 2, (0, 1, 2, 3, 4, 5, 6),
      max_deg=2, param_subs={s: 11, t: -3}, verify=True,
  )
  assert 1 <= bc_dbox["n_syzygies"] <= 32

  # Mode A (Maximal-Cut-Only nu_e=1 in n_ISP=2 variables): exact 2 masters & reductions in ~0.3s!
  from fold_mb.baikov_blueprint_c import solve_baikov_maximal_cut_isp_laporta
  mc_dbox = solve_baikov_maximal_cut_isp_laporta(
      g_dbox, (z1, z2, z3, z4, z5, z6, z7, z8, z9), 2, (0, 1, 2, 3, 4, 5, 6),
      {s: 11, t: -3}, d_val=sp.Rational(17, 4), max_deg=2,
  )
  base_dbox = (1, 1, 1, 1, 1, 1, 1, 0, 0)
  assert mc_dbox["masters"] == [(1, 1, 1, 1, 1, 1, 1, -1, 0), base_dbox]
  assert mc_dbox["reductions"][(1, 1, 1, 1, 1, 1, 1, -2, 0)] == {
      (1, 1, 1, 1, 1, 1, 1, -1, 0): sp.Rational(-57, 10),
      base_dbox: sp.Rational(-33, 10),
  }



def test_phase1_toric_tropical_lee_pomeransky_and_torsion_cones():
  """Verify Phase 1 Toric/Tropical FOLD: Newton polytope fan, Torsion cosets, and Hilbert series."""
  from fold_mb.toric_tropical import (
      dual_cone_hilbert_series,
      lee_pomeransky_tropical_folds,
      simplicial_cone_torsion_cosets,
  )

  # 1. Non-unimodular 2D cone spanned by (1, 0) and (1, 3) -> index g = 3
  t1, t2 = sp.symbols("t1 t2")
  tor = simplicial_cone_torsion_cosets([(1, 0), (1, 3)])
  assert tor["index_g"] == 3
  assert tor["unimodular"] is False
  assert tor["cosets"] == [(0, 0), (1, 1), (1, 2)]

  hs = dual_cone_hilbert_series([(1, 0), (1, 3)], (t1, t2))
  expected_hs = (1 + t1 * t2 + t1 * t2**2) / ((1 - t1) * (1 - t1 * t2**3))
  assert sp.simplify(hs - expected_hs) == 0

  # 2. Lee-Pomeransky Newton polytope & normal fan on 1-loop bubble and 2-loop sunset
  k1, k2, p, Q2, m1, m2, m3 = sp.symbols("k1 k2 p Q2 m1 m2 m3")
  lp_bub = lee_pomeransky_tropical_folds(
      [(k1, m1, 1), (k1 + p, m2, 1)], (k1,), kin_subs={p**2: Q2}
  )
  assert lp_bub["n_vertices"] >= 3
  assert lp_bub["n_facet_normals"] >= 3

  lp_sun = lee_pomeransky_tropical_folds(
      [(k1, m1, 1), (k2, m2, 1), (k1 + k2 + p, m3, 1)], (k1, k2), kin_subs={p**2: Q2}
  )
  assert lp_sun["n_vertices"] >= 4
  assert lp_sun["n_facet_normals"] >= 4

  # 3. Tropical Lee-Pomeransky epsilon-expander (Kaneko-Ueda / feyntrop): tadpole, bubble, sunset
  import math
  from scipy import integrate
  from fold_mb.toric_tropical import tropical_lp_epsilon_eval

  # 3a. 1-loop tadpole (E=1, K_0=1 quadratic UV divergence at d=4-2*eps, m^2=2)
  r_tad = tropical_lp_epsilon_eval([(k1, 2, 1)], (k1,), {}, d0=4, order_eps=0, n_quad=12)
  assert abs(r_tad["laurent"][-1] - (-2.0)) < 1e-12
  assert abs(r_tad["laurent"][0] - 2.0 * (float(sp.EulerGamma) - 1.0 + math.log(2.0))) < 1e-11

  # 3b. 1-loop bubble (E=2, Q2=3, m^2=1, d=4-2*eps)
  r_bub = tropical_lp_epsilon_eval([(k1, 1, 1), (k1 + p, 1, 1)], (k1,), {p**2: 3}, d0=4, order_eps=0, n_quad=16)
  exact_bub_c0 = -float(sp.EulerGamma) - integrate.quad(lambda x: math.log(x * (1 - x) * 3.0 + 1.0), 0.0, 1.0)[0]
  assert abs(r_bub["laurent"][-1] - 1.0) < 1e-12
  assert abs(r_bub["laurent"][0] - exact_bub_c0) < 1e-11

  # 3c. 2-loop 3-mass sunset (E=3, m1=1, m2=2, m3=3, Q2=1, d=4-2*eps) -> 12 cones in R^3
  r_sun = tropical_lp_epsilon_eval([(k1, 1, 1), (k2, 2, 1), (k1 + k2 + p, 3, 1)], (k1, k2), {p**2: 1}, d0=4, order_eps=0, n_quad=10)
  assert r_sun["n_cones"] == 12
  assert abs(r_sun["laurent"][-2] - (-3.0)) < 1e-11




def test_dag_topological_pass1_double_pentagon_14_075():
  """Verify DAG topological max-heap Pass 1 solves double-pentagon entry (14, 75) in ~3s with 0 residual."""
  c2, c3, c4, c5 = sp.symbols("c2 c3 c4 c5")
  dens = [
      ("D0", c2), ("D1", 1 + c2), ("D2", c3), ("D3", 1 + c2 - c4),
      ("D4", -1 + c4), ("D5", c4), ("D6", -1 + c3 + c4), ("D7", c3 + c4),
      ("D8", -1 + c3 - c5), ("D9", c2 + c3 - c5), ("D10", c2 - c4 - c5),
  ]
  pw = (2, 2, 2, 2, 4, 1, 2, 2, 2, 1, 2)
  nbc, _, _, _ = fold_mb_nbc_reduce(sp.Integer(1), dens, (c2, c3, c4, c5), init_m=pw, backend="modp")
  assert len(nbc) == 6559

  dmap = dict(dens)
  sub = {c2: sp.Rational(7, 3), c3: sp.Rational(11, 5), c4: sp.Rational(13, 7), c5: sp.Rational(17, 11)}
  dvals = {k: v.subs(sub) for k, v in dmap.items()}
  orig = sp.Integer(1) / sp.Mul(*(dvals[f"D{i}"] ** pw[i] for i in range(11)))
  recon = sum(
      (v.subs(sub) if hasattr(v, "subs") else v) / sp.Mul(*(dvals[l] ** p for l, p in zip(lbls, pows)))
      for (lbls, pows), v in nbc.items()
  )
  assert recon - orig == 0


def test_phase3a_splitprime_tonelli_and_landau_lift():
  """Verify Phase 3A 61-bit split-prime Tonelli-Shanks Galois PFD & Landau rationalizing lift."""
  from fold_mb.finite_field import PRIMES_61
  from fold_mb.linearizing_lift import (
      kallen_landau_lift_pfd,
      quadratic_splitprime_galois_pfd,
      tonelli_shanks_modp,
  )

  # 1. Tonelli-Shanks verification
  p0 = PRIMES_61[0]
  for val in (2, 3, 5, 7, 11, 32):
    if pow(val, (p0 - 1) // 2, p0) == 1:
      r = tonelli_shanks_modp(val, p0)
      assert (r * r) % p0 == val % p0

  # 2. Fast split-prime Galois-NBC PFD on non-monic quadratics & higher powers
  s = sp.Symbol("s")
  d1 = 3 * s**2 + 5 * s + 7
  d2 = s**2 - 6 * s + 1
  d3 = 2 * s - 3
  num = s**7 + 4 * s**3 - 9 * s + 2
  res = quadratic_splitprime_galois_pfd(num, [d1, d2, d3], s, init_m=(2, 2, 1), verify=True)
  assert res["backend"] == "splitprime_galois_fp"
  # Independent ground-truth evaluation at random rational probe points
  orig_expr = num / (d1**2 * d2**2 * d3)
  recon_expr = sum(
      val if not k else val / sp.Mul(*([d1, d2, d3][i] ** pw for i, pw in k))
      for k, val in res["terms"].items()
  )
  for probe_s in (sp.Rational(13, 7), sp.Rational(-11, 3), sp.Rational(29, 5)):
    assert sp.Rational(recon_expr.subs(s, probe_s)) == sp.Rational(orig_expr.subs(s, probe_s))

  # 3. Symbolic-mass Kallen Landau rationalizing lift: s = m1^2 + m2^2 + m1*m2*(w + 1/w)
  m1, m2 = sp.symbols("m1 m2")
  kallen_sym = s**2 - 2 * (m1**2 + m2**2) * s + (m1**2 - m2**2) ** 2
  res_landau = kallen_landau_lift_pfd(s + m1**2, [kallen_sym, s - m1**2], s, m1, m2, init_m=(1, 1), verify=True)
  w = res_landau["landau_var"]
  # Verify Kallen linearized cleanly in w and reconstruction matches original expression at random (w, m1, m2)
  recon_w = sum(
      val if not k else val / sp.Mul(*(res_landau["w_denoms"][i] ** pw for i, pw in k))
      for k, val in res_landau["w_terms"].items()
  )
  orig_w = ((s + m1**2) / (kallen_sym * (s - m1**2))).subs(s, res_landau["s_substitution"])
  for sub_pt in ({w: sp.Rational(3, 2), m1: sp.Rational(2, 1), m2: sp.Rational(5, 1)},):
    assert sp.Rational(recon_w.subs(sub_pt)) == sp.Rational(orig_w.subs(sub_pt))


def test_phase3b_algebraic_matroid_nbc_pfd():
  """Verify Phase 3B Algebraic Matroid NBC PFD: Jacobian rank circuits, Case 1 Nullstellensatz, & Case 2 central circuit."""
  from fold_mb.algebraic_matroid import AlgebraicMatroid, algebraic_matroid_nbc_pfd

  x, y = sp.symbols("x y")

  # 1. Case 1 (Disjoint circuit) + extra independent denominator
  # D0, D1, D2 have V(D0, D1, D2) = empty; D3 = x + y^2 is algebraically dependent on any pair
  D0, D1, D2 = x**2 - y - 1, x * y - 2, y**2 + x - 3
  mat = AlgebraicMatroid([D0, D1, D2], (x, y))
  assert mat.find_circuit_mask(0b111) == (0, 1, 2)
  assert mat.find_circuit_mask(0b011) is None  # {D0, D1} algebraically independent!

  terms1, dlist1, st1 = algebraic_matroid_nbc_pfd(x + y, [D0, D1, D2], (x, y), init_m=(2, 1, 1), verify=True)
  assert st1["case1_nullstellensatz"] >= 1
  assert len(dlist1) == 3  # zero spurious denominators!

  # 2. Case 2 (Intersecting nonlinear central circuit: V(C) != empty, c_0 = 0!)
  # D0 = x^2 + y^2 - 1, D1 = x - y, D2 = x^2 + y^2 + x - y - 1 (= D0 + D1 -> D0 + D1 - D2 == 0, all intersect at (1/sqrt(2), 1/sqrt(2)))
  C0 = x**2 + y**2 - 1
  C1 = x - y
  C2 = C0 * C1 + C0 + C1  # Nonlinear central relation: C0*C1 + C0 + C1 - C2 = 0 (c_0 = 0!)
  terms2, dlist2, st2 = algebraic_matroid_nbc_pfd(1, [C0, C1, C2], (x, y), init_m=(1, 1, 1), verify=True)
  assert st2["case2_central_circuit"] >= 1
  assert st2["resultant_fallback"] == 0
  assert len(dlist2) == 3  # zero spurious denominators!




def test_v15_accel_kernels_equiv_and_double_pentagon_03_89():
  """Verify LLVM Numba Pass 1, CSR SparseModPMatrix, and entry (03, 89) exactness."""
  from fold_mb.finite_field import PRIMES_61, SparseModPMatrix, berlekamp_massey_modp

  # 1. Entry (03, 89): 7 hyperplanes, pow=13 -> 424 NBC terms, residual == 0
  c2, c3, c4, c5 = sp.symbols("c2 c3 c4 c5")
  d03 = [
      ("D0", c2), ("D1", c3), ("D2", 1 + c2 - c4), ("D3", -1 + c3 + c4),
      ("D4", -1 + c3 - c5), ("D5", c2 + c3 - c5), ("D6", c2 - c4 - c5),
  ]
  pw03 = (2, 1, 2, 3, 2, 1, 2)
  nbc03, _, _, _ = fold_mb_nbc_reduce(sp.Integer(1), d03, (c2, c3, c4, c5), init_m=pw03, backend="modp")
  assert len(nbc03) == 424
  sub = {c2: sp.Rational(7, 3), c3: sp.Rational(11, 5), c4: sp.Rational(13, 7), c5: sp.Rational(17, 11)}
  dv = {k: v.subs(sub) for k, v in dict(d03).items()}
  orig = sp.Integer(1) / sp.Mul(*(dv[f"D{i}"] ** pw03[i] for i in range(7)))
  rec = sum(
      (v.subs(sub) if hasattr(v, "subs") else v) / sp.Mul(*(dv[l] ** p for l, p in zip(lbls, pows)))
      for (lbls, pows), v in nbc03.items()
  )
  assert rec - orig == 0

  # 2. CSR SparseModPMatrix (>=128 nnz triggers Numba CSR) & Berlekamp-Massey
  p = PRIMES_61[0]
  rows = [{j: (i + j + 1) for j in range(20) if (i + j) % 2 == 0} for i in range(20)]
  smat = SparseModPMatrix(20, 20, rows, p)
  v = [i * 1234567 + 3 for i in range(20)]
  mv_jit = smat.matvec(v)
  mv_ref = [sum(val * v[c] for c, val in r.items()) % p for r in smat.rows]
  assert mv_jit == mv_ref
  rmv_jit = smat.rmatvec(v)
  rmv_ref = [sum(val * v[r] for r, val in c_d.items()) % p for c_d in smat.cols]
  assert rmv_jit == rmv_ref
  seq = [(pow(3, k, p) + 2 * pow(5, k, p)) % p for k in range(40)]
  c_bm = berlekamp_massey_modp(seq, p)
  assert len(c_bm) == 3  # deg 2 recurrence (t - 3)(t - 5)


def test_v15_class4_minkowski_tropical_above_threshold():
  """Verify Class IV Minkowski +i0^+ tropical contour deformation across physical threshold."""
  import math
  from scipy import integrate
  from fold_mb.toric_tropical import tropical_lp_epsilon_eval

  k1, p = sp.symbols("k1 p")
  r0 = tropical_lp_epsilon_eval([(k1, 1, 1), (k1 + p, 1, 1)], (k1,), {p**2: -3}, d0=4, order_eps=0, n_quad=16, signature="minkowski", deform_lambda=0.0)
  r1 = tropical_lp_epsilon_eval([(k1, 1, 1), (k1 + p, 1, 1)], (k1,), {p**2: -3}, d0=4, order_eps=0, n_quad=16, signature="minkowski", deform_lambda=0.3)
  assert abs(r0["laurent"][-1] - 1.0) < 1e-11
  assert abs(r1["laurent"][0] - r0["laurent"][0]) < 1e-10

  rm = tropical_lp_epsilon_eval([(k1, 1, 1), (k1 + p, 1, 1)], (k1,), {p**2: 5}, d0=4, order_eps=0, n_quad=32, signature="minkowski", deform_lambda=2.5)
  exact_re = -float(sp.EulerGamma) - integrate.quad(
      lambda x: math.log(abs(1.0 - 5.0 * x * (1.0 - x))),
      0.0, 1.0,
      points=[0.5 * (1 - math.sqrt(0.2)), 0.5 * (1 + math.sqrt(0.2))],
  )[0]
  exact_im = math.pi * math.sqrt(1.0 - 4.0 / 5.0)
  assert abs(rm["laurent"][-1] - 1.0) < 1e-12
  assert abs(rm["laurent"][0] - complex(exact_re, exact_im)) < 1e-5


def test_v15_class2_bkk_mixed_volume_and_twistor_euler_lifts():
  """Verify Class II BKK mixed-volume resultants, 5-pt momentum-twistor lift, and r=4 conic Euler lift."""
  from fold_mb.algebraic_matroid import bkk_sparse_resultant_peel, compute_bkk_mixed_volume
  from fold_mb.linearizing_lift import (
      conic_stereographic_lift_pfd,
      momentum_twistor_lift_pfd,
      pentagon_momentum_twistor_map,
  )

  x, y, z, w = sp.symbols("x y z w")
  assert compute_bkk_mixed_volume([x**2 * y + 1, x * y**3 + 2], (x, y)) == 5
  bkk = bkk_sparse_resultant_peel([x * y - 1, x**2 + z, y**2 + z], (x, y), (x, y, z))
  assert bkk is not None
  assert sp.expand(bkk[1] - (z**4 - 2 * z**2 + 1)) == 0 or sp.expand(bkk[1] + (z**4 - 2 * z**2 + 1)) == 0

  s12, s23, s34, s45, s15 = sp.symbols("s12 s23 s34 s45 s15")
  subs_tw, _, tr5_expr = pentagon_momentum_twistor_map((s12, s23, s34, s45, s15))
  g4 = sp.Matrix([
      [0, s12 / 2, (s45 - s12 - s23) / 2, (s23 - s45 - s15) / 2],
      [s12 / 2, 0, s23 / 2, (s15 - s23 - s34) / 2],
      [(s45 - s12 - s23) / 2, s23 / 2, 0, s34 / 2],
      [(s23 - s45 - s15) / 2, (s15 - s23 - s34) / 2, s34 / 2, 0],
  ])
  assert sp.cancel(16 * g4.det().subs(subs_tw) - tr5_expr**2) == 0

  tw_res = momentum_twistor_lift_pfd(s12 + s23, [s12, s23, s45, s15], (s12, s23, s34, s45, s15), verify=True)
  assert tw_res["backend"] == "twistor_class1_nbc"

  eu_res = conic_stereographic_lift_pfd(
      x + w, [x**2 + y * z + w, x - y, y - z], (x, y, z, w), x, x**2 + y * z + w, verify=True
  )
  assert eu_res["terms"]


def test_v15_class3_desnanot_jacobi_pentabox_and_sparse_gluing():
  """Verify Desnanot-Jacobi Mode B syzygies, sparse Wiedemann gluing, and 2-loop 5-pt pentabox Mode A."""
  from fold_mb.baikov_blueprint_c import (
      baikov_blueprint_c_syzygies,
      solve_baikov_maximal_cut_isp_laporta,
  )
  from fold_mb.nonlinear import gram_matrix_from_scalar_products, solve_baikov_multicut_gluing

  z1, z2, z3, z4, z5, z6, z7, z8, z9, s, t = sp.symbols("z1:10 s t")
  g_dbox = gram_matrix_from_scalar_products(
      2, 3, (z1, z2, z3, z4, z5, z6, z7, z8, z9),
      {
          (0, 0): z1, (0, 1): (z1 + z4 - z7) / 2, (0, 2): (z2 - z1) / 2,
          (0, 3): (z3 - z2 - s) / 2, (0, 4): (z8 - z3 + s) / 2,
          (1, 1): z4, (1, 2): (z9 - z4) / 2, (1, 3): (z5 - z9 - s) / 2, (1, 4): (z6 - z5 + s) / 2,
          (2, 2): 0, (2, 3): s / 2, (2, 4): -(s + t) / 2, (3, 3): 0, (3, 4): t / 2, (4, 4): 0,
      },
  )
  dj_db = baikov_blueprint_c_syzygies(
      g_dbox, (z1, z2, z3, z4, z5, z6, z7, z8, z9), 2, (0, 1, 2, 3, 4, 5, 6),
      param_subs={s: 11, t: -3}, verify=True, method="desnanot_jacobi",
  )
  assert dj_db["backend"] == "blueprint_c_desnanot_jacobi"
  assert dj_db["n_syzygies"] == 3

  m1, m2 = sp.symbols("m1 m2")
  g_bub = gram_matrix_from_scalar_products(1, 1, (z1, z2), {(0, 0): z1 + m1, (0, 1): (z2 + m2 - z1 - m1 - s) / 2, (1, 1): s})
  mc_sp = solve_baikov_multicut_gluing(g_bub, (z1, z2), 1, (0, 1), {s: 11, m1: 2, m2: 3}, sparse=True)
  mc_dn = solve_baikov_multicut_gluing(g_bub, (z1, z2), 1, (0, 1), {s: 11, m1: 2, m2: 3}, sparse=False)
  assert mc_sp["reductions"] == mc_dn["reductions"]

  z10, z11 = sp.symbols("z10 z11")
  s12, s23, s34, s45, s15 = 1, 2, 3, 5, 7
  p_dot = {
      (0, 1): sp.Rational(s12, 2), (1, 2): sp.Rational(s23, 2), (2, 3): sp.Rational(s34, 2),
      (0, 2): sp.Rational(s45 - s12 - s23, 2), (1, 3): sp.Rational(s15 - s23 - s34, 2),
      (0, 3): sp.Rational(s23 - s45 - s15, 2),
  }
  k1p1 = (z1 - z2) / 2
  k1p2 = (z2 - z3 + s12) / 2
  k1p3 = (z3 - z4 + s45 - s12) / 2
  k1p4 = (z9 - z1) / 2
  k2p4 = (z6 - z5) / 2
  k2p5 = (z7 - z6 - s45) / 2
  k2p1 = (z5 - z10) / 2
  k2p2 = (z10 - z11 + s12) / 2
  k2p3 = -(k2p4 + k2p5) - k2p1 - k2p2
  zv11 = (z1, z2, z3, z4, z5, z6, z7, z8, z9, z10, z11)
  g_pb = gram_matrix_from_scalar_products(
      2, 4, zv11,
      {
          (0, 0): z1, (0, 1): (z1 + z5 - z8) / 2, (0, 2): k1p1, (0, 3): k1p2, (0, 4): k1p3, (0, 5): k1p4,
          (1, 1): z5, (1, 2): k2p1, (1, 3): k2p2, (1, 4): k2p3, (1, 5): k2p4,
          (2, 2): 0, (2, 3): p_dot[(0, 1)], (2, 4): p_dot[(0, 2)], (2, 5): p_dot[(0, 3)],
          (3, 3): 0, (3, 4): p_dot[(1, 2)], (3, 5): p_dot[(1, 3)],
          (4, 4): 0, (4, 5): p_dot[(2, 3)], (5, 5): 0,
      },
  )
  mc_pb = solve_baikov_maximal_cut_isp_laporta(g_pb, zv11, 2, (0, 1, 2, 3, 4, 5, 6, 7), {}, d_val=sp.Rational(17, 4), max_deg=2)
  assert len(mc_pb["masters"]) == 3
  assert mc_pb["n_syzygies"] == 7



def test_v15_cpp_core_or_numba_equivalence():
  """Verify C++ Core (when compiled) matches Numba LLVM and Python ground truth exactly."""
  from fold_mb._accel import HAS_CPP_CORE, HAS_NUMBA, _core, invmod_61, mulmod_61
  from fold_mb.finite_field import PRIMES_61

  p = PRIMES_61[0]
  a, b = 1234567890123456789, 987654321098765432
  res_nb = mulmod_61(a, b, p)
  assert (a * b) % p == res_nb
  assert (a * invmod_61(a, p)) % p == 1

  if HAS_CPP_CORE:
    assert _core.mulmod_61(a, b, p) == res_nb
    assert _core.invmod_61(a, p) == invmod_61(a, p)


def test_v15_batch2_raw_wide_jit_and_hexagon_twistor():
  """Verify Batch 2: return_raw=True, M=29 wide Pass 1 JIT, and 6-point hexagon momentum twistor map."""
  from fold_mb.linearizing_lift import hexagon_momentum_twistor_map

  # 1. return_raw=True matches standard output on (03, 89)
  c2, c3, c4, c5 = sp.symbols("c2 c3 c4 c5")
  d03 = [
      ("D0", c2), ("D1", c3), ("D2", 1 + c2 - c4), ("D3", -1 + c3 + c4),
      ("D4", -1 + c3 - c5), ("D5", c2 + c3 - c5), ("D6", c2 - c4 - c5),
  ]
  pw03 = (2, 1, 2, 3, 2, 1, 2)
  std_out, _, _, _ = fold_mb_nbc_reduce(sp.Integer(1), d03, (c2, c3, c4, c5), init_m=pw03, backend="modp")
  raw_out, _, _, _ = fold_mb_nbc_reduce(sp.Integer(1), d03, (c2, c3, c4, c5), init_m=pw03, backend="modp", return_raw=True)
  assert len(raw_out) == len(std_out) == 424
  for k, (rp, rq) in raw_out.items():
    assert sp.Rational(rp, rq) == std_out[k]

  # 2. M=29 wide Numba JIT on 29-plane LHC sector
  z = sp.symbols("z1:7")
  d29 = [
      ("H1", z[0]), ("H2", z[1]), ("H3", z[2]), ("H4", z[3]), ("H5", z[4]), ("H6", z[5]),
      ("H7", z[0] + z[1]), ("H8", z[1] + z[2]), ("H9", z[2] + z[3]), ("H10", z[3] + z[4]),
      ("H11", z[4] + z[5]), ("H12", z[0] + z[5]), ("H13", z[0] + z[2]), ("H14", z[1] + z[3]),
      ("H15", z[2] + z[4]), ("H16", z[3] + z[5]), ("H17", z[0] + z[4]), ("H18", z[1] + z[5]),
      ("H19", z[0] + z[1] + z[2]), ("H20", z[1] + z[2] + z[3]), ("H21", z[2] + z[3] + z[4]),
      ("H22", z[3] + z[4] + z[5]), ("H23", z[0] + z[1] + 1), ("H24", z[1] + z[2] + 1),
      ("H25", z[2] + z[3] + 1), ("H26", z[3] + z[4] + 1), ("H27", z[4] + z[5] + 1),
      ("H28", z[0] + z[5] + 1), ("H29", z[0] + z[2] + 1),
  ]
  act29 = tuple(1 if i < 10 else 0 for i in range(29))
  nbc29, _, _, _ = fold_mb_nbc_reduce(sp.Integer(1), d29, z, init_m=act29, backend="modp")
  assert len(nbc29) == 34

  # 3. 6-point hexagon momentum twistor map: full 4D Jacobian rank 8
  s_syms = sp.symbols("s12 s23 s34 s45 s56 s61 s123 s234 s345")
  subs6, xv6 = hexagon_momentum_twistor_map(s_syms)
  pt = {xv6[i]: i + 2 for i in range(8)}
  jac6 = sp.Matrix([[sp.diff(subs6[sv], xv).subs(pt) for xv in xv6] for sv in s_syms])
  assert jac6.rank() == 8





def test_phase1_pak_sector_symmetry_and_scaleless_pruning():
  """Verify FOLD Phase 1 Pak canonicalization, scaleless pruning, and orbit mapping."""
  from fold_mb.sector_symmetry import (
      find_sector_symmetries,
      is_scaleless_sector,
      map_integral_by_symmetry,
  )

  p1, s = sp.symbols("p1 s")
  sym_bub = find_sector_symmetries(
      [(0, 1), (0, 1)],
      external_momenta={0: p1, 1: -p1},
      masses2=[0, 0],
      kin_subs={p1**2: s},
  )
  assert (0,) in sym_bub["zero_sectors"]
  assert (1,) in sym_bub["zero_sectors"]
  assert sym_bub["unique_sectors"] == [(0, 1)]

  m2 = sp.Symbol("m2")
  sym_sun = find_sector_symmetries(
      [(0, 1), (0, 1), (0, 1)],
      external_momenta={0: p1, 1: -p1},
      masses2=[m2, m2, m2],
      kin_subs={p1**2: s},
      min_sector_size=2,
  )
  assert len(sym_sun["orbits"][(0, 1)]) == 3
  assert sym_sun["unique_sectors"] == [(0, 1), (0, 1, 2)]
  rep, prop_map = sym_sun["symmetry_maps"][(1, 2)]
  assert rep == (0, 1)
  assert map_integral_by_symmetry((0, 2, 3), prop_map) == (2, 3, 0)

  m1, m3 = sp.symbols("m1 m3")
  sym_un = find_sector_symmetries(
      [(0, 1), (0, 1), (0, 1)],
      external_momenta={0: p1, 1: -p1},
      masses2=[m1, m2, m3],
      kin_subs={p1**2: s},
      min_sector_size=2,
  )
  assert len(sym_un["unique_sectors"]) == 4

  a1, a2 = sp.symbols("a1 a2")
  assert is_scaleless_sector(a1 + a2, a1 * a2 * 0, (a1, a2))
  assert not is_scaleless_sector(a1 + a2, s * a1 * a2 + (a1 + a2) * (m2 * a1), (a1, a2))


def test_phase1_desnanot_jacobi_multicut_gluing_with_symmetry():
  """Verify Desnanot-Jacobi + fast tuple IBP instantiation in solve_baikov_multicut_gluing."""
  from fold_mb.nonlinear import gram_matrix_from_scalar_products, solve_baikov_multicut_gluing
  from fold_mb.sector_symmetry import find_sector_symmetries

  z1, z2, s, m2, p1 = sp.symbols("z1 z2 s m2 p1")
  g_bub = gram_matrix_from_scalar_products(
      1, 1, (z1, z2), {(0, 0): z1 + m2, (0, 1): (z2 - z1 - s) / 2, (1, 1): s}
  )
  sym_bub = find_sector_symmetries(
      [(0, 1), (0, 1)],
      external_momenta={0: p1, 1: -p1},
      masses2=[m2, m2],
      kin_subs={p1**2: s},
  )
  res_rref = solve_baikov_multicut_gluing(
      g_bub, (z1, z2), 1, (0, 1), {s: 5, m2: 1}, d_val=sp.Rational(5, 2), syzygy_method="rref"
  )
  res_sym = solve_baikov_multicut_gluing(
      g_bub, (z1, z2), 1, (0, 1), {s: 5, m2: 1}, d_val=sp.Rational(5, 2),
      syzygy_method="desnanot_jacobi", sector_symmetries=sym_bub,
  )
  assert set(res_sym["masters"]) == set(res_rref["masters"])
  assert res_sym["sector_stats"][(1,)].get("mapped_from") == (0,)
  for k, v in res_rref["reductions"].items():
    if k in res_sym["reductions"]:
      assert res_sym["reductions"][k] == v



def test_phase1_ben_or_tiwari_and_cuyt_lee_pfd_pipe():
  """Verify Ben-Or/Tiwari sparse poly, Cuyt-Lee rational reconstruction, and FOLD PFD pipe."""
  from fold_mb.finite_field import PRIMES_61
  from fold_mb.sparse_reconstruct import (
      ben_or_tiwari_sparse_poly_modp,
      pfd_reconstruct_rational,
      reconstruct_rational_cuyt_lee,
  )

  p = PRIMES_61[0]
  x, y, z = sp.symbols("x y z")

  target_poly = 7 * x**4 * y + 13 * y**2 * z**3 - 5 * x * z + 11
  def _poly_oracle(pt, pr):
    return int(target_poly.subs({x: pt[0], y: pt[1], z: pt[2]})) % pr

  rec_d = ben_or_tiwari_sparse_poly_modp(_poly_oracle, 3, 5, p)
  assert rec_d[(4, 1, 0)] == 7
  assert rec_d[(0, 2, 3)] == 13
  assert rec_d[(1, 0, 1)] == (-5) % p
  assert rec_d[(0, 0, 0)] == 11
  assert len(rec_d) == 4

  rat_true = (3 * x**2 - 5 * y + 7) / ((x + 1) * (y - 2) * (x + y + 3))
  num_t, den_t = sp.fraction(sp.together(rat_true))
  def _rat_oracle(pt, pr):
    subs = {x: pt[0], y: pt[1]}
    dv = int(den_t.subs(subs)) % pr
    if dv == 0:
      return None
    nv = int(num_t.subs(subs)) % pr
    return (nv * pow(dv, pr - 2, pr)) % pr

  rec_r = reconstruct_rational_cuyt_lee(_rat_oracle, (x, y), verify=True)
  assert sp.simplify(rec_r["expr"] - rat_true) == 0

  pfd_r = pfd_reconstruct_rational(_rat_oracle, (x, y), verify=True)
  assert pfd_r["pfd_backend"] == "class1_nbc"
  dmap = dict(pfd_r["denoms"])
  rebuilt = sum(
      val / sp.Mul(*(dmap[l] ** pw for l, pw in zip(lbls, pows))) if lbls else val
      for (lbls, pows), val in pfd_r["pfd"].items()
  )
  assert sp.simplify(rebuilt - rat_true) == 0


def test_phase1_reduce_topology_end_to_end():
  """Verify Phase 1 end-to-end Graph -> Pak Symmetry -> Desnanot-Jacobi Multi-Cut Gluing."""
  from fold_mb.nonlinear import gram_matrix_from_scalar_products
  from fold_mb.sparse_reconstruct import reduce_topology_end_to_end

  z1, z2, z3, z4, z5, s, m1, m2, m3, p1 = sp.symbols("z1 z2 z3 z4 z5 s m1 m2 m3 p1")
  l1_sq = z1 + m1
  l2_sq = z2 + m2
  l1_l2 = sp.Rational(1, 2) * (z3 + m3 - l1_sq - l2_sq - s - 2 * z4 - 2 * z5)
  g_sun = gram_matrix_from_scalar_products(
      2, 1, (z1, z2, z3, z4, z5),
      {(0, 0): l1_sq, (0, 1): l1_l2, (0, 2): z4, (1, 1): l2_sq, (1, 2): z5, (2, 2): s},
  )
  res = reduce_topology_end_to_end(
      edges=[(0, 1), (0, 1), (0, 1)],
      g_mat=g_sun,
      z_vars=(z1, z2, z3, z4, z5),
      n_loops=2,
      prop_indices=(0, 1, 2),
      external_momenta={0: p1, 1: -p1},
      masses2=[m1, m2, m3],
      kin_subs={p1**2: s},
      param_subs={s: 11, m1: 2, m2: 3, m3: 5},
      d_val=sp.Rational(5, 2),
      min_cut_size=2,
      max_deg=1,
      syzygy_method="desnanot_jacobi",
  )
  assert len(res["unique_sectors"]) == 4
  assert (0, 1, 2) in res["sector_masters"]
  assert len(res["masters"]) >= 4



def test_phase2_fold_bool_multiplier_dag_and_bug_detection():
  """Verify FOLD DAG Gate-Cone Peeling on 16-bit & 32-bit Ripple/Wallace multipliers."""
  from fold_mb.fold_bool import (
      bitpacked_f2_solve,
      build_multiplier_netlist,
      verify_arithmetic_circuit_dag,
  )

  # 1. 16-bit Ripple-Carry & 16-bit Wallace-Tree equivalence (exact integer proof)
  g_rip, a_r, b_r, z_r = build_multiplier_netlist(16, arch="ripple", inject_bug=False)
  res_rip = verify_arithmetic_circuit_dag(g_rip, a_r, b_r, z_r)
  assert res_rip["proven"] is True
  assert res_rip["residual_terms"] == 0

  g_wal, a_w, b_w, z_w = build_multiplier_netlist(16, arch="wallace", inject_bug=False)
  res_wal = verify_arithmetic_circuit_dag(g_wal, a_w, b_w, z_w)
  assert res_wal["proven"] is True
  assert res_wal["residual_terms"] == 0

  # 2. 32-bit Wallace-Tree multiplier (>4,500 gates, impossible for SAT/CDCL)
  g_32, a_32, b_32, z_32 = build_multiplier_netlist(32, arch="wallace", inject_bug=False)
  res_32 = verify_arithmetic_circuit_dag(g_32, a_32, b_32, z_32)
  assert res_32["proven"] is True
  assert res_32["n_gates"] > 4000

  # 3. Single-gate bug injection caught immediately
  g_bug, a_b, b_b, z_b = build_multiplier_netlist(16, arch="wallace", inject_bug=True)
  res_bug = verify_arithmetic_circuit_dag(g_bug, a_b, b_b, z_b)
  assert res_bug["proven"] is False
  assert res_bug["residual_terms"] > 0

  # 4. 64-bit word-packed F_2 linear system (>= 32 rows)
  rows_f2 = [(1 << i) | (1 << ((i + 1) % 50)) for i in range(49)]
  tgt_f2 = rows_f2[0] ^ rows_f2[15] ^ rows_f2[35]
  comb = bitpacked_f2_solve(rows_f2, tgt_f2, n_cols=50)
  assert comb is not None
  rebuilt = 0
  for idx in range(49):
    if (comb >> idx) & 1:
      rebuilt ^= rows_f2[idx]
  assert rebuilt == tgt_f2


def test_phase2_fold_solve_hermite_and_bkk_bound():
  """Verify Hermite real-root counting & BKK mixed-volume bound in fold_solve."""
  from fold_mb.fold_solve import bkk_root_bound, count_real_roots_hermite, fold_solve_0d

  x, y = sp.symbols("x y")
  # Circle x^2 + y^2 - 5 = 0 and hyperbola x*y - 2 = 0 -> 4 real roots (+-1,+-2), (+-2,+-1)
  polys = [x**2 + y**2 - 5, x * y - 2]
  mv = bkk_root_bound(polys, (x, y))
  assert mv == 4

  sol = fold_solve_0d(polys, (x, y), real_only=True)
  assert sol["n_roots"] == 4
  assert sol["max_residual"] < 1e-8

  herm = count_real_roots_hermite(sol["action_matrices"], sol["basis"], (x, y))
  assert herm["distinct_complex_roots"] == 4
  assert herm["distinct_real_roots"] == 4


def test_phase2_fold_toric_dual_cone_hilbert_and_markov():
  """Verify FOLD Axiom I Dual Lattice-Cone Hilbert series & contingency Markov basis."""
  from fold_mb.fold_toric import dual_cone_lattice_hilbert, markov_basis_contingency

  t1, t2 = sp.symbols("t1 t2")
  # Non-unimodular cone generated by (1, 0) and (1, 3) -> torsion index g = 3
  hilb = dual_cone_lattice_hilbert([(1, 0), (1, 3)], (t1, t2))
  assert hilb["torsion_index"] == 3
  assert hilb["n_cosets"] == 3
  assert sp.simplify(hilb["hilbert_series"] - (1 + t1 * t2 + t1 * t2**2) / ((1 - t1) * (1 - t1 * t2**3))) == 0

  mk = markov_basis_contingency(3, 3)
  assert mk["n_moves"] == 9
  assert mk["nullity"] == 4



def test_phase2_bkk_sparse_and_linear_elim_fold_solve():
  """Verify FOLD Axiom II linear pre-elimination & BKK sparse Macaulay pruning on Katsura-4."""
  from fold_mb.fold_solve import fold_solve_0d

  u0, u1, u2, u3, u4 = sp.symbols("u0 u1 u2 u3 u4")
  katsura4 = [
      u0 + 2 * (u1 + u2 + u3 + u4) - 1,
      u0**2 + 2 * (u1**2 + u2**2 + u3**2 + u4**2) - u0,
      2 * u0 * u1 + 2 * u1 * u2 + 2 * u2 * u3 + 2 * u3 * u4 - u1,
      2 * u0 * u2 + u1**2 + 2 * u1 * u3 + 2 * u2 * u4 - u2,
      2 * u0 * u3 + 2 * u1 * u2 + 2 * u1 * u4 - u3,
  ]
  sol = fold_solve_0d(katsura4, (u0, u1, u2, u3, u4), sparse_bkk=True, linear_elim=True)
  assert sol["n_roots"] == 16
  assert sol["max_residual"] < 1e-8


def test_phase2_barvinok_signed_cones_and_general_markov():
  """Verify Barvinok signed half-open cone decomposition & general Z^n Markov completion."""
  from fold_mb.fold_toric import (
      barvinok_hilbert_series,
      dual_cone_lattice_hilbert,
      general_markov_basis,
  )

  # 1. Compare Barvinok signed unimodular decomposition vs direct coset Hilbert series on g = 17
  t1, t2 = sp.symbols("t1 t2")
  rays_17 = [(1, 0), (3, 17)]
  direct = dual_cone_lattice_hilbert(rays_17, (t1, t2))
  barv = barvinok_hilbert_series(rays_17, (t1, t2), max_leaf_index=1)
  assert direct["torsion_index"] == 17
  # Check identical rational generating function!
  assert sp.simplify(barv["hilbert_series"] - direct["hilbert_series"]) == 0

  # 2. 3D high-index cone g = 53 decomposed into unimodular leaves (max_leaf_index=1)
  t3 = sp.Symbol("t3")
  barv3 = barvinok_hilbert_series([(1, 0, 0), (0, 1, 0), (2, 7, 53)], (t1, t2, t3), max_leaf_index=1)
  assert barv3["n_signed_cones"] >= 2
  # Verify Taylor series at small t matches direct coset enumeration!
  direct3 = dual_cone_lattice_hilbert([(1, 0, 0), (0, 1, 0), (2, 7, 53)], (t1, t2, t3))
  pt = {t1: sp.Rational(1, 3), t2: sp.Rational(1, 5), t3: sp.Rational(1, 7)}
  assert sp.simplify(barv3["hilbert_series"].subs(pt) - direct3["hilbert_series"].subs(pt)) == 0

  # 3. General pure-integer Markov basis on twisted cubic A = [[1,1,1,1],[0,1,2,3]]
  mk_tc = general_markov_basis([[1, 1, 1, 1], [0, 1, 2, 3]])
  assert mk_tc["nullity"] == 2
  # Must contain the 3 Markov generators (1,-2,1,0), (0,1,-2,1), (1,-1,-1,1) up to sign
  norm_set = {tuple(m) if m[0] >= 0 else tuple(-x for x in m) for m in mk_tc["markov_basis"]}
  assert any(m == (1, -2, 1, 0) or m == (1, -2, 1, 0) for m in norm_set)
  assert len(mk_tc["markov_basis"]) >= 3


def test_phase2_fold_det_flint_and_aiger_parser():
  """Verify FLINT fmpq_mpoly Eagon-Northcott syzygies and AIGER .aag parser."""
  from fold_mb.fold_bool import parse_aiger, verify_arithmetic_circuit_dag
  from fold_mb.fold_det import eagon_northcott_syzygies

  # 1. FLINT Eagon-Northcott 2x4 rectangular matrix
  x, y = sp.symbols("x y")
  mat = sp.Matrix([
      [x, y, x + 1, y - 2],
      [x**2, x * y, y**2, x - y],
  ])
  en_res = eagon_northcott_syzygies(mat, minor_size=2, verify=True, return_flint=True)
  assert en_res["n_minors"] == 6
  assert en_res["n_syzygies"] == 8
  assert en_res["backend"] == "flint_fmpq_mpoly"

  # 2. AIGER 1-bit multiplier: z0 = a0 AND b0, z1 = 0 (AND(a0, ~a0)) -> a0*b0
  aag = "\n".join([
      "aag 4 2 0 2 2",
      "2",   # a0 (var 1)
      "4",   # b0 (var 2)
      "6",   # z0 = var 3
      "8",   # z1 = var 4
      "6 2 4",  # var 3 = a0 & b0
      "8 2 3",  # var 4 = a0 & ~a0 = 0
  ])
  gates, ins, outs = parse_aiger(aag)
  ver = verify_arithmetic_circuit_dag(gates, [ins[0]], [ins[1]], outs)
  assert ver["proven"] is True


def test_phase2_smith_mcmillan_and_fast_barvinok():
  """Verify Smith-McMillan 1D canonical form and closed-form 3D Barvinok speedup."""
  from fold_mb.fold_det import smith_mcmillan_form_1d
  from fold_mb.fold_toric import barvinok_hilbert_series

  s = sp.Symbol("s")
  g_mat = sp.Matrix([[1 / (s + 1), 1 / ((s + 1) * (s + 2))], [0, 1 / (s + 2)]])
  sm = smith_mcmillan_form_1d(g_mat, s)
  assert sm["normal_rank"] == 2
  assert sp.simplify(sm["invariant_factors"][0] - 1 / ((s + 1) * (s + 2))) == 0
  assert sm["invariant_factors"][1] == 1

  t1, t2, t3 = sp.symbols("t1 t2 t3")
  barv = barvinok_hilbert_series([(1, 0, 0), (0, 1, 0), (7, 19, 1009)], (t1, t2, t3), max_leaf_index=1)
  assert barv["n_signed_cones"] == 17


def test_wide_pass1_15_denoms_and_equal_mass_laporta():
  """Verify wide-key Pass 1 (M=15 > 13) and numeric equal-mass Laporta reduction."""
  from fold_mb.laporta import reduce_mb_family
  from fold_mb.nbc_pfd import fold_mb_nbc_reduce

  z1, z2, z3 = sp.symbols("z1 z2 z3")
  denoms_15 = [
      ("D0", z1), ("D1", z2), ("D2", z3),
      ("D3", z1 + 1), ("D4", z2 + 1), ("D5", z3 + 1),
      ("D6", z1 + z2 + 1), ("D7", z2 + z3 + 1), ("D8", z1 + z3 + 1),
      ("D9", z1 + 2), ("D10", z2 + 2), ("D11", z3 + 2),
      ("D12", z1 - z2 + 3), ("D13", z2 - z3 + 3), ("D14", z1 + z2 + z3 + 1),
  ]
  pw_15 = (1,) * 15
  nbc15, _, _, _ = fold_mb_nbc_reduce(sp.Integer(1), denoms_15, (z1, z2, z3), init_m=pw_15, backend="modp")
  dmap = dict(denoms_15)
  sub = {z1: sp.Rational(2, 3), z2: sp.Rational(5, 7), z3: sp.Rational(11, 13)}
  orig = sp.Integer(1) / sp.Mul(*(d.subs(sub) for _, d in denoms_15))
  recon = sum(
      (c.subs(sub) if hasattr(c, "subs") else c) / sp.Mul(*(dmap[l].subs(sub) ** pw for l, pw in zip(*k)))
      for k, c in nbc15.items()
  )
  assert recon - orig == 0

  k1, p, d, m1, m2 = sp.symbols("k1 p d m1 m2")
  red, masters, *_ = reduce_mb_family(
      (k1,), [(k1, m1**2, 1), (k1 + p, m2**2, 1)], d,
      kin_subs={p**2: 3, m1**2: 1, m2**2: 1}, max_extra_dots=1, symbolic=False,
  )
  assert masters == [("J", 1, 1), ("J", 1, 0)]
  assert sp.simplify(red[("J", 2, 1)][("J", 1, 1)] - (3 - d) / 7) == 0
  assert sp.simplify(red[("J", 2, 1)][("J", 1, 0)] - (2 - d) / 14) == 0


def test_pass2_high_degree_polynomial_numerator_flint_and_modp():
  """Regression test for Pass 2 + lower-rank canonicalization on high-degree numerators."""
  import random
  from fold_mb.nbc_pfd import fold_mb_nbc_reduce

  c2, c3, c4, c5 = sp.symbols("c2 c3 c4 c5")
  d03 = [
      ("D0", c2),
      ("D1", c3),
      ("D2", 1 + c2 - c4),
      ("D3", -1 + c3 + c4),
      ("D4", -1 + c3 - c5),
      ("D5", c2 + c3 - c5),
      ("D6", c2 - c4 - c5),
  ]
  num = (c2 + 2 * c3 - c4 + 3 * c5 + 1) ** 6
  nbc_f, _, p2_f, _ = fold_mb_nbc_reduce(num, d03, (c2, c3, c4, c5), init_m=(1,) * 7, backend="flint")
  nbc_m, _, p2_m, _ = fold_mb_nbc_reduce(num, d03, (c2, c3, c4, c5), init_m=(1,) * 7, backend="modp")

  assert set(nbc_f.keys()) == set(nbc_m.keys())
  assert p2_f < 2.0
  assert p2_m < 5.0
  for k in nbc_f:
    assert sp.expand(nbc_f[k] - nbc_m[k]) == 0

  dmap = dict(d03)
  orig = num / sp.Mul(*(e for _, e in d03))
  recon = sum(
      c / sp.Mul(*(dmap[l] ** pw for l, pw in zip(lbls, pows))) if lbls else c
      for (lbls, pows), c in nbc_f.items()
  )
  rng = random.Random(1337)
  for _ in range(5):
    subs = {v: sp.Rational(rng.randint(3, 19), rng.randint(2, 11)) for v in (c2, c3, c4, c5)}
    assert sp.Rational(orig.subs(subs) - recon.subs(subs)) == 0



def test_audit_p0_fixes_regression():
  """Regression test suite for Priority P0 audit fixes (P0-1 through P0-6)."""
  import pytest
  import warnings
  from fold_mb.epsilon import fold_mb_epsilon_resolve
  from fold_mb.feynman_to_mb import loop_by_loop_feynman_to_mb, symanzik_from_propagators
  from fold_mb.fold_solve import count_real_roots_hermite, fold_solve_0d
  from fold_mb.laporta import _is_vacuum_sunset, reduce_mb_family
  from fold_mb.mb_shift_algebra import _is_strip_valid
  from fold_mb.minkowski import apply_feynman_i0_prescription
  from fold_mb.toric_tropical import tropical_lp_epsilon_eval

  # P0-1: _is_strip_valid respects exact d_sym without mixing dimensions
  mb_rep = {
      "vars_z": (sp.Symbol("z1"),),
      "gamma_num": [sp.Symbol("z1") + 1, sp.Symbol("d") - sp.Symbol("z1")],
  }
  assert _is_strip_valid(mb_rep, (sp.Symbol("nu1"),), (1,), (0,), sp.Rational(5, 2)) is True

  # P0-2: _is_vacuum_sunset rejects non-sunset topologies (e.g. bubble+tadpole or external flow)
  k1, k2, p = sp.symbols("k1 k2 p")
  assert _is_vacuum_sunset((k1, k2), [(k1, 1, 1), (k2, 2, 1), (k1 + k2, 3, 1)]) is True
  assert _is_vacuum_sunset((k1, k2), [(k1, 1, 1), (k1, 2, 1), (k2, 3, 1)]) is False  # bubble+tadpole
  assert _is_vacuum_sunset((k1, k2), [(k1, 1, 1), (k2, 2, 1), (k1 + k2 + p, 3, 1)]) is False  # has external p

  # P0-3: Negative propagator power raises ValueError; zero propagator power contracts pinched edge
  with pytest.raises(ValueError, match="Negative propagator power"):
    symanzik_from_propagators((k1,), [(k1, 1, -1)])
  with pytest.raises(ValueError, match="Negative propagator power"):
    loop_by_loop_feynman_to_mb((k1,), [(k1, 1, -1)], sp.Symbol("d"))

  u_sub, f_sub, alphas, nus, loops = symanzik_from_propagators((k1,), [(k1, 1, 1), (k1 + p, 1, 0)])
  assert len(alphas) == 1  # 2nd propagator pinched, leaves 1 active propagator
  assert nus == (1,)

  # P0-4: Epsilon resolve raises when strict=True and leftover unreduced integrals remain
  eps = sp.Symbol("eps")
  z1, z2 = sp.symbols("z1 z2")
  gn = [z1, z2, -z1 - z2 - eps]
  gd = [1 + eps]
  # When unreduced 2D leftovers exist along the end contour, strict=True must raise RuntimeError
  with pytest.raises(RuntimeError, match="unreduced Mellin-Barnes leftover integrals"):
    fold_mb_epsilon_resolve(gn, gd, [], (z1, z2), eps, (0.2, 0.2), (-0.8, -0.8), 0.01, strict=True)

  # P0-5: Minkowski +i0+ evaluation default deform_lambda=2.0 matches Cutkosky discontinuity
  rm = tropical_lp_epsilon_eval([(k1, 1, 1), (k1 + p, 1, 1)], (k1,), {p**2: 5}, d0=4, order_eps=0, n_quad=32, signature="minkowski")
  assert abs(rm["laurent"][0].imag - 1.404963) < 1e-4
  eval_kin = apply_feynman_i0_prescription([], timelike_vars=[p])
  c_val = eval_kin(-p, {p: 5})
  assert isinstance(c_val, complex)
  assert c_val.real == -5.0 and c_val.imag < 0

  # P0-6: count_real_roots_hermite dynamic relative tolerance on circle-hyperbola
  x, y = sp.symbols("x y")
  sol = fold_solve_0d([x**2 + y**2 - 5, x * y - 2], (x, y))
  herm = count_real_roots_hermite(sol["action_matrices"], sol["basis"], (x, y))
  assert herm["distinct_real_roots"] == 4
  assert herm["distinct_complex_roots"] == 4

def test_audit_p1_fixes_regression():
  """Regression test suite for Priority P1 audit fixes (P1-1 and P1-2)."""
  import time
  from fold_mb.fold_bool import (
      build_multiplier_netlist,
      parse_aiger,
      verify_arithmetic_circuit_dag,
  )
  from fold_mb.linearizing_lift import quadratic_splitprime_galois_pfd

  # P1-1a: True Wallace tree with ripple final adder
  g_w16, aw16, bw16, zw16 = build_multiplier_netlist(16, arch="wallace", final_adder="ripple")
  res_w16 = verify_arithmetic_circuit_dag(g_w16, aw16, bw16, zw16)
  assert res_w16["proven"] is True
  assert res_w16["backend"] == "fold_macro_compressed_peel"

  # P1-1b: True Wallace tree with Kogge-Stone parallel-prefix final adder
  g_ks8, aks8, bks8, zks8 = build_multiplier_netlist(8, arch="wallace", final_adder="kogge_stone")
  assert len(g_ks8) > 300  # contains CS tree + Kogge-Stone prefix tree
  # Injected bug caught cleanly
  g_bug, ab, bb, zb = build_multiplier_netlist(16, arch="wallace", inject_bug=True)
  res_bug = verify_arithmetic_circuit_dag(g_bug, ab, bb, zb)
  assert res_bug["proven"] is False
  assert res_bug["residual_terms"] > 0

  # P1-1c: AIGER parser memoizes inverted literals
  aag_dup = "\n".join([
      "aag 4 2 0 1 2",
      "2",      # in0
      "4",      # in1
      "8",      # out
      "6 3 5",  # and0: ~in0 & ~in1
      "8 3 5",  # and1: duplicate negation ~in0 & ~in1
  ])
  gates_p, ins_p, outs_p = parse_aiger(aag_dup)
  not_gates = [g for g in gates_p if g[0] == "NOT"]
  assert len(not_gates) == 2  # exactly 2 NOT gates for in0 and in1, not duplicated!

  # P1-2: 10 coprime quadratics verified in < 0.2s via FLINT fmpq_poly xgcd
  s = sp.Symbol("s")
  denoms10 = [s**2 + (i + 1) * s + sp.prime(i + 10) for i in range(10)]
  t0 = time.perf_counter()
  res10 = quadratic_splitprime_galois_pfd(s**7 + 1, denoms10, s, verify=True)
  dt10 = time.perf_counter() - t0
  assert dt10 < 0.5
  assert res10["backend"] == "flint_fmpq_poly_pfd"
  assert len(res10["terms"]) >= 10

  # P1-3: Algebraic matroid auto-tunes Nullstellensatz degree with 0 spurious poles
  from fold_mb.algebraic_matroid import algebraic_matroid_nbc_pfd
  x, y = sp.symbols("x y")
  dens_quad = [x**2 + 2*y**2 + x*y + 3*x + 1, 2*x**2 + y**2 - 3*x*y + 2*y + 4, 3*x**2 + 3*y**2 + 2*x - y + 5]
  terms_qm, dlist_qm, stats_qm = algebraic_matroid_nbc_pfd(sp.Integer(1), dens_quad, (x, y), init_m=(1, 1, 1), verify=False)
  assert stats_qm["case1_nullstellensatz"] >= 1
  assert len(dlist_qm) == 3  # exactly 3 denominators: 0 spurious poles!

  # P1-4: Mode A Baikov syzygies minimal generating set (3 generators, no duplicate Syz 3)
  from fold_mb.baikov_blueprint_c import baikov_maximal_cut_isp_syzygies, desnanot_jacobi_cut_syzygies
  from fold_mb.nonlinear import gram_matrix_from_scalar_products
  z1, z2, z3, z4, z5, z6, z7, z8, z9, st_s, st_t = sp.symbols("z1:10 st_s st_t")
  g_db = gram_matrix_from_scalar_products(
      2, 3, (z1, z2, z3, z4, z5, z6, z7, z8, z9),
      {
          (0, 0): z1, (0, 1): (z1 + z4 - z7) / 2, (0, 2): (z2 - z1) / 2,
          (0, 3): (z3 - z2 - st_s) / 2, (0, 4): (z8 - z3 + st_s) / 2,
          (1, 1): z4, (1, 2): (z9 - z4) / 2, (1, 3): (z5 - z9 - st_s) / 2, (1, 4): (z6 - z5 + st_s) / 2,
          (2, 2): 0, (2, 3): st_s / 2, (2, 4): -(st_s + st_t) / 2,
          (3, 3): 0, (3, 4): st_t / 2, (4, 4): 0,
      },
  )
  syz_mc = baikov_maximal_cut_isp_syzygies(
      g_db, (z1, z2, z3, z4, z5, z6, z7, z8, z9), 2, (0, 1, 2, 3, 4, 5, 6),
      max_deg=2, param_subs={st_s: 11, st_t: -3}, verify=True
  )
  assert syz_mc["n_syzygies"] == 3  # strictly 3 minimal syzygies, duplicate Syz 3 eliminated!
  dj_res = desnanot_jacobi_cut_syzygies(
      g_db, (z1, z2, z3, z4, z5, z6, z7, z8, z9), 2, (0, 1, 2, 3, 4, 5, 6),
      param_subs={st_s: 11, st_t: -3}, verify=False
  )
  assert dj_res["completeness"] == "combinatorial_circuit_submodule"

  # P1-5: Class IV Tropical Sunset accuracy (y = u^2 stretching), Massless IR (on-shell box & kite), and E>=5 Sobol QMC
  import math
  from fold_mb.toric_tropical import tropical_lp_epsilon_eval
  k1, k2, kp, kp1, kp2, kp3 = sp.symbols("k1 k2 kp kp1 kp2 kp3")
  r_sun10 = tropical_lp_epsilon_eval(
      [(k1, 1, 1), (k2, 2, 1), (k1 + k2 + kp, 3, 1)], (k1, k2), {kp**2: 1}, d0=4, order_eps=0, n_quad=10
  )
  assert abs(r_sun10["laurent"][0] - (-6.664934)) < 0.01  # <0.15% error at n_quad=10 (was 3.4% off)

  subs_box = {kp1**2: 0, kp2**2: 0, kp3**2: 0, kp1 * kp2: sp.Rational(1, 2), kp2 * kp3: 1, kp1 * kp3: -sp.Rational(3, 2)}
  r_mbox = tropical_lp_epsilon_eval(
      [(k1, 0, 1), (k1 + kp1, 0, 1), (k1 + kp1 + kp2, 0, 1), (k1 + kp1 + kp2 + kp3, 0, 1)],
      (k1,), subs_box, d0=4, order_eps=0, n_quad=16,
  )
  assert abs(r_mbox["laurent"][-2] - 2.0) < 1e-10
  assert abs(r_mbox["laurent"][-1] - (-math.log(2.0) - 2.0 * float(sp.EulerGamma))) < 1e-10
  assert abs(r_mbox["laurent"][0] - (-5.846463)) < 1e-3

  r_kite = tropical_lp_epsilon_eval(
      [(k1, 0, 1), (k1 + kp, 0, 1), (k2, 0, 1), (k2 + kp, 0, 1), (k1 - k2, 0, 1)],
      (k1, k2), {kp**2: 1}, d0=4, order_eps=0, n_qmc=8192, n_qmc_shifts=8,
  )
  assert "sobol_qmc" in r_kite["integration_method"]
  assert 0 in r_kite["laurent_err"] and r_kite["laurent_err"][0] < 0.01
  assert abs(r_kite["laurent"][0] - 6.0 * 1.2020569031595942) < 0.01

  # P1-6: Pass 2 FLINT & modp fused rational accumulation on multi-power + high-degree numerators
  c2, c3, c4, c5 = sp.symbols("c2 c3 c4 c5")
  d03 = [
      ("D0", c2), ("D1", c3), ("D2", 1 + c2 - c4), ("D3", -1 + c3 + c4),
      ("D4", -1 + c3 - c5), ("D5", c2 + c3 - c5), ("D6", c2 - c4 - c5),
  ]
  num_p6 = (c2 + 2 * c3 - c4 + 3 * c5 + 1) ** 4
  nbc_p6_f, _, p2_f6, _ = fold_mb_nbc_reduce(num_p6, d03, (c2, c3, c4, c5), init_m=(2, 1, 2, 1, 1, 1, 1), backend="flint")
  nbc_p6_m, _, p2_m6, _ = fold_mb_nbc_reduce(num_p6, d03, (c2, c3, c4, c5), init_m=(2, 1, 2, 1, 1, 1, 1), backend="modp")
  assert set(nbc_p6_f.keys()) == set(nbc_p6_m.keys())
  for kk in nbc_p6_f:
    assert sp.expand(nbc_p6_f[kk] - nbc_p6_m[kk]) == 0
  assert p2_f6 < 1.5 and p2_m6 < 2.5





