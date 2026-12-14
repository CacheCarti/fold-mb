"""Determinantal nonlinear resultant PFD, F_p Baikov cut syzygies, and exporters."""

import sympy as sp

from fold_mb import (
    baikov_tangent_vectors,
    export_nbc_pfd,
    fold_mb_nbc_reduce,
    fold_nonlinear_resultant_pfd,
    generate_baikov_cut_syzygies,
    gram_matrix_from_scalar_products,
    sylvester_circuit_peel,
)


def main():
  x, y, s, t, m2 = sp.symbols("x y s t m2")

  print("1. Exact 4x4 Sylvester Cramer certificate")
  d1 = x**2 - s
  d2 = (x - t) ** 2 - m2
  a1, a2, res = sylvester_circuit_peel(d1, d2, x)
  print(f"   Res_x = {sp.factor(res)}")
  print(f"   Identity residual: {sp.expand(a1 * d1 + a2 * d2 - res)}")

  print("2. Hierarchical triangular Leinartas PFD for 3 quadratic denominators in (x, y)")
  terms, dlist = fold_nonlinear_resultant_pfd(
      x**3 + y, [x**2 - y, (x - 1) ** 2 - 2, y**2 - 3], (x, y)
  )
  print(f"   Surviving Leinartas terms: {len(terms)}")

  print("3. 2-loop sunrise Baikov Gram-determinant F_p cut syzygies")
  z1, z2, z3, z4, z5 = sp.symbols("z1 z2 z3 z4 z5")
  g_sun = gram_matrix_from_scalar_products(
      2, 1, (z1, z2, z3, z4, z5),
      {
          (0, 0): z1,
          (0, 1): sp.Rational(1, 2) * (z3 - z1 - z2 - s - 2 * z4 - 2 * z5),
          (0, 2): z4,
          (1, 1): z2,
          (1, 2): z5,
          (2, 2): s,
      },
  )
  gens = baikov_tangent_vectors(g_sun, (z1, z2, z3, z4, z5), n_loops=2, verify=True)
  cut_res = generate_baikov_cut_syzygies(
      g_sun, (z1, z2, z3, z4, z5), n_loops=2, cut_indices=(0, 1, 2), max_deg=1, param_subs={s: 7}
  )
  print(f"   Degree-1 generators: {len(gens)}, Cut-compatible syzygies: {cut_res['n_syzygies']} ({cut_res['backend']})")

  print("4. FORM & Mathematica export of a 2-fold NBC decomposition")
  nbc, *_ = fold_mb_nbc_reduce(z1 + 1, [("H1", -z1), ("H2", -z2), ("H3", 1 + z1 + z2)], (z1, z2))
  print("   Mathematica:", export_nbc_pfd(nbc, fmt="mathematica"))
  print("   FORM:\n" + export_nbc_pfd(nbc, fmt="form"))


if __name__ == "__main__":
  main()
