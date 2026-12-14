"""2-loop 3-mass vacuum sunset:
Symbolic Kallen master reduction, 4x4 Gauss-Manin DE, and Blueprint C elliptic eps-form.
"""

import sympy as sp

from fold_mb import (
    blueprint_c_elliptic_eps_form,
    build_and_solve_sunset_laporta,
    build_sunset_diff_eq,
    export_diff_eq,
    extract_sector_picard_fuchs,
    verify_connection_flatness,
    verify_sunset_numerical_d52,
)


def main():
  print("1. Symbolic 3-mass sunset MB-shift Laporta over Q(d, m1^2, m2^2, m3^2)")
  red_sym, n_eq, n_unk, t_gen, t_solve = build_and_solve_sunset_laporta(
      max_extra_dots=1, symbolic=True
  )
  print(f"   System: {n_eq} eqs x {n_unk} unknowns in {t_gen + t_solve:.3f}s")
  print(f"   J(2,1,1) = {red_sym[('J', 2, 1, 1)]}")

  red_num, *_ = build_and_solve_sunset_laporta(max_extra_dots=2, symbolic=False)
  errs = verify_sunset_numerical_d52(red_num)
  print(f"   Numeric Schwinger verification max rel err (d=5/2): {max(errs.values()):.2e}")

  print("2. Exact 4x4 Gauss-Manin connection & zero-curvature test")
  A_dict, masters, mass2, _ = build_sunset_diff_eq(symbolic=True)
  curv = verify_connection_flatness(A_dict, mass2)
  all_flat = all(x == 0 for fmat in curv.values() for x in fmat)
  print(f"   Zero curvature across all (m_i^2, m_j^2) pairs: {all_flat}")

  print("3. Blueprint C elliptic Wronskian stripping on 2-loop sunrise maximal cut")
  x, eps = sp.symbols("x eps")
  p2 = x * (x - 1) * (x - 9)
  p1 = (3 * x**2 - 20 * x + 9) + eps * (4 * x**2 - 22 * x + 12)
  p0 = (x - 3) + eps * (2 * x - 4) + eps**2 * (x - 1)
  A_ell = sp.Matrix([[0, 1], [-p0 / p2, -p1 / p2]])
  pf = extract_sector_picard_fuchs(A_ell, x, eps)
  A_eps, _, A_tilde, pf_data = blueprint_c_elliptic_eps_form(A_ell, x, eps)
  print(f"   Sector: {pf['sector']}, Wronskian W(x) = {pf_data['wronskian']}")
  print(f"   Exact eps-factorized (eps free in A_tilde): {eps not in A_tilde.free_symbols}")
  print("\nMathematica DE export snippet:\n" + export_diff_eq({mass2[0]: A_dict[mass2[0]]}, masters, fmt="mathematica")[:280] + "...")


if __name__ == "__main__":
  main()
