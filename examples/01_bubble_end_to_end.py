"""End-to-end 1-loop equal-mass bubble workflow:
Propagators -> MB -> General Laporta -> Gauss-Manin DE -> Epsilon expansion -> Minkowski cut.
"""

import sympy as sp

from fold_mb import (
    build_diff_eq_system,
    fold_mb_epsilon_resolve,
    integrate_mb_numerical,
    loop_by_loop_feynman_to_mb,
    reduce_mb_family,
    verify_connection_flatness,
)


def main():
  k1, p, Q2, s, m2, d, eps, nu1, nu2 = sp.symbols("k1 p Q2 s m2 d eps nu1 nu2")

  print("1. Automated propagators -> minimal 1-fold MB")
  mb = loop_by_loop_feynman_to_mb(
      (k1,), [(k1, m2, nu1), (k1 + p, m2, nu2)], d, kin_subs={p**2: Q2}, signature="euclidean"
  )
  print(f"   Folds: {len(mb['vars_z'])}, vars={mb['vars_z']}")

  print("2. Topology-agnostic MB-shift master reduction: B(2, 1)")
  red, masters, *_ = reduce_mb_family(
      (k1,), [(k1, m2, nu1), (k1 + p, m2, nu2)], d,
      kin_subs={p**2: Q2}, targets=[("J", 2, 1)], max_extra_dots=0,
  )
  print(f"   Masters: {masters}")
  print(f"   B(2,1) = {red[('J', 2, 1)]}")

  print("3. Multi-variable Gauss-Manin DE (Q2, m2) & flatness check")
  A_dict, _, kvars, _ = build_diff_eq_system(
      (k1,), [(k1, m2, nu1), (k1 + p, m2, nu2)], d, (Q2, m2),
      kin_subs={p**2: Q2}, max_extra_dots=0,
  )
  curv = verify_connection_flatness(A_dict, kvars)
  print(f"   A_Q2 = {A_dict[Q2]}")
  print(f"   Curvature zero: {all(x == 0 for x in curv[(Q2, m2)])}")

  print("4. Ghost-regulated epsilon -> 0 expansion at nu=(1, 1)")
  mb_eps = loop_by_loop_feynman_to_mb(
      (k1,), [(k1, m2, 1), (k1 + p, m2, 1)], 4 - 2 * eps, kin_subs={p**2: Q2}, signature="euclidean"
  )
  pole_part, _, _ = fold_mb_epsilon_resolve(
      mb_eps["gamma_num"], mb_eps["gamma_den"], mb_eps["kin_factors"],
      mb_eps["vars_z"], eps, eta_init=(-0.1,), eta_fin=(-0.1,), eps_init=0.25,
      max_pole_shift=0, order_eps=0,
  )
  print(f"   Pole part: {pole_part}")

  print("5. Minkowskian +i0+ tilted contour above threshold (s=10 > 4*m^2=4)")
  mb_mink = loop_by_loop_feynman_to_mb(
      (k1,), [(k1, m2, 1), (k1 + p, m2, 1)], 4 - 2 * eps, kin_subs={p**2: s}, signature="minkowski"
  )
  val, eta_opt, _ = integrate_mb_numerical(
      mb_mink["gamma_num"], mb_mink["gamma_den"], mb_mink["kin_factors"],
      mb_mink["vars_z"], {eps: 0.25, s: 10.0, m2: 1.0},
      prefactor=mb_mink["prefactor"], timelike_vars=(s,),
  )
  print(f"   eta_opt={eta_opt}, I_Minkowski(s=10) = {val:.8f}")


if __name__ == "__main__":
  main()
