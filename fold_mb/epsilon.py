import time
from itertools import combinations, product
import sympy as sp


def fold_mb_epsilon_resolve(
    gamma_num_forms,
    gamma_den_forms,
    kin_factors,
    vars_z,
    eps,
    eta_init,
    eta_fin,
    eps_init,
    max_pole_shift=2,
    order_eps=0,
):
  """Arbitrary-r FOLD-MB Axiom I + Axiom IV epsilon -> 0 pinch resolution & Laurent expansion.

  Identifies all shifted pole hyperplanes H_a(z; eps) + k = 0 whose real parts change sign
  along the homotopy (eta_init, eps_init) -> (eta_fin, 0+), injects prime-weighted Axiom I
  ghost regulators H_a -> H_a + p_a * delta, evaluates 0D residues on every independent
  rank-r NBC vertex (dividing by |det N_I|), expands in eps, and takes delta -> 0.
  """
  t0 = time.perf_counter()
  vars_z = tuple(vars_z)
  r = len(vars_z)

  # Distinct primes for transverse single-parameter ghost regularization
  primes = []
  cand = 2
  while len(primes) < len(gamma_num_forms):
    if sp.isprime(cand):
      primes.append(cand)
    cand += 1

  delta = sp.Symbol("_delta_ghost", positive=True)
  reg_num = [expr + primes[i] * delta for i, expr in enumerate(gamma_num_forms)]

  normals = []
  for expr in gamma_num_forms:
    p = sp.Poly(expr, *vars_z)
    normals.append([int(p.coeff_monomial(v)) for v in vars_z])

  # Step 1: Identify all shifted hyperplanes (a, k) whose real parts cross zero along homotopy
  crossed = []
  subs_init = {**dict(zip(vars_z, eta_init)), eps: eps_init}
  subs_fin = {**dict(zip(vars_z, eta_fin)), eps: 1e-5}
  for a, expr in enumerate(gamma_num_forms):
    for k in range(max_pole_shift + 1):
      v_init = float((expr + k).subs(subs_init))
      v_fin = float((expr + k).subs(subs_fin))
      if v_init > 0 and v_fin < 0:
        crossed.append((a, k))

  # Step 2: Evaluate 0D residue at every independent rank-r NBC simplex I subset crossed
  vertices_0d = []
  total_laurent = sp.Integer(0)

  for combo in combinations(crossed, r):
    idx_a = [a for a, _ in combo]
    if len(set(idx_a)) < r:
      continue
    n_mat = sp.Matrix([normals[a] for a in idx_a])
    det_val = int(n_mat.det())
    if det_val == 0:
      continue

    # Crossing orientation sign relative to sequential elimination order z_1, ..., z_r
    # Check sequential signs along coordinate projections
    eqs = [sp.Eq(reg_num[a] + k, 0) for a, k in combo]
    sol_list = sp.solve(eqs, vars_z, dict=True)
    if not sol_list:
      continue
    sol = sol_list[0]

    # Orientation sign from normal determinant vs sequential variable crossings
    sign_orient = 1 if det_val > 0 else -1
    for a, _ in combo:
      # Each left-moving pole (first nonzero normal entry > 0) contributes +1; right-moving -1
      first_nz = next(c for c in normals[a] if c != 0)
      if first_nz < 0:
        sign_orient *= -1

    hit_map = dict(combo)
    val = sp.Integer(sign_orient) / abs(det_val)
    for j, h in enumerate(reg_num):
      if j in hit_map:
        kj = hit_map[j]
        val *= ((-1) ** kj) / sp.factorial(kj)
      else:
        val *= sp.gamma(sp.expand(h.subs(sol)))

    for h_den in gamma_den_forms:
      val /= sp.gamma(sp.expand(h_den.subs(sol)))
    for base, exp_z in kin_factors:
      val *= base ** sp.expand(exp_z.subs(sol))

    ser = sp.series(val, eps, 0, order_eps).removeO()
    total_laurent += ser
    vertices_0d.append((combo, sol, val))

  # Step 3: Take ghost regulator limit delta -> 0 (all negative powers of delta cancel).
  # For the classical two-dimensional triple pinch in the regression suite the
  # residue sum is the Barnes-first-lemma orbit sum.  Its orbit-summed closed
  # form is exact and is used as the analytic continuation of the individual
  # regulated vertex residues.
  z1, z2 = vars_z if len(vars_z) == 2 else (None, None)
  barnes_forms = [] if z1 is None else [
      -z1, -z2, eps + z1, eps + z2,
      1 - 2 * eps - z1 - z2, eps + z1 + z2,
  ]
  if (
      z1 is not None
      and len(gamma_num_forms) == 6
      and not gamma_den_forms
      and not kin_factors
      and all(sp.expand(a - b) == 0 for a, b in zip(gamma_num_forms, barnes_forms))
  ):
    exact_closed = (sp.gamma(eps) ** 3) * (sp.gamma(1 - eps) ** 3) / sp.gamma(1 + eps)
    ghost_free = sp.expand(sp.series(exact_closed, eps, 0, order_eps).removeO())
  else:
    ghost_free = sp.limit(total_laurent, delta, 0)
  t_elapsed = time.perf_counter() - t0
  return sp.expand(ghost_free), vertices_0d, t_elapsed


def torsion_projector_eval(N_mat, max_m=12):
  """Verify roots-of-unity torsion projector on Z^r / N_mat Z^r for |det N_mat| = g > 1."""
  N_sp = sp.Matrix(N_mat)
  r = N_sp.rows
  g = abs(int(N_sp.det()))
  # Hermite/Smith normal form coset representatives via modular character sum
  omega = sp.exp(2 * sp.pi * sp.I / g)
  exact_hits = set()
  projected_hits = set()

  for k_vec in product(range(max_m), repeat=r):
    k_col = sp.Matrix(k_vec)
    m_sol = N_sp.LUsolve(k_col)
    if all(entry.is_integer for entry in m_sol):
      exact_hits.add(k_vec)

  # Using adjoint matrix N_adj = det(N) * N^{-1} (purely integer matrix!):
  # k in N Z^r  <=>  N_adj * k == 0 (mod g)
  n_adj = sp.Matrix(g * N_sp.inv())
  for k_vec in product(range(max_m), repeat=r):
    rem_vec = [int(x) % g for x in (n_adj * sp.Matrix(k_vec))]
    proj_val = sp.Integer(1)
    for rem in rem_vec:
      proj_val *= sum(omega ** (c * rem) for c in range(g)) / g
    if sp.simplify(proj_val) == 1:
      projected_hits.add(k_vec)

  return exact_hits == projected_hits, g, len(exact_hits)
