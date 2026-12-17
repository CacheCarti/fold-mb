from itertools import combinations
import sympy as sp
from .barnes_pruner import prune_barnes_lemmas


def _is_connected_spanning(n_verts, edges_subset):
  """Return True if edges_subset forms a spanning tree on 0..n_verts-1."""
  if len(edges_subset) != n_verts - 1:
    return False
  parent = list(range(n_verts))

  def find(x):
    while parent[x] != x:
      parent[x] = parent[parent[x]]
      x = parent[x]
    return x

  for u, v in edges_subset:
    ru, rv = find(u), find(v)
    if ru == rv:
      return False
    parent[ru] = rv
  return True


def _two_forest_components(n_verts, edges_subset):
  """If edges_subset is a spanning 2-forest (n_verts - 2 edges, acyclic), return component set 0."""
  if len(edges_subset) != n_verts - 2:
    return None
  parent = list(range(n_verts))

  def find(x):
    while parent[x] != x:
      parent[x] = parent[parent[x]]
      x = parent[x]
    return x

  for u, v in edges_subset:
    ru, rv = find(u), find(v)
    if ru == rv:
      return None
    parent[ru] = rv
  r0 = find(0)
  return {v for v in range(n_verts) if find(v) == r0}


def symanzik_from_graph(
    edges,
    external_momenta=None,
    masses2=None,
    kin_subs=None,
    signature="euclidean",
):
  """Construct Symanzik polynomials (U, F) via Kirchhoff spanning trees & 2-forests.

  Parameters:
      edges: Sequence of (u, v) integer vertex pairs (0-indexed).
      external_momenta: Optional dict {vertex: momentum_expr} (sum = 0).
      masses2: Optional sequence of squared masses [m_e^2] of length len(edges).
      kin_subs: Optional substitution dict mapping momentum products to invariants.
      signature: 'euclidean' (F_0 = sum (-P^2) or +P_E^2? Wait: in Euclidean
                 signature P_E^2 >= 0, F_0 = sum (+P_E^2) * prod alpha; in
                 Minkowski signature P^2, F_0 = sum (-P^2) * prod alpha).

  Returns:
      (U_poly, F_poly, alphas, n_loops)
  """
  edges = list(edges)
  E = len(edges)
  verts = sorted({u for u, v in edges} | {v for u, v in edges})
  if not verts:
    raise ValueError("Graph must contain at least one edge")
  v_map = {v: i for i, v in enumerate(verts)}
  norm_edges = [(v_map[u], v_map[v]) for u, v in edges]
  V = len(verts)
  n_loops = E - V + 1

  alphas = sp.symbols(f"alpha_1:{E + 1}")
  ext_mom = external_momenta or {}
  kin_subs = kin_subs or {}
  m2_list = list(masses2) if masses2 is not None else [sp.Integer(0)] * E

  # U(alpha) = sum_{T spanning tree} prod_{e not in T} alpha_e
  U_poly = sp.Integer(0)
  for tree_idx in combinations(range(E), V - 1):
    sub_edges = [norm_edges[i] for i in tree_idx]
    if _is_connected_spanning(V, sub_edges):
      tree_set = set(tree_idx)
      mon = sp.Integer(1)
      for e in range(E):
        if e not in tree_set:
          mon *= alphas[e]
      U_poly += mon
  U_poly = sp.expand(U_poly)

  # F_0(alpha) from spanning 2-forests
  F0_poly = sp.Integer(0)
  if ext_mom and V >= 2:
    sign_f0 = 1 if signature == "euclidean" else -1
    for f_idx in combinations(range(E), V - 2):
      sub_edges = [norm_edges[i] for i in f_idx]
      comp0 = _two_forest_components(V, sub_edges)
      if comp0 is not None:
        P_comp = sp.Integer(0)
        for v_orig, v_norm in v_map.items():
          if v_norm in comp0 and v_orig in ext_mom:
            P_comp += ext_mom[v_orig]
        P_sq = sp.expand(P_comp ** 2).subs(kin_subs)
        if P_sq != 0:
          f_set = set(f_idx)
          mon = sp.Integer(1)
          for e in range(E):
            if e not in f_set:
              mon *= alphas[e]
          F0_poly += sign_f0 * P_sq * mon

  mass_term = sum(m2_list[e] * alphas[e] for e in range(E))
  F_poly = sp.expand(F0_poly + U_poly * mass_term)
  return U_poly, F_poly, alphas, n_loops


def symanzik_from_propagators(
    loop_momenta, propagators, kin_subs=None, signature="euclidean"
):
  """Construct Symanzik polynomials (U, F) from propagator momenta (q_e, m_e^2, nu_e).

  Parameters:
      loop_momenta: Sequence of loop momentum symbols (k1, k2, ...).
      propagators: Sequence of (q_e, m_e_sq, nu_e) tuples.
      kin_subs: Optional dict replacing dot products (e.g., p1*p2 -> s/2) with scalars.
      signature: 'euclidean' (q_e^2 + m_e^2) or 'minkowski' (-q_e^2 + m_e^2).

  Returns:
      (U_poly, F_poly, alphas, nus, n_loops)
  """
  loop_momenta = tuple(loop_momenta)
  L = len(loop_momenta)
  kin_subs = kin_subs or {}

  active_props = []
  for e, p in enumerate(propagators):
    q_e, m2_e, nu_e = p
    nu_sp = sp.sympify(nu_e)
    if nu_sp.is_number and nu_sp < 0:
      raise ValueError(
          f"Negative propagator power {nu_e} (scalar numerator / ISP) is not supported in Feynman alpha-representation; use Baikov or tensor reduction."
      )
    if nu_sp.is_number and nu_sp == 0:
      continue
    active_props.append((q_e, m2_e, nu_e))

  if not active_props:
    return sp.Integer(1), sp.Integer(1), (), (), 0

  E = len(active_props)
  alphas = sp.symbols(f"alpha_1:{E + 1}")

  Q = sp.Integer(0)
  nus = []
  for e, (q_e, m2_e, nu_e) in enumerate(active_props):
    nus.append(nu_e)
    if signature == "euclidean":
      Q += alphas[e] * (q_e ** 2 + m2_e)
    else:
      Q += alphas[e] * (-q_e ** 2 + m2_e)
  Q = sp.expand(Q)

  # Extract M (LxL), V (Lx1), J (scalar) where Q = k^T M k + 2 V^T k + J
  M = sp.zeros(L, L)
  V = sp.zeros(L, 1)
  for i in range(L):
    M[i, i] = sp.expand(Q.coeff(loop_momenta[i], 2))
    for j in range(i + 1, L):
      cij = sp.expand(Q.coeff(loop_momenta[i], 1).coeff(loop_momenta[j], 1))
      M[i, j] = cij / 2
      M[j, i] = cij / 2
    lin_i = sp.expand(Q.coeff(loop_momenta[i], 1))
    for j in range(L):
      if j != i:
        lin_i = sp.expand(lin_i.subs(loop_momenta[j], 0))
    V[i, 0] = lin_i / 2

  zero_k = {k: 0 for k in loop_momenta}
  J = sp.expand(Q.subs(zero_k))

  U_poly = sp.expand(M.det())
  # F = det(M) * (J - V^T M^{-1} V) = U * J - V^T adj(M) V
  if L == 1:
    adj_M = sp.Matrix([[1]])
  else:
    adj_M = M.adjugate()
  F_raw = sp.expand(U_poly * J - (V.T * adj_M * V)[0, 0])
  F_poly = sp.expand(F_raw.subs(kin_subs))
  U_poly = sp.expand(U_poly.subs(kin_subs))
  return U_poly, F_poly, alphas, tuple(nus), L


def _extract_poly_alpha_terms(poly_expr, alphas):
  """Decompose a polynomial in alphas into [(coeff_expr, exp_tuple), ...]."""
  p = sp.Poly(sp.expand(poly_expr), *alphas)
  return [(sp.expand(c), tuple(m)) for m, c in p.terms() if c != 0]


def _mb_split_terms(terms, neg_power, z_prefix, start_idx=1):
  """Split (sum_{i=1}^K c_i alpha^{mu_i})^{-neg_power} via K-1 MB variables.

  Returns:
      (new_vars, gamma_num, gamma_den_extra, kin_factors, alpha_exps)
  """
  K = len(terms)
  E = len(terms[0][1])
  if K == 1:
    c0, m0 = terms[0]
    kin = [(c0, -neg_power)] if c0 != 1 else []
    a_exp = [-neg_power * m0[e] for e in range(E)]
    return [], [], [], kin, a_exp

  new_vars = [sp.Symbol(f"{z_prefix}{start_idx + j}") for j in range(K - 1)]
  gamma_num = [-z for z in new_vars] + [sp.expand(neg_power + sum(new_vars))]
  gamma_den = [sp.expand(neg_power)]

  kin = []
  last_exp = sp.expand(-neg_power - sum(new_vars))
  for j in range(K - 1):
    cj = terms[j][0]
    if cj != 1:
      kin.append((cj, new_vars[j]))
  ck = terms[-1][0]
  if ck != 1:
    kin.append((ck, last_exp))

  a_exp = []
  for e in range(E):
    ex = sum(terms[j][1][e] * new_vars[j] for j in range(K - 1)) + terms[-1][1][e] * last_exp
    a_exp.append(sp.expand(ex))

  return new_vars, gamma_num, gamma_den, kin, a_exp


def global_symanzik_to_mb(
    U_poly, F_poly, alphas, nu_syms, d_sym, n_loops, prune=True
):
  """Construct a global Mellin-Barnes representation from Symanzik polynomials (U, F).

  Automatically factors out U if F is divisible by U, splits F and U into MB
  variables, integrates the Feynman simplex parameters alpha_1..alpha_E, and
  optionally prunes redundant Barnes variables via Barnes' 1st/2nd Lemmas.
  """
  alphas = tuple(alphas)
  E = len(alphas)
  nu_tot = sum(nu_syms)
  A_u = sp.expand(nu_tot - (n_loops + 1) * d_sym / 2)
  B_f = sp.expand(nu_tot - n_loops * d_sym / 2)

  # Factor out U if F = U * F_tilde (common in vacuum / tadpole topologies)
  q_f, rem_f = sp.div(sp.Poly(F_poly, *alphas), sp.Poly(U_poly, *alphas))
  if rem_f == 0:
    F_eff = sp.expand(q_f.as_expr())
    A_u = sp.expand(A_u - B_f)
  else:
    F_eff = sp.expand(F_poly)

  vars_z = []
  gamma_num = []
  gamma_den = list(nu_syms)
  prefactor = sp.Integer(1)
  kin_factors = []
  alpha_exps = [sp.sympify(nu) for nu in nu_syms]

  # Split F_eff^{-B_f}
  f_terms = _extract_poly_alpha_terms(F_eff, alphas)
  if len(f_terms) == 1 and f_terms[0][0] == 1 and all(x == 0 for x in f_terms[0][1]):
    pass
  else:
    zv, gn, gd, kf, ae = _mb_split_terms(f_terms, B_f, "z", start_idx=1)
    if len(f_terms) >= 2:
      # Standard formula already has Gamma(B_f) in numerator canceling Gamma(B_f) in denominator!
      gd = []
    else:
      # Single monomial F_eff: Gamma(B_f) remains in numerator
      prefactor *= sp.gamma(B_f)
    vars_z.extend(zv)
    gamma_num.extend(gn)
    gamma_den.extend(gd)
    kin_factors.extend(kf)
    for e in range(E):
      alpha_exps[e] = sp.expand(alpha_exps[e] + ae[e])

  # Split U_eff^{A_u} = U_eff^{-(-A_u)} if A_u != 0 and L > 1 (for L=1, U == 1 on simplex)
  if n_loops > 1 and sp.expand(A_u) != 0:
    u_terms = _extract_poly_alpha_terms(U_poly, alphas)
    if len(u_terms) >= 2:
      zv_u, gn_u, gd_u, kf_u, ae_u = _mb_split_terms(
          u_terms, -A_u, "z", start_idx=len(vars_z) + 1
      )
      vars_z.extend(zv_u)
      gamma_num.extend(gn_u)
      gamma_den.extend(gd_u)
      kin_factors.extend(kf_u)
      for e in range(E):
        alpha_exps[e] = sp.expand(alpha_exps[e] + ae_u[e])
    else:
      _, m0 = u_terms[0]
      for e in range(E):
        alpha_exps[e] = sp.expand(alpha_exps[e] + A_u * m0[e])
  elif n_loops == 1 and len(f_terms) >= 2:
    # For 1-loop, Gamma(B_f) from Feynman formula cancelled 1/Gamma(B_f) from MB split
    pass

  # Integrate Feynman simplex: int_Delta prod alpha_e^{beta_e - 1} = prod Gamma(beta_e) / Gamma(sum beta_e)
  beta_sum = sp.expand(sum(alpha_exps))
  gamma_num.extend(alpha_exps)
  gamma_den.append(beta_sum)

  # Cancel constant Gamma factors and optionally prune Barnes variables
  if prune:
    res = prune_barnes_lemmas(
        gamma_num, gamma_den, kin_factors, vars_z, prefactor=prefactor
    )
    return res

  return {
      "gamma_num": gamma_num,
      "gamma_den": gamma_den,
      "kin_factors": kin_factors,
      "vars_z": tuple(vars_z),
      "prefactor": prefactor,
      "pruned_vars": [],
  }



def loop_by_loop_feynman_to_mb(
    loop_momenta,
    propagators,
    d_sym,
    kin_subs=None,
    signature="euclidean",
    prune=True,
):
  """Construct a minimal-fold Mellin-Barnes representation loop-by-loop.

  Integrates one loop momentum k_l at a time using 1-loop Symanzik polynomials
  (U_l == 1 on the sub-simplex), turning cross-loop quadratic forms into
  effective propagators for subsequent loops and pruning via Barnes' 1st/2nd Lemmas.

  Parameters:
      loop_momenta: Sequence of loop momentum symbols (k1, k2, ...).
      propagators: Sequence of (q_e, m_e_sq, nu_e) tuples.
      d_sym: Spacetime dimension symbol (e.g. d or 4 - 2*eps).
      kin_subs: Optional dict replacing external momentum dot products with invariants.
      signature: 'euclidean' (q^2 + m^2) or 'minkowski' (-q^2 + m^2).
      prune: Whether to apply automated 1st/2nd Barnes lemma pruning at the end.
  """
  loop_momenta = tuple(loop_momenta)
  kin_subs = kin_subs or {}
  sign_f0 = 1 if signature == "euclidean" else -1

  cur_props = []
  for q_e, m2_e, nu_e in propagators:
    nu_sp = sp.sympify(nu_e)
    if nu_sp.is_number and nu_sp < 0:
      raise ValueError(
          f"Negative propagator power {nu_e} (scalar numerator / ISP) is not supported in Feynman alpha-representation; use Baikov or tensor reduction."
      )
    if nu_sp.is_number and nu_sp == 0:
      continue
    cur_props.append((q_e, m2_e, nu_e))

  if not cur_props:
    return {
        "gamma_num": [],
        "gamma_den": [],
        "kin_factors": [],
        "vars_z": (),
        "prefactor": sp.Integer(1),
        "pruned_vars": [],
    }

  vars_z = []
  gamma_num = []
  gamma_den = []
  kin_factors = []
  prefactor = sp.Integer(1)

  for l_idx, k_cur in enumerate(loop_momenta):
    rem_loops = set(loop_momenta[l_idx + 1 :])
    active = []
    inert = []
    for q_e, m2_e, nu_e in cur_props:
      if k_cur in sp.expand(q_e).free_symbols:
        active.append((sp.expand(q_e), sp.expand(m2_e), nu_e))
      else:
        inert.append((q_e, m2_e, nu_e))

    if not active:
      continue

    if len(active) == 1:
      q0, m2_0, nu_0 = active[0]
      if m2_0 == 0:
        return {
            "gamma_num": [],
            "gamma_den": [],
            "kin_factors": [],
            "vars_z": (),
            "prefactor": sp.Integer(0),
            "pruned_vars": [],
        }
      gamma_num.append(sp.expand(nu_0 - d_sym / 2))
      gamma_den.append(nu_0)
      kin_factors.append((m2_0, sp.expand(d_sym / 2 - nu_0)))
      cur_props = inert
      continue

    # Normalize each active momentum as q_i = k_cur + r_i
    r_list = []
    m2_list = []
    nu_sub = []
    for q_e, m2_e, nu_e in active:
      c_k = q_e.coeff(k_cur, 1)
      if c_k not in (1, -1):
        raise ValueError(f"Expected unit coefficient for {k_cur} in {q_e}, got {c_k}")
      q_norm = sp.expand(c_k * q_e)
      r_i = sp.expand(q_norm - k_cur)
      r_list.append(r_i)
      m2_list.append(m2_e)
      nu_sub.append(nu_e)

    n_act = len(active)
    B_sub = sp.expand(sum(nu_sub) - d_sym / 2)

    # Build 1-loop F_sub terms: sum_{i<j} alpha_i alpha_j (r_i - r_j)^2 + sum_i m_i^2 alpha_i
    f_terms = []
    for i in range(n_act):
      for j in range(i + 1, n_act):
        diff_r = sp.expand(r_list[i] - r_list[j])
        if diff_r == 0:
          continue
        mon = [0] * n_act
        mon[i] = 1
        mon[j] = 1
        if diff_r.free_symbols & rem_loops:
          f_terms.append(("loop_prop", diff_r, tuple(mon)))
        else:
          sq_val = sp.expand(sign_f0 * (diff_r ** 2)).subs(kin_subs)
          if sq_val != 0:
            f_terms.append(("kin", sq_val, tuple(mon)))

    if len(set(m2_list)) == 1 and m2_list[0] != 0:
      f_terms.append(("kin", m2_list[0], tuple([0] * n_act)))
    else:
      for i in range(n_act):
        if m2_list[i] != 0:
          mon = [0] * n_act
          mon[i] = 1
          f_terms.append(("kin", m2_list[i], tuple(mon)))

    if not f_terms:
      return {
          "gamma_num": [],
          "gamma_den": [],
          "kin_factors": [],
          "vars_z": (),
          "prefactor": sp.Integer(0),
          "pruned_vars": [],
      }

    K = len(f_terms)
    gamma_den.extend(nu_sub)

    if K == 1:
      gamma_num.append(B_sub)
      kind, val_obj, mon = f_terms[0]
      exps = [sp.expand(-B_sub)]
    else:
      new_z = [
          sp.Symbol(f"z{len(vars_z) + 1 + j}") for j in range(K - 1)
      ]
      vars_z.extend(new_z)
      gamma_num.extend([-z for z in new_z])
      gamma_num.append(sp.expand(B_sub + sum(new_z)))
      exps = list(new_z) + [sp.expand(-B_sub - sum(new_z))]

    for (kind, val_obj, _), ex_j in zip(f_terms, exps):
      if kind == "loop_prop":
        inert.append((val_obj, sp.Integer(0), sp.expand(-ex_j)))
      elif val_obj != 1:
        kin_factors.append((val_obj, ex_j))

    alpha_exps = []
    for i in range(n_act):
      b_i = nu_sub[i] + sum(f_terms[j][2][i] * exps[j] for j in range(K))
      alpha_exps.append(sp.expand(b_i))

    gamma_num.extend(alpha_exps)
    gamma_den.append(sp.expand(sum(alpha_exps)))
    cur_props = inert

  if prune:
    return prune_barnes_lemmas(
        gamma_num, gamma_den, kin_factors, vars_z, prefactor=prefactor
    )

  return {
      "gamma_num": gamma_num,
      "gamma_den": gamma_den,
      "kin_factors": kin_factors,
      "vars_z": tuple(vars_z),
      "prefactor": prefactor,
      "pruned_vars": [],
  }

