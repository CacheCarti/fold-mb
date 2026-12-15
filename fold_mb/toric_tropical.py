"""FOLD Phase 1: Toric / Tropical FOLD for Nonlinear Feynman & Lee-Pomeransky Integrals.

Extends FOLD's linearization from Mellin-Barnes hyperplanes to nonlinear
Lee-Pomeransky polynomials G(alpha) = U(alpha) + F(alpha) and Baikov determinants:
  1. Newton-Polytope & Inner Normal Fan: extracts vertices and facet normals
     of Newt(G) via ConvexHull.
  2. Axiom I Torsion-Shift Cone Refinement: computes exact lattice index
     g = |det V_sigma| via C-level flint.fmpz_mat.det() and enumerates the g
     fundamental parallelepiped torsion cosets Pi_sigma (zero sector-decomp blowup).
  3. Dual Lattice-Cone Hilbert Series: constructs the exact rational generating
     function H_sigma(t) = (sum_{q in Pi_sigma} t^q) / prod_j (1 - t^{r_j}).
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import flint
import numpy as np
import sympy as sp
from scipy.spatial import ConvexHull


def _primitive_int_vec(vec: Sequence[int]) -> Tuple[int, ...]:
  g = 0
  for v in vec:
    g = math.gcd(g, abs(int(v)))
  if g == 0:
    return tuple(0 for _ in vec)
  return tuple(int(v) // g for v in vec)


def newton_polytope_normal_fan(
    poly_expr: sp.Expr,
    vars_alpha: Sequence[sp.Symbol],
) -> Dict[str, object]:
  """Construct Newton polytope Newt(G) vertices and inner normal fan rays."""
  vars_t = tuple(vars_alpha)
  n_vars = len(vars_t)
  p_obj = sp.Poly(sp.expand(poly_expr), *vars_t)
  terms = [(tuple(int(e) for e in m), sp.cancel(c)) for m, c in p_obj.terms() if c != 0]
  exps = [m for m, _ in terms]

  if len(exps) <= 1:
    return {
        "n_vars": n_vars,
        "exponents": exps,
        "vertices": exps,
        "facet_normals": [],
        "vertex_cones": {0: []} if exps else {},
    }

  pts = np.array(exps, dtype=float)
  centered = pts - pts[0]
  _, s_vals, vt_svd = np.linalg.svd(centered, full_matrices=False)
  aff_dim = int(np.sum(s_vals > 1e-10))

  if aff_dim == 0:
    return {"n_vars": n_vars, "exponents": exps, "vertices": [exps[0]], "facet_normals": [], "vertex_cones": {0: []}}

  if aff_dim == 1:
    proj = centered @ vt_svd[0]
    i_min, i_max = int(np.argmin(proj)), int(np.argmax(proj))
    v_idx = sorted({i_min, i_max})
    ray = _primitive_int_vec([exps[i_max][k] - exps[i_min][k] for k in range(n_vars)])
    return {
        "n_vars": n_vars,
        "exponents": exps,
        "vertices": [exps[i] for i in v_idx],
        "facet_normals": [ray, tuple(-x for x in ray)],
        "vertex_cones": {i_min: [ray], i_max: [tuple(-x for x in ray)]},
    }

  if aff_dim < n_vars:
    pts_proj = centered @ vt_svd[:aff_dim].T
    hull = ConvexHull(pts_proj)
    vert_indices = sorted(int(v) for v in hull.vertices)
    normals_rn = []
    vertex_cones: Dict[int, List[Tuple[int, ...]]] = {v: [] for v in vert_indices}
    for eq in hull.equations:
      n_rn = (-eq[:aff_dim]) @ vt_svd[:aff_dim]
      scale = 1.0 / max(np.max(np.abs(n_rn)), 1e-12)
      n_int = _primitive_int_vec([int(round(val * scale * 120)) for val in n_rn])
      if any(n_int):
        normals_rn.append(n_int)
        for v in vert_indices:
          if abs(float(np.dot(eq[:aff_dim], pts_proj[v]) + eq[-1])) < 1e-7:
            vertex_cones[v].append(n_int)
    return {
        "n_vars": n_vars,
        "exponents": exps,
        "vertices": [exps[v] for v in vert_indices],
        "facet_normals": normals_rn,
        "vertex_cones": vertex_cones,
    }

  hull = ConvexHull(pts)
  vert_indices = sorted(int(v) for v in hull.vertices)
  normals_rn = []
  vertex_cones = {v: [] for v in vert_indices}
  for eq in hull.equations:
    n_rn = -eq[:n_vars]
    scale = 1.0 / max(np.max(np.abs(n_rn)), 1e-12)
    n_int = _primitive_int_vec([int(round(val * scale * 120)) for val in n_rn])
    if any(n_int):
      normals_rn.append(n_int)
      for v in vert_indices:
        if abs(float(np.dot(eq[:n_vars], pts[v]) + eq[-1])) < 1e-7:
          vertex_cones[v].append(n_int)
  return {
      "n_vars": n_vars,
      "exponents": exps,
      "vertices": [exps[v] for v in vert_indices],
      "facet_normals": normals_rn,
      "vertex_cones": vertex_cones,
  }


def simplicial_cone_torsion_cosets(rays: Sequence[Sequence[int]]) -> Dict[str, object]:
  """Axiom I Torsion-Shift analysis of a simplicial cone spanned by primitive integer rays."""
  k_dim = len(rays)
  if k_dim == 0:
    return {"index_g": 1, "unimodular": True, "cosets": [()]}

  n_dim = len(rays[0])
  if k_dim != n_dim:
    raise ValueError(f"Expected {n_dim} rays for full-dimensional simplicial cone; got {k_dim}.")

  v_cols = [[int(rays[col][row]) for col in range(k_dim)] for row in range(n_dim)]
  v_mat = flint.fmpz_mat(v_cols)
  g = abs(int(v_mat.det()))
  if g == 0:
    raise ValueError("Degenerate cone: rays are linearly dependent (det == 0).")
  if g == 1:
    return {"index_g": 1, "unimodular": True, "cosets": [(0,) * n_dim]}

  v_t = flint.fmpz_mat([[int(rays[r][c]) for c in range(n_dim)] for r in range(k_dim)])
  hnf_t = v_t.hnf()
  diag_bounds = [int(hnf_t[i, i]) for i in range(n_dim)]
  v_inv = flint.fmpq_mat(v_mat).inv()

  from itertools import product

  cosets: List[Tuple[int, ...]] = []
  for box_pt in product(*(range(d) for d in diag_bounds)):
    lam = []
    for j in range(n_dim):
      s_val = flint.fmpq(0)
      for c in range(n_dim):
        s_val += v_inv[j, c] * box_pt[c]
      q_fl = int(s_val.p // s_val.q)
      lam.append(s_val - q_fl)
    q_pt = []
    for r in range(n_dim):
      val = flint.fmpq(0)
      for j in range(n_dim):
        val += flint.fmpq(v_cols[r][j]) * lam[j]
      q_pt.append(int(val.p // val.q))
    cosets.append(tuple(q_pt))

  return {
      "index_g": g,
      "unimodular": False,
      "cosets": sorted(set(cosets)),
  }


def dual_cone_hilbert_series(
    rays: Sequence[Sequence[int]],
    vars_t: Sequence[sp.Symbol],
) -> sp.Expr:
  """Construct exact Dual Lattice-Cone Hilbert Series H_sigma(t) = (sum_{q in Pi} t^q) / prod (1 - t^{r_j})."""
  res = simplicial_cone_torsion_cosets(rays)
  num = sp.Integer(0)
  for q in res["cosets"]:
    mon = sp.Integer(1)
    for var, e in zip(vars_t, q):
      if e:
        mon *= var ** e
    num += mon

  den = sp.Integer(1)
  for r in rays:
    mon_r = sp.Integer(1)
    for var, e in zip(vars_t, r):
      if e:
        mon_r *= var ** e
    den *= 1 - mon_r

  return num / den


def lee_pomeransky_tropical_folds(
    propagators: Sequence[Tuple[sp.Expr, sp.Expr, sp.Expr]],
    loop_momenta: Sequence[sp.Symbol],
    kin_subs: Optional[Dict[sp.Expr, sp.Expr]] = None,
) -> Dict[str, object]:
  """Analyze a multi-loop Feynman integral via Lee-Pomeransky Newton polytope & normal fan."""
  from .feynman_to_mb import symanzik_from_propagators

  u_poly, f_poly, alphas, _, _ = symanzik_from_propagators(
      loop_momenta, propagators, kin_subs=kin_subs, signature="euclidean"
  )
  g_lp = sp.expand(u_poly + f_poly)
  fan = newton_polytope_normal_fan(g_lp, alphas)
  return {
      "U": u_poly,
      "F": f_poly,
      "G_LP": g_lp,
      "alphas": alphas,
      "n_vertices": len(fan["vertices"]),
      "n_facet_normals": len(fan["facet_normals"]),
      "fan": fan,
  }


def triangulate_normal_fan_exact(
    poly_expr: sp.Expr,
    vars_alpha: Sequence[sp.Symbol],
) -> List[Dict[str, object]]:
  """Construct an exact simplicial triangulation of the inner normal fan Sigma(G) over R^E.

  Following Kaneko-Ueda (2010) and Borinsky (feyntrop, 2023), partitions all of
  log-space R^E into simplicial cones sigma = cone(w_1, ..., w_E) using exact integer
  facet normals from flint.fmpz_mat.nullspace(), recording each cone's minimizing
  vertex a_v, lattice index g = |det V_sigma|, and tropical face polynomial.
  """
  from scipy.spatial import Delaunay

  vars_t = tuple(vars_alpha)
  n_vars = len(vars_t)
  p_obj = sp.Poly(sp.expand(poly_expr), *vars_t)
  terms = [(tuple(int(e) for e in m), sp.cancel(c)) for m, c in p_obj.terms() if c != 0]
  exps = [m for m, _ in terms]
  if n_vars == 1:
    i_min = min(range(len(exps)), key=lambda i: exps[i][0])
    i_max = max(range(len(exps)), key=lambda i: exps[i][0])
    cones_1d = []
    for idx_v, ray_v in ((i_min, [(1,)]), (i_max, [(-1,)])):
      a_v = exps[idx_v]
      t_terms = [(((a_m[0] - a_v[0]) * ray_v[0][0],), coeff) for a_m, coeff in terms]
      cones_1d.append({"vertex": a_v, "rays": ray_v, "index_g": 1, "tilde_terms": t_terms})
    return cones_1d

  pts = np.array(exps, dtype=float)
  hull = ConvexHull(pts)

  # Compute exact integer inward normal for every facet of Newt(G) via FLINT nullspace
  barycenter = np.mean(pts[hull.vertices], axis=0)
  facet_normals: List[Tuple[int, ...]] = []
  vert_to_rays: Dict[int, List[Tuple[int, ...]]] = {int(v): [] for v in hull.vertices}

  for simp in hull.simplices:
    v0 = exps[int(simp[0])]
    # Build (n_vars - 1) x n_vars matrix of edge differences; wait: simp has n_vars vertices
    diff_rows = [[exps[int(sv)][k] - v0[k] for k in range(n_vars)] for sv in simp[1:]]
    f_mat = flint.fmpz_mat(diff_rows)
    ns, nullity = f_mat.nullspace()
    if nullity != 1:
      continue
    raw_n = [int(ns[k, 0]) for k in range(n_vars)]
    w_vec = _primitive_int_vec(raw_n)
    # Orient inward toward barycenter
    dot_in = sum(w_vec[k] * (barycenter[k] - v0[k]) for k in range(n_vars))
    if dot_in < 0:
      w_vec = tuple(-x for x in w_vec)
    facet_normals.append(w_vec)
    for sv in simp:
      sv_i = int(sv)
      if w_vec not in vert_to_rays[sv_i]:
        vert_to_rays[sv_i].append(w_vec)

  simplicial_cones: List[Dict[str, object]] = []
  for v_idx, rays_list in vert_to_rays.items():
    if len(rays_list) < n_vars:
      continue
    if len(rays_list) == n_vars:
      ray_sets = [rays_list]
    else:
      # Triangulate non-simplicial pointed cone via hyperplane section c . x = 1
      c_int = np.sum(np.array(rays_list, dtype=float), axis=0)
      pts_sec = np.array(
          [np.array(r, dtype=float) / float(np.dot(c_int, r)) for r in rays_list]
      )
      centered_s = pts_sec - pts_sec[0]
      _, _, vt_s = np.linalg.svd(centered_s, full_matrices=False)
      proj_s = centered_s @ vt_s[: n_vars - 1].T
      tri = Delaunay(proj_s)
      ray_sets = [[rays_list[int(i)] for i in s_idx] for s_idx in tri.simplices]

    a_v = exps[v_idx]
    for r_set in ray_sets:
      v_cols = [[int(r_set[col][row]) for col in range(n_vars)] for row in range(n_vars)]
      det_val = int(flint.fmpz_mat(v_cols).det())
      if det_val == 0:
        continue
      g_idx = abs(det_val)
      # Compute tropicalized polynomial G_tilde(y) = sum_m c_m prod_j y_j^{(a_m - a_v) . w_j}
      tilde_terms: List[Tuple[Tuple[int, ...], sp.Expr]] = []
      for a_m, coeff in terms:
        y_exp = tuple(
            sum((a_m[k] - a_v[k]) * r_set[j][k] for k in range(n_vars))
            for j in range(n_vars)
        )
        tilde_terms.append((y_exp, coeff))
      simplicial_cones.append({
          "vertex": a_v,
          "rays": r_set,
          "index_g": g_idx,
          "tilde_terms": tilde_terms,
      })

  return simplicial_cones

def _ser_add(a: Dict[int, float], b: Dict[int, float], max_pow: int) -> Dict[int, float]:
  out = dict(a)
  for pw, val in b.items():
    if pw <= max_pow:
      nv = out.get(pw, 0.0) + val
      if abs(nv) > 1e-16:
        out[pw] = nv
      elif pw in out:
        del out[pw]
  return out


def _ser_mul(a: Dict[int, float], b: Dict[int, float], max_pow: int) -> Dict[int, float]:
  out: Dict[int, float] = {}
  for p1, v1 in a.items():
    for p2, v2 in b.items():
      p = p1 + p2
      if p <= max_pow:
        out[p] = out.get(p, 0.0) + v1 * v2
  return {p: v for p, v in out.items() if abs(v) > 1e-16}


def _ser_div_linear(a_int: int, b_coeff: float, max_pow: int) -> Dict[int, float]:
  """Expand 1 / (a_int + b_coeff * eps) as a Laurent series in eps up to max_pow."""
  if a_int == 0:
    return {-1: 1.0 / b_coeff}
  inv_a = 1.0 / float(a_int)
  ratio = -b_coeff * inv_a
  out: Dict[int, float] = {}
  cur = inv_a
  for m in range(0, max_pow + 1):
    out[m] = cur
    cur *= ratio
  return out


def _eval_g_tilde_series(g_val: float, d0_half: float, max_pow: int) -> Dict[int, float]:
  base = g_val ** (-d0_half)
  ln_g = math.log(g_val)
  out = {0: base}
  cur = base
  for m in range(1, max_pow + 1):
    cur = cur * ln_g / float(m)
    out[m] = cur
  return out


def _eval_y_beps_series(y_val: float, b_coeff: float, max_pow: int) -> Dict[int, float]:
  if b_coeff == 0.0 or y_val == 1.0:
    return {0: 1.0}
  x = b_coeff * math.log(y_val)
  out = {0: 1.0}
  cur = 1.0
  for m in range(1, max_pow + 1):
    cur = cur * x / float(m)
    out[m] = cur
  return out


def _taylor_g_pow_1d(c_poly: List[float], d0_half: float, k_max: int, eps_max_pow: int) -> List[Dict[int, float]]:
  """Exact 1D Taylor coefficients [f_0(eps), ..., f_{k_max}(eps)] of (sum c_r y^r)^(-d0/2 + eps)."""
  c0 = c_poly[0]
  f_list = [_eval_g_tilde_series(c0, d0_half, eps_max_pow)]
  for m in range(1, k_max + 1):
    acc: Dict[int, float] = {}
    for r in range(1, min(m, len(c_poly) - 1) + 1):
      # (r * (-d0_half + eps) - (m - r)) * c_r
      lin_fac = {0: (r * (-d0_half) - (m - r)) * c_poly[r], 1: float(r) * c_poly[r]}
      acc = _ser_add(acc, _ser_mul(lin_fac, f_list[m - r], eps_max_pow), eps_max_pow)
    inv_mc0 = 1.0 / (float(m) * c0)
    f_list.append({p: v * inv_mc0 for p, v in acc.items()})
  return f_list

def _taylor_multivar_g_pow(
    t_terms: List[Tuple[Tuple[int, ...], float]],
    y_vals: Dict[int, float],
    diff_orders: Dict[int, int],
    d0_half: float,
    eps_max_pow: int,
) -> Dict[Tuple[int, ...], Dict[int, float]]:
  """Exact truncated Taylor expansion of G_tilde(y)^(-d0/2 + eps) in vars with diff_orders[j] >= 1."""
  diff_vars = sorted(diff_orders.keys())
  if not diff_vars:
    g_val = sum(
        c_f * math.prod((y_vals[j] ** pw for j, pw in enumerate(exp_t) if pw), start=1.0)
        for exp_t, c_f in t_terms
    )
    return {(): _eval_g_tilde_series(g_val, d0_half, eps_max_pow)}

  if len(diff_vars) == 1:
    jv = diff_vars[0]
    k_max = diff_orders[jv]
    c_poly = [0.0] * (max((exp_t[jv] for exp_t, _ in t_terms), default=0) + 1)
    for exp_t, c_f in t_terms:
      rest_val = c_f * math.prod(
          (y_vals[j] ** pw for j, pw in enumerate(exp_t) if j != jv and pw), start=1.0
      )
      c_poly[exp_t[jv]] += rest_val
    flist = _taylor_g_pow_1d(c_poly, d0_half, k_max, eps_max_pow)
    return {(k,): flist[k] for k in range(k_max + 1)}

  max_bounds = tuple(diff_orders[jv] for jv in diff_vars)
  u_poly: Dict[Tuple[int, ...], float] = {}
  c0 = 0.0
  for exp_t, c_f in t_terms:
    sub_exp = tuple(exp_t[jv] for jv in diff_vars)
    if any(sub_exp[p] > max_bounds[p] for p in range(len(diff_vars))):
      continue
    rest_val = c_f * math.prod(
        (y_vals[j] ** pw for j, pw in enumerate(exp_t) if j not in diff_orders and pw), start=1.0
    )
    if not any(sub_exp):
      c0 += rest_val
    else:
      u_poly[sub_exp] = u_poly.get(sub_exp, 0.0) + rest_val

  inv_c0 = 1.0 / c0
  u_norm = {e: v * inv_c0 for e, v in u_poly.items() if abs(v) > 1e-16}
  max_tot = sum(max_bounds)

  def _m_mul(a: Dict[Tuple[int, ...], float], b: Dict[Tuple[int, ...], float]) -> Dict[Tuple[int, ...], float]:
    out: Dict[Tuple[int, ...], float] = {}
    for e1, v1 in a.items():
      for e2, v2 in b.items():
        et = tuple(e1[p] + e2[p] for p in range(len(diff_vars)))
        if all(et[p] <= max_bounds[p] for p in range(len(diff_vars))):
          out[et] = out.get(et, 0.0) + v1 * v2
    return {e: v for e, v in out.items() if abs(v) > 1e-16}

  zero_e = (0,) * len(diff_vars)
  base_eps = _eval_g_tilde_series(c0, d0_half, eps_max_pow)
  acc_poly: Dict[Tuple[int, ...], Dict[int, float]] = {zero_e: base_eps}
  u_pow = {zero_e: 1.0}
  binom_eps = {0: 1.0}
  for m in range(1, max_tot + 1):
    u_pow = _m_mul(u_pow, u_norm)
    if not u_pow:
      break
    fac_m = {0: (-d0_half - (m - 1)) / float(m), 1: 1.0 / float(m)}
    binom_eps = _ser_mul(binom_eps, fac_m, eps_max_pow)
    term_eps = _ser_mul(base_eps, binom_eps, eps_max_pow)
    for e_t, c_u in u_pow.items():
      cur = acc_poly.get(e_t, {})
      acc_poly[e_t] = _ser_add(cur, {p: v * c_u for p, v in term_eps.items()}, eps_max_pow)
  return acc_poly

def _integrate_tropical_cone(
    cone_dict: Dict[str, object],
    nu_vals: List[float],
    n_dim: int,
    d0_half: float,
    nodes: np.ndarray,
    weights: np.ndarray,
    internal_max_pow: int,
) -> Dict[int, float]:
  """Integrate one simplicial cone via iterative tensor-product 1D Taylor subtraction."""
  a_v = cone_dict["vertex"]
  rays = cone_dict["rays"]
  g_idx = cone_dict["index_g"]
  t_terms = [(exp_t, float(sp.N(coeff))) for exp_t, coeff in cone_dict["tilde_terms"]]

  a_exps: List[int] = []
  b_exps: List[float] = []
  for j in range(n_dim):
    nu_dot_w = sum(nu_vals[k] * rays[j][k] for k in range(n_dim))
    av_dot_w = sum(a_v[k] * rays[j][k] for k in range(n_dim))
    a_val = nu_dot_w - d0_half * av_dot_w
    if abs(a_val - round(a_val)) > 1e-9:
      raise ValueError("Non-integer propagator powers not supported in subtraction yet.")
    a_exps.append(int(round(a_val)))
    b_exps.append(float(av_dot_w))

  def _recurse(axis: int, y_fixed: Dict[int, float], diff_orders: Dict[int, int], diff_target: Tuple[int, ...]) -> Dict[int, float]:
    if axis == n_dim:
      tay = _taylor_multivar_g_pow(t_terms, y_fixed, diff_orders, d0_half, internal_max_pow)
      return tay.get(diff_target, {})

    a_j = a_exps[axis]
    b_j = b_exps[axis]

    if a_j > 0:
      acc: Dict[int, float] = {}
      for y_nd, wt in zip(nodes, weights):
        yf = dict(y_fixed)
        yf[axis] = float(y_nd)
        sub_ser = _recurse(axis + 1, yf, diff_orders, diff_target)
        fac_ser = _eval_y_beps_series(float(y_nd), b_j, internal_max_pow)
        scale = (float(y_nd) ** (a_j - 1)) * float(wt)
        acc = _ser_add(acc, _ser_mul(sub_ser, {p: v * scale for p, v in fac_ser.items()}, internal_max_pow), internal_max_pow)
      return acc

    k_sub = -a_j
    d_order_list = sorted(diff_orders.keys())
    f_tay_list: List[Dict[int, float]] = []
    for k in range(k_sub + 1):
      if k == 0:
        yf0 = dict(y_fixed)
        yf0[axis] = 0.0
        f_tay_list.append(_recurse(axis + 1, yf0, diff_orders, diff_target))
      else:
        new_diff = dict(diff_orders)
        new_diff[axis] = k
        new_dvars = sorted(new_diff.keys())
        new_target = tuple(k if jv == axis else diff_target[d_order_list.index(jv)] for jv in new_dvars)
        f_tay_list.append(_recurse(axis + 1, dict(y_fixed), new_diff, new_target))

    pole_total: Dict[int, float] = {}
    for k in range(k_sub + 1):
      inv_pole = _ser_div_linear(a_j + k, b_j, internal_max_pow)
      pole_total = _ser_add(pole_total, _ser_mul(f_tay_list[k], inv_pole, internal_max_pow), internal_max_pow)

    rem_acc: Dict[int, float] = {}
    for y_nd, wt in zip(nodes, weights):
      yf = dict(y_fixed)
      yf[axis] = float(y_nd)
      fy_ser = _recurse(axis + 1, yf, diff_orders, diff_target)
      sub_poly: Dict[int, float] = {}
      y_pow = 1.0
      for k in range(k_sub + 1):
        sub_poly = _ser_add(sub_poly, {p: v * y_pow for p, v in f_tay_list[k].items()}, internal_max_pow)
        y_pow *= float(y_nd)
      diff_ser = _ser_add(fy_ser, {p: -v for p, v in sub_poly.items()}, internal_max_pow)
      fac_ser = _eval_y_beps_series(float(y_nd), b_j, internal_max_pow)
      scale = float(wt) * (float(y_nd) ** (a_j - 1))
      rem_acc = _ser_add(rem_acc, _ser_mul(diff_ser, {p: v * scale for p, v in fac_ser.items()}, internal_max_pow), internal_max_pow)

    return _ser_add(pole_total, rem_acc, internal_max_pow)

  raw_ser = _recurse(0, {}, {}, ())
  return {p: v * float(g_idx) for p, v in raw_ser.items()}


def tropical_lp_epsilon_eval(
    propagators: Sequence[Tuple[sp.Expr, sp.Expr, sp.Expr]],
    loop_momenta: Sequence[sp.Symbol],
    kin_subs: Dict[sp.Expr, sp.Expr],
    d0: int = 4,
    order_eps: int = 0,
    n_quad: int = 16,
) -> Dict[str, object]:
  """Phase 1 Toric/Tropical FOLD Lee-Pomeransky epsilon-expander (Euclidean kinematics).

  Citing Kaneko-Ueda (2010) and Borinsky (feyntrop, 2023).
  """
  from .feynman_to_mb import symanzik_from_propagators

  u_poly, f_poly, alphas, nus, n_loops = symanzik_from_propagators(
      loop_momenta, propagators, kin_subs=kin_subs, signature="euclidean"
  )
  nu_vals = [float(sp.N(nu)) for nu in nus]
  g_lp = sp.expand(u_poly + f_poly)
  for _, c in sp.Poly(g_lp, *alphas).terms():
    if c.free_symbols:
      raise ValueError(f"tropical_lp_epsilon_eval requires numeric Euclidean kinematics; got {c}")

  cones = triangulate_normal_fan_exact(g_lp, alphas)
  n_dim = len(alphas)
  d0_half = d0 / 2.0
  gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)
  nodes = 0.5 * (gl_x + 1.0)
  weights = 0.5 * gl_w

  n_max_div = max(
      (
          sum(
              1 for j in range(n_dim)
              if round(sum(nu_vals[k] * c["rays"][j][k] for k in range(n_dim)) - d0_half * sum(c["vertex"][k] * c["rays"][j][k] for k in range(n_dim))) <= 0
          )
          for c in cones
      ),
      default=0,
  )
  internal_max_pow = order_eps + n_max_div + 1

  total_raw: Dict[int, float] = {}
  for cone in cones:
    c_ser = _integrate_tropical_cone(cone, nu_vals, n_dim, d0_half, nodes, weights, internal_max_pow)
    total_raw = _ser_add(total_raw, c_ser, internal_max_pow)

  eps_sym = sp.Symbol("_eps_lp")
  d_expr = d0 - 2 * eps_sym
  pref_expr = sp.gamma(d_expr / 2) / (
      sp.gamma((n_loops + 1) * d_expr / 2 - sum(nus)) * sp.Mul(*(sp.gamma(nu) for nu in nus))
  )
  pref_ser_sp = sp.series(pref_expr, eps_sym, 0, internal_max_pow + 1).removeO()
  pref_ser = {
      pw: float(sp.N(pref_ser_sp.coeff(eps_sym, pw)))
      for pw in range(-2, internal_max_pow + 1)
      if pref_ser_sp.coeff(eps_sym, pw) != 0
  }

  final_laurent = _ser_mul(total_raw, pref_ser, order_eps)
  final_laurent = {p: v for p, v in final_laurent.items() if p <= order_eps and abs(v) > 1e-12}

  return {
      "laurent": final_laurent,
      "n_cones": len(cones),
      "cone_indices_g": [c["index_g"] for c in cones],
      "references": "Kaneko-Ueda (2010); Borinsky feyntrop (2023)",
  }



