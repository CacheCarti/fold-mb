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

try:
  import flint
except ImportError:
  flint = None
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

  if len(exps) <= 1:
    return []

  pts = np.array(exps, dtype=float)
  centered = pts - pts[0]
  _, s_vals, _ = np.linalg.svd(centered, full_matrices=False)
  if int(np.sum(s_vals > 1e-10)) < n_vars:
    # Lower-dimensional Newton polytope => scaleless in dimensional regularization
    return []

  hull = ConvexHull(pts)

  # Compute exact integer inward normal for every facet of Newt(G) via FLINT nullspace
  barycenter = np.mean(pts[hull.vertices], axis=0)
  facet_normals: List[Tuple[int, ...]] = []
  vert_to_rays: Dict[int, List[Tuple[int, ...]]] = {int(v): [] for v in hull.vertices}

  for simp in hull.simplices:
    v0 = exps[int(simp[0])]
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
    a_v = exps[v_idx]
    if len(rays_list) == n_vars:
      ray_sets = [rays_list]
    else:
      # Triangulate non-simplicial pointed cone via interior hyperplane section c_in . x = 1.
      # Since barycenter is strictly interior to Newt(G), every inward normal r at a_v has (barycenter - a_v) . r > 0.
      c_in = barycenter - np.array(a_v, dtype=float)
      dots = [float(np.dot(c_in, r)) for r in rays_list]
      if min(dots) <= 1e-9:
        from scipy.optimize import linprog
        a_ub = [[-float(x) for x in r] + [1.0] for r in rays_list]
        b_ub = [0.0] * len(rays_list)
        res_lp = linprog([0.0] * n_vars + [-1.0], A_ub=a_ub, b_ub=b_ub, bounds=[(-10.0, 10.0)] * n_vars + [(0.0, None)], method="highs")
        if res_lp.success and res_lp.x[-1] > 1e-9:
          c_in = res_lp.x[:n_vars]
          dots = [float(np.dot(c_in, r)) for r in rays_list]
        else:
          continue
      pts_sec = np.array([np.array(r, dtype=float) / d_val for r, d_val in zip(rays_list, dots)])
      centered_s = pts_sec - pts_sec[0]
      _, _, vt_s = np.linalg.svd(centered_s, full_matrices=False)
      proj_s = centered_s @ vt_s[: n_vars - 1].T
      try:
        tri = Delaunay(proj_s)
      except Exception:
        tri = Delaunay(proj_s, qhull_options="QJ")
      ray_sets = [[rays_list[int(i)] for i in s_idx] for s_idx in tri.simplices]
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
    if abs(b_coeff) < 1e-15:
      raise ValueError("Unregularized scaleless pole encountered (0 + 0*eps) in tropical subtraction.")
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

  n_quad = len(nodes)
  grid_sz = 1
  for a_j in a_exps:
    grid_sz *= n_quad if a_j > 0 else n_quad + (-a_j + 1)

  if grid_sz <= 150000:
    try:
      from ._accel import HAS_NUMBA, integrate_tropical_cone_real_jit
      if HAS_NUMBA:
        min_pow = -sum(1 for a_j in a_exps if a_j <= 0) - 1
        t_exps_arr = np.array([e for e, _ in t_terms], dtype=np.int64)
        t_coeffs_arr = np.array([c for _, c in t_terms], dtype=np.float64)
        a_arr = np.array(a_exps, dtype=np.int64)
        b_arr = np.array(b_exps, dtype=np.float64)
        res_arr = integrate_tropical_cone_real_jit(
            n_dim, len(t_terms), t_exps_arr, t_coeffs_arr, a_arr, b_arr,
            d0_half, np.asarray(nodes, dtype=np.float64), np.asarray(weights, dtype=np.float64),
            min_pow, internal_max_pow,
        )
        return {
            min_pow + idx: float(res_arr[idx]) * float(g_idx)
            for idx in range(len(res_arr))
            if abs(res_arr[idx]) > 1e-16
        }
    except Exception:
      pass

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


def _gamma_laurent_series(a0: float, b_eps: float, max_pow: int) -> Dict[int, float]:
  """Fast Laurent expansion of Gamma(a0 + b_eps * eps) up to eps^max_pow via scipy.special."""
  from scipy.special import gamma as sp_gamma, polygamma

  shift = 0
  a_pos = a0
  denom_factors: List[Tuple[float, float]] = []
  while a_pos <= 0.5 and abs(a_pos - round(a_pos)) < 1e-12 and round(a_pos) <= 0:
    denom_factors.append((a_pos, b_eps))
    a_pos += 1.0
    shift += 1

  g0 = float(sp_gamma(a_pos))
  ln_tay = {0: 0.0}
  b_pow = b_eps
  fact = 1.0
  for k in range(1, max_pow + shift + 2):
    fact *= float(k)
    ln_tay[k] = float(polygamma(k - 1, a_pos)) * b_pow / fact
    b_pow *= b_eps

  lim = max_pow + shift + 1
  exp_ser = {0: g0}
  for k in range(1, lim + 1):
    val = 0.0
    for j in range(1, k + 1):
      val += float(j) * ln_tay.get(j, 0.0) * exp_ser.get(k - j, 0.0)
    exp_ser[k] = val / float(k)

  res = exp_ser
  for d_a, d_b in denom_factors:
    inv_d = _ser_div_linear(int(round(d_a)), d_b, max_pow + shift)
    res = _ser_mul(res, inv_d, max_pow + shift)
  return {p: v for p, v in res.items() if p <= max_pow and abs(v) > 1e-16}


def _inv_series(a: Dict[int, float], max_pow: int) -> Dict[int, float]:
  """Invert a Laurent series starting at min_p (0 or -1)."""
  min_p = min(a.keys())
  c0 = a[min_p]
  inv_c0 = 1.0 / c0
  u = {p - min_p: -v * inv_c0 for p, v in a.items() if p > min_p}
  out = {0: 1.0}
  u_pow = {0: 1.0}
  span = max_pow + abs(min_p) + 2
  for _ in range(1, span + 1):
    u_pow = _ser_mul(u_pow, u, span)
    if not u_pow:
      break
    out = _ser_add(out, u_pow, span)
  return {p - min_p: v * inv_c0 for p, v in out.items() if p - min_p <= max_pow and abs(v) > 1e-16}


def _gamma_prefactor_series(d0: int, n_loops: int, nus: Sequence[sp.Expr], max_pow: int) -> Dict[int, float]:
  """Compute Gamma(d/2) / (Gamma((L+1)*d/2 - sum nu) * prod Gamma(nu)) in O(0.05 ms)."""
  from scipy.special import gamma as sp_gamma

  nu_vals = [float(sp.N(nu)) for nu in nus]
  g_num = _gamma_laurent_series(d0 / 2.0, -1.0, max_pow + 2)
  g_den = _gamma_laurent_series((n_loops + 1) * d0 / 2.0 - sum(nu_vals), -(n_loops + 1), max_pow + 2)
  inv_den = _inv_series(g_den, max_pow + 2)
  nu_prod = 1.0
  for nv in nu_vals:
    nu_prod *= float(sp_gamma(nv))
  res = _ser_mul(g_num, inv_den, max_pow)
  return {p: v / nu_prod for p, v in res.items() if p <= max_pow and abs(v) > 1e-15}


class _PolyJet:
  """Truncated multivariate Taylor jet in active diff_vars with complex128 coeffs."""

  __slots__ = ("bounds", "coeffs")

  def __init__(self, bounds: Tuple[int, ...], coeffs: Optional[Dict[Tuple[int, ...], complex]] = None):
    self.bounds = bounds
    self.coeffs = coeffs if coeffs is not None else {}

  @staticmethod
  def const(bounds: Tuple[int, ...], val: complex) -> "_PolyJet":
    if val == 0:
      return _PolyJet(bounds, {})
    return _PolyJet(bounds, {(0,) * len(bounds): complex(val)})

  def __add__(self, other: "_PolyJet") -> "_PolyJet":
    out = dict(self.coeffs)
    for k, v in other.coeffs.items():
      nv = out.get(k, 0j) + v
      if abs(nv) > 1e-16:
        out[k] = nv
      elif k in out:
        del out[k]
    return _PolyJet(self.bounds, out)

  def __sub__(self, other: "_PolyJet") -> "_PolyJet":
    out = dict(self.coeffs)
    for k, v in other.coeffs.items():
      nv = out.get(k, 0j) - v
      if abs(nv) > 1e-16:
        out[k] = nv
      elif k in out:
        del out[k]
    return _PolyJet(self.bounds, out)

  def scale(self, s: complex) -> "_PolyJet":
    if s == 0:
      return _PolyJet(self.bounds, {})
    return _PolyJet(self.bounds, {k: v * s for k, v in self.coeffs.items() if abs(v * s) > 1e-16})

  def __mul__(self, other: "_PolyJet") -> "_PolyJet":
    b = self.bounds
    n = len(b)
    out: Dict[Tuple[int, ...], complex] = {}
    for k1, v1 in self.coeffs.items():
      for k2, v2 in other.coeffs.items():
        ks = tuple(k1[p] + k2[p] for p in range(n))
        if all(ks[p] <= b[p] for p in range(n)):
          out[ks] = out.get(ks, 0j) + v1 * v2
    return _PolyJet(b, {k: v for k, v in out.items() if abs(v) > 1e-16})

  def inv(self) -> "_PolyJet":
    z = (0,) * len(self.bounds)
    c0 = self.coeffs.get(z, 0j)
    inv_c0 = 1.0 / c0
    u = _PolyJet(self.bounds, {k: -v * inv_c0 for k, v in self.coeffs.items() if k != z})
    acc = _PolyJet.const(self.bounds, 1.0)
    upow = _PolyJet.const(self.bounds, 1.0)
    for _ in range(sum(self.bounds)):
      upow = upow * u
      if not upow.coeffs:
        break
      acc = acc + upow
    return acc.scale(inv_c0)

  def exp(self) -> "_PolyJet":
    import cmath

    z = (0,) * len(self.bounds)
    c0 = self.coeffs.get(z, 0j)
    u = _PolyJet(self.bounds, {k: v for k, v in self.coeffs.items() if k != z})
    acc = _PolyJet.const(self.bounds, 1.0)
    upow = _PolyJet.const(self.bounds, 1.0)
    fact = 1.0
    for m in range(1, sum(self.bounds) + 1):
      upow = upow * u
      if not upow.coeffs:
        break
      fact *= float(m)
      acc = acc + upow.scale(1.0 / fact)
    return acc.scale(cmath.exp(c0))


def _jet_det(mat: List[List[_PolyJet]]) -> _PolyJet:
  n = len(mat)
  b = mat[0][0].bounds
  z = (0,) * len(b)
  a = [[mat[i][j] for j in range(n)] for i in range(n)]
  det = _PolyJet.const(b, 1.0)
  for col in range(n):
    piv = max(range(col, n), key=lambda r: abs(a[r][col].coeffs.get(z, 0j)))
    if piv != col:
      a[col], a[piv] = a[piv], a[col]
      det = det.scale(-1.0)
    piv_j = a[col][col]
    det = det * piv_j
    inv_p = piv_j.inv()
    for r in range(col + 1, n):
      fac = a[r][col] * inv_p
      if fac.coeffs:
        for c in range(col, n):
          a[r][c] = a[r][c] - fac * a[col][c]
  return det


def _minkowski_eval_h_target(
    signed_terms, d_shifted, n_shifted, nu_vals, n_dim, d0_half, internal_max_pow, deform_lambda,
    y_fixed: Dict[int, float], diff_orders: Dict[int, int], diff_target: Tuple[int, ...],
) -> Dict[int, complex]:
  """Evaluate complex [y^diff_target] Laurent series of J(y) * G_def(y)^{-d0/2 + eps}."""
  import cmath

  dv = sorted(diff_orders.keys())
  bounds = tuple(diff_orders[jv] for jv in dv)
  zero_e = (0,) * len(bounds)

  def _poly_to_jet(poly_list) -> _PolyJet:
    out: Dict[Tuple[int, ...], complex] = {}
    for y_exp, _, coeff in poly_list:
      sub_e = tuple(y_exp[jv] for jv in dv)
      if any(sub_e[p] > bounds[p] for p in range(len(dv))):
        continue
      rest = complex(coeff)
      for j in range(n_dim):
        if j not in diff_orders and y_exp[j] > 0:
          rest *= y_fixed[j] ** y_exp[j]
      if rest != 0:
        out[sub_e] = out.get(sub_e, 0j) + rest
    return _PolyJet(bounds, {k: v for k, v in out.items() if abs(v) > 1e-16})

  d_jet = _poly_to_jet(d_shifted)
  d_inv = d_jet.inv()
  d_inv2 = d_inv * d_inv
  n_jets = [_poly_to_jet(n_shifted[e]) for e in range(n_dim)]
  eta_jets = [nj * d_inv for nj in n_jets]

  jac_mat: List[List[_PolyJet]] = []
  for e in range(n_dim):
    row_j = []
    for f in range(n_dim):
      d_f_d = _poly_to_jet([(ye, am, cv * float(am[f])) for ye, am, cv in d_shifted if am[f] != 0])
      d_f_ne = _poly_to_jet([(ye, am, cv * float(am[f])) for ye, am, cv in n_shifted[e] if am[f] != 0])
      d_f_eta = (d_f_ne * d_jet - n_jets[e] * d_f_d) * d_inv2
      entry = d_f_eta.scale(-1j * deform_lambda)
      if e == f:
        entry = _PolyJet.const(bounds, 1.0) + entry
      row_j.append(entry)
    jac_mat.append(row_j)

  nu_eta = _PolyJet.const(bounds, 0.0)
  for e in range(n_dim):
    if nu_vals[e] != 0.0:
      nu_eta = nu_eta + eta_jets[e].scale(-1j * deform_lambda * nu_vals[e])
  j_jet = nu_eta.exp() * _jet_det(jac_mat)

  g_jet = _PolyJet.const(bounds, 0.0)
  for y_exp, a_m, coeff in signed_terms:
    c_f = float(coeff)
    sub_e = tuple(y_exp[jv] for jv in dv)
    if any(sub_e[p] > bounds[p] for p in range(len(dv))):
      continue
    rest = c_f
    for j in range(n_dim):
      if j not in diff_orders and y_exp[j] > 0:
        rest *= y_fixed[j] ** y_exp[j]
    if rest == 0.0:
      continue
    ph = _PolyJet.const(bounds, 0.0)
    for e in range(n_dim):
      if a_m[e] != 0:
        ph = ph + eta_jets[e].scale(-1j * deform_lambda * float(a_m[e]))
    g_jet = g_jet + (_PolyJet(bounds, {sub_e: complex(rest)}) * ph.exp())

  g0 = g_jet.coeffs.get(zero_e, 0j)
  ln_g0 = cmath.log(g0)
  g0_base = cmath.exp((-d0_half) * ln_g0)
  base_eps = {0: g0_base}
  cur_b = g0_base
  for m in range(1, internal_max_pow + 1):
    cur_b = cur_b * ln_g0 / float(m)
    base_eps[m] = cur_b

  if not dv:
    j0 = j_jet.coeffs.get(zero_e, 0j)
    return {p: j0 * v for p, v in base_eps.items() if abs(j0 * v) > 1e-16}

  inv_g0 = 1.0 / g0
  u_jet = _PolyJet(bounds, {k: v * inv_g0 for k, v in g_jet.coeffs.items() if k != zero_e})
  g_pow_tay: Dict[Tuple[int, ...], Dict[int, complex]] = {zero_e: base_eps}
  u_pow = _PolyJet.const(bounds, 1.0)
  binom_eps: Dict[int, complex] = {0: 1.0}
  for m in range(1, sum(bounds) + 1):
    u_pow = u_pow * u_jet
    if not u_pow.coeffs:
      break
    fac_m = {0: (-d0_half - float(m - 1)) / float(m), 1: 1.0 / float(m)}
    nb: Dict[int, complex] = {}
    for p1, v1 in binom_eps.items():
      for p2, v2 in fac_m.items():
        if p1 + p2 <= internal_max_pow:
          nb[p1 + p2] = nb.get(p1 + p2, 0j) + v1 * v2
    binom_eps = nb
    term_eps: Dict[int, complex] = {}
    for p1, v1 in base_eps.items():
      for p2, v2 in binom_eps.items():
        if p1 + p2 <= internal_max_pow:
          term_eps[p1 + p2] = term_eps.get(p1 + p2, 0j) + v1 * v2
    for se, cu in u_pow.coeffs.items():
      cur_d = g_pow_tay.setdefault(se, {})
      for ep, cv in term_eps.items():
        cur_d[ep] = cur_d.get(ep, 0j) + cu * cv

  out_ser: Dict[int, complex] = {}
  for k_j, v_j in j_jet.coeffs.items():
    rem_e = tuple(diff_target[p] - k_j[p] for p in range(len(dv)))
    if all(x >= 0 for x in rem_e) and rem_e in g_pow_tay:
      for ep, gv in g_pow_tay[rem_e].items():
        out_ser[ep] = out_ser.get(ep, 0j) + v_j * gv
  return {p: v for p, v in out_ser.items() if abs(v) > 1e-16}


def _integrate_minkowski_cone(
    cone_dict: Dict[str, object],
    u_terms: List[Tuple[Tuple[int, ...], float]],
    f_terms: List[Tuple[Tuple[int, ...], float]],
    nu_vals: List[float],
    n_dim: int,
    d0_half: float,
    nodes: np.ndarray,
    weights: np.ndarray,
    internal_max_pow: int,
    deform_lambda: float,
) -> Dict[int, complex]:
  """Integrate one simplicial cone in Minkowski space with Borinsky +i0^+ contour deformation."""
  a_v = cone_dict["vertex"]
  rays = cone_dict["rays"]
  g_idx = cone_dict["index_g"]
  signed_terms = cone_dict["tilde_terms_signed"]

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

  d_raw: List[Tuple[Tuple[int, ...], Tuple[int, ...], float]] = []
  for a_u, c_u in u_terms:
    for k in range(n_dim):
      a_uk = list(a_u)
      a_uk[k] += 1
      y_exp = tuple(sum(a_uk[p] * rays[j][p] for p in range(n_dim)) for j in range(n_dim))
      d_raw.append((y_exp, tuple(a_uk), c_u))
  for a_f, c_f in f_terms:
    y_exp = tuple(sum(a_f[p] * rays[j][p] for p in range(n_dim)) for j in range(n_dim))
    d_raw.append((y_exp, a_f, abs(c_f)))

  v_min = tuple(min(y_exp[j] for y_exp, _, _ in d_raw) for j in range(n_dim))
  d_shifted = [(tuple(y_exp[j] - v_min[j] for j in range(n_dim)), a_m, c_v) for y_exp, a_m, c_v in d_raw]

  n_shifted: List[List[Tuple[Tuple[int, ...], Tuple[int, ...], float]]] = [[] for _ in range(n_dim)]
  for a_f, c_f in f_terms:
    y_exp = tuple(sum(a_f[p] * rays[j][p] for p in range(n_dim)) - v_min[j] for j in range(n_dim))
    for e in range(n_dim):
      if a_f[e] != 0:
        n_shifted[e].append((y_exp, a_f, float(a_f[e]) * c_f))

  n_quad = len(nodes)
  grid_sz = 1
  for a_j in a_exps:
    grid_sz *= n_quad if a_j > 0 else n_quad + (-a_j + 1)

  if grid_sz <= 150000:
    try:
      from ._accel import HAS_NUMBA, integrate_tropical_cone_minkowski_jit
      if HAS_NUMBA:
        min_pow = -sum(1 for a_j in a_exps if a_j <= 0) - 1
        s_ye = np.array([ye for ye, _, _ in signed_terms], dtype=np.int64)
        s_ae = np.array([am for _, am, _ in signed_terms], dtype=np.int64)
        s_co = np.array([float(c) for _, _, c in signed_terms], dtype=np.float64)
        d_ye = np.array([ye for ye, _, _ in d_shifted], dtype=np.int64)
        d_ae = np.array([am for _, am, _ in d_shifted], dtype=np.int64)
        d_co = np.array([float(c) for _, _, c in d_shifted], dtype=np.float64)
        n_ptr_l = [0]
        n_ye_l, n_ae_l, n_co_l = [], [], []
        for e in range(n_dim):
          for ye, am, c in n_shifted[e]:
            n_ye_l.append(ye)
            n_ae_l.append(am)
            n_co_l.append(float(c))
          n_ptr_l.append(len(n_ye_l))
        n_ye_arr = np.array(n_ye_l, dtype=np.int64) if n_ye_l else np.zeros((0, n_dim), dtype=np.int64)
        n_ae_arr = np.array(n_ae_l, dtype=np.int64) if n_ae_l else np.zeros((0, n_dim), dtype=np.int64)
        n_co_arr = np.array(n_co_l, dtype=np.float64) if n_co_l else np.zeros(0, dtype=np.float64)
        res_arr = integrate_tropical_cone_minkowski_jit(
            n_dim, d0_half, float(deform_lambda), np.asarray(nu_vals, dtype=np.float64),
            s_ye, s_ae, s_co, d_ye, d_ae, d_co,
            np.array(n_ptr_l, dtype=np.int64), n_ye_arr, n_ae_arr, n_co_arr,
            np.array(a_exps, dtype=np.int64), np.array(b_exps, dtype=np.float64),
            np.asarray(nodes, dtype=np.float64), np.asarray(weights, dtype=np.float64),
            min_pow, internal_max_pow,
        )
        return {
            min_pow + idx: complex(res_arr[idx]) * float(g_idx)
            for idx in range(len(res_arr))
            if abs(res_arr[idx]) > 1e-16
        }
    except Exception:
      pass

  def _c_add(a: Dict[int, complex], b: Dict[int, complex]) -> Dict[int, complex]:
    out = dict(a)
    for p, v in b.items():
      if p <= internal_max_pow:
        nv = out.get(p, 0j) + v
        if abs(nv) > 1e-16:
          out[p] = nv
        elif p in out:
          del out[p]
    return out

  def _c_mul(a: Dict[int, complex], b: Dict[int, complex]) -> Dict[int, complex]:
    out: Dict[int, complex] = {}
    for p1, v1 in a.items():
      for p2, v2 in b.items():
        if p1 + p2 <= internal_max_pow:
          out[p1 + p2] = out.get(p1 + p2, 0j) + v1 * v2
    return {p: v for p, v in out.items() if abs(v) > 1e-16}

  def _rec(axis: int, y_fixed: Dict[int, float], diff_orders: Dict[int, int], diff_target: Tuple[int, ...]) -> Dict[int, complex]:
    if axis == n_dim:
      return _minkowski_eval_h_target(
          signed_terms, d_shifted, n_shifted, nu_vals, n_dim, d0_half, internal_max_pow, deform_lambda,
          y_fixed, diff_orders, diff_target,
      )
    a_j = a_exps[axis]
    b_j = b_exps[axis]
    if a_j > 0:
      acc: Dict[int, complex] = {}
      for y_nd, wt in zip(nodes, weights):
        yf = dict(y_fixed)
        yf[axis] = float(y_nd)
        sub_s = _rec(axis + 1, yf, diff_orders, diff_target)
        fac_s = _eval_y_beps_series(float(y_nd), b_j, internal_max_pow)
        sc = (float(y_nd) ** (a_j - 1)) * float(wt)
        acc = _c_add(acc, _c_mul(sub_s, {p: complex(v * sc) for p, v in fac_s.items()}))
      return acc

    k_sub = -a_j
    d_list = sorted(diff_orders.keys())
    f_tay: List[Dict[int, complex]] = []
    for k in range(k_sub + 1):
      if k == 0:
        yf0 = dict(y_fixed)
        yf0[axis] = 0.0
        f_tay.append(_rec(axis + 1, yf0, diff_orders, diff_target))
      else:
        nd = dict(diff_orders)
        nd[axis] = k
        ndv = sorted(nd.keys())
        nt = tuple(k if jv == axis else diff_target[d_list.index(jv)] for jv in ndv)
        f_tay.append(_rec(axis + 1, dict(y_fixed), nd, nt))

    pole_tot: Dict[int, complex] = {}
    for k in range(k_sub + 1):
      inv_p = _ser_div_linear(a_j + k, b_j, internal_max_pow)
      pole_tot = _c_add(pole_tot, _c_mul(f_tay[k], {p: complex(v) for p, v in inv_p.items()}))

    rem_acc: Dict[int, complex] = {}
    for y_nd, wt in zip(nodes, weights):
      yf = dict(y_fixed)
      yf[axis] = float(y_nd)
      fy = _rec(axis + 1, yf, diff_orders, diff_target)
      sub_p: Dict[int, complex] = {}
      yp = 1.0
      for k in range(k_sub + 1):
        sub_p = _c_add(sub_p, {p: v * yp for p, v in f_tay[k].items()})
        yp *= float(y_nd)
      diff_s = _c_add(fy, {p: -v for p, v in sub_p.items()})
      fac_s = _eval_y_beps_series(float(y_nd), b_j, internal_max_pow)
      sc = float(wt) * (float(y_nd) ** (a_j - 1))
      rem_acc = _c_add(rem_acc, _c_mul(diff_s, {p: complex(v * sc) for p, v in fac_s.items()}))
    return _c_add(pole_tot, rem_acc)

  raw = _rec(0, {}, {}, ())
  return {p: v * float(g_idx) for p, v in raw.items()}


def _qmc_ser_mul_batch(a: np.ndarray, b: np.ndarray, min_pow: int, max_pow: int) -> np.ndarray:
  """Vectorized Laurent series multiplication over batch axis 0: shapes (N, L)."""
  n_pts, L = a.shape
  out = np.zeros((n_pts, L), dtype=np.float64)
  for i in range(L):
    p1 = min_pow + i
    ai = a[:, i]
    if not np.any(ai):
      continue
    for j in range(L):
      p = p1 + min_pow + j
      if min_pow <= p <= max_pow:
        out[:, p - min_pow] += ai * b[:, j]
  return out


def _qmc_ser_mul_const(a: np.ndarray, b_1d: np.ndarray, min_pow: int, max_pow: int) -> np.ndarray:
  """Vectorized Laurent series (N, L) multiplied by a constant series (L,)."""
  n_pts, L = a.shape
  out = np.zeros((n_pts, L), dtype=np.float64)
  for j in range(L):
    bj = b_1d[j]
    if bj == 0.0:
      continue
    p2 = min_pow + j
    for i in range(L):
      p = min_pow + i + p2
      if min_pow <= p <= max_pow:
        out[:, p - min_pow] += a[:, i] * bj
  return out


def _qmc_eval_g_pow_batch(
    t_terms: List[Tuple[Tuple[int, ...], float]],
    y_mat: np.ndarray,
    diff_orders: Dict[int, int],
    diff_target: Tuple[int, ...],
    d0_half: float,
    min_pow: int,
    max_pow: int,
) -> np.ndarray:
  """Vectorized [y^diff_target] G_tilde(y)^(-d0/2 + eps) over batch y_mat of shape (N, n_dim)."""
  n_pts, _ = y_mat.shape
  L = max_pow - min_pow + 1
  out = np.zeros((n_pts, L), dtype=np.float64)

  def _fill_base_eps(g_vals: np.ndarray) -> np.ndarray:
    res = np.zeros((n_pts, L), dtype=np.float64)
    base = np.power(g_vals, -d0_half)
    ln_g = np.log(g_vals)
    cur = base.copy()
    if 0 >= min_pow:
      res[:, -min_pow] = cur
    for m in range(1, max_pow + 1):
      cur = cur * ln_g / float(m)
      if m >= min_pow:
        res[:, m - min_pow] = cur
    return res

  diff_vars = sorted(diff_orders.keys())
  if not diff_vars:
    g_vals = np.zeros(n_pts, dtype=np.float64)
    for exp_t, c_f in t_terms:
      term = np.full(n_pts, c_f, dtype=np.float64)
      for j, pw in enumerate(exp_t):
        if pw > 0:
          term *= np.power(y_mat[:, j], pw)
      g_vals += term
    return _fill_base_eps(g_vals)

  if len(diff_vars) == 1:
    jv = diff_vars[0]
    k_max = diff_orders[jv]
    deg_max = max((exp_t[jv] for exp_t, _ in t_terms), default=0)
    c_poly = np.zeros((n_pts, deg_max + 1), dtype=np.float64)
    for exp_t, c_f in t_terms:
      rest = np.full(n_pts, c_f, dtype=np.float64)
      for j, pw in enumerate(exp_t):
        if j != jv and pw > 0:
          rest *= np.power(y_mat[:, j], pw)
      c_poly[:, exp_t[jv]] += rest
    c0 = c_poly[:, 0]
    f_list = [_fill_base_eps(c0)]
    for m in range(1, k_max + 1):
      acc = np.zeros((n_pts, L), dtype=np.float64)
      for r in range(1, min(m, deg_max) + 1):
        cr = c_poly[:, r]
        if not np.any(cr):
          continue
        lin_fac = np.zeros((n_pts, L), dtype=np.float64)
        lin_fac[:, -min_pow] = (float(r) * (-d0_half) - float(m - r)) * cr
        if 1 <= max_pow:
          lin_fac[:, 1 - min_pow] = float(r) * cr
        acc += _qmc_ser_mul_batch(lin_fac, f_list[m - r], min_pow, max_pow)
      acc /= (float(m) * c0[:, None])
      f_list.append(acc)
    return f_list[k_max]

  max_bounds = tuple(diff_orders[jv] for jv in diff_vars)
  u_poly: Dict[Tuple[int, ...], np.ndarray] = {}
  c0 = np.zeros(n_pts, dtype=np.float64)
  for exp_t, c_f in t_terms:
    sub_exp = tuple(exp_t[jv] for jv in diff_vars)
    if any(sub_exp[p] > max_bounds[p] for p in range(len(diff_vars))):
      continue
    rest = np.full(n_pts, c_f, dtype=np.float64)
    for j, pw in enumerate(exp_t):
      if j not in diff_orders and pw > 0:
        rest *= np.power(y_mat[:, j], pw)
    if not any(sub_exp):
      c0 += rest
    else:
      u_poly[sub_exp] = u_poly.get(sub_exp, np.zeros(n_pts, dtype=np.float64)) + rest
  inv_c0 = 1.0 / c0
  u_norm = {e: v * inv_c0 for e, v in u_poly.items() if np.any(np.abs(v) > 1e-16)}
  zero_e = (0,) * len(diff_vars)
  base_eps = _fill_base_eps(c0)
  u_pow: Dict[Tuple[int, ...], np.ndarray] = {zero_e: np.ones(n_pts, dtype=np.float64)}
  binom_eps = np.zeros(L, dtype=np.float64)
  binom_eps[-min_pow] = 1.0
  if diff_target == zero_e:
    out += base_eps
  for m in range(1, sum(max_bounds) + 1):
    u_next: Dict[Tuple[int, ...], np.ndarray] = {}
    for e1, v1 in u_pow.items():
      for e2, v2 in u_norm.items():
        et = tuple(e1[p] + e2[p] for p in range(len(diff_vars)))
        if all(et[p] <= max_bounds[p] for p in range(len(diff_vars))):
          u_next[et] = u_next.get(et, np.zeros(n_pts, dtype=np.float64)) + v1 * v2
    u_pow = u_next
    if not u_pow:
      break
    fac_m = np.zeros(L, dtype=np.float64)
    fac_m[-min_pow] = (-d0_half - float(m - 1)) / float(m)
    if 1 <= max_pow:
      fac_m[1 - min_pow] = 1.0 / float(m)
    nb = np.zeros(L, dtype=np.float64)
    for i in range(L):
      if binom_eps[i] != 0.0:
        for j in range(L):
          p = (min_pow + i) + (min_pow + j)
          if min_pow <= p <= max_pow:
            nb[p - min_pow] += binom_eps[i] * fac_m[j]
    binom_eps = nb
    if diff_target in u_pow:
      out += _qmc_ser_mul_const(base_eps, binom_eps, min_pow, max_pow) * u_pow[diff_target][:, None]
  return out


def _integrate_tropical_cone_qmc(
    cone_dict: Dict[str, object],
    nu_vals: List[float],
    n_dim: int,
    d0_half: float,
    u_shifts: List[np.ndarray],
    internal_max_pow: int,
) -> Tuple[Dict[int, float], Dict[int, float]]:
  """Integrate one simplicial cone via randomized scrambled Sobol QMC with y = u^3 stretching."""
  a_v = cone_dict["vertex"]
  rays = cone_dict["rays"]
  g_idx = float(cone_dict["index_g"])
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

  div_axes = [j for j in range(n_dim) if a_exps[j] <= 0]
  reg_axes = [j for j in range(n_dim) if a_exps[j] > 0]
  min_pow = -len(div_axes) - 1
  L = internal_max_pow - min_pow + 1

  div_cache: Dict[Tuple[int, float], np.ndarray] = {}
  for j in div_axes:
    for k in range(-a_exps[j] + 1):
      sd = _ser_div_linear(a_exps[j] + k, b_exps[j], internal_max_pow)
      arr = np.zeros(L, dtype=np.float64)
      for pw, vl in sd.items():
        if min_pow <= pw <= internal_max_pow:
          arr[pw - min_pow] = vl
      div_cache[(a_exps[j] + k, b_exps[j])] = arr

  def _eval_shift(u_mat: np.ndarray) -> np.ndarray:
    n_pts = u_mat.shape[0]
    y_mat = u_mat
    jac_mat = np.ones_like(u_mat)

    reg_wt = np.zeros((n_pts, L), dtype=np.float64)
    if reg_axes:
      scale_reg = np.ones(n_pts, dtype=np.float64)
      log_arg = np.zeros(n_pts, dtype=np.float64)
      for j in reg_axes:
        scale_reg *= jac_mat[:, j]
        if a_exps[j] > 1:
          scale_reg *= np.power(y_mat[:, j], a_exps[j] - 1)
        if b_exps[j] != 0.0:
          log_arg += b_exps[j] * np.log(y_mat[:, j])
      cur = scale_reg.copy()
      reg_wt[:, -min_pow] = cur
      for m in range(1, internal_max_pow + 1):
        cur = cur * log_arg / float(m)
        reg_wt[:, m - min_pow] = cur
    else:
      reg_wt[:, -min_pow] = 1.0

    def _rec_div(idx: int, y_cur: np.ndarray, diff_orders: Dict[int, int], diff_target: Tuple[int, ...]) -> np.ndarray:
      if idx == len(div_axes):
        g_ser = _qmc_eval_g_pow_batch(t_terms, y_cur, diff_orders, diff_target, d0_half, min_pow, internal_max_pow)
        return _qmc_ser_mul_batch(g_ser, reg_wt, min_pow, internal_max_pow)

      axis = div_axes[idx]
      a_j = a_exps[axis]
      b_j = b_exps[axis]
      k_sub = -a_j
      d_order_list = sorted(diff_orders.keys())

      f_tay_list: List[np.ndarray] = []
      for k in range(k_sub + 1):
        if k == 0:
          y0 = y_cur.copy()
          y0[:, axis] = 0.0
          f_tay_list.append(_rec_div(idx + 1, y0, diff_orders, diff_target))
        else:
          nd = dict(diff_orders)
          nd[axis] = k
          ndv = sorted(nd.keys())
          nt = tuple(k if jv == axis else diff_target[d_order_list.index(jv)] for jv in ndv)
          f_tay_list.append(_rec_div(idx + 1, y_cur, nd, nt))

      pole_total = np.zeros((n_pts, L), dtype=np.float64)
      for k in range(k_sub + 1):
        pole_total += _qmc_ser_mul_const(f_tay_list[k], div_cache[(a_j + k, b_j)], min_pow, internal_max_pow)

      fy_ser = _rec_div(idx + 1, y_cur, diff_orders, diff_target)
      y_ax = y_cur[:, axis]
      sub_poly = np.zeros((n_pts, L), dtype=np.float64)
      yp = np.ones(n_pts, dtype=np.float64)
      for k in range(k_sub + 1):
        sub_poly += f_tay_list[k] * yp[:, None]
        yp *= y_ax
      diff_ser = fy_ser - sub_poly

      fac_ser = np.zeros((n_pts, L), dtype=np.float64)
      sc_ax = jac_mat[:, axis] * np.power(y_ax, a_j - 1)
      ln_ax = b_j * np.log(y_ax)
      cur_ax = sc_ax.copy()
      fac_ser[:, -min_pow] = cur_ax
      for m in range(1, internal_max_pow + 1):
        cur_ax = cur_ax * ln_ax / float(m)
        fac_ser[:, m - min_pow] = cur_ax

      return pole_total + _qmc_ser_mul_batch(diff_ser, fac_ser, min_pow, internal_max_pow)

    res_pts = _rec_div(0, y_mat, {}, ())
    return np.mean(res_pts, axis=0) * g_idx

  shift_vals = np.array([_eval_shift(u_s) for u_s in u_shifts], dtype=np.float64)
  mean_arr = np.mean(shift_vals, axis=0)
  err_arr = (
      np.std(shift_vals, axis=0, ddof=1) / math.sqrt(float(len(u_shifts)))
      if len(u_shifts) > 1
      else np.zeros(L, dtype=np.float64)
  )
  mean_ser = {min_pow + idx: float(mean_arr[idx]) for idx in range(L) if abs(mean_arr[idx]) > 1e-16}
  err_ser = {min_pow + idx: float(err_arr[idx]) for idx in range(L) if err_arr[idx] > 1e-16}
  return mean_ser, err_ser




def tropical_lp_epsilon_eval(
    propagators: Sequence[Tuple[sp.Expr, sp.Expr, sp.Expr]],
    loop_momenta: Sequence[sp.Symbol],
    kin_subs: Dict[sp.Expr, sp.Expr],
    d0: int = 4,
    order_eps: int = 0,
    n_quad: int = 16,
    signature: str = "euclidean",
    deform_lambda: float = 2.0,
    method: str = "auto",
    n_qmc: int = 8192,
    n_qmc_shifts: int = 8,
    seed: int = 42,
) -> Dict[str, object]:
  """Phase 1 Toric/Tropical FOLD Lee-Pomeransky epsilon-expander (Euclidean & Minkowskian +i0^+).

  Supports Gauss-Legendre tensor quadrature with y = u^3 endpoint stretching (E <= 3)
  and randomized scrambled Sobol QMC with statistical error bars (E >= 4 or method='qmc').
  Citing Kaneko-Ueda (2010) and Borinsky (feyntrop, 2023).
  """
  import warnings
  from .feynman_to_mb import symanzik_from_propagators

  sig = signature.lower()
  if sig not in ("euclidean", "minkowski"):
    raise ValueError(f"Unknown signature {signature!r}; expected 'euclidean' or 'minkowski'.")

  u_poly, f_poly, alphas, nus, n_loops = symanzik_from_propagators(
      loop_momenta, propagators, kin_subs=kin_subs, signature=sig
  )
  if sig == "minkowski" and (n_loops % 2 == 1):
    u_poly = sp.expand(-u_poly)
    f_poly = sp.expand(-f_poly)
  nu_vals = [float(sp.N(nu)) for nu in nus]
  g_lp = sp.expand(u_poly + f_poly)
  for _, c in sp.Poly(g_lp, *alphas).terms():
    if c.free_symbols:
      raise ValueError(f"tropical_lp_epsilon_eval requires numeric kinematics; got {c}")

  n_dim = len(alphas)
  if n_dim == 0:
    return {"laurent": {}, "laurent_err": {}, "n_cones": 0, "cone_indices_g": [], "signature": sig, "scaleless": True}

  d0_half = d0 / 2.0
  gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)
  u_nodes = 0.5 * (gl_x + 1.0)
  u_weights = 0.5 * gl_w

  if sig == "euclidean":
    cones = triangulate_normal_fan_exact(g_lp, alphas)
    if not cones:
      return {
          "laurent": {},
          "laurent_err": {},
          "n_cones": 0,
          "cone_indices_g": [],
          "signature": sig,
          "scaleless": True,
          "integration_method": "scaleless_zero",
      }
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
    use_qmc = (method == "qmc") or (method == "auto" and (n_dim >= 5 or (n_dim >= 4 and (n_quad ** n_dim > 65536))))

    total_raw: Dict[int, float] = {}
    total_var: Dict[int, float] = {}
    if use_qmc:
      from scipy.stats import qmc
      r_shifts = max(2, int(n_qmc_shifts))
      m_pow = max(7, int(round(math.log2(max(128, n_qmc // r_shifts)))))
      u_shifts = [
          np.clip(qmc.Sobol(d=n_dim, scramble=True, seed=seed + s_idx).random_base2(m=m_pow), 1e-12, 1.0 - 1e-12)
          for s_idx in range(r_shifts)
      ]
      for cone in cones:
        c_ser, c_err = _integrate_tropical_cone_qmc(cone, nu_vals, n_dim, d0_half, u_shifts, internal_max_pow)
        total_raw = _ser_add(total_raw, c_ser, internal_max_pow)
        for pw, ev in c_err.items():
          total_var[pw] = total_var.get(pw, 0.0) + ev * ev
      integ_mode = f"sobol_qmc_{r_shifts}x{1 << m_pow}"
    else:
      # y = u^2 endpoint stretching eliminates log(y) singularities while preserving high-precision Gauss-Legendre convergence
      nodes = u_nodes ** 2
      weights = u_weights * 2.0 * u_nodes
      for cone in cones:
        c_ser = _integrate_tropical_cone(cone, nu_vals, n_dim, d0_half, nodes, weights, internal_max_pow)
        total_raw = _ser_add(total_raw, c_ser, internal_max_pow)
      integ_mode = f"gauss_legendre_u2_n{n_quad}"

    pref_ser = _gamma_prefactor_series(d0, n_loops, nus, internal_max_pow)
    final_laurent = _ser_mul(total_raw, pref_ser, order_eps)
    final_laurent = {p: v for p, v in final_laurent.items() if p <= order_eps and abs(v) > 1e-12}
    final_err: Dict[int, float] = {}
    if use_qmc:
      for p_out in range(min(final_laurent.keys(), default=0), order_eps + 1):
        v_acc = 0.0
        for q_p, pv in pref_ser.items():
          r_pw = p_out - q_p
          if r_pw in total_var:
            v_acc += (pv * pv) * total_var[r_pw]
        if v_acc > 0.0:
          final_err[p_out] = math.sqrt(v_acc)
    return {
        "laurent": final_laurent,
        "laurent_err": final_err,
        "n_cones": len(cones),
        "cone_indices_g": [c["index_g"] for c in cones],
        "signature": sig,
        "integration_method": integ_mode,
        "references": "Kaneko-Ueda (2010); Borinsky feyntrop (2023)",
    }

  nodes = u_nodes
  weights = u_weights

  if sig == "minkowski" and deform_lambda < 1.0:
    warnings.warn(
        f"deform_lambda={deform_lambda} in Minkowski signature may lead to under-resolved contour deformation near pinch surfaces; deform_lambda >= 2.0 recommended.",
        UserWarning,
        stacklevel=2,
    )

  f_terms = [(tuple(int(e) for e in m), float(sp.N(c))) for m, c in sp.Poly(f_poly, *alphas).terms() if c != 0]
  u_terms = [(tuple(int(e) for e in m), float(sp.N(c))) for m, c in sp.Poly(u_poly, *alphas).terms() if c != 0]
  g_pos_poly = sp.expand(
      sum(abs(c) * sp.Mul(*(alphas[k] ** e[k] for k in range(n_dim))) for e, c in u_terms + f_terms)
  )
  cones = triangulate_normal_fan_exact(g_pos_poly, alphas)
  signed_terms = [(e, sp.Float(c)) for e, c in u_terms + f_terms]
  for cone in cones:
    a_v = cone["vertex"]
    r_set = cone["rays"]
    cone["tilde_terms_signed"] = [
        (tuple(sum((a_m[k] - a_v[k]) * r_set[j][k] for k in range(n_dim)) for j in range(n_dim)), a_m, coeff)
        for a_m, coeff in signed_terms
    ]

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
  total_c: Dict[int, complex] = {}
  for cone in cones:
    c_ser = _integrate_minkowski_cone(
        cone, u_terms, f_terms, nu_vals, n_dim, d0_half, nodes, weights, internal_max_pow, deform_lambda
    )
    for pw, val in c_ser.items():
      if pw <= internal_max_pow:
        total_c[pw] = total_c.get(pw, 0j) + val

  pref_ser = _gamma_prefactor_series(d0, n_loops, nus, internal_max_pow)
  final_c: Dict[int, complex] = {}
  for p1, v1 in total_c.items():
    for p2, v2 in pref_ser.items():
      pw = p1 + p2
      if pw <= order_eps:
        final_c[pw] = final_c.get(pw, 0j) + v1 * v2
  final_c = {p: v for p, v in final_c.items() if p <= order_eps and abs(v) > 1e-12}
  return {
      "laurent": final_c,
      "n_cones": len(cones),
      "cone_indices_g": [c["index_g"] for c in cones],
      "signature": sig,
      "deform_lambda": deform_lambda,
      "references": "Kaneko-Ueda (2010); Borinsky feyntrop (2023)",
  }



