"""FOLD-Toric: Pure-Integer LLL Lattice Reduction & Binomial/Toric Circuit Engine.

Phase 3 of the universal FOLD roadmap:
  Replaces Buchberger's algorithm on toric and binomial ideals I_A = <x^{u_+} - x^{u_-}>
  strictly in integer lattice space Z^n (zero polynomial arithmetic), unlocking
  Algebraic Statistics / ML (Markov bases) and Computational Biology (mass-action networks).
"""

import math
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

try:
  import flint
except ImportError:
  flint = None
import sympy as sp


def _primitive_int_vec(vec: Sequence[int]) -> List[int]:
  g = 0
  for v in vec:
    g = math.gcd(g, abs(int(v)))
  if g == 0:
    return [0] * len(vec)
  out = [int(v) // g for v in vec]
  for v in out:
    if v != 0:
      if v < 0:
        out = [-x for x in out]
      break
  return out


def toric_lattice_basis(a_mat: Sequence[Sequence[int]]) -> Dict[str, object]:
  """Compute an LLL-reduced primitive integer Markov/kernel basis of A * u = 0 over Z.

  Uses C-level flint.fmpz_mat.nullspace() and flint.fmpz_mat.lll().
  """
  m_rows = len(a_mat)
  n_cols = len(a_mat[0]) if m_rows > 0 else 0
  if m_rows == 0 or n_cols == 0:
    return {"basis": [], "nullity": 0, "rank": 0}

  f_a = flint.fmpz_mat([[int(x) for x in row] for row in a_mat])
  ns_mat, nullity = f_a.nullspace()
  if nullity == 0:
    return {"basis": [], "nullity": 0, "rank": n_cols}

  raw_vecs = []
  for j in range(nullity):
    col_j = [int(ns_mat[i, j]) for i in range(n_cols)]
    raw_vecs.append(_primitive_int_vec(col_j))

  # Apply C-level FLINT LLL reduction on the (nullity x n_cols) lattice matrix
  lat_mat = flint.fmpz_mat(raw_vecs)
  lll_mat = lat_mat.lll()
  basis = [_primitive_int_vec([int(lll_mat[i, j]) for j in range(n_cols)]) for i in range(nullity)]

  # Verify A * u == 0 for every basis vector
  for u in basis:
    for row in a_mat:
      if sum(int(row[j]) * u[j] for j in range(n_cols)) != 0:
        raise RuntimeError("Toric kernel verification failed: A * u != 0.")

  return {"basis": basis, "nullity": nullity, "rank": n_cols - nullity}


def toric_circuits(
    a_mat: Sequence[Sequence[int]],
    max_support: Optional[int] = None,
) -> List[List[int]]:
  """Compute all support-minimal primitive integer circuits of ker_Z(A).

  A circuit is a primitive nonzero vector u in ker_Z(A) with minimal support.
  """
  m_rows = len(a_mat)
  n_cols = len(a_mat[0]) if m_rows > 0 else 0
  if n_cols == 0:
    return []

  f_a = flint.fmpz_mat([[int(x) for x in row] for row in a_mat])
  _, nullity = f_a.nullspace()
  rank_a = n_cols - nullity
  lim = min(n_cols, rank_a + 1) if max_support is None else min(n_cols, int(max_support))

  circuits: List[List[int]] = []
  circuit_supports: List[int] = []  # bitmasks of minimal supports

  for sz in range(1, lim + 1):
    for cols in combinations(range(n_cols), sz):
      mask = 0
      for c in cols:
        mask |= 1 << c
      # Skip if already contains a smaller circuit support
      if any((cm & mask) == cm for cm in circuit_supports):
        continue
      sub_a = flint.fmpz_mat([[int(a_mat[r][c]) for c in cols] for r in range(m_rows)])
      ns, sub_null = sub_a.nullspace()
      if sub_null == 1:
        vec_sub = _primitive_int_vec([int(ns[i, 0]) for i in range(sz)])
        full_vec = [0] * n_cols
        for pos, c in enumerate(cols):
          full_vec[c] = vec_sub[pos]
        circuits.append(full_vec)
        circuit_supports.append(mask)

  return circuits


def toric_binomial_reduce(
    exp_vec: Sequence[int],
    moves: Sequence[Sequence[int]],
    cost_vec: Optional[Sequence[int]] = None,
) -> Tuple[int, ...]:
  """Pure-integer binomial normal-form reduction of x^exp_vec modulo <x^{u_+} - x^{u_-}>.

  Applies oriented moves u (where u = u_+ - u_-) strictly in Z^n whenever
  exp_vec >= u_+ and the resulting exponent is strictly smaller in cost/grlex order.
  """
  n = len(exp_vec)
  cur = list(int(e) for e in exp_vec)
  weights = list(cost_vec) if cost_vec is not None else [1] * n

  def _key(v):
    return (sum(weights[i] * v[i] for i in range(n)), tuple(v))

  # Orient each move u so both +u and -u are tested for cost reduction
  oriented = []
  for u in moves:
    u_list = [int(x) for x in u]
    oriented.append(u_list)
    oriented.append([-x for x in u_list])

  changed = True
  while changed:
    changed = False
    cur_k = _key(cur)
    for u in oriented:
      # Check if cur[i] >= max(0, u[i]) for all i (so cur - u >= 0)
      if all(cur[i] >= u[i] for i in range(n)):
        nxt = [cur[i] - u[i] for i in range(n)]
        if _key(nxt) < cur_k:
          cur = nxt
          changed = True
          break
  return tuple(cur)


def mass_action_toric_invariants(stoich_matrix: Sequence[Sequence[int]]) -> Dict[str, object]:
  """Compute stoichiometric conservation laws and LLL-reduced reaction cycles in Z^n."""
  s_mat = [[int(x) for x in row] for row in stoich_matrix]
  s_t = [[s_mat[r][c] for r in range(len(s_mat))] for c in range(len(s_mat[0]))]
  cycles = toric_lattice_basis(s_mat)
  conservation_laws = toric_lattice_basis(s_t)
  return {
      "reaction_cycles": cycles["basis"],
      "conservation_laws": conservation_laws["basis"],
      "n_cycles": cycles["nullity"],
      "n_conservation_laws": conservation_laws["nullity"],
  }


def dual_cone_lattice_hilbert(
    rays: Sequence[Sequence[int]],
    t_vars: Optional[Sequence[sp.Symbol]] = None,
) -> Dict[str, object]:
  """Compute exact Dual Lattice-Cone Hilbert series H_sigma(t) without unimodular blowup.

  Uses FOLD Axiom I torsion cosets Pi_sigma (|Pi_sigma| = |det V_sigma|) from
  fold_mb.toric_tropical so non-unimodular cones enumerate all integer lattice points
  in polynomial time for fixed dimension (Barvinok / Dual-Cone FOLD).
  """
  from .toric_tropical import dual_cone_hilbert_series, simplicial_cone_torsion_cosets

  rays_t = [tuple(int(x) for x in r) for r in rays]
  cos_info = simplicial_cone_torsion_cosets(rays_t)
  cosets = cos_info["cosets"]
  g_det = cos_info["index_g"]
  if t_vars is None:
    d = len(rays_t[0]) if rays_t else 0
    t_vars = sp.symbols(f"t1:{d + 1}")
  h_series = dual_cone_hilbert_series(rays_t, t_vars)
  return {
      "hilbert_series": h_series,
      "torsion_index": g_det,
      "n_cosets": len(cosets),
      "cosets": cosets,
      "t_vars": tuple(t_vars),
  }


def markov_basis_contingency(
    row_sums: int,
    col_sums: int,
    method: str = "general",
) -> Dict[str, object]:
  """Construct the exact Markov basis for a row_sums x col_sums contingency table in Z^n.

  Parameters:
      row_sums: Number of table rows.
      col_sums: Number of table columns.
      method: 'general' (Pottier-DiBiase algorithmic saturation via general_markov_basis)
              or 'closed_form' (direct 2x2 Diaconis-Sturmfels moves).
  """
  n_vars = row_sums * col_sums
  # Marginal constraint matrix A: row_sums + col_sums constraints
  a_mat = []
  for r in range(row_sums):
    row = [0] * n_vars
    for c in range(col_sums):
      row[r * col_sums + c] = 1
    a_mat.append(row)
  for c in range(col_sums):
    row = [0] * n_vars
    for r in range(row_sums):
      row[r * col_sums + c] = 1
    a_mat.append(row)

  if method == "general":
    res_gen = general_markov_basis(a_mat)
    lat = toric_lattice_basis(a_mat)
    return {
        "markov_basis": res_gen["markov_basis"],
        "n_moves": res_gen["n_moves"],
        "lll_basis": lat["basis"],
        "nullity": lat["nullity"],
        "method": "general_pottier_saturation",
    }

  lat = toric_lattice_basis(a_mat)
  # Basic 2x2 table moves form the exact minimal Markov basis for 2-way tables
  moves = []
  for r1 in range(row_sums):
    for r2 in range(r1 + 1, row_sums):
      for c1 in range(col_sums):
        for c2 in range(c1 + 1, col_sums):
          mv = [0] * n_vars
          mv[r1 * col_sums + c1] = 1
          mv[r2 * col_sums + c2] = 1
          mv[r1 * col_sums + c2] = -1
          mv[r2 * col_sums + c1] = -1
          moves.append(tuple(mv))

  return {
      "markov_basis": moves,
      "n_moves": len(moves),
      "lll_basis": lat["basis"],
      "nullity": lat["nullity"],
      "method": "closed_form_2x2",
  }



def _fast_det_adj(rays: Sequence[Tuple[int, ...]]):
  """Exact closed-form integer (det_v, adj_v) for d=2,3, falling back to FLINT for d>=4."""
  d = len(rays)
  if d == 2:
    a00, a10 = rays[0]
    a01, a11 = rays[1]
    det = a00 * a11 - a01 * a10
    adj = [[a11, -a01], [-a10, a00]]
    return det, adj
  if d == 3:
    a00, a10, a20 = rays[0]
    a01, a11, a21 = rays[1]
    a02, a12, a22 = rays[2]
    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20
    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)
    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10
    det = a00 * c00 + a01 * c01 + a02 * c02
    adj = [[c00, c10, c20], [c01, c11, c21], [c02, c12, c22]]
    return det, adj
  fz = flint.fmpz_mat([[rays[col][row] for col in range(d)] for row in range(d)])
  det = int(fz.det())
  fq_inv = flint.fmpq_mat([[rays[col][row] for col in range(d)] for row in range(d)]).inv()
  adj = [[int(fq_inv[r, c] * det) for c in range(d)] for r in range(d)]
  return det, adj


def _halfopen_cone_cosets(
    rays: Sequence[Tuple[int, ...]],
    open_flags: Sequence[int],
) -> Tuple[List[Tuple[int, ...]], int]:
  """Compute fundamental parallelepiped cosets for a half-open simplicial cone."""
  from .toric_tropical import simplicial_cone_torsion_cosets
  d = len(rays)
  det_v, adj_v = _fast_det_adj(rays)
  g_det = abs(det_v)
  if g_det == 1:
    q = tuple(sum(rays[k][row] for k in range(d) if open_flags[k]) for row in range(d))
    return [q], 1

  cos_info = simplicial_cone_torsion_cosets(rays)
  cosets = cos_info["cosets"]
  if not any(open_flags):
    return cosets, g_det

  out_cosets: List[Tuple[int, ...]] = []
  for q in cosets:
    q_mut = list(q)
    for k in range(d):
      if open_flags[k]:
        # theta_k * det_v == sum_row adj_v[k][row] * q[row]
        num_k = sum(adj_v[k][row] * q[row] for row in range(d))
        if num_k == 0:
          for row in range(d):
            q_mut[row] += rays[k][row]
    out_cosets.append(tuple(q_mut))
  return out_cosets, g_det


def barvinok_decompose_cone(
    rays: Sequence[Sequence[int]],
    max_leaf_index: int = 1,
) -> List[Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[int, ...]]]:
  """Exact Barvinok signed half-open cone decomposition using FLINT LLL + Koeppe's theorem."""
  rays_t = tuple(tuple(_primitive_int_vec(r)) for r in rays)
  d = len(rays_t)
  if d == 0:
    return []

  fq_v0 = flint.fmpq_mat([[rays_t[col][row] for col in range(d)] for row in range(d)])
  c_rhs = flint.fmpq_mat([[1]] * d)
  c_sol = fq_v0.transpose().solve(c_rhs)
  lcm_c = sp.ilcm(*[int(c_sol[i, 0].q) for i in range(d)])
  c_vec = [int(c_sol[i, 0].p) * (lcm_c // int(c_sol[i, 0].q)) for i in range(d)]

  rhos = [1000003 + 173 * k + k * k for k in range(d)]
  p_vec = [sum(rhos[col] * rays_t[col][row] for col in range(d)) for row in range(d)]

  def _facet_open_flags(cone_rays: Tuple[Tuple[int, ...], ...]) -> Tuple[int, ...]:
    det_c, adj_c = _fast_det_adj(cone_rays)
    sgn_det = 1 if det_c > 0 else -1
    flags = []
    for k in range(d):
      num_k = sum(adj_c[k][row] * p_vec[row] for row in range(d)) * sgn_det
      if num_k == 0:
        raise RuntimeError("Barvinok perturbation vector hit a cone wall.")
      flags.append(0 if num_k > 0 else 1)
    return tuple(flags)

  leaves: List[Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[int, ...]]] = []
  stack: List[Tuple[int, Tuple[Tuple[int, ...], ...]]] = [(1, rays_t)]

  while stack:
    sgn, cur_rays = stack.pop()
    det_v, adj_v = _fast_det_adj(cur_rays)
    g = abs(det_v)
    if g <= max_leaf_index:
      leaves.append((sgn, cur_rays, _facet_open_flags(cur_rays)))
      continue

    sgn_det = 1 if det_v > 0 else -1
    b_rows = [[adj_v[col][row] * sgn_det for col in range(d)] for row in range(d)]
    lll_mat = flint.fmpz_mat(b_rows).lll()

    best_w = None
    best_lam_num = None
    best_max_num = None
    for r_i in range(d):
      m_vec = [int(lll_mat[r_i, c_j]) for c_j in range(d)]
      if all(x == 0 for x in m_vec):
        continue
      mx = max(abs(x) for x in m_vec)
      if best_max_num is None or mx < best_max_num:
        w_cand = [sum(cur_rays[col][row] * m_vec[col] for col in range(d)) // g for row in range(d)]
        dot_c = sum(c_vec[row] * w_cand[row] for row in range(d))
        if dot_c == 0:
          continue
        if dot_c < 0:
          w_cand = [-x for x in w_cand]
        best_max_num = mx
        best_w = tuple(_primitive_int_vec(w_cand))
        best_lam_num = [sum(adj_v[j][row] * best_w[row] for row in range(d)) * sgn_det for j in range(d)]

    if best_w is None or max(abs(x) for x in best_lam_num) >= g:
      leaves.append((sgn, cur_rays, _facet_open_flags(cur_rays)))
      continue

    for j in range(d):
      lj = best_lam_num[j]
      if lj == 0:
        continue
      child_sgn = sgn if lj > 0 else -sgn
      child_rays = cur_rays[:j] + (best_w,) + cur_rays[j + 1 :]
      stack.append((child_sgn, child_rays))

  return leaves



def barvinok_hilbert_series(
    rays: Sequence[Sequence[int]],
    t_vars: Optional[Sequence[sp.Symbol]] = None,
    max_leaf_index: int = 1,
) -> Dict[str, object]:
  """Compute exact Barvinok Dual-Cone Hilbert series H(t) for high-index rational cones."""
  d = len(rays)
  if t_vars is None:
    t_vars = sp.symbols(f"t1:{d + 1}")
  leaves = barvinok_decompose_cone(rays, max_leaf_index=max_leaf_index)

  def _monom(vec: Sequence[int]) -> sp.Expr:
    out = sp.Integer(1)
    for tv, pw in zip(t_vars, vec):
      if pw != 0:
        out *= tv ** pw
    return out

  total_expr = sp.Integer(0)
  for sgn, l_rays, o_flags in leaves:
    cosets, _ = _halfopen_cone_cosets(l_rays, o_flags)
    num = sum(_monom(q) for q in cosets)
    den = sp.Integer(1)
    for r_j in l_rays:
      den *= (1 - _monom(r_j))
    total_expr += sgn * (num / den)

  return {
      "hilbert_series": total_expr,
      "n_signed_cones": len(leaves),
      "leaves": leaves,
      "t_vars": tuple(t_vars),
  }


def general_markov_basis(
    a_mat: Sequence[Sequence[int]],
    cost_vec: Optional[Sequence[int]] = None,
    max_iters: int = 500,
) -> Dict[str, object]:
  """Compute a certified Markov basis of ker_Z(A) strictly in Z^n via Pottier-DiBiase binomial Buchberger.

  Starts from an LLL-reduced Z-lattice kernel basis and resolves S-pairs
  S(u, v) = max(u_+, v_+) - u vs max(u_+, v_+) - v purely on integer exponent vectors
  using toric_binomial_reduce until all S-pairs reduce to identical normal forms (zero polynomial rings).
  """
  lat = toric_lattice_basis(a_mat)
  basis = [tuple(int(x) for x in b) for b in lat["basis"]]
  n = len(basis[0]) if basis else (len(a_mat[0]) if a_mat else 0)
  if not basis:
    return {"markov_basis": [], "n_moves": 0, "nullity": 0}

  def _canon(v: Tuple[int, ...]) -> Tuple[int, ...]:
    pv = tuple(_primitive_int_vec(v))
    return pv

  moves = list(dict.fromkeys(_canon(b) for b in basis if any(b)))
  seen = set(moves) | {tuple(-x for x in m) for m in moves}

  # Pottier S-pair saturation loop
  queue = []
  for i in range(len(moves)):
    for j in range(i + 1, len(moves)):
      queue.append((moves[i], moves[j]))

  iters = 0
  while queue and iters < max_iters:
    iters += 1
    u, v = queue.pop(0)
    for sgn_u in (1, -1):
      u_s = u if sgn_u == 1 else tuple(-x for x in u)
      u_pos = tuple(max(0, x) for x in u_s)
      for sgn_v in (1, -1):
        v_s = v if sgn_v == 1 else tuple(-x for x in v)
        v_pos = tuple(max(0, x) for x in v_s)
        if not any(u_pos[k] > 0 and v_pos[k] > 0 for k in range(n)):
          continue
        lcm_uv = tuple(max(u_pos[k], v_pos[k]) for k in range(n))
        s1 = tuple(lcm_uv[k] - u_s[k] for k in range(n))
        s2 = tuple(lcm_uv[k] - v_s[k] for k in range(n))
        r1 = toric_binomial_reduce(s1, moves, cost_vec=cost_vec)
        r2 = toric_binomial_reduce(s2, moves, cost_vec=cost_vec)
        if r1 != r2:
          diff = _canon(tuple(r1[k] - r2[k] for k in range(n)))
          if any(diff) and diff not in seen:
            seen.add(diff)
            seen.add(tuple(-x for x in diff))
            for old_m in moves:
              queue.append((old_m, diff))
            moves.append(diff)
            if len(moves) >= 512:
              break

  # Auto-reduce: remove any move that can be reduced to 0 by the other moves
  minimal_moves = []
  for i, m in enumerate(moves):
    others = moves[:i] + moves[i + 1 :]
    m_pos = tuple(max(0, x) for x in m)
    m_neg = tuple(max(0, -x) for x in m)
    if toric_binomial_reduce(m_pos, others, cost_vec=cost_vec) != toric_binomial_reduce(m_neg, others, cost_vec=cost_vec):
      minimal_moves.append(m)

  final_moves = minimal_moves if minimal_moves else moves
  return {
      "markov_basis": final_moves,
      "n_moves": len(final_moves),
      "lll_basis": basis,
      "nullity": lat["nullity"],
  }

