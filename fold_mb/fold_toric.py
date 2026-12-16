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
) -> Dict[str, object]:
  """Construct the exact Markov basis for a row_sums x col_sums contingency table in Z^n.

  Uses pure-integer FOLD LLL lattice basis + 2x2 basic moves (zero polynomial Groebner).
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
  }

