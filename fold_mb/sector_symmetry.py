"""FOLD Phase 1: Automated Feynman Graph & Sector Symmetry Engine.

Implements FOLD Axiom III (Orbit-Lattice Canonicalization) via:
  1. Scaleless sector pruning (Newton-polytope / Symanzik rank-deficiency detection).
  2. Pak's canonical polynomial representation for Symanzik (U, F) pairs, using
     row/column invariant bucketing + greedy lexicographic column-permutation search
     (avoiding O(E!) factorial blowup).
  3. Sector orbit grouping and propagator bijection mapping (pi: S -> S_rep) so
     multi-cut / Laporta IBP reduction only solves one representative per symmetry orbit.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations, permutations, product
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

from .feynman_to_mb import symanzik_from_graph


def is_scaleless_sector(
    u_poly: sp.Expr,
    f_poly: sp.Expr,
    alphas: Sequence[sp.Symbol],
) -> bool:
  """Detect if a sector (U_S, F_S) is scaleless (identically zero in dim. reg.).

  By the Lee-Pomeransky / Pak criterion, a sector is scaleless iff U_S == 0,
  F_S == 0, or Newt(U_S + F_S) lies in a strict affine hyperplane of R^|surv|
  (so a non-trivial scaling direction alpha_i -> t^{w_i} alpha_i leaves all
  monomials of U_S + F_S at the same weight, forcing the integral to vanish).
  """
  u_exp = sp.expand(u_poly)
  f_exp = sp.expand(f_poly)
  if u_exp == 0 or f_exp == 0:
    return True

  surv = [a for a in alphas if a in u_exp.free_symbols or a in f_exp.free_symbols]
  if not surv:
    return True

  p_u = sp.Poly(u_exp, *surv)
  p_f = sp.Poly(f_exp, *surv)
  all_mons = [tuple(int(e) for e in m) for m in p_u.monoms()] + [
      tuple(int(e) for e in m) for m in p_f.monoms()
  ]
  if len(all_mons) <= 1:
    return True

  base = all_mons[0]
  diffs = [[m[j] - base[j] for j in range(len(surv))] for m in all_mons[1:]]
  try:
    import flint
    return flint.fmpz_mat(diffs).rank() < len(surv)
  except Exception:
    return sp.Matrix(diffs).rank() < len(surv)


def _extract_uf_matrix(
    u_poly: sp.Expr,
    f_poly: sp.Expr,
    surv_alphas: Sequence[sp.Symbol],
) -> Tuple[List[Tuple[Tuple[int, str], Tuple[int, ...]]], int]:
  """Convert (U_S, F_S) into tagged exponent rows: ((tag, coeff_str), exp_tuple)."""
  k = len(surv_alphas)
  if k == 0:
    return [], 0
  p_u = sp.Poly(sp.expand(u_poly), *surv_alphas)
  p_f = sp.Poly(sp.expand(f_poly), *surv_alphas)

  rows: List[Tuple[Tuple[int, str], Tuple[int, ...]]] = []
  for m, c in p_u.terms():
    if c != 0:
      rows.append(((0, str(sp.expand(c))), tuple(int(e) for e in m)))
  for m, c in p_f.terms():
    if c != 0:
      rows.append(((1, str(sp.expand(c))), tuple(int(e) for e in m)))
  return rows, k


def canonicalize_symanzik_pak(
    u_poly: sp.Expr,
    f_poly: sp.Expr,
    surv_alphas: Sequence[sp.Symbol],
) -> Tuple[Tuple[Tuple[Tuple[int, str], Tuple[int, ...]], ...], Tuple[int, ...]]:
  """Compute Pak's canonical signature and optimal column permutation for (U_S, F_S).

  Uses FOLD invariant bucketing (column degree profiles across U and F) to partition
  columns into symmetry equivalence classes, then maximizes the sorted monomial matrix
  lexicographically.

  Returns:
      (canonical_rows_tuple, perm) where perm[new_pos] = old_col_idx.
  """
  rows, k = _extract_uf_matrix(u_poly, f_poly, surv_alphas)
  if k == 0:
    return tuple(rows), ()
  if k == 1:
    return tuple(sorted(rows, key=lambda r: (r[1], r[0]), reverse=True)), (0,)

  buckets_map: Dict[tuple, List[int]] = defaultdict(list)
  for c in range(k):
    prof = tuple(sorted((tag, c_str, sum(exp), exp[c]) for (tag, c_str), exp in rows))
    buckets_map[prof].append(c)

  ordered_buckets = [buckets_map[s] for s in sorted(buckets_map.keys(), reverse=True)]

  if all(len(b) == 1 for b in ordered_buckets):
    perm = tuple(b[0] for b in ordered_buckets)
    permed_rows = tuple(
        sorted(
            ((tag_c, tuple(exp[c] for c in perm)) for tag_c, exp in rows),
            key=lambda r: (r[1], r[0]),
            reverse=True,
        )
    )
    return permed_rows, perm

  total_perms = 1
  for b in ordered_buckets:
    for f_i in range(2, len(b) + 1):
      total_perms *= f_i
      if total_perms > 40320:
        break

  if total_perms <= 40320:
    best_rows = None
    best_perm = None
    for bucket_perms in product(*(permutations(b) for b in ordered_buckets)):
      perm = tuple(c for bp in bucket_perms for c in bp)
      cand_rows = tuple(
          sorted(
              ((tag_c, tuple(exp[c] for c in perm)) for tag_c, exp in rows),
              key=lambda r: (r[1], r[0]),
              reverse=True,
          )
      )
      if best_rows is None or cand_rows > best_rows:
        best_rows = cand_rows
        best_perm = perm
    return best_rows, best_perm

  chosen: List[int] = []
  for b in ordered_buckets:
    rem = list(b)
    while rem:
      best_c = None
      best_prefix = None
      for c_cand in rem:
        pref_perm = chosen + [c_cand]
        cand_pref = tuple(
            sorted(
                ((tag_c, tuple(exp[c] for c in pref_perm)) for tag_c, exp in rows),
                key=lambda r: (r[1], r[0]),
                reverse=True,
            )
        )
        if best_prefix is None or cand_pref > best_prefix:
          best_prefix = cand_pref
          best_c = c_cand
      chosen.append(best_c)
      rem.remove(best_c)

  perm = tuple(chosen)
  best_rows = tuple(
      sorted(
          ((tag_c, tuple(exp[c] for c in perm)) for tag_c, exp in rows),
          key=lambda r: (r[1], r[0]),
          reverse=True,
      )
  )
  return best_rows, perm


def find_sector_symmetries_from_uf(
    u_poly: sp.Expr,
    f_poly: sp.Expr,
    alphas: Sequence[sp.Symbol],
    prop_indices: Optional[Sequence[int]] = None,
    min_sector_size: int = 1,
) -> Dict[str, object]:
  """Partition all sub-sectors into scaleless zeros and FOLD symmetry orbits.

  For each sector S subseteq prop_indices, pinches alpha_e = 0 for e not in S,
  prunes scaleless sectors (I_S == 0), and computes Pak's canonical signature to
  group isomorphic sectors into orbits.

  Returns:
      Dict with:
        - 'unique_sectors': list of canonical representative sector tuples
        - 'zero_sectors': list of scaleless sector tuples (I_S == 0)
        - 'orbits': dict {rep_sector: [member_sectors]}
        - 'symmetry_maps': dict {sec: (rep_sector, {sec_prop_idx: rep_prop_idx})}
  """
  alphas = tuple(alphas)
  n_edges = len(alphas)
  p_idx = tuple(sorted(prop_indices)) if prop_indices is not None else tuple(range(n_edges))

  sig_to_rep: Dict[tuple, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
  unique_sectors: List[Tuple[int, ...]] = []
  zero_sectors: List[Tuple[int, ...]] = []
  orbits: Dict[Tuple[int, ...], List[Tuple[int, ...]]] = defaultdict(list)
  symmetry_maps: Dict[Tuple[int, ...], Tuple[Tuple[int, ...], Dict[int, int]]] = {}

  for sz in range(max(1, min_sector_size), len(p_idx) + 1):
    for sec in combinations(p_idx, sz):
      sec_set = set(sec)
      pinch_subs = {alphas[e]: sp.Integer(0) for e in p_idx if e not in sec_set}
      u_sec = sp.expand(u_poly.subs(pinch_subs))
      f_sec = sp.expand(f_poly.subs(pinch_subs))
      surv_alphas = [alphas[e] for e in sec]

      if is_scaleless_sector(u_sec, f_sec, surv_alphas):
        zero_sectors.append(sec)
        continue

      canon_sig, perm = canonicalize_symanzik_pak(u_sec, f_sec, surv_alphas)
      # perm[new_pos] = local_idx in sec; map canonical pos -> sec[perm[pos]]
      if canon_sig not in sig_to_rep:
        sig_to_rep[canon_sig] = (sec, perm)
        unique_sectors.append(sec)
        orbits[sec].append(sec)
        symmetry_maps[sec] = (sec, {e: e for e in sec})
      else:
        rep_sec, rep_perm = sig_to_rep[canon_sig]
        orbits[rep_sec].append(sec)
        # Bijection: canonical pos k corresponds to sec[perm[k]] and rep_sec[rep_perm[k]]
        prop_map = {sec[perm[k]]: rep_sec[rep_perm[k]] for k in range(len(sec))}
        symmetry_maps[sec] = (rep_sec, prop_map)

  return {
      "unique_sectors": unique_sectors,
      "zero_sectors": zero_sectors,
      "orbits": dict(orbits),
      "symmetry_maps": symmetry_maps,
      "total_nonempty_sectors": len(unique_sectors) + sum(len(v) - 1 for v in orbits.values()) + len(zero_sectors),
  }


def find_sector_symmetries(
    edges: Sequence[Tuple[int, int]],
    external_momenta: Optional[Dict[int, sp.Expr]] = None,
    masses2: Optional[Sequence[sp.Expr]] = None,
    kin_subs: Optional[Dict[sp.Expr, sp.Expr]] = None,
    signature: str = "euclidean",
    min_sector_size: int = 1,
) -> Dict[str, object]:
  """Build (U, F) from a Feynman graph and return its FOLD/Pak sector symmetry orbits."""
  u_poly, f_poly, alphas, n_loops = symanzik_from_graph(
      edges,
      external_momenta=external_momenta,
      masses2=masses2,
      kin_subs=kin_subs,
      signature=signature,
  )
  res = find_sector_symmetries_from_uf(u_poly, f_poly, alphas, min_sector_size=min_sector_size)
  res["U"] = u_poly
  res["F"] = f_poly
  res["alphas"] = alphas
  res["n_loops"] = n_loops
  return res


def map_integral_by_symmetry(
    nu_vec: Sequence[int],
    prop_map: Dict[int, int],
) -> Tuple[int, ...]:
  """Map propagator powers nu_vec in sector S to its canonical representative S_rep.

  Works directly for pure-propagator integrals (ISPs == 0) and provides the
  exact propagator index permutation for general Baikov orbit mapping.
  """
  out = [0] * len(nu_vec)
  for src_idx, dst_idx in prop_map.items():
    out[dst_idx] = int(nu_vec[src_idx])
  # Preserve any unmapped ISP entries if they are identical outside prop_map
  mapped_dst = set(prop_map.values())
  for idx, val in enumerate(nu_vec):
    if idx not in prop_map and idx not in mapped_dst:
      out[idx] = int(val)
  return tuple(out)

