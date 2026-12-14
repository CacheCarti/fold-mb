"""FOLD-Bool: Bit-Packed F_2 Boolean Nullstellensatz for Hardware & Formal Verification.

Phase 4 of the universal FOLD roadmap:
  Works directly in the Boolean quotient ring F_2[x_0, ..., x_{n-1}] / <x_i^2 - x_i>:
    - Every square-free monomial is an integer bitmask m.
    - Monomial multiplication is bitwise OR (m1 | m2), enforcing x_i^2 = x_i in 1 op.
    - Polynomial addition is set symmetric difference (^).
    - F_2 Macaulay elimination runs via Python big-int bitset XORs, producing
      exact Nullstellensatz UNSAT / miter equivalence certificates (1 in <gates>).
"""

from itertools import combinations
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple


BoolPoly = FrozenSet[int]


def bool_const(val: int) -> BoolPoly:
  return frozenset({0}) if (val & 1) else frozenset()


def bool_var(idx: int) -> BoolPoly:
  return frozenset({1 << idx})


def bool_add(*polys: Iterable[int]) -> BoolPoly:
  acc: Set[int] = set()
  for p in polys:
    acc.symmetric_difference_update(p)
  return frozenset(acc)


def bool_mul(p1: Iterable[int], p2: Iterable[int]) -> BoolPoly:
  acc: Set[int] = set()
  p2_list = list(p2)
  for m1 in p1:
    for m2 in p2_list:
      m = m1 | m2
      if m in acc:
        acc.remove(m)
      else:
        acc.add(m)
  return frozenset(acc)


def gate_not(a: int, z: int) -> BoolPoly:
  """z + a + 1 = 0 in F_2."""
  return bool_add(bool_var(z), bool_var(a), bool_const(1))


def gate_and(a: int, b: int, z: int) -> BoolPoly:
  """z + a*b = 0 in F_2."""
  return bool_add(bool_var(z), bool_mul(bool_var(a), bool_var(b)))


def gate_xor(a: int, b: int, z: int) -> BoolPoly:
  """z + a + b = 0 in F_2."""
  return bool_add(bool_var(z), bool_var(a), bool_var(b))


def gate_or(a: int, b: int, z: int) -> BoolPoly:
  """z + a + b + a*b = 0 in F_2."""
  return bool_add(bool_var(z), bool_var(a), bool_var(b), bool_mul(bool_var(a), bool_var(b)))


def _squarefree_monoms_up_to_deg(n_vars: int, max_deg: int) -> List[int]:
  out = [0]
  for deg in range(1, min(n_vars, max_deg) + 1):
    for comb in combinations(range(n_vars), deg):
      m = 0
      for idx in comb:
        m |= 1 << idx
      out.append(m)
  return out


def bitpacked_f2_solve(
    row_bitsets: Sequence[int],
    target_bitset: int,
) -> Optional[int]:
  """Bit-packed F_2 Gaussian elimination on Python big-int bitsets.

  Returns combination bitmask `comb` of rows whose XOR equals `target_bitset`,
  or None if `target_bitset` is not in the F_2 row span.
  """
  pivots: Dict[int, Tuple[int, int]] = {}
  for r_idx, r_val in enumerate(row_bitsets):
    cur = int(r_val)
    comb = 1 << r_idx
    while cur:
      piv = cur.bit_length() - 1
      if piv in pivots:
        p_row, p_comb = pivots[piv]
        cur ^= p_row
        comb ^= p_comb
      else:
        pivots[piv] = (cur, comb)
        break

  t_cur = int(target_bitset)
  t_comb = 0
  while t_cur:
    piv = t_cur.bit_length() - 1
    if piv not in pivots:
      return None
    p_row, p_comb = pivots[piv]
    t_cur ^= p_row
    t_comb ^= p_comb
  return t_comb


def bool_nullstellensatz_prove(
    gate_polys: Sequence[BoolPoly],
    n_vars: int,
    target_poly: BoolPoly = frozenset({0}),
    max_deg: int = 3,
    verify: bool = True,
) -> Dict[str, object]:
  """Prove target_poly in <gate_polys> over F_2[x]/<x_i^2 - x_i> via bit-packed Nullstellensatz.

  For formal circuit equivalence / UNSAT, pass target_poly = bool_const(1) (default)
  and include the miter constraint (z1 + z2 + 1 = 0) in gate_polys.
  """
  if not target_poly:
    return {"proven": True, "degree": 0, "n_rows": 0, "n_cols": 0, "certificate_rows": 0}

  gate_degs = [max((m.bit_count() for m in g), default=0) for g in gate_polys]
  d_min = max((m.bit_count() for m in target_poly), default=0)

  for deg in range(d_min, max_deg + 1):
    all_monoms = _squarefree_monoms_up_to_deg(n_vars, deg)
    # Assign highest-degree monomials to highest bit positions so bit_length() eliminates high deg first
    all_monoms.sort(key=lambda m: (m.bit_count(), m))
    col_of = {m: idx for idx, m in enumerate(all_monoms)}

    shifted_specs: List[Tuple[int, int]] = []  # (gate_idx, shift_monom)
    row_bitsets: List[int] = []
    for g_idx, (g_poly, g_deg) in enumerate(zip(gate_polys, gate_degs)):
      if not g_poly or g_deg > deg:
        continue
      max_sh = deg - g_deg
      for sh in _squarefree_monoms_up_to_deg(n_vars, max_sh):
        # Monomial product in F_2[x]/<x^2-x>
        r_mask = 0
        for gm in g_poly:
          prod_m = gm | sh
          if prod_m in col_of:
            r_mask ^= 1 << col_of[prod_m]
        if r_mask:
          row_bitsets.append(r_mask)
          shifted_specs.append((g_idx, sh))

    if not all(tm in col_of for tm in target_poly):
      continue
    target_mask = 0
    for tm in target_poly:
      target_mask ^= 1 << col_of[tm]

    cert_mask = bitpacked_f2_solve(row_bitsets, target_mask)
    if cert_mask is not None:
      cert_count = cert_mask.bit_count()
      if verify:
        recon: Set[int] = set()
        tmp = cert_mask
        while tmp:
          lsb = tmp & -tmp
          r_idx = lsb.bit_length() - 1
          g_idx, sh = shifted_specs[r_idx]
          recon.symmetric_difference_update(bool_mul(gate_polys[g_idx], (sh,)))
          tmp ^= lsb
        if frozenset(recon) != frozenset(target_poly):
          raise RuntimeError("Boolean Nullstellensatz certificate verification failed.")
      return {
          "proven": True,
          "degree": deg,
          "n_rows": len(row_bitsets),
          "n_cols": len(all_monoms),
          "certificate_rows": cert_count,
      }

  return {"proven": False, "degree": max_deg, "n_rows": 0, "n_cols": 0, "certificate_rows": 0}
