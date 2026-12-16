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
    n_cols: Optional[int] = None,
) -> Optional[int]:
  """Bit-packed F_2 Gaussian elimination on C++20 64-bit words or Python big-int bitsets.

  Returns combination bitmask `comb` of rows whose XOR equals `target_bitset`,
  or None if `target_bitset` is not in the F_2 row span.
  """
  try:
    from ._accel import HAS_CPP_CORE, _core
    if HAS_CPP_CORE and hasattr(_core, "f2_bitpacked_solve") and len(row_bitsets) >= 32:
      max_b = max([int(target_bitset).bit_length()] + [int(r).bit_length() for r in row_bitsets])
      nc = n_cols if n_cols is not None else max(1, max_b)
      n_cw = (nc + 63) // 64
      mask64 = (1 << 64) - 1
      r_words = [[(int(r) >> (64 * w)) & mask64 for w in range(n_cw)] for r in row_bitsets]
      t_words = [(int(target_bitset) >> (64 * w)) & mask64 for w in range(n_cw)]
      ok, comb_words = _core.f2_bitpacked_solve(nc, r_words, t_words)
      if not ok:
        return None
      comb_int = 0
      for w, cw in enumerate(comb_words):
        comb_int |= int(cw) << (64 * w)
      return comb_int
  except Exception:
    pass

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


def _gate_boolean_poly_z(op: str, inputs: Sequence[int]) -> Dict[int, int]:
  """Exact Z[x]/<x^2-x> polynomial for a logic gate using bitmask monomials."""
  op_u = op.upper()
  if op_u == "BUF":
    return {1 << inputs[0]: 1}
  if op_u == "NOT":
    return {0: 1, 1 << inputs[0]: -1}
  a, b = inputs[0], inputs[1]
  ma, mb, mab = 1 << a, 1 << b, (1 << a) | (1 << b)
  if op_u == "AND":
    return {mab: 1}
  if op_u == "NAND":
    return {0: 1, mab: -1}
  if op_u == "XOR":
    if a == b:
      return {}
    return {ma: 1, mb: 1, mab: -2}
  if op_u == "XNOR":
    if a == b:
      return {0: 1}
    return {0: 1, ma: -1, mb: -1, mab: 2}
  if op_u == "OR":
    if a == b:
      return {ma: 1}
    return {ma: 1, mb: 1, mab: -1}
  if op_u == "NOR":
    if a == b:
      return {0: 1, ma: -1}
    return {0: 1, ma: -1, mb: -1, mab: 1}
  raise ValueError(f"Unsupported gate op: {op}")


def verify_arithmetic_circuit_dag(
    gates: Sequence[Tuple[str, int, Tuple[int, ...]]],
    a_bits: Sequence[int],
    b_bits: Sequence[int],
    z_bits: Sequence[int],
    exact_integer: bool = True,
) -> Dict[str, object]:
  """Verify an arithmetic multiplier netlist via FOLD DAG Topological Gate-Cone Peeling.

  Peels gates in reverse topological order (primary outputs -> primary inputs) in
  Z[x]/<x_i^2 - x_i> (or mod 2^W) using bitmask monomials m1 | m2. Carry-save and
  full-adder nonlinear cross-terms cancel locally in O(gates) time, bypassing the
  exponential blowup of SAT/CDCL solvers (CaDiCaL, Z3) on 64-bit multipliers.
  """
  import time
  t0 = time.perf_counter()

  if exact_integer and gates:
    try:
      from ._accel import HAS_CPP_CORE, _core
      from .finite_field import PRIMES_61
      if HAS_CPP_CORE and hasattr(_core, "verify_arithmetic_circuit_dag"):
        op_code = {"BUF": 0, "NOT": 1, "AND": 2, "NAND": 3, "XOR": 4, "XNOR": 5, "OR": 6, "NOR": 7}
        ops_arr, out_arr, in0_arr, in1_arr = [], [], [], []
        max_v = max([0] + list(a_bits) + list(b_bits) + list(z_bits))
        for op, out_v, ins in gates:
          oc = op_code[op.upper()]
          ops_arr.append(oc)
          out_arr.append(int(out_v))
          i0 = int(ins[0])
          i1 = int(ins[1]) if len(ins) > 1 else i0
          in0_arr.append(i0)
          in1_arr.append(i1)
          if out_v > max_v: max_v = out_v
          if i0 > max_v: max_v = i0
          if i1 > max_v: max_v = i1
        n_primes = max(2, (len(z_bits) + 65) // 60)
        use_primes = list(PRIMES_61[:n_primes])
        proven, rem_nz, max_act = _core.verify_arithmetic_circuit_dag(
            max_v, ops_arr, out_arr, in0_arr, in1_arr,
            list(a_bits), list(b_bits), list(z_bits), use_primes,
        )
        return {
            "proven": bool(proven),
            "n_gates": len(gates),
            "n_bits": len(a_bits),
            "max_intermediate_terms": int(max_act),
            "residual_terms": int(rem_nz),
            "t_total": time.perf_counter() - t0,
            "backend": "cpp_core_dag_gate_cone_peel",
        }
    except Exception:
      pass

  from collections import defaultdict

  spec: Dict[int, int] = {}
  var_monoms: Dict[int, Set[int]] = defaultdict(set)

  def _add_term(m: int, delta: int) -> None:
    nv = spec.get(m, 0) + delta
    if mod_val is not None:
      nv %= mod_val
    if nv == 0:
      if m in spec:
        del spec[m]
        tmp = m
        while tmp:
          lsb = tmp & -tmp
          var_monoms[lsb.bit_length() - 1].discard(m)
          tmp ^= lsb
    else:
      is_new = m not in spec
      spec[m] = nv
      if is_new:
        tmp = m
        while tmp:
          lsb = tmp & -tmp
          var_monoms[lsb.bit_length() - 1].add(m)
          tmp ^= lsb

  mod_val = None if exact_integer else (1 << len(z_bits))
  for k, zk in enumerate(z_bits):
    _add_term(1 << zk, 1 << k)
  for i, ai in enumerate(a_bits):
    for j, bj in enumerate(b_bits):
      _add_term((1 << ai) | (1 << bj), -(1 << (i + j)))

  max_poly_terms = len(spec)
  for op, out_v, ins in reversed(gates):
    mons_with_v = var_monoms.get(out_v)
    if not mons_with_v:
      continue
    out_bit = 1 << out_v
    q_terms = [(m ^ out_bit, spec[m]) for m in list(mons_with_v)]
    for m_q, c_q in q_terms:
      _add_term(m_q | out_bit, -c_q)

    g_poly = _gate_boolean_poly_z(op, ins)
    for m_q, c_q in q_terms:
      for m_g, c_g in g_poly.items():
        _add_term(m_q | m_g, c_q * c_g)

    if len(spec) > max_poly_terms:
      max_poly_terms = len(spec)

  proven = len(spec) == 0
  return {
      "proven": proven,
      "n_gates": len(gates),
      "n_bits": len(a_bits),
      "max_intermediate_terms": max_poly_terms,
      "residual_terms": len(spec),
      "t_total": time.perf_counter() - t0,
      "backend": "fold_dag_gate_cone_peel",
  }



def build_multiplier_netlist(
    n_bits: int,
    arch: str = "ripple",
    inject_bug: bool = False,
) -> Tuple[List[Tuple[str, int, Tuple[int, ...]]], List[int], List[int], List[int]]:
  """Construct an n_bits x n_bits hardware multiplier gate netlist (ripple or wallace)."""
  a_bits = list(range(0, n_bits))
  b_bits = list(range(n_bits, 2 * n_bits))
  next_var = 2 * n_bits
  gates: List[Tuple[str, int, Tuple[int, ...]]] = []

  def _new_var() -> int:
    nonlocal next_var
    v = next_var
    next_var += 1
    return v

  def _add_ha(x: int, y: int) -> Tuple[int, int]:
    s = _new_var()
    c = _new_var()
    gates.append(("XOR", s, (x, y)))
    gates.append(("AND", c, (x, y)))
    return s, c

  def _add_fa(x: int, y: int, cin: int) -> Tuple[int, int]:
    t1 = _new_var()
    s = _new_var()
    c1 = _new_var()
    c2 = _new_var()
    cout = _new_var()
    gates.append(("XOR", t1, (x, y)))
    gates.append(("XOR", s, (t1, cin)))
    gates.append(("AND", c1, (x, y)))
    gates.append(("AND", c2, (t1, cin)))
    gates.append(("OR", cout, (c1, c2)))
    return s, cout

  pp: List[List[int]] = [[] for _ in range(2 * n_bits)]
  for i in range(n_bits):
    for j in range(n_bits):
      v = _new_var()
      if inject_bug and i == n_bits - 1 and j == n_bits - 1:
        gates.append(("NAND", v, (a_bits[i], b_bits[j])))
      else:
        gates.append(("AND", v, (a_bits[i], b_bits[j])))
      pp[i + j].append(v)

  z_bits: List[int] = []
  if arch == "wallace":
    for k in range(2 * n_bits):
      while len(pp[k]) >= 3:
        x, y, c_in = pp[k].pop(0), pp[k].pop(0), pp[k].pop(0)
        s, c_out = _add_fa(x, y, c_in)
        pp[k].append(s)
        if k + 1 < 2 * n_bits:
          pp[k + 1].append(c_out)
      while len(pp[k]) == 2:
        x, y = pp[k].pop(0), pp[k].pop(0)
        s, c_out = _add_ha(x, y)
        pp[k].append(s)
        if k + 1 < 2 * n_bits:
          pp[k + 1].append(c_out)
      z_bits.append(pp[k][0])
  else:
    for k in range(2 * n_bits):
      cur = pp[k]
      while len(cur) > 1:
        if len(cur) >= 3:
          x, y, c_in = cur.pop(0), cur.pop(0), cur.pop(0)
          s, c_out = _add_fa(x, y, c_in)
          cur.append(s)
          if k + 1 < 2 * n_bits:
            pp[k + 1].append(c_out)
        else:
          x, y = cur.pop(0), cur.pop(0)
          s, c_out = _add_ha(x, y)
          cur.append(s)
          if k + 1 < 2 * n_bits:
            pp[k + 1].append(c_out)
      z_bits.append(cur[0])

  return gates, a_bits, b_bits, z_bits



def parse_aiger(aag_text: str) -> Tuple[List[Tuple[str, int, Tuple[int, ...]]], List[int], List[int]]:
  """Parse an ASCII AIGER (.aag) combinational gate netlist into FOLD gate tuples.

  Returns:
      (gates, input_vars, output_vars)
  """
  lines = [ln.strip() for ln in aag_text.splitlines() if ln.strip() and not ln.strip().startswith("c")]
  if not lines or not lines[0].startswith("aag "):
    raise ValueError("Expected ASCII AIGER header 'aag M I L O A'.")
  _, m_s, i_s, l_s, o_s, a_s = lines[0].split()[:6]
  n_in, n_lat, n_out, n_and = int(i_s), int(l_s), int(o_s), int(a_s)
  if n_lat != 0:
    raise ValueError("Combinational circuit verifier requires L = 0 latches.")

  idx = 1
  input_vars = [int(lines[idx + k]) // 2 for k in range(n_in)]
  idx += n_in

  raw_outs = [int(lines[idx + k]) for k in range(n_out)]
  idx += n_out

  gates: List[Tuple[str, int, Tuple[int, ...]]] = []
  max_id = int(m_s) + 1

  def _lit_to_var(lit: int) -> int:
    nonlocal max_id
    v = lit // 2
    if (lit & 1) == 0:
      return v
    inv_v = max_id
    max_id += 1
    gates.append(("NOT", inv_v, (v,)))
    return inv_v

  for k in range(n_and):
    lhs_s, r0_s, r1_s = lines[idx + k].split()[:3]
    lhs = int(lhs_s) // 2
    v0 = _lit_to_var(int(r0_s))
    v1 = _lit_to_var(int(r1_s))
    gates.append(("AND", lhs, (v0, v1)))

  output_vars = [_lit_to_var(lit) for lit in raw_outs]
  return gates, input_vars, output_vars

