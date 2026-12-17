from itertools import combinations
import sympy as sp

try:
  import flint
  from flint import fmpz_mat

  HAS_FLINT = True
except ImportError:
  HAS_FLINT = False


def _compute_circuit_sub_flint(sub, normals, consts, r):
  size = len(sub)
  flat = []
  for row in range(r):
    for idx in sub:
      flat.append(normals[idx][row])
  sub_mat = fmpz_mat(r, size, flat)
  sub_null, nullity = sub_mat.nullspace()
  if nullity == 1:
    lam = [int(sub_null[row, 0]) for row in range(size)]
    if lam[0] < 0:
      lam = [-x for x in lam]
    delta_c = sp.cancel(sum(lam[j] * consts[sub[j]] for j in range(size)))
    return lam, delta_c
  return None


def _compute_circuit_sub_sympy(sub, normals, consts, r):
  size = len(sub)
  n_mat = sp.Matrix([normals[i] for i in sub]).T
  if n_mat.rank() == size - 1:
    lam = n_mat.nullspace()[0]
    lcm_den = sp.ilcm(*[sp.fraction(x)[1] for x in lam])
    lam = [int(x * lcm_den) for x in lam]
    if lam[0] < 0:
      lam = [-x for x in lam]
    delta_c = sp.cancel(sum(lam[j] * consts[sub[j]] for j in range(size)))
    return lam, delta_c
  return None


class HyperplaneArrangement:
  """Affine hyperplane arrangement with fixed integer normal vectors in Z^r."""

  def __init__(self, denom_forms, vars_z):
    self.denom_forms = list(denom_forms)
    self.vars_z = tuple(vars_z)
    self.r = len(self.vars_z)
    self.M = len(self.denom_forms)
    self.labels = [lbl for lbl, _ in self.denom_forms]
    self.exprs = [expr for _, expr in self.denom_forms]

    self.normals = []
    self.consts = []
    self.scale_factors = []
    zero_subs = {v: 0 for v in self.vars_z}
    for idx_e, expr in enumerate(self.exprs):
      poly = sp.Poly(expr, *self.vars_z)
      if poly.total_degree() > 1:
        raise ValueError(f"Hyperplane {self.labels[idx_e]} is nonlinear: {expr}")
      raw_coeffs = [poly.coeff_monomial(v) for v in self.vars_z]
      if any(not c.is_Rational for c in raw_coeffs):
        raise ValueError(f"Hyperplane {self.labels[idx_e]} has non-rational normal: {raw_coeffs}")
      rat_coeffs = [sp.Rational(c) for c in raw_coeffs]
      import math
      lcm_den = math.lcm(*[int(c.q) for c in rat_coeffs]) if rat_coeffs else 1
      self.scale_factors.append(lcm_den)
      self.normals.append([int(c * lcm_den) for c in rat_coeffs])
      self.consts.append(sp.cancel(expr.subs(zero_subs) * lcm_den))
      if lcm_den != 1:
        self.exprs[idx_e] = sp.expand(expr * lcm_den)

    self.circuits = []
    self.broken_circuits = []
    self._circuit_masks = []
    if self.M <= 12:
      self._compute_all_circuits()

  def _add_circuit(self, sub, lam, delta_c):
    sub_mask = 0
    for i in sub:
      sub_mask |= 1 << i
    bc_mask = 0
    for i in sub[:-1]:
      bc_mask |= 1 << i
    self.circuits.append((sub, lam, delta_c))
    self._circuit_masks.append((sub_mask, bc_mask, sub, lam, delta_c))
    if delta_c == 0:
      self.broken_circuits.append(set(sub[:-1]))

  def _compute_all_circuits(self):
    """Precompute minimal linearly dependent circuits (2 <= |C| <= r + 1)."""
    self._compute_circuits_on(range(self.M))

  def _compute_circuits_on(self, indices):
    """Precompute minimal circuits supported on a subset of hyperplane indices."""
    idx_list = sorted(indices)
    compute_fn = (
        _compute_circuit_sub_flint if HAS_FLINT else _compute_circuit_sub_sympy
    )
    var_masks = []
    for i in range(self.M):
      vm = 0
      for col, val in enumerate(self.normals[i]):
        if val != 0:
          vm |= 1 << col
      var_masks.append(vm)
    max_size = min(self.r + 1, len(idx_list))
    found_masks = [pm for pm, _, _, _, _ in self._circuit_masks]

    import math
    tot_combs = sum(math.comb(len(idx_list), s) for s in range(2, max_size + 1))

    if tot_combs <= 150000 or not HAS_FLINT:
      for size in range(2, max_size + 1):
        for sub in combinations(idx_list, size):
          smask = 0
          seen_once = 0
          seen_twice = 0
          for i in sub:
            smask |= 1 << i
            vm = var_masks[i]
            seen_twice |= seen_once & vm
            seen_once |= vm
          if seen_once != seen_twice:
            continue
          if any((smask & pm) == pm for pm in found_masks):
            continue
          res = compute_fn(sub, self.normals, self.consts, self.r)
          if res is not None:
            lam, delta_c = res
            self._add_circuit(sub, lam, delta_c)
            found_masks.append(smask)
    else:
      # Large active arrangement fallback: exhaustive for size <= 4, plus matroid RREF basis pivoting for higher sizes
      for size in range(2, min(5, max_size + 1)):
        for sub in combinations(idx_list, size):
          smask = 0
          seen_once = 0
          seen_twice = 0
          for i in sub:
            smask |= 1 << i
            vm = var_masks[i]
            seen_twice |= seen_once & vm
            seen_once |= vm
          if seen_once != seen_twice:
            continue
          if any((smask & pm) == pm for pm in found_masks):
            continue
          res = compute_fn(sub, self.normals, self.consts, self.r)
          if res is not None:
            lam, delta_c = res
            self._add_circuit(sub, lam, delta_c)
            found_masks.append(smask)

      # Pivot-based fundamental circuits across column shifts and random basis pivots
      from flint import fmpq_mat
      n_idx = len(idx_list)
      n_passes = min(n_idx * 2, 4 * self.r + 12)
      for p_shift in range(n_passes):
        order = idx_list[p_shift % n_idx:] + idx_list[:p_shift % n_idx]
        flat_o = [self.normals[order[col]][row] for row in range(self.r) for col in range(n_idx)]
        mat_o = fmpq_mat(self.r, n_idx, flat_o)
        rf_o, rk_o = mat_o.rref()
        piv_cols = []
        piv_rows = {}
        for row in range(rk_o):
          for col in range(n_idx):
            if rf_o[row, col] != 0:
              piv_cols.append(col)
              piv_rows[col] = row
              break
        free = [c for c in range(n_idx) if c not in piv_rows]
        for fc in free:
          supp = [order[fc]]
          for pc in piv_cols:
            row = piv_rows[pc]
            if rf_o[row, fc] != 0:
              supp.append(order[pc])
          smask = 0
          for i in supp:
            smask |= 1 << i
          if any((smask & pm) == pm for pm in found_masks):
            continue
          res = compute_fn(tuple(sorted(supp)), self.normals, self.consts, self.r)
          if res is not None:
            lam, delta_c = res
            self._add_circuit(tuple(sorted(supp)), lam, delta_c)
            found_masks.append(smask)

  def find_circuit_mask(self, supp_mask):
    """Fast bitmask circuit lookup and on-demand discovery."""
    for sub_mask, bc_mask, sub, lam, delta_c in self._circuit_masks:
      if delta_c != 0:
        if (supp_mask & sub_mask) == sub_mask:
          return (sub, lam, delta_c)
      else:
        if (supp_mask & bc_mask) == bc_mask:
          return (sub, lam, delta_c)

    indices = [i for i in range(self.M) if (supp_mask >> i) & 1]
    if len(indices) <= 1:
      return None

    # Fast O(1) circuit discovery when len(indices) > r: take nullspace of first r+1 normals
    if HAS_FLINT and len(indices) > self.r:
      probe = indices[: self.r + 1]
      flat = []
      for row in range(self.r):
        for idx in probe:
          flat.append(self.normals[idx][row])
      mat = fmpz_mat(self.r, len(probe), flat)
      null_m, nullity = mat.nullspace()
      if nullity >= 1:
        # Pick the sparsest nullvector column
        best_col = min(
            range(nullity),
            key=lambda c: sum(1 for row in range(len(probe)) if null_m[row, c] != 0),
        )
        sub = tuple(probe[row] for row in range(len(probe)) if null_m[row, best_col] != 0)
        lam = [int(null_m[row, best_col]) for row in range(len(probe)) if null_m[row, best_col] != 0]
        if lam[0] < 0:
          lam = [-x for x in lam]
        # Reduce by gcd and check if minimal (if nullity == 1, already minimal!)
        import math
        g_lam = math.gcd(*[abs(x) for x in lam])
        if g_lam > 1:
          lam = [x // g_lam for x in lam]
        delta_c = sp.cancel(sum(lam[j] * self.consts[sub[j]] for j in range(len(sub))))
        self._add_circuit(sub, lam, delta_c)
        if delta_c != 0 or (supp_mask & self._circuit_masks[-1][1]) == self._circuit_masks[-1][1]:
          return (sub, lam, delta_c)

    max_size = min(self.r + 1, len(indices))
    compute_fn = (
        _compute_circuit_sub_flint if HAS_FLINT else _compute_circuit_sub_sympy
    )
    for size in range(2, max_size + 1):
      for sub in combinations(indices, size):
        smask = 0
        for i in sub:
          smask |= 1 << i
        if any((smask & pm) == pm for pm, _, _, _, _ in self._circuit_masks):
          continue
        res = compute_fn(sub, self.normals, self.consts, self.r)
        if res is not None:
          lam, delta_c = res
          self._add_circuit(sub, lam, delta_c)
          if delta_c != 0:
            return (sub, lam, delta_c)
          if (supp_mask & self._circuit_masks[-1][1]) == self._circuit_masks[-1][1]:
            return (sub, lam, delta_c)
    return None

  def find_circuit(self, active_indices):
    """Find and return (sub, lam, delta_c) for a circuit supported on active_indices."""
    supp_mask = 0
    for i in active_indices:
      supp_mask |= 1 << i
    return self.find_circuit_mask(supp_mask)

  def is_nbc(self, indices):
    """Return True if indices form an independent No-Broken-Circuit simplex."""
    idx_tuple = tuple(sorted(indices))
    if len(idx_tuple) > self.r:
      return False
    if idx_tuple:
      if HAS_FLINT:
        flat = []
        for row in range(self.r):
          for idx in idx_tuple:
            flat.append(self.normals[idx][row])
        mat = fmpz_mat(self.r, len(idx_tuple), flat)
        if mat.rank() < len(idx_tuple):
          return False
      else:
        n_mat = sp.Matrix([self.normals[i] for i in idx_tuple]).T
        if n_mat.rank() < len(idx_tuple):
          return False
    idx_set = set(idx_tuple)
    return not any(bc.issubset(idx_set) for bc in self.broken_circuits)

