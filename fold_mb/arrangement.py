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
    zero_subs = {v: 0 for v in self.vars_z}
    for expr in self.exprs:
      poly = sp.Poly(expr, *self.vars_z)
      self.normals.append([int(poly.coeff_monomial(v)) for v in self.vars_z])
      self.consts.append(sp.cancel(expr.subs(zero_subs)))

    self.circuits = []
    self.broken_circuits = []
    if self.M <= 12:
      self._compute_all_circuits()

  def _compute_all_circuits(self):
    """Precompute minimal linearly dependent circuits (2 <= |C| <= r + 1)."""
    compute_fn = (
        _compute_circuit_sub_flint if HAS_FLINT else _compute_circuit_sub_sympy
    )
    max_size = min(self.r + 1, self.M)
    found_subs = []
    for size in range(2, max_size + 1):
      for sub in combinations(range(self.M), size):
        sub_set = set(sub)
        if any(prev.issubset(sub_set) for prev in found_subs):
          continue
        res = compute_fn(sub, self.normals, self.consts, self.r)
        if res is not None:
          lam, delta_c = res
          self.circuits.append((sub, lam, delta_c))
          found_subs.append(sub_set)
          if delta_c == 0:
            self.broken_circuits.append(set(sub[:-1]))

  def find_circuit(self, active_indices):
    """Find and return (sub, lam, delta_c) for a circuit supported on active_indices.

    Checks cached circuits first; discovers minimal circuits on-demand via
    FLINT integer nullspace when active_indices contains a new dependency.
    """
    supp = set(active_indices)
    for sub, lam, delta_c in self.circuits:
      if delta_c != 0:
        if set(sub).issubset(supp):
          return (sub, lam, delta_c)
      else:
        if set(sub[:-1]).issubset(supp):
          return (sub, lam, delta_c)

    # Search on-demand within active_indices
    indices = sorted(active_indices)
    max_size = min(self.r + 1, len(indices))
    compute_fn = (
        _compute_circuit_sub_flint if HAS_FLINT else _compute_circuit_sub_sympy
    )
    for size in range(2, max_size + 1):
      for sub in combinations(indices, size):
        sub_set = set(sub)
        if any(set(prev).issubset(sub_set) for prev, _, _ in self.circuits):
          continue
        res = compute_fn(sub, self.normals, self.consts, self.r)
        if res is not None:
          lam, delta_c = res
          self.circuits.append((sub, lam, delta_c))
          if delta_c == 0:
            self.broken_circuits.append(set(sub[:-1]))
          if delta_c != 0:
            if sub_set.issubset(supp):
              return (sub, lam, delta_c)
          else:
            if set(sub[:-1]).issubset(supp):
              return (sub, lam, delta_c)
    return None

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

