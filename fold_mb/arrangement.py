from itertools import combinations
import sympy as sp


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

    self.circuits = self._compute_minimal_circuits()
    self.broken_circuits = [
        set(sub[:-1]) for sub, _, delta_c in self.circuits if delta_c == 0
    ]

  def _compute_minimal_circuits(self):
    """Precompute minimal linearly dependent circuits (2 <= |C| <= r + 1)."""
    circuits = []
    max_size = min(self.r + 1, self.M)
    for size in range(2, max_size + 1):
      for sub in combinations(range(self.M), size):
        n_mat = sp.Matrix([self.normals[i] for i in sub]).T
        if n_mat.rank() == size - 1:
          sub_set = set(sub)
          if any(prev_set.issubset(sub_set) for prev_set, _, _, _ in circuits):
            continue
          lam = n_mat.nullspace()[0]
          lcm_den = sp.ilcm(*[sp.fraction(x)[1] for x in lam])
          lam = [int(x * lcm_den) for x in lam]
          if lam[0] < 0:
            lam = [-x for x in lam]
          delta_c = sp.cancel(
              sum(lam[j] * self.consts[sub[j]] for j in range(size))
          )
          circuits.append((sub_set, sub, lam, delta_c))
    return [(sub, lam, delta_c) for _, sub, lam, delta_c in circuits]

  def is_nbc(self, indices):
    """Return True if indices form an independent No-Broken-Circuit simplex."""
    idx_tuple = tuple(sorted(indices))
    if len(idx_tuple) > self.r:
      return False
    if idx_tuple:
      n_mat = sp.Matrix([self.normals[i] for i in idx_tuple]).T
      if n_mat.rank() < len(idx_tuple):
        return False
    idx_set = set(idx_tuple)
    return not any(bc.issubset(idx_set) for bc in self.broken_circuits)
