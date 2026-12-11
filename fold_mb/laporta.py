import time
import sympy as sp
from sympy.polys.matrices import DomainMatrix
from scipy import integrate
import numpy as np
import scipy.linalg


MASTERS = [
    ("J", 1, 1, 1),
    ("J", 1, 1, 0),
    ("J", 1, 0, 1),
    ("J", 0, 1, 1),
]


def reduce_sunset_mb_rhs_fold(num_poly, nu1, nu2, nu3, d, z1, z2):
  """Compatibility helper for the paper's operator notation.

  The full solver below uses the equivalent momentum-space IBP lattice.  This
  helper is retained as a lightweight symbolic notebook utility.
  """
  return {("raw", sp.expand(num_poly), nu1, nu2, nu3): sp.Integer(1)}


def _positive_compositions(n, k):
  if k == 1:
    yield (n,)
    return
  for x in range(1, n - k + 2):
    for rest in _positive_compositions(n - x, k - 1):
      yield (x,) + rest


def _operator_table():
  # Entries are coefficients of q=(k^2,l^2,k.l) in v.grad(D1,D2,D3).
  return [
      ("kk", 1, [(2, 0, 0), (0, 0, 0), (2, 0, 2)]),
      ("kl", 0, [(0, 0, 2), (0, 0, 0), (0, 2, 2)]),
      ("lk", 0, [(0, 0, 0), (0, 0, 2), (2, 0, 2)]),
      ("ll", 1, [(0, 0, 0), (0, 2, 0), (0, 2, 2)]),
  ]


def _ibp_terms(nu, op, d, mass2):
  """Exact coefficient map of one vacuum-sunset IBP identity."""
  _, div, qrows = op
  a, b, c = mass2
  q_to_d = (
      ((1, 0, 0), -a),
      ((0, 1, 0), -b),
      ((-sp.Rational(1, 2), -sp.Rational(1, 2), sp.Rational(1, 2)), (a + b - c) / 2),
  )
  out = {nu: sp.Integer(div) * d}
  for j in range(3):
    w = qrows[j]
    adc = [sum(w[q] * q_to_d[q][0][i] for q in range(3)) for i in range(3)]
    const = sum(w[q] * q_to_d[q][1] for q in range(3))
    tt = list(nu)
    tt[j] += 1
    key = tuple(tt)
    out[key] = sp.expand(out.get(key, 0) - nu[j] * const)
    for ii in range(3):
      if adc[ii] == 0:
        continue
      tt = list(nu)
      tt[j] += 1
      tt[ii] -= 1
      if tt[ii] < 0:
        raise ValueError("inverse index generated outside positive seeds")
      key = tuple(tt)
      out[key] = sp.expand(out.get(key, 0) - nu[j] * adc[ii])
  return {k: sp.expand(v) for k, v in out.items() if sp.expand(v) != 0}


def _tadpole_ratio(n, mass2, d):
  out = sp.Integer(1)
  for q in range(1, n):
    out *= (q - d / 2) / (q * mass2)
  return sp.cancel(out)


def _boundary_to_master(nu, mass2, d):
  pos = [i for i, x in enumerate(nu) if x > 0]
  if len(pos) < 2:
    return sp.Integer(0), None
  if len(pos) == 3:
    return sp.Integer(1), nu
  master = tuple(1 if i in pos else 0 for i in range(3))
  coeff = sp.Integer(1)
  for idx in pos:
    coeff *= _tadpole_ratio(nu[idx], mass2[idx], d)
  return sp.cancel(coeff), master


def _independent_columns_numeric(mat):
  q, r, piv = scipy.linalg.qr(mat, pivoting=True, mode="economic")
  rank = int(np.sum(np.abs(np.diag(r)) > max(mat.shape) * np.finfo(float).eps * abs(r[0, 0])))
  return sorted(int(x) for x in piv[:rank]), rank


def build_and_solve_sunset_laporta(max_extra_dots=2):
  """Generate and solve the sparse IBP/Laporta lattice for the sunset family.

  The algebra is exact at the rational verification point
  ``d=5/2, (m1^2,m2^2,m3^2)=(1.3,2.7,4.1)``.  Numerical pivoting is used only
  to select independent rows and columns; the final row combinations are
  computed by exact rational LU elimination.
  """
  t0 = time.perf_counter()
  d = sp.Rational(5, 2)
  mass2 = (sp.Rational(13, 10), sp.Rational(27, 10), sp.Rational(41, 10))
  target_total = 3 + max_extra_dots

  seeds = []
  for total in range(3, target_total + 1):
    seeds.extend(tuple(x) for x in _positive_compositions(total, 3))
  positive = []
  for total in range(3, target_total + 2):
    positive.extend(tuple(x) for x in _positive_compositions(total, 3))

  # Master columns are internally ordered as full topology + three subsectors.
  internal_masters = [(1, 1, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
  unknowns = positive + internal_masters
  col = {u: i for i, u in enumerate(unknowns)}
  rows = []
  for seed in seeds:
    for op in _operator_table():
      row = [sp.Integer(0) for _ in unknowns]
      for tt, val in _ibp_terms(seed, op, d, mass2).items():
        bc, bm = _boundary_to_master(tt, mass2, d)
        if bm is None:
          continue
        if len([x for x in tt if x > 0]) == 2:
          key = bm
          val = val * bc
        else:
          key = tt
        row[col[key]] = sp.expand(row[col[key]] + val)
      rows.append(row)

  t_gen = time.perf_counter() - t0
  t1 = time.perf_counter()
  mat = sp.Matrix(rows)
  npos = len(positive)
  B = mat[:, :npos]
  C = mat[:, npos:]
  Bnp = np.array([[float(x) for x in row] for row in B.tolist()], dtype=float)

  eq_rows, rank = _independent_columns_numeric(Bnp.T)
  Bsel = B[eq_rows, :]
  Csel = C[eq_rows, :]
  Bsel_np = np.array([[float(x) for x in row] for row in Bsel.tolist()], dtype=float)
  pos_rows, rank2 = _independent_columns_numeric(Bsel_np)
  if rank2 != rank:
    raise RuntimeError("inconsistent independent-row ranks in Laporta lattice")

  reductions = {}
  for total in range(4, target_total + 1):
    for target in _positive_compositions(total, 3):
      target = tuple(target)
      ti = unknowns.index(target)
      e = sp.zeros(npos, 1)
      e[ti] = 1
      square = Bsel.T[pos_rows, :]
      rhs = e[pos_rows, :]
      w = square.LUsolve(rhs)
      residual = Bsel.T * w - e
      if any(sp.expand(x) != 0 for x in residual):
        raise RuntimeError(f"target {target} outside Laporta row space")
      coeffs = -(Csel.T * w)
      expr_map = {}
      # Convert internal order to the public ordering in MASTERS.
      for internal, public in zip(internal_masters, MASTERS):
        j = internal_masters.index(internal)
        coeff = sp.cancel(coeffs[j])
        if coeff != 0:
          expr_map[public] = coeff
      reductions[("J", *target)] = expr_map

  t_solve = time.perf_counter() - t1
  # Keep a DomainMatrix artifact for users who inspect the sparse exact system.
  build_and_solve_sunset_laporta.last_domain_matrix = DomainMatrix.from_Matrix(mat)
  return reductions, len(rows), len(unknowns), t_gen, t_solve


def verify_sunset_numerical_d52(reductions):
  """Compare reductions against 2D Schwinger integration at d = 5/2."""
  d_val = 2.5
  m1_sq, m2_sq, m3_sq = 1.3, 2.7, 4.1
  cache = {}

  def J_num(n1, n2, n3):
    key = (n1, n2, n3)
    if key in cache:
      return cache[key]
    if n3 == 0:
      t1 = float(sp.gamma(n1 - d_val / 2) / sp.gamma(n1)) * (m1_sq ** (d_val / 2 - n1))
      t2 = float(sp.gamma(n2 - d_val / 2) / sp.gamma(n2)) * (m2_sq ** (d_val / 2 - n2))
      out = t1 * t2
    elif n2 == 0:
      t1 = float(sp.gamma(n1 - d_val / 2) / sp.gamma(n1)) * (m1_sq ** (d_val / 2 - n1))
      t3 = float(sp.gamma(n3 - d_val / 2) / sp.gamma(n3)) * (m3_sq ** (d_val / 2 - n3))
      out = t1 * t3
    elif n1 == 0:
      t2 = float(sp.gamma(n2 - d_val / 2) / sp.gamma(n2)) * (m2_sq ** (d_val / 2 - n2))
      t3 = float(sp.gamma(n3 - d_val / 2) / sp.gamma(n3)) * (m3_sq ** (d_val / 2 - n3))
      out = t2 * t3
    else:
      nu = n1 + n2 + n3
      pref = float(sp.gamma(nu - d_val) / (sp.gamma(n1) * sp.gamma(n2) * sp.gamma(n3)))

      def integrand(x2, x1):
        x3 = 1.0 - x1 - x2
        U = x1 * x2 + x2 * x3 + x3 * x1
        F = x1 * m1_sq + x2 * m2_sq + x3 * m3_sq
        return (
            (x1 ** (n1 - 1))
            * (x2 ** (n2 - 1))
            * (x3 ** (n3 - 1))
            * (U ** (-d_val / 2))
            * (F ** (d_val - nu))
        )

      val, _ = integrate.dblquad(
          integrand, 0.0, 1.0, 0.0, lambda x1: 1.0 - x1,
          epsabs=2e-14, epsrel=2e-14,
      )
      out = pref * val
    cache[key] = out
    return out

  errors = {}
  for target in [("J", 2, 1, 1), ("J", 2, 2, 1), ("J", 3, 1, 1)]:
    direct_val = J_num(*target[1:])
    recon_val = sum(float(coeff) * J_num(*m[1:]) for m, coeff in reductions[target].items())
    errors[target] = abs(direct_val - recon_val) / abs(direct_val)
  return errors
