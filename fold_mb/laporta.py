import time
import sympy as sp
from sympy.polys.matrices import DomainMatrix
from scipy import integrate
import numpy as np
import scipy.linalg
from .nbc_pfd import fold_mb_nbc_reduce
from .mb_shift_algebra import generate_sunset_mb_shift_equations


MASTERS = [
    ("J", 1, 1, 1),
    ("J", 1, 1, 0),
    ("J", 1, 0, 1),
    ("J", 0, 1, 1),
]


def reduce_sunset_mb_rhs_fold(num_poly, nu1, nu2, nu3, d, z1, z2):
  """Reduce a sunset Mellin-Barnes rational multiplier via FOLD-MB NBC PFD."""
  nu = nu1 + nu2 + nu3
  H3m = d / 2 - nu1 - z1 - 1
  H4m = d / 2 - nu2 - z2 - 1
  H6m = nu - d + z1 + z2 - 1
  H7m = nu1 + nu2 - d / 2 + z1 + z2 - 1
  denom_forms = [("H3m", H3m), ("H4m", H4m), ("H6m", H6m), ("H7m", H7m)]
  nbc_dict, _, _, _ = fold_mb_nbc_reduce(num_poly, denom_forms, (z1, z2))
  return nbc_dict


def _positive_compositions(n, k):
  if k == 1:
    yield (n,)
    return
  for x in range(1, n - k + 2):
    for rest in _positive_compositions(n - x, k - 1):
      yield (x,) + rest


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
  rank = int(
      np.sum(np.abs(np.diag(r)) > max(mat.shape) * np.finfo(float).eps * abs(r[0, 0]))
  )
  return sorted(int(x) for x in piv[:rank]), rank



def build_and_solve_sunset_laporta(
    max_extra_dots=2, symbolic=False, d_val=None, mass2_vals=None
):
  """Generate and solve the sparse Laporta system from pure MB shift algebra.

  Uses Lemma 2.1 Mellin-Barnes parameter/contour shift identities reduced onto
  the canonical NBC basis via ``fold_mb_nbc_reduce``.

  Parameters:
      max_extra_dots: Maximum total extra propagator dots above (1, 1, 1).
      symbolic: If True, solves over symbolic QQ(d, m1_sq, m2_sq, m3_sq) via
          DomainMatrix. If False, solves at exact rational point ``d_val``,
          ``mass2_vals`` (defaults to d=5/2, m^2=(13/10, 27/10, 41/10)).
  """
  t0 = time.perf_counter()
  if symbolic:
    d = sp.Symbol("d")
    mass2 = sp.symbols("m1_sq m2_sq m3_sq")
  else:
    d = sp.Rational(5, 2) if d_val is None else d_val
    mass2 = (
        (sp.Rational(13, 10), sp.Rational(27, 10), sp.Rational(41, 10))
        if mass2_vals is None
        else tuple(mass2_vals)
    )

  target_total = 3 + max_extra_dots

  seeds = []
  for total in range(3, target_total + 1):
    seeds.extend(tuple(x) for x in _positive_compositions(total, 3))
  positive = []
  for total in range(4, target_total + 2):
    positive.extend(tuple(x) for x in _positive_compositions(total, 3))

  internal_masters = [(1, 1, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
  unknowns = positive + internal_masters
  col = {u: i for i, u in enumerate(unknowns)}
  rows = []

  for seed in seeds:
    for eq in generate_sunset_mb_shift_equations(seed, d, mass2):
      row = [sp.Integer(0) for _ in unknowns]
      for tt, val in eq.items():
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

  if symbolic:
    probe = {d: 2.5, mass2[0]: 1.3, mass2[1]: 2.7, mass2[2]: 4.1}
    Bnp = np.array(
        [[float(x.subs(probe)) for x in row] for row in B.tolist()], dtype=float
    )
  else:
    Bnp = np.array([[float(x) for x in row] for row in B.tolist()], dtype=float)

  eq_rows, rank = _independent_columns_numeric(Bnp.T)
  Bsel = B[eq_rows, :]
  Csel = C[eq_rows, :]

  reductions = {}
  if symbolic:
    dm_B = DomainMatrix.from_Matrix(Bsel).to_field()
    dm_C = DomainMatrix.from_Matrix(Csel).to_field()
    dm_B, dm_C = dm_B.unify(dm_C)
    sol_dm = dm_B.lu_solve(-dm_C)
    for total in range(4, target_total + 1):
      for target in _positive_compositions(total, 3):
        target = tuple(target)
        ti = positive.index(target)
        expr_map = {}
        for j, public in enumerate(MASTERS):
          coeff = sol_dm[ti, j].element.as_expr()
          if coeff != 0:
            expr_map[public] = sp.factor(coeff)
        reductions[("J", *target)] = expr_map
  else:
    Bsel_np = np.array(
        [[float(x) for x in row] for row in Bsel.tolist()], dtype=float
    )
    pos_rows, rank2 = _independent_columns_numeric(Bsel_np)
    if rank2 != rank:
      raise RuntimeError("inconsistent independent-row ranks in Laporta lattice")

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
        for internal, public in zip(internal_masters, MASTERS):
          j = internal_masters.index(internal)
          coeff = sp.cancel(coeffs[j])
          if coeff != 0:
            expr_map[public] = coeff
        reductions[("J", *target)] = expr_map

  t_solve = time.perf_counter() - t1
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
