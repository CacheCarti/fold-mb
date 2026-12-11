import time
import sympy as sp
from .arrangement import HyperplaneArrangement


def _mul_poly_dicts(a, b, width):
  out = {}
  for ma, ca in a.items():
    for mb, cb in b.items():
      mon = tuple(x + y for x, y in zip(ma, mb))
      out[mon] = out.get(mon, 0) + ca * cb
  return {m: sp.expand(c) for m, c in out.items() if sp.expand(c) != 0}


def _pow_poly_dict(base, n, width):
  out = {(0,) * width: sp.Integer(1)}
  for _ in range(n):
    out = _mul_poly_dicts(out, base, width)
  return out


def _linear_u_dict(expr, u_syms):
  expr = sp.expand(expr)
  width = len(u_syms)
  out = {}
  constant = expr
  for k, u in enumerate(u_syms):
    coeff = sp.expand(expr.coeff(u, 1))
    if coeff != 0:
      mon = [0] * width
      mon[k] = 1
      out[tuple(mon)] = coeff
    constant = sp.expand(constant - coeff * u)
  if constant != 0:
    out[(0,) * width] = constant
  return out


def _substitute_linear_chart_fast(num_poly, z_solution, vars_z, u_syms):
  """Substitute linear z(U) into a polynomial without expensive Poly conversion."""
  width = len(u_syms)
  z_linear = [_linear_u_dict(z_solution[z], u_syms) for z in vars_z]
  num_z = sp.Poly(sp.expand(num_poly), *vars_z)
  out = {}
  for zmon, zcoeff in num_z.terms():
    term = {(0,) * width: sp.Integer(1)}
    for var_idx, power in enumerate(zmon):
      if power:
        term = _mul_poly_dicts(term, _pow_poly_dict(z_linear[var_idx], power, width), width)
    for mon, coeff in term.items():
      out[mon] = out.get(mon, 0) + zcoeff * coeff
  return [(m, sp.expand(c)) for m, c in out.items() if sp.expand(c) != 0]


def _numerically_zero(expr, digits=6):
  """Independent-point zero filter used before costly rational cancellation."""
  syms = sorted(expr.free_symbols, key=str)
  if not syms:
    return sp.simplify(expr) == 0
  import random
  rng = random.Random(918273)
  for _ in range(2):
    subs = {x: sp.Rational(rng.randint(1, 11), rng.randint(2, 13)) for x in syms}
    try:
      val = complex(expr.subs(subs))
    except Exception:
      return False
    if abs(val) > 1e-8:
      return False
  return True


def fold_mb_nbc_reduce(num_poly, denom_forms, vars_z):
  """Two-pass Gröbner-free FOLD-MB partial-fraction reduction onto the NBC basis.

  Returns:
      (nbc_dict, t_pass1, t_pass2, t_total)
      where nbc_dict maps ((label_tuple), (power_tuple)) -> simplified rational coeff.
  """
  t_start = time.perf_counter()
  arr = HyperplaneArrangement(denom_forms, vars_z)
  M = arr.M
  exprs = arr.exprs
  labels = arr.labels
  circuits = arr.circuits

  # --- PASS 1: Pure integer-tuple circuit peeling on 1 / prod_i H_i^{m_i} ---
  init_m = tuple(1 for _ in range(M))
  active_m = {init_m: sp.Integer(1)}
  nbc_m = {}

  while active_m:
    m, coeff = active_m.popitem()
    if coeff == 0:
      continue
    supp = {i for i, p in enumerate(m) if p > 0}

    matched = None
    for sub, lam, delta_c in circuits:
      if delta_c != 0:
        if set(sub).issubset(supp):
          matched = (sub, lam, delta_c)
          break
      else:
        # Broken-circuit elimination: B = C \ {max(C)}
        if set(sub[:-1]).issubset(supp):
          matched = (sub, lam, delta_c)
          break

    if matched is None:
      nbc_m[m] = sp.cancel(nbc_m.get(m, 0) + coeff)
      continue

    sub, lam, delta_c = matched
    if delta_c != 0:
      # Move B: Non-central affine circuit peel
      for idx_in_c, i in enumerate(sub):
        m_list = list(m)
        m_list[i] -= 1
        new_m = tuple(m_list)
        active_m[new_m] = active_m.get(new_m, 0) + coeff * sp.Rational(
            lam[idx_in_c], 1
        ) / delta_c
    else:
      # Move C: Central broken-circuit elimination (replace B = sub[:-1] via sub[-1])
      i_max = sub[-1]
      lam_max = lam[-1]
      for idx_in_c in range(len(sub) - 1):
        i = sub[idx_in_c]
        m_list = list(m)
        m_list[i] -= 1
        m_list[i_max] += 1
        new_m = tuple(m_list)
        ratio = sp.Rational(-lam[idx_in_c], lam_max)
        active_m[new_m] = active_m.get(new_m, 0) + coeff * ratio

  t_pass1 = time.perf_counter() - t_start

  # --- PASS 2: One cached affine chart substitution per distinct NBC simplex I ---
  by_support = {}
  for m, coeff in nbc_m.items():
    coeff_c = sp.cancel(coeff)
    if coeff_c == 0:
      continue
    supp_tuple = tuple(i for i, p in enumerate(m) if p > 0)
    by_support.setdefault(supp_tuple, []).append((m, coeff_c))

  completed = {}
  for supp_tuple, state_list in by_support.items():
    if not supp_tuple:
      total_c = sum(c for _, c in state_list)
      completed[()] = completed.get((), 0) + total_c * sp.expand(num_poly)
      continue

    u_syms = [sp.Symbol(f"_U_{i}") for i in supp_tuple]
    if len(supp_tuple) == arr.r:
      # Exact integer-matrix inversion plus monomial-dictionary substitution
      # avoids the very slow dense multivariate Poly construction.
      n_mat = sp.Matrix([arr.normals[i] for i in supp_tuple])
      c_vec = sp.Matrix([arr.consts[i] for i in supp_tuple])
      z_vec = n_mat.inv() * (sp.Matrix(u_syms) - c_vec)
      sol = {zvar: sp.expand(z_vec[row]) for row, zvar in enumerate(arr.vars_z)}
      p_terms = _substitute_linear_chart_fast(num_poly, sol, arr.vars_z, u_syms)
    else:
      eqs = [sp.Eq(exprs[i], u_syms[k]) for k, i in enumerate(supp_tuple)]
      sol = sp.solve(eqs, arr.vars_z, dict=True)[0]
      p_in_u = sp.Poly(sp.expand(num_poly.subs(sol)), *u_syms)
      p_terms = p_in_u.terms()

    for m, base_coeff in state_list:
      for monom, p_coeff in p_terms:
        rem_lbls = []
        rem_pows = []
        num_leftover = p_coeff
        for k, i in enumerate(supp_tuple):
          net_den_pow = m[i] - monom[k]
          if net_den_pow > 0:
            rem_lbls.append(labels[i])
            rem_pows.append(net_den_pow)
          elif net_den_pow < 0:
            num_leftover = num_leftover * (exprs[i] ** (-net_den_pow))
        key = (tuple(rem_lbls), tuple(rem_pows))
        completed[key] = completed.get(key, 0) + base_coeff * num_leftover

  out = {}
  for k, v in completed.items():
    if v == 0:
      continue
    # Most accumulated coefficients are nonzero.  Use independent-point
    # evaluation as a zero filter and reserve costly rational cancellation
    # for the rare exact-zero candidates.
    if _numerically_zero(v):
      if sp.cancel(v) == 0:
        continue
    out[k] = v

  t_total = time.perf_counter() - t_start
  return out, t_pass1, t_total - t_pass1, t_total
