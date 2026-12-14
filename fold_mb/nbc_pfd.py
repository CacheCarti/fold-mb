import time
import sympy as sp
from .arrangement import HyperplaneArrangement

try:
  import flint
  from flint import fmpq, fmpq_mat, fmpq_mpoly_ctx, fmpz_mat

  HAS_FLINT = True
except ImportError:
  HAS_FLINT = False


def _poly_terms(expr, gens):
  """Extract {(monomial_tuple): (p, q)} for an expression over gens."""
  if not gens:
    c = sp.Rational(expr)
    return {(): (int(c.p), int(c.q))}
  p = sp.Poly(expr, *gens)
  return {tuple(m): (int(c.p), int(c.q)) for m, c in p.terms()}


def _flint_poly_to_sympy_fast(f_poly, sym_list):
  """Fast conversion of an fmpq_mpoly into a SymPy expression via AST."""
  muls = []
  for m, c in f_poly.to_dict().items():
    cp, cq = int(c.p), int(c.q)
    factors = [sp.Integer(cp)] if cq == 1 else [sp.Rational(cp, cq)]
    for idx, p in enumerate(m):
      if p == 1:
        factors.append(sym_list[idx])
      elif p > 1:
        factors.append(sym_list[idx] ** p)
    if len(factors) == 1:
      muls.append(factors[0])
    else:
      muls.append(sp.Mul(*factors, evaluate=False))
  if not muls:
    return sp.Integer(0)
  if len(muls) == 1:
    return muls[0]
  return sp.Add(*muls, evaluate=False)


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


def _pass2_flint(arr, nbc_m, num_poly, denom_forms, vars_z):
  """Accelerated Pass 2 using python-flint C-level polynomial operations."""
  all_params = sorted(
      set().union(*(expr.free_symbols for _, expr in denom_forms), num_poly.free_symbols)
      - set(vars_z),
      key=str,
  )
  param_names = tuple(str(s) for s in all_params)
  z_names = tuple(str(s) for s in vars_z)
  r = len(vars_z)
  num_params = len(param_names)

  by_support = {}
  for m, coeff in nbc_m.items():
    if coeff == 0:
      continue
    supp_tuple = tuple(i for i, p in enumerate(m) if p > 0)
    by_support.setdefault(supp_tuple, []).append((m, coeff))

  ctx_params = fmpq_mpoly_ctx.get(param_names, 'lex')
  ctx_full = fmpq_mpoly_ctx.get(param_names + z_names, 'lex')

  num_terms = _poly_terms(num_poly, all_params + list(vars_z))
  num_flint = ctx_full.from_dict(
      {m: fmpq(p, q) for m, (p, q) in num_terms.items()}
  )

  exprs_flint = []
  for expr in arr.exprs:
    e_terms = _poly_terms(expr, all_params + list(vars_z))
    exprs_flint.append(
        ctx_full.from_dict({m: fmpq(p, q) for m, (p, q) in e_terms.items()})
    )

  u_names = tuple(f'_U_{i}' for i in range(r))
  ctx_chart = fmpq_mpoly_ctx.get(param_names + u_names, 'lex')

  completed = {}

  for supp_tuple, state_list in by_support.items():
    if not supp_tuple:
      total_c = sum(c for _, c in state_list)
      completed[()] = total_c * num_poly
      continue

    if len(supp_tuple) == r:
      flat_n = []
      for i in supp_tuple:
        flat_n.extend(arr.normals[i])
      n_mat = fmpz_mat(r, r, flat_n)
      n_inv = n_mat.inv()

      u_gens = ctx_chart.gens()[num_params : num_params + r]
      c_chart = []
      for i in supp_tuple:
        c_terms = _poly_terms(arr.consts[i], all_params)
        td = {
            tuple(monom) + (0,) * r: fmpq(p, q)
            for monom, (p, q) in c_terms.items()
        }
        c_chart.append(ctx_chart.from_dict(td))

      z_chart = []
      for j in range(r):
        zj = ctx_chart.from_dict({})
        for k in range(r):
          coeff_jk = n_inv[j, k]
          if coeff_jk != 0:
            diff_k = u_gens[k] - c_chart[k]
            zj += coeff_jk * diff_k
        z_chart.append(zj)

      chart_param_gens = ctx_chart.gens()[:num_params]
      p_in_u = num_flint.compose(
          *(list(chart_param_gens) + z_chart), ctx=ctx_chart
      )

      u_terms = {}
      for monom, c_val in p_in_u.to_dict().items():
        p_m = monom[:num_params]
        u_m = monom[num_params:]
        u_terms.setdefault(u_m, {})[p_m] = c_val

      p_terms_flint = [
          (u_m, ctx_params.from_dict(p_dict)) for u_m, p_dict in u_terms.items()
      ]

      for m, base_coeff in state_list:
        b_num, b_den = sp.fraction(base_coeff)
        for monom, p_coeff in p_terms_flint:
          rem_lbls = []
          rem_pows = []
          leftover_pow = {}
          for k, i in enumerate(supp_tuple):
            net_den_pow = m[i] - monom[k]
            if net_den_pow > 0:
              rem_lbls.append(arr.labels[i])
              rem_pows.append(net_den_pow)
            elif net_den_pow < 0:
              leftover_pow[i] = -net_den_pow

          key = (tuple(rem_lbls), tuple(rem_pows))
          completed.setdefault(key, []).append(
              (b_num, b_den, p_coeff, leftover_pow)
          )
    else:
      u_syms = [sp.Symbol(f'_U_{i}') for i in supp_tuple]
      eqs = [sp.Eq(arr.exprs[i], u_syms[k]) for k, i in enumerate(supp_tuple)]
      sol = sp.solve(eqs, arr.vars_z, dict=True)[0]
      p_in_u = sp.Poly(sp.expand(num_poly.subs(sol)), *u_syms)
      p_terms = p_in_u.terms()
      for m, base_coeff in state_list:
        b_num, b_den = sp.fraction(base_coeff)
        for monom, p_coeff in p_terms:
          rem_lbls = []
          rem_pows = []
          leftover_pow = {}
          for k, i in enumerate(supp_tuple):
            net_den_pow = m[i] - monom[k]
            if net_den_pow > 0:
              rem_lbls.append(arr.labels[i])
              rem_pows.append(net_den_pow)
            elif net_den_pow < 0:
              leftover_pow[i] = -net_den_pow
          key = (tuple(rem_lbls), tuple(rem_pows))
          completed.setdefault(key, []).append(
              (b_num, b_den, p_coeff, leftover_pow)
          )

  out = {}
  all_symbols = all_params + list(vars_z)

  for key, terms in completed.items():
    if key == ():
      out[()] = completed[()]
      continue
    by_den = {}
    for b_num, b_den, p_c, l_pow in terms:
      if isinstance(p_c, flint.fmpq_mpoly):
        p_c_lifted = ctx_full.from_dict(
            {m + (0,) * r: c for m, c in p_c.to_dict().items()}
        )
      else:
        pc_terms = _poly_terms(p_c, all_params + list(vars_z))
        p_c_lifted = ctx_full.from_dict(
            {m: fmpq(p, q) for m, (p, q) in pc_terms.items()}
        )

      term_poly = p_c_lifted
      for i_left, pw in l_pow.items():
        term_poly *= exprs_flint[i_left] ** pw

      if b_num.is_Rational:
        term_poly *= fmpq(int(b_num.p), int(b_num.q))
      else:
        bn_terms = _poly_terms(b_num, all_params)
        bn_flint = ctx_full.from_dict(
            {m + (0,) * r: fmpq(p, q) for m, (p, q) in bn_terms.items()}
        )
        term_poly *= bn_flint

      by_den.setdefault(b_den, ctx_full.from_dict({}))
      by_den[b_den] += term_poly

    val = sp.Integer(0)
    for b_den, sum_poly in by_den.items():
      if sum_poly.is_zero():
        continue
      num_sp = _flint_poly_to_sympy_fast(sum_poly, all_symbols)
      if num_sp != 0:
        val += num_sp / b_den

    if val != 0:
      out[key] = val

  return out


def _pass2_sympy(arr, nbc_m, num_poly, denom_forms, vars_z):
  """Standard SymPy fallback for Pass 2."""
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

    u_syms = [sp.Symbol(f'_U_{i}') for i in supp_tuple]
    if len(supp_tuple) == arr.r:
      n_mat = sp.Matrix([arr.normals[i] for i in supp_tuple])
      c_vec = sp.Matrix([arr.consts[i] for i in supp_tuple])
      z_vec = n_mat.inv() * (sp.Matrix(u_syms) - c_vec)
      sol = {zvar: sp.expand(z_vec[row]) for row, zvar in enumerate(arr.vars_z)}
      p_terms = _substitute_linear_chart_fast(num_poly, sol, arr.vars_z, u_syms)
    else:
      eqs = [sp.Eq(arr.exprs[i], u_syms[k]) for k, i in enumerate(supp_tuple)]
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
            rem_lbls.append(arr.labels[i])
            rem_pows.append(net_den_pow)
          elif net_den_pow < 0:
            num_leftover = num_leftover * (arr.exprs[i] ** (-net_den_pow))
        key = (tuple(rem_lbls), tuple(rem_pows))
        completed[key] = completed.get(key, 0) + base_coeff * num_leftover

  out = {}
  for k, v in completed.items():
    if v == 0:
      continue
    if _numerically_zero(v):
      if sp.cancel(v) == 0:
        continue
    out[k] = v
  return out


def _canonicalize_nbc_output(arr, out):
  """Ensure every lower-rank support |I| < r has deg_{U_k}(Q_{I,m}) = 0 under canonical completion."""
  if not out or arr.r <= 0:
    return out
  from itertools import combinations

  lbl_to_idx = {lbl: i for i, lbl in enumerate(arr.labels)}
  cur = dict(out)
  poly_key = ((), ()) if ((), ()) in cur else (() if () in cur else ((), ()))
  if () in cur and ((), ()) in cur:
    cur[((), ())] = sp.expand(cur.pop(()) + cur[((), ())])
    poly_key = ((), ())

  chart_cache = {}

  def _get_chart(lbls):
    if lbls in chart_cache:
      return chart_cache[lbls]
    supp = [lbl_to_idx[l] for l in lbls]
    k_len = len(supp)
    n_sub = sp.Matrix([arr.normals[i] for i in supp])
    c_sub = sp.Matrix([arr.consts[i] for i in supp])
    comp_indices = None
    m_full = None
    for comb in combinations(range(arr.r), arr.r - k_len):
      rows_extra = []
      for j in comb:
        row = [0] * arr.r
        row[j] = 1
        rows_extra.append(row)
      cand = sp.Matrix.vstack(n_sub, sp.Matrix(rows_extra)) if rows_extra else n_sub
      if cand.rank() == arr.r:
        comp_indices = comb
        m_full = cand
        break
    u_syms = [sp.Symbol(f"_Uc_{i}") for i in range(k_len)]
    rhs_vec = sp.Matrix([u_syms[s] - c_sub[s] for s in range(k_len)] + [arr.vars_z[j] for j in comp_indices])
    z_vec = m_full.inv() * rhs_vec
    sol = {arr.vars_z[row]: sp.expand(z_vec[row]) for row in range(arr.r)}
    comp_vars = tuple(arr.vars_z[j] for j in comp_indices)
    chart_cache[lbls] = (supp, u_syms, sol, comp_vars)
    return chart_cache[lbls]

  for k_len in range(arr.r - 1, 0, -1):
    keys_k = [k for k in list(cur.keys()) if k not in ((), ((), ())) and len(k[0]) == k_len]
    for key in keys_k:
      expr = cur.pop(key)
      if expr == 0:
        continue
      if not (expr.free_symbols & set(arr.vars_z)):
        cur[key] = expr
        continue
      lbls, pows = key
      supp, u_syms, sol, comp_vars = _get_chart(lbls)
      p_terms = _substitute_linear_chart_fast(expr, sol, arr.vars_z, u_syms)
      for monom, p_coeff in p_terms:
        if p_coeff == 0:
          continue
        rem_lbls, rem_pows = [], []
        leftover = p_coeff
        for s_idx, (i_arr, m_i) in enumerate(zip(supp, pows)):
          net = m_i - monom[s_idx]
          if net > 0:
            rem_lbls.append(arr.labels[i_arr])
            rem_pows.append(net)
          elif net < 0:
            leftover = leftover * (arr.exprs[i_arr] ** (-net))
        new_key = (tuple(rem_lbls), tuple(rem_pows)) if rem_lbls else poly_key
        cur[new_key] = cur.get(new_key, sp.Integer(0)) + leftover

  return {k: v for k, v in cur.items() if v != 0 and not (_numerically_zero(v) and sp.cancel(v) == 0)}


def fold_mb_nbc_reduce(num_poly, denom_forms, vars_z, init_m=None, backend="auto"):
  """Two-pass Gröbner-free FOLD-MB partial-fraction reduction onto the NBC basis.

  Parameters:
      num_poly: Numerator polynomial in vars_z (and kinematic parameters).
      denom_forms: Sequence of (label, hyperplane_expression) pairs.
      vars_z: Sequence of integration variables.
      init_m: Optional tuple of initial non-negative denominator powers.
              Defaults to (1, ..., 1) of length len(denom_forms).
      backend: Pass 2 execution backend ('auto', 'flint', 'modp', or 'sympy').

  Returns:
      (nbc_dict, t_pass1, t_pass2, t_total)
      where nbc_dict maps ((label_tuple), (power_tuple)) -> simplified rational coeff.
  """
  t_start = time.perf_counter()
  arr = HyperplaneArrangement(denom_forms, vars_z)
  M = arr.M

  if init_m is None:
    init_m = tuple(1 for _ in range(M))
  else:
    init_m = tuple(int(p) for p in init_m)
    if len(init_m) != M or any(p < 0 for p in init_m):
      raise ValueError(f"init_m must have length {M} with non-negative integers")

  # --- PASS 1: Pure integer-tuple circuit peeling on 1 / prod_i H_i^{m_i} ---
  active_m = {init_m: sp.Integer(1)}
  nbc_m = {}

  while active_m:
    m, coeff = active_m.popitem()
    if coeff == 0:
      continue
    supp = {i for i, p in enumerate(m) if p > 0}

    matched = arr.find_circuit(supp)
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
  t_p2_start = time.perf_counter()
  if backend == "sympy":
    out = _pass2_sympy(arr, nbc_m, num_poly, denom_forms, vars_z)
  elif backend == "modp":
    from .finite_field import pass2_modp

    out = pass2_modp(arr, nbc_m, num_poly, denom_forms, vars_z)
  elif backend == "flint":
    out = _pass2_flint(arr, nbc_m, num_poly, denom_forms, vars_z)
  else:
    if HAS_FLINT:
      try:
        if arr.r >= 6:
          from .finite_field import HAS_FLINT_MODP, pass2_modp

          if HAS_FLINT_MODP:
            out = pass2_modp(arr, nbc_m, num_poly, denom_forms, vars_z)
          else:
            out = _pass2_flint(arr, nbc_m, num_poly, denom_forms, vars_z)
        else:
          out = _pass2_flint(arr, nbc_m, num_poly, denom_forms, vars_z)
      except Exception:
        out = _pass2_sympy(arr, nbc_m, num_poly, denom_forms, vars_z)
    else:
      out = _pass2_sympy(arr, nbc_m, num_poly, denom_forms, vars_z)

  t_pass2 = time.perf_counter() - t_p2_start
  out = _canonicalize_nbc_output(arr, out)
  t_total = time.perf_counter() - t_start
  return out, t_pass1, t_pass2, t_total

