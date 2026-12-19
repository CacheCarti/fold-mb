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
  return {m: c for m, c in out.items() if c != 0}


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


def _flint_expr_pow(exprs_flint, pow_cache, i_arr, pw):
  key = (i_arr, pw)
  res = pow_cache.get(key)
  if res is None:
    res = exprs_flint[i_arr] ** pw
    pow_cache[key] = res
  return res


def _get_flint_chart(arr, supp_tuple, all_params, param_names, r, num_params, const_terms_cache, chart_cache):
  """Cached C-level FLINT chart z(U, comp_vars) for any independent support subset."""
  cached = chart_cache.get(supp_tuple)
  if cached is not None:
    return cached

  k_len = len(supp_tuple)
  comp_indices = () if k_len == r else canonical_comp_indices(arr, supp_tuple)

  flat_n = []
  for i in supp_tuple:
    flat_n.extend(arr.normals[i])
  for j in comp_indices:
    row = [0] * r
    row[j] = 1
    flat_n.extend(row)
  n_inv = fmpz_mat(r, r, flat_n).inv()

  u_names = tuple(f'_Uc_{i}' for i in range(k_len))
  comp_names = tuple(str(arr.vars_z[j]) for j in comp_indices)
  ctx_ch = fmpq_mpoly_ctx.get(param_names + u_names + comp_names, 'lex')
  ch_gens = ctx_ch.gens()
  p_gens = list(ch_gens[:num_params])
  u_gens = ch_gens[num_params : num_params + k_len]
  comp_gens = ch_gens[num_params + k_len : num_params + r]

  c_chart = []
  for i in supp_tuple:
    c_terms = const_terms_cache.get(i)
    if c_terms is None:
      c_terms = _poly_terms(arr.consts[i], all_params)
      const_terms_cache[i] = c_terms
    td = {
        tuple(monom) + (0,) * r: fmpq(p, q)
        for monom, (p, q) in c_terms.items()
    }
    c_chart.append(ctx_ch.from_dict(td))

  rhs_chart = [u_gens[s] - c_chart[s] for s in range(k_len)] + list(comp_gens)
  z_chart = []
  for j in range(r):
    zj = ctx_ch.from_dict({})
    for k in range(r):
      coeff_jk = n_inv[j, k]
      if coeff_jk != 0:
        zj += coeff_jk * rhs_chart[k]
    z_chart.append(zj)

  res = (ctx_ch, p_gens, z_chart, comp_indices)
  chart_cache[supp_tuple] = res
  return res


def _flint_by_den_to_sympy(by_den, ctx_full, all_params, vars_z, all_symbols, den_flint_cache):
  """Combine {b_den: fmpq_mpoly} over common denominator inside FLINT and convert once to SymPy."""
  nonzero = [(b_den, p) for b_den, p in by_den.items() if not p.is_zero()]
  if not nonzero:
    return None
  if len(nonzero) == 1:
    b_den, sum_poly = nonzero[0]
    num_sp = _flint_poly_to_sympy_fast(sum_poly, all_symbols)
    if num_sp == 0:
      return None
    return num_sp if b_den == 1 else num_sp / b_den

  den_flint = {}
  for b_den, _ in nonzero:
    df = den_flint_cache.get(b_den)
    if df is None:
      if b_den.is_Rational:
        df = ctx_full.constant(fmpq(int(b_den.p), int(b_den.q)))
      else:
        dt = _poly_terms(b_den, all_params + list(vars_z))
        df = ctx_full.from_dict({m: fmpq(p, q) for m, (p, q) in dt.items()})
      den_flint_cache[b_den] = df
    den_flint[b_den] = df

  lcm_f = ctx_full.constant(1)
  for df in den_flint.values():
    g_d = lcm_f.gcd(df)
    lcm_f = lcm_f * (df / g_d)
  tot_num = ctx_full.from_dict({})
  for b_den, sum_poly in nonzero:
    tot_num += sum_poly * (lcm_f / den_flint[b_den])
  if tot_num.is_zero():
    return None
  g_fin = tot_num.gcd(lcm_f)
  if g_fin != ctx_full.constant(1):
    tot_num = tot_num / g_fin
    lcm_f = lcm_f / g_fin
  num_sp = _flint_poly_to_sympy_fast(tot_num, all_symbols)
  if num_sp == 0:
    return None
  if lcm_f == ctx_full.constant(1):
    return num_sp
  den_sp = _flint_poly_to_sympy_fast(lcm_f, all_symbols)
  return num_sp / den_sp


def _pass2_flint(arr, nbc_m, num_poly, denom_forms, vars_z, return_flint=False):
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

  const_terms_cache = {}
  chart_cache = {}
  pow_cache = {}
  leftover_cache = {}
  bn_params_cache = {}
  bn_full_cache = {}
  cur_flint = {}

  def _leftover_flint(l_key):
    lp = leftover_cache.get(l_key)
    if lp is None:
      lp = ctx_full.constant(1)
      for i_left, pw in l_key:
        lp *= _flint_expr_pow(exprs_flint, pow_cache, i_left, pw)
      leftover_cache[l_key] = lp
    return lp

  for supp_tuple, state_list in by_support.items():
    if not supp_tuple:
      tgt = cur_flint.setdefault(((), ()), {})
      for _, base_coeff in state_list:
        b_num, b_den = sp.fraction(base_coeff)
        if b_num.is_Rational:
          tp = num_flint * fmpq(int(b_num.p), int(b_num.q))
        else:
          bf = bn_full_cache.get(b_num)
          if bf is None:
            bn_terms = _poly_terms(b_num, all_params)
            bf = ctx_full.from_dict(
                {m + (0,) * r: fmpq(p, q) for m, (p, q) in bn_terms.items()}
            )
            bn_full_cache[b_num] = bf
          tp = num_flint * bf
        prev = tgt.get(b_den)
        tgt[b_den] = tp if prev is None else prev + tp
      continue

    ctx_ch, p_gens, z_chart, comp_indices = _get_flint_chart(
        arr, supp_tuple, all_params, param_names, r, num_params, const_terms_cache, chart_cache
    )
    k_len = len(supp_tuple)
    p_in_u = num_flint.compose(*(p_gens + z_chart), ctx=ctx_ch)

    if not comp_indices:
      if num_params == 0:
        p_terms_scalar = list(p_in_u.to_dict().items())
        grouped_s = {}
        for m, base_coeff in state_list:
          b_factor = fmpq(int(base_coeff.p), int(base_coeff.q))
          for monom, p_coeff in p_terms_scalar:
            rem_lbls = []
            rem_pows = []
            leftover_list = []
            for k, i in enumerate(supp_tuple):
              net_den_pow = m[i] - monom[k]
              if net_den_pow > 0:
                rem_lbls.append(arr.labels[i])
                rem_pows.append(net_den_pow)
              elif net_den_pow < 0:
                leftover_list.append((i, -net_den_pow))
            key = (tuple(rem_lbls), tuple(rem_pows)) if rem_lbls else ((), ())
            g_key = (key, tuple(leftover_list))
            term_s = p_coeff * b_factor
            prev_s = grouped_s.get(g_key)
            grouped_s[g_key] = term_s if prev_s is None else prev_s + term_s
        for (key, l_key), sum_s in grouped_s.items():
          if sum_s == 0:
            continue
          tp = _leftover_flint(l_key) * sum_s if l_key else ctx_full.constant(sum_s)
          tgt = cur_flint.setdefault(key, {})
          prev = tgt.get(1)
          tgt[1] = tp if prev is None else prev + tp
        continue

      u_terms = {}
      for monom, c_val in p_in_u.to_dict().items():
        u_terms.setdefault(monom[num_params:], {})[monom[:num_params]] = c_val
      p_terms_local = [
          (u_m, ctx_params.from_dict(p_dict)) for u_m, p_dict in u_terms.items()
      ]

      # Group by (key, b_den_key, leftover_items) before lifting & multiplying by exprs_flint
      grouped = {}
      for m, base_coeff in state_list:
        b_num, b_den = sp.fraction(base_coeff)
        if b_den.is_Rational:
          b_den_key = 1
          if b_num.is_Rational:
            b_factor = fmpq(int(b_num.p), int(b_num.q)) / fmpq(int(b_den.p), int(b_den.q))
          else:
            b_factor = bn_params_cache.get(base_coeff)
            if b_factor is None:
              bn_terms = _poly_terms(b_num, all_params)
              inv_bd = fmpq(int(b_den.q), int(b_den.p))
              b_factor = ctx_params.from_dict(
                  {m_p: fmpq(p, q) * inv_bd for m_p, (p, q) in bn_terms.items()}
              )
              bn_params_cache[base_coeff] = b_factor
        else:
          b_den_key = b_den
          if b_num.is_Rational:
            b_factor = fmpq(int(b_num.p), int(b_num.q))
          else:
            b_factor = bn_params_cache.get(b_num)
            if b_factor is None:
              bn_terms = _poly_terms(b_num, all_params)
              b_factor = ctx_params.from_dict(
                  {m_p: fmpq(p, q) for m_p, (p, q) in bn_terms.items()}
              )
              bn_params_cache[b_num] = b_factor

        for monom, p_coeff in p_terms_local:
          rem_lbls = []
          rem_pows = []
          leftover_list = []
          for k, i in enumerate(supp_tuple):
            net_den_pow = m[i] - monom[k]
            if net_den_pow > 0:
              rem_lbls.append(arr.labels[i])
              rem_pows.append(net_den_pow)
            elif net_den_pow < 0:
              leftover_list.append((i, -net_den_pow))

          key = (tuple(rem_lbls), tuple(rem_pows)) if rem_lbls else ((), ())
          g_key = (key, b_den_key, tuple(leftover_list))
          term_p = p_coeff * b_factor
          prev_p = grouped.get(g_key)
          grouped[g_key] = term_p if prev_p is None else prev_p + term_p

      for (key, b_den, l_key), sum_p_params in grouped.items():
        if sum_p_params.is_zero():
          continue
        tp = ctx_full.from_dict(
            {m_p + (0,) * r: c for m_p, c in sum_p_params.to_dict().items()}
        )
        if l_key:
          tp *= _leftover_flint(l_key)
        tgt = cur_flint.setdefault(key, {})
        prev = tgt.get(b_den)
        tgt[b_den] = tp if prev is None else prev + tp
    else:
      u_terms = {}
      for monom, c_val in p_in_u.to_dict().items():
        u_m = monom[num_params : num_params + k_len]
        full_m = list(monom[:num_params]) + [0] * r
        c_slice = monom[num_params + k_len :]
        for c_pos, z_idx in enumerate(comp_indices):
          full_m[num_params + z_idx] = c_slice[c_pos]
        u_terms.setdefault(u_m, {})[tuple(full_m)] = c_val
      p_terms_full = [
          (u_m, ctx_full.from_dict(f_dict)) for u_m, f_dict in u_terms.items()
      ]

      grouped = {}
      for m, base_coeff in state_list:
        b_num, b_den = sp.fraction(base_coeff)
        if b_den.is_Rational:
          b_den_key = 1
          if b_num.is_Rational:
            b_factor = fmpq(int(b_num.p), int(b_num.q)) / fmpq(int(b_den.p), int(b_den.q))
          else:
            b_factor = bn_full_cache.get(base_coeff)
            if b_factor is None:
              bn_terms = _poly_terms(b_num, all_params)
              inv_bd = fmpq(int(b_den.q), int(b_den.p))
              b_factor = ctx_full.from_dict(
                  {m_p + (0,) * r: fmpq(p, q) * inv_bd for m_p, (p, q) in bn_terms.items()}
              )
              bn_full_cache[base_coeff] = b_factor
        else:
          b_den_key = b_den
          if b_num.is_Rational:
            b_factor = fmpq(int(b_num.p), int(b_num.q))
          else:
            b_factor = bn_full_cache.get(b_num)
            if b_factor is None:
              bn_terms = _poly_terms(b_num, all_params)
              b_factor = ctx_full.from_dict(
                  {m_p + (0,) * r: fmpq(p, q) for m_p, (p, q) in bn_terms.items()}
              )
              bn_full_cache[b_num] = b_factor

        for monom, p_coeff in p_terms_full:
          rem_lbls = []
          rem_pows = []
          leftover_list = []
          for k, i in enumerate(supp_tuple):
            net_den_pow = m[i] - monom[k]
            if net_den_pow > 0:
              rem_lbls.append(arr.labels[i])
              rem_pows.append(net_den_pow)
            elif net_den_pow < 0:
              leftover_list.append((i, -net_den_pow))

          key = (tuple(rem_lbls), tuple(rem_pows)) if rem_lbls else ((), ())
          g_key = (key, b_den_key, tuple(leftover_list))
          term_p = p_coeff * b_factor
          prev_p = grouped.get(g_key)
          grouped[g_key] = term_p if prev_p is None else prev_p + term_p

      for (key, b_den, l_key), sum_p_full in grouped.items():
        if sum_p_full.is_zero():
          continue
        tp = sum_p_full
        for i_left, pw in l_key:
          tp *= _flint_expr_pow(exprs_flint, pow_cache, i_left, pw)
        tgt = cur_flint.setdefault(key, {})
        prev = tgt.get(b_den)
        tgt[b_den] = tp if prev is None else prev + tp

  all_symbols = all_params + list(vars_z)
  if return_flint:
    return cur_flint, ctx_full, all_params, exprs_flint, all_symbols

  out = {}
  den_flint_cache = {}
  for key, by_den in cur_flint.items():
    val = _flint_by_den_to_sympy(by_den, ctx_full, all_params, vars_z, all_symbols, den_flint_cache)
    if val is not None:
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


def _canonicalize_nbc_flint(arr, cur_flint, ctx_full, all_params, exprs_flint, all_symbols):
  """Canonicalize lower-rank supports |I| < r completely inside C-level FLINT fmpq_mpoly."""
  if not cur_flint or arr.r <= 0:
    return {}

  r = arr.r
  param_names = tuple(str(s) for s in all_params)
  num_params = len(param_names)
  lbl_to_idx = {lbl: i for i, lbl in enumerate(arr.labels)}
  const_terms_cache = {}
  chart_cache = {}
  pow_cache = {}
  leftover_cache = {}

  def _leftover_flint(l_key):
    lp = leftover_cache.get(l_key)
    if lp is None:
      lp = ctx_full.constant(1)
      for i_left, pw in l_key:
        lp *= _flint_expr_pow(exprs_flint, pow_cache, i_left, pw)
      leftover_cache[l_key] = lp
    return lp

  for k_len in range(r - 1, 0, -1):
    keys_k = [k for k in list(cur_flint.keys()) if k not in ((), ((), ())) and len(k[0]) == k_len]
    for key in keys_k:
      by_den = cur_flint.pop(key)
      lbls, pows = key
      supp = tuple(lbl_to_idx[l] for l in lbls)

      chart_info = None
      for b_den, nf in by_den.items():
        if nf.is_zero():
          continue
        degs_z = nf.degrees()[num_params:]
        if not any(d > 0 for d in degs_z):
          tgt = cur_flint.setdefault(key, {})
          prev = tgt.get(b_den)
          tgt[b_den] = nf if prev is None else prev + nf
          continue

        if chart_info is None:
          chart_info = _get_flint_chart(
              arr, supp, all_params, param_names, r, num_params, const_terms_cache, chart_cache
          )
        ctx_ch, p_gens, z_chart, comp_indices = chart_info
        if all(degs_z[j] == 0 or j in comp_indices for j in range(r)):
          tgt = cur_flint.setdefault(key, {})
          prev = tgt.get(b_den)
          tgt[b_den] = nf if prev is None else prev + nf
          continue
        nc = nf.compose(*(p_gens + z_chart), ctx=ctx_ch)

        by_u = {}
        for monom, c_val in nc.to_dict().items():
          u_m = monom[num_params : num_params + k_len]
          full_m = list(monom[:num_params]) + [0] * r
          c_slice = monom[num_params + k_len :]
          for c_pos, z_idx in enumerate(comp_indices):
            full_m[num_params + z_idx] = c_slice[c_pos]
          by_u.setdefault(u_m, {})[tuple(full_m)] = c_val

        for u_m, full_dict in by_u.items():
          rem_lbls = []
          rem_pows = []
          leftover_list = []
          for s_idx, (i_arr, m_i) in enumerate(zip(supp, pows)):
            net = m_i - u_m[s_idx]
            if net > 0:
              rem_lbls.append(arr.labels[i_arr])
              rem_pows.append(net)
            elif net < 0:
              leftover_list.append((i_arr, -net))
          tp = ctx_full.from_dict(full_dict)
          if leftover_list:
            tp *= _leftover_flint(tuple(leftover_list))
          new_key = (tuple(rem_lbls), tuple(rem_pows)) if rem_lbls else ((), ())
          tgt = cur_flint.setdefault(new_key, {})
          prev = tgt.get(b_den)
          tgt[b_den] = tp if prev is None else prev + tp

  out = {}
  den_flint_cache = {}
  for key, by_den in cur_flint.items():
    val = _flint_by_den_to_sympy(by_den, ctx_full, all_params, arr.vars_z, all_symbols, den_flint_cache)
    if val is not None:
      out[key] = val
  return out


def _canonicalize_nbc_output(arr, out):
  """Ensure every lower-rank support |I| < r has deg_{U_k}(Q_{I,m}) = 0 under canonical completion."""
  if not out or arr.r <= 0:
    return out

  cur = dict(out)
  poly_key = ((), ())
  if () in cur:
    v0 = cur.pop(())
    cur[((), ())] = v0 + cur[((), ())] if ((), ()) in cur else v0

  all_params = sorted(
      set().union(*(e.free_symbols for e in arr.exprs), *(v.free_symbols for v in cur.values()))
      - set(arr.vars_z),
      key=str,
  )

  if HAS_FLINT:
    try:
      param_names = tuple(str(s) for s in all_params)
      z_names = tuple(str(s) for s in arr.vars_z)
      all_symbols = all_params + list(arr.vars_z)
      vars_z_set = set(arr.vars_z)
      ctx_full = fmpq_mpoly_ctx.get(param_names + z_names, "lex")
      exprs_flint = [
          ctx_full.from_dict({m: fmpq(p, q) for m, (p, q) in _poly_terms(e, all_symbols).items()})
          for e in arr.exprs
      ]
      cur_flint = {}
      for key, expr in cur.items():
        if expr == 0:
          continue
        tgt = cur_flint.setdefault(key, {})
        for term_frac in sp.Add.make_args(expr):
          num_t, den_t = sp.fraction(term_frac)
          if den_t.free_symbols & vars_z_set:
            num_t, den_t = sp.fraction(sp.together(term_frac))
          if den_t.free_symbols & vars_z_set:
            raise ValueError("z in denominator")
          nt = _poly_terms(num_t, all_symbols)
          nf = ctx_full.from_dict({m: fmpq(p, q) for m, (p, q) in nt.items()})
          if not nf.is_zero():
            prev = tgt.get(den_t)
            tgt[den_t] = nf if prev is None else prev + nf
      return _canonicalize_nbc_flint(arr, cur_flint, ctx_full, all_params, exprs_flint, all_symbols)
    except Exception:
      pass

  lbl_to_idx = {lbl: i for i, lbl in enumerate(arr.labels)}
  chart_cache = {}

  def _get_chart(lbls):
    if lbls in chart_cache:
      return chart_cache[lbls]
    supp = [lbl_to_idx[l] for l in lbls]
    k_len = len(supp)
    n_sub = sp.Matrix([arr.normals[i] for i in supp])
    c_sub = sp.Matrix([arr.consts[i] for i in supp])
    _, rev_pivots = n_sub[:, ::-1].rref()
    pivots = {arr.r - 1 - p for p in rev_pivots}
    comp_indices = tuple(j for j in range(arr.r) if j not in pivots)
    rows_extra = []
    for j in comp_indices:
      row = [0] * arr.r
      row[j] = 1
      rows_extra.append(row)
    m_full = sp.Matrix.vstack(n_sub, sp.Matrix(rows_extra)) if rows_extra else n_sub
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
      supp, u_syms, sol, _ = _get_chart(lbls)
      p_z = sp.Poly(expr, *arr.vars_z)
      z_lin = [_linear_u_dict(sol[z], u_syms) for z in arr.vars_z]
      u_acc = {}
      for zmon, zcoeff in p_z.terms():
        if zcoeff == 0:
          continue
        term_u = {(0,) * len(u_syms): sp.Integer(1)}
        for v_idx, pw in enumerate(zmon):
          if pw:
            term_u = _mul_poly_dicts(term_u, _pow_poly_dict(z_lin[v_idx], pw, len(u_syms)), len(u_syms))
        for umon, ucoeff in term_u.items():
          u_acc[umon] = u_acc.get(umon, sp.Integer(0)) + zcoeff * ucoeff
      for monom, p_coeff in u_acc.items():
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


def _pass1_jit_crt(arr, init_m, return_int_fracs=False):
  """Run Pass 1 DAG topological peeling mod 61-bit primes in LLVM Numba + CRT/Wang."""
  M = arr.M
  sum_init = sum(init_m)
  bits_per_entry = 0
  if sum_init < 16 and M <= 13:
    bits_per_entry = 4
  elif sum_init < 32 and M <= 11:
    bits_per_entry = 5
  elif sum_init < 64 and M <= 9:
    bits_per_entry = 6
  use_wide = (bits_per_entry == 0 and M <= 64 and max(init_m, default=0) < 255 and sum_init <= 100)
  if (bits_per_entry == 0 and not use_wide) or not all(c.is_Rational for c in arr.consts):
    return None

  try:
    from ._accel import HAS_CPP_CORE, HAS_NUMBA, _core, pass1_heap_peel_modp_jit, pass1_heap_peel_wide_modp_jit
    if not HAS_NUMBA and not HAS_CPP_CORE:
      return None
    import numpy as np
    from .finite_field import PRIMES_61, crt_pair, wang_rational_reconstruct
  except Exception:
    return None

  if not arr._circuit_masks:
    active_idx = [i for i, p in enumerate(init_m) if p > 0]
    if len(active_idx) <= 64:
      arr._compute_circuits_on(active_idx)
    else:
      return None

  circ_list = arr._circuit_masks
  n_circ = len(circ_list)
  max_clen = max((len(c[2]) for c in circ_list), default=1)
  sub_masks = np.array([c[0] for c in circ_list], dtype=np.uint64)
  bc_masks = np.array([c[1] for c in circ_list], dtype=np.uint64)
  is_affine = np.array([1 if c[4] != 0 else 0 for c in circ_list], dtype=np.uint8)
  circ_lens = np.array([len(c[2]) for c in circ_list], dtype=np.int64)
  circ_indices = np.zeros((max(1, n_circ), max_clen), dtype=np.int64)
  for ci, (_, _, sub, _, _) in enumerate(circ_list):
    for k, idx_i in enumerate(sub):
      circ_indices[ci, k] = idx_i

  if not use_wide:
    init_key = np.uint64(sum_init) << np.uint64(bits_per_entry * M)
    for i, pw in enumerate(init_m):
      init_key |= np.uint64(pw) << np.uint64(bits_per_entry * (M - 1 - i))
  else:
    init_arr = np.array(init_m, dtype=np.uint8)

  def _build_step_coeffs(p_mod):
    sc = np.zeros((max(1, n_circ), max_clen), dtype=np.int64)
    for ci, (_, _, sub, lam, dc) in enumerate(circ_list):
      if dc != 0:
        dc_q = sp.Rational(dc)
        if int(dc_q.q) % p_mod == 0 or int(dc_q.p) % p_mod == 0:
          raise ZeroDivisionError("Bad prime in Pass 1")
        inv_dc = (int(dc_q.q) * pow(int(dc_q.p) % p_mod, p_mod - 2, p_mod)) % p_mod
        for k, l_i in enumerate(lam):
          sc[ci, k] = (int(l_i) * inv_dc) % p_mod
      else:
        l_max = int(lam[-1])
        if l_max % p_mod == 0:
          raise ZeroDivisionError("Bad prime in Pass 1")
        inv_lm = pow(l_max % p_mod, p_mod - 2, p_mod)
        for k in range(len(sub) - 1):
          sc[ci, k] = ((-int(lam[k])) * inv_lm) % p_mod
    return sc

  # Fast OpenMP C++20 2-prime + Wang rational reconstruction path (zero Python CRT/Wang overhead)
  if HAS_CPP_CORE:
    good_primes = []
    good_coeffs = []
    for p_c in PRIMES_61:
      try:
        good_coeffs.append(_build_step_coeffs(p_c))
        good_primes.append(p_c)
        if len(good_primes) == 2:
          break
      except ZeroDivisionError:
        continue
    if len(good_primes) == 2:
      p0_c, p1_c = good_primes[0], good_primes[1]
      sc0_l = good_coeffs[0].reshape(-1).tolist()
      sc1_l = good_coeffs[1].reshape(-1).tolist()
      sub_l = sub_masks.tolist()
      bc_l = bc_masks.tolist()
      aff_l = is_affine.tolist()
      clen_l = circ_lens.tolist()
      idx_l = circ_indices.reshape(-1).tolist()
      if not use_wide and hasattr(_core, "pass1_heap_peel_2prime_wang"):
        ok_w, l_keys, l_nums, l_dens = _core.pass1_heap_peel_2prime_wang(
            int(init_key), int(M), int(bits_per_entry), int(n_circ),
            sub_l, bc_l, aff_l, clen_l, idx_l, sc0_l, sc1_l, int(max_clen), int(p0_c), int(p1_c),
        )
        if ok_w:
          emask = (1 << bits_per_entry) - 1
          shifts_rev = [bits_per_entry * (M - 1 - i) for i in range(M)]
          out_m = {}
          if return_int_fracs:
            for k_u, np_v, nq_v in zip(l_keys, l_nums, l_dens):
              m_tup = tuple((k_u >> sh) & emask for sh in shifts_rev)
              out_m[m_tup] = (np_v, nq_v)
          else:
            rat_fn = sp.Rational
            for k_u, np_v, nq_v in zip(l_keys, l_nums, l_dens):
              m_tup = tuple((k_u >> sh) & emask for sh in shifts_rev)
              out_m[m_tup] = rat_fn(np_v, nq_v)
          return out_m
      elif use_wide and hasattr(_core, "pass1_heap_peel_wide_2prime_wang"):
        ok_w, flat_keys, l_nums, l_dens = _core.pass1_heap_peel_wide_2prime_wang(
            init_arr.tolist(), int(n_circ),
            sub_l, bc_l, aff_l, clen_l, idx_l, sc0_l, sc1_l, int(max_clen), int(p0_c), int(p1_c),
        )
        if ok_w:
          out_m = {}
          n_out = len(l_nums)
          if return_int_fracs:
            for idx in range(n_out):
              off = idx * M
              out_m[tuple(flat_keys[off : off + M])] = (l_nums[idx], l_dens[idx])
          else:
            rat_fn = sp.Rational
            for idx in range(n_out):
              off = idx * M
              out_m[tuple(flat_keys[off : off + M])] = rat_fn(l_nums[idx], l_dens[idx])
          return out_m

  def _run_pass1_prime(p_mod):
    step_coeffs = _build_step_coeffs(p_mod)
    if not use_wide:
      if HAS_CPP_CORE:
        lk, lv = _core.pass1_heap_peel_modp(
            int(init_key), int(M), int(bits_per_entry), int(n_circ),
            sub_masks.tolist(), bc_masks.tolist(), is_affine.tolist(),
            circ_lens.tolist(), circ_indices.reshape(-1).tolist(),
            step_coeffs.reshape(-1).tolist(), int(max_clen), int(p_mod),
        )
      else:
        lk, lv = pass1_heap_peel_modp_jit(
            init_key, M, bits_per_entry, n_circ,
            sub_masks, bc_masks, is_affine, circ_lens, circ_indices, step_coeffs, p_mod,
        )
      return {int(k): int(v) for k, v in zip(lk, lv) if v != 0}
    if HAS_CPP_CORE:
      ost, ov = _core.pass1_heap_peel_wide_modp(
          init_arr.tolist(), int(n_circ),
          sub_masks.tolist(), bc_masks.tolist(), is_affine.tolist(),
          circ_lens.tolist(), circ_indices.reshape(-1).tolist(),
          step_coeffs.reshape(-1).tolist(), int(max_clen), int(p_mod),
      )
      return {tuple(int(x) for x in ost[idx]): int(ov[idx]) for idx in range(len(ov)) if ov[idx] != 0}
    ost, ov = pass1_heap_peel_wide_modp_jit(
        init_arr, n_circ, sub_masks, bc_masks, is_affine, circ_lens, circ_indices, step_coeffs, p_mod,
    )
    return {tuple(int(x) for x in ost[idx]): int(ov[idx]) for idx in range(len(ov)) if ov[idx] != 0}

  p_iter = iter(PRIMES_61)
  def _next_p1():
    for p_c in p_iter:
      try:
        return p_c, _run_pass1_prime(p_c)
      except ZeroDivisionError:
        continue
    raise RuntimeError("Exhausted primes in Pass 1 JIT")

  p0, d0 = _next_p1()
  p_ver, dv = _next_p1()
  crt_mod = p0
  crt_map = dict(d0)
  while True:
    all_ok = True
    rec_map = {}
    for k_u in set(crt_map.keys()) | set(dv.keys()):
      rat = wang_rational_reconstruct(crt_map.get(k_u, 0), crt_mod)
      if rat is None or rat[1] % p_ver == 0 or (rat[0] * pow(rat[1] % p_ver, p_ver - 2, p_ver)) % p_ver != dv.get(k_u, 0):
        all_ok = False
        break
      if rat[0] != 0:
        rec_map[k_u] = rat if return_int_fracs else sp.Rational(rat[0], rat[1])
    if all_ok:
      if use_wide:
        return rec_map
      emask = (1 << bits_per_entry) - 1
      out_m = {}
      for k_u, qv in rec_map.items():
        m_tup = tuple((k_u >> (bits_per_entry * (M - 1 - i))) & emask for i in range(M))
        out_m[m_tup] = qv
      return out_m
    for k_u in set(crt_map.keys()) | set(dv.keys()):
      crt_map[k_u] = crt_pair(crt_map.get(k_u, 0), crt_mod, dv.get(k_u, 0), p_ver)[0]
    crt_mod *= p_ver
    p_ver, dv = _next_p1()

def _try_pass2_cpp_3prime_wang(arr, nbc_m, num_poly, vars_z):
  """Run Pass 2 + lower-rank canonicalization natively in C++20 OpenMP for parameter-free rational arrangements."""
  try:
    from ._accel import HAS_CPP_CORE, _core
    if not HAS_CPP_CORE or not hasattr(_core, "pass2_canonicalize_3prime_wang"):
      return None
    from .finite_field import PRIMES_61
  except Exception:
    return None

  r = arr.r
  M = arr.M
  if r <= 0 or r > 16 or M <= 0 or M > 64:
    return None
  if num_poly.free_symbols - set(vars_z):
    return None
  if not all(c.is_Rational for c in arr.consts):
    return None

  i64_lim = (1 << 62) - 1
  normals_flat = []
  const_nums = []
  const_dens = []
  for i in range(M):
    for j in range(r):
      nv = int(arr.normals[i][j])
      if abs(nv) > i64_lim:
        return None
      normals_flat.append(nv)
    cq = sp.Rational(arr.consts[i])
    cp, cqq = int(cq.p), int(cq.q)
    if abs(cp) > i64_lim or cqq > i64_lim:
      return None
    const_nums.append(cp)
    const_dens.append(cqq)

  p_obj = sp.Poly(sp.expand(num_poly), *vars_z)
  num_exps_flat = []
  num_nums = []
  num_dens = []
  for m, c in p_obj.terms():
    if c == 0:
      continue
    if sum(m) >= 250:
      return None
    cq = sp.Rational(c)
    cp, cqq = int(cq.p), int(cq.q)
    if abs(cp) > i64_lim or cqq > i64_lim:
      return None
    num_exps_flat.extend(int(e) for e in m)
    num_nums.append(cp)
    num_dens.append(cqq)

  nbc_exps_flat = []
  nbc_nums = []
  nbc_dens = []
  for m, c in nbc_m.items():
    if c == 0:
      continue
    if not getattr(c, "is_Rational", False) or any(e > 250 for e in m):
      return None
    cq = sp.Rational(c)
    cp, cqq = int(cq.p), int(cq.q)
    if abs(cp) > i64_lim or cqq > i64_lim:
      return None
    nbc_exps_flat.extend(int(e) for e in m)
    nbc_nums.append(cp)
    nbc_dens.append(cqq)

  for off in range(0, len(PRIMES_61) - 2):
    p0, p1, pv = PRIMES_61[off], PRIMES_61[off + 1], PRIMES_61[off + 2]
    ok, out_supps, out_pows, out_monoms, out_kids, out_nums, out_dens = _core.pass2_canonicalize_3prime_wang(
        int(r), int(M), normals_flat, const_nums, const_dens,
        num_exps_flat, num_nums, num_dens,
        nbc_exps_flat, nbc_nums, nbc_dens,
        int(p0), int(p1), int(pv),
    )
    if ok:
      term_lists = [[] for _ in range(len(out_supps))]
      for idx, kid in enumerate(out_kids):
        nv, dv = out_nums[idx], out_dens[idx]
        coeff_sp = sp.Integer(nv) if dv == 1 else sp.Rational(nv, dv)
        m_off = idx * r
        factors = [coeff_sp]
        for j in range(r):
          pw = out_monoms[m_off + j]
          if pw == 1:
            factors.append(vars_z[j])
          elif pw > 1:
            factors.append(vars_z[j] ** pw)
        term_lists[kid].append(factors[0] if len(factors) == 1 else sp.Mul(*factors, evaluate=False))
      out = {}
      for kid, (supp, pows) in enumerate(zip(out_supps, out_pows)):
        t_l = term_lists[kid]
        if not t_l:
          continue
        expr = t_l[0] if len(t_l) == 1 else sp.Add(*t_l, evaluate=False)
        key = (tuple(arr.labels[i] for i in supp), tuple(pows)) if supp else ((), ())
        out[key] = expr
      return out
  return None




def fold_mb_nbc_reduce(num_poly, denom_forms, vars_z, init_m=None, backend="auto", return_raw=False):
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

  # Handle rational normal scaling: H_orig_i = (1/L_i) * H_scaled_i
  # => P / prod H_orig_i^{m_i} = (prod L_i^{m_i}) * P / prod H_scaled_i^{m_i}
  has_scaling = any(sf != 1 for sf in arr.scale_factors)
  if has_scaling:
    num_scale = sp.Integer(1)
    for sf, m_i in zip(arr.scale_factors, init_m):
      if sf != 1 and m_i > 0:
        num_scale *= sp.Integer(sf) ** m_i
    num_poly = sp.expand(num_poly * num_scale)

  # --- PASS 1: Level-by-level integer-tuple circuit peeling (Numba mod-p fast path + Python fallback) ---
  is_const_rat_num = (not (num_poly.free_symbols & set(vars_z))) and num_poly.is_Rational and not has_scaling
  if return_raw and is_const_rat_num:
    raw_int = _pass1_jit_crt(arr, init_m, return_int_fracs=True)
    if raw_int is not None:
      t_pass1 = time.perf_counter() - t_start
      nq_p, nq_q = int(num_poly.p), int(num_poly.q)
      out_raw = {}
      for m_tup, (rp, rq) in raw_int.items():
        supp = tuple(i for i, p in enumerate(m_tup) if p > 0)
        key = (tuple(arr.labels[i] for i in supp), tuple(m_tup[i] for i in supp)) if supp else ((), ())
        if nq_p == 1 and nq_q == 1:
          out_raw[key] = (rp, rq)
        else:
          import math
          np_v, nq_v = rp * nq_p, rq * nq_q
          g = math.gcd(abs(np_v), nq_v)
          out_raw[key] = (np_v // g, nq_v // g)
      t_total = time.perf_counter() - t_start
      return out_raw, t_pass1, 0.0, t_total

  nbc_m = _pass1_jit_crt(arr, init_m, return_int_fracs=False)
  if nbc_m is None:
    from fractions import Fraction

    delta_list = []
    delta_idx_map = {}

    def _get_delta_idx(dc):
      if dc in delta_idx_map:
        return delta_idx_map[dc]
      idx = len(delta_list)
      delta_list.append(dc)
      delta_idx_map[dc] = idx
      return idx

    import heapq

    active_m = {init_m: {(): Fraction(1)}}
    heap = [(-sum(init_m), tuple(-x for x in init_m))]
    nbc_raw = {}

    while heap:
      _, neg_m = heapq.heappop(heap)
      m = tuple(-x for x in neg_m)
      cdict = active_m.pop(m, None)
      if not cdict:
        continue
      supp_mask = 0
      for i, p in enumerate(m):
        if p > 0:
          supp_mask |= 1 << i

      matched = arr.find_circuit_mask(supp_mask)
      if matched is None:
        tgt = nbc_raw.setdefault(m, {})
        for exp_t, frac in cdict.items():
          new_f = tgt.get(exp_t, Fraction(0)) + frac
          if new_f:
            tgt[exp_t] = new_f
          elif exp_t in tgt:
            del tgt[exp_t]
        continue

      sub, lam, delta_c = matched
      if delta_c != 0:
        if delta_c.is_Rational:
          dc_frac = Fraction(int(delta_c.p), int(delta_c.q))
          d_idx = None
        else:
          dc_frac = None
          d_idx = _get_delta_idx(delta_c)

        for idx_in_c, i in enumerate(sub):
          m_list = list(m)
          m_list[i] -= 1
          new_m = tuple(m_list)
          lam_i = lam[idx_in_c]
          if new_m not in active_m:
            heapq.heappush(heap, (-sum(new_m), tuple(-x for x in new_m)))
            active_m[new_m] = {}
          tgt = active_m[new_m]
          for exp_t, frac in cdict.items():
            if d_idx is None:
              new_exp = exp_t
              step_f = frac * Fraction(lam_i, 1) / dc_frac
            else:
              e_list = list(exp_t) + [0] * (d_idx + 1 - len(exp_t))
              e_list[d_idx] += 1
              new_exp = tuple(e_list)
              step_f = frac * lam_i
            new_f = tgt.get(new_exp, Fraction(0)) + step_f
            if new_f:
              tgt[new_exp] = new_f
            elif new_exp in tgt:
              del tgt[new_exp]
      else:
        i_max = sub[-1]
        lam_max = lam[-1]
        for idx_in_c in range(len(sub) - 1):
          i = sub[idx_in_c]
          m_list = list(m)
          m_list[i] -= 1
          m_list[i_max] += 1
          new_m = tuple(m_list)
          ratio = Fraction(-lam[idx_in_c], lam_max)
          if new_m not in active_m:
            heapq.heappush(heap, (-sum(new_m), tuple(-x for x in new_m)))
            active_m[new_m] = {}
          tgt = active_m[new_m]
          for exp_t, frac in cdict.items():
            new_f = tgt.get(exp_t, Fraction(0)) + frac * ratio
            if new_f:
              tgt[exp_t] = new_f
            elif exp_t in tgt:
              del tgt[exp_t]

    nbc_m = {}
    for m, cdict in nbc_raw.items():
      if not cdict:
        continue
      expr = sp.Integer(0)
      for exp_t, frac in cdict.items():
        term = sp.Rational(frac.numerator, frac.denominator)
        for d_i, pw in enumerate(exp_t):
          if pw:
            term = term / (delta_list[d_i] ** pw)
        expr += term
      if expr != 0:
        nbc_m[m] = sp.together(expr) if len(cdict) > 1 else expr

  t_pass1 = time.perf_counter() - t_start

  # --- PASS 2: One cached affine chart substitution per distinct NBC simplex I ---
  t_p2_start = time.perf_counter()
  flint_payload = None
  if not (num_poly.free_symbols & set(vars_z)):
    is_one = (num_poly == 1)
    out = {}
    labels_t = arr.labels
    for m, coeff in nbc_m.items():
      if coeff == 0:
        continue
      supp = [i for i, pw in enumerate(m) if pw > 0]
      key = (tuple(labels_t[i] for i in supp), tuple(m[i] for i in supp)) if supp else ((), ())
      out[key] = coeff if is_one else sp.cancel(coeff * num_poly)
  elif backend == "sympy":
    out = _pass2_sympy(arr, nbc_m, num_poly, denom_forms, vars_z)
  elif backend == "modp":
    cpp_out = _try_pass2_cpp_3prime_wang(arr, nbc_m, num_poly, vars_z)
    if cpp_out is not None:
      out = cpp_out
      flint_payload = "cpp_done"
    else:
      from .finite_field import pass2_modp

      flint_payload = pass2_modp(arr, nbc_m, num_poly, denom_forms, vars_z, return_flint=True)
  elif backend == "flint":
    flint_payload = _pass2_flint(arr, nbc_m, num_poly, denom_forms, vars_z, return_flint=True)
  else:
    cpp_out = _try_pass2_cpp_3prime_wang(arr, nbc_m, num_poly, vars_z)
    if cpp_out is not None:
      out = cpp_out
      flint_payload = "cpp_done"
    elif HAS_FLINT:
      try:
        if arr.r >= 6:
          from .finite_field import HAS_FLINT_MODP, pass2_modp

          if HAS_FLINT_MODP:
            flint_payload = pass2_modp(arr, nbc_m, num_poly, denom_forms, vars_z, return_flint=True)
          else:
            flint_payload = _pass2_flint(arr, nbc_m, num_poly, denom_forms, vars_z, return_flint=True)
        else:
          flint_payload = _pass2_flint(arr, nbc_m, num_poly, denom_forms, vars_z, return_flint=True)
      except Exception:
        flint_payload = None
        out = _pass2_sympy(arr, nbc_m, num_poly, denom_forms, vars_z)
    else:
      out = _pass2_sympy(arr, nbc_m, num_poly, denom_forms, vars_z)

  if flint_payload == "cpp_done":
    t_pass2 = time.perf_counter() - t_p2_start
  elif flint_payload is not None:
    cur_flint, ctx_full, all_params_f, exprs_flint, all_symbols_f = flint_payload
    out = _canonicalize_nbc_flint(arr, cur_flint, ctx_full, all_params_f, exprs_flint, all_symbols_f)
    t_pass2 = time.perf_counter() - t_p2_start
  elif num_poly.free_symbols & set(vars_z):
    t_pass2 = time.perf_counter() - t_p2_start
    out = _canonicalize_nbc_output(arr, out)
  else:
    t_pass2 = time.perf_counter() - t_p2_start
    out = {(((), ()) if k == () else k): v for k, v in out.items() if v != 0}
  if has_scaling:
    lbl_to_idx = {lbl: idx for idx, lbl in enumerate(arr.labels)}
    scaled_out = {}
    for key, val in out.items():
      if key not in ((), ((), ())):
        lbls, pows = key
        denom_scale = sp.Integer(1)
        for lbl, pw in zip(lbls, pows):
          sf = arr.scale_factors[lbl_to_idx[lbl]]
          if sf != 1:
            denom_scale *= sp.Integer(sf) ** int(pw)
        scaled_out[key] = sp.cancel(val / denom_scale) if denom_scale != 1 else val
      else:
        scaled_out[key] = val
    out = scaled_out
  t_total = time.perf_counter() - t_start
  return out, t_pass1, t_pass2, t_total


def canonical_comp_indices(arr, supp_indices):
  """Return the lexicographically first (r - |I|) variable indices completing N_I to rank r."""
  if not supp_indices:
    return tuple(range(arr.r))
  if len(supp_indices) == arr.r:
    return ()
  if HAS_FLINT:
    k_len = len(supp_indices)
    flat_rev = [arr.normals[i][arr.r - 1 - c] for i in supp_indices for c in range(arr.r)]
    r_mat, rk = fmpq_mat(k_len, arr.r, flat_rev).rref()
    pivots = set()
    for row in range(rk):
      for c in range(arr.r):
        if r_mat[row, c] != 0:
          pivots.add(arr.r - 1 - c)
          break
    return tuple(j for j in range(arr.r) if j not in pivots)
  n_sub = sp.Matrix([arr.normals[i] for i in supp_indices])
  _, rev_pivots = n_sub[:, ::-1].rref()
  pivots = {arr.r - 1 - p for p in rev_pivots}
  return tuple(j for j in range(arr.r) if j not in pivots)


def symbolic_support_pass1(arr, init_m=None):
  """Discover all reachable terminal NBC exponent tuples m in Z_{\ge 0}^M with zero polynomial arithmetic.

  Applies Move B (non-central circuit peel, Delta_C != 0) and Move C (central broken-circuit
  replacement, Delta_C == 0) purely on integer exponent tuples, capturing central-flat
  multiplicity boosts automatically.
  """
  M = arr.M
  if init_m is None:
    init_m = tuple(1 for _ in range(M))
  else:
    init_m = tuple(int(p) for p in init_m)

  seen = {init_m}
  stack = [init_m]
  terminal = set()

  while stack:
    m = stack.pop()
    supp_mask = 0
    for i, p in enumerate(m):
      if p > 0:
        supp_mask |= 1 << i
    matched = arr.find_circuit_mask(supp_mask)
    if matched is None:
      terminal.add(m)
      continue
    sub, _, delta_c = matched
    if delta_c != 0:
      for i in sub:
        ml = list(m)
        ml[i] -= 1
        nm = tuple(ml)
        if nm not in seen:
          seen.add(nm)
          stack.append(nm)
    else:
      i_max = sub[-1]
      for i in sub[:-1]:
        ml = list(m)
        ml[i] -= 1
        ml[i_max] += 1
        nm = tuple(ml)
        if nm not in seen:
          seen.add(nm)
          stack.append(nm)

  return sorted(terminal)


def flat_jet_simple_coefficients(num_poly, denom_forms, vars_z):
  """Step 1 Flat-Jet fast path for squarefree hyperplane arrangements.

  Enumerates 0-dimensional intersection points p_F = cap_{i in F} {H_i = 0}.
  On simple flats (|F| == r), extracts exact scalar NBC coefficients via a single
  1x1 evaluation c_F = P(p_F) / prod_{l not in F} H_l(p_F) with zero circuit peeling,
  while isolating degenerate flats (|F| > r) for local central peeling.

  Returns:
      dict with keys ``'simple_flats'`` (mapping ``(lbl_tuple, (1,...,1)) -> coeff``),
      ``'simple_points'`` (mapping ``idx_tuple -> point_dict``), and
      ``'degenerate_flats'`` (list of ``(point_dict, idx_tuple)``).
  """
  from itertools import combinations

  arr = HyperplaneArrangement(denom_forms, vars_z)
  r = arr.r
  M = arr.M
  num_expr = sp.sympify(num_poly)

  point_to_indices = {}
  point_dicts = {}

  for comb in combinations(range(M), r):
    if HAS_FLINT:
      flat = [arr.normals[i][j] for i in comb for j in range(r)]
      n_mat = fmpz_mat(r, r, flat)
      if n_mat.det() == 0:
        continue
      n_inv = n_mat.inv()
      pt_tuple = []
      for row in range(r):
        val = sp.Integer(0)
        for col, i in enumerate(comb):
          c_rc = n_inv[row, col]
          if c_rc != 0:
            val += sp.Rational(int(c_rc.p), int(c_rc.q)) * (-arr.consts[i])
        pt_tuple.append(sp.cancel(val))
      pt_key = tuple(pt_tuple)
    else:
      n_mat = sp.Matrix([arr.normals[i] for i in comb])
      if n_mat.det() == 0:
        continue
      c_vec = sp.Matrix([-arr.consts[i] for i in comb])
      sol_v = n_mat.inv() * c_vec
      pt_key = tuple(sp.cancel(sol_v[row]) for row in range(r))

    if pt_key not in point_to_indices:
      pt_d = dict(zip(arr.vars_z, pt_key))
      vanishing = tuple(
          i for i in range(M) if sp.cancel(arr.exprs[i].subs(pt_d)) == 0
      )
      point_to_indices[pt_key] = vanishing
      point_dicts[pt_key] = pt_d

  simple_flats = {}
  simple_points = {}
  degenerate_flats = []

  for pt_key, vanishing in point_to_indices.items():
    pt_d = point_dicts[pt_key]
    if len(vanishing) == r:
      p_val = sp.cancel(num_expr.subs(pt_d))
      denom_prod = sp.Integer(1)
      for l_idx in range(M):
        if l_idx not in vanishing:
          denom_prod *= arr.exprs[l_idx].subs(pt_d)
      coeff = sp.cancel(p_val / denom_prod)
      lbl_key = (tuple(arr.labels[i] for i in vanishing), (1,) * r)
      if coeff != 0:
        simple_flats[lbl_key] = coeff
      simple_points[vanishing] = pt_d
    elif len(vanishing) > r:
      degenerate_flats.append((pt_d, vanishing))

  return {
      "simple_flats": simple_flats,
      "simple_points": simple_points,
      "degenerate_flats": degenerate_flats,
  }


