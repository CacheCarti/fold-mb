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
  bn_flint_cache = {}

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
        if b_num not in bn_flint_cache:
          bn_terms = _poly_terms(b_num, all_params)
          bn_flint_cache[b_num] = ctx_full.from_dict(
              {m + (0,) * r: fmpq(p, q) for m, (p, q) in bn_terms.items()}
          )
        term_poly *= bn_flint_cache[b_num]

      by_den.setdefault(b_den, ctx_full.from_dict({}))
      by_den[b_den] += term_poly

    if not by_den:
      continue
    if len(by_den) == 1:
      b_den, sum_poly = next(iter(by_den.items()))
      if not sum_poly.is_zero():
        num_sp = _flint_poly_to_sympy_fast(sum_poly, all_symbols)
        if num_sp != 0:
          out[key] = num_sp / b_den
    else:
      # Combine over common denominator inside C-level FLINT fmpq_mpoly so exact zeros vanish instantly
      den_flint = {}
      for b_den in by_den:
        if b_den.is_Rational:
          den_flint[b_den] = ctx_full.constant(fmpq(int(b_den.p), int(b_den.q)))
        else:
          dt = _poly_terms(b_den, all_params + list(vars_z))
          den_flint[b_den] = ctx_full.from_dict({m: fmpq(p, q) for m, (p, q) in dt.items()})
      lcm_f = ctx_full.constant(1)
      for df in den_flint.values():
        g_d = lcm_f.gcd(df)
        lcm_f = lcm_f * (df / g_d)
      tot_num = ctx_full.from_dict({})
      for b_den, sum_poly in by_den.items():
        if not sum_poly.is_zero():
          tot_num += sum_poly * (lcm_f / den_flint[b_den])
      if not tot_num.is_zero():
        g_fin = tot_num.gcd(lcm_f)
        if g_fin != ctx_full.constant(1):
          tot_num = tot_num / g_fin
          lcm_f = lcm_f / g_fin
        num_sp = _flint_poly_to_sympy_fast(tot_num, all_symbols)
        den_sp = _flint_poly_to_sympy_fast(lcm_f, all_symbols)
        if num_sp != 0:
          out[key] = num_sp / den_sp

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

  all_params = sorted(
      set().union(*(e.free_symbols for e in arr.exprs), *(v.free_symbols for v in cur.values()))
      - set(arr.vars_z),
      key=str,
  )
  param_names = tuple(str(s) for s in all_params)
  n_p = len(param_names)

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

      if HAS_FLINT:
        u_names = tuple(f"_Uc_{i}" for i in range(k_len))
        comp_names = tuple(str(s) for s in comp_vars)
        z_names = tuple(str(s) for s in arr.vars_z)
        ctx_in = fmpq_mpoly_ctx.get(param_names + z_names, "lex")
        ctx_ch = fmpq_mpoly_ctx.get(param_names + u_names + comp_names, "lex")
        ch_gens = ctx_ch.gens()
        p_gens = list(ch_gens[:n_p])
        z_sub_flint = []
        for z in arr.vars_z:
          zt = _poly_terms(sol[z], all_params + u_syms + list(comp_vars))
          z_sub_flint.append(ctx_ch.from_dict({m: fmpq(p, q) for m, (p, q) in zt.items()}))

        # Process each additive fraction term_frac = num_t / den_t without expanding den_t
        for term_frac in sp.Add.make_args(expr):
          num_t, den_t = sp.fraction(term_frac)
          if den_t.free_symbols & set(arr.vars_z):
            num_t, den_t = sp.fraction(sp.together(term_frac))
          nt = _poly_terms(num_t, all_params + list(arr.vars_z))
          nf = ctx_in.from_dict({m: fmpq(p, q) for m, (p, q) in nt.items()})
          nc = nf.compose(*(p_gens + z_sub_flint), ctx=ctx_ch)
          by_u = {}
          for monom, c_val in nc.to_dict().items():
            u_m = monom[n_p : n_p + k_len]
            pc_m = monom[:n_p] + monom[n_p + k_len :]
            by_u.setdefault(u_m, {})[pc_m] = c_val
          ctx_pc = fmpq_mpoly_ctx.get(param_names + comp_names, "lex")
          pc_syms = all_params + list(comp_vars)
          for monom, pc_dict in by_u.items():
            p_coeff = _flint_poly_to_sympy_fast(ctx_pc.from_dict(pc_dict), pc_syms) / den_t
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
      else:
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
  if num_poly.free_symbols & set(vars_z):
    out = _canonicalize_nbc_output(arr, out)
  else:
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


