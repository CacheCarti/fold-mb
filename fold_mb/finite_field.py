import math
import sympy as sp

try:
  import flint
  from flint import nmod_mat, nmod_mpoly_ctx

  HAS_FLINT_MODP = True
except ImportError:
  HAS_FLINT_MODP = False


# Verified 61-bit primes (< 2^61) for C-speed nmod_mpoly / nmod_mat arithmetic
PRIMES_61 = (
    2305843009213693951,
    2305843009213693921,
    2305843009213693907,
    2305843009213693723,
    2305843009213693693,
    2305843009213693669,
    2305843009213693657,
    2305843009213693549,
)


def crt_pair(r1, m1, r2, m2):
  """Combine (r1 mod m1) and (r2 mod m2) via Chinese Remainder Theorem."""
  k = ((r2 - r1) * pow(m1, -1, m2)) % m2
  m = m1 * m2
  return (r1 + m1 * k) % m, m


def crt_list(residues, moduli):
  """Combine a sequence of residues and pairwise-coprime moduli via CRT."""
  r, m = residues[0] % moduli[0], moduli[0]
  for r_next, m_next in zip(residues[1:], moduli[1:]):
    r, m = crt_pair(r, m, r_next % m_next, m_next)
  return r, m


def wang_rational_reconstruct(a, m):
  """Wang's algorithm: recover (num, den) in Q from a mod m with 2*|num|*den < m.

  Returns (num, den) with gcd(|num|, den) == 1 and den > 0, or None if modulus
  m is insufficient for unique reconstruction.
  """
  a %= m
  if a == 0:
    return 0, 1
  r0, r1 = m, a
  t0, t1 = 0, 1
  while 2 * r1 * r1 > m:
    q = r0 // r1
    r0, r1 = r1, r0 - q * r1
    t0, t1 = t1, t0 - q * t1
  if t1 < 0:
    r1, t1 = -r1, -t1
  if t1 == 0 or math.gcd(abs(r1), t1) != 1 or 2 * t1 * t1 >= m:
    return None
  return int(r1), int(t1)


def _poly_terms_dict(expr, gens):
  """Extract {(monomial_tuple): (p, q)} for an expression over gens."""
  if not gens:
    c = sp.Rational(expr)
    return {(): (int(c.p), int(c.q))}
  p = sp.Poly(expr, *gens)
  return {tuple(m): (int(c.p), int(c.q)) for m, c in p.terms()}


def _terms_dict_to_sympy_fast(terms_dict, sym_list):
  """Convert {(monomial_tuple): (num, den)} into a SymPy expression via AST."""
  muls = []
  for m, (cp, cq) in terms_dict.items():
    if cp == 0:
      continue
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


def _eval_pass2_single_prime(
    arr, by_support, num_poly, all_params, vars_z, p
):
  """Evaluate Pass 2 chart substitutions and term accumulation strictly mod p."""
  param_names = tuple(str(s) for s in all_params)
  z_names = tuple(str(s) for s in vars_z)
  r = len(vars_z)
  num_params = len(param_names)

  ctx_params = nmod_mpoly_ctx.get(param_names, p, "lex")
  ctx_full = nmod_mpoly_ctx.get(param_names + z_names, p, "lex")
  u_names = tuple(f"_U_{i}" for i in range(r))
  ctx_chart = nmod_mpoly_ctx.get(param_names + u_names, p, "lex")

  def to_modp(val_p, val_q):
    if val_q % p == 0:
      raise ZeroDivisionError(f"Denominator divisible by prime {p}")
    return (val_p * pow(val_q, -1, p)) % p

  num_t = _poly_terms_dict(num_poly, all_params + list(vars_z))
  num_mod = ctx_full.from_dict(
      {m: to_modp(cp, cq) for m, (cp, cq) in num_t.items()}
  )

  exprs_mod = []
  for expr in arr.exprs:
    et = _poly_terms_dict(expr, all_params + list(vars_z))
    exprs_mod.append(
        ctx_full.from_dict({m: to_modp(cp, cq) for m, (cp, cq) in et.items()})
    )

  completed = {}
  for supp_tuple, state_list in by_support.items():
    if not supp_tuple:
      continue
    if len(supp_tuple) == r:
      flat_n = [arr.normals[i][j] % p for i in supp_tuple for j in range(r)]
      n_mat = nmod_mat(r, r, flat_n, p)
      n_inv = n_mat.inv()

      u_gens = ctx_chart.gens()[num_params : num_params + r]
      c_chart = []
      for i in supp_tuple:
        ct = _poly_terms_dict(arr.consts[i], all_params)
        c_chart.append(
            ctx_chart.from_dict(
                {tuple(mon) + (0,) * r: to_modp(cp, cq) for mon, (cp, cq) in ct.items()}
            )
        )
      z_chart = []
      for j in range(r):
        zj = ctx_chart.from_dict({})
        for k in range(r):
          cjk = int(n_inv[j, k])
          if cjk != 0:
            zj += cjk * (u_gens[k] - c_chart[k])
        z_chart.append(zj)
      p_in_u = num_mod.compose(
          *(list(ctx_chart.gens()[:num_params]) + z_chart), ctx=ctx_chart
      )
      u_terms = {}
      for monom, c_val in p_in_u.to_dict().items():
        u_terms.setdefault(monom[num_params:], {})[monom[:num_params]] = c_val
      p_terms_mod = [
          (u_m, ctx_params.from_dict(pd)) for u_m, pd in u_terms.items()
      ]

      for m, base_coeff in state_list:
        b_num, b_den = sp.fraction(base_coeff)
        for monom, p_coeff in p_terms_mod:
          rem_lbls, rem_pows, leftover_pow = [], [], {}
          for k, i in enumerate(supp_tuple):
            net = m[i] - monom[k]
            if net > 0:
              rem_lbls.append(arr.labels[i])
              rem_pows.append(net)
            elif net < 0:
              leftover_pow[i] = -net
          key = (tuple(rem_lbls), tuple(rem_pows))
          completed.setdefault(key, []).append(
              (b_num, b_den, p_coeff, leftover_pow)
          )
    else:
      u_syms = [sp.Symbol(f"_U_{i}") for i in supp_tuple]
      eqs = [sp.Eq(arr.exprs[i], u_syms[k]) for k, i in enumerate(supp_tuple)]
      sol = sp.solve(eqs, arr.vars_z, dict=True)[0]
      p_in_u = sp.Poly(sp.expand(num_poly.subs(sol)), *u_syms)
      p_terms = p_in_u.terms()
      for m, base_coeff in state_list:
        b_num, b_den = sp.fraction(base_coeff)
        for monom, p_coeff in p_terms:
          rem_lbls, rem_pows, leftover_pow = [], [], {}
          for k, i in enumerate(supp_tuple):
            net = m[i] - monom[k]
            if net > 0:
              rem_lbls.append(arr.labels[i])
              rem_pows.append(net)
            elif net < 0:
              leftover_pow[i] = -net
          key = (tuple(rem_lbls), tuple(rem_pows))
          completed.setdefault(key, []).append(
              (b_num, b_den, p_coeff, leftover_pow)
          )

  out_mod = {}
  for key, terms in completed.items():
    by_den = {}
    for b_num, b_den, p_c, l_pow in terms:
      if isinstance(p_c, flint.nmod_mpoly):
        p_c_lifted = ctx_full.from_dict(
            {m + (0,) * r: c for m, c in p_c.to_dict().items()}
        )
      else:
        pc_t = _poly_terms_dict(p_c, all_params + list(vars_z))
        p_c_lifted = ctx_full.from_dict(
            {m: to_modp(cp, cq) for m, (cp, cq) in pc_t.items()}
        )
      tp = p_c_lifted
      for il, pw in l_pow.items():
        tp *= exprs_mod[il] ** pw
      if b_num.is_Rational:
        tp *= to_modp(int(b_num.p), int(b_num.q))
      else:
        bnt = _poly_terms_dict(b_num, all_params)
        tp *= ctx_full.from_dict(
            {m + (0,) * r: to_modp(cp, cq) for m, (cp, cq) in bnt.items()}
        )
      by_den.setdefault(b_den, ctx_full.from_dict({}))
      by_den[b_den] += tp

    nonempty = {
        b_den: {m: int(c) for m, c in sp_p.to_dict().items()}
        for b_den, sp_p in by_den.items()
        if not sp_p.is_zero()
    }
    if nonempty:
      out_mod[key] = nonempty
  return out_mod


def pass2_modp(arr, nbc_m, num_poly, denom_forms, vars_z):
  """Modular Pass 2 over 61-bit primes with CRT + Wang rational reconstruction.

  Executes C-level nmod_mpoly arithmetic mod p_i and certifies exact Q
  coefficients against an independent verification prime.
  """
  if not HAS_FLINT_MODP:
    raise RuntimeError("python-flint nmod_mpoly is required for pass2_modp")

  all_params = sorted(
      set().union(
          *(expr.free_symbols for _, expr in denom_forms),
          num_poly.free_symbols,
      )
      - set(vars_z),
      key=str,
  )
  all_symbols = all_params + list(vars_z)

  by_support = {}
  for m, coeff in nbc_m.items():
    if coeff == 0:
      continue
    supp_tuple = tuple(i for i, p in enumerate(m) if p > 0)
    by_support.setdefault(supp_tuple, []).append((m, coeff))

  out = {}
  if () in by_support:
    total_c = sum(c for _, c in by_support[()])
    val0 = sp.expand(total_c * num_poly)
    if val0 != 0:
      out[()] = val0

  # Collect modular evaluations sequentially across PRIMES_61
  prime_iter = iter(PRIMES_61)
  used_primes = []
  mod_results = []

  def _next_valid_modp():
    for p in prime_iter:
      try:
        res = _eval_pass2_single_prime(
            arr, by_support, num_poly, all_params, vars_z, p
        )
        return p, res
      except ZeroDivisionError:
        continue
    raise RuntimeError("Exhausted 61-bit prime pool during mod-p Pass 2")

  p0, res0 = _next_valid_modp()
  used_primes.append(p0)
  mod_results.append(res0)

  # Always pull at least one independent verification prime
  p_ver, res_ver = _next_valid_modp()

  # Incremental CRT + Wang reconstruction
  crt_mod = p0
  crt_state = {}
  for key, den_map in res0.items():
    crt_state[key] = {}
    for b_den, m_dict in den_map.items():
      crt_state[key][b_den] = dict(m_dict)

  while True:
    all_ok = True
    reconstructed = {}

    # Union all keys/denominators/monomials seen in crt_state or res_ver
    all_keys = set(crt_state.keys()) | set(res_ver.keys())
    for key in all_keys:
      reconstructed[key] = {}
      d_crt = crt_state.get(key, {})
      d_ver = res_ver.get(key, {})
      for b_den in set(d_crt.keys()) | set(d_ver.keys()):
        m_crt = d_crt.get(b_den, {})
        m_ver = d_ver.get(b_den, {})
        rec_terms = {}
        for monom in set(m_crt.keys()) | set(m_ver.keys()):
          a_crt = m_crt.get(monom, 0)
          a_ver = m_ver.get(monom, 0)
          rat = wang_rational_reconstruct(a_crt, crt_mod)
          if rat is None:
            all_ok = False
            break
          cp, cq = rat
          if cq % p_ver == 0 or (cp * pow(cq, -1, p_ver)) % p_ver != a_ver:
            all_ok = False
            break
          if cp != 0:
            rec_terms[monom] = (cp, cq)
        if not all_ok:
          break
        if rec_terms:
          reconstructed[key][b_den] = rec_terms
      if not all_ok:
        break

    if all_ok:
      for key, den_map in reconstructed.items():
        val = sp.Integer(0)
        for b_den, rec_terms in den_map.items():
          num_sp = _terms_dict_to_sympy_fast(rec_terms, all_symbols)
          if num_sp != 0:
            val += num_sp / b_den
        if val != 0:
          out[key] = val
      break

    # Incorporate verification prime into CRT state and fetch a new verification prime
    used_primes.append(p_ver)
    mod_results.append(res_ver)
    for key in set(crt_state.keys()) | set(res_ver.keys()):
      d_crt = crt_state.setdefault(key, {})
      d_ver = res_ver.get(key, {})
      for b_den in set(d_crt.keys()) | set(d_ver.keys()):
        m_crt = d_crt.setdefault(b_den, {})
        m_ver = d_ver.get(b_den, {})
        for monom in set(m_crt.keys()) | set(m_ver.keys()):
          m_crt[monom], _ = crt_pair(
              m_crt.get(monom, 0), crt_mod, m_ver.get(monom, 0), p_ver
          )
    crt_mod *= p_ver
    p_ver, res_ver = _next_valid_modp()

  return out


def fold_mb_nbc_eval_point(num_poly, denom_forms, vars_z, param_subs, init_m=None):
  """Evaluate an NBC partial-fraction decomposition at a rational parameter point.

  Substitutes ``param_subs`` before Pass 2 and executes modular Pass 2 + CRT
  reconstruction for rapid numerical/rational probing on multi-scale integrals.
  """
  from .nbc_pfd import fold_mb_nbc_reduce

  sub_num = sp.expand(num_poly.subs(param_subs))
  sub_den = [(lbl, sp.expand(expr.subs(param_subs))) for lbl, expr in denom_forms]
  nbc_dict, _, _, _ = fold_mb_nbc_reduce(
      sub_num, sub_den, vars_z, init_m=init_m, backend="modp"
  )
  return nbc_dict


