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
    2305843009213693613,
    2305843009213693549,
)
assert all(sp.isprime(p) for p in PRIMES_61), "PRIMES_61 must contain strictly prime moduli"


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

  from .nbc_pfd import canonical_comp_indices

  const_terms_cache = {}
  pow_cache = {}
  bn_params_cache = {}
  bn_full_cache = {}
  out_mod = {}

  def _expr_pow(il, pw):
    k = (il, pw)
    res = pow_cache.get(k)
    if res is None:
      res = exprs_mod[il] ** pw
      pow_cache[k] = res
    return res

  leftover_cache = {}
  def _leftover_poly(l_key):
    lp = leftover_cache.get(l_key)
    if lp is None:
      lp = ctx_full.constant(1)
      for il, pw in l_key:
        lp *= _expr_pow(il, pw)
      leftover_cache[l_key] = lp
    return lp

  for supp_tuple, state_list in by_support.items():
    if not supp_tuple:
      continue
    k_len = len(supp_tuple)
    comp_indices = () if k_len == r else canonical_comp_indices(arr, supp_tuple)

    flat_n = [arr.normals[i][j] % p for i in supp_tuple for j in range(r)]
    for j in comp_indices:
      for col in range(r):
        flat_n.append(1 if col == j else 0)
    n_inv = nmod_mat(r, r, flat_n, p).inv()

    u_names_k = tuple(f"_U_{i}" for i in range(k_len))
    comp_names = tuple(str(arr.vars_z[j]) for j in comp_indices)
    ctx_ch = nmod_mpoly_ctx.get(param_names + u_names_k + comp_names, p, "lex")
    ch_gens = ctx_ch.gens()
    p_gens = list(ch_gens[:num_params])
    u_gens = ch_gens[num_params : num_params + k_len]
    comp_gens = ch_gens[num_params + k_len : num_params + r]

    c_chart = []
    for i in supp_tuple:
      ct = const_terms_cache.get(i)
      if ct is None:
        ct = _poly_terms_dict(arr.consts[i], all_params)
        const_terms_cache[i] = ct
      c_chart.append(
          ctx_ch.from_dict(
              {tuple(mon) + (0,) * r: to_modp(cp, cq) for mon, (cp, cq) in ct.items()}
          )
      )
    rhs_ch = [u_gens[s] - c_chart[s] for s in range(k_len)] + list(comp_gens)
    z_chart = []
    for j in range(r):
      zj = ctx_ch.from_dict({})
      for k in range(r):
        cjk = int(n_inv[j, k])
        if cjk != 0:
          zj += cjk * rhs_ch[k]
      z_chart.append(zj)

    p_in_u = num_mod.compose(*(p_gens + z_chart), ctx=ctx_ch)

    if not comp_indices:
      u_terms = {}
      for monom, c_val in p_in_u.to_dict().items():
        u_terms.setdefault(monom[num_params:], {})[monom[:num_params]] = c_val
      p_terms_local = [
          (u_m, ctx_params.from_dict(pd)) for u_m, pd in u_terms.items()
      ]
      grouped = {}
      for m, base_coeff in state_list:
        b_num, b_den = sp.fraction(base_coeff)
        if b_den.is_Rational:
          b_den_key = 1
          if b_num.is_Rational:
            bf = to_modp(int(b_num.p), int(b_num.q) * int(b_den.p) // 1 if b_den.q == 1 else int(b_num.q))
            if b_den.q != 1 or b_den.p != 1:
              bf = (int(b_num.p) * int(b_den.q) * pow((int(b_num.q) * int(b_den.p)) % p, -1, p)) % p
          else:
            bf = bn_params_cache.get(base_coeff)
            if bf is None:
              bnt = _poly_terms_dict(b_num, all_params)
              inv_bd = to_modp(int(b_den.q), int(b_den.p))
              bf = ctx_params.from_dict(
                  {mp_: (to_modp(cp, cq) * inv_bd) % p for mp_, (cp, cq) in bnt.items()}
              )
              bn_params_cache[base_coeff] = bf
        else:
          b_den_key = b_den
          if b_num.is_Rational:
            bf = to_modp(int(b_num.p), int(b_num.q))
          else:
            bf = bn_params_cache.get(b_num)
            if bf is None:
              bnt = _poly_terms_dict(b_num, all_params)
              bf = ctx_params.from_dict(
                  {mp_: to_modp(cp, cq) for mp_, (cp, cq) in bnt.items()}
              )
              bn_params_cache[b_num] = bf
        for monom, p_coeff in p_terms_local:
          rem_lbls, rem_pows, leftover_list = [], [], []
          for k, i in enumerate(supp_tuple):
            net = m[i] - monom[k]
            if net > 0:
              rem_lbls.append(arr.labels[i])
              rem_pows.append(net)
            elif net < 0:
              leftover_list.append((i, -net))
          key = (tuple(rem_lbls), tuple(rem_pows)) if rem_lbls else ((), ())
          g_key = (key, b_den_key, tuple(leftover_list))
          tp_p = p_coeff * bf
          prev = grouped.get(g_key)
          grouped[g_key] = tp_p if prev is None else prev + tp_p

      for (key, b_den, l_key), sum_p in grouped.items():
        if sum_p.is_zero():
          continue
        tp = ctx_full.from_dict({mp_ + (0,) * r: c for mp_, c in sum_p.to_dict().items()})
        if l_key:
          tp *= _leftover_poly(l_key)
        if not tp.is_zero():
          d_map = out_mod.setdefault(key, {})
          prev = d_map.get(b_den)
          d_map[b_den] = prev + tp if prev is not None else tp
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
          (u_m, ctx_full.from_dict(fd)) for u_m, fd in u_terms.items()
      ]
      grouped = {}
      for m, base_coeff in state_list:
        b_num, b_den = sp.fraction(base_coeff)
        if b_den.is_Rational:
          b_den_key = 1
          if b_num.is_Rational:
            bf = (int(b_num.p) * int(b_den.q) * pow((int(b_num.q) * int(b_den.p)) % p, -1, p)) % p
          else:
            bf = bn_full_cache.get(base_coeff)
            if bf is None:
              bnt = _poly_terms_dict(b_num, all_params)
              inv_bd = to_modp(int(b_den.q), int(b_den.p))
              bf = ctx_full.from_dict(
                  {mp_ + (0,) * r: (to_modp(cp, cq) * inv_bd) % p for mp_, (cp, cq) in bnt.items()}
              )
              bn_full_cache[base_coeff] = bf
        else:
          b_den_key = b_den
          if b_num.is_Rational:
            bf = to_modp(int(b_num.p), int(b_num.q))
          else:
            bf = bn_full_cache.get(b_num)
            if bf is None:
              bnt = _poly_terms_dict(b_num, all_params)
              bf = ctx_full.from_dict(
                  {mp_ + (0,) * r: to_modp(cp, cq) for mp_, (cp, cq) in bnt.items()}
              )
              bn_full_cache[b_num] = bf
        for monom, p_coeff in p_terms_full:
          rem_lbls, rem_pows, leftover_list = [], [], []
          for k, i in enumerate(supp_tuple):
            net = m[i] - monom[k]
            if net > 0:
              rem_lbls.append(arr.labels[i])
              rem_pows.append(net)
            elif net < 0:
              leftover_list.append((i, -net))
          key = (tuple(rem_lbls), tuple(rem_pows)) if rem_lbls else ((), ())
          g_key = (key, b_den_key, tuple(leftover_list))
          tp_p = p_coeff * bf
          prev = grouped.get(g_key)
          grouped[g_key] = tp_p if prev is None else prev + tp_p

      for (key, b_den, l_key), sum_p in grouped.items():
        if sum_p.is_zero():
          continue
        tp = sum_p * _leftover_poly(l_key) if l_key else sum_p
        if not tp.is_zero():
          d_map = out_mod.setdefault(key, {})
          prev = d_map.get(b_den)
          d_map[b_den] = prev + tp if prev is not None else tp

  return {
      k: {bd: {m: int(c) for m, c in poly.to_dict().items()} for bd, poly in d_map.items() if not poly.is_zero()}
      for k, d_map in out_mod.items()
      if any(not poly.is_zero() for poly in d_map.values())
  }


def pass2_modp(arr, nbc_m, num_poly, denom_forms, vars_z, return_flint=False):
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
  if not return_flint and () in by_support:
    total_c = sum(c for _, c in by_support[()])
    val0 = sp.expand(total_c * num_poly)
    if val0 != 0:
      out[()] = val0

  # O(1) constant-numerator fast path: if num_poly is independent of vars_z, no chart substitution is needed
  if not (num_poly.free_symbols & set(vars_z)):
    num_exp = sp.expand(num_poly)
    for supp_tuple, state_list in by_support.items():
      if not supp_tuple:
        continue
      lbls = tuple(arr.labels[i] for i in supp_tuple)
      for m, coeff in state_list:
        key = (lbls, tuple(m[i] for i in supp_tuple))
        val = coeff * num_exp if num_exp.is_number else sp.expand(coeff * num_exp)
        if val != 0:
          out[key] = out.get(key, sp.Integer(0)) + val
    return {k: v for k, v in out.items() if v != 0}

  # Collect modular evaluations (parallelized across 2 primes for large systems)
  prime_iter = iter(PRIMES_61)
  used_primes = []
  mod_results = []

  def _eval_prime_safe(p):
    try:
      return p, _eval_pass2_single_prime(
          arr, by_support, num_poly, all_params, vars_z, p
      )
    except ZeroDivisionError:
      return p, None

  def _next_valid_modp():
    for p in prime_iter:
      _, res = _eval_prime_safe(p)
      if res is not None:
        return p, res
    raise RuntimeError("Exhausted 61-bit prime pool during mod-p Pass 2")

  if len(nbc_m) >= 500:
    from concurrent.futures import ThreadPoolExecutor

    cands_p = [next(prime_iter), next(prime_iter)]
    with ThreadPoolExecutor(max_workers=2) as pool:
      futs = [pool.submit(_eval_prime_safe, pc) for pc in cands_p]
      pair = [f.result() for f in futs]
    valid = [(p, r) for p, r in pair if r is not None]
    while len(valid) < 2:
      valid.append(_next_valid_modp())
    (p0, res0), (p_ver, res_ver) = valid[0], valid[1]
  else:
    p0, res0 = _next_valid_modp()
    p_ver, res_ver = _next_valid_modp()
  used_primes.append(p0)
  mod_results.append(res0)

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
      if return_flint:
        from flint import fmpq, fmpq_mpoly_ctx

        param_names = tuple(str(s) for s in all_params)
        z_names = tuple(str(s) for s in vars_z)
        r = len(vars_z)
        ctx_full = fmpq_mpoly_ctx.get(param_names + z_names, "lex")
        exprs_flint = [
            ctx_full.from_dict({m: fmpq(cp, cq) for m, (cp, cq) in _poly_terms_dict(e, all_symbols).items()})
            for e in arr.exprs
        ]
        cur_flint = {}
        if () in by_support:
          num_flint = ctx_full.from_dict(
              {m: fmpq(cp, cq) for m, (cp, cq) in _poly_terms_dict(num_poly, all_symbols).items()}
          )
          tgt0 = cur_flint.setdefault(((), ()), {})
          for _, base_coeff in by_support[()]:
            b_num, b_den = sp.fraction(base_coeff)
            if b_num.is_Rational:
              tp = num_flint * fmpq(int(b_num.p), int(b_num.q))
            else:
              bnt = _poly_terms_dict(b_num, all_params)
              tp = num_flint * ctx_full.from_dict({mp_ + (0,) * r: fmpq(cp, cq) for mp_, (cp, cq) in bnt.items()})
            prev = tgt0.get(b_den)
            tgt0[b_den] = tp if prev is None else prev + tp
        for key, den_map in reconstructed.items():
          tgt = cur_flint.setdefault(key, {})
          for b_den, rec_terms in den_map.items():
            fp = ctx_full.from_dict({m: fmpq(cp, cq) for m, (cp, cq) in rec_terms.items()})
            if not fp.is_zero():
              prev = tgt.get(b_den)
              tgt[b_den] = fp if prev is None else prev + fp
        return cur_flint, ctx_full, all_params, exprs_flint, all_symbols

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


def rref_nullspace_modp_flint(rows_modp, n_cols, p):
  """Canonical Reduced Row Echelon Form (RREF) nullspace over F_p using flint.nmod_mat.

  Locks pivot and free columns identically across primes so CRT/Wang lifting
  operates entry-by-entry on a canonical basis.

  Returns:
      (pivot_cols, free_cols, basis_vectors) where each basis vector has length n_cols.
  """
  n_rows = len(rows_modp)
  if n_rows == 0:
    eye_vecs = [[1 if j == i else 0 for j in range(n_cols)] for i in range(n_cols)]
    return (), tuple(range(n_cols)), eye_vecs

  if HAS_FLINT_MODP:
    flat = [x % p for row in rows_modp for x in row]
    mat = nmod_mat(n_rows, n_cols, flat, p)
    rmat, rank = mat.rref()
    rref_rows = [[int(rmat[i, j]) for j in range(n_cols)] for i in range(rank)]
  else:
    # Pure-Python RREF fallback
    a = [[x % p for x in row] for row in rows_modp]
    rank = 0
    for col in range(n_cols):
      piv = None
      for r_i in range(rank, n_rows):
        if a[r_i][col] != 0:
          piv = r_i
          break
      if piv is None:
        continue
      a[rank], a[piv] = a[piv], a[rank]
      inv_p = pow(a[rank][col], p - 2, p)
      a[rank] = [(v * inv_p) % p for v in a[rank]]
      for r_i in range(n_rows):
        if r_i != rank and a[r_i][col] != 0:
          fac = a[r_i][col]
          a[r_i] = [(a[r_i][c] - fac * a[rank][c]) % p for c in range(n_cols)]
      rank += 1
    rref_rows = a[:rank]

  pivot_cols = []
  for r_i in range(rank):
    for c_j in range(n_cols):
      if rref_rows[r_i][c_j] != 0:
        pivot_cols.append(c_j)
        break
  piv_set = set(pivot_cols)
  free_cols = [c for c in range(n_cols) if c not in piv_set]

  basis = []
  for f_col in free_cols:
    vec = [0] * n_cols
    vec[f_col] = 1
    for r_i, p_col in enumerate(pivot_cols):
      val = rref_rows[r_i][f_col]
      if val != 0:
        vec[p_col] = (p - val) % p
    basis.append(vec)
  return tuple(pivot_cols), tuple(free_cols), basis


def rref_solve_modp_flint(a_rows, b_vec, p):
  """Canonical particular solution to A * x = b mod p (setting all free variables to 0).

  Uses C-level flint.nmod_mat.rref() on the augmented matrix [A | b].
  Returns solution list of length n_cols, or None if the system is inconsistent.
  """
  n_rows = len(a_rows)
  if n_rows == 0:
    return []
  n_cols = len(a_rows[0])

  if HAS_FLINT_MODP:
    flat = []
    for row, bi in zip(a_rows, b_vec):
      for x in row:
        flat.append(x % p)
      flat.append(bi % p)
    aug = nmod_mat(n_rows, n_cols + 1, flat, p)
    rmat, rank = aug.rref()
    rref_rows = [[int(rmat[i, j]) for j in range(n_cols + 1)] for i in range(rank)]
  else:
    a = [[x % p for x in row] + [bi % p] for row, bi in zip(a_rows, b_vec)]
    rank = 0
    for col in range(n_cols + 1):
      piv = None
      for r_i in range(rank, n_rows):
        if a[r_i][col] != 0:
          piv = r_i
          break
      if piv is None:
        continue
      a[rank], a[piv] = a[piv], a[rank]
      inv_p = pow(a[rank][col], p - 2, p)
      a[rank] = [(v * inv_p) % p for v in a[rank]]
      for r_i in range(n_rows):
        if r_i != rank and a[r_i][col] != 0:
          fac = a[r_i][col]
          a[r_i] = [(a[r_i][c] - fac * a[rank][c]) % p for c in range(n_cols + 1)]
      rank += 1
    rref_rows = a[:rank]

  sol = [0] * n_cols
  for r_i in range(rank):
    piv_c = None
    for c_j in range(n_cols + 1):
      if rref_rows[r_i][c_j] != 0:
        piv_c = c_j
        break
    if piv_c == n_cols:
      return None
    if piv_c is not None:
      sol[piv_c] = rref_rows[r_i][n_cols] % p
  return sol


def _monomial_exps_up_to_deg(n_vars, max_deg):
  """Generate all exponent tuples of length n_vars with sum <= max_deg."""
  if n_vars == 0:
    return [()]
  out = []

  def _rec(pos, rem, cur):
    if pos == n_vars - 1:
      for e in range(rem + 1):
        out.append(tuple(cur + [e]))
      return
    for e in range(rem + 1):
      _rec(pos + 1, rem - e, cur + [e])

  _rec(0, max_deg, [])
  return out


def build_nbc_ansatz_basis(arr, init_m, deg_p):
  """Step 2: Construct the complete canonical NBC ansatz basis for direct F_p reconstruction.

  Uses ``symbolic_support_pass1`` to capture central-flat multiplicity boosts and
  enumerates all lower-rank numerator-cancellation sub-exponents ``a' <= a`` with
  complementary monomials ``z_{C(I')}^beta`` of degree ``|beta| <= deg_p - sum(a - a')``.

  Returns:
      Sorted list of ``(supp_indices, pows_tuple, comp_indices, beta_tuple)`` basis items.
  """
  from itertools import product
  from .nbc_pfd import canonical_comp_indices, symbolic_support_pass1

  terminal_ms = symbolic_support_pass1(arr, init_m)
  comp_cache = {}
  basis_set = set()

  for m in terminal_ms:
    supp = tuple(i for i, p in enumerate(m) if p > 0)
    a_full = tuple(m[i] for i in supp)
    for a_sub in product(*(range(ai + 1) for ai in a_full)):
      delta = sum(a_full[k] - a_sub[k] for k in range(len(supp)))
      if delta > deg_p:
        continue
      rem_deg = deg_p - delta
      sub_supp = tuple(supp[k] for k in range(len(supp)) if a_sub[k] > 0)
      sub_pows = tuple(a_sub[k] for k in range(len(supp)) if a_sub[k] > 0)
      if sub_supp not in comp_cache:
        comp_cache[sub_supp] = canonical_comp_indices(arr, sub_supp)
      comp_idx = comp_cache[sub_supp]
      for beta in _monomial_exps_up_to_deg(len(comp_idx), rem_deg):
        basis_set.add((sub_supp, sub_pows, comp_idx, beta))

  return sorted(basis_set, key=lambda x: (len(x[0]), x[0], x[1], x[3]))


def _poly_add_modp(a, b, p):
  n = max(len(a), len(b))
  out = [((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % p for i in range(n)]
  while len(out) > 1 and out[-1] == 0:
    out.pop()
  return out


def _poly_mul_modp(a, b, p):
  out = [0] * (len(a) + len(b) - 1)
  for i, ai in enumerate(a):
    if ai == 0:
      continue
    for j, bj in enumerate(b):
      if bj:
        out[i + j] = (out[i + j] + ai * bj) % p
  while len(out) > 1 and out[-1] == 0:
    out.pop()
  return out


def _poly_div_linear_modp(coeffs, root, p):
  """Divide poly(t) by (t - root) mod p; returns (quotient, remainder)."""
  n = len(coeffs) - 1
  if n == 0:
    return [0], coeffs[0] % p
  q = [0] * n
  rem = coeffs[-1] % p
  for i in range(n - 1, -1, -1):
    q[i] = rem
    rem = (coeffs[i] + rem * root) % p
  while len(q) > 1 and q[-1] == 0:
    q.pop()
  return q, rem


def thiele_detect_degrees_modp(oracle_modp, arr, p=None, max_probes=80, seed=424242):
  """Step 2 auto-detector: 1D random-line Thiele rational interpolation over F_p."""
  import random

  p = p or PRIMES_61[0]
  rng = random.Random(seed)
  r = arr.r
  M = arr.M

  c_mod = []
  for c in arr.consts:
    q = sp.Rational(c)
    c_mod.append((int(q.p) * pow(int(q.q) % p, p - 2, p)) % p)

  for _ in range(50):
    x0 = [rng.randint(10, 10**6) for _ in range(r)]
    v = [rng.randint(10, 10**6) for _ in range(r)]
    slopes = [sum(arr.normals[i][j] * v[j] for j in range(r)) % p for i in range(M)]
    if any(s == 0 for s in slopes):
      continue
    roots = [
        (-(sum(arr.normals[i][j] * x0[j] for j in range(r)) + c_mod[i]) * pow(slopes[i], p - 2, p)) % p
        for i in range(M)
    ]
    if len(set(roots)) == M:
      break
  else:
    raise RuntimeError("Could not find a generic probe line for Thiele detection.")

  root_set = set(roots)
  ts, ys, a_cf = [], [], []

  def _eval_cf(t_val):
    if not a_cf:
      return 0
    num, den = a_cf[-1], 1
    for k in range(len(a_cf) - 2, -1, -1):
      if num == 0:
        return None
      num, den = (a_cf[k] * num + ((t_val - ts[k]) % p) * den) % p, num
    if den == 0:
      return None
    return (num * pow(den, p - 2, p)) % p

  t_cand = 1
  consec_ok = 0
  for _ in range(max_probes):
    while t_cand in root_set:
      t_cand += 1
    x_pt = tuple((x0[j] + t_cand * v[j]) % p for j in range(r))
    y_val = oracle_modp(x_pt, p) % p

    if len(a_cf) >= 2 and _eval_cf(t_cand) == y_val:
      consec_ok += 1
      if consec_ok >= 2:
        break
      t_cand += 1
      continue

    consec_ok = 0
    cur = y_val
    valid_step = True
    for k in range(len(a_cf)):
      diff = (cur - a_cf[k]) % p
      if diff == 0:
        valid_step = False
        break
      cur = ((t_cand - ts[k]) * pow(diff, p - 2, p)) % p
    if not valid_step:
      t_cand += 1
      continue
    ts.append(t_cand)
    ys.append(y_val)
    a_cf.append(cur)
    t_cand += 1

  num_p, den_p = [a_cf[-1]], [1]
  for k in range(len(a_cf) - 2, -1, -1):
    lin = [(-ts[k]) % p, 1]
    new_num = _poly_add_modp(_poly_mul_modp([a_cf[k]], num_p, p), _poly_mul_modp(lin, den_p, p), p)
    num_p, den_p = new_num, num_p

  init_m = []
  rem_d = list(den_p)
  for r_i in roots:
    mult = 0
    while len(rem_d) > 1:
      q_d, r_d = _poly_div_linear_modp(rem_d, r_i, p)
      if r_d == 0:
        mult += 1
        rem_d = q_d
      else:
        break
    init_m.append(mult)

  deg_n = len(num_p) - 1 if any(num_p) else 0
  deg_d = len(den_p) - 1
  deg_p = max(0, deg_n - max(0, deg_d - sum(init_m)))
  return tuple(init_m), int(deg_p), len(ts) + consec_ok


def reconstruct_nbc_blackbox(
    oracle_modp,
    denom_forms,
    vars_z,
    init_m=None,
    deg_p=None,
    frozen_coeffs=None,
    seed=1337,
):
  """Step 2: Direct canonical NBC-basis reconstruction from a black-box F_p oracle."""
  import random
  from .arrangement import HyperplaneArrangement

  arr = HyperplaneArrangement(denom_forms, vars_z)
  r = arr.r
  M = arr.M

  thiele_probes = 0
  if init_m is None or deg_p is None:
    det_m, det_deg, thiele_probes = thiele_detect_degrees_modp(
        oracle_modp, arr, p=PRIMES_61[0], seed=seed + 17
    )
    if init_m is None:
      init_m = det_m
    if deg_p is None:
      deg_p = det_deg

  basis = build_nbc_ansatz_basis(arr, init_m, deg_p)
  frozen_map = {}
  if frozen_coeffs:
    lbl_to_idx = {lbl: i for i, lbl in enumerate(arr.labels)}
    for (lbls, pows), val in frozen_coeffs.items():
      s_idx = tuple(lbl_to_idx[l] for l in lbls)
      frozen_map[(s_idx, tuple(pows), (), ())] = sp.Rational(val)

  free_basis = [b for b in basis if b not in frozen_map]
  n_free = len(free_basis)

  def _eval_basis_item(item, x_pt, h_vals, p):
    supp, pows, comp_idx, beta = item
    num_v = 1
    for c_i, b_e in zip(comp_idx, beta):
      if b_e:
        num_v = (num_v * pow(x_pt[c_i], b_e, p)) % p
    den_v = 1
    for s_i, pw in zip(supp, pows):
      den_v = (den_v * pow(h_vals[s_i], pw, p)) % p
    return (num_v * pow(den_v, p - 2, p)) % p

  def _solve_one_prime(p, rng_seed):
    rng = random.Random(rng_seed)
    c_mod = [
        (int(sp.Rational(c).p) * pow(int(sp.Rational(c).q) % p, p - 2, p)) % p
        for c in arr.consts
    ]
    fr_mod = {
        k: (int(v.p) * pow(int(v.q) % p, p - 2, p)) % p for k, v in frozen_map.items()
    }
    a_rows, b_vec = [], []
    n_needed = n_free + 2
    while len(a_rows) < n_needed:
      x_pt = tuple(rng.randint(2, p - 2) for _ in range(r))
      h_vals = [
          (sum(arr.normals[i][j] * x_pt[j] for j in range(r)) + c_mod[i]) % p
          for i in range(M)
      ]
      if any(hv == 0 for hv in h_vals):
        continue
      y_val = oracle_modp(x_pt, p) % p
      for fk, fv in fr_mod.items():
        y_val = (y_val - fv * _eval_basis_item(fk, x_pt, h_vals, p)) % p
      row = [_eval_basis_item(item, x_pt, h_vals, p) for item in free_basis]
      a_rows.append(row)
      b_vec.append(y_val)
    sol = rref_solve_modp_flint(a_rows, b_vec, p) if n_free > 0 else []
    if sol is None:
      raise RuntimeError(f"Inconsistent NBC black-box linear system mod {p}.")
    return sol, len(a_rows)

  prime_idx = 0
  p0 = PRIMES_61[prime_idx]
  prime_idx += 1
  sol0, probes_per_prime = _solve_one_prime(p0, seed)

  crt_vals = list(sol0)
  crt_mod = p0
  used_primes = [p0]

  p_ver = PRIMES_61[prime_idx]
  prime_idx += 1
  sol_ver, _ = _solve_one_prime(p_ver, seed + 999)

  rec_rats = None
  while True:
    cands = []
    all_ok = True
    for idx in range(n_free):
      rec = wang_rational_reconstruct(crt_vals[idx], crt_mod)
      if rec is None:
        all_ok = False
        break
      rn, rd = rec
      if rd % p_ver == 0 or (rn * pow(rd % p_ver, p_ver - 2, p_ver)) % p_ver != sol_ver[idx]:
        all_ok = False
        break
      cands.append(sp.Rational(rn, rd))
    if all_ok:
      rec_rats = cands
      break
    if prime_idx >= len(PRIMES_61):
      raise RuntimeError("Exhausted 61-bit primes during NBC black-box reconstruction.")
    used_primes.append(p_ver)
    crt_vals = [crt_pair(crt_vals[i], crt_mod, sol_ver[i], p_ver)[0] for i in range(n_free)]
    crt_mod *= p_ver
    p_ver = PRIMES_61[prime_idx]
    prime_idx += 1
    sol_ver, _ = _solve_one_prime(p_ver, seed + 999 * prime_idx)

  out = {}
  all_items = list(frozen_map.items()) + list(zip(free_basis, rec_rats))
  for (supp, pows, comp_idx, beta), coeff in all_items:
    if coeff == 0:
      continue
    key = (tuple(arr.labels[i] for i in supp), pows) if supp else ((), ())
    mon = sp.Integer(1)
    for c_i, b_e in zip(comp_idx, beta):
      if b_e:
        mon *= arr.vars_z[c_i] ** b_e
    out[key] = sp.expand(out.get(key, sp.Integer(0)) + coeff * mon)

  out = {k: v for k, v in out.items() if v != 0}
  stats = {
      "init_m": init_m,
      "deg_p": deg_p,
      "basis_size": len(basis),
      "frozen_count": len(frozen_map),
      "probes_per_prime": probes_per_prime,
      "thiele_probes": thiele_probes,
      "primes_used": len(used_primes) + 1,
      "nonzero_terms": len(out),
  }
  return out, stats



class SparseModPMatrix:
  """CSR/CSC sparse matrix over F_p supporting O(nnz) LLVM-compiled matvec and rmatvec."""

  def __init__(self, n_rows, n_cols, rows, p):
    self.n_rows = int(n_rows)
    self.n_cols = int(n_cols)
    self.p = int(p)
    self.rows = [{int(c): int(v) % self.p for c, v in r.items() if v % self.p != 0} for r in rows]
    self._cols = None
    self._csr = None
    self._csc = None

  @classmethod
  def from_dense(cls, dense_rows, p):
    n_rows = len(dense_rows)
    n_cols = len(dense_rows[0]) if n_rows > 0 else 0
    rows = []
    for r in dense_rows:
      rows.append({c: int(v) % p for c, v in enumerate(r) if v % p != 0})
    return cls(n_rows, n_cols, rows, p)

  @property
  def nnz(self):
    return sum(len(r) for r in self.rows)

  @property
  def cols(self):
    if self._cols is None:
      cols = [{} for _ in range(self.n_cols)]
      for r_i, r_dict in enumerate(self.rows):
        for c_j, val in r_dict.items():
          cols[c_j][r_i] = val
      self._cols = cols
    return self._cols

  def _ensure_csr(self):
    if self._csr is None:
      import numpy as np

      row_ptr = [0]
      col_idx = []
      vals = []
      for r_dict in self.rows:
        for c_j, val in r_dict.items():
          col_idx.append(c_j)
          vals.append(val)
        row_ptr.append(len(col_idx))
      self._csr = (
          np.array(row_ptr, dtype=np.int64),
          np.array(col_idx, dtype=np.int64),
          np.array(vals, dtype=np.int64),
      )
    return self._csr

  def _ensure_csc(self):
    if self._csc is None:
      import numpy as np

      col_ptr = [0]
      row_idx = []
      vals = []
      for c_dict in self.cols:
        for r_i, val in c_dict.items():
          row_idx.append(r_i)
          vals.append(val)
        col_ptr.append(len(row_idx))
      self._csc = (
          np.array(col_ptr, dtype=np.int64),
          np.array(row_idx, dtype=np.int64),
          np.array(vals, dtype=np.int64),
      )
    return self._csc

  def matvec(self, v):
    try:
      from ._accel import HAS_CPP_CORE, HAS_NUMBA, _core, csr_matvec_modp_jit
      if HAS_CPP_CORE and self.nnz >= 128:
        rp, ci, va = self._ensure_csr()
        return _core.csr_matvec_modp(self.n_rows, rp.tolist(), ci.tolist(), va.tolist(), list(v), self.p)
      elif HAS_NUMBA and self.nnz >= 128:
        import numpy as np
        rp, ci, va = self._ensure_csr()
        v_arr = np.asarray(v, dtype=np.int64)
        return csr_matvec_modp_jit(self.n_rows, rp, ci, va, v_arr, self.p).tolist()
    except Exception:
      pass
    p = self.p
    out = [0] * self.n_rows
    for r_i, r_dict in enumerate(self.rows):
      acc = 0
      for c_j, val in r_dict.items():
        acc += val * v[c_j]
      out[r_i] = acc % p
    return out

  def rmatvec(self, u):
    try:
      from ._accel import HAS_CPP_CORE, HAS_NUMBA, _core, csr_matvec_modp_jit
      if HAS_CPP_CORE and self.nnz >= 128:
        cp, ri, va = self._ensure_csc()
        return _core.csr_matvec_modp(self.n_cols, cp.tolist(), ri.tolist(), va.tolist(), list(u), self.p)
      elif HAS_NUMBA and self.nnz >= 128:
        import numpy as np
        cp, ri, va = self._ensure_csc()
        u_arr = np.asarray(u, dtype=np.int64)
        return csr_matvec_modp_jit(self.n_cols, cp, ri, va, u_arr, self.p).tolist()
    except Exception:
      pass
    p = self.p
    out = [0] * self.n_cols
    for c_j, c_dict in enumerate(self.cols):
      acc = 0
      for r_i, val in c_dict.items():
        acc += val * u[r_i]
      out[c_j] = acc % p
    return out


def berlekamp_massey_modp(seq, p):
  """Berlekamp-Massey algorithm over F_p.

  Given sequence s_0, ..., s_{N-1} mod p, returns connection polynomial
  C = [c_0, c_1, ..., c_L] with c_0 = 1 such that sum_{j=0}^L c_j s_{k-j} = 0 mod p
  for all k >= L.
  """
  try:
    from ._accel import HAS_CPP_CORE, HAS_NUMBA, _core, berlekamp_massey_modp_jit
    if HAS_CPP_CORE and len(seq) >= 32:
      return _core.berlekamp_massey_modp(list(seq), int(p))
    elif HAS_NUMBA and len(seq) >= 32:
      import numpy as np
      return berlekamp_massey_modp_jit(np.asarray(seq, dtype=np.int64), int(p)).tolist()
  except Exception:
    pass
  c = [1]
  b = [1]
  l_len = 0
  m = 1
  b_discr = 1

  for n, s_n in enumerate(seq):
    discr = s_n % p
    for i in range(1, l_len + 1):
      discr = (discr + c[i] * seq[n - i]) % p
    if discr == 0:
      m += 1
    else:
      t = list(c)
      coef = (discr * pow(b_discr, p - 2, p)) % p
      if len(c) < len(b) + m:
        c.extend([0] * (len(b) + m - len(c)))
      for i, bi in enumerate(b):
        c[i + m] = (c[i + m] - coef * bi) % p
      if 2 * l_len <= n:
        l_len = n + 1 - l_len
        b = t
        b_discr = discr
        m = 1
      else:
        m += 1

  return c[: l_len + 1] + [0] * max(0, l_len + 1 - len(c))


def wiedemann_solve_modp(sparse_mat, b_vec, p, max_trials=5, seed=42):
  """Solve square nonsingular sparse system A x = b mod p via Wiedemann's algorithm."""
  import random

  n = sparse_mat.n_cols
  if sparse_mat.n_rows != n:
    raise ValueError("wiedemann_solve_modp requires a square SparseModPMatrix.")
  if all(bi % p == 0 for bi in b_vec):
    return [0] * n

  rng = random.Random(seed)
  for _ in range(max_trials):
    d1 = [rng.randint(1, p - 1) for _ in range(n)]
    d2 = [rng.randint(1, p - 1) for _ in range(n)]
    u = [rng.randint(1, p - 1) for _ in range(n)]

    def _m_vec(v):
      dv = [(d2[j] * v[j]) % p for j in range(n)]
      av = sparse_mat.matvec(dv)
      return [(d1[i] * av[i]) % p for i in range(n)]

    b_tilde = [(d1[i] * b_vec[i]) % p for i in range(n)]
    seq = None
    try:
      from ._accel import HAS_CPP_CORE, _core
      if HAS_CPP_CORE and hasattr(_core, "wiedemann_krylov_sequence") and n >= 32:
        rp, ci, va = sparse_mat._ensure_csr()
        seq = _core.wiedemann_krylov_sequence(
            n, rp.tolist(), ci.tolist(), va.tolist(), d1, d2, u, b_tilde, 2 * n, p
        )
    except Exception:
      seq = None

    if seq is None:
      seq = []
      cur = list(b_tilde)
      for _ in range(2 * n):
        seq.append(sum(u[i] * cur[i] for i in range(n)) % p)
        cur = _m_vec(cur)

    c_poly = berlekamp_massey_modp(seq, p)
    l_deg = len(c_poly) - 1
    if l_deg == 0 or c_poly[l_deg] == 0:
      continue

    inv_c0 = pow(c_poly[l_deg], p - 2, p)
    y = [0] * n
    cur = list(b_tilde)
    for i in range(1, l_deg + 1):
      coeff = c_poly[l_deg - i]
      if coeff:
        for j in range(n):
          y[j] = (y[j] + coeff * cur[j]) % p
      if i < l_deg:
        cur = _m_vec(cur)

    neg_inv = (p - inv_c0) % p
    y = [(y[j] * neg_inv) % p for j in range(n)]
    x = [(d2[j] * y[j]) % p for j in range(n)]

    ax = sparse_mat.matvec(x)
    if all((ax[i] - b_vec[i]) % p == 0 for i in range(n)):
      return x
  return None

def wiedemann_nullspace_modp(sparse_mat, p, max_trials=5, seed=101):
  """Find a nonzero vector v in ker(A) mod p via sparse Wiedemann on M = D2 A^T D1 A."""
  import random

  m_rows = sparse_mat.n_rows
  n_cols = sparse_mat.n_cols
  rng = random.Random(seed)

  for _ in range(max_trials):
    d1 = [rng.randint(1, p - 1) for _ in range(m_rows)]
    d2 = [rng.randint(1, p - 1) for _ in range(n_cols)]
    u = [rng.randint(1, p - 1) for _ in range(n_cols)]
    v0 = [rng.randint(1, p - 1) for _ in range(n_cols)]

    def _m_vec(v):
      av = sparse_mat.matvec(v)
      dav = [(d1[i] * av[i]) % p for i in range(m_rows)]
      atdav = sparse_mat.rmatvec(dav)
      return [(d2[j] * atdav[j]) % p for j in range(n_cols)]

    seq = []
    cur = list(v0)
    for _ in range(2 * n_cols):
      seq.append(sum(u[j] * cur[j] for j in range(n_cols)) % p)
      cur = _m_vec(cur)

    c_poly = berlekamp_massey_modp(seq, p)
    l_deg = len(c_poly) - 1
    m_zero = 0
    while m_zero <= l_deg and c_poly[l_deg - m_zero] == 0:
      m_zero += 1
    if m_zero == 0 or m_zero > l_deg:
      continue

    w = [0] * n_cols
    cur = list(v0)
    for i in range(m_zero, l_deg + 1):
      coeff = c_poly[l_deg - i]
      if coeff:
        for j in range(n_cols):
          w[j] = (w[j] + coeff * cur[j]) % p
      if i < l_deg:
        cur = _m_vec(cur)

    for _ in range(m_zero):
      aw = sparse_mat.matvec(w)
      if all(x == 0 for x in aw):
        if any(x != 0 for x in w):
          return w
        break
      w_next = _m_vec(w)
      if all(x == 0 for x in w_next):
        if any(x != 0 for x in w) and all(x == 0 for x in sparse_mat.matvec(w)):
          return w
        break
      w = w_next
  return None


def _invert_small_modp(mat, p):
  """Invert a small w x w matrix mod p; returns None if singular."""
  w = len(mat)
  if HAS_FLINT_MODP:
    try:
      fm = nmod_mat(w, w, [mat[i][j] % p for i in range(w) for j in range(w)], p)
      inv = fm.inv()
      return [[int(inv[i, j]) for j in range(w)] for i in range(w)]
    except ZeroDivisionError:
      return None
  aug = [[mat[i][j] % p for j in range(w)] + [1 if i == j else 0 for i in range(w)] for i in range(w)]
  for col in range(w):
    piv = None
    for r_i in range(col, w):
      if aug[r_i][col] != 0:
        piv = r_i
        break
    if piv is None:
      return None
    aug[col], aug[piv] = aug[piv], aug[col]
    inv_p = pow(aug[col][col], p - 2, p)
    aug[col] = [(v * inv_p) % p for v in aug[col]]
    for r_i in range(w):
      if r_i != col and aug[r_i][col] != 0:
        fac = aug[r_i][col]
        aug[r_i] = [(aug[r_i][c] - fac * aug[col][c]) % p for c in range(2 * w)]
  return [row[w:] for row in aug]


def block_lanczos_solve_modp(sparse_mat, b_vec, p, block_size=4, max_trials=4, seed=77):
  """Solve A x = b mod p via Block-Lanczos on symmetrized M = A^T D A over F_p."""
  import random

  m_rows = sparse_mat.n_rows
  n_cols = sparse_mat.n_cols
  if all(bi % p == 0 for bi in b_vec):
    return [0] * n_cols

  rng = random.Random(seed)
  w = min(block_size, max(1, n_cols))

  for _ in range(max_trials):
    d_diag = [rng.randint(1, p - 1) for _ in range(m_rows)]

    def _m_vec(v):
      av = sparse_mat.matvec(v)
      dav = [(d_diag[i] * av[i]) % p for i in range(m_rows)]
      return sparse_mat.rmatvec(dav)

    db = [(d_diag[i] * b_vec[i]) % p for i in range(m_rows)]
    rhs = sparse_mat.rmatvec(db)

    v_cur = [list(rhs)] + [[rng.randint(1, p - 1) for _ in range(n_cols)] for _ in range(w - 1)]
    x_acc = [0] * n_cols
    prev_vs = []

    max_iters = (n_cols // w) + 5
    for _it in range(max_iters):
      mv_cur = [_m_vec(col) for col in v_cur]
      g_mat = [
          [sum(v_cur[a][k] * mv_cur[b][k] for k in range(n_cols)) % p for b in range(w)]
          for a in range(w)
      ]
      g_inv = _invert_small_modp(g_mat, p)
      if g_inv is None:
        break

      vr = [sum(v_cur[a][k] * rhs[k] for k in range(n_cols)) % p for a in range(w)]
      alpha = [sum(g_inv[a][b] * vr[b] for b in range(w)) % p for a in range(w)]
      for a in range(w):
        aa = alpha[a]
        if aa:
          va = v_cur[a]
          for k in range(n_cols):
            x_acc[k] = (x_acc[k] + aa * va[k]) % p

      ax = sparse_mat.matvec(x_acc)
      if all((ax[i] - b_vec[i]) % p == 0 for i in range(m_rows)):
        return x_acc

      prev_vs.append((v_cur, mv_cur, g_inv))
      if len(prev_vs) > 2:
        prev_vs.pop(0)

      w_next = [list(mv_cur[a]) for a in range(w)]
      for v_prev, mv_prev, gp_inv in prev_vs:
        vt_mw = [
            [sum(mv_prev[a][k] * w_next[b][k] for k in range(n_cols)) % p for b in range(w)]
            for a in range(w)
        ]
        c_mat = [
            [sum(gp_inv[a][r] * vt_mw[r][b] for r in range(w)) % p for b in range(w)]
            for a in range(w)
        ]
        for b in range(w):
          wb = w_next[b]
          for a in range(w):
            cab = c_mat[a][b]
            if cab:
              vp_a = v_prev[a]
              for k in range(n_cols):
                wb[k] = (wb[k] - cab * vp_a[k]) % p
      if all(val == 0 for col in w_next for val in col):
        break
      v_cur = w_next
  return None


def sparse_markowitz_solve_modp(row_dicts, b_vec, n_cols, p):
  """Solve sparse system A x = b mod p using Markowitz pivot elimination + FLINT/Wiedemann core."""
  try:
    from ._accel import HAS_CPP_CORE, _core
    if HAS_CPP_CORE and hasattr(_core, "sparse_markowitz_peel_modp") and len(row_dicts) >= 16:
      r_cols = []
      r_vals = []
      rhs_clean = []
      for rd, bi in zip(row_dicts, b_vec):
        cs = []
        vs = []
        for c, v in rd.items():
          vm = int(v) % p
          if vm != 0:
            cs.append(int(c))
            vs.append(vm)
        r_cols.append(cs)
        r_vals.append(vs)
        rhs_clean.append(int(bi) % p)
      status, sol_cpp, rem_cols_list, rem_vals_list, rem_rhs, elim_packed = _core.sparse_markowitz_peel_modp(
          n_cols, r_cols, r_vals, rhs_clean, p, 4
      )
      if status == -1:
        return None
      if status == 1:
        return list(sol_cpp)
      # Solve remaining compact core via Wiedemann or FLINT, then back-substitute
      sol = [0] * n_cols
      if rem_cols_list:
        rem_cols = sorted({c for rc in rem_cols_list for c in rc})
        col_map = {c: idx for idx, c in enumerate(rem_cols)}
        n_rc = len(rem_cols)
        core_sol = None
        if len(rem_cols_list) == n_rc and n_rc > 250:
          rem_dicts = [{col_map[c]: v for c, v in zip(rc, rv)} for rc, rv in zip(rem_cols_list, rem_vals_list)]
          smat = SparseModPMatrix(len(rem_cols_list), n_rc, rem_dicts, p)
          core_sol = wiedemann_solve_modp(smat, list(rem_rhs), p)
        if core_sol is None:
          a_dense = [[0] * n_rc for _ in range(len(rem_cols_list))]
          for r_i, (rc, rv) in enumerate(zip(rem_cols_list, rem_vals_list)):
            for c, v in zip(rc, rv):
              a_dense[r_i][col_map[c]] = v
          core_sol = rref_solve_modp_flint(a_dense, list(rem_rhs), p)
          if core_sol is None:
            return None
        for idx, c_orig in enumerate(rem_cols):
          sol[c_orig] = core_sol[idx]
      for rec in reversed(elim_packed):
        piv_c = rec[0]
        val = rec[1]
        for k in range(2, len(rec), 2):
          val = (val - rec[k + 1] * sol[rec[k]]) % p
        sol[piv_c] = val % p
      return sol
  except Exception:
    pass

  rows = [
      ({int(c): int(v) % p for c, v in rd.items() if v % p != 0}, int(bi) % p)
      for rd, bi in zip(row_dicts, b_vec)
  ]
  rows = [(rd, bi) for rd, bi in rows if rd or bi != 0]
  for rd, bi in rows:
    if not rd and bi != 0:
      return None

  col_to_rows = [set() for _ in range(n_cols)]
  for r_i, (rd, _) in enumerate(rows):
    for c_j in rd:
      col_to_rows[c_j].add(r_i)

  active_rows = set(range(len(rows)))
  eliminated = []

  changed = True
  while changed and active_rows:
    changed = False
    best_r = None
    best_c = None
    best_score = None
    for r_i in list(active_rows):
      rd, bi = rows[r_i]
      if not rd:
        if bi != 0:
          return None
        active_rows.remove(r_i)
        continue
      r_len = len(rd)
      if r_len == 1:
        best_r = r_i
        best_c = next(iter(rd))
        best_score = 0
        break
      if r_len <= 3:
        for c_j in rd:
          c_deg = len(col_to_rows[c_j])
          score = (r_len - 1) * (c_deg - 1)
          if best_score is None or score < best_score:
            best_score = score
            best_r = r_i
            best_c = c_j
    if best_r is not None and best_score <= 4:
      changed = True
      active_rows.remove(best_r)
      piv_rd, piv_b = rows[best_r]
      inv_p = pow(piv_rd[best_c], p - 2, p)
      norm_rd = {c: (v * inv_p) % p for c, v in piv_rd.items()}
      norm_b = (piv_b * inv_p) % p
      for c_j in piv_rd:
        col_to_rows[c_j].discard(best_r)
      eliminated.append((norm_rd, best_c, norm_b))

      for r_other in list(col_to_rows[best_c]):
        if r_other not in active_rows:
          continue
        o_rd, o_b = rows[r_other]
        fac = o_rd.pop(best_c, 0)
        col_to_rows[best_c].discard(r_other)
        if fac == 0:
          continue
        for c_j, pv in norm_rd.items():
          if c_j == best_c:
            continue
          nv = (o_rd.get(c_j, 0) - fac * pv) % p
          if nv == 0:
            if c_j in o_rd:
              del o_rd[c_j]
              col_to_rows[c_j].discard(r_other)
          else:
            o_rd[c_j] = nv
            col_to_rows[c_j].add(r_other)
        o_b = (o_b - fac * norm_b) % p
        rows[r_other] = (o_rd, o_b)
        if not o_rd and o_b != 0:
          return None

  sol = [0] * n_cols
  if active_rows:
    rem_rows = [rows[r_i] for r_i in sorted(active_rows) if rows[r_i][0] or rows[r_i][1] != 0]
    if rem_rows:
      rem_cols = sorted({c for rd, _ in rem_rows for c in rd})
      col_map = {c: idx for idx, c in enumerate(rem_cols)}
      n_rc = len(rem_cols)
      core_sol = None
      if len(rem_rows) == n_rc and n_rc > 250:
        smat = SparseModPMatrix(
            len(rem_rows), n_rc, [{col_map[c]: v for c, v in rd.items()} for rd, _ in rem_rows], p
        )
        core_sol = wiedemann_solve_modp(smat, [bi for _, bi in rem_rows], p)
      if core_sol is None:
        a_dense = [[0] * n_rc for _ in range(len(rem_rows))]
        b_dense = []
        for idx, (rd, bi) in enumerate(rem_rows):
          for c, v in rd.items():
            a_dense[idx][col_map[c]] = v
          b_dense.append(bi)
        core_sol = rref_solve_modp_flint(a_dense, b_dense, p)
        if core_sol is None:
          return None
      for idx, c_orig in enumerate(rem_cols):
        sol[c_orig] = core_sol[idx]

  for norm_rd, piv_c, norm_b in reversed(eliminated):
    val = norm_b
    for c_j, coeff in norm_rd.items():
      if c_j != piv_c:
        val = (val - coeff * sol[c_j]) % p
    sol[piv_c] = val % p
  return sol


def sparse_solve_crt(row_dicts_q, b_vec_q, n_cols, primes=PRIMES_61):
  """Solve sparse rational system A x = b over Q via sparse F_p + CRT/Wang lifting."""
  def _modp_inputs(p):
    r_m = []
    for rd in row_dicts_q:
      r_m.append({c: (int(qv.p) * pow(int(qv.q) % p, p - 2, p)) % p for c, qv in rd.items() if qv != 0})
    b_m = [(int(bv.p) * pow(int(bv.q) % p, p - 2, p)) % p for bv in b_vec_q]
    return r_m, b_m

  p_idx = 0
  p0 = primes[p_idx]
  p_idx += 1
  r0, b0 = _modp_inputs(p0)
  sol0 = sparse_markowitz_solve_modp(r0, b0, n_cols, p0)
  if sol0 is None:
    return None

  crt_vals = list(sol0)
  crt_mod = p0
  p_ver = primes[p_idx]
  p_idx += 1
  rv, bv = _modp_inputs(p_ver)
  sol_v = sparse_markowitz_solve_modp(rv, bv, n_cols, p_ver)
  if sol_v is None:
    return None

  while True:
    all_ok = True
    cands = []
    for idx in range(n_cols):
      rec = wang_rational_reconstruct(crt_vals[idx], crt_mod)
      if rec is None:
        all_ok = False
        break
      rn, rd = rec
      if rd % p_ver == 0 or (rn * pow(rd % p_ver, p_ver - 2, p_ver)) % p_ver != sol_v[idx]:
        all_ok = False
        break
      cands.append(sp.Rational(rn, rd))
    if all_ok:
      return cands
    if p_idx >= len(primes):
      raise RuntimeError("Exhausted 61-bit primes during sparse CRT rational reconstruction.")
    crt_vals = [crt_pair(crt_vals[i], crt_mod, sol_v[i], p_ver)[0] for i in range(n_cols)]
    crt_mod *= p_ver
    p_ver = primes[p_idx]
    p_idx += 1
    rv, bv = _modp_inputs(p_ver)
    sol_v = sparse_markowitz_solve_modp(rv, bv, n_cols, p_ver)
    if sol_v is None:
      return None



