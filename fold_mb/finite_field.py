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



