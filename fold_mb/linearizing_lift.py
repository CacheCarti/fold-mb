"""FOLD Phase 3A: FOLD-Native Linearizing Variable Lifts & Galois Orbit Projection.

Replaces dense Macaulay Nullstellensatz RREF and blind pairwise Sylvester chains
on structured QFT quadratic denominators (Kallen lambda, Gram quadratics, 1-variable
univariate/parametric quadratics) by:
  1. Lifting quadratic denominators to linear hyperplane arrangements over a
     quadratic/Landau extension K = Q(alpha) with alpha^2 = Delta.
  2. Running Phase 0's native linear NBC circuit-peeling engine (fold_mb_nbc_reduce).
  3. Folding conjugate Galois orbits (sigma: alpha -> -alpha) back into the
     invariant ring Q[x] with zero spurious denominators.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

from .nbc_pfd import fold_mb_nbc_reduce


def _reduce_alpha_powers(expr: sp.Expr, alpha_sq_map: Dict[sp.Symbol, sp.Expr]) -> sp.Expr:
  """Reduce all even powers alpha_i^2 -> Delta_i in expr."""
  cur = sp.expand(expr)
  for a_sym, delta_expr in alpha_sq_map.items():
    if a_sym not in cur.free_symbols:
      continue
    p = sp.Poly(cur, a_sym)
    acc = sp.Integer(0)
    for (deg,), coeff in p.terms():
      q_pow, r_pow = divmod(deg, 2)
      term = coeff * (delta_expr ** q_pow)
      if r_pow:
        term *= a_sym
      acc += term
    cur = sp.expand(acc)
  return cur


def quadratic_galois_nbc_pfd(
    numerator: sp.Expr,
    denoms: Sequence[sp.Expr],
    var_x: sp.Symbol,
    init_m: Optional[Sequence[int]] = None,
    verify: bool = True,
) -> Dict[str, object]:
  """Decompose P(x) / prod_i D_i(x)^{m_i} via quadratic splitting + linear NBC + Galois folding."""
  d_list = [sp.expand(d) for d in denoms]
  m_list = [1] * len(d_list) if init_m is None else [int(m) for m in init_m]
  if len(m_list) != len(d_list):
    raise ValueError("init_m must match length of denoms.")

  lin_forms: List[Tuple[str, sp.Expr]] = []
  lin_pows: List[int] = []
  num_scale = sp.Integer(1)
  alpha_sq_map: Dict[sp.Symbol, sp.Expr] = {}
  split_pairs: List[Tuple[int, sp.Expr, sp.Expr, sp.Expr, sp.Symbol, str, str]] = []

  for idx, (d_expr, m_i) in enumerate(zip(d_list, m_list)):
    if m_i <= 0:
      continue
    p = sp.Poly(d_expr, var_x)
    deg = p.degree()
    if deg <= 0:
      num_scale /= d_expr ** m_i
    elif deg == 1:
      lin_forms.append((f"L{idx}", d_expr))
      lin_pows.append(m_i)
    elif deg == 2:
      a_c = sp.expand(p.coeff_monomial(var_x**2))
      b_c = sp.expand(p.coeff_monomial(var_x))
      c_c = sp.expand(p.coeff_monomial(sp.Integer(1)))
      delta_i = sp.expand(b_c**2 - 4 * a_c * c_c)
      sq_rat = sp.sqrt(delta_i) if delta_i.is_Rational else None
      if sq_rat is not None and sq_rat.is_Rational:
        lbl_p, lbl_m = f"Q{idx}_p", f"Q{idx}_m"
        lin_forms.append((lbl_p, sp.expand(var_x + (b_c - sq_rat) / (2 * a_c))))
        lin_forms.append((lbl_m, sp.expand(var_x + (b_c + sq_rat) / (2 * a_c))))
        lin_pows.extend([m_i, m_i])
        num_scale /= a_c ** m_i
      else:
        alpha = sp.Symbol(f"_alpha_{idx}")
        alpha_sq_map[alpha] = delta_i
        lbl_p, lbl_m = f"Q{idx}_p", f"Q{idx}_m"
        lin_forms.append((lbl_p, sp.expand(var_x + (b_c - alpha) / (2 * a_c))))
        lin_forms.append((lbl_m, sp.expand(var_x + (b_c + alpha) / (2 * a_c))))
        lin_pows.extend([m_i, m_i])
        num_scale /= a_c ** m_i
        split_pairs.append((idx, a_c, b_c, c_c, alpha, lbl_p, lbl_m))
    else:
      raise ValueError(f"Denominator D_{idx} has degree {deg} > 2 in {var_x}.")

  if not lin_forms:
    return {
        "terms": {(): sp.cancel(numerator * num_scale)},
        "denoms": d_list,
        "alpha_map": alpha_sq_map,
        "n_linear_forms": 0,
    }

  # If any linear form constant has a symbolic denominator (e.g. (m2 - alpha)/(2*m1)),
  # rescale u = S_x * var_x so every linear form has normal=1 and pure-polynomial constants -> FLINT C-speed!
  sym_dens = [sp.denom(sp.together(expr)) for _, expr in lin_forms if not sp.denom(sp.together(expr)).is_number]
  if sym_dens:
    s_x = sp.Integer(1)
    for sd in sym_dens:
      s_x = sp.lcm(s_x, sd)
    u_var = sp.Symbol("_u_scaled_lift")
    d_p = sp.Poly(sp.expand(numerator), var_x).degree()
    p_u = sp.expand((s_x ** d_p) * sp.expand(numerator).subs(var_x, u_var / s_x))
    lin_u = [(lbl, sp.expand(s_x * expr.subs(var_x, u_var / s_x))) for lbl, expr in lin_forms]
    nbc_u, _, _, _ = fold_mb_nbc_reduce(p_u, lin_u, (u_var,), init_m=tuple(lin_pows), backend="flint")
    tot_m = sum(lin_pows)
    nbc_ext = {}
    for key, val in nbc_u.items():
      if key in ((), ((), ())):
        # Convert polynomial in u_var back to var_x and multiply by s_x^(tot_m - d_p)
        val_x = sp.expand(val.subs(u_var, s_x * var_x))
        nbc_ext[key] = sp.cancel(val_x * (s_x ** (tot_m - d_p)))
      else:
        _, pows = key
        k_pow = sum(int(pw) for pw in pows)
        val_x = sp.expand(val.subs(u_var, s_x * var_x))
        nbc_ext[key] = sp.cancel(val_x * (s_x ** (tot_m - d_p - k_pow)))
  else:
    nbc_ext, _, _, _ = fold_mb_nbc_reduce(
        sp.expand(numerator), lin_forms, (var_x,), init_m=tuple(lin_pows), backend="flint"
    )

  reduced_ext: Dict[Tuple[Tuple[str, ...], Tuple[int, ...]], sp.Expr] = {}
  for key, val in nbc_ext.items():
    num_v, den_v = sp.fraction(sp.together(val))
    num_r = _reduce_alpha_powers(num_v, alpha_sq_map)
    den_r = _reduce_alpha_powers(den_v, alpha_sq_map)
    for a_sym, d_expr in alpha_sq_map.items():
      if a_sym in den_r.free_symbols:
        p_den = sp.Poly(den_r, a_sym)
        if p_den.degree() == 1:
          c1 = p_den.coeff_monomial(a_sym)
          c0 = p_den.coeff_monomial(sp.Integer(1))
          conj = c0 - c1 * a_sym
          num_r = _reduce_alpha_powers(num_r * conj, alpha_sq_map)
          den_r = _reduce_alpha_powers(sp.expand(c0**2 - (c1**2) * d_expr), alpha_sq_map)
    reduced_ext[key] = sp.cancel(num_r / den_r)

  form_map = dict(lin_forms)
  orig_terms: Dict[Tuple[Tuple[int, int], ...], sp.Expr] = {}
  lbl_to_orig: Dict[str, Tuple[int, str]] = {}
  for idx in range(len(d_list)):
    lbl_to_orig[f"L{idx}"] = (idx, "lin")
  for idx, a_c, b_c, c_c, alpha, lp, lm in split_pairs:
    lbl_to_orig[lp] = (idx, "plus")
    lbl_to_orig[lm] = (idx, "minus")
  for idx in range(len(d_list)):
    if f"Q{idx}_p" in form_map and f"Q{idx}_p" not in lbl_to_orig:
      lbl_to_orig[f"Q{idx}_p"] = (idx, "rat_plus")
      lbl_to_orig[f"Q{idx}_m"] = (idx, "rat_minus")

  by_orig: Dict[int, List[Tuple[str, int, sp.Expr]]] = {}
  poly_part = sp.Integer(0)

  for key, coeff in reduced_ext.items():
    if coeff == 0:
      continue
    if key in ((), ((), ())):
      poly_part = sp.expand(poly_part + coeff)
      continue
    lbls, pows = key
    if len(lbls) != 1:
      raise RuntimeError(f"Expected 1-variable NBC key length 1, got {key}")
    lbl, pw = lbls[0], int(pows[0])
    orig_i, kind = lbl_to_orig[lbl]
    if kind == "lin":
      ok = ((orig_i, pw),)
      orig_terms[ok] = sp.cancel(orig_terms.get(ok, sp.Integer(0)) + coeff)
    else:
      by_orig.setdefault(orig_i, []).append((kind, pw, coeff))

  if poly_part != 0:
    orig_terms[()] = poly_part

  pair_lookup = {idx: (a_c, b_c, c_c, alpha, lp, lm) for idx, a_c, b_c, c_c, alpha, lp, lm in split_pairs}
  for orig_i, entries in by_orig.items():
    if orig_i not in pair_lookup:
      max_pw = max(pw for _, pw, _ in entries)
      total_expr = sp.Integer(0)
      for kind, pw, coeff in entries:
        lbl = f"Q{orig_i}_{'p' if kind == 'rat_plus' else 'm'}"
        total_expr += coeff / (form_map[lbl] ** pw)
      num_comb = sp.cancel(total_expr * (d_list[orig_i] ** max_pw))
      orig_terms[((orig_i, max_pw),)] = sp.expand(num_comb)
      continue

    a_c, b_c, c_c, alpha, lp, lm = pair_lookup[orig_i]
    by_pw: Dict[int, Dict[str, sp.Expr]] = {}
    for kind, pw, coeff in entries:
      by_pw.setdefault(pw, {})[kind] = sp.expand(by_pw.get(pw, {}).get(kind, sp.Integer(0)) + coeff)

    for pw, kmap in by_pw.items():
      c_p = kmap.get("plus", sp.Integer(0))
      c_m = kmap.get("minus", sp.Integer(0))
      # c_p / (x + (b-alpha)/(2a))^pw + c_m / (x + (b+alpha)/(2a))^pw
      # = [c_p*(x + (b+alpha)/(2a))^pw + c_m*(x + (b-alpha)/(2a))^pw] / (D_orig / a)^pw
      fac_p = var_x + (b_c + alpha) / (2 * a_c)
      fac_m = var_x + (b_c - alpha) / (2 * a_c)
      raw_folded = sp.together(c_p * (fac_p ** pw) + c_m * (fac_m ** pw))
      nf, df = sp.fraction(raw_folded)
      nf = _reduce_alpha_powers(nf, alpha_sq_map)
      df = _reduce_alpha_powers(df, alpha_sq_map)
      if alpha in nf.free_symbols or alpha in df.free_symbols:
        raise RuntimeError(f"Galois projection failed to cancel {alpha} in D_{orig_i}.")
      coeff_folded = sp.cancel((nf / df) * (a_c ** pw))
      if coeff_folded != 0:
        ok = ((orig_i, pw),)
        orig_terms[ok] = sp.cancel(orig_terms.get(ok, sp.Integer(0)) + coeff_folded)

  orig_terms = {k: sp.cancel(v * num_scale) for k, v in orig_terms.items() if v != 0}

  if verify:
    recon = sp.Integer(0)
    for key, val in orig_terms.items():
      if not key:
        recon += val
      else:
        den_p = sp.Mul(*(d_list[i] ** pw for i, pw in key))
        recon += val / den_p
    orig_full = numerator / sp.Mul(*(d ** m for d, m in zip(d_list, m_list) if m > 0))
    if sp.cancel(recon - orig_full) != 0:
      raise RuntimeError("Phase 3A Galois-NBC PFD round-trip verification failed.")

  return {
      "terms": orig_terms,
      "denoms": d_list,
      "alpha_map": alpha_sq_map,
      "n_linear_forms": len(lin_forms),
  }


def tonelli_shanks_modp(n: int, p: int) -> int:
  """Compute square root r mod p such that r^2 == n (mod p), for odd prime p."""
  n %= p
  if n == 0:
    return 0
  if pow(n, (p - 1) // 2, p) != 1:
    raise ValueError(f"{n} is not a quadratic residue mod {p}")
  if p % 4 == 3:
    return pow(n, (p + 1) // 4, p)
  q = p - 1
  s = 0
  while q % 2 == 0:
    q //= 2
    s += 1
  z = 2
  while pow(z, (p - 1) // 2, p) != p - 1:
    z += 1
  m = s
  c = pow(z, q, p)
  t = pow(n, q, p)
  r = pow(n, (q + 1) // 2, p)
  while t != 1:
    i = 1
    tmp = (t * t) % p
    while tmp != 1:
      tmp = (tmp * tmp) % p
      i += 1
    b = pow(c, 1 << (m - i - 1), p)
    m = i
    c = (b * b) % p
    t = (t * c) % p
    r = (r * b) % p
  return r


def _poly_add_modp(a: List[int], b: List[int], p: int) -> List[int]:
  n = max(len(a), len(b))
  out = [((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % p for i in range(n)]
  while len(out) > 1 and out[-1] == 0:
    out.pop()
  return out


def _poly_mul_modp(a: List[int], b: List[int], p: int) -> List[int]:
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


def _poly_divmod_modp(a: List[int], b: List[int], p: int) -> Tuple[List[int], List[int]]:
  """Exact Euclidean divmod a(x) = q(x)*b(x) + r(x) in F_p[x]."""
  a = list(a)
  while len(a) > 1 and a[-1] == 0:
    a.pop()
  b = list(b)
  while len(b) > 1 and b[-1] == 0:
    b.pop()
  deg_b = len(b) - 1
  if len(a) - 1 < deg_b:
    return [0], a
  inv_lc = pow(b[-1], p - 2, p)
  q = [0] * (len(a) - deg_b)
  rem = list(a)
  for idx in range(len(a) - 1, deg_b - 1, -1):
    c = rem[idx]
    if c:
      fac = (c * inv_lc) % p
      q[idx - deg_b] = fac
      for j in range(deg_b + 1):
        rem[idx - deg_b + j] = (rem[idx - deg_b + j] - fac * b[j]) % p
  while len(q) > 1 and q[-1] == 0:
    q.pop()
  while len(rem) > 1 and rem[-1] == 0:
    rem.pop()
  return q, rem

def _peel_1d_linear_modp(
    num_mod: List[int],
    lin_cs: List[int],
    lin_ms: List[int],
    p: int,
) -> Tuple[List[int], Dict[Tuple[int, int], int]]:
  """1D linear NBC circuit peeling over F_p + (x + c_j)-adic division."""
  K = len(lin_cs)
  sum_m = sum(lin_ms)
  bpe = 4 if (sum_m < 16 and K <= 13) else (5 if (sum_m < 32 and K <= 11) else 0)
  if bpe > 0 and K >= 1:
    try:
      from ._accel import HAS_CPP_CORE, HAS_NUMBA, _core, peel_1d_linear_modp_jit
      if HAS_CPP_CORE:
        pa, lg = _core.peel_1d_linear_modp(num_mod, lin_cs, lin_ms, bpe, int(p))
        while len(pa) > 1 and pa[-1] == 0:
          pa.pop()
        stride = max(lin_ms) + 1
        lin_gammas = {
            (j, s_pw): int(lg[j * stride + s_pw])
            for j in range(K)
            for s_pw in range(1, lin_ms[j] + 1)
            if lg[j * stride + s_pw] != 0
        }
        return pa, lin_gammas
      elif HAS_NUMBA:
        import numpy as np
        pa, lg = peel_1d_linear_modp_jit(
            np.asarray(num_mod, dtype=np.int64),
            np.asarray(lin_cs, dtype=np.int64),
            np.asarray(lin_ms, dtype=np.int64),
            bpe,
            int(p),
        )
        poly_acc = pa.tolist()
        while len(poly_acc) > 1 and poly_acc[-1] == 0:
          poly_acc.pop()
        lin_gammas = {
            (j, s_pw): int(lg[j, s_pw])
            for j in range(K)
            for s_pw in range(1, lin_ms[j] + 1)
            if lg[j, s_pw] != 0
        }
        return poly_acc, lin_gammas
    except Exception:
      pass
  active = {tuple(lin_ms): 1}
  leaves: Dict[Tuple[int, int], int] = {}

  while active:
    m_tup, coeff = active.popitem()
    coeff %= p
    if coeff == 0:
      continue
    nz = [j for j, pw in enumerate(m_tup) if pw > 0]
    if not nz:
      leaves[(-1, 0)] = (leaves.get((-1, 0), 0) + coeff) % p
      continue
    if len(nz) == 1:
      j = nz[0]
      leaves[(j, m_tup[j])] = (leaves.get((j, m_tup[j]), 0) + coeff) % p
      continue
    j1, j2 = nz[0], nz[1]
    inv_diff = pow((lin_cs[j2] - lin_cs[j1]) % p, p - 2, p)
    m1_list = list(m_tup)
    m1_list[j2] -= 1
    m2_list = list(m_tup)
    m2_list[j1] -= 1
    c_pos = (coeff * inv_diff) % p
    c_neg = (p - c_pos) % p
    k1, k2 = tuple(m1_list), tuple(m2_list)
    active[k1] = (active.get(k1, 0) + c_pos) % p
    active[k2] = (active.get(k2, 0) + c_neg) % p

  poly_acc = [0]
  if (-1, 0) in leaves and leaves[(-1, 0)] != 0:
    sc = leaves[(-1, 0)]
    poly_acc = _poly_add_modp(poly_acc, [(c * sc) % p for c in num_mod], p)

  lin_gammas: Dict[Tuple[int, int], int] = {}
  for (j, k_pow), coeff in leaves.items():
    if j < 0 or coeff == 0:
      continue
    cur = [(c * coeff) % p for c in num_mod]
    lin_fac = [lin_cs[j], 1]
    for s_pw in range(k_pow, 0, -1):
      q_poly, rem = _poly_divmod_modp(cur, lin_fac, p)
      if rem[0]:
        lin_gammas[(j, s_pw)] = (lin_gammas.get((j, s_pw), 0) + rem[0]) % p
      cur = q_poly
      if cur == [0]:
        break
    if cur != [0]:
      poly_acc = _poly_add_modp(poly_acc, cur, p)

  return poly_acc, lin_gammas


def _solve_1d_splitprime_modp(
    num_coeffs_q: List[sp.Rational],
    lin_specs: List[Tuple[int, sp.Rational, sp.Rational, int]],
    quad_specs: List[Tuple[int, sp.Rational, sp.Rational, sp.Rational, sp.Rational, int]],
    p: int,
) -> Optional[Tuple[List[int], Dict[Tuple[int, int], Tuple[int, int]]]]:
  """Execute 1D linear NBC + Galois orbit folding strictly mod a split prime p."""
  def _q_mod(q: sp.Rational) -> Optional[int]:
    d_m = int(q.q) % p
    if d_m == 0:
      return None
    return (int(q.p) * pow(d_m, p - 2, p)) % p

  num_mod = []
  for q in num_coeffs_q:
    vm = _q_mod(q)
    if vm is None:
      return None
    num_mod.append(vm)

  lin_cs: List[int] = []
  lin_ms: List[int] = []
  lin_meta: List[Tuple[str, int, int]] = []
  quad_monic_mod: Dict[int, Tuple[List[int], int, int, int]] = {}

  lead_scale = 1
  for orig_i, a_q, b_q, m_i in lin_specs:
    am, bm = _q_mod(a_q), _q_mod(b_q)
    if am is None or am == 0 or bm is None:
      return None
    inv_a = pow(am, p - 2, p)
    c_mod = (bm * inv_a) % p
    lead_scale = (lead_scale * pow(inv_a, m_i, p)) % p
    lin_cs.append(c_mod)
    lin_ms.append(m_i)
    lin_meta.append(("lin", orig_i, m_i))

  inv2 = pow(2, p - 2, p)
  for orig_i, a_q, b_q, c_q, delta_q, m_i in quad_specs:
    am, bm, cm, dm = _q_mod(a_q), _q_mod(b_q), _q_mod(c_q), _q_mod(delta_q)
    if am is None or am == 0 or bm is None or cm is None or dm is None or dm == 0:
      return None
    if pow(dm, (p - 1) // 2, p) != 1:
      return None
    r_mod = tonelli_shanks_modp(dm, p)
    inv_a = pow(am, p - 2, p)
    b_over_a = (bm * inv_a) % p
    c_over_a = (cm * inv_a) % p
    r_over_a = (r_mod * inv_a) % p
    cp_mod = ((b_over_a - r_over_a) * inv2) % p
    cm_mod = ((b_over_a + r_over_a) * inv2) % p
    lead_scale = (lead_scale * pow(inv_a, m_i, p)) % p
    lin_cs.extend([cp_mod, cm_mod])
    lin_ms.extend([m_i, m_i])
    lin_meta.append(("quad_p", orig_i, m_i))
    lin_meta.append(("quad_m", orig_i, m_i))
    quad_monic_mod[orig_i] = ([c_over_a, b_over_a, 1], cp_mod, cm_mod, am)

  if len(set(lin_cs)) != len(lin_cs):
    return None

  num_mod = [(c * lead_scale) % p for c in num_mod]
  poly_acc, lin_gammas = _peel_1d_linear_modp(num_mod, lin_cs, lin_ms, p)

  out_fracs: Dict[Tuple[int, int], Tuple[int, int]] = {}
  for j, (kind, orig_i, _) in enumerate(lin_meta):
    if kind == "lin":
      a_lead = next(aq for oi, aq, _, _ in lin_specs if oi == orig_i)
      am = _q_mod(a_lead)
      for s_pw in range(1, lin_ms[j] + 1):
        gv = lin_gammas.get((j, s_pw), 0)
        if gv:
          out_fracs[(orig_i, s_pw)] = (0, (gv * pow(am, s_pw, p)) % p)

  quad_j_map: Dict[int, Tuple[int, int]] = {}
  for j, (kind, orig_i, _) in enumerate(lin_meta):
    if kind == "quad_p":
      quad_j_map[orig_i] = (j, quad_j_map.get(orig_i, (-1, -1))[1])
    elif kind == "quad_m":
      quad_j_map[orig_i] = (quad_j_map.get(orig_i, (-1, -1))[0], j)

  for orig_i, (jp, jm) in quad_j_map.items():
    d_tilde, cp_m, cm_m, am = quad_monic_mod[orig_i]
    m_i = lin_ms[jp]
    pow_p = [[1]]
    pow_m = [[1]]
    for _ in range(m_i):
      pow_p.append(_poly_mul_modp(pow_p[-1], [cp_m, 1], p))
      pow_m.append(_poly_mul_modp(pow_m[-1], [cm_m, 1], p))

    for k_pw in range(1, m_i + 1):
      gp = lin_gammas.get((jp, k_pw), 0)
      gm = lin_gammas.get((jm, k_pw), 0)
      if gp == 0 and gm == 0:
        continue
      cur = _poly_add_modp([(c * gp) % p for c in pow_m[k_pw]], [(c * gm) % p for c in pow_p[k_pw]], p)
      for s_pw in range(k_pw, 0, -1):
        q_poly, rem = _poly_divmod_modp(cur, d_tilde, p)
        b_c = rem[0] if len(rem) >= 1 else 0
        a_c = rem[1] if len(rem) >= 2 else 0
        if a_c or b_c:
          scale_a = pow(am, s_pw, p)
          prev_a, prev_b = out_fracs.get((orig_i, s_pw), (0, 0))
          out_fracs[(orig_i, s_pw)] = ((prev_a + a_c * scale_a) % p, (prev_b + b_c * scale_a) % p)
        cur = q_poly
        if cur == [0]:
          break
      if cur != [0]:
        poly_acc = _poly_add_modp(poly_acc, cur, p)

  return poly_acc, out_fracs

def _split_prime_generator(deltas_q, min_primes_pool=None):
  """Yield 61-bit primes p that split every quadratic discriminant in deltas_q."""
  from .finite_field import PRIMES_61

  seen = set()
  for p in (min_primes_pool or PRIMES_61):
    seen.add(p)
    yield p
  cand = min(PRIMES_61) - 1
  while cand > (1 << 58):
    p = int(sp.prevprime(cand))
    if p not in seen:
      seen.add(p)
      yield p
    cand = p - 1


def _flint_fmpq_poly_pfd(numerator, denoms, init_m, var_x):
  """Fast O(k log k) univariate rational PFD via FLINT fmpq_poly binary-tree xgcd."""
  from flint import fmpq, fmpq_poly

  def _to_flint(expr):
    p = sp.Poly(sp.expand(expr), var_x)
    deg = max(0, p.degree(var_x))
    coeffs = [fmpq(0)] * (deg + 1)
    for (d,), c in p.terms():
      cq = sp.Rational(c)
      coeffs[d] = fmpq(int(cq.p), int(cq.q))
    return fmpq_poly(coeffs)

  def _from_flint(fp):
    clist = fp.coeffs()
    return sum(sp.Rational(int(c.p), int(c.q)) * (var_x**d) for d, c in enumerate(clist) if not c.is_zero())

  n_factors = len(denoms)
  num_f = _to_flint(numerator)
  d_f = [_to_flint(d) for d in denoms]
  factors_f = [d_f[i] ** init_m[i] for i in range(n_factors)]

  def _xgcd_tree(cur_num, factor_list):
    if len(factor_list) == 1:
      return [cur_num]
    mid = len(factor_list) // 2
    f1 = factor_list[0]
    for f in factor_list[1:mid]:
      f1 *= f
    f2 = factor_list[mid]
    for f in factor_list[mid + 1 :]:
      f2 *= f
    g, s_p, t_p = f1.xgcd(f2)
    inv_g = 1 / g[0]
    s_p = s_p * inv_g
    t_p = t_p * inv_g
    p1 = _xgcd_tree(cur_num * t_p, factor_list[:mid])
    p2 = _xgcd_tree(cur_num * s_p, factor_list[mid:])
    return p1 + p2

  res_pieces = _xgcd_tree(num_f, factors_f)
  poly_acc = fmpq_poly([0])
  terms_out = {}
  for i in range(n_factors):
    cur = res_pieces[i]
    d_i = d_f[i]
    m_i = init_m[i]
    for s_pw in range(m_i, 0, -1):
      q, r = divmod(cur, d_i)
      if not r.is_zero():
        terms_out[((i, s_pw),)] = _from_flint(r)
      cur = q
    poly_acc += cur

  poly_sp = _from_flint(poly_acc)
  if poly_sp != 0:
    terms_out[()] = poly_sp
  return terms_out, num_f, d_f, factors_f, poly_acc


def quadratic_splitprime_galois_pfd(
    numerator: sp.Expr,
    denoms: Sequence[sp.Expr],
    var_x: sp.Symbol,
    init_m: Optional[Sequence[int]] = None,
    verify: bool = True,
) -> Dict[str, object]:
  """Fast 61-bit split-prime Tonelli-Shanks + 1D NBC + Galois orbit folding over Q.

  Strictly scoped to univariate rational functions in Q(var_x) where every quadratic
  discriminant Delta_i in Q is a constant rational number. Falls back cleanly to
  symbolic `quadratic_galois_nbc_pfd` if symbolic parameters appear.
  """
  from .finite_field import crt_pair, wang_rational_reconstruct

  d_list = [sp.expand(d) for d in denoms]
  m_list = [1] * len(d_list) if init_m is None else [int(m) for m in init_m]
  if len(m_list) != len(d_list):
    raise ValueError("init_m must match length of denoms.")

  p_num = sp.Poly(sp.expand(numerator), var_x)
  if any(not c.is_Rational for c in p_num.all_coeffs()):
    return quadratic_galois_nbc_pfd(numerator, d_list, var_x, init_m=m_list, verify=verify)

  lin_specs: List[Tuple[int, sp.Rational, sp.Rational, int]] = []
  quad_specs: List[Tuple[int, sp.Rational, sp.Rational, sp.Rational, sp.Rational, int]] = []
  const_scale = sp.Rational(1)

  for idx, (d_expr, m_i) in enumerate(zip(d_list, m_list)):
    if m_i <= 0:
      continue
    p_d = sp.Poly(d_expr, var_x)
    if any(not c.is_Rational for c in p_d.all_coeffs()):
      return quadratic_galois_nbc_pfd(numerator, d_list, var_x, init_m=m_list, verify=verify)
    deg = p_d.degree()
    if deg == 0:
      const_scale /= sp.Rational(p_d.all_coeffs()[0]) ** m_i
    elif deg == 1:
      a_q = sp.Rational(p_d.coeff_monomial(var_x))
      b_q = sp.Rational(p_d.coeff_monomial(sp.Integer(1)))
      lin_specs.append((idx, a_q, b_q, m_i))
    elif deg == 2:
      a_q = sp.Rational(p_d.coeff_monomial(var_x**2))
      b_q = sp.Rational(p_d.coeff_monomial(var_x))
      c_q = sp.Rational(p_d.coeff_monomial(sp.Integer(1)))
      delta_q = b_q**2 - 4 * a_q * c_q
      if delta_q == 0:
        lin_specs.append((idx, a_q, b_q / 2, 2 * m_i))
      else:
        quad_specs.append((idx, a_q, b_q, c_q, delta_q, m_i))
    else:
      raise ValueError(f"Denominator D_{idx} has degree {deg} > 2 in {var_x}.")

  num_coeffs_desc = [sp.Rational(c) * const_scale for c in p_num.all_coeffs()]
  num_coeffs_q = list(reversed(num_coeffs_desc))

  if len(quad_specs) > 2:
    try:
      terms_fl, num_f, d_f, factors_f, poly_acc = _flint_fmpq_poly_pfd(numerator, d_list, m_list, var_x)
      if verify:
        from flint import fmpq, fmpq_poly
        tot_den = fmpq_poly([1])
        for f in factors_f:
          tot_den *= f
        recon_num = fmpq_poly([0])
        if not poly_acc.is_zero():
          recon_num += poly_acc * tot_den
        for k, val in terms_fl.items():
          if not k:
            continue
          i, pw = k[0]
          p_v = sp.Poly(sp.expand(val), var_x)
          deg_v = max(0, p_v.degree(var_x))
          coeffs_v = [fmpq(0)] * (deg_v + 1)
          for (d_pw,), cv in p_v.terms():
            cq = sp.Rational(cv)
            coeffs_v[d_pw] = fmpq(int(cq.p), int(cq.q))
          val_f = fmpq_poly(coeffs_v)
          den_other = tot_den // (d_f[i] ** pw)
          recon_num += val_f * den_other
        if recon_num != num_f:
          raise RuntimeError("FLINT fmpq_poly PFD verification failed.")
      return {
          "terms": terms_fl,
          "denoms": d_list,
          "primes_used": 0,
          "backend": "flint_fmpq_poly_pfd",
      }
    except Exception:
      pass

  p_gen = _split_prime_generator([q[4] for q in quad_specs])

  def _next_valid():
    for p in p_gen:
      res = _solve_1d_splitprime_modp(num_coeffs_q, lin_specs, quad_specs, p)
      if res is not None:
        return p, res
    raise RuntimeError("Exhausted 61-bit split primes in Phase 3A.")

  p0, (poly0, fracs0) = _next_valid()
  p_ver, (poly_v, fracs_v) = _next_valid()
  crt_mod = p0
  crt_poly = list(poly0)
  crt_fracs = {k: list(v) for k, v in fracs0.items()}
  primes_used = 2

  while True:
    all_ok = True
    max_plen = max(len(crt_poly), len(poly_v))
    rec_poly = []
    for i in range(max_plen):
      av = crt_poly[i] if i < len(crt_poly) else 0
      vv = poly_v[i] if i < len(poly_v) else 0
      rec = wang_rational_reconstruct(av, crt_mod)
      if rec is None or rec[1] % p_ver == 0 or (rec[0] * pow(rec[1] % p_ver, p_ver - 2, p_ver)) % p_ver != vv:
        all_ok = False
        break
      rec_poly.append(sp.Rational(rec[0], rec[1]))

    rec_fracs = {}
    if all_ok:
      all_keys = set(crt_fracs.keys()) | set(fracs_v.keys())
      for k in all_keys:
        ca, cb = crt_fracs.get(k, [0, 0])
        va, vb = fracs_v.get(k, (0, 0))
        ra = wang_rational_reconstruct(ca, crt_mod)
        rb = wang_rational_reconstruct(cb, crt_mod)
        if ra is None or rb is None or ra[1] % p_ver == 0 or rb[1] % p_ver == 0:
          all_ok = False
          break
        if (ra[0] * pow(ra[1] % p_ver, p_ver - 2, p_ver)) % p_ver != va or (
            rb[0] * pow(rb[1] % p_ver, p_ver - 2, p_ver)
        ) % p_ver != vb:
          all_ok = False
          break
        if ra[0] != 0 or rb[0] != 0:
          rec_fracs[k] = (sp.Rational(ra[0], ra[1]), sp.Rational(rb[0], rb[1]))

    if all_ok:
      out_terms: Dict[Tuple[Tuple[int, int], ...], sp.Expr] = {}
      poly_expr = sum(c * (var_x**i) for i, c in enumerate(rec_poly) if c != 0)
      if poly_expr != 0:
        out_terms[()] = poly_expr
      for (orig_i, s_pw), (ca, cb) in rec_fracs.items():
        out_terms[((orig_i, s_pw),)] = ca * var_x + cb

      if verify:
        try:
          import flint
          def _sp_to_fq(ex):
            p_ex = sp.Poly(sp.expand(ex), var_x)
            deg = max(0, p_ex.degree(var_x))
            coeffs = [flint.fmpq(0)] * (deg + 1)
            for (pw,), cv in p_ex.terms():
              cq = sp.Rational(cv)
              coeffs[pw] = flint.fmpq(int(cq.p), int(cq.q))
            return flint.fmpq_poly(coeffs)

          d_fqs = [_sp_to_fq(d) for d in d_list]
          den_full = flint.fmpq_poly([1])
          for i, m_i in enumerate(m_list):
            if m_i > 0:
              den_full *= d_fqs[i] ** m_i
          recon_num = flint.fmpq_poly([0])
          for key, val in out_terms.items():
            v_fq = _sp_to_fq(val)
            if not key:
              recon_num += v_fq * den_full
            else:
              sub_den = flint.fmpq_poly([1])
              for idx_d, pw in key:
                sub_den *= d_fqs[idx_d] ** pw
              quo_d, rem_d = divmod(den_full, sub_den)
              if rem_d != flint.fmpq_poly([0]):
                raise RuntimeError("Invalid denominator divisor during verification.")
              recon_num += v_fq * quo_d
          if recon_num != _sp_to_fq(numerator):
            raise RuntimeError("Phase 3A split-prime Galois PFD verification failed.")
        except ImportError:
          recon = sp.Integer(0)
          for key, val in out_terms.items():
            if not key:
              recon += val
            else:
              recon += val / sp.Mul(*(d_list[i] ** pw for i, pw in key))
          orig_full = numerator / sp.Mul(*(d ** m for d, m in zip(d_list, m_list) if m > 0))
          if sp.cancel(recon - orig_full) != 0:
            raise RuntimeError("Phase 3A split-prime Galois PFD verification failed.")

      return {
          "terms": out_terms,
          "denoms": d_list,
          "primes_used": primes_used,
          "backend": "splitprime_galois_fp",
      }

    for i in range(max(len(crt_poly), len(poly_v))):
      if i >= len(crt_poly):
        crt_poly.append(0)
      vv = poly_v[i] if i < len(poly_v) else 0
      crt_poly[i], _ = crt_pair(crt_poly[i], crt_mod, vv, p_ver)
    for k in set(crt_fracs.keys()) | set(fracs_v.keys()):
      ca, cb = crt_fracs.get(k, [0, 0])
      va, vb = fracs_v.get(k, (0, 0))
      crt_fracs[k] = [crt_pair(ca, crt_mod, va, p_ver)[0], crt_pair(cb, crt_mod, vb, p_ver)[0]]
    crt_mod *= p_ver
    p_ver, (poly_v, fracs_v) = _next_valid()
    primes_used += 1

def kallen_landau_lift_pfd(
    numerator: sp.Expr,
    denoms: Sequence[sp.Expr],
    s_var: sp.Symbol,
    m1_sym: sp.Expr,
    m2_sym: sp.Expr,
    init_m: Optional[Sequence[int]] = None,
    verify: bool = True,
) -> Dict[str, object]:
  """Rationalize symbolic Kallen lambda(s, m1^2, m2^2) via Landau lift s = m1^2 + m2^2 + m1*m2*(w + 1/w).

  Under the Landau variable w, lambda(s, m1^2, m2^2) = m1^2*m2^2*(w - 1)^2*(w + 1)^2 / w^2,
  converting the non-constant discriminant into linear/quadratic forms in w.
  """
  w = sp.Symbol("_w_landau")
  s_landau = m1_sym**2 + m2_sym**2 + m1_sym * m2_sym * (w + 1 / w)
  m_list = [1] * len(denoms) if init_m is None else [int(m) for m in init_m]

  expr_s = numerator / sp.Mul(*(d**m for d, m in zip(denoms, m_list) if m > 0))
  expr_w = sp.cancel(expr_s.subs(s_var, s_landau))
  num_w, den_w = sp.fraction(expr_w)
  fac_const, fac_list = sp.factor_list(den_w, w)
  w_denoms = []
  w_pows = []
  for base, exp in fac_list:
    if w in base.free_symbols:
      w_denoms.append(sp.expand(base))
      w_pows.append(int(exp))
    else:
      fac_const *= base**exp

  res_w = quadratic_splitprime_galois_pfd(
      sp.expand(num_w), w_denoms, w, init_m=w_pows, verify=False
  )
  scaled_w_terms = {k: sp.cancel(v / fac_const) for k, v in res_w["terms"].items() if v != 0}
  if verify:
    recon_w = sum(
        val if not k else val / sp.Mul(*(res_w["denoms"][i] ** pw for i, pw in k))
        for k, val in scaled_w_terms.items()
    )
    if sp.cancel(recon_w - expr_w) != 0:
      raise RuntimeError("Phase 3A Landau-Kallen lift round-trip verification failed.")
  return {
      "landau_var": w,
      "s_substitution": s_landau,
      "w_terms": scaled_w_terms,
      "w_denoms": res_w["denoms"],
      "backend": res_w.get("backend", "galois_nbc"),
  }



def pentagon_momentum_twistor_map(
    s_vars: Sequence[sp.Symbol],
    x_vars: Optional[Sequence[sp.Symbol]] = None,
) -> Tuple[Dict[sp.Symbol, sp.Expr], Tuple[sp.Symbol, ...], sp.Expr]:
  """5-point massless momentum-twistor lift (Hodges / Badger et al. 2018).

  Maps (s12, s23, s34, s45, s15) -> rational expressions in (x1, x2, x3, x4, x5)
  such that the pentagon Gram determinant Delta_5 = tr_5^2 becomes an exact square.
  Returns (subs_map, x_vars_tuple, tr5_polynomial).
  """
  if len(s_vars) != 5:
    raise ValueError("pentagon_momentum_twistor_map requires 5 Mandelstam invariants (s12, s23, s34, s45, s15).")
  xv = tuple(x_vars) if x_vars is not None else sp.symbols("x_tw1:6")
  if len(xv) != 5:
    raise ValueError("x_vars must have length 5.")
  x1, x2, x3, x4, x5 = xv
  s12, s23, s34, s45, s15 = s_vars
  subs_map = {
      s12: x1,
      s23: x1 * x4,
      s34: x1 * (x2 * x3 * x5 - x2 * x3 + x3 * x4 + x4) / x2,
      s45: x1 * x5,
      s15: x1 * x3 * (x2 - x4 + x5),
  }
  tr5_expr = sp.expand(
      x1**2 * (x2**2 * x3 * x5 - x2**2 * x3 + 2 * x2 * x3 * x4 + x2 * x4 - x3 * x4**2 + x3 * x4 * x5 - x4**2 + x4 * x5) / x2
  )
  return subs_map, xv, tr5_expr


def momentum_twistor_lift_pfd(
    numerator: sp.Expr,
    denoms: Sequence[sp.Expr],
    s_vars: Sequence[sp.Symbol],
    init_m: Optional[Sequence[int]] = None,
    x_vars: Optional[Sequence[sp.Symbol]] = None,
    verify: bool = True,
) -> Dict[str, object]:
  """Lift a 5-point (r=5) rational/Delta_5 symbol-letter integrand via momentum twistors and decompose."""
  from .algebraic_matroid import algebraic_matroid_nbc_pfd

  m_list = [1] * len(denoms) if init_m is None else [int(m) for m in init_m]
  subs_map, xv, tr5_expr = pentagon_momentum_twistor_map(s_vars, x_vars=x_vars)
  subs_map[sp.Symbol("tr5")] = tr5_expr
  subs_map[sp.Symbol("tr_5")] = tr5_expr
  subs_map[sp.Symbol("sqrt_Delta5")] = tr5_expr / 4
  subs_map[sp.Symbol("sqrt_delta5")] = tr5_expr / 4

  expr_s = sp.expand(numerator) / sp.Mul(*(d ** m for d, m in zip(denoms, m_list) if m > 0))
  expr_x = sp.cancel(expr_s.subs(subs_map))
  num_x, den_x = sp.fraction(expr_x)
  fac_const, fac_list = sp.factor_list(den_x, *xv)
  x_denoms: List[sp.Expr] = []
  x_pows: List[int] = []
  for base, exp in fac_list:
    if any(v in base.free_symbols for v in xv):
      x_denoms.append(sp.expand(base))
      x_pows.append(int(exp))
    else:
      fac_const *= base ** exp

  # Separate linear forms vs nonlinear denominators; if all linear, delegate directly to Class I NBC!
  all_linear = all(sp.Poly(d, *xv).total_degree() <= 1 for d in x_denoms)
  if all_linear and x_denoms:
    lin_forms = [(f"TW{i}", d) for i, d in enumerate(x_denoms)]
    nbc_res, _, _, _ = fold_mb_nbc_reduce(sp.expand(num_x / fac_const), lin_forms, xv, init_m=tuple(x_pows), backend="modp")
    out_terms = {}
    lbl_to_idx = {f"TW{i}": i for i in range(len(x_denoms))}
    for key, val in nbc_res.items():
      if key in ((), ((), ())):
        out_terms[()] = val
      else:
        out_terms[tuple((lbl_to_idx[l], p) for l, p in zip(*key))] = val
    used_backend = "twistor_class1_nbc"
  else:
    out_terms, x_denoms, _ = algebraic_matroid_nbc_pfd(
        sp.expand(num_x / fac_const), x_denoms, xv, init_m=x_pows, verify=False
    )
    used_backend = "twistor_algebraic_matroid"

  if verify:
    recon = sum(
        val if not k else val / sp.Mul(*(x_denoms[i] ** pw for i, pw in k))
        for k, val in out_terms.items()
    )
    diff_zero = True
    import random
    rng = random.Random(1337)
    for _ in range(3):
      sub_pt = {v: sp.Rational(rng.randint(2, 20), rng.randint(2, 20)) for v in xv}
      try:
        if sp.Rational(recon.subs(sub_pt) - expr_x.subs(sub_pt)) != 0:
          diff_zero = False
          break
      except Exception:
        diff_zero = False
        break
    if not diff_zero:
      if sp.cancel(recon - expr_x) != 0:
        raise RuntimeError("Momentum-twistor lift PFD verification failed.")

  return {
      "terms": out_terms,
      "x_denoms": x_denoms,
      "x_vars": xv,
      "subs_map": subs_map,
      "tr5_expr": tr5_expr,
      "backend": used_backend,
  }


def conic_stereographic_lift_pfd(
    numerator: sp.Expr,
    denoms: Sequence[sp.Expr],
    vars_x: Sequence[sp.Symbol],
    conic_var: sp.Symbol,
    conic_poly: sp.Expr,
    init_m: Optional[Sequence[int]] = None,
    verify: bool = True,
) -> Dict[str, object]:
  """Multi-variable rationalizing stereographic/Euler lift for coupled r >= 4 quadratic letters.

  Given a quadratic symbol letter D_c = a(x')*v^2 + b(x')*v + c(x') with a rationalizing
  root or split point (or hyperbolic cross-term a*v^2 - (b_0 + ...)^2), applies the
  stereographic/Euler birational map v -> u_lift so D_c factors completely over Q(vars_x),
  then decomposes via Class I NBC or Class II AlgebraicMatroid NBC.
  """
  from .algebraic_matroid import algebraic_matroid_nbc_pfd

  vars_t = tuple(vars_x)
  m_list = [1] * len(denoms) if init_m is None else [int(m) for m in init_m]
  p_c = sp.Poly(sp.expand(conic_poly), conic_var)
  if p_c.degree(conic_var) != 2:
    raise ValueError(f"conic_poly must have degree 2 in {conic_var}.")

  a_c = sp.expand(p_c.coeff_monomial(conic_var**2))
  b_c = sp.expand(p_c.coeff_monomial(conic_var))
  c_c = sp.expand(p_c.coeff_monomial(sp.Integer(1)))

  # Stereographic Euler map from a rational point or factorization:
  # Try c_c == square or a_c == square -> Euler 1st/2nd substitution
  u_sym = sp.Symbol(f"_u_{conic_var}")
  sqrt_a = sp.sqrt(a_c)
  sqrt_c = sp.sqrt(c_c)
  if sp.expand(sqrt_a**2 - a_c) == 0 and not isinstance(sqrt_a, sp.Pow):
    # Euler substitution 1: sqrt(a*v^2 + b*v + c) = sqrt_a * v + u -> v = (u^2 - c)/(b - 2*sqrt_a*u)
    v_sub = sp.cancel((u_sym**2 - c_c) / (b_c - 2 * sqrt_a * u_sym))
  elif sp.expand(sqrt_c**2 - c_c) == 0 and not isinstance(sqrt_c, sp.Pow):
    # Euler substitution 2: sqrt(a*v^2 + b*v + c) = v * u + sqrt_c -> v = (2*sqrt_c*u - b)/(a - u^2)
    v_sub = sp.cancel((2 * sqrt_c * u_sym - b_c) / (a_c - u_sym**2))
  else:
    # Rationalize discriminant via v = (-b + (u_1^2 - u_2^2)...) or midpoint shift
    disc = sp.expand(b_c**2 - 4 * a_c * c_c)
    raise ValueError(f"Conic {conic_poly} has no trivial Euler vertex; discriminant {disc} requires twistor/Kallen lift.")

  lifted_vars = tuple(u_sym if v == conic_var else v for v in vars_t)
  expr_orig = sp.expand(numerator) / sp.Mul(*(d**m for d, m in zip(denoms, m_list) if m > 0))
  expr_u = sp.cancel(expr_orig.subs(conic_var, v_sub))
  num_u, den_u = sp.fraction(expr_u)
  fac_const, fac_list = sp.factor_list(den_u, *lifted_vars)
  u_denoms: List[sp.Expr] = []
  u_pows: List[int] = []
  for base, exp in fac_list:
    if any(v in base.free_symbols for v in lifted_vars):
      u_denoms.append(sp.expand(base))
      u_pows.append(int(exp))
    else:
      fac_const *= base**exp

  if all(sp.Poly(d, *lifted_vars).total_degree() <= 1 for d in u_denoms) and u_denoms:
    lin_forms = [(f"EU{i}", d) for i, d in enumerate(u_denoms)]
    nbc_res, _, _, _ = fold_mb_nbc_reduce(sp.expand(num_u / fac_const), lin_forms, lifted_vars, init_m=tuple(u_pows), backend="modp")
    out_terms = {}
    lbl_to_idx = {f"EU{i}": i for i in range(len(u_denoms))}
    for key, val in nbc_res.items():
      if key in ((), ((), ())):
        out_terms[()] = val
      else:
        out_terms[tuple((lbl_to_idx[l], p) for l, p in zip(*key))] = val
    used_backend = "euler_class1_nbc"
  else:
    out_terms, u_denoms, _ = algebraic_matroid_nbc_pfd(
        sp.expand(num_u / fac_const), u_denoms, lifted_vars, init_m=u_pows, verify=False
    )
    used_backend = "euler_algebraic_matroid"

  if verify:
    recon = sum(
        val if not k else val / sp.Mul(*(u_denoms[i] ** pw for i, pw in k))
        for k, val in out_terms.items()
    )
    diff_zero = True
    import random
    rng = random.Random(4242)
    for _ in range(3):
      sub_pt = {v: sp.Rational(rng.randint(2, 20), rng.randint(2, 20)) for v in lifted_vars}
      try:
        if sp.Rational(recon.subs(sub_pt) - expr_u.subs(sub_pt)) != 0:
          diff_zero = False
          break
      except Exception:
        diff_zero = False
        break
    if not diff_zero:
      if sp.cancel(recon - expr_u) != 0:
        raise RuntimeError("Conic stereographic Euler lift PFD verification failed.")

  return {
      "terms": out_terms,
      "lifted_denoms": u_denoms,
      "lifted_vars": lifted_vars,
      "v_substitution": v_sub,
      "backend": used_backend,
  }



def hexagon_momentum_twistor_map(
    s_vars: Sequence[sp.Symbol],
    x_vars: Optional[Sequence[sp.Symbol]] = None,
) -> Tuple[Dict[sp.Symbol, sp.Expr], Tuple[sp.Symbol, ...]]:
  """6-point massless momentum-twistor lift (8 independent 4D twistor variables x_1..x_8).

  Maps the 9 planar Mandelstam invariants (s12, s23, s34, s45, s56, s61, s123, s234, s345)
  to rational functions of (x1, ..., x8) via the 4x6 Hodges twistor matrix Z_6,
  automatically satisfying the 4D Gram determinant constraint and rationalizing 6-pt Gram roots.
  """
  if len(s_vars) != 9:
    raise ValueError("hexagon_momentum_twistor_map requires 9 invariants (s12,s23,s34,s45,s56,s61,s123,s234,s345).")
  xv = tuple(x_vars) if x_vars is not None else sp.symbols("x_tw1:9")
  if len(xv) != 8:
    raise ValueError("x_vars must have length 8.")
  x1, x2, x3, x4, x5, x6, x7, x8 = xv
  z6 = sp.Matrix([
      [1, 0, 1 / x1, (1 + x2) / (x1 * x2), (1 + x3 * (1 + x2)) / (x1 * x2 * x3), (1 + x4 * (1 + x3 * (1 + x2))) / (x1 * x2 * x3 * x4)],
      [0, 1, 1, 1, 1, 1],
      [0, 0, 0, x5 / x2, 1, 1 + x6 * (1 - x5 / x2)],
      [0, 0, 1, 1, (x5 - x7) / x5, (x5 - x7 - x8) / x5],
  ])

  def _br4(i, j, k, l):
    return sp.cancel(sp.Matrix.hstack(z6[:, i], z6[:, j], z6[:, k], z6[:, l]).det())

  def _br2(i, j):
    return sp.cancel(z6[0, i] * z6[1, j] - z6[1, i] * z6[0, j])

  def _xsq(i, j):
    i0, i1 = (i - 1) % 6, i % 6
    j0, j1 = (j - 1) % 6, j % 6
    return sp.cancel(_br4(i0, i1, j0, j1) / (_br2(i0, i1) * _br2(j0, j1)))

  pairs = [(0, 2), (1, 3), (2, 4), (3, 5), (4, 0), (5, 1), (0, 3), (1, 4), (2, 5)]
  subs_map = {s_v: _xsq(i, j) for s_v, (i, j) in zip(s_vars, pairs)}
  return subs_map, xv



