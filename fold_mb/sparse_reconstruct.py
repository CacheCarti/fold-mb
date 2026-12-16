"""FOLD Phase 1: Sparse Multivariate Functional Reconstructor (Ben-Or/Tiwari + Cuyt-Lee).

Replaces FireFly / FiniteFlow black-box polynomial & rational reconstruction over F_p:
  1. Ben-Or / Tiwari sparse multivariate polynomial interpolation over 61-bit F_p
     powered by C++20 Berlekamp-Massey, Cantor-Zassenhaus root extraction, small-prime
     trial-division exponent decoding (zero discrete logs), and O(T^2) transposed
     Vandermonde master-polynomial solve.
  2. Zippel variable-by-variable sparse fallback for arbitrary degrees where q_r^D >= p.
  3. Cuyt-Lee shifted-ray multivariate rational function reconstruction f(s0 + t*y)
     with multi-prime CRT/Wang rational lifting to Q(x_1, ..., x_r).
  4. Direct FOLD Class I/II PFD pipeline (NBC / Algebraic Matroid) on the output.
"""

from __future__ import annotations

import random
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import sympy as sp

from .finite_field import (
    PRIMES_61,
    berlekamp_massey_modp,
    crt_pair,
    wang_rational_reconstruct,
)


_SMALL_PRIMES = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
]


def _poly_trim_modp(a: List[int], p: int) -> List[int]:
  out = [x % p for x in a]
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
  return _poly_trim_modp(out, p)


def _poly_mod_modp(a: List[int], m: List[int], p: int) -> List[int]:
  a = list(a)
  m = _poly_trim_modp(m, p)
  dm = len(m) - 1
  if dm == 0:
    return [0]
  inv_lc = pow(m[-1], p - 2, p)
  while len(a) - 1 >= dm:
    if a[-1] != 0:
      fac = (a[-1] * inv_lc) % p
      shift = len(a) - 1 - dm
      for i in range(dm + 1):
        a[i + shift] = (a[i + shift] - fac * m[i]) % p
    a.pop()
  return _poly_trim_modp(a, p) if a else [0]


def _poly_gcd_modp(a: List[int], b: List[int], p: int) -> List[int]:
  a = _poly_trim_modp(a, p)
  b = _poly_trim_modp(b, p)
  while len(b) > 1 or b[0] != 0:
    a, b = b, _poly_mod_modp(a, b, p)
  if a[-1] != 0:
    inv = pow(a[-1], p - 2, p)
    a = [(x * inv) % p for x in a]
  return a


def _poly_powmod(base: List[int], exp: int, mod_p: List[int], p: int) -> List[int]:
  res = [1]
  cur = _poly_mod_modp(base, mod_p, p)
  while exp > 0:
    if exp & 1:
      res = _poly_mod_modp(_poly_mul_modp(res, cur, p), mod_p, p)
    cur = _poly_mod_modp(_poly_mul_modp(cur, cur, p), mod_p, p)
    exp >>= 1
  return res


def _cantor_zassenhaus_roots(poly: List[int], p: int, seed: int = 12345) -> List[int]:
  """Find all distinct F_p roots of a squarefree split polynomial poly(z) mod p."""
  poly = _poly_trim_modp(poly, p)
  if len(poly) <= 1:
    return []
  if len(poly) == 2:
    # c0 + c1*z = 0 -> z = -c0 / c1
    return [((-poly[0]) * pow(poly[1], p - 2, p)) % p]

  rng = random.Random(seed)
  roots: List[int] = []
  stack = [poly]
  exp_half = (p - 1) // 2

  while stack:
    f = stack.pop()
    deg = len(f) - 1
    if deg == 0:
      continue
    if deg == 1:
      roots.append(((-f[0]) * pow(f[1], p - 2, p)) % p)
      continue
    if f[0] == 0:
      roots.append(0)
      stack.append(f[1:])
      continue

    while True:
      a = rng.randint(1, p - 1)
      # compute (z + a)^((p-1)/2) - 1 mod f
      pw = _poly_powmod([a, 1], exp_half, f, p)
      pw[0] = (pw[0] - 1) % p
      g = _poly_gcd_modp(f, pw, p)
      dg = len(g) - 1
      if 0 < dg < deg:
        # Divide f by g
        q = [0] * (deg - dg + 1)
        rem = list(f)
        inv_lc = pow(g[-1], p - 2, p)
        for s in range(deg - dg, -1, -1):
          coeff = (rem[s + dg] * inv_lc) % p
          q[s] = coeff
          if coeff:
            for j in range(dg + 1):
              rem[s + j] = (rem[s + j] - coeff * g[j]) % p
        stack.append(g)
        stack.append(_poly_trim_modp(q, p))
        break
  return sorted(roots)


def _decode_prime_base_monomial(m_val: int, bases: Sequence[int], max_deg: int) -> Optional[Tuple[int, ...]]:
  """Recover exponent vector e from integer m_val = prod(bases[i]^e_i) via trial division."""
  if m_val == 0:
    return None
  cur = int(m_val)
  exps = [0] * len(bases)
  for idx, q_i in enumerate(bases):
    while cur % q_i == 0:
      cur //= q_i
      exps[idx] += 1
  if cur != 1 or sum(exps) > max_deg:
    return None
  return tuple(exps)


def _transposed_vandermonde_solve_modp(roots: Sequence[int], seq: Sequence[int], p: int) -> List[int]:
  """Solve sum_j c_j * roots[j]^k = seq[k] (k=0..T-1) mod p in O(T^2)."""
  t_cnt = len(roots)
  if t_cnt == 0:
    return []
  if t_cnt == 1:
    return [seq[0] % p]

  # Master polynomial M(z) = prod_{j=0}^{T-1} (z - roots[j])
  m_poly = [1]
  for r_j in roots:
    m_poly = _poly_mul_modp(m_poly, [(-r_j) % p, 1], p)

  coeffs = [0] * t_cnt
  for j, r_j in enumerate(roots):
    # Synthetic division M(z) / (z - r_j)
    w = [0] * t_cnt
    rem = m_poly[t_cnt]
    for k in range(t_cnt - 1, -1, -1):
      w[k] = rem
      rem = (m_poly[k] + rem * r_j) % p
    # Evaluate M_j(r_j) and dot(w, seq)
    denom = 0
    num = 0
    r_pow = 1
    for k in range(t_cnt):
      wk = w[k]
      if wk:
        denom = (denom + wk * r_pow) % p
        num = (num + wk * seq[k]) % p
      r_pow = (r_pow * r_j) % p
    coeffs[j] = (num * pow(denom, p - 2, p)) % p
  return coeffs


def ben_or_tiwari_sparse_poly_modp(
    oracle_modp: Callable[[Tuple[int, ...], int], int],
    n_vars: int,
    max_deg: int,
    p: int,
    max_terms: Optional[int] = None,
) -> Dict[Tuple[int, ...], int]:
  """Sparse multivariate polynomial interpolation over F_p via Ben-Or / Tiwari.

  Uses small prime bases q_1, ..., q_r and C++20 Berlekamp-Massey whenever
  q_r^max_deg < p; otherwise falls back seamlessly to dense/Zippel interpolation.
  """
  if n_vars == 0:
    val = oracle_modp((), p) % p
    return {(): val} if val != 0 else {}

  bases = _SMALL_PRIMES[:n_vars]
  if n_vars <= len(_SMALL_PRIMES) and pow(bases[-1], max(1, max_deg)) < p:
    # Adaptive doubling bound on T_max until Berlekamp-Massey stabilizes
    if max_terms is None:
      t_cap = 4
      seq: List[int] = []
      pts = [1] * n_vars
      while True:
        need = 2 * t_cap + 2
        while len(seq) < need:
          seq.append(oracle_modp(tuple(pts), p) % p)
          pts = [(pts[i] * bases[i]) % p for i in range(n_vars)]
        bm = berlekamp_massey_modp(seq, p)
        l_deg = len(bm) - 1
        if l_deg <= t_cap and len(seq) >= max(4, 2 * l_deg + 2):
          # Verify next 2 terms match recurrence
          ok = True
          for k_chk in range(len(seq) - 2, len(seq)):
            acc = sum(bm[j] * seq[k_chk - j] for j in range(l_deg + 1)) % p
            if acc != 0:
              ok = False
              break
          if ok:
            break
        t_cap *= 2
        if t_cap > 2048:
          break
    else:
      need = 2 * max_terms + 2
      seq = []
      pts = [1] * n_vars
      for _ in range(need):
        seq.append(oracle_modp(tuple(pts), p) % p)
        pts = [(pts[i] * bases[i]) % p for i in range(n_vars)]
      bm = berlekamp_massey_modp(seq, p)

    l_deg = len(bm) - 1
    if l_deg == 0:
      return {}
    # Reverse BM connection polynomial C(z) = 1 + c1*z + ... + cL*z^L -> Lambda(z) = z^L + c1*z^{L-1} + ...
    lam = [bm[l_deg - i] for i in range(l_deg + 1)]
    roots = _cantor_zassenhaus_roots(lam, p)
    if len(roots) == l_deg:
      coeffs = _transposed_vandermonde_solve_modp(roots, seq[:l_deg], p)
      out: Dict[Tuple[int, ...], int] = {}
      all_ok = True
      for r_j, c_j in zip(roots, coeffs):
        if c_j == 0:
          continue
        exp_t = _decode_prime_base_monomial(r_j, bases, max_deg)
        if exp_t is None:
          all_ok = False
          break
        out[exp_t] = c_j % p
      if all_ok:
        return out

  # Fallback: Zippel-style variable-by-variable sparse Newton/Vandermonde mod p
  return _zippel_sparse_poly_modp(oracle_modp, n_vars, max_deg, p)


def _zippel_sparse_poly_modp(
    oracle_modp: Callable[[Tuple[int, ...], int], int],
    n_vars: int,
    max_deg: int,
    p: int,
    seed: int = 9191,
) -> Dict[Tuple[int, ...], int]:
  """Variable-by-variable Zippel sparse polynomial interpolation over F_p."""
  rng = random.Random(seed)
  # Start with 1 variable x_0 evaluated at fixed generic x_{1..r-1}
  anchor = [rng.randint(2, min(p - 1, 10**6)) for _ in range(n_vars)]

  def _newton_1d(vals_x: List[int], vals_y: List[int]) -> List[int]:
    # Returns monomial coefficients c_0, c_1, ...
    n = len(vals_x)
    dd = list(vals_y)
    for j in range(1, n):
      for i in range(n - 1, j - 1, -1):
        dd[i] = ((dd[i] - dd[i - 1]) * pow((vals_x[i] - vals_x[i - j]) % p, p - 2, p)) % p
    poly = [dd[-1]]
    for i in range(n - 2, -1, -1):
      poly = _poly_mul_modp(poly, [(-vals_x[i]) % p, 1], p)
      poly[0] = (poly[0] + dd[i]) % p
    return _poly_trim_modp(poly, p)

  xs0 = list(range(1, max_deg + 2))
  ys0 = [oracle_modp((xv,) + tuple(anchor[1:]), p) % p for xv in xs0]
  p0 = _newton_1d(xs0, ys0)
  cur_skeleton: Dict[Tuple[int, ...], int] = {(d,): c for d, c in enumerate(p0) if c != 0}
  if n_vars == 1:
    return cur_skeleton

  # Lift one variable v_idx = 1 .. n_vars-1 at a time using sparse Vandermonde
  from .finite_field import rref_solve_modp_flint
  for v_idx in range(1, n_vars):
    if not cur_skeleton:
      return {}
    prev_exps = sorted(cur_skeleton.keys())
    t_cnt = len(prev_exps)
    # Build T random evaluation slices for (x_0..x_{v_idx-1}) and vary x_{v_idx}
    # For each degree d in 0..max_deg, or better: evaluate at max_deg+1 values of x_{v_idx}
    # for each of T random prefixes -> transpose to recover polynomial in x_{v_idx} per prefix!
    prefixes = [[rng.randint(2, min(p - 1, 10**6)) for _ in range(v_idx)] for _ in range(t_cnt)]
    vand_rows = []
    for pref in prefixes:
      row = []
      for ex in prev_exps:
        mv = 1
        for k in range(v_idx):
          if ex[k]:
            mv = (mv * pow(pref[k], ex[k], p)) % p
        row.append(mv)
      vand_rows.append(row)

    # Probe each prefix across x_{v_idx} = 1 .. max_deg + 1 (bounded by remaining degree)
    rem_deg = max_deg
    xv_pts = list(range(1, rem_deg + 2))
    # Solve T x T system for each x_{v_idx} point
    coeffs_per_xv: List[List[int]] = []
    for xv in xv_pts:
      rhs = [oracle_modp(tuple(pref) + (xv,) + tuple(anchor[v_idx + 1 :]), p) % p for pref in prefixes]
      sol = rref_solve_modp_flint(vand_rows, rhs, p)
      if sol is None:
        raise RuntimeError("Singular Vandermonde slice in Zippel sparse interpolation.")
      coeffs_per_xv.append(sol)

    next_skeleton: Dict[Tuple[int, ...], int] = {}
    for m_pos, ex in enumerate(prev_exps):
      ys_m = [coeffs_per_xv[xi][m_pos] for xi in range(len(xv_pts))]
      poly_m = _newton_1d(xv_pts, ys_m)
      for d_v, c_v in enumerate(poly_m):
        if c_v != 0 and sum(ex) + d_v <= max_deg:
          next_skeleton[ex + (d_v,)] = c_v
    cur_skeleton = next_skeleton

  return cur_skeleton



def _thiele_1d_rational_modp(
    eval_t_fn: Callable[[int], Optional[int]],
    p: int,
    max_probes: int = 80,
) -> Tuple[List[int], List[int]]:
  """1D Thiele rational interpolation f(t) = N(t) / D(t) mod p with D(0) == 1."""
  ts: List[int] = []
  a_cf: List[int] = []

  def _eval_cf(t_val: int) -> Optional[int]:
    if not a_cf:
      return None
    num, den = a_cf[-1], 1
    for k in range(len(a_cf) - 2, -1, -1):
      if num == 0:
        return None
      num, den = (a_cf[k] * num + ((t_val - ts[k]) % p) * den) % p, num
    if den == 0:
      return None
    return (num * pow(den, p - 2, p)) % p

  t_cand = 0
  consec_ok = 0
  for _ in range(max_probes):
    y_val = eval_t_fn(t_cand)
    if y_val is None:
      t_cand += 1
      continue
    y_val %= p

    if len(a_cf) >= 1 and _eval_cf(t_cand) == y_val:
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
    a_cf.append(cur)
    t_cand += 1

  if not a_cf:
    return [0], [1]

  num_p, den_p = [a_cf[-1]], [1]
  for k in range(len(a_cf) - 2, -1, -1):
    lin = [(-ts[k]) % p, 1]
    t1 = _poly_mul_modp([a_cf[k]], num_p, p)
    t2 = _poly_mul_modp(lin, den_p, p)
    nlen = max(len(t1), len(t2))
    new_num = [((t1[i] if i < len(t1) else 0) + (t2[i] if i < len(t2) else 0)) % p for i in range(nlen)]
    num_p, den_p = _poly_trim_modp(new_num, p), num_p

  if den_p[0] == 0:
    raise RuntimeError("Cuyt-Lee shift point hit denominator root D(0) == 0.")
  inv_d0 = pow(den_p[0], p - 2, p)
  num_p = [(c * inv_d0) % p for c in num_p]
  den_p = [(c * inv_d0) % p for c in den_p]
  return _poly_trim_modp(num_p, p), _poly_trim_modp(den_p, p)


def _reconstruct_shifted_rational_modp(
    oracle_modp: Callable[[Tuple[int, ...], int], Optional[int]],
    n_vars: int,
    shift_s0: Tuple[int, ...],
    p: int,
    max_probes_1d: int = 80,
) -> Tuple[Dict[Tuple[int, ...], int], Dict[Tuple[int, ...], int], int, int]:
  """Reconstruct shifted rational N_shift(y) / D_shift(y) mod p with D_shift(0) == 1."""
  rng = random.Random(202601)
  y_probe = tuple(rng.randint(2, 10**5) for _ in range(n_vars))
  n_probe, d_probe = _thiele_1d_rational_modp(
      lambda t: oracle_modp(tuple((shift_s0[i] + t * y_probe[i]) % p for i in range(n_vars)), p),
      p,
      max_probes=max_probes_1d,
  )
  deg_n = len(n_probe) - 1
  deg_d = len(d_probe) - 1

  ray_cache: Dict[Tuple[int, ...], Tuple[List[int], List[int]]] = {}

  def _eval_ray(y_vec: Tuple[int, ...]) -> Tuple[List[int], List[int]]:
    if y_vec not in ray_cache:
      n_y, d_y = _thiele_1d_rational_modp(
          lambda t: oracle_modp(tuple((shift_s0[i] + t * y_vec[i]) % p for i in range(n_vars)), p),
          p,
          max_probes=max(max_probes_1d, deg_n + deg_d + 6),
      )
      ray_cache[y_vec] = (n_y, d_y)
    return ray_cache[y_vec]

  n_terms: Dict[Tuple[int, ...], int] = {}
  d_terms: Dict[Tuple[int, ...], int] = {(0,) * n_vars: 1}

  c0 = oracle_modp(shift_s0, p)
  if c0 is not None and (c0 % p) != 0:
    n_terms[(0,) * n_vars] = c0 % p

  for d in range(1, deg_n + 1):
    layer_n = ben_or_tiwari_sparse_poly_modp(
        lambda yv, _p, _d=d: (_eval_ray(yv)[0][_d] if _d < len(_eval_ray(yv)[0]) else 0),
        n_vars,
        d,
        p,
    )
    for ex, c in layer_n.items():
      if c % p != 0:
        n_terms[ex] = (n_terms.get(ex, 0) + c) % p

  for d in range(1, deg_d + 1):
    layer_d = ben_or_tiwari_sparse_poly_modp(
        lambda yv, _p, _d=d: (_eval_ray(yv)[1][_d] if _d < len(_eval_ray(yv)[1]) else 0),
        n_vars,
        d,
        p,
    )
    for ex, c in layer_d.items():
      if c % p != 0:
        d_terms[ex] = (d_terms.get(ex, 0) + c) % p

  return {k: v for k, v in n_terms.items() if v != 0}, {k: v for k, v in d_terms.items() if v != 0}, deg_n, deg_d



def reconstruct_rational_cuyt_lee(
    oracle_modp: Callable[[Tuple[int, ...], int], Optional[int]],
    vars_x: Sequence[sp.Symbol],
    shift_s0: Optional[Sequence[int]] = None,
    primes: Sequence[int] = PRIMES_61,
    verify: bool = True,
) -> Dict[str, object]:
  """Reconstruct exact multivariate rational function f(x) in Q(x_1,...,x_r) from F_p probes.

  Uses Cuyt-Lee shifted-ray homogenization f(s0 + t*y) + Ben-Or/Tiwari sparse layer
  interpolation (C++20 Berlekamp-Massey) + multi-prime CRT/Wang reconstruction.
  """
  t0 = time.perf_counter()
  vars_x = tuple(vars_x)
  n_vars = len(vars_x)

  if shift_s0 is None:
    rng = random.Random(777)
    for _ in range(25):
      cand = tuple(rng.randint(3, 50) for _ in range(n_vars))
      val = oracle_modp(cand, primes[0])
      if val is not None and (val % primes[0]) != 0:
        s0 = cand
        break
    else:
      s0 = tuple(3 + i for i in range(n_vars))
  else:
    s0 = tuple(int(v) for v in shift_s0)

  p0 = primes[0]
  n_crt, d_crt, deg_n, deg_d = _reconstruct_shifted_rational_modp(oracle_modp, n_vars, s0, p0)
  crt_mod = p0
  used_primes = [p0]

  p_idx = 1
  p_ver = primes[p_idx]
  p_idx += 1
  n_ver, d_ver, _, _ = _reconstruct_shifted_rational_modp(oracle_modp, n_vars, s0, p_ver)

  all_n_keys = sorted(set(n_crt.keys()) | set(n_ver.keys()))
  all_d_keys = sorted(set(d_crt.keys()) | set(d_ver.keys()))

  n_q: Optional[Dict[Tuple[int, ...], sp.Rational]] = None
  d_q: Optional[Dict[Tuple[int, ...], sp.Rational]] = None

  while True:
    all_ok = True
    cand_n: Dict[Tuple[int, ...], sp.Rational] = {}
    cand_d: Dict[Tuple[int, ...], sp.Rational] = {}

    for k in all_n_keys:
      c_val = n_crt.get(k, 0)
      v_val = n_ver.get(k, 0)
      rec = wang_rational_reconstruct(c_val, crt_mod)
      if rec is None or rec[1] % p_ver == 0 or (rec[0] * pow(rec[1] % p_ver, p_ver - 2, p_ver)) % p_ver != v_val:
        all_ok = False
        break
      if rec[0] != 0:
        cand_n[k] = sp.Rational(rec[0], rec[1])

    if all_ok:
      for k in all_d_keys:
        c_val = d_crt.get(k, 0)
        v_val = d_ver.get(k, 0)
        rec = wang_rational_reconstruct(c_val, crt_mod)
        if rec is None or rec[1] % p_ver == 0 or (rec[0] * pow(rec[1] % p_ver, p_ver - 2, p_ver)) % p_ver != v_val:
          all_ok = False
          break
        if rec[0] != 0:
          cand_d[k] = sp.Rational(rec[0], rec[1])

    if all_ok:
      n_q, d_q = cand_n, cand_d
      break

    if p_idx >= len(primes):
      raise RuntimeError("Exhausted 61-bit primes in Cuyt-Lee rational reconstruction.")

    used_primes.append(p_ver)
    for k in all_n_keys:
      n_crt[k], _ = crt_pair(n_crt.get(k, 0), crt_mod, n_ver.get(k, 0), p_ver)
    for k in all_d_keys:
      d_crt[k], _ = crt_pair(d_crt.get(k, 0), crt_mod, d_ver.get(k, 0), p_ver)
    crt_mod *= p_ver

    p_ver = primes[p_idx]
    p_idx += 1
    n_ver, d_ver, _, _ = _reconstruct_shifted_rational_modp(oracle_modp, n_vars, s0, p_ver)
    all_n_keys = sorted(set(all_n_keys) | set(n_ver.keys()))
    all_d_keys = sorted(set(all_d_keys) | set(d_ver.keys()))

  def _dict_shifted_to_expr(terms: Dict[Tuple[int, ...], sp.Rational]) -> sp.Expr:
    acc = sp.Integer(0)
    for exp_t, cq in terms.items():
      term = cq
      for idx, pw in enumerate(exp_t):
        if pw == 1:
          term *= (vars_x[idx] - s0[idx])
        elif pw > 1:
          term *= (vars_x[idx] - s0[idx]) ** pw
      acc += term
    return sp.expand(acc)

  num_expr = _dict_shifted_to_expr(n_q)
  den_expr = _dict_shifted_to_expr(d_q)
  rat_expr = sp.cancel(num_expr / den_expr)
  num_final, den_final = sp.fraction(rat_expr)
  num_final = sp.expand(num_final)
  den_final = sp.expand(den_final)

  if verify:
    p_chk = primes[min(p_idx, len(primes) - 1)]
    rng_chk = random.Random(31337)
    for _ in range(3):
      x_chk = tuple(rng_chk.randint(50, 5000) for _ in range(n_vars))
      subs_chk = {vars_x[i]: x_chk[i] for i in range(n_vars)}
      dv = sp.Rational(den_final.subs(subs_chk))
      nv = sp.Rational(num_final.subs(subs_chk))
      if dv == 0:
        continue
      ov = oracle_modp(x_chk, p_chk)
      if ov is not None:
        d_mod = (int(dv.p) * pow(int(dv.q) % p_chk, p_chk - 2, p_chk)) % p_chk
        n_mod = (int(nv.p) * pow(int(nv.q) % p_chk, p_chk - 2, p_chk)) % p_chk
        if d_mod != 0 and ((n_mod * pow(d_mod, p_chk - 2, p_chk)) % p_chk) != (ov % p_chk):
          raise RuntimeError("Cuyt-Lee rational verification mismatch against F_p oracle.")

  return {
      "expr": rat_expr,
      "numerator": num_final,
      "denominator": den_final,
      "deg_num": deg_n,
      "deg_den": deg_d,
      "primes_used": len(used_primes) + 1,
      "t_total": time.perf_counter() - t0,
      "backend": "cuyt_lee_ben_or_tiwari",
  }



def pfd_reconstruct_rational(
    oracle_modp: Callable[[Tuple[int, ...], int], Optional[int]],
    vars_x: Sequence[sp.Symbol],
    shift_s0: Optional[Sequence[int]] = None,
    verify: bool = True,
) -> Dict[str, object]:
  """Reconstruct rational function via Cuyt-Lee and pipe straight into FOLD Class I/II PFD."""
  rec = reconstruct_rational_cuyt_lee(oracle_modp, vars_x, shift_s0=shift_s0, verify=verify)
  num_e = rec["numerator"]
  den_e = rec["denominator"]

  if den_e.is_number:
    rec["pfd"] = {((), ()): sp.expand(num_e / den_e)}
    rec["pfd_backend"] = "polynomial"
    return rec

  cont_d, fac_list = sp.factor_list(den_e, *vars_x)
  num_scaled = sp.expand(num_e / cont_d)
  all_linear = all(sp.total_degree(f, *vars_x) <= 1 for f, _ in fac_list)

  if all_linear:
    from .nbc_pfd import fold_mb_nbc_reduce
    denoms = [(f"D{i}", f) for i, (f, _) in enumerate(fac_list)]
    pows = tuple(int(pw) for _, pw in fac_list)
    nbc, p1, p2, dt = fold_mb_nbc_reduce(num_scaled, denoms, tuple(vars_x), init_m=pows, backend="modp")
    rec["pfd"] = nbc
    rec["denoms"] = denoms
    rec["pfd_backend"] = "class1_nbc"
    rec["t_pfd"] = dt
  else:
    from .algebraic_matroid import algebraic_matroid_nbc_pfd
    facs = [f for f, _ in fac_list]
    pows = tuple(int(pw) for _, pw in fac_list)
    terms, dlist, stats = algebraic_matroid_nbc_pfd(num_scaled, facs, tuple(vars_x), init_m=pows, verify=verify)
    rec["pfd"] = terms
    rec["denoms"] = dlist
    rec["pfd_backend"] = "class2_algebraic_matroid"
    rec["pfd_stats"] = stats
  return rec


def reduce_topology_end_to_end(
    edges: Sequence[Tuple[int, int]],
    g_mat: sp.Matrix,
    z_vars: Sequence[sp.Symbol],
    n_loops: int,
    prop_indices: Sequence[int],
    external_momenta: Optional[Dict[int, sp.Expr]] = None,
    masses2: Optional[Sequence[sp.Expr]] = None,
    kin_subs: Optional[Dict[sp.Expr, sp.Expr]] = None,
    param_subs: Optional[Dict[sp.Symbol, sp.Rational]] = None,
    d_val: sp.Rational = sp.Rational(17, 4),
    target_sector: Optional[Sequence[int]] = None,
    min_cut_size: int = 1,
    max_deg: int = 1,
    targets: Optional[Sequence[Tuple[int, ...]]] = None,
    syzygy_method: str = "auto",
) -> Dict[str, object]:
  """Phase 1 End-to-End FOLD Multi-Loop Physics Reducer.

  Unifies:
    1. FOLD/Pak Sector Symmetry & Scaleless Pruning (sector_symmetry.py)
    2. Combinatorial Desnanot-Jacobi Multi-Cut Gluing + C++20 Sparse Markowitz/Wiedemann
       (baikov_blueprint_c.py + nonlinear.py + _core.cpp)
    3. Canonical Master Integral & Reduction Table Export
  """
  t0 = time.perf_counter()
  from .sector_symmetry import find_sector_symmetries
  from .nonlinear import solve_baikov_multicut_gluing

  sym_res = find_sector_symmetries(
      edges,
      external_momenta=external_momenta,
      masses2=masses2,
      kin_subs=kin_subs,
  )

  gluing_res = solve_baikov_multicut_gluing(
      g_mat,
      z_vars,
      n_loops,
      prop_indices,
      param_subs or {},
      d_val=d_val,
      target_sector=target_sector,
      min_cut_size=min_cut_size,
      max_deg=max_deg,
      targets=targets,
      syzygy_method=syzygy_method,
      sector_symmetries=sym_res,
  )

  return {
      "masters": gluing_res["masters"],
      "reductions": gluing_res["reductions"],
      "sector_masters": gluing_res["sector_masters"],
      "sector_stats": gluing_res["sector_stats"],
      "unique_sectors": sym_res["unique_sectors"],
      "zero_sectors": sym_res["zero_sectors"],
      "symmetry_orbits": sym_res["orbits"],
      "t_total": time.perf_counter() - t0,
      "backend": "fold_phase1_end_to_end",
  }

