"""Surgical LLVM/Numba machine-code kernels for fold-mb tight loops.

Accelerates the three core computational bottlenecks without C-compiler build friction:
  1. Pass 1 DAG topological uint64 max-heap circuit peeling mod p (nbc_pfd.py)
  2. CSR / CSC sparse matrix-vector & Berlekamp-Massey kernels mod p (finite_field.py)
  3. Array-based real/complex Tropical Lee-Pomeransky cone quadrature (toric_tropical.py)

Falls back cleanly if numba is unavailable.
"""

try:
  from . import _core
  HAS_CPP_CORE = True
except ImportError:
  try:
    import fold_core as _core
    HAS_CPP_CORE = True
  except ImportError:
    _core = None
    HAS_CPP_CORE = False


import numpy as np

try:
  from numba import njit
  HAS_NUMBA = True
except ImportError:
  HAS_NUMBA = False

  def njit(*args, **kwargs):
    def _wrap(fn):
      return fn
    if args and callable(args[0]):
      return args[0]
    return _wrap

BACKEND = "cpp_core" if HAS_CPP_CORE else ("numba" if HAS_NUMBA else "python")


@njit(cache=True)
def mulmod_61(a: int, b: int, p: int) -> int:
  """Overflow-free exact (a * b) % p in int64 for any prime p < 2^61."""
  a = a % p
  b = b % p
  if a == 0 or b == 0:
    return 0
  mask = 1073741823  # 2^30 - 1
  a1 = a >> 30
  a0 = a & mask
  b1 = b >> 30
  b0 = b & mask

  hi = (a1 * b1) % p
  mid = (a1 * b0 + a0 * b1) % p
  lo = (a0 * b0) % p

  acc = hi
  for _ in range(30):
    acc = acc + acc
    if acc >= p:
      acc -= p
  acc = (acc + mid) % p
  for _ in range(30):
    acc = acc + acc
    if acc >= p:
      acc -= p
  return (acc + lo) % p


@njit(cache=True)
def invmod_61(a: int, p: int) -> int:
  """Modular inverse a^{-1} mod p via extended GCD in int64."""
  t = 0
  newt = 1
  r = p
  newr = a % p
  while newr != 0:
    q = r // newr
    t, newt = newt, t - q * newt
    r, newr = newr, r - q * newr
  if t < 0:
    t += p
  return t


@njit(cache=True)
def csr_matvec_modp_jit(
    n_rows: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    vals: np.ndarray,
    v: np.ndarray,
    p: int,
) -> np.ndarray:
  """Native O(nnz) CSR sparse matrix-vector product mod 61-bit p."""
  out = np.zeros(n_rows, dtype=np.int64)
  for r in range(n_rows):
    start = row_ptr[r]
    end = row_ptr[r + 1]
    acc = 0
    for k in range(start, end):
      prod_k = mulmod_61(vals[k], v[col_idx[k]], p)
      acc += prod_k
      if acc >= p:
        acc -= p
    out[r] = acc
  return out


@njit(cache=True)
def berlekamp_massey_modp_jit(seq: np.ndarray, p: int) -> np.ndarray:
  """Native O(N^2) Berlekamp-Massey over F_p for 61-bit p."""
  n_seq = len(seq)
  c = np.zeros(n_seq + 2, dtype=np.int64)
  b = np.zeros(n_seq + 2, dtype=np.int64)
  t = np.zeros(n_seq + 2, dtype=np.int64)
  c[0] = 1
  b[0] = 1
  len_c = 1
  len_b = 1
  l_len = 0
  m = 1
  b_discr = 1

  for n in range(n_seq):
    discr = seq[n] % p
    for i in range(1, l_len + 1):
      prod_i = mulmod_61(c[i], seq[n - i], p)
      discr += prod_i
      if discr >= p:
        discr -= p
    if discr == 0:
      m += 1
    else:
      for i in range(len_c):
        t[i] = c[i]
      len_t = len_c
      coef = mulmod_61(discr, invmod_61(b_discr, p), p)
      if len_c < len_b + m:
        for i in range(len_c, len_b + m):
          c[i] = 0
        len_c = len_b + m
      for i in range(len_b):
        sub_v = mulmod_61(coef, b[i], p)
        nv = c[i + m] - sub_v
        if nv < 0:
          nv += p
        c[i + m] = nv
      if 2 * l_len <= n:
        l_len = n + 1 - l_len
        for i in range(len_t):
          b[i] = t[i]
        len_b = len_t
        b_discr = discr
        m = 1
      else:
        m += 1

  out = np.zeros(l_len + 1, dtype=np.int64)
  for i in range(l_len + 1):
    out[i] = c[i]
  return out


@njit(cache=True)
def _ht_lookup_or_insert(
    ht_keys: np.ndarray,
    ht_vals: np.ndarray,
    ht_used: np.ndarray,
    mask: np.uint64,
    key: np.uint64,
    add_val: np.int64,
    p: np.int64,
) -> tuple:
  h = key ^ (key >> np.uint64(33))
  h = h * np.uint64(0xFF51AFD7ED558CCD)
  h = h ^ (h >> np.uint64(33))
  slot = np.int64(h & mask)
  while ht_used[slot] != 0:
    if ht_keys[slot] == key:
      nv = ht_vals[slot] + add_val
      if nv >= p:
        nv -= p
      ht_vals[slot] = nv
      return False, np.int64(0)
    slot = (slot + 1) & np.int64(mask)
  ht_used[slot] = 1
  ht_keys[slot] = key
  ht_vals[slot] = add_val
  return True, np.int64(1)


@njit(cache=True)
def _ht_pop_val(
    ht_keys: np.ndarray,
    ht_vals: np.ndarray,
    ht_used: np.ndarray,
    mask: np.uint64,
    key: np.uint64,
) -> np.int64:
  h = key ^ (key >> np.uint64(33))
  h = h * np.uint64(0xFF51AFD7ED558CCD)
  h = h ^ (h >> np.uint64(33))
  slot = np.int64(h & mask)
  while ht_used[slot] != 0:
    if ht_keys[slot] == key:
      v = ht_vals[slot]
      ht_vals[slot] = 0
      return v
    slot = (slot + 1) & np.int64(mask)
  return np.int64(0)


@njit(cache=True)
def _rehash_ht(
    old_keys: np.ndarray,
    old_vals: np.ndarray,
    old_used: np.ndarray,
    new_cap: np.int64,
) -> tuple:
  new_keys = np.zeros(new_cap, dtype=np.uint64)
  new_vals = np.zeros(new_cap, dtype=np.int64)
  new_used = np.zeros(new_cap, dtype=np.uint8)
  mask = np.uint64(new_cap - 1)
  n_old = len(old_keys)
  cnt = np.int64(0)
  for i in range(n_old):
    if old_used[i] != 0 and old_vals[i] != 0:
      k = old_keys[i]
      h = k ^ (k >> np.uint64(33))
      h = h * np.uint64(0xFF51AFD7ED558CCD)
      h = h ^ (h >> np.uint64(33))
      slot = np.int64(h & mask)
      while new_used[slot] != 0:
        slot = (slot + 1) & np.int64(mask)
      new_used[slot] = 1
      new_keys[slot] = k
      new_vals[slot] = old_vals[i]
      cnt += 1
  return new_keys, new_vals, new_used, mask, cnt


@njit(cache=True)
def _heap_push(heap_arr: np.ndarray, heap_len: np.int64, key: np.uint64) -> tuple:
  if heap_len >= len(heap_arr):
    new_arr = np.empty(len(heap_arr) * 2, dtype=np.uint64)
    new_arr[:heap_len] = heap_arr[:heap_len]
    heap_arr = new_arr
  idx = heap_len
  heap_arr[idx] = key
  heap_len += 1
  while idx > 0:
    par = (idx - 1) >> 1
    if heap_arr[par] < heap_arr[idx]:
      heap_arr[par], heap_arr[idx] = heap_arr[idx], heap_arr[par]
      idx = par
    else:
      break
  return heap_arr, heap_len


@njit(cache=True)
def _heap_pop(heap_arr: np.ndarray, heap_len: np.int64) -> tuple:
  top = heap_arr[0]
  heap_len -= 1
  if heap_len > 0:
    heap_arr[0] = heap_arr[heap_len]
    idx = np.int64(0)
    while True:
      l = (idx << 1) + 1
      r = l + 1
      largest = idx
      if l < heap_len and heap_arr[l] > heap_arr[largest]:
        largest = l
      if r < heap_len and heap_arr[r] > heap_arr[largest]:
        largest = r
      if largest == idx:
        break
      heap_arr[idx], heap_arr[largest] = heap_arr[largest], heap_arr[idx]
      idx = largest
  return top, heap_len


@njit(cache=True)
def pass1_heap_peel_modp_jit(
    init_key: np.uint64,
    M: np.int64,
    bits_per_entry: np.int64,
    n_circ: np.int64,
    sub_masks: np.ndarray,
    bc_masks: np.ndarray,
    is_affine: np.ndarray,
    circ_lens: np.ndarray,
    circ_indices: np.ndarray,
    circ_step_coeffs: np.ndarray,
    p: np.int64,
) -> tuple:
  """Native uint64 DAG topological max-heap Pass 1 peeling mod 61-bit p."""
  entry_mask = np.uint64((1 << bits_per_entry) - 1)
  sum_shift = np.uint64(bits_per_entry * M)
  one_u64 = np.uint64(1)

  cap = np.int64(65536)
  ht_keys = np.zeros(cap, dtype=np.uint64)
  ht_vals = np.zeros(cap, dtype=np.int64)
  ht_used = np.zeros(cap, dtype=np.uint8)
  ht_mask = np.uint64(cap - 1)
  ht_count = np.int64(0)

  heap_arr = np.empty(65536, dtype=np.uint64)
  heap_len = np.int64(0)

  _, inc = _ht_lookup_or_insert(ht_keys, ht_vals, ht_used, ht_mask, init_key, np.int64(1), p)
  ht_count += inc
  heap_arr, heap_len = _heap_push(heap_arr, heap_len, init_key)

  leaf_cap = np.int64(8192)
  leaf_keys = np.empty(leaf_cap, dtype=np.uint64)
  leaf_vals = np.empty(leaf_cap, dtype=np.int64)
  n_leaves = np.int64(0)

  shifts = np.empty(M, dtype=np.uint64)
  unit_steps = np.empty(M, dtype=np.uint64)
  for i in range(M):
    sh = np.uint64(bits_per_entry * (M - 1 - i))
    shifts[i] = sh
    unit_steps[i] = one_u64 << sh
  sum_step = one_u64 << sum_shift

  while heap_len > 0:
    key, heap_len = _heap_pop(heap_arr, heap_len)
    coeff = _ht_pop_val(ht_keys, ht_vals, ht_used, ht_mask, key)
    if coeff == 0:
      continue

    supp_mask = np.uint64(0)
    for i in range(M):
      if ((key >> shifts[i]) & entry_mask) != 0:
        supp_mask |= one_u64 << np.uint64(i)

    matched_c = np.int64(-1)
    for c in range(n_circ):
      if is_affine[c] != 0:
        if (supp_mask & sub_masks[c]) == sub_masks[c]:
          matched_c = c
          break
      else:
        if (supp_mask & bc_masks[c]) == bc_masks[c]:
          matched_c = c
          break

    if matched_c < 0:
      if n_leaves >= leaf_cap:
        leaf_cap *= 2
        nk = np.empty(leaf_cap, dtype=np.uint64)
        nv = np.empty(leaf_cap, dtype=np.int64)
        nk[:n_leaves] = leaf_keys[:n_leaves]
        nv[:n_leaves] = leaf_vals[:n_leaves]
        leaf_keys = nk
        leaf_vals = nv
      leaf_keys[n_leaves] = key
      leaf_vals[n_leaves] = coeff
      n_leaves += 1
      continue

    c = matched_c
    clen = circ_lens[c]
    if is_affine[c] != 0:
      for k in range(clen):
        idx_i = circ_indices[c, k]
        new_key = key - sum_step - unit_steps[idx_i]
        step_v = mulmod_61(coeff, circ_step_coeffs[c, k], p)
        if step_v == 0:
          continue
        if ht_count * 10 >= cap * 6:
          cap *= 2
          ht_keys, ht_vals, ht_used, ht_mask, ht_count = _rehash_ht(ht_keys, ht_vals, ht_used, cap)
        is_new, inc = _ht_lookup_or_insert(ht_keys, ht_vals, ht_used, ht_mask, new_key, step_v, p)
        ht_count += inc
        if is_new:
          heap_arr, heap_len = _heap_push(heap_arr, heap_len, new_key)
    else:
      i_max = circ_indices[c, clen - 1]
      step_max = unit_steps[i_max]
      for k in range(clen - 1):
        idx_i = circ_indices[c, k]
        new_key = key - unit_steps[idx_i] + step_max
        step_v = mulmod_61(coeff, circ_step_coeffs[c, k], p)
        if step_v == 0:
          continue
        if ht_count * 10 >= cap * 6:
          cap *= 2
          ht_keys, ht_vals, ht_used, ht_mask, ht_count = _rehash_ht(ht_keys, ht_vals, ht_used, cap)
        is_new, inc = _ht_lookup_or_insert(ht_keys, ht_vals, ht_used, ht_mask, new_key, step_v, p)
        ht_count += inc
        if is_new:
          heap_arr, heap_len = _heap_push(heap_arr, heap_len, new_key)

  return leaf_keys[:n_leaves], leaf_vals[:n_leaves]



@njit(cache=True)
def _ser_mul_real_into(a: np.ndarray, b: np.ndarray, min_pow: int, max_pow: int, out: np.ndarray) -> None:
  L = max_pow - min_pow + 1
  for i in range(L):
    out[i] = 0.0
  for i in range(L):
    ai = a[i]
    if ai == 0.0:
      continue
    pi = min_pow + i
    for j in range(L):
      bj = b[j]
      if bj == 0.0:
        continue
      p = pi + min_pow + j
      if min_pow <= p <= max_pow:
        out[p - min_pow] += ai * bj


@njit(cache=True)
def _eval_g_tilde_real(g_val: float, d0_half: float, min_pow: int, max_pow: int, out: np.ndarray) -> None:
  L = max_pow - min_pow + 1
  for i in range(L):
    out[i] = 0.0
  base = g_val ** (-d0_half)
  ln_g = np.log(g_val)
  cur = base
  out[-min_pow] = cur
  for m in range(1, max_pow + 1):
    cur = cur * ln_g / float(m)
    out[m - min_pow] = cur


@njit(cache=True)
def _eval_y_beps_real(y_val: float, b_coeff: float, min_pow: int, max_pow: int, out: np.ndarray) -> None:
  L = max_pow - min_pow + 1
  for i in range(L):
    out[i] = 0.0
  out[-min_pow] = 1.0
  if b_coeff == 0.0 or y_val == 1.0:
    return
  x = b_coeff * np.log(y_val)
  cur = 1.0
  for m in range(1, max_pow + 1):
    cur = cur * x / float(m)
    out[m - min_pow] = cur


@njit(cache=True)
def _eval_div_linear_real(a_int: int, b_coeff: float, min_pow: int, max_pow: int, out: np.ndarray) -> None:
  L = max_pow - min_pow + 1
  for i in range(L):
    out[i] = 0.0
  if a_int == 0:
    out[-1 - min_pow] = 1.0 / b_coeff
    return
  inv_a = 1.0 / float(a_int)
  ratio = -b_coeff * inv_a
  cur = inv_a
  for m in range(0, max_pow + 1):
    out[m - min_pow] = cur
    cur *= ratio



@njit(cache=True)
def _eval_taylor_target_real(
    n_dim: int,
    n_terms: int,
    term_exps: np.ndarray,
    term_coeffs: np.ndarray,
    y_vals: np.ndarray,
    diff_orders: np.ndarray,
    d0_half: float,
    min_pow: int,
    max_pow: int,
    out: np.ndarray,
) -> None:
  """Evaluate exact truncated Taylor coefficient [y^diff_orders] of G_tilde(y)^(-d0/2 + eps)."""
  L = max_pow - min_pow + 1
  for i in range(L):
    out[i] = 0.0

  n_dv = 0
  dv_idx = np.empty(n_dim, dtype=np.int64)
  strides = np.empty(n_dim, dtype=np.int64)
  bounds = np.empty(n_dim, dtype=np.int64)
  for j in range(n_dim):
    if diff_orders[j] > 0:
      dv_idx[n_dv] = j
      bounds[n_dv] = diff_orders[j]
      n_dv += 1

  if n_dv == 0:
    g_val = 0.0
    for t in range(n_terms):
      prod_t = term_coeffs[t]
      for j in range(n_dim):
        pw = term_exps[t, j]
        if pw > 0:
          prod_t *= y_vals[j] ** pw
      g_val += prod_t
    _eval_g_tilde_real(g_val, d0_half, min_pow, max_pow, out)
    return

  total_sz = 1
  for p in range(n_dv - 1, -1, -1):
    strides[p] = total_sz
    total_sz *= bounds[p] + 1

  u_norm = np.zeros(total_sz, dtype=np.float64)
  c0 = 0.0
  for t in range(n_terms):
    ok = True
    flat_i = 0
    for p in range(n_dv):
      e = term_exps[t, dv_idx[p]]
      if e > bounds[p]:
        ok = False
        break
      flat_i += e * strides[p]
    if not ok:
      continue
    rest = term_coeffs[t]
    for j in range(n_dim):
      if diff_orders[j] == 0:
        pw = term_exps[t, j]
        if pw > 0:
          rest *= y_vals[j] ** pw
    if flat_i == 0:
      c0 += rest
    else:
      u_norm[flat_i] += rest

  inv_c0 = 1.0 / c0
  for i in range(1, total_sz):
    u_norm[i] *= inv_c0

  target_flat = total_sz - 1
  if n_dv == 1:
    k_max = bounds[0]
    f_tab = np.zeros((k_max + 1, L), dtype=np.float64)
    _eval_g_tilde_real(c0, d0_half, min_pow, max_pow, f_tab[0])
    tmp_s = np.empty(L, dtype=np.float64)
    lin_fac = np.zeros(L, dtype=np.float64)
    for m in range(1, k_max + 1):
      for i in range(L):
        f_tab[m, i] = 0.0
      r_lim = m if m < total_sz - 1 else total_sz - 1
      for r in range(1, r_lim + 1):
        cr = u_norm[r] * c0
        if cr == 0.0:
          continue
        for i in range(L):
          lin_fac[i] = 0.0
        lin_fac[-min_pow] = (float(r) * (-d0_half) - float(m - r)) * cr
        if 1 <= max_pow:
          lin_fac[1 - min_pow] = float(r) * cr
        _ser_mul_real_into(lin_fac, f_tab[m - r], min_pow, max_pow, tmp_s)
        for i in range(L):
          f_tab[m, i] += tmp_s[i]
      inv_mc0 = 1.0 / (float(m) * c0)
      for i in range(L):
        f_tab[m, i] *= inv_mc0
    for i in range(L):
      out[i] = f_tab[k_max, i]
    return

  max_tot = 0
  for p in range(n_dv):
    max_tot += bounds[p]

  base_eps = np.empty(L, dtype=np.float64)
  _eval_g_tilde_real(c0, d0_half, min_pow, max_pow, base_eps)
  binom_eps = np.zeros(L, dtype=np.float64)
  binom_eps[-min_pow] = 1.0
  fac_m = np.zeros(L, dtype=np.float64)
  next_binom = np.empty(L, dtype=np.float64)
  term_eps = np.empty(L, dtype=np.float64)

  u_pow = np.zeros(total_sz, dtype=np.float64)
  u_pow[0] = 1.0
  u_next = np.zeros(total_sz, dtype=np.float64)

  exps_tab = np.empty((total_sz, n_dv), dtype=np.int64)
  for idx in range(total_sz):
    rem = idx
    for p in range(n_dv):
      exps_tab[idx, p] = rem // strides[p]
      rem = rem % strides[p]

  for m in range(1, max_tot + 1):
    for i in range(total_sz):
      u_next[i] = 0.0
    any_nz = False
    for i1 in range(total_sz):
      v1 = u_pow[i1]
      if v1 == 0.0:
        continue
      for i2 in range(1, total_sz):
        v2 = u_norm[i2]
        if v2 == 0.0:
          continue
        ok = True
        dest = 0
        for p in range(n_dv):
          ep = exps_tab[i1, p] + exps_tab[i2, p]
          if ep > bounds[p]:
            ok = False
            break
          dest += ep * strides[p]
        if ok:
          u_next[dest] += v1 * v2
          any_nz = True
    if not any_nz:
      break
    for i in range(total_sz):
      u_pow[i] = u_next[i]

    for i in range(L):
      fac_m[i] = 0.0
    fac_m[-min_pow] = (-d0_half - float(m - 1)) / float(m)
    if 1 <= max_pow:
      fac_m[1 - min_pow] = 1.0 / float(m)
    _ser_mul_real_into(binom_eps, fac_m, min_pow, max_pow, next_binom)
    for i in range(L):
      binom_eps[i] = next_binom[i]

    cu = u_pow[target_flat]
    if cu != 0.0:
      _ser_mul_real_into(base_eps, binom_eps, min_pow, max_pow, term_eps)
      for i in range(L):
        out[i] += cu * term_eps[i]



@njit(cache=True)
def integrate_tropical_cone_real_jit(
    n_dim: int,
    n_terms: int,
    term_exps: np.ndarray,
    term_coeffs: np.ndarray,
    a_exps: np.ndarray,
    b_exps: np.ndarray,
    d0_half: float,
    nodes: np.ndarray,
    weights: np.ndarray,
    min_pow: int,
    max_pow: int,
) -> np.ndarray:
  """Native LLVM bottom-up tensor contraction for real Euclidean Lee-Pomeransky cones."""
  L = max_pow - min_pow + 1
  n_quad = len(nodes)
  n_choices = np.empty(n_dim, dtype=np.int64)
  n_total = 1
  for j in range(n_dim):
    if a_exps[j] > 0:
      nc = n_quad
    else:
      nc = n_quad + (-a_exps[j] + 1)
    n_choices[j] = nc
    n_total *= nc

  buf = np.zeros((n_total, L), dtype=np.float64)
  y_vals = np.empty(n_dim, dtype=np.float64)
  diff_orders = np.empty(n_dim, dtype=np.int64)
  strides = np.empty(n_dim, dtype=np.int64)
  st = 1
  for j in range(n_dim - 1, -1, -1):
    strides[j] = st
    st *= n_choices[j]

  for idx in range(n_total):
    rem = idx
    for j in range(n_dim):
      c = rem // strides[j]
      rem = rem % strides[j]
      if c < n_quad:
        y_vals[j] = nodes[c]
        diff_orders[j] = 0
      else:
        y_vals[j] = 0.0
        diff_orders[j] = c - n_quad
    _eval_taylor_target_real(
        n_dim, n_terms, term_exps, term_coeffs, y_vals, diff_orders, d0_half, min_pow, max_pow, buf[idx]
    )

  # Contract axes from innermost (n_dim - 1) to outermost (0)
  cur_len = n_total
  quad_w = np.empty((n_quad, L), dtype=np.float64)
  tmp_s = np.empty(L, dtype=np.float64)
  diff_ser = np.empty(L, dtype=np.float64)
  acc = np.empty(L, dtype=np.float64)

  for ax in range(n_dim - 1, -1, -1):
    a_j = a_exps[ax]
    b_j = b_exps[ax]
    nc = n_choices[ax]
    n_outer = cur_len // nc

    for q in range(n_quad):
      yq = nodes[q]
      _eval_y_beps_real(yq, b_j, min_pow, max_pow, quad_w[q])
      sc = weights[q] * (yq ** (a_j - 1))
      for i in range(L):
        quad_w[q, i] *= sc

    if a_j > 0:
      for b_i in range(n_outer):
        base = b_i * nc
        for i in range(L):
          acc[i] = 0.0
        for q in range(n_quad):
          _ser_mul_real_into(buf[base + q], quad_w[q], min_pow, max_pow, tmp_s)
          for i in range(L):
            acc[i] += tmp_s[i]
        for i in range(L):
          buf[b_i, i] = acc[i]
    else:
      k_sub = -a_j
      inv_poles = np.empty((k_sub + 1, L), dtype=np.float64)
      for k in range(k_sub + 1):
        _eval_div_linear_real(a_j + k, b_j, min_pow, max_pow, inv_poles[k])

      for b_i in range(n_outer):
        base = b_i * nc
        for i in range(L):
          acc[i] = 0.0
        for k in range(k_sub + 1):
          _ser_mul_real_into(buf[base + n_quad + k], inv_poles[k], min_pow, max_pow, tmp_s)
          for i in range(L):
            acc[i] += tmp_s[i]
        for q in range(n_quad):
          yq = nodes[q]
          for i in range(L):
            diff_ser[i] = buf[base + q, i]
          y_pow = 1.0
          for k in range(k_sub + 1):
            for i in range(L):
              diff_ser[i] -= y_pow * buf[base + n_quad + k, i]
            y_pow *= yq
          _ser_mul_real_into(diff_ser, quad_w[q], min_pow, max_pow, tmp_s)
          for i in range(L):
            acc[i] += tmp_s[i]
        for i in range(L):
          buf[b_i, i] = acc[i]

    cur_len = n_outer

  out = np.empty(L, dtype=np.float64)
  for i in range(L):
    out[i] = buf[0, i]
  return out


@njit(cache=True)
def peel_1d_linear_modp_jit(
    num_mod: np.ndarray,
    lin_cs: np.ndarray,
    lin_ms: np.ndarray,
    bits_per_entry: np.int64,
    p: np.int64,
) -> tuple:
  """LLVM-compiled 1D linear NBC circuit peeling + (x + c_j)-adic division mod 61-bit p.

  Returns (poly_acc, poly_len, lin_gammas) where lin_gammas has shape (K, max_m + 1).
  """
  K = len(lin_cs)
  sum_init = np.int64(0)
  max_m = np.int64(0)
  for j in range(K):
    sum_init += lin_ms[j]
    if lin_ms[j] > max_m:
      max_m = lin_ms[j]

  entry_mask = np.uint64((1 << bits_per_entry) - 1)
  sum_shift = np.uint64(bits_per_entry * K)
  one_u64 = np.uint64(1)

  shifts = np.empty(K, dtype=np.uint64)
  unit_steps = np.empty(K, dtype=np.uint64)
  init_key = np.uint64(sum_init) << sum_shift
  for j in range(K):
    sh = np.uint64(bits_per_entry * (K - 1 - j))
    shifts[j] = sh
    unit_steps[j] = one_u64 << sh
    init_key |= np.uint64(lin_ms[j]) << sh
  sum_step = one_u64 << sum_shift

  cap = np.int64(4096)
  ht_keys = np.zeros(cap, dtype=np.uint64)
  ht_vals = np.zeros(cap, dtype=np.int64)
  ht_used = np.zeros(cap, dtype=np.uint8)
  ht_mask = np.uint64(cap - 1)
  ht_count = np.int64(0)

  heap_arr = np.empty(4096, dtype=np.uint64)
  heap_len = np.int64(0)

  _, inc = _ht_lookup_or_insert(ht_keys, ht_vals, ht_used, ht_mask, init_key, np.int64(1), p)
  ht_count += inc
  heap_arr, heap_len = _heap_push(heap_arr, heap_len, init_key)

  poly_scale = np.int64(0)
  leaf_coeffs = np.zeros((K, max_m + 1), dtype=np.int64)

  while heap_len > 0:
    key, heap_len = _heap_pop(heap_arr, heap_len)
    coeff = _ht_pop_val(ht_keys, ht_vals, ht_used, ht_mask, key)
    if coeff == 0:
      continue

    nz_cnt = np.int64(0)
    j1 = np.int64(-1)
    j2 = np.int64(-1)
    pw1 = np.int64(0)
    for j in range(K):
      pw = np.int64((key >> shifts[j]) & entry_mask)
      if pw > 0:
        if nz_cnt == 0:
          j1 = j
          pw1 = pw
        elif nz_cnt == 1:
          j2 = j
        nz_cnt += 1
        if nz_cnt >= 2:
          break

    if nz_cnt == 0:
      poly_scale = (poly_scale + coeff) % p
      continue
    if nz_cnt == 1:
      leaf_coeffs[j1, pw1] = (leaf_coeffs[j1, pw1] + coeff) % p
      continue

    diff = (lin_cs[j2] - lin_cs[j1]) % p
    inv_diff = invmod_61(diff, p)
    c_pos = mulmod_61(coeff, inv_diff, p)
    c_neg = (p - c_pos) % p

    k1 = key - sum_step - unit_steps[j2]
    k2 = key - sum_step - unit_steps[j1]
    if ht_count * 10 >= cap * 6:
      cap *= 2
      ht_keys, ht_vals, ht_used, ht_mask, ht_count = _rehash_ht(ht_keys, ht_vals, ht_used, cap)
    is_new, inc = _ht_lookup_or_insert(ht_keys, ht_vals, ht_used, ht_mask, k1, c_pos, p)
    ht_count += inc
    if is_new:
      heap_arr, heap_len = _heap_push(heap_arr, heap_len, k1)
    if ht_count * 10 >= cap * 6:
      cap *= 2
      ht_keys, ht_vals, ht_used, ht_mask, ht_count = _rehash_ht(ht_keys, ht_vals, ht_used, cap)
    is_new, inc = _ht_lookup_or_insert(ht_keys, ht_vals, ht_used, ht_mask, k2, c_neg, p)
    ht_count += inc
    if is_new:
      heap_arr, heap_len = _heap_push(heap_arr, heap_len, k2)

  n_num = len(num_mod)
  poly_acc = np.zeros(n_num, dtype=np.int64)
  if poly_scale != 0:
    for i in range(n_num):
      poly_acc[i] = mulmod_61(num_mod[i], poly_scale, p)

  lin_gammas = np.zeros((K, max_m + 1), dtype=np.int64)
  cur = np.empty(n_num, dtype=np.int64)
  for j in range(K):
    cj = lin_cs[j]
    for k_pow in range(1, max_m + 1):
      lc = leaf_coeffs[j, k_pow]
      if lc == 0:
        continue
      for i in range(n_num):
        cur[i] = mulmod_61(num_mod[i], lc, p)
      cur_len = n_num
      for s_pw in range(k_pow, 0, -1):
        # Synthetic division of cur[0..cur_len-1] by (x + cj)
        if cur_len == 1:
          rem = cur[0]
          cur_len = 0
        else:
          rem = cur[cur_len - 1]
          for i in range(cur_len - 2, -1, -1):
            nxt = cur[i] - mulmod_61(rem, cj, p)
            if nxt < 0:
              nxt += p
            cur[i] = rem
            rem = nxt
          cur_len -= 1
        if rem != 0:
          lin_gammas[j, s_pw] = (lin_gammas[j, s_pw] + rem) % p
        if cur_len == 0:
          break
      for i in range(cur_len):
        poly_acc[i] = (poly_acc[i] + cur[i]) % p

  return poly_acc, lin_gammas



@njit(cache=True)
def _cser_mul_into(a: np.ndarray, b: np.ndarray, min_pow: int, max_pow: int, out: np.ndarray) -> None:
  L = max_pow - min_pow + 1
  for i in range(L):
    out[i] = 0.0 + 0.0j
  for i in range(L):
    ai = a[i]
    if ai == 0.0:
      continue
    pi = min_pow + i
    for j in range(L):
      bj = b[j]
      if bj == 0.0:
        continue
      p = pi + min_pow + j
      if min_pow <= p <= max_pow:
        out[p - min_pow] += ai * bj


@njit(cache=True)
def _cjet_mul_into(
    a: np.ndarray, b: np.ndarray, exps_tab: np.ndarray, bounds: np.ndarray,
    strides: np.ndarray, n_dv: int, total_sz: int, out: np.ndarray,
) -> None:
  for i in range(total_sz):
    out[i] = 0.0 + 0.0j
  for i1 in range(total_sz):
    v1 = a[i1]
    if v1 == 0.0:
      continue
    for i2 in range(total_sz):
      v2 = b[i2]
      if v2 == 0.0:
        continue
      ok = True
      dest = 0
      for p in range(n_dv):
        ep = exps_tab[i1, p] + exps_tab[i2, p]
        if ep > bounds[p]:
          ok = False
          break
        dest += ep * strides[p]
      if ok:
        out[dest] += v1 * v2


@njit(cache=True)
def _cjet_inv(
    a: np.ndarray, exps_tab: np.ndarray, bounds: np.ndarray,
    strides: np.ndarray, n_dv: int, total_sz: int, max_tot: int,
) -> np.ndarray:
  c0 = a[0]
  inv_c0 = 1.0 / c0
  if total_sz == 1:
    out = np.empty(1, dtype=np.complex128)
    out[0] = inv_c0
    return out
  u = np.zeros(total_sz, dtype=np.complex128)
  for i in range(1, total_sz):
    u[i] = -a[i] * inv_c0
  acc = np.zeros(total_sz, dtype=np.complex128)
  acc[0] = 1.0 + 0.0j
  upow = np.zeros(total_sz, dtype=np.complex128)
  upow[0] = 1.0 + 0.0j
  unext = np.empty(total_sz, dtype=np.complex128)
  for _ in range(max_tot):
    _cjet_mul_into(upow, u, exps_tab, bounds, strides, n_dv, total_sz, unext)
    any_nz = False
    for i in range(total_sz):
      upow[i] = unext[i]
      if unext[i] != 0.0:
        acc[i] += unext[i]
        any_nz = True
    if not any_nz:
      break
  for i in range(total_sz):
    acc[i] *= inv_c0
  return acc


@njit(cache=True)
def _cjet_exp(
    a: np.ndarray, exps_tab: np.ndarray, bounds: np.ndarray,
    strides: np.ndarray, n_dv: int, total_sz: int, max_tot: int,
) -> np.ndarray:
  ec0 = np.exp(a[0])
  if total_sz == 1:
    out = np.empty(1, dtype=np.complex128)
    out[0] = ec0
    return out
  u = np.zeros(total_sz, dtype=np.complex128)
  for i in range(1, total_sz):
    u[i] = a[i]
  acc = np.zeros(total_sz, dtype=np.complex128)
  acc[0] = 1.0 + 0.0j
  upow = np.zeros(total_sz, dtype=np.complex128)
  upow[0] = 1.0 + 0.0j
  unext = np.empty(total_sz, dtype=np.complex128)
  fact = 1.0
  for m in range(1, max_tot + 1):
    _cjet_mul_into(upow, u, exps_tab, bounds, strides, n_dv, total_sz, unext)
    fact *= float(m)
    any_nz = False
    for i in range(total_sz):
      upow[i] = unext[i]
      if unext[i] != 0.0:
        acc[i] += unext[i] / fact
        any_nz = True
    if not any_nz:
      break
  for i in range(total_sz):
    acc[i] *= ec0
  return acc


@njit(cache=True)
def _cjet_det(
    mat: np.ndarray, n: int, exps_tab: np.ndarray, bounds: np.ndarray,
    strides: np.ndarray, n_dv: int, total_sz: int, max_tot: int,
) -> np.ndarray:
  a = mat.copy()
  det = np.zeros(total_sz, dtype=np.complex128)
  det[0] = 1.0 + 0.0j
  tmp = np.empty(total_sz, dtype=np.complex128)
  fac = np.empty(total_sz, dtype=np.complex128)
  for col in range(n):
    piv = col
    best_a = abs(a[col, col, 0])
    for r in range(col + 1, n):
      va = abs(a[r, col, 0])
      if va > best_a:
        best_a = va
        piv = r
    if piv != col:
      for c in range(n):
        for i in range(total_sz):
          t_v = a[col, c, i]
          a[col, c, i] = a[piv, c, i]
          a[piv, c, i] = t_v
      for i in range(total_sz):
        det[i] = -det[i]
    _cjet_mul_into(det, a[col, col], exps_tab, bounds, strides, n_dv, total_sz, tmp)
    for i in range(total_sz):
      det[i] = tmp[i]
    inv_p = _cjet_inv(a[col, col], exps_tab, bounds, strides, n_dv, total_sz, max_tot)
    for r in range(col + 1, n):
      _cjet_mul_into(a[r, col], inv_p, exps_tab, bounds, strides, n_dv, total_sz, fac)
      for c in range(col, n):
        _cjet_mul_into(fac, a[col, c], exps_tab, bounds, strides, n_dv, total_sz, tmp)
        for i in range(total_sz):
          a[r, c, i] -= tmp[i]
  return det

@njit(cache=True)
def _poly_list_to_cjet(
    n_dim: int, start: int, end: int, y_exps: np.ndarray, a_exps: np.ndarray, coeffs: np.ndarray,
    mul_col: int, y_vals: np.ndarray, diff_orders: np.ndarray,
    dv_idx: np.ndarray, bounds: np.ndarray, strides: np.ndarray, n_dv: int, total_sz: int,
) -> np.ndarray:
  out = np.zeros(total_sz, dtype=np.complex128)
  for t in range(start, end):
    c_val = coeffs[t]
    if mul_col >= 0:
      amf = a_exps[t, mul_col]
      if amf == 0:
        continue
      c_val *= float(amf)
    ok = True
    flat_i = 0
    for p in range(n_dv):
      e = y_exps[t, dv_idx[p]]
      if e > bounds[p]:
        ok = False
        break
      flat_i += e * strides[p]
    if not ok:
      continue
    rest = c_val
    for j in range(n_dim):
      if diff_orders[j] == 0:
        pw = y_exps[t, j]
        if pw > 0:
          rest *= y_vals[j] ** pw
    out[flat_i] += rest
  return out


@njit(cache=True)
def _eval_minkowski_h_jit(
    n_dim: int, d0_half: float, deform_lambda: float, nu_vals: np.ndarray,
    s_yexps: np.ndarray, s_aexps: np.ndarray, s_coeffs: np.ndarray,
    d_yexps: np.ndarray, d_aexps: np.ndarray, d_coeffs: np.ndarray,
    n_ptr: np.ndarray, n_yexps: np.ndarray, n_aexps: np.ndarray, n_coeffs: np.ndarray,
    y_vals: np.ndarray, diff_orders: np.ndarray, min_pow: int, max_pow: int, out: np.ndarray,
) -> None:
  L = max_pow - min_pow + 1
  for i in range(L):
    out[i] = 0.0 + 0.0j

  n_dv = 0
  dv_idx = np.empty(n_dim, dtype=np.int64)
  bounds = np.empty(n_dim, dtype=np.int64)
  strides = np.empty(n_dim, dtype=np.int64)
  for j in range(n_dim):
    if diff_orders[j] > 0:
      dv_idx[n_dv] = j
      bounds[n_dv] = diff_orders[j]
      n_dv += 1

  total_sz = 1
  max_tot = 0
  for p in range(n_dv - 1, -1, -1):
    strides[p] = total_sz
    total_sz *= bounds[p] + 1
    max_tot += bounds[p]

  exps_tab = np.empty((total_sz, max(1, n_dv)), dtype=np.int64)
  for idx in range(total_sz):
    rem = idx
    for p in range(n_dv):
      exps_tab[idx, p] = rem // strides[p]
      rem = rem % strides[p]

  n_d = len(d_coeffs)
  d_jet = _poly_list_to_cjet(n_dim, 0, n_d, d_yexps, d_aexps, d_coeffs, -1, y_vals, diff_orders, dv_idx, bounds, strides, n_dv, total_sz)
  d_inv = _cjet_inv(d_jet, exps_tab, bounds, strides, n_dv, total_sz, max_tot)
  d_inv2 = np.empty(total_sz, dtype=np.complex128)
  _cjet_mul_into(d_inv, d_inv, exps_tab, bounds, strides, n_dv, total_sz, d_inv2)

  n_jets = np.empty((n_dim, total_sz), dtype=np.complex128)
  eta_jets = np.empty((n_dim, total_sz), dtype=np.complex128)
  for e in range(n_dim):
    nj = _poly_list_to_cjet(n_dim, n_ptr[e], n_ptr[e + 1], n_yexps, n_aexps, n_coeffs, -1, y_vals, diff_orders, dv_idx, bounds, strides, n_dv, total_sz)
    for i in range(total_sz):
      n_jets[e, i] = nj[i]
    _cjet_mul_into(nj, d_inv, exps_tab, bounds, strides, n_dv, total_sz, eta_jets[e])

  jac_mat = np.empty((n_dim, n_dim, total_sz), dtype=np.complex128)
  t1 = np.empty(total_sz, dtype=np.complex128)
  t2 = np.empty(total_sz, dtype=np.complex128)
  for e in range(n_dim):
    for f in range(n_dim):
      dfd = _poly_list_to_cjet(n_dim, 0, n_d, d_yexps, d_aexps, d_coeffs, f, y_vals, diff_orders, dv_idx, bounds, strides, n_dv, total_sz)
      dfne = _poly_list_to_cjet(n_dim, n_ptr[e], n_ptr[e + 1], n_yexps, n_aexps, n_coeffs, f, y_vals, diff_orders, dv_idx, bounds, strides, n_dv, total_sz)
      _cjet_mul_into(dfne, d_jet, exps_tab, bounds, strides, n_dv, total_sz, t1)
      _cjet_mul_into(n_jets[e], dfd, exps_tab, bounds, strides, n_dv, total_sz, t2)
      for i in range(total_sz):
        t1[i] = t1[i] - t2[i]
      _cjet_mul_into(t1, d_inv2, exps_tab, bounds, strides, n_dv, total_sz, jac_mat[e, f])
      for i in range(total_sz):
        jac_mat[e, f, i] *= (-1.0j * deform_lambda)
      if e == f:
        jac_mat[e, f, 0] += 1.0

  nu_eta = np.zeros(total_sz, dtype=np.complex128)
  for e in range(n_dim):
    sc = -1.0j * deform_lambda * nu_vals[e]
    for i in range(total_sz):
      nu_eta[i] += sc * eta_jets[e, i]
  exp_nu = _cjet_exp(nu_eta, exps_tab, bounds, strides, n_dv, total_sz, max_tot)
  det_j = _cjet_det(jac_mat, n_dim, exps_tab, bounds, strides, n_dv, total_sz, max_tot)
  j_jet = np.empty(total_sz, dtype=np.complex128)
  _cjet_mul_into(exp_nu, det_j, exps_tab, bounds, strides, n_dv, total_sz, j_jet)
  g_jet = np.zeros(total_sz, dtype=np.complex128)
  ph = np.empty(total_sz, dtype=np.complex128)
  n_s = len(s_coeffs)
  for t in range(n_s):
    ok = True
    flat_i = 0
    for p in range(n_dv):
      e = s_yexps[t, dv_idx[p]]
      if e > bounds[p]:
        ok = False
        break
      flat_i += e * strides[p]
    if not ok:
      continue
    rest = s_coeffs[t]
    for j in range(n_dim):
      if diff_orders[j] == 0:
        pw = s_yexps[t, j]
        if pw > 0:
          rest *= y_vals[j] ** pw
    if rest == 0.0:
      continue
    for i in range(total_sz):
      ph[i] = 0.0 + 0.0j
    for e in range(n_dim):
      ame = s_aexps[t, e]
      if ame != 0:
        sc = -1.0j * deform_lambda * float(ame)
        for i in range(total_sz):
          ph[i] += sc * eta_jets[e, i]
    ep_ph = _cjet_exp(ph, exps_tab, bounds, strides, n_dv, total_sz, max_tot)
    for i in range(total_sz):
      t1[i] = 0.0 + 0.0j
    t1[flat_i] = complex(rest, 0.0)
    _cjet_mul_into(t1, ep_ph, exps_tab, bounds, strides, n_dv, total_sz, t2)
    for i in range(total_sz):
      g_jet[i] += t2[i]

  g0 = g_jet[0]
  ln_g0 = np.log(g0)
  g0_base = np.exp((-d0_half) * ln_g0)
  base_eps = np.zeros(L, dtype=np.complex128)
  cur_b = g0_base
  base_eps[-min_pow] = cur_b
  for m in range(1, max_pow + 1):
    cur_b = cur_b * ln_g0 / float(m)
    base_eps[m - min_pow] = cur_b

  if n_dv == 0:
    j0 = j_jet[0]
    for i in range(L):
      out[i] = j0 * base_eps[i]
    return

  inv_g0 = 1.0 / g0
  u_jet = np.zeros(total_sz, dtype=np.complex128)
  for i in range(1, total_sz):
    u_jet[i] = g_jet[i] * inv_g0
  g_pow_tay = np.zeros((total_sz, L), dtype=np.complex128)
  for i in range(L):
    g_pow_tay[0, i] = base_eps[i]
  u_pow = np.zeros(total_sz, dtype=np.complex128)
  u_pow[0] = 1.0 + 0.0j
  u_next = np.empty(total_sz, dtype=np.complex128)
  binom_eps = np.zeros(L, dtype=np.complex128)
  binom_eps[-min_pow] = 1.0 + 0.0j
  fac_m = np.zeros(L, dtype=np.complex128)
  next_b = np.empty(L, dtype=np.complex128)
  term_eps = np.empty(L, dtype=np.complex128)

  for m in range(1, max_tot + 1):
    _cjet_mul_into(u_pow, u_jet, exps_tab, bounds, strides, n_dv, total_sz, u_next)
    any_nz = False
    for i in range(total_sz):
      u_pow[i] = u_next[i]
      if u_next[i] != 0.0:
        any_nz = True
    if not any_nz:
      break
    for i in range(L):
      fac_m[i] = 0.0 + 0.0j
    fac_m[-min_pow] = (-d0_half - float(m - 1)) / float(m)
    if 1 <= max_pow:
      fac_m[1 - min_pow] = 1.0 / float(m)
    _cser_mul_into(binom_eps, fac_m, min_pow, max_pow, next_b)
    for i in range(L):
      binom_eps[i] = next_b[i]
    _cser_mul_into(base_eps, binom_eps, min_pow, max_pow, term_eps)
    for se in range(total_sz):
      cu = u_pow[se]
      if cu != 0.0:
        for i in range(L):
          g_pow_tay[se, i] += cu * term_eps[i]

  target_flat = total_sz - 1
  for kj in range(total_sz):
    vj = j_jet[kj]
    if vj == 0.0:
      continue
    ok = True
    rem_flat = 0
    for p in range(n_dv):
      rp = exps_tab[target_flat, p] - exps_tab[kj, p]
      if rp < 0:
        ok = False
        break
      rem_flat += rp * strides[p]
    if ok:
      for i in range(L):
        out[i] += vj * g_pow_tay[rem_flat, i]

@njit(cache=True)
def integrate_tropical_cone_minkowski_jit(
    n_dim: int, d0_half: float, deform_lambda: float, nu_vals: np.ndarray,
    s_yexps: np.ndarray, s_aexps: np.ndarray, s_coeffs: np.ndarray,
    d_yexps: np.ndarray, d_aexps: np.ndarray, d_coeffs: np.ndarray,
    n_ptr: np.ndarray, n_yexps: np.ndarray, n_aexps: np.ndarray, n_coeffs: np.ndarray,
    a_exps: np.ndarray, b_exps: np.ndarray,
    nodes: np.ndarray, weights: np.ndarray, min_pow: int, max_pow: int,
) -> np.ndarray:
  """Native LLVM bottom-up tensor contraction for Minkowskian +i0^+ deformed cones."""
  L = max_pow - min_pow + 1
  n_quad = len(nodes)
  n_choices = np.empty(n_dim, dtype=np.int64)
  n_total = 1
  for j in range(n_dim):
    nc = n_quad if a_exps[j] > 0 else n_quad + (-a_exps[j] + 1)
    n_choices[j] = nc
    n_total *= nc

  buf = np.zeros((n_total, L), dtype=np.complex128)
  y_vals = np.empty(n_dim, dtype=np.float64)
  diff_orders = np.empty(n_dim, dtype=np.int64)
  strides = np.empty(n_dim, dtype=np.int64)
  st = 1
  for j in range(n_dim - 1, -1, -1):
    strides[j] = st
    st *= n_choices[j]

  for idx in range(n_total):
    rem = idx
    for j in range(n_dim):
      c = rem // strides[j]
      rem = rem % strides[j]
      if c < n_quad:
        y_vals[j] = nodes[c]
        diff_orders[j] = 0
      else:
        y_vals[j] = 0.0
        diff_orders[j] = c - n_quad
    _eval_minkowski_h_jit(
        n_dim, d0_half, deform_lambda, nu_vals,
        s_yexps, s_aexps, s_coeffs, d_yexps, d_aexps, d_coeffs,
        n_ptr, n_yexps, n_aexps, n_coeffs,
        y_vals, diff_orders, min_pow, max_pow, buf[idx],
    )

  cur_len = n_total
  quad_w_r = np.empty(L, dtype=np.float64)
  quad_w = np.empty((n_quad, L), dtype=np.complex128)
  tmp_s = np.empty(L, dtype=np.complex128)
  diff_ser = np.empty(L, dtype=np.complex128)
  acc = np.empty(L, dtype=np.complex128)
  inv_p_r = np.empty(L, dtype=np.float64)

  for ax in range(n_dim - 1, -1, -1):
    a_j = a_exps[ax]
    b_j = b_exps[ax]
    nc = n_choices[ax]
    n_outer = cur_len // nc

    for q in range(n_quad):
      yq = nodes[q]
      _eval_y_beps_real(yq, b_j, min_pow, max_pow, quad_w_r)
      sc = weights[q] * (yq ** (a_j - 1))
      for i in range(L):
        quad_w[q, i] = complex(quad_w_r[i] * sc, 0.0)

    if a_j > 0:
      for b_i in range(n_outer):
        base = b_i * nc
        for i in range(L):
          acc[i] = 0.0 + 0.0j
        for q in range(n_quad):
          _cser_mul_into(buf[base + q], quad_w[q], min_pow, max_pow, tmp_s)
          for i in range(L):
            acc[i] += tmp_s[i]
        for i in range(L):
          buf[b_i, i] = acc[i]
    else:
      k_sub = -a_j
      inv_poles = np.empty((k_sub + 1, L), dtype=np.complex128)
      for k in range(k_sub + 1):
        _eval_div_linear_real(a_j + k, b_j, min_pow, max_pow, inv_p_r)
        for i in range(L):
          inv_poles[k, i] = complex(inv_p_r[i], 0.0)

      for b_i in range(n_outer):
        base = b_i * nc
        for i in range(L):
          acc[i] = 0.0 + 0.0j
        for k in range(k_sub + 1):
          _cser_mul_into(buf[base + n_quad + k], inv_poles[k], min_pow, max_pow, tmp_s)
          for i in range(L):
            acc[i] += tmp_s[i]
        for q in range(n_quad):
          yq = nodes[q]
          for i in range(L):
            diff_ser[i] = buf[base + q, i]
          y_pow = 1.0
          for k in range(k_sub + 1):
            for i in range(L):
              diff_ser[i] -= y_pow * buf[base + n_quad + k, i]
            y_pow *= yq
          _cser_mul_into(diff_ser, quad_w[q], min_pow, max_pow, tmp_s)
          for i in range(L):
            acc[i] += tmp_s[i]
        for i in range(L):
          buf[b_i, i] = acc[i]

    cur_len = n_outer

  out = np.empty(L, dtype=np.complex128)
  for i in range(L):
    out[i] = buf[0, i]
  return out

@njit(cache=True)
def _wide_hash(row: np.ndarray, M: np.int64) -> np.uint64:
  h = np.uint64(14695981039346656037)
  for i in range(M):
    h ^= np.uint64(row[i])
    h *= np.uint64(1099511628211)
  return h


@njit(cache=True)
def _wide_lt(states: np.ndarray, sums: np.ndarray, a_id: np.int64, b_id: np.int64, M: np.int64) -> bool:
  if sums[a_id] != sums[b_id]:
    return sums[a_id] < sums[b_id]
  for i in range(M):
    va = states[a_id, i]
    vb = states[b_id, i]
    if va != vb:
      return va < vb
  return False


@njit(cache=True)
def _wide_heap_push(heap_ids: np.ndarray, h_len: np.int64, sid: np.int64, states: np.ndarray, sums: np.ndarray, M: np.int64) -> tuple:
  if h_len >= len(heap_ids):
    nh = np.empty(len(heap_ids) * 2, dtype=np.int64)
    nh[:h_len] = heap_ids[:h_len]
    heap_ids = nh
  idx = h_len
  heap_ids[idx] = sid
  h_len += 1
  while idx > 0:
    par = (idx - 1) >> 1
    if _wide_lt(states, sums, heap_ids[par], heap_ids[idx], M):
      heap_ids[par], heap_ids[idx] = heap_ids[idx], heap_ids[par]
      idx = par
    else:
      break
  return heap_ids, h_len


@njit(cache=True)
def _wide_heap_pop(heap_ids: np.ndarray, h_len: np.int64, states: np.ndarray, sums: np.ndarray, M: np.int64) -> tuple:
  top = heap_ids[0]
  h_len -= 1
  if h_len > 0:
    heap_ids[0] = heap_ids[h_len]
    idx = np.int64(0)
    while True:
      l = (idx << 1) + 1
      r = l + 1
      largest = idx
      if l < h_len and _wide_lt(states, sums, heap_ids[largest], heap_ids[l], M):
        largest = l
      if r < h_len and _wide_lt(states, sums, heap_ids[largest], heap_ids[r], M):
        largest = r
      if largest == idx:
        break
      heap_ids[idx], heap_ids[largest] = heap_ids[largest], heap_ids[idx]
      idx = largest
  return top, h_len

@njit(cache=True)
def pass1_heap_peel_wide_modp_jit(
    init_m: np.ndarray,
    n_circ: np.int64,
    sub_masks: np.ndarray,
    bc_masks: np.ndarray,
    is_affine: np.ndarray,
    circ_lens: np.ndarray,
    circ_indices: np.ndarray,
    circ_step_coeffs: np.ndarray,
    p: np.int64,
) -> tuple:
  """Native M <= 64 DAG topological max-heap Pass 1 peeling mod 61-bit p."""
  M = len(init_m)
  s_cap = np.int64(8192)
  states = np.zeros((s_cap, M), dtype=np.uint8)
  sums = np.zeros(s_cap, dtype=np.int64)
  vals = np.zeros(s_cap, dtype=np.int64)
  n_states = np.int64(1)

  s0 = np.int64(0)
  for i in range(M):
    states[0, i] = init_m[i]
    s0 += np.int64(init_m[i])
  sums[0] = s0
  vals[0] = np.int64(1)

  ht_cap = np.int64(16384)
  ht_slots = np.full(ht_cap, -1, dtype=np.int64)
  ht_mask = np.int64(ht_cap - 1)
  h0 = np.int64(_wide_hash(states[0], M)) & ht_mask
  ht_slots[h0] = 0

  heap_ids = np.empty(8192, dtype=np.int64)
  heap_ids[0] = 0
  h_len = np.int64(1)

  leaf_ids = np.empty(4096, dtype=np.int64)
  n_leaves = np.int64(0)
  cand = np.empty(M, dtype=np.uint8)
  one_u64 = np.uint64(1)

  while h_len > 0:
    sid, h_len = _wide_heap_pop(heap_ids, h_len, states, sums, M)
    coeff = vals[sid]
    vals[sid] = 0
    if coeff == 0:
      continue

    supp_mask = np.uint64(0)
    for i in range(M):
      if states[sid, i] != 0:
        supp_mask |= one_u64 << np.uint64(i)

    matched_c = np.int64(-1)
    for c in range(n_circ):
      if is_affine[c] != 0:
        if (supp_mask & sub_masks[c]) == sub_masks[c]:
          matched_c = c
          break
      else:
        if (supp_mask & bc_masks[c]) == bc_masks[c]:
          matched_c = c
          break

    if matched_c < 0:
      vals[sid] = coeff
      if n_leaves >= len(leaf_ids):
        nl = np.empty(len(leaf_ids) * 2, dtype=np.int64)
        nl[:n_leaves] = leaf_ids[:n_leaves]
        leaf_ids = nl
      leaf_ids[n_leaves] = sid
      n_leaves += 1
      continue

    c = matched_c
    clen = circ_lens[c]
    n_branches = clen if is_affine[c] != 0 else clen - 1
    i_max = circ_indices[c, clen - 1]
    cur_sum = sums[sid]

    for k in range(n_branches):
      step_v = mulmod_61(coeff, circ_step_coeffs[c, k], p)
      if step_v == 0:
        continue
      for i in range(M):
        cand[i] = states[sid, i]
      idx_i = circ_indices[c, k]
      cand[idx_i] -= 1
      if is_affine[c] != 0:
        new_sum = cur_sum - 1
      else:
        cand[i_max] += 1
        new_sum = cur_sum

      if n_states * 10 >= ht_cap * 6:
        ht_cap *= 2
        ht_slots = np.full(ht_cap, -1, dtype=np.int64)
        ht_mask = np.int64(ht_cap - 1)
        for old_s in range(n_states):
          hs = np.int64(_wide_hash(states[old_s], M)) & ht_mask
          while ht_slots[hs] >= 0:
            hs = (hs + 1) & ht_mask
          ht_slots[hs] = old_s

      hs = np.int64(_wide_hash(cand, M)) & ht_mask
      found = np.int64(-1)
      while ht_slots[hs] >= 0:
        cand_id = ht_slots[hs]
        eq = True
        for i in range(M):
          if states[cand_id, i] != cand[i]:
            eq = False
            break
        if eq:
          found = cand_id
          break
        hs = (hs + 1) & ht_mask

      if found >= 0:
        nv = vals[found] + step_v
        if nv >= p:
          nv -= p
        vals[found] = nv
      else:
        if n_states >= s_cap:
          s_cap *= 2
          ns = np.zeros((s_cap, M), dtype=np.uint8)
          ns[:n_states] = states[:n_states]
          states = ns
          nsm = np.zeros(s_cap, dtype=np.int64)
          nsm[:n_states] = sums[:n_states]
          sums = nsm
          nv_arr = np.zeros(s_cap, dtype=np.int64)
          nv_arr[:n_states] = vals[:n_states]
          vals = nv_arr
        new_id = n_states
        n_states += 1
        for i in range(M):
          states[new_id, i] = cand[i]
        sums[new_id] = new_sum
        vals[new_id] = step_v
        ht_slots[hs] = new_id
        heap_ids, h_len = _wide_heap_push(heap_ids, h_len, new_id, states, sums, M)

  out_states = np.empty((n_leaves, M), dtype=np.uint8)
  out_vals = np.empty(n_leaves, dtype=np.int64)
  for i in range(n_leaves):
    lid = leaf_ids[i]
    out_states[i] = states[lid]
    out_vals[i] = vals[lid]
  return out_states, out_vals



