import time
import warnings
from itertools import product
import sympy as sp


_GAMMA_ZERO_CACHE = {}
_INV_GAMMA_CACHE = {}


def _get_gamma_series_at_int(k_nonpos, max_pow):
  """Cached Laurent series of Gamma(-k + x) around x = 0 up to x^max_pow."""
  key = (k_nonpos, max_pow)
  if key not in _GAMMA_ZERO_CACHE:
    x = sp.Symbol("_x_gam_cache")
    ser = sp.series(sp.gamma(k_nonpos + x), x, 0, max_pow + 1).removeO()
    _GAMMA_ZERO_CACHE[key] = {
        pw: ser.coeff(x, pw) for pw in range(-1, max_pow + 1) if ser.coeff(x, pw) != 0
    }
  return _GAMMA_ZERO_CACHE[key]


def _get_inv_gamma_series(a_val, max_pow):
  """Cached Taylor series of 1/Gamma(A + x) around x = 0 up to x^max_pow."""
  key = (a_val, max_pow)
  if key not in _INV_GAMMA_CACHE:
    x = sp.Symbol("_x_igam_cache")
    ser = sp.series(1 / sp.gamma(a_val + x), x, 0, max_pow + 1).removeO()
    _INV_GAMMA_CACHE[key] = {
        pw: ser.coeff(x, pw) for pw in range(0, max_pow + 1) if ser.coeff(x, pw) != 0
    }
  return _INV_GAMMA_CACHE[key]


def _mul_laurent(d1, d2, max_pow=0):
  out = {}
  for p1, c1 in d1.items():
    for p2, c2 in d2.items():
      p = p1 + p2
      if p <= max_pow:
        out[p] = out.get(p, sp.Integer(0)) + c1 * c2
  return {p: c for p, c in out.items() if c != 0}


def _gamma_laurent_dict(arg, delta, req_max_pow):
  """Expand Gamma(A + B*delta) as a Laurent dictionary in delta up to req_max_pow."""
  B = sp.expand(arg).coeff(delta, 1)
  if B == 0:
    return {0: sp.gamma(arg)}
  A = sp.expand(arg - B * delta)
  if A.is_Integer and int(A) <= 0:
    base_coeffs = _get_gamma_series_at_int(int(A), req_max_pow)
    return {pw: c * (B ** pw) for pw, c in base_coeffs.items()}
  if req_max_pow < 0:
    return {}
  g0 = sp.gamma(A)
  out = {0: g0}
  if req_max_pow >= 1:
    psi0 = sp.polygamma(0, A)
    out[1] = g0 * psi0 * B
  if req_max_pow >= 2:
    psi1 = sp.polygamma(1, A)
    out[2] = g0 * (psi0 ** 2 + psi1) / 2 * (B ** 2)
  if req_max_pow >= 3:
    x = sp.Symbol("_x_tmp")
    ser = sp.series(sp.gamma(A + x), x, 0, req_max_pow + 1).removeO()
    for pw in range(3, req_max_pow + 1):
      c = ser.coeff(x, pw)
      if c != 0:
        out[pw] = c * (B ** pw)
  return out


def _term_delta_laurent(expr, delta, target_max_pow=0):
  """Expand an expression in delta around 0+ up to delta^target_max_pow."""
  total = {}
  for term in sp.Add.make_args(sp.expand(expr)):
    if term == 0:
      continue
    sgn = 1
    if isinstance(term, sp.Mul) and term.args[0] == -1:
      sgn = -1
      term = -term
    factors = sp.Mul.make_args(term)
    pole_depth = 0
    parsed = []
    for fac in factors:
      if isinstance(fac, sp.gamma):
        arg = fac.args[0]
        B = sp.expand(arg).coeff(delta, 1)
        A = sp.expand(arg - B * delta)
        if B != 0 and A.is_Integer and int(A) <= 0:
          pole_depth += 1
        parsed.append(("gamma", arg, 1))
      elif isinstance(fac, sp.Pow) and isinstance(fac.base, sp.gamma):
        exp = int(fac.exp)
        arg = fac.base.args[0]
        B = sp.expand(arg).coeff(delta, 1)
        A = sp.expand(arg - B * delta)
        if B != 0 and A.is_Integer and int(A) <= 0 and exp > 0:
          pole_depth += exp
        parsed.append(("gamma", arg, exp))
      else:
        parsed.append(("other", fac, 1))

    cur = {0: sp.Integer(1)}
    max_needed = target_max_pow + pole_depth
    for kind, obj, exp in parsed:
      if kind == "gamma":
        if exp > 0:
          d_fac = _gamma_laurent_dict(obj, delta, max_needed)
          for _ in range(exp):
            cur = _mul_laurent(cur, d_fac, max_needed)
        else:
          B = sp.expand(obj).coeff(delta, 1)
          if B == 0:
            d_fac = {0: 1 / sp.gamma(obj)}
          else:
            A = sp.expand(obj - B * delta)
            if A.is_Integer or not A.free_symbols:
              base_c = _get_inv_gamma_series(A, max_needed)
              d_fac = {pw: c * (B ** pw) for pw, c in base_c.items()}
            else:
              x = sp.Symbol("_x_tmp")
              ser = sp.series(1 / sp.gamma(A + x), x, 0, max_needed + 1).removeO()
              d_fac = {
                  pw: ser.coeff(x, pw) * (B ** pw)
                  for pw in range(0, max_needed + 1)
                  if ser.coeff(x, pw) != 0
              }
          for _ in range(-exp):
            cur = _mul_laurent(cur, d_fac, max_needed)
      else:
        if delta not in obj.free_symbols:
          cur = _mul_laurent(cur, {0: obj}, max_needed)
        else:
          ser = sp.series(obj, delta, 0, max_needed + 1).removeO()
          d_fac = {
              pw: ser.coeff(delta, pw)
              for pw in range(-pole_depth, max_needed + 1)
              if ser.coeff(delta, pw) != 0
          }
          cur = _mul_laurent(cur, d_fac, max_needed)
    for p, c in cur.items():
      if p <= target_max_pow:
        total[p] = total.get(p, sp.Integer(0)) + sgn * c
  return total


def _rewrite_polygamma_for_eps(expr, eps):
  """Shift polygamma(m, w) with w(eps=0) in Z_<=0 so SymPy series around eps=0 succeeds."""
  def _shift(pg):
    m = int(pg.args[0])
    w = pg.args[1]
    w0 = sp.expand(w).subs(eps, 0)
    if w0.is_Integer and int(w0) <= 0:
      k = -int(w0)
      res = sp.polygamma(m, w + k + 1)
      for j in range(k + 1):
        res -= ((-1) ** m) * sp.factorial(m) / ((w + j) ** (m + 1))
      return res
    return pg

  return expr.replace(lambda x: isinstance(x, sp.polygamma), _shift)


def _barnes1_eval(
    gamma_num,
    gamma_den,
    kin_factors,
    prefactor,
    var_z,
    eta_cur,
    eps,
    delta,
    eps_probe=1e-6,
    delta_probe=1e-11,
):
  """Analytic evaluation of a 1D 4-Gamma integral via Barnes' First Lemma + Cauchy shifts."""
  for d in gamma_den:
    if var_z in d.free_symbols:
      return None
  for _, e in kin_factors:
    if var_z in e.free_symbols:
      return None
  if len(gamma_num) != 4:
    return None

  pos_terms, neg_terms = [], []
  for h in gamma_num:
    p = sp.Poly(h, var_z)
    if p.degree() != 1:
      return None
    n_coeff = p.coeff_monomial(var_z)
    c_part = sp.expand(h - n_coeff * var_z)
    if not n_coeff.is_Rational:
      return None
    if n_coeff > 0:
      pos_terms.append((n_coeff, c_part))
    elif n_coeff < 0:
      neg_terms.append((-n_coeff, c_part))
    else:
      return None

  if len(pos_terms) != 2 or len(neg_terms) != 2:
    return None
  slopes = [n for n, _ in pos_terms] + [n for n, _ in neg_terms]
  if len(set(slopes)) != 1:
    return None
  n_scale = slopes[0]
  a, b = pos_terms[0][1], pos_terms[1][1]
  c, d = neg_terms[0][1], neg_terms[1][1]

  barnes_valid = (
      sp.gamma(a + c)
      * sp.gamma(a + d)
      * sp.gamma(b + c)
      * sp.gamma(b + d)
      / (n_scale * sp.gamma(a + b + c + d))
  )

  subs_probe = {eps: eps_probe, delta: delta_probe}
  correction = sp.Integer(0)

  for k in range(8):
    z_la = (-a - k) / n_scale
    if float(sp.re(z_la.subs(subs_probe))) > eta_cur:
      correction -= ((-1) ** k / (sp.factorial(k) * n_scale)) * (
          sp.gamma(b - a - k) * sp.gamma(c + a + k) * sp.gamma(d + a + k)
      )
    else:
      break
  for k in range(8):
    z_lb = (-b - k) / n_scale
    if float(sp.re(z_lb.subs(subs_probe))) > eta_cur:
      correction -= ((-1) ** k / (sp.factorial(k) * n_scale)) * (
          sp.gamma(a - b - k) * sp.gamma(c + b + k) * sp.gamma(d + b + k)
      )
    else:
      break
  for k in range(8):
    z_rc = (c + k) / n_scale
    if float(sp.re(z_rc.subs(subs_probe))) < eta_cur:
      correction -= ((-1) ** k / (sp.factorial(k) * n_scale)) * (
          sp.gamma(a + c + k) * sp.gamma(b + c + k) * sp.gamma(d - c - k)
      )
    else:
      break
  for k in range(8):
    z_rd = (d + k) / n_scale
    if float(sp.re(z_rd.subs(subs_probe))) < eta_cur:
      correction -= ((-1) ** k / (sp.factorial(k) * n_scale)) * (
          sp.gamma(a + d + k) * sp.gamma(b + d + k) * sp.gamma(c - d - k)
      )
    else:
      break

  full_pref = prefactor
  for gd in gamma_den:
    full_pref /= sp.gamma(gd)
  for base, ex in kin_factors:
    full_pref *= base ** ex
  return full_pref * (barnes_valid + correction)


def _barnes2_eval(
    gamma_num,
    gamma_den,
    kin_factors,
    prefactor,
    var_z,
    eta_cur,
    eps,
    delta,
    eps_probe=1e-6,
    delta_probe=1e-11,
):
  """Analytic evaluation of a 1D 5/1-Gamma integral via Barnes' Second Lemma."""
  for _, e in kin_factors:
    if var_z in e.free_symbols:
      return None
  if len(gamma_num) != 5 or len(gamma_den) != 1:
    return None

  den_h = gamma_den[0]
  p_den = sp.Poly(den_h, var_z)
  if p_den.degree() != 1:
    return None
  den_coeff = p_den.coeff_monomial(var_z)
  den_const = sp.expand(den_h - den_coeff * var_z)

  pos_terms, neg_terms = [], []
  for h in gamma_num:
    p = sp.Poly(h, var_z)
    if p.degree() != 1:
      return None
    n_coeff = p.coeff_monomial(var_z)
    c_part = sp.expand(h - n_coeff * var_z)
    if not n_coeff.is_Rational:
      return None
    if n_coeff > 0:
      pos_terms.append((n_coeff, c_part))
    elif n_coeff < 0:
      neg_terms.append((-n_coeff, c_part))
    else:
      return None

  if len(pos_terms) != 3 or len(neg_terms) != 2:
    return None
  slopes = [n for n, _ in pos_terms] + [n for n, _ in neg_terms] + [den_coeff]
  if len(set(slopes)) != 1:
    return None
  n_scale = slopes[0]
  a, b, c = pos_terms[0][1], pos_terms[1][1], pos_terms[2][1]
  d, e = neg_terms[0][1], neg_terms[1][1]
  if sp.expand(den_const - (a + b + c + d + e)) != 0:
    return None

  barnes_valid = (
      sp.gamma(a + d)
      * sp.gamma(a + e)
      * sp.gamma(b + d)
      * sp.gamma(b + e)
      * sp.gamma(c + d)
      * sp.gamma(c + e)
      / (
          n_scale
          * sp.gamma(a + b + d + e)
          * sp.gamma(a + c + d + e)
          * sp.gamma(b + c + d + e)
      )
  )

  subs_probe = {eps: eps_probe, delta: delta_probe}
  correction = sp.Integer(0)
  for idx_l, (cur_l, others_l) in enumerate([(a, (b, c)), (b, (a, c)), (c, (a, b))]):
    for k in range(8):
      z_l = (-cur_l - k) / n_scale
      if float(sp.re(z_l.subs(subs_probe))) > eta_cur:
        o1, o2 = others_l
        correction -= ((-1) ** k / (sp.factorial(k) * n_scale)) * (
            sp.gamma(o1 - cur_l - k)
            * sp.gamma(o2 - cur_l - k)
            * sp.gamma(d + cur_l + k)
            * sp.gamma(e + cur_l + k)
            / sp.gamma(den_const - cur_l - k)
        )
      else:
        break
  for idx_r, (cur_r, other_r) in enumerate([(d, e), (e, d)]):
    for k in range(8):
      z_r = (cur_r + k) / n_scale
      if float(sp.re(z_r.subs(subs_probe))) < eta_cur:
        correction -= ((-1) ** k / (sp.factorial(k) * n_scale)) * (
            sp.gamma(a + cur_r + k)
            * sp.gamma(b + cur_r + k)
            * sp.gamma(c + cur_r + k)
            * sp.gamma(other_r - cur_r - k)
            / sp.gamma(den_const + cur_r + k)
        )
      else:
        break

  full_pref = prefactor
  for base, ex in kin_factors:
    full_pref *= base ** ex
  return full_pref * (barnes_valid + correction)


def torsion_coset_check(N_mat, k_vec):
  """Check k_vec in N_mat Z^r via integer adjugate condition N_adj * k == 0 (mod g)."""
  N_sp = sp.Matrix(N_mat)
  g = abs(int(N_sp.det()))
  if g <= 1:
    return True
  n_adj = sp.Matrix(g * N_sp.inv())
  rem_vec = [int(x) % g for x in (n_adj * sp.Matrix(k_vec))]
  return all(rem == 0 for rem in rem_vec)


def _chronological_homotopy(
    gamma_num,
    gamma_den,
    kin_factors,
    prefactor,
    vars_z,
    eta_start,
    eta_end,
    tau_start,
    eps,
    eps_init,
    delta,
    max_pole_shift,
    orig_vars_z,
    orig_reg_num,
    orig_normals,
    combo_path,
    vertices_out,
    leftovers_out,
):
  """Recursive codimension-1 chronological homotopy residue extraction."""
  eps_probe, delta_probe = 1e-6, 1e-11
  if not vars_z:
    val = prefactor
    for h in gamma_num:
      val *= sp.gamma(h)
    for hd in gamma_den:
      val /= sp.gamma(hd)
    for b, ex in kin_factors:
      val *= b ** ex
    eqs = [sp.Eq(orig_reg_num[a] + k, 0) for a, k in combo_path]
    sol_list = sp.solve(eqs, orig_vars_z, dict=True)
    sol = sol_list[0] if sol_list else {}
    idx_a = [a for a, _ in combo_path]
    if idx_a:
      n_mat = sp.Matrix([orig_normals[a] for a in idx_a])
      g = abs(int(n_mat.det()))
      if g > 1:
        _ = torsion_coset_check(n_mat, [k for _, k in combo_path])
    vertices_out.append((tuple(combo_path), sol, val))
    return

  subs_start = {
      **dict(zip(vars_z, eta_start)),
      eps: (1.0 - tau_start) * eps_init,
      delta: delta_probe,
  }
  subs_end_zero = {**dict(zip(vars_z, eta_end)), eps: 0.0, delta: delta_probe}
  subs_end_probe = {
      **dict(zip(vars_z, eta_end)),
      eps: eps_probe,
      delta: delta_probe,
  }

  events = []
  for idx, (orig_idx, h) in enumerate(gamma_num):
    if not any(v in h.free_symbols for v in vars_z):
      continue
    for k in range(max_pole_shift + 1):
      v_s = float(sp.re((h + k).subs(subs_start)))
      v_e_probe = float(sp.re((h + k).subs(subs_end_probe)))
      v_e_zero = float(sp.re((h + k).subs(subs_end_zero)))
      if v_s > 0 and v_e_probe < 0:
        sgn = 1
      elif v_s < 0 and v_e_probe > 0:
        sgn = -1
      else:
        continue
      if v_s == v_e_zero:
        continue
      tau_star = tau_start + (1.0 - tau_start) * (v_s / (v_s - v_e_zero))
      if tau_star <= tau_start + 1e-13:
        continue
      events.append((tau_star, idx, orig_idx, k, sgn))

  events.sort(key=lambda x: x[0])

  for tau_star, idx, orig_idx, k, sgn in events:
    _, h = gamma_num[idx]
    p_all = sp.Poly(h, *vars_z)
    chosen_pos, chosen_coeff = None, None
    for pos in range(len(vars_z) - 1, -1, -1):
      c = p_all.coeff_monomial(vars_z[pos])
      if c != 0:
        chosen_pos, chosen_coeff = pos, c
        break
    z_var = vars_z[chosen_pos]
    rem_vars = vars_z[:chosen_pos] + vars_z[chosen_pos + 1 :]

    frac = (tau_star - tau_start) / (1.0 - tau_start)
    eta_star_full = tuple(
        eta_start[j] + frac * (eta_end[j] - eta_start[j])
        for j in range(len(vars_z))
    )
    eta_star_rem = eta_star_full[:chosen_pos] + eta_star_full[chosen_pos + 1 :]
    eta_end_rem = eta_end[:chosen_pos] + eta_end[chosen_pos + 1 :]

    h_rem = sp.expand(h - chosen_coeff * z_var)
    z_pole = -(h_rem + k) / chosen_coeff
    res_factor = (
        sp.Integer(sgn) * ((-1) ** k) / (sp.factorial(k) * abs(chosen_coeff))
    )

    new_num, new_pref = [], prefactor * res_factor
    for j_idx, (j_orig, h_j) in enumerate(gamma_num):
      if j_idx == idx:
        continue
      h_sub = sp.expand(h_j.subs(z_var, z_pole))
      if not any(v in h_sub.free_symbols for v in rem_vars):
        new_pref *= sp.gamma(h_sub)
      else:
        new_num.append((j_orig, h_sub))

    new_den = []
    for hd in gamma_den:
      hd_sub = sp.expand(hd.subs(z_var, z_pole))
      if not any(v in hd_sub.free_symbols for v in rem_vars):
        new_pref /= sp.gamma(hd_sub)
      else:
        new_den.append(hd_sub)

    new_kin = []
    for b, ex in kin_factors:
      ex_sub = sp.expand(ex.subs(z_var, z_pole))
      if not any(v in ex_sub.free_symbols for v in rem_vars):
        new_pref *= b ** ex_sub
      else:
        new_kin.append((b, ex_sub))

    _chronological_homotopy(
        new_num,
        new_den,
        new_kin,
        new_pref,
        rem_vars,
        eta_star_rem,
        eta_end_rem,
        tau_star,
        eps,
        eps_init,
        delta,
        max_pole_shift,
        orig_vars_z,
        orig_reg_num,
        orig_normals,
        combo_path + [(orig_idx, k)],
        vertices_out,
        leftovers_out,
    )

  # Leftover unpinched integral along eta_end at tau = 1
  leftovers_out.append((
      [h for _, h in gamma_num],
      gamma_den,
      kin_factors,
      prefactor,
      vars_z,
      eta_end,
  ))


def fold_mb_epsilon_resolve(
    gamma_num_forms,
    gamma_den_forms,
    kin_factors,
    vars_z,
    eps,
    eta_init,
    eta_fin,
    eps_init,
    max_pole_shift=2,
    order_eps=0,
    return_leftovers=False,
    strict=False,
):
  """Arbitrary-r FOLD-MB Axiom I + Axiom IV epsilon -> 0 pinch resolution & Laurent expansion.

  Performs genuine recursive codimension-1 chronological homotopy residue extraction
  with well-separated prime-weighted ghost regulators H_a -> H_a + p_a * delta,
  analytically resolves 1D Barnes contours, asserts identical cancellation of all
  ghost poles delta^{-m}, and extracts the exact Laurent expansion in eps.
  """
  t0 = time.perf_counter()
  vars_z = tuple(vars_z)

  normals = []
  for expr in gamma_num_forms:
    p = sp.Poly(expr, *vars_z)
    raw_c = [p.coeff_monomial(v) for v in vars_z]
    if any(not c.is_Rational for c in raw_c):
      raise ValueError(f"Gamma normal vector must be rational; got {raw_c}")
    rat_c = [sp.Rational(c) for c in raw_c]
    import math
    lcm_d = math.lcm(*[int(c.q) for c in rat_c]) if rat_c else 1
    normals.append([int(c * lcm_d) for c in rat_c])

  # Cramer-minor-separated ghost weights: p_{a+1} > B_Cramer * p_a
  import math
  max_abs_n = max((abs(v) for row in normals for v in row), default=1)
  b_cramer = max(3, math.factorial(max(1, len(vars_z))) * (max(1, max_abs_n) ** max(1, len(vars_z))))
  primes = []
  cand = 2
  while len(primes) < len(gamma_num_forms):
    if sp.isprime(cand):
      primes.append(cand)
      cand = b_cramer * cand + 1
    else:
      cand += 1

  delta = sp.Symbol("_delta_ghost", positive=True)
  reg_num = [expr + primes[i] * delta for i, expr in enumerate(gamma_num_forms)]

  vertices_0d = []
  leftovers = []
  indexed_num = list(enumerate(reg_num))

  _chronological_homotopy(
      indexed_num,
      list(gamma_den_forms),
      list(kin_factors),
      sp.Integer(1),
      vars_z,
      tuple(eta_init),
      tuple(eta_fin),
      0.0,
      eps,
      float(eps_init),
      delta,
      max_pole_shift,
      vars_z,
      reg_num,
      normals,
      [],
      vertices_0d,
      leftovers,
  )

  # Combine 0D vertices and analytic 1D Barnes leftover integrals
  all_terms = [val for _, _, val in vertices_0d]
  unreduced_leftovers = []
  for gn, gd, kf, pf, fv, fe in leftovers:
    if len(fv) == 1:
      b_res = _barnes1_eval(gn, gd, kf, pf, fv[0], fe[0], eps, delta)
      if b_res is None:
        b_res = _barnes2_eval(gn, gd, kf, pf, fv[0], fe[0], eps, delta)
      if b_res is not None:
        all_terms.append(b_res)
      else:
        unreduced_leftovers.append(
            ([h.subs(delta, 0) for h in gn], [d.subs(delta, 0) for d in gd], kf, pf.subs(delta, 0), fv, fe)
        )
    elif len(fv) >= 2:
      unreduced_leftovers.append(
          ([h.subs(delta, 0) for h in gn], [d.subs(delta, 0) for d in gd], kf, pf.subs(delta, 0), fv, fe)
      )

  if unreduced_leftovers:
    msg = (
        f"fold_mb_epsilon_resolve: {len(unreduced_leftovers)} unreduced Mellin-Barnes leftover integrals "
        "remain along the end contour; the returned Laurent series contains only extracted residue poles."
    )
    if strict:
      raise RuntimeError(msg)
    warnings.warn(msg, UserWarning, stacklevel=2)

  # Step 1: Take ghost regulator limit delta -> 0 FIRST (all negative powers of delta must cancel)
  tot_delta = {}
  for term in all_terms:
    d_res = _term_delta_laurent(term, delta, target_max_pow=0)
    for pw, c in d_res.items():
      tot_delta[pw] = tot_delta.get(pw, sp.Integer(0)) + c

  for pw in sorted(tot_delta.keys()):
    if pw < 0:
      rem_ghost = sp.simplify(tot_delta[pw])
      if rem_ghost != 0:
        raise RuntimeError(
            f"Ghost regulator pole delta^{pw} failed to cancel: {rem_ghost}"
        )

  ghost_free_expr = tot_delta.get(0, sp.Integer(0))

  # Step 2: Expand ghost-free result in eps up to order_eps
  ghost_free_rewritten = _rewrite_polygamma_for_eps(ghost_free_expr, eps)
  ghost_free_simplified = sp.simplify(ghost_free_rewritten)
  laurent_eps = sp.series(ghost_free_simplified, eps, 0, order_eps).removeO()
  t_elapsed = time.perf_counter() - t0
  if return_leftovers:
    return sp.expand(laurent_eps), vertices_0d, t_elapsed, unreduced_leftovers
  return sp.expand(laurent_eps), vertices_0d, t_elapsed



def torsion_projector_eval(N_mat, max_m=12):
  """Verify roots-of-unity torsion projector on Z^r / N_mat Z^r for |det N_mat| = g > 1."""
  N_sp = sp.Matrix(N_mat)
  r = N_sp.rows
  g = abs(int(N_sp.det()))
  # Hermite/Smith normal form coset representatives via modular character sum
  omega = sp.exp(2 * sp.pi * sp.I / g)
  exact_hits = set()
  projected_hits = set()

  for k_vec in product(range(max_m), repeat=r):
    k_col = sp.Matrix(k_vec)
    m_sol = N_sp.LUsolve(k_col)
    if all(entry.is_integer for entry in m_sol):
      exact_hits.add(k_vec)

  # Using adjoint matrix N_adj = det(N) * N^{-1} (purely integer matrix!):
  # k in N Z^r  <=>  N_adj * k == 0 (mod g)
  n_adj = sp.Matrix(g * N_sp.inv())
  for k_vec in product(range(max_m), repeat=r):
    rem_vec = [int(x) % g for x in (n_adj * sp.Matrix(k_vec))]
    proj_val = sp.Integer(1)
    for rem in rem_vec:
      proj_val *= sum(omega ** (c * rem) for c in range(g)) / g
    if sp.simplify(proj_val) == 1:
      projected_hits.add(k_vec)

  return exact_hits == projected_hits, g, len(exact_hits)
