import sympy as sp


def _partition_gamma_by_var(gamma_list, var_z):
  """Split gamma_list into (depending_on_var, independent_of_var)."""
  dep, indep = [], []
  for h in gamma_list:
    if var_z in h.free_symbols:
      dep.append(h)
    else:
      indep.append(h)
  return dep, indep


def _try_first_barnes(gamma_num, gamma_den, kin_factors, prefactor, var_z):
  """Attempt to eliminate var_z via Barnes' First Lemma.

  Matches when var_z is absent from kin_factors and gamma_den, and appears in
  exactly 4 linear numerator Gamma factors with balanced slopes (+n, +n, -n, -n).
  Returns updated (gamma_num, gamma_den, kin_factors, prefactor) or None.
  """
  for _, exp_z in kin_factors:
    if var_z in exp_z.free_symbols:
      return None

  den_dep, den_indep = _partition_gamma_by_var(gamma_den, var_z)
  if den_dep:
    return None

  num_dep, num_indep = _partition_gamma_by_var(gamma_num, var_z)
  if len(num_dep) != 4:
    return None

  pos_terms, neg_terms = [], []
  for h in num_dep:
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

  new_pref = prefactor / n_scale
  new_num = list(num_indep) + [
      sp.expand(a + c),
      sp.expand(a + d),
      sp.expand(b + c),
      sp.expand(b + d),
  ]
  new_den = list(den_indep) + [sp.expand(a + b + c + d)]
  return new_num, new_den, list(kin_factors), new_pref


def _try_second_barnes(gamma_num, gamma_den, kin_factors, prefactor, var_z):
  """Attempt to eliminate var_z via Barnes' Second Lemma.

  Matches when var_z is absent from kin_factors, appears in 5 numerator Gammas
  (+n,+n,+n,-n,-n or -n,-n,-n,+n,+n) and 1 balanced denominator Gamma (+n or -n).
  Returns updated (gamma_num, gamma_den, kin_factors, prefactor) or None.
  """
  for _, exp_z in kin_factors:
    if var_z in exp_z.free_symbols:
      return None

  den_dep, den_indep = _partition_gamma_by_var(gamma_den, var_z)
  num_dep, num_indep = _partition_gamma_by_var(gamma_num, var_z)
  if len(den_dep) != 1 or len(num_dep) != 5:
    return None

  p_den = sp.Poly(den_dep[0], var_z)
  if p_den.degree() != 1:
    return None
  den_coeff = p_den.coeff_monomial(var_z)
  if not den_coeff.is_Rational or den_coeff == 0:
    return None

  sign_flip = -1 if den_coeff < 0 else 1
  n_scale = abs(den_coeff)
  den_const = sp.expand(den_dep[0] - den_coeff * var_z)

  pos_terms, neg_terms = [], []
  for h in num_dep:
    p = sp.Poly(h, var_z)
    if p.degree() != 1:
      return None
    nc = sign_flip * p.coeff_monomial(var_z)
    cp = sp.expand(h - p.coeff_monomial(var_z) * var_z)
    if not nc.is_Rational:
      return None
    if nc > 0:
      pos_terms.append((nc, cp))
    elif nc < 0:
      neg_terms.append((-nc, cp))
    else:
      return None

  if len(pos_terms) != 3 or len(neg_terms) != 2:
    return None
  slopes = [n for n, _ in pos_terms] + [n for n, _ in neg_terms] + [n_scale]
  if len(set(slopes)) != 1:
    return None

  a, b, c = pos_terms[0][1], pos_terms[1][1], pos_terms[2][1]
  d, e = neg_terms[0][1], neg_terms[1][1]
  if sp.expand(den_const - (a + b + c + d + e)) != 0:
    return None

  new_pref = prefactor / n_scale
  new_num = list(num_indep) + [
      sp.expand(a + d),
      sp.expand(a + e),
      sp.expand(b + d),
      sp.expand(b + e),
      sp.expand(c + d),
      sp.expand(c + e),
  ]
  new_den = list(den_indep) + [
      sp.expand(a + b + d + e),
      sp.expand(a + c + d + e),
      sp.expand(b + c + d + e),
  ]
  return new_num, new_den, list(kin_factors), new_pref


def _simplify_constant_gammas(gamma_num, gamma_den, prefactor, rem_vars):
  """Move any Gamma factors independent of rem_vars into prefactor and cancel identical pairs."""
  rem_set = set(rem_vars)
  num_keep = []
  den_keep = []
  new_pref = prefactor

  for h in gamma_num:
    h_exp = sp.expand(h)
    if not (h_exp.free_symbols & rem_set):
      new_pref *= sp.gamma(h_exp)
    else:
      num_keep.append(h_exp)

  for hd in gamma_den:
    hd_exp = sp.expand(hd)
    if not (hd_exp.free_symbols & rem_set):
      new_pref /= sp.gamma(hd_exp)
    else:
      den_keep.append(hd_exp)

  final_num = []
  den_pool = list(den_keep)
  for h in num_keep:
    matched_idx = None
    for j, hd in enumerate(den_pool):
      if sp.expand(h - hd) == 0:
        matched_idx = j
        break
    if matched_idx is not None:
      den_pool.pop(matched_idx)
    else:
      final_num.append(h)

  return final_num, den_pool, sp.simplify(new_pref)


def prune_barnes_lemmas(gamma_num, gamma_den, kin_factors, vars_z, prefactor=sp.Integer(1)):
  """Iteratively eliminate redundant MB variables using 1st & 2nd Barnes Lemmas.

  Returns:
      dict with keys:
        'gamma_num': pruned list of numerator Gamma linear forms
        'gamma_den': pruned list of denominator Gamma linear forms
        'kin_factors': list of (base, exp_expr)
        'vars_z': remaining tuple of integration variables
        'prefactor': accumulated scalar/Gamma prefactor
        'pruned_vars': list of (var_z, lemma_used) collapsed
  """
  cur_num = [sp.expand(h) for h in gamma_num]
  cur_den = [sp.expand(h) for h in gamma_den]
  cur_kin = list(kin_factors)
  cur_vars = list(vars_z)
  cur_pref = sp.sympify(prefactor)
  pruned = []

  cur_num, cur_den, cur_pref = _simplify_constant_gammas(
      cur_num, cur_den, cur_pref, cur_vars
  )

  changed = True
  while changed and cur_vars:
    changed = False
    for v in list(cur_vars):
      res = _try_first_barnes(cur_num, cur_den, cur_kin, cur_pref, v)
      lemma = "first_barnes"
      if res is None:
        res = _try_second_barnes(cur_num, cur_den, cur_kin, cur_pref, v)
        lemma = "second_barnes"
      if res is not None:
        cur_num, cur_den, cur_kin, cur_pref = res
        cur_vars.remove(v)
        pruned.append((v, lemma))
        cur_num, cur_den, cur_pref = _simplify_constant_gammas(
            cur_num, cur_den, cur_pref, cur_vars
        )
        changed = True
        break

  return {
      "gamma_num": cur_num,
      "gamma_den": cur_den,
      "kin_factors": cur_kin,
      "vars_z": tuple(cur_vars),
      "prefactor": cur_pref,
      "pruned_vars": pruned,
  }

