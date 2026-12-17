import numpy as np
from scipy import integrate, optimize
from scipy.stats import qmc
import mpmath as mp
import sympy as sp


def apply_feynman_i0_prescription(kin_factors, timelike_vars=None, tiny_imag=1e-12):
  """Apply Feynman causal +i0+ prescription to kinematic bases.

  For timelike invariants s > 0 appearing in Minkowski expressions as (-s)^z
  or (m^2 - s)^z, replaces s -> s + i*0+ (or returns complex log phases).
  Wait: for a kinematic pair (base, exp_z):
    - If base is evaluated numerically at subs, and base < 0 due to timelike
      invariants s > 0 (where s -> s + i*0+), (-s - i*0+) sits in the lower
      half-plane with argument -pi (rather than +pi).
  Returns a callable evaluator `eval_kin_complex(base_expr, subs_dict)` and
  explicit phase rules.
  """
  timelike_set = set(timelike_vars or ())

  def eval_base_complex(base_expr, subs_dict):
    # First check sensitivity to timelike_vars -> v + i*0+
    base_val = complex(sp.N(base_expr.subs(subs_dict)))
    if abs(base_val.imag) > 1e-15:
      return base_val
    if base_val.real >= 0:
      return complex(base_val.real, 0.0)
    # Negative real base: determine +i0+ sign from timelike derivatives
    imag_sign = 0.0
    for tv in timelike_set:
      if tv in base_expr.free_symbols:
        deriv = float(sp.N(sp.diff(base_expr, tv).subs(subs_dict)))
        imag_sign += deriv
    if imag_sign == 0.0:
      # Default causal convention: m^2 - i0+ => negative (-s - i0+) has -i0+
      imag_sign = -1.0
    return complex(base_val.real, -tiny_imag if imag_sign < 0 else tiny_imag)

  return eval_base_complex


def _complex_power_log(base_expr, exp_val, subs_dict, timelike_vars=None):
  """Compute base_expr ** exp_val cleanly respecting causal -pi / +pi branch."""
  timelike_set = set(timelike_vars or ())
  val = complex(sp.N(base_expr.subs(subs_dict)))
  if abs(val.imag) > 1e-15 or val.real > 0:
    return np.exp(exp_val * np.log(val))
  if val.real == 0:
    return 0.0 + 0.0j
  # Negative real number: determine imaginary shift from s -> s + i0+
  imag_sign = 0.0
  for tv in timelike_set:
    if tv in base_expr.free_symbols:
      imag_sign += float(sp.N(sp.diff(base_expr, tv).subs(subs_dict)))
  if imag_sign == 0.0:
    imag_sign = -1.0
  arg = -np.pi if imag_sign < 0 else np.pi
  log_base = np.log(abs(val.real)) + 1j * arg
  return np.exp(exp_val * log_base)


def find_valid_mb_contour(gamma_num, vars_z, subs_dict, margin=1e-3, bound=20.0):
  """Find the Chebyshev center eta inside the valid MB polytope Re(H_a(eta)) > 0.

  Solves the linear program: maximize s subject to n_a . eta + c_a >= s.
  Returns tuple eta of length len(vars_z).
  """
  r = len(vars_z)
  A_ub = []
  b_ub = []
  for h in gamma_num:
    h_num = sp.expand(h.subs(subs_dict))
    p = sp.Poly(h_num, *vars_z)
    normals = [float(p.coeff_monomial(v)) for v in vars_z]
    const_val = float(sp.re(h_num.subs({v: 0 for v in vars_z})))
    # -(n_a . eta) + s <= c_a
    A_ub.append([-n for n in normals] + [1.0])
    b_ub.append(const_val)

  c_obj = [0.0] * r + [-1.0]
  bounds = [(-bound, bound)] * r + [(0.0, None)]
  res = optimize.linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
  if not res.success or res.x[-1] <= 0:
    raise ValueError(
        f"No valid MB separation strip exists at parameter point (max margin={res.x[-1] if res.success else 'N/A'})"
    )
  return tuple(float(x) for x in res.x[:r])


def _eval_mb_integrand_mp(
    z_vec, gamma_num, gamma_den, kin_factors, prefactor, vars_z, subs_dict, timelike_vars=None
):
  """High-precision complex evaluation of an MB integrand at z_vec in C^r."""
  timelike_set = set(timelike_vars or ())
  z_subs = {**subs_dict, **{v: mp.mpc(z_vec[i].real, z_vec[i].imag) for i, v in enumerate(vars_z)}}

  pref_val = mp.mpc(complex(sp.N(prefactor.subs(subs_dict))))
  val = pref_val

  for h in gamma_num:
    arg = complex(sp.N(h.subs(z_subs)))
    val *= mp.gamma(mp.mpc(arg.real, arg.imag))
  for hd in gamma_den:
    arg = complex(sp.N(hd.subs(z_subs)))
    val /= mp.gamma(mp.mpc(arg.real, arg.imag))

  for base, exp_z in kin_factors:
    ex_c = complex(sp.N(exp_z.subs(z_subs)))
    ex_mp = mp.mpc(ex_c.real, ex_c.imag)
    b_c = complex(sp.N(base.subs(subs_dict)))
    if abs(b_c.imag) > 1e-15 or b_c.real > 0:
      val *= mp.exp(ex_mp * mp.log(mp.mpc(b_c.real, b_c.imag)))
    else:
      imag_sign = 0.0
      for tv in timelike_set:
        if tv in base.free_symbols:
          imag_sign += float(sp.N(sp.diff(base, tv).subs(subs_dict)))
      if imag_sign == 0.0:
        imag_sign = -1.0
      arg_b = -mp.pi if imag_sign < 0 else mp.pi
      val *= mp.exp(ex_mp * (mp.log(abs(b_c.real)) + 1j * arg_b))

  return complex(val)


def _build_fast_numpy_integrand(
    gamma_num,
    gamma_den,
    kin_factors,
    prefactor,
    vars_z,
    subs_dict,
    timelike_vars=None,
):
  """Compile a vectorized NumPy/SciPy log-gamma integrand evaluator."""
  from scipy.special import loggamma

  r = len(vars_z)
  timelike_set = set(timelike_vars or ())

  def _extract_linear(expr):
    ex = sp.expand(expr.subs(subs_dict))
    coeffs = np.array(
        [complex(sp.N(ex.coeff(v, 1))) for v in vars_z], dtype=np.complex128
    )
    const = complex(sp.N(ex.subs({v: 0 for v in vars_z})))
    return coeffs, const

  num_lin = [_extract_linear(h) for h in gamma_num]
  den_lin = [_extract_linear(hd) for hd in gamma_den]

  kin_lin = []
  for base, exp_z in kin_factors:
    coeffs, const = _extract_linear(exp_z)
    b_val = complex(sp.N(base.subs(subs_dict)))
    if abs(b_val.imag) > 1e-15 or b_val.real > 0:
      log_b = np.log(b_val)
    elif b_val.real == 0:
      log_b = -np.inf
    else:
      imag_sign = 0.0
      for tv in timelike_set:
        if tv in base.free_symbols:
          imag_sign += float(sp.N(sp.diff(base, tv).subs(subs_dict)))
      if imag_sign == 0.0:
        imag_sign = -1.0
      arg_b = -np.pi if imag_sign < 0 else np.pi
      log_b = np.log(abs(b_val.real)) + 1j * arg_b
    kin_lin.append((log_b, coeffs, const))

  pref_val = complex(sp.N(prefactor.subs(subs_dict)))

  def eval_batch(Z):
    """Evaluate integrand on Z of shape (N, r)."""
    Z = np.atleast_2d(Z)
    N = Z.shape[0]
    log_acc = np.full(N, np.log(pref_val + 0j), dtype=np.complex128)
    for coeffs, const in num_lin:
      arg = Z @ coeffs + const
      log_acc += loggamma(arg)
    for coeffs, const in den_lin:
      arg = Z @ coeffs + const
      log_acc -= loggamma(arg)
    for log_b, coeffs, const in kin_lin:
      ex = Z @ coeffs + const
      log_acc += ex * log_b
    return np.exp(log_acc)

  scale_slopes = np.zeros(r, dtype=float)
  has_minkowski_phase = False
  for log_b, coeffs, _ in kin_lin:
    if abs(np.imag(log_b)) > 1e-9:
      has_minkowski_phase = True
    scale_slopes += np.real(coeffs) * np.real(log_b)
  for coeffs, _ in num_lin:
    rc = np.real(coeffs)
    for j in range(r):
      if abs(rc[j]) > 1e-12:
        scale_slopes[j] += rc[j] * np.log(abs(rc[j]))
  for coeffs, _ in den_lin:
    rc = np.real(coeffs)
    for j in range(r):
      if abs(rc[j]) > 1e-12:
        scale_slopes[j] -= rc[j] * np.log(abs(rc[j]))

  return eval_batch, scale_slopes, has_minkowski_phase


def optimize_mb_contour(
    gamma_num,
    gamma_den,
    kin_factors,
    prefactor,
    vars_z,
    subs_dict,
    timelike_vars=None,
    margin=1e-3,
):
  """Find variance-minimizing saddle point eta_opt inside the valid MB polytope."""
  r = len(vars_z)
  eta_0 = np.array(
      find_valid_mb_contour(gamma_num, vars_z, subs_dict, margin=margin), dtype=float
  )
  eval_batch, scale_slopes, has_mink = _build_fast_numpy_integrand(
      gamma_num, gamma_den, kin_factors, prefactor, vars_z, subs_dict, timelike_vars
  )

  A_con = []
  b_con = []
  for h in gamma_num:
    h_num = sp.expand(h.subs(subs_dict))
    p = sp.Poly(h_num, *vars_z)
    A_con.append([float(p.coeff_monomial(v)) for v in vars_z])
    b_con.append(float(sp.re(h_num.subs({v: 0 for v in vars_z}))))
  A_con = np.array(A_con, dtype=float)
  b_con = np.array(b_con, dtype=float)

  cur_margins = A_con @ eta_0 + b_con
  eff_margin = min(margin, 0.5 * float(np.min(cur_margins)))

  t_probes = np.array([0.0, 0.5, -0.5, 1.5, -1.5])
  if r == 1:
    sample_t = t_probes[:, None]
  else:
    rng = np.random.default_rng(42)
    sample_t = rng.normal(0.0, 1.0, size=(12, r))
    sample_t[0] = 0.0

  def objective(eta):
    Z = eta[None, :] + 1j * sample_t
    vals = eval_batch(Z)
    if not np.all(np.isfinite(vals)):
      return 1e30
    return float(np.sum(np.log1p(np.abs(vals) ** 2)))

  cons = {"type": "ineq", "fun": lambda eta: (A_con @ eta + b_con) - eff_margin}
  res = optimize.minimize(
      objective, eta_0, method="SLSQP", constraints=cons, options={"maxiter": 60}
  )
  eta_opt = (
      res.x
      if (res.success and np.all(A_con @ res.x + b_con >= eff_margin * 0.9))
      else eta_0
  )

  theta = np.zeros(r, dtype=float)
  if has_mink:
    for j in range(r):
      if abs(scale_slopes[j]) > 1e-6:
        theta[j] = 0.25 * float(np.sign(scale_slopes[j]))
      else:
        theta[j] = 0.15

  return tuple(float(x) for x in eta_opt), tuple(float(x) for x in theta)



def integrate_mb_numerical(
    gamma_num,
    gamma_den,
    kin_factors,
    vars_z,
    subs_dict,
    prefactor=sp.Integer(1),
    eta=None,
    timelike_vars=None,
    n_qmc=32768,
    tilt=None,
    seed=12345,
):
  """Adaptive quadrature (r=1) and variance-reduced Sobol QMC (r>=2) for MB integrals.

  Automatically handles Minkowskian (+i0+) branch cuts via tilted contours and
  uses saddle-point contour optimization (optimize_mb_contour) when eta is None.

  Returns:
      (value_complex, error_estimate, eta_used)
  """
  r = len(vars_z)
  if r == 0:
    val = complex(sp.N(prefactor.subs(subs_dict)))
    for h in gamma_num:
      val *= complex(mp.gamma(complex(sp.N(h.subs(subs_dict)))))
    for hd in gamma_den:
      val /= complex(mp.gamma(complex(sp.N(hd.subs(subs_dict)))))
    for b, ex in kin_factors:
      val *= _complex_power_log(
          b, complex(sp.N(ex.subs(subs_dict))), subs_dict, timelike_vars
      )
    return val, 0.0, ()

  eval_batch, scale_slopes, has_mink = _build_fast_numpy_integrand(
      gamma_num, gamma_den, kin_factors, prefactor, vars_z, subs_dict, timelike_vars
  )

  if eta is None:
    eta_opt, auto_theta = optimize_mb_contour(
        gamma_num, gamma_den, kin_factors, prefactor, vars_z, subs_dict, timelike_vars
    )
  else:
    eta_opt = tuple(float(x) for x in eta)
    auto_theta = tuple(
        (0.25 * float(np.sign(scale_slopes[j])) if abs(scale_slopes[j]) > 1e-6 else 0.15)
        if has_mink else 0.0
        for j in range(r)
    )

  theta = tuple(float(x) for x in tilt) if tilt is not None else auto_theta
  eta_arr = np.array(eta_opt, dtype=float)
  theta_arr = np.array(theta, dtype=float)

  def _map_contour(T):
    rt = np.sqrt(T * T + 1.0)
    Z = eta_arr[None, :] - theta_arr[None, :] * (rt - 1.0) + 1j * T
    dZ = (-theta_arr[None, :] * T / rt + 1j) / (2.0 * np.pi * 1j)
    jac = np.prod(dZ, axis=1)
    return Z, jac

  if r == 1:
    t_lim = 50.0 if has_mink else 25.0

    def f_1d_re(t):
      Z, jac = _map_contour(np.array([[t]], dtype=float))
      return float((eval_batch(Z)[0] * jac[0]).real)

    def f_1d_im(t):
      Z, jac = _map_contour(np.array([[t]], dtype=float))
      return float((eval_batch(Z)[0] * jac[0]).imag)

    re_val, re_err = integrate.quad(
        f_1d_re, -t_lim, t_lim, epsabs=1e-10, epsrel=1e-10, limit=200
    )
    im_val, im_err = integrate.quad(
        f_1d_im, -t_lim, t_lim, epsabs=1e-10, epsrel=1e-10, limit=200
    )
    return complex(re_val, im_val), float(np.hypot(re_err, im_err)), eta_opt

  m_pow = int(np.ceil(np.log2(max(n_qmc, 64))))
  sampler = qmc.Sobol(d=r, scramble=True, seed=seed)
  U = sampler.random_base2(m=m_pow)
  U = np.clip(U, 1e-10, 1.0 - 1e-10)
  s_hyp = 1.2
  T = (2.0 * s_hyp / np.pi) * np.log(np.tan(0.5 * np.pi * U))
  jac_t = np.prod((2.0 * s_hyp) / np.sin(np.pi * U), axis=1)

  Z, jac_z = _map_contour(T)
  vals = eval_batch(Z) * jac_z * jac_t

  batches = np.array_split(vals, 8)
  batch_means = np.array([np.mean(b) for b in batches])
  mean_val = complex(np.mean(batch_means))
  std_err = float(np.std(batch_means, ddof=1) / np.sqrt(8))
  return mean_val, std_err, eta_opt



def evaluate_mb_laurent_with_numerics(
    gamma_num,
    gamma_den,
    kin_factors,
    vars_z,
    eps,
    subs_kin,
    eta_init,
    eta_fin,
    eps_init,
    max_pole_shift=2,
    order_eps=1,
    timelike_vars=None,
    n_qmc=32768,
):
  """Compute Laurent expansion in eps combining analytic residue resolution with numerical leftovers.

  Resolves all pinched poles analytically via fold_mb_epsilon_resolve, then evaluates
  any remaining regular multi-fold contours numerically via integrate_mb_numerical
  (with causal +i0+ prescription when timelike_vars are supplied).

  Returns:
      (laurent_dict, symbolic_part, numeric_leftover_finite, stderr_est)
  """
  from .epsilon import fold_mb_epsilon_resolve

  laurent_sym, _, _, unreduced = fold_mb_epsilon_resolve(
      gamma_num,
      gamma_den,
      kin_factors,
      vars_z,
      eps,
      eta_init=eta_init,
      eta_fin=eta_fin,
      eps_init=eps_init,
      max_pole_shift=max_pole_shift,
      order_eps=order_eps,
      return_leftovers=True,
  )

  # Extract symbolic Laurent coefficients by power of eps
  laurent_dict = {}
  sym_at_kin = sp.expand(laurent_sym.subs(subs_kin))
  for pw in range(-len(vars_z) - 4, order_eps):
    c_pw = sp.expand(sym_at_kin.coeff(eps, pw))
    if c_pw != 0:
      laurent_dict[pw] = complex(sp.N(c_pw))

  # Numerically evaluate regular leftover contours at eps = 0 (contributes to O(eps^0))
  num_finite = 0.0 + 0.0j
  tot_err = 0.0
  if order_eps >= 1 and unreduced:
    subs_0 = {**subs_kin, eps: 0.0}
    for gn, gd, kf, pf, fv, fe in unreduced:
      pf_0 = sp.simplify(pf.subs(eps, 0))
      if pf_0 == 0:
        continue
      val_c, err_c, _ = integrate_mb_numerical(
          gn,
          gd,
          kf,
          fv,
          subs_0,
          prefactor=pf,
          eta=fe,
          timelike_vars=timelike_vars,
          n_qmc=n_qmc,
      )
      num_finite += val_c
      tot_err = float(np.hypot(tot_err, err_c))
    if abs(num_finite) > 0:
      laurent_dict[0] = laurent_dict.get(0, 0.0 + 0.0j) + num_finite

  return laurent_dict, laurent_sym, num_finite, tot_err

