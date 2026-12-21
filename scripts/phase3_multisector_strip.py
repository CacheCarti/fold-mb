"""Phase 3: Full Coupled Multi-Sector N x N Off-Diagonal Stripping Engine (Theorem 3.1).

1. Grobner-free Multivariate Rational 1-Form Integrator (flint.nmod_mat + flint.fmpz_mat).
2. Poset-Ordered Block-Sweep Engine (Theorem 3.1): sweeps strictly lower-triangular blocks
   (i, j) by increasing poset distance d = i - j = 1..M-1 and eps-order m = m_min..0 using
   block-unipotent shifts T = I + eps^m X E_{i,j}, preserving exact zero curvature.
3. Gate 3.0 (REAL fold-mb 3-mass sunrise 4x4 in m1^2, m2^2, m3^2) & Gate 3A (6x6 3-sector
   Polylog -> Elliptic -> K3 coupled 2-variable system with eps^{-2}..eps^0 off-diagonals).
"""

import sys
import time
from math import lcm as _lcm
import flint
import sympy as sp

sys.path.insert(0, r"C:\Users\yoges\dmoen-core\fold-mb")
from fold_mb import build_sunset_diff_eq, fold_mb_nbc_reduce

P_MOD = 2147483647


def _gen_mons(n, max_d):
    res = []
    def rec(i, rem, cur):
        if i == n - 1:
            for e in range(rem + 1):
                res.append(tuple(cur + [e]))
            return
        for e in range(rem + 1):
            rec(i + 1, rem - e, cur + [e])
    rec(0, max_d, [])
    return res


def integrate_exact_rational_1form_flint(R_list, vars_x, p=P_MOD):
    """Solve d_a(N(x)/D_ant(x)) == R_a(x) via flint.nmod_mat + flint.fmpz_mat (zero sp.integrate)."""
    k = len(vars_x)
    if all(sp.cancel(r) == 0 for r in R_list):
        return sp.Integer(0), [sp.Integer(0)] * k

    lcm_Q = sp.Integer(1)
    for r in R_list:
        _, q = sp.fraction(sp.together(r))
        lcm_Q = sp.lcm(lcm_Q, q)
    _, factors = sp.factor_list(lcm_Q)
    D_ant = sp.Integer(1)
    for fac, mult in factors:
        if mult >= 2:
            D_ant *= fac ** (mult - 1)
    D_ant = sp.expand(D_ant)

    den_common = sp.Integer(1)
    for a in range(k):
        _, d_a = sp.fraction(sp.together(R_list[a] * D_ant * D_ant))
        den_common = sp.lcm(den_common, d_a)
    den_common = sp.expand(den_common)
    d_dc = sp.Poly(den_common, *vars_x).total_degree() if any(den_common.has(v) for v in vars_x) else 0
    d_Da = sp.Poly(D_ant, *vars_x).total_degree() if any(D_ant.has(v) for v in vars_x) else 0

    rhs_cleared, deg_bound = [], 0
    for a in range(k):
        p_a = sp.expand(sp.cancel(R_list[a] * D_ant * D_ant * den_common))
        rhs_cleared.append(p_a)
        if p_a != 0:
            dp = sp.Poly(p_a, *vars_x).total_degree() if any(p_a.has(v) for v in vars_x) else 0
            deg_bound = max(deg_bound, dp - d_Da - d_dc + 1)
    deg_bound = max(0, deg_bound)

    n_mons = _gen_mons(k, deg_bound)
    if D_ant == 1:
        n_mons = [m for m in n_mons if sum(m) > 0]
    if not n_mons:
        return sp.Integer(0), list(R_list)

    def pdict(expr):
        expr = sp.expand(expr)
        return {} if expr == 0 else {m: sp.Rational(c) for m, c in sp.Poly(expr, *vars_x).terms()}

    D_dict = pdict(D_ant * den_common)
    dD_dicts = [pdict(sp.diff(D_ant, vars_x[a]) * den_common) for a in range(k)]

    eq_mon_idx, all_eq_mons, eq_dicts = {}, [], []
    def get_row(key):
        if key not in eq_mon_idx:
            eq_mon_idx[key] = len(all_eq_mons)
            all_eq_mons.append(key)
        return eq_mon_idx[key]

    for a in range(k):
        rhs_d = pdict(rhs_cleared[a])
        for m in rhs_d:
            get_row((a, m))
        cc = {}
        for ci, nm in enumerate(n_mons):
            if nm[a] > 0:
                nmm = list(nm); nmm[a] -= 1
                for dm, dv in D_dict.items():
                    row = get_row((a, tuple(nmm[t] + dm[t] for t in range(k))))
                    cc[(row, ci)] = cc.get((row, ci), sp.Rational(0)) + dv * nm[a]
            for dm, dv in dD_dicts[a].items():
                row = get_row((a, tuple(nm[t] + dm[t] for t in range(k))))
                cc[(row, ci)] = cc.get((row, ci), sp.Rational(0)) - dv
        eq_dicts.append((cc, rhs_d))

    n_eqs, n_vars = len(all_eq_mons), len(n_mons)
    aug_mod = [[0] * (n_vars + 1) for _ in range(n_eqs)]
    for a, (cc, rhs_d) in enumerate(eq_dicts):
        for (row, ci), qv in cc.items():
            if qv != 0:
                aug_mod[row][ci] = (aug_mod[row][ci] + (int(qv.p) % p) * pow(int(qv.q) % p, -1, p)) % p
        for m, qv in rhs_d.items():
            row = eq_mon_idx[(a, m)]
            aug_mod[row][n_vars] = (aug_mod[row][n_vars] + (int(-qv.p) % p) * pow(int(qv.q) % p, -1, p)) % p

    ns_mod, null_mod = flint.nmod_mat(aug_mod, p).nullspace()
    if not any(int(ns_mod[n_vars, c]) != 0 for c in range(null_mod)):
        return sp.Integer(0), list(R_list)

    den_lcm = 1
    for cc, rhs_d in eq_dicts:
        for qv in cc.values(): den_lcm = _lcm(den_lcm, int(qv.q))
        for qv in rhs_d.values(): den_lcm = _lcm(den_lcm, int(qv.q))
    M_z = flint.fmpz_mat(n_eqs, n_vars + 1)
    for a, (cc, rhs_d) in enumerate(eq_dicts):
        for (row, ci), qv in cc.items():
            if qv != 0:
                M_z[row, ci] = M_z[row, ci] + int(qv.p) * (den_lcm // int(qv.q))
        for m, qv in rhs_d.items():
            row = eq_mon_idx[(a, m)]
            M_z[row, n_vars] = M_z[row, n_vars] - int(qv.p) * (den_lcm // int(qv.q))
    ns_z, null_z = M_z.nullspace()
    for c in range(null_z):
        scale = int(ns_z[n_vars, c])
        if scale != 0:
            N_expr = sum(
                sp.Rational(int(ns_z[ci, c]), scale) * sp.prod(vars_x[t] ** nm[t] for t in range(k))
                for ci, nm in enumerate(n_mons) if int(ns_z[ci, c]) != 0
            )
            F_rat = sp.cancel(N_expr / D_ant)
            rems = [sp.cancel(R_list[a] - sp.diff(F_rat, vars_x[a])) for a in range(k)]
            if all(r == 0 for r in rems):
                return F_rat, rems
    return sp.Integer(0), list(R_list)


def integrate_exact_sqrt_1form_flint(R_list, vars_x, sq_sym, delta_poly, p=P_MOD):
    """Solve d_a(N(x) / (D_ant(x) * sq_sym)) == R_a(x) where sq_sym^2 == delta_poly via FLINT.

    Cancels sq_sym identically using d_a(sq_sym) = (d_a delta_poly)/(2*delta_poly) * sq_sym!
    Handles exact Kallen / Gram square-root off-diagonal couplings in LHC differential equations.
    """
    k = len(vars_x)
    # Check if every R_a * sq_sym is purely rational (free of sq_sym)
    R_rat = [sp.cancel(r * sq_sym) for r in R_list]
    if any(r.has(sq_sym) for r in R_rat):
        return sp.Integer(0), list(R_list)

    # Clear denominator of R_rat * delta_poly
    lcm_Q = sp.Integer(1)
    for r in R_rat:
        _, q = sp.fraction(sp.together(r * delta_poly))
        lcm_Q = sp.lcm(lcm_Q, q)
    _, factors = sp.factor_list(lcm_Q)
    D_ant = sp.Integer(1)
    for fac, mult in factors:
        if mult >= 2:
            D_ant *= fac ** (mult - 1)
    D_ant = sp.expand(D_ant)

    den_common = sp.Integer(1)
    for a in range(k):
        _, d_a = sp.fraction(sp.together(R_rat[a] * D_ant * D_ant * delta_poly))
        den_common = sp.lcm(den_common, d_a)
    den_common = sp.expand(den_common)

    def tdeg(e):
        return sp.Poly(e, *vars_x).total_degree() if any(e.has(v) for v in vars_x) else 0

    d_base = tdeg(D_ant) + tdeg(delta_poly) + tdeg(den_common)
    rhs_cleared, deg_bound = [], 0
    for a in range(k):
        p_a = sp.expand(sp.cancel(R_rat[a] * D_ant * D_ant * delta_poly * den_common))
        rhs_cleared.append(p_a)
        if p_a != 0:
            deg_bound = max(deg_bound, tdeg(p_a) - d_base + 1)
    deg_bound = max(0, deg_bound)
    n_mons = _gen_mons(k, deg_bound)

    def pdict(expr):
        expr = sp.expand(expr)
        return {} if expr == 0 else {m: sp.Rational(c) for m, c in sp.Poly(expr, *vars_x).terms()}

    # Equation: (d_a N) * (D_ant * delta * den_c) - N * (d_a(D_ant)*delta + 1/2*D_ant*d_a(delta)) * den_c == rhs[a]
    A_poly = pdict(D_ant * delta_poly * den_common)
    B_polys = [
        pdict((sp.diff(D_ant, vars_x[a]) * delta_poly + sp.Rational(1, 2) * D_ant * sp.diff(delta_poly, vars_x[a])) * den_common)
        for a in range(k)
    ]

    eq_mon_idx, all_eq_mons, eq_dicts = {}, [], []
    def get_row(key):
        if key not in eq_mon_idx:
            eq_mon_idx[key] = len(all_eq_mons)
            all_eq_mons.append(key)
        return eq_mon_idx[key]

    for a in range(k):
        rhs_d = pdict(rhs_cleared[a])
        for m in rhs_d: get_row((a, m))
        cc = {}
        for ci, nm in enumerate(n_mons):
            if nm[a] > 0:
                nmm = list(nm); nmm[a] -= 1
                for dm, dv in A_poly.items():
                    row = get_row((a, tuple(nmm[t] + dm[t] for t in range(k))))
                    cc[(row, ci)] = cc.get((row, ci), sp.Rational(0)) + dv * nm[a]
            for dm, dv in B_polys[a].items():
                row = get_row((a, tuple(nm[t] + dm[t] for t in range(k))))
                cc[(row, ci)] = cc.get((row, ci), sp.Rational(0)) - dv
        eq_dicts.append((cc, rhs_d))

    n_eqs, n_vars = len(all_eq_mons), len(n_mons)
    aug_mod = [[0] * (n_vars + 1) for _ in range(n_eqs)]
    for a, (cc, rhs_d) in enumerate(eq_dicts):
        for (row, ci), qv in cc.items():
            if qv != 0:
                aug_mod[row][ci] = (aug_mod[row][ci] + (int(qv.p) % p) * pow(int(qv.q) % p, -1, p)) % p
        for m, qv in rhs_d.items():
            row = eq_mon_idx[(a, m)]
            aug_mod[row][n_vars] = (aug_mod[row][n_vars] + (int(-qv.p) % p) * pow(int(qv.q) % p, -1, p)) % p

    ns_mod, null_mod = flint.nmod_mat(aug_mod, p).nullspace()
    if not any(int(ns_mod[n_vars, c]) != 0 for c in range(null_mod)):
        return sp.Integer(0), list(R_list)

    den_lcm = 1
    for cc, rhs_d in eq_dicts:
        for qv in cc.values(): den_lcm = _lcm(den_lcm, int(qv.q))
        for qv in rhs_d.values(): den_lcm = _lcm(den_lcm, int(qv.q))
    M_z = flint.fmpz_mat(n_eqs, n_vars + 1)
    for a, (cc, rhs_d) in enumerate(eq_dicts):
        for (row, ci), qv in cc.items():
            if qv != 0:
                M_z[row, ci] = M_z[row, ci] + int(qv.p) * (den_lcm // int(qv.q))
        for m, qv in rhs_d.items():
            row = eq_mon_idx[(a, m)]
            M_z[row, n_vars] = M_z[row, n_vars] - int(qv.p) * (den_lcm // int(qv.q))
    ns_z, null_z = M_z.nullspace()
    sq_subs = {sp.diff(sq_sym, vars_x[a]): sp.cancel(sp.diff(delta_poly, vars_x[a]) / (2 * delta_poly)) * sq_sym for a in range(k)}
    for c in range(null_z):
        scale = int(ns_z[n_vars, c])
        if scale != 0:
            N_expr = sum(
                sp.Rational(int(ns_z[ci, c]), scale) * sp.prod(vars_x[t] ** nm[t] for t in range(k))
                for ci, nm in enumerate(n_mons) if int(ns_z[ci, c]) != 0
            )
            F_alg = sp.cancel(N_expr / (D_ant * sq_sym))
            rems = [sp.cancel(R_list[a] - sp.diff(F_alg, vars_x[a]).subs(sq_subs)) for a in range(k)]
            if all(r == 0 for r in rems):
                return F_alg, rems
    return sp.Integer(0), list(R_list)


def _eps_laurent(expr, eps):
    """Return (min_pow, {pow: coeff}) for Laurent polynomial in eps."""
    expr = sp.together(expr)
    if expr == 0:
        return None, {}
    num, den = sp.fraction(expr)
    val_d = min(d[0] for d, _ in sp.Poly(den, eps).terms())
    den_free = sp.cancel(den / (eps ** val_d))
    coeffs = {
        deg_e - val_d: sp.cancel(c_e / den_free)
        for (deg_e,), c_e in sp.Poly(num, eps).terms() if c_e != 0
    }
    return (min(coeffs.keys()), coeffs) if coeffs else (None, {})


def strip_coupled_multisector_eps_form(A_dict, sector_slices, vars_x, eps, extra_subs=None, sqrt_pair=None):
    """Theorem 3.1: Poset-ordered N x N multi-sector off-diagonal coupling stripping."""
    vars_x = tuple(vars_x)
    k, M = len(vars_x), len(sector_slices)
    A_cur = [A_dict[xv].copy() for xv in vars_x]
    N = A_cur[0].rows
    T_total = sp.eye(N)
    deriv_subs = dict(extra_subs or {})
    stats = {"blocks_stripped": 0, "rat_exact_integrals": 0, "sqrt_exact_integrals": 0, "trans_primitives": 0}

    for dist in range(1, M):
        for j_sec in range(M - dist):
            i_sec = j_sec + dist
            ri0, ri1 = sector_slices[i_sec]
            rj0, rj1 = sector_slices[j_sec]
            hi, wj = ri1 - ri0, rj1 - rj0

            m_min = 1
            for a in range(k):
                for u in range(hi):
                    for v in range(wj):
                        mp, _ = _eps_laurent(A_cur[a][ri0 + u, rj0 + v], eps)
                        if mp is not None and mp < m_min:
                            m_min = mp
            if m_min > 0:
                continue

            for m_pow in range(m_min, 1):
                C_m = [sp.zeros(hi, wj) for _ in range(k)]
                has_nz = False
                for a in range(k):
                    for u in range(hi):
                        for v in range(wj):
                            val = _eps_laurent(A_cur[a][ri0 + u, rj0 + v], eps)[1].get(m_pow, sp.Integer(0))
                            if val != 0:
                                C_m[a][u, v] = val
                                has_nz = True
                if not has_nz:
                    continue

                stats["blocks_stripped"] += 1
                for a in range(k):
                    for b in range(a + 1, k):
                        for u in range(hi):
                            for v in range(wj):
                                cl = sp.diff(C_m[b][u, v], vars_x[a]).subs(deriv_subs) - sp.diff(C_m[a][u, v], vars_x[b]).subs(deriv_subs)
                                assert sp.cancel(cl) == 0, f"Block ({i_sec},{j_sec}) m={m_pow} not closed!"

                X_blk = sp.zeros(hi, wj)
                dX_blk = [sp.zeros(hi, wj) for _ in range(k)]
                for u in range(hi):
                    for v in range(wj):
                        R_uv = [C_m[a][u, v] for a in range(k)]
                        if all(r == 0 for r in R_uv):
                            continue
                        is_pure_rat = all(len(r.atoms(sp.Function)) == 0 for r in R_uv)
                        F_rat, rems = (integrate_exact_rational_1form_flint(R_uv, vars_x) if is_pure_rat else (sp.Integer(0), R_uv))
                        if F_rat != 0 and all(r == 0 for r in rems):
                            stats["rat_exact_integrals"] += 1
                            X_blk[u, v] = F_rat
                        elif sqrt_pair is not None:
                            F_sq, rems_sq = integrate_exact_sqrt_1form_flint(R_uv, vars_x, sqrt_pair[0], sqrt_pair[1])
                            if F_sq != 0 and all(r == 0 for r in rems_sq):
                                stats["sqrt_exact_integrals"] += 1
                                X_blk[u, v] = F_sq
                            else:
                                stats["trans_primitives"] += 1
                                g_sym = sp.Function(f"G_{i_sec}_{j_sec}_{str(m_pow).replace('-','m')}_{u}_{v}")(*vars_x)
                                X_blk[u, v] = F_sq + g_sym
                                for a in range(k):
                                    deriv_subs[sp.diff(g_sym, vars_x[a])] = rems_sq[a]
                        else:
                            stats["trans_primitives"] += 1
                            g_sym = sp.Function(f"G_{i_sec}_{j_sec}_{str(m_pow).replace('-','m')}_{u}_{v}")(*vars_x)
                            X_blk[u, v] = F_rat + g_sym
                            for a in range(k):
                                deriv_subs[sp.diff(g_sym, vars_x[a])] = rems[a]
                        for a in range(k):
                            dX_blk[a][u, v] = R_uv[a]

                T_step, T_inv = sp.eye(N), sp.eye(N)
                for u in range(hi):
                    for v in range(wj):
                        if X_blk[u, v] != 0:
                            T_step[ri0 + u, rj0 + v] = (eps ** m_pow) * X_blk[u, v]
                            T_inv[ri0 + u, rj0 + v] = -(eps ** m_pow) * X_blk[u, v]
                for a in range(k):
                    dT_a = sp.zeros(N, N)
                    for u in range(hi):
                        for v in range(wj):
                            if dX_blk[a][u, v] != 0:
                                dT_a[ri0 + u, rj0 + v] = (eps ** m_pow) * dX_blk[a][u, v]
                    A_new = T_inv * (A_cur[a] * T_step - dT_a)
                    # Only rows >= ri0 or cols < rj1 can change under block-unipotent (i_sec, j_sec)
                    for r_i in range(N):
                        for c_j in range(N):
                            if (r_i >= ri0 and c_j < rj1) or (r_i >= ri0 and c_j < ri1) or (r_i >= rj0 and c_j < rj1):
                                if A_new[r_i, c_j] != A_cur[a][r_i, c_j]:
                                    A_cur[a][r_i, c_j] = sp.cancel(A_new[r_i, c_j])
                T_total = T_total * T_step

    is_strict = all(
        (_eps_laurent(A_cur[a][r_i, c_j], eps)[0] or 1) >= 1
        for a in range(k) for r_i in range(N) for c_j in range(N)
    )
    zero_curv = True
    for a in range(k):
        for b in range(a + 1, k):
            dAb = sp.Matrix(N, N, lambda r_i, c_j: sp.diff(A_cur[b][r_i, c_j], vars_x[a]).subs(deriv_subs))
            dAa = sp.Matrix(N, N, lambda r_i, c_j: sp.diff(A_cur[a][r_i, c_j], vars_x[b]).subs(deriv_subs))
            curv = dAb - dAa + (A_cur[b] * A_cur[a] - A_cur[a] * A_cur[b])
            for r_i in range(N):
                for c_j in range(N):
                    if curv[r_i, c_j] != 0:
                        num_c, _ = sp.fraction(sp.together(curv[r_i, c_j]))
                        if sp.expand(num_c) != 0:
                            zero_curv = False
    return {
        "A_can": {vars_x[a]: A_cur[a] for a in range(k)},
        "T_total": T_total, "strict_eps_form": is_strict,
        "zero_curvature": zero_curv, "stats": stats, "deriv_subs": deriv_subs,
    }


def verify_gate_3_0_real_foldmb_sunrise_4d():
    """Gate 3.0: REAL fold-mb 3-mass 2-loop sunrise 4x4 system in D = 4 - 2*eps across (m1^2, m2^2, m3^2)."""
    t0 = time.perf_counter()
    A_raw, masters, m2s, d_sym = build_sunset_diff_eq(symbolic=True)
    eps = sp.Symbol("eps")
    m1, m2, m3 = m2s
    lam = sp.expand(m1**2 + m2**2 + m3**2 - 2*m1*m2 - 2*m1*m3 - 2*m2*m3)

    perm = [3, 2, 1, 0]  # bottom-up poset order: 3 tadpoles -> 1 top sector
    A_d4 = {
        mv: sp.Matrix(4, 4, lambda i, j: sp.cancel(A_raw[mv].subs(d_sym, 4 - 2 * eps)[perm[i], perm[j]]))
        for mv in m2s
    }

    sq_lam = sp.Function("sq_lam")(m1, m2, m3)
    sq_subs = {sp.diff(sq_lam, mv): sp.cancel(sp.diff(lam, mv) / (2 * lam)) * sq_lam for mv in m2s}
    T_diag = sp.diag(m2 * m3, m1 * m3, m1 * m2, sq_lam)
    T_diag_inv = T_diag.inv()
    A_diag = {}
    for mv in m2s:
        M_new = T_diag_inv * (A_d4[mv] * T_diag - sp.diff(T_diag, mv).subs(sq_subs))
        A_diag[mv] = sp.Matrix(4, 4, lambda i, j: sp.cancel(M_new[i, j]))

    for mv in m2s:
        for i in range(4):
            assert sp.cancel(A_diag[mv][i, i].subs(eps, 0)) == 0
    assert any(sp.cancel(A_diag[m1][3, j].subs(eps, 0)) != 0 for j in range(3))

    res = strip_coupled_multisector_eps_form(
        A_diag, sector_slices=[(0, 1), (1, 2), (2, 3), (3, 4)],
        vars_x=m2s, eps=eps, extra_subs=sq_subs, sqrt_pair=(sq_lam, lam),
    )
    res["time_s"] = time.perf_counter() - t0
    return res


def verify_gate_3A_6x6_polylog_elliptic_k3():
    """Gate 3A: 6x6 3-sector coupled Polylog(1x1) -> Elliptic(2x2) -> K3(3x3) 2-variable system."""
    t0 = time.perf_counter()
    x, y, eps = sp.symbols("x y eps")
    vars_xy = (x, y)

    d_planes = [("D0", x), ("D1", y), ("D2", 1 - x - y)]
    nbc_terms, _, _, _ = fold_mb_nbc_reduce(sp.Integer(1), d_planes, (x, y), init_m=(1, 1, 1))
    assert len(nbc_terms) == 3

    tau = sp.Function("tau")(x, y)
    t_k3 = sp.Function("t_k3")(x, y)
    A_seed = {}
    for v in vars_xy:
        M = sp.zeros(6, 6)
        M[1, 2] = eps * sp.diff(tau, v)
        M[3, 4] = eps * sp.diff(t_k3, v)
        M[4, 5] = eps * sp.diff(t_k3, v)
        M[1, 0] = -eps / (1 - x - y)
        M[3, 2] = eps / (x + y)
        A_seed[v] = M

    # Inject eps^{-2}, eps^{-1}, eps^0 multi-plane rational poles into all 3 off-diagonal sector blocks!
    T_scr = sp.eye(6)
    T_scr[1, 0] = (1 / eps) * (1 / (1 - x - y)) + 1 / x
    T_scr[2, 0] = 1 / (x + y)
    T_scr[3, 1] = (1 / eps) * (1 / (x + y))
    T_scr[4, 2] = 1 / (1 - x - y)
    T_scr[3, 0] = (1 / (eps ** 2)) * (1 / (x * y)) + (1 / eps) * (1 / (1 - x - y))
    T_scr[5, 0] = 1 / (x + y)
    T_scr_inv = T_scr.inv()

    A_raw = {}
    for v in vars_xy:
        M_r = T_scr * A_seed[v] * T_scr_inv + sp.diff(T_scr, v) * T_scr_inv
        A_raw[v] = sp.Matrix(6, 6, lambda i, j: sp.cancel(M_r[i, j]))

    res = strip_coupled_multisector_eps_form(
        A_raw, sector_slices=[(0, 1), (1, 3), (3, 6)], vars_x=vars_xy, eps=eps
    )
    res["nbc_basis_size"] = len(nbc_terms)
    res["time_s"] = time.perf_counter() - t0
    return res


def run_phase3_gates():
    print("=" * 78)
    print("PHASE 3 VERIFICATION: COUPLED MULTI-SECTOR N x N OFF-DIAGONAL STRIPPING")
    print("=" * 78)

    r30 = verify_gate_3_0_real_foldmb_sunrise_4d()
    print(
        f"[Gate 3.0 | REAL fold-mb 3-Mass Sunrise D=4-2e (4x4, 3 vars)] "
        f"strict_eps={r30['strict_eps_form']} | zero_curv={r30['zero_curvature']} (3/3 pairs) | "
        f"stats={r30['stats']} | {r30['time_s']:.3f}s"
    )
    assert r30["strict_eps_form"] is True and r30["zero_curvature"] is True

    r3a = verify_gate_3A_6x6_polylog_elliptic_k3()
    print(
        f"[Gate 3A  | 6x6 3-Sector Polylog->Elliptic->K3 (2 vars, eps^-2..0)] "
        f"strict_eps={r3a['strict_eps_form']} | zero_curv={r3a['zero_curvature']} | "
        f"nbc_terms={r3a['nbc_basis_size']} | stats={r3a['stats']} | {r3a['time_s']:.3f}s"
    )
    assert r3a["strict_eps_form"] is True and r3a["zero_curvature"] is True
    assert r3a["stats"]["rat_exact_integrals"] >= 5

    print("=" * 78)
    print("ALL PHASE 3 GATES PASSED WITH ZERO RESIDUAL & ZERO sp.integrate!")
    print("=" * 78)


if __name__ == "__main__":
    run_phase3_gates()



