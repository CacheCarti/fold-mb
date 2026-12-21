"""Multi-Scale Calabi-Yau, Hyperelliptic, and Coupled Multi-Sector Canonical eps-Form Engine.

Implements FOLD Blueprint C + Hodge-Parity detection (Sigma^T = (-1)^w Sigma),
Block-Hodge SO(2,k)/Sp(2k+2) period factorization, Grobner-free FLINT Lauricella F_C
Gauss-Manin construction, and Theorem 3.1 poset-ordered N x N multi-sector stripping.
"""

from __future__ import annotations

import time
from itertools import combinations
from math import lcm as _lcm
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import flint
import sympy as sp

from ._flint_rat import FlintRat, FlintRatRing

P_MOD = 2147483647  # 2^31 - 1


def _clear_matrix_denom(M: sp.Matrix, x: sp.Symbol):
    r = M.rows
    lcm_d = sp.Integer(1)
    for i in range(r):
        for j in range(r):
            _, d = sp.fraction(sp.together(M[i, j]))
            lcm_d = sp.lcm(lcm_d, d)
    lcm_d = sp.expand(lcm_d)
    P = sp.Matrix(r, r, lambda i, j: sp.expand(sp.cancel(M[i, j] * lcm_d)))
    return lcm_d, P


def _poly_coeffs_dict(expr: sp.Expr, x: sp.Symbol):
    expr = sp.expand(expr)
    if expr == 0:
        return {}
    return {deg[0]: sp.Rational(c) for deg, c in sp.Poly(expr, x).terms()}


def _gen_mons(n: int, max_d: int) -> List[Tuple[int, ...]]:
    res: List[Tuple[int, ...]] = []
    def rec(i: int, rem: int, cur: List[int]):
        if i == n - 1:
            for e in range(rem + 1):
                res.append(tuple(cur + [e]))
            return
        for e in range(rem + 1):
            rec(i + 1, rem - e, cur + [e])
    rec(0, max_d, [])
    return res


def _eps_laurent(expr: sp.Expr, eps: sp.Symbol):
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


def _nilpotency_index(M: sp.Matrix) -> Optional[int]:
    r = M.rows
    cur = M
    for k in range(1, r + 1):
        if all(sp.cancel(cur[i, j]) == 0 for i in range(r) for j in range(r)):
            return k
        cur = cur * M
    return None


def _build_pairing_entries(r, pairs, pair_idx, deg, max_eq_deg, D_dict, B_dicts, parity):
    stride_eq, stride_v = max_eq_deg + 1, deg + 1
    for (i, j) in pairs:
        eq_base = pair_idx[(i, j)] * stride_eq
        var_ij = pair_idx[(i, j)] * stride_v
        for kd, vd in D_dict.items():
            for m in range(1, deg + 1):
                yield eq_base + kd + m - 1, var_ij + m, vd * m
        for k in range(r):
            if not (k == j and parity == -1):
                vp = (k, j) if k <= j else (j, k)
                sgn = 1 if k <= j else parity
                vbase = pair_idx[vp] * stride_v
                for kb, vb in B_dicts[k][i].items():
                    for m in range(deg + 1):
                        yield eq_base + kb + m, vbase + m, sgn * vb
            if not (i == k and parity == -1):
                vp = (i, k) if i <= k else (k, i)
                sgn = 1 if i <= k else parity
                vbase = pair_idx[vp] * stride_v
                for kb, vb in B_dicts[k][j].items():
                    for m in range(deg + 1):
                        yield eq_base + kb + m, vbase + m, sgn * vb


def detect_hodge_pairing_flint(
    A0: sp.Matrix, x: sp.Symbol, max_deg: int = 6, max_pole_order: int = 2, p: int = P_MOD
) -> Optional[Dict[str, object]]:
    """Detect flat Hodge-parity pairing S(x) via flint.nmod_mat screening + flint.fmpz_mat lift."""
    r = A0.rows
    tr = sum(A0[i, i] for i in range(r)) / sp.Integer(r)
    A_hat = sp.Matrix(r, r, lambda i, j: sp.cancel(A0[i, j] - (tr if i == j else 0)))
    D_raw, _ = _clear_matrix_denom(A_hat, x)
    D_sf = sp.sqf_part(D_raw, x) if D_raw.has(x) else sp.Integer(1)
    dlog_D = sp.cancel(sp.diff(D_sf, x) / D_sf) if D_sf.has(x) else sp.Integer(0)

    for pole_k in range(0, max_pole_order + 1):
        shift = sp.Rational(pole_k, 2) * dlog_D
        A_eff = sp.Matrix(r, r, lambda i, j: sp.cancel(A_hat[i, j] - (shift if i == j else 0)))
        D_poly, B_mat = _clear_matrix_denom(A_eff, x)
        d_D = sp.Poly(D_poly, x).degree() if D_poly.has(x) else 0
        d_B = max((sp.Poly(B_mat[i, j], x).degree() if B_mat[i, j].has(x) else 0) for i in range(r) for j in range(r))
        D_dict = _poly_coeffs_dict(D_poly, x)
        B_dicts = [[_poly_coeffs_dict(B_mat[i, j], x) for j in range(r)] for i in range(r)]

        for parity in (-1, 1):
            pairs = [(i, j) for i in range(r) for j in range(i + (0 if parity == 1 else 1), r)]
            pair_idx = {pair: idx for idx, pair in enumerate(pairs)}
            for deg in range(0, max_deg + 1):
                n_vars = len(pairs) * (deg + 1)
                max_eq_deg = max(d_D + max(deg - 1, 0), d_B + deg)
                n_eqs = len(pairs) * (max_eq_deg + 1)
                rows_mod = [[0] * n_vars for _ in range(n_eqs)]
                for row, col, qv in _build_pairing_entries(r, pairs, pair_idx, deg, max_eq_deg, D_dict, B_dicts, parity):
                    rows_mod[row][col] = (rows_mod[row][col] + (int(qv.p) % p) * pow(int(qv.q) % p, -1, p)) % p
                _, nullity = flint.nmod_mat(rows_mod, p).nullspace()
                if nullity == 0:
                    continue
                entries = list(_build_pairing_entries(r, pairs, pair_idx, deg, max_eq_deg, D_dict, B_dicts, parity))
                den_lcm = 1
                for _, _, qv in entries:
                    den_lcm = _lcm(den_lcm, int(qv.q))
                M_z = flint.fmpz_mat(n_eqs, n_vars)
                for row, col, qv in entries:
                    M_z[row, col] = M_z[row, col] + int(qv.p) * (den_lcm // int(qv.q))
                ns_z, q_null = M_z.nullspace()
                for c_idx in range(q_null):
                    Q_c = sp.zeros(r, r)
                    for pi, (i, j) in enumerate(pairs):
                        pij = sum(sp.Integer(int(ns_z[pi * (deg + 1) + m, c_idx])) * x**m for m in range(deg + 1))
                        Q_c[i, j], Q_c[j, i] = pij, parity * pij
                    if Q_c.det() != 0:
                        S_c = sp.Matrix(r, r, lambda i, j: sp.cancel(Q_c[i, j] / (D_sf ** pole_k)))
                        res = sp.diff(S_c, x) + A_hat.T * S_c + S_c * A_hat
                        if all(sp.cancel(res[a, b]) == 0 for a in range(r) for b in range(r)):
                            return {
                                "parity": parity,
                                "kind": "symplectic" if parity == -1 else "orthogonal",
                                "sigma_hat": S_c, "deg": deg, "pole_order": pole_k,
                                "trace_A0": sp.cancel(tr * r),
                            }
    return None


def classify_sector_geometry(M0: sp.Matrix, z: sp.Symbol, is_theta: bool = True) -> Dict[str, object]:
    """Classify an irreducible r x r maximal-cut block at eps=0 via FOLD Hodge-Parity + nilpotency."""
    r = M0.rows
    A0 = sp.Matrix(r, r, lambda i, j: sp.cancel(M0[i, j] / z)) if is_theta else M0
    t0 = time.perf_counter()
    hp = detect_hodge_pairing_flint(A0, z)
    dt = time.perf_counter() - t0
    if hp is None:
        return {"geometry": "non_self_adjoint_or_reducible", "rank": r, "time_s": dt}
    nilp = None
    try:
        R0 = sp.Matrix(r, r, lambda i, j: sp.cancel(z * A0[i, j]).subs(z, 0))
        if not any(R0[i, j].has(sp.oo, sp.zoo, sp.nan) for i in range(r) for j in range(r)):
            nilp = _nilpotency_index(R0)
    except Exception:
        pass
    kind = hp["kind"]
    if r == 2 and kind == "symplectic":
        geom, hodge = "elliptic_CY1", (1, 1)
    elif r == 3 and kind == "orthogonal":
        geom, hodge = "K3_CY2", (1, 1, 1)
    elif r == 4 and kind == "symplectic":
        geom, hodge = ("genus2_hyperelliptic_Sp4", (2, 2)) if nilp == 2 else ("CY3", (1, 1, 1, 1))
    else:
        geom, hodge = f"CY_{r-1}_{kind}", tuple([1] * r)
    return {
        "geometry": geom, "rank": r, "hodge_numbers": hodge, "parity": hp["parity"],
        "kind": kind, "nilpotency_z0": nilp, "sigma_hat": hp["sigma_hat"],
        "sigma_deg": hp["deg"], "time_s": dt,
    }


def _flint_mat_mul(A, B, ring):
    m, k, n = len(A), len(B), len(B[0])
    out = [[ring._rat_zero for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for r in range(k):
            a = A[i][r]
            if not a.is_zero():
                for j in range(n):
                    b = B[r][j]
                    if not b.is_zero():
                        out[i][j] = out[i][j] + a * b
    return out


def _flint_lower_tri_inv(L, ring):
    """Exact O(r^3) forward-substitution inverse of a lower-triangular FlintRat matrix."""
    r = len(L)
    inv = [[ring._rat_zero for _ in range(r)] for _ in range(r)]
    for j in range(r):
        inv[j][j] = ring._rat_one / L[j][j]
        for i in range(j + 1, r):
            acc = ring._rat_zero
            for k in range(j, i):
                if not L[i][k].is_zero() and not inv[k][j].is_zero():
                    acc = acc + L[i][k] * inv[k][j]
            inv[i][j] = (-acc) / L[i][i]
    return inv


def wronskian_eps_form_cy(M_mat: sp.Matrix, z: sp.Symbol, eps: sp.Symbol) -> Dict[str, object]:
    """FOLD Blueprint C Gauss-Birkhoff Wronskian stripping + dynamic (m,d)-sweep in C-level FLINT."""
    r = M_mat.rows
    M0 = M_mat.subs(eps, 0)
    t_syms = [[sp.Function(f"t_{i}_{j}")(z) if j <= i else None for j in range(r)] for i in range(r)]
    max_shifts = max(16, 4 * r * r)
    g_pool = [sp.Function(f"g_{k}")(z) for k in range(max_shifts)]
    all_syms = [z, eps] + [t_syms[i][j] for i in range(r) for j in range(i + 1)] + g_pool

    ring = FlintRatRing(all_syms)
    eps_idx = 1
    eps_rat = ring.gen_rat(eps_idx)
    M_f = [[ring.from_sympy(M_mat[i, j]) for j in range(r)] for i in range(r)]
    M0_f = [[ring.from_sympy(M0[i, j]) for j in range(r)] for i in range(r)]
    T_W = [[ring.gen_rat(ring.sym_to_idx[t_syms[i][j]]) if j <= i else ring._rat_zero for j in range(r)] for i in range(r)]
    N_grif = [[T_W[i + 1][i + 1] / T_W[i][i] if j == i + 1 else ring._rat_zero for j in range(r)] for i in range(r)]

    T_W_inv = _flint_lower_tri_inv(T_W, ring)
    M_pert = [[M_f[i][j] - M0_f[i][j] for j in range(r)] for i in range(r)]
    P_mid = _flint_mat_mul(_flint_mat_mul(T_W_inv, M_pert, ring), T_W, ring)
    eps_pows = [eps_rat ** k for k in range(r)]
    M_cur = [
        [
            (eps_rat * N_grif[i][j] if j == i + 1 else ring._rat_zero)
            + (P_mid[i][j] * (eps_rat ** (j - i)) if not P_mid[i][j].is_zero() else ring._rat_zero)
            for j in range(r)
        ]
        for i in range(r)
    ]
    T_tot = [[T_W[i][j] * eps_pows[j] for j in range(r)] for i in range(r)]
    used_shift = False
    g_ptr, steps, max_steps = 0, 0, max(24, 4 * r * r)

    while steps < max_steps:
        bad = []
        for i in range(r):
            for j in range(r):
                mp, _ = M_cur[i][j].laurent_in_gen(eps_idx)
                if mp is not None and mp < 1:
                    bad.append((mp, i - j, i, j))
        if not bad:
            break
        used_shift = True
        m_target, d_target = min(bad, key=lambda b: (b[0], b[1]))[:2]
        eps_m = eps_rat ** m_target
        G = [[ring._rat_zero for _ in range(r)] for _ in range(r)]
        dG_th = [[ring._rat_zero for _ in range(r)] for _ in range(r)]
        for mp, d_ij, i, j in bad:
            if mp == m_target and d_ij == d_target:
                c_ij = M_cur[i][j].laurent_in_gen(eps_idx)[1][m_target]
                if g_ptr >= len(g_pool):
                    raise RuntimeError("Exceeded shift symbol pool in wronskian_eps_form_cy")
                G[i][j] = ring.gen_rat(ring.sym_to_idx[g_pool[g_ptr]])
                dG_th[i][j] = c_ij
                g_ptr += 1
        T_sh = [[(ring._rat_one if i == j else ring._rat_zero) + G[i][j] * eps_m for j in range(r)] for i in range(r)]
        T_inv = [[ring._rat_one if i == j else ring._rat_zero for j in range(r)] for i in range(r)]
        G_pow = G
        for k in range(1, (r - 1) // max(1, d_target) + 1):
            fac = (eps_rat ** (k * m_target)) if (k % 2 == 0) else -(eps_rat ** (k * m_target))
            for i in range(r):
                for j in range(r):
                    if not G_pow[i][j].is_zero():
                        T_inv[i][j] = T_inv[i][j] + G_pow[i][j] * fac
            G_pow = _flint_mat_mul(G_pow, G, ring)
        M_sh = _flint_mat_mul(M_cur, T_sh, ring)
        for i in range(r):
            for j in range(r):
                if not dG_th[i][j].is_zero():
                    M_sh[i][j] = M_sh[i][j] - dG_th[i][j] * eps_m
        M_cur = _flint_mat_mul(T_inv, M_sh, ring)
        T_tot = _flint_mat_mul(T_tot, T_sh, ring)
        steps += 1

    is_strict = all(
        (mp is None or mp >= 1)
        for i in range(r) for j in range(r)
        for mp in [M_cur[i][j].laurent_in_gen(eps_idx)[0]]
    )
    return {
        "M_can": sp.Matrix(r, r, lambda i, j: M_cur[i][j].to_sympy()),
        "M_tilde": sp.Matrix(r, r, lambda i, j: (M_cur[i][j] / eps_rat).to_sympy()),
        "T_total": sp.Matrix(r, r, lambda i, j: T_tot[i][j].to_sympy()),
        "N_griffiths": sp.Matrix(r, r, lambda i, j: N_grif[i][j].to_sympy()),
        "strict_eps_form": is_strict, "used_shift": used_shift, "sweep_steps": steps,
    }


def _flint_mat_inv(A, ring):
    """Exact Gauss-Jordan inverse of a small g x g FlintRat matrix."""
    g = len(A)
    aug = [list(A[i]) + [ring._rat_one if i == j else ring._rat_zero for j in range(g)] for i in range(g)]
    for col in range(g):
        piv = next(row for row in range(col, g) if not aug[row][col].is_zero())
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = ring._rat_one / aug[col][col]
        for j in range(col, 2 * g):
            aug[col][j] = aug[col][j] * inv_p
        for row in range(g):
            if row != col and not aug[row][col].is_zero():
                fac = aug[row][col]
                for j in range(col, 2 * g):
                    aug[row][j] = aug[row][j] - fac * aug[col][j]
    return [aug[i][g:] for i in range(g)]


def block_siegel_eps_form_genus_g(A_mat: sp.Matrix, x: sp.Symbol, eps: sp.Symbol, g: int = 2) -> Dict[str, object]:
    """FOLD Blueprint C Block-Siegel Sp(2g) stripping in C-level FLINT."""
    r = 2 * g
    A0 = A_mat.subs(eps, 0)
    A_syms = [[sp.Function(f"A_{i}_{j}")(x) for j in range(g)] for i in range(g)]
    S_syms = [[sp.Function(f"S_{min(i,j)}_{max(i,j)}")(x) for j in range(g)] for i in range(g)]
    G_syms = [[sp.Function(f"G_{i}_{j}")(x) for j in range(g)] for i in range(g)]
    uniq_S = [S_syms[i][j] for i in range(g) for j in range(i, g)]
    all_syms = [x, eps] + [A_syms[i][j] for i in range(g) for j in range(g)] + uniq_S + [G_syms[i][j] for i in range(g) for j in range(g)]

    ring = FlintRatRing(all_syms)
    eps_idx = 1
    eps_rat = ring.gen_rat(eps_idx)
    A_f = [[ring.from_sympy(A_mat[i, j]) for j in range(r)] for i in range(r)]
    A0_f = [[ring.from_sympy(A0[i, j]) for j in range(r)] for i in range(r)]
    # Check A0 in sp(2g): A0_22 == -A0_11^T, A0_12^T == A0_12, A0_21^T == A0_21
    for i in range(g):
        for j in range(g):
            if not (A0_f[g + i][g + j] + A0_f[j][i]).is_zero() or not (A0_f[i][g + j] - A0_f[j][g + i]).is_zero() or not (A0_f[g + i][j] - A0_f[g + j][i]).is_zero():
                raise ValueError("A0 must lie in sp(2g)")

    A1_f = [[(A_f[i][j] - A0_f[i][j]) for j in range(r)] for i in range(r)]  # already eps * A1_pert
    A_blk = [[ring.gen_rat(ring.sym_to_idx[A_syms[i][j]]) for j in range(g)] for i in range(g)]
    S_blk = [[ring.gen_rat(ring.sym_to_idx[S_syms[i][j]]) for j in range(g)] for i in range(g)]
    G_blk = [[ring.gen_rat(ring.sym_to_idx[G_syms[i][j]]) for j in range(g)] for i in range(g)]
    A_inv = _flint_mat_inv(A_blk, ring)
    A_invT = [[A_inv[j][i] for j in range(g)] for i in range(g)]
    A_T = [[A_blk[j][i] for j in range(g)] for i in range(g)]
    C_blk = _flint_mat_mul(A_invT, S_blk, ring)
    SA_inv = _flint_mat_mul(S_blk, A_inv, ring)

    T1 = [[A_blk[i][j] if i < g and j < g else (C_blk[i - g][j] if i >= g and j < g else (eps_rat * A_invT[i - g][j - g] if i >= g and j >= g else ring._rat_zero)) for j in range(r)] for i in range(r)]
    inv_e = ring._rat_one / eps_rat
    T1_inv = [[A_inv[i][j] if i < g and j < g else (-SA_inv[i - g][j] * inv_e if i >= g and j < g else (A_T[i - g][j - g] * inv_e if i >= g and j >= g else ring._rat_zero)) for j in range(r)] for i in range(r)]

    A0_12 = [[A0_f[i][g + j] for j in range(g)] for i in range(g)]
    ur = _flint_mat_mul(_flint_mat_mul(A_inv, A0_12, ring), A_invT, ring)
    A1_step = _flint_mat_mul(_flint_mat_mul(T1_inv, A1_f, ring), T1, ring)
    for i in range(g):
        for j in range(g):
            A1_step[i][g + j] = A1_step[i][g + j] + eps_rat * ur[i][j]

    A1_0_ll = [[A1_step[g + i][j].laurent_in_gen(eps_idx)[1].get(0, ring._rat_zero) for j in range(g)] for i in range(g)]
    T2 = [[(ring._rat_one if i == j else ring._rat_zero) if not (i >= g and j < g) else G_blk[i - g][j] for j in range(r)] for i in range(r)]
    T2_inv = [[(ring._rat_one if i == j else ring._rat_zero) if not (i >= g and j < g) else -G_blk[i - g][j] for j in range(r)] for i in range(r)]
    M_t2 = _flint_mat_mul(A1_step, T2, ring)
    for i in range(g):
        for j in range(g):
            M_t2[g + i][j] = M_t2[g + i][j] - A1_0_ll[i][j]
    A_can = _flint_mat_mul(T2_inv, M_t2, ring)

    is_strict = all(
        (mp is None or mp >= 1)
        for i in range(r) for j in range(r)
        for mp in [A_can[i][j].laurent_in_gen(eps_idx)[0]]
    )
    return {
        "A_can": sp.Matrix(r, r, lambda i, j: A_can[i][j].to_sympy()),
        "A_tilde": sp.Matrix(r, r, lambda i, j: (A_can[i][j] / eps_rat).to_sympy()),
        "T1": sp.Matrix(r, r, lambda i, j: T1[i][j].to_sympy()),
        "T2": sp.Matrix(r, r, lambda i, j: T2[i][j].to_sympy()),
        "strict_eps_form": is_strict,
    }


def build_U_K3(t_vec: Sequence[sp.Expr], eta: sp.Matrix) -> sp.Matrix:
    """Exact SO(2, k) block-upper period matrix U(t) for k-parameter K3 (h=(1, k, 1))."""
    k = len(t_vec)
    t = sp.Matrix(t_vec)
    U = sp.zeros(k + 2, k + 2)
    U[0, 0], U[0, k + 1], U[k + 1, k + 1] = sp.Integer(1), (t.T * eta * t)[0, 0] / sp.Integer(2), sp.Integer(1)
    eta_t = eta * t
    for i in range(k):
        U[0, 1 + i], U[1 + i, 1 + i], U[1 + i, k + 1] = t[i], sp.Integer(1), eta_t[i]
    return U


def build_U_CY3(t_vec: Sequence[sp.Expr], F0_val: sp.Expr, grad_F0: Sequence[sp.Expr], hess_F0: sp.Matrix) -> sp.Matrix:
    """Exact Sp(2k+2) block-upper period matrix U(t) for k-parameter CY_3 (h=(1, k, k, 1))."""
    k = len(t_vec)
    t, gF, H = sp.Matrix(t_vec), sp.Matrix(grad_F0), sp.Matrix(hess_F0)
    r = 2 * k + 2
    U = sp.zeros(r, r)
    U[0, 0], U[0, r - 1], U[r - 1, r - 1] = sp.Integer(1), 2 * F0_val - (t.T * gF)[0, 0], sp.Integer(1)
    Ht = H * t
    for i in range(k):
        U[0, 1 + i], U[0, 1 + k + i] = t[i], gF[i]
        U[1 + i, 1 + i], U[1 + i, r - 1] = sp.Integer(1), gF[i] - Ht[i]
        U[1 + k + i, 1 + k + i], U[1 + k + i, r - 1] = sp.Integer(1), -t[i]
        for j in range(k):
            U[1 + i, 1 + k + j] = H[i, j]
    return U


def lauricella_fc_gm_modp(L: int, z_vals: Sequence[int], eps_val: int, p: int = P_MOD) -> Dict[str, object]:
    """Build exact 2^(L+1) x 2^(L+1) multi-mass banana Lauricella F_C GM connection mod p
    via Grobner-free flint.nmod_mat elimination and certify exact zero curvature for all pairs.
    """
    t0 = time.perf_counter()
    n = L + 1
    sqfree = [tuple(1 if i in comb else 0 for i in range(n)) for k in range(n + 1) for comb in combinations(range(n), k)]
    sq_idx, N = {t: i for i, t in enumerate(sqfree)}, len(sqfree)
    a1, a2 = (1 + L * eps_val) % p, (1 + (L - 1) * eps_val) % p

    def mul_p(d1, d2):
        out = {}
        for k1, v1 in d1.items():
            for k2, v2 in d2.items():
                k = tuple(k1[i] + k2[i] for i in range(n))
                out[k] = (out.get(k, 0) + v1 * v2) % p
        return {k: v for k, v in out.items() if v}

    def add_p(d1, d2, sc=1):
        out = dict(d1)
        for k, v in d2.items():
            nv = (out.get(k, 0) + sc * v) % p
            if nv: out[k] = nv
            elif k in out: del out[k]
        return out

    z0 = (0,) * n
    th_v = lambda i: {tuple(1 if j == i else 0 for j in range(n)): 1}
    Th_p1, Th_p2 = {z0: a1}, {z0: a2}
    for i in range(n):
        Th_p1, Th_p2 = add_p(Th_p1, th_v(i)), add_p(Th_p2, th_v(i))
    Th_quad = mul_p(Th_p1, Th_p2)

    eq_data, non_sq_set = [], set()
    for T in _gen_mons(n, n - 1):
        for a in range(n):
            t1a, t1b = list(T), list(T)
            t1a[a] += 2; t1b[a] += 1
            P0 = add_p({tuple(t1a): 1}, {tuple(t1b): eps_val % p})
            pref = {z0: 1}
            for b in range(n):
                for _ in range(T[b]):
                    pref = mul_p(pref, add_p(th_v(b), {z0: 1}) if b == a else th_v(b))
            Pz = mul_p(pref, Th_quad)
            eq_data.append((a, P0, Pz))
            non_sq_set.update(m for m in P0 if m not in sq_idx)
            non_sq_set.update(m for m in Pz if m not in sq_idx)

    non_sq = sorted(non_sq_set)
    nsq_idx, n_nsq, n_eqs = {m: i for i, m in enumerate(non_sq)}, len(non_sq), len(eq_data)
    L_rows, R_rows = [[0] * n_nsq for _ in range(n_eqs)], [[0] * N for _ in range(n_eqs)]
    dL_rows = [[[0] * n_nsq for _ in range(n_eqs)] for _ in range(n)]
    dR_rows = [[[0] * N for _ in range(n_eqs)] for _ in range(n)]
    for ri, (a, P0, Pz) in enumerate(eq_data):
        za = z_vals[a] % p
        for m, v in P0.items():
            if m in nsq_idx: L_rows[ri][nsq_idx[m]] = (L_rows[ri][nsq_idx[m]] + v) % p
            else: R_rows[ri][sq_idx[m]] = (R_rows[ri][sq_idx[m]] - v) % p
        for m, v in Pz.items():
            zv = (za * v) % p
            if m in nsq_idx:
                ci = nsq_idx[m]; L_rows[ri][ci] = (L_rows[ri][ci] - zv) % p; dL_rows[a][ri][ci] = (dL_rows[a][ri][ci] - zv) % p
            else:
                ci = sq_idx[m]; R_rows[ri][ci] = (R_rows[ri][ci] + zv) % p; dR_rows[a][ri][ci] = (dR_rows[a][ri][ci] + zv) % p

    rref_T, rk = flint.nmod_mat([[L_rows[r][c] for r in range(n_eqs)] for c in range(n_nsq)], p).rref()
    assert rk == n_nsq
    piv = [next(c for c in range(n_eqs) if int(rref_T[r, c]) != 0) for r in range(n_nsq)]
    L_sq = flint.nmod_mat([L_rows[r] for r in piv], p)
    X = L_sq.solve(flint.nmod_mat([R_rows[r] for r in piv], p))
    dX = [L_sq.solve(flint.nmod_mat([dR_rows[a][r] for r in piv], p) - flint.nmod_mat([dL_rows[a][r] for r in piv], p) * X) for a in range(n)]

    M_list, dM = [], [[None] * n for _ in range(n)]
    for a in range(n):
        Mr, dMr = [[0] * N for _ in range(N)], [[[0] * N for _ in range(N)] for _ in range(n)]
        for i, S in enumerate(sqfree):
            tgt = tuple(S[d] + (1 if d == a else 0) for d in range(n))
            if tgt in sq_idx: Mr[i][sq_idx[tgt]] = 1
            else:
                ti = nsq_idx[tgt]
                for j in range(N):
                    Mr[i][j] = int(X[ti, j])
                    for c in range(n): dMr[c][i][j] = int(dX[c][ti, j])
        M_list.append(flint.nmod_mat(Mr, p))
        for c in range(n): dM[c][a] = flint.nmod_mat(dMr[c], p)

    zero_curv = all(
        int((dM[a][b] - dM[b][a] + M_list[b] * M_list[a] - M_list[a] * M_list[b])[i, j]) == 0
        for a in range(n) for b in range(a + 1, n) for i in range(N) for j in range(N)
    )
    return {"L": L, "n_vars": n, "rank": N, "zero_curvature": zero_curv, "time_s": time.perf_counter() - t0, "M_list": M_list}


def _mpoly_lcm(a, b):
    if a.is_one(): return b
    if b.is_one(): return a
    return (a // a.gcd(b)) * b


def _solve_flint_1form_mpoly(A_p, B_ps, rhs_ps, n_mons, k, p=P_MOD):
    """Pure C-level flint.fmpq_mpoly -> flint.nmod_mat -> flint.fmpz_mat 1-form solver."""
    A_d = A_p.to_dict()
    B_ds = [bp.to_dict() for bp in B_ps]
    eq_mon_idx, all_eq_mons, eq_dicts = {}, [], []

    def get_row(key):
        idx = eq_mon_idx.get(key)
        if idx is None:
            idx = len(all_eq_mons)
            eq_mon_idx[key] = idx
            all_eq_mons.append(key)
        return idx

    for a in range(k):
        rhs_d = rhs_ps[a].to_dict()
        for m in rhs_d:
            get_row((a, m))
        cc = {}
        for ci, nm in enumerate(n_mons):
            nma = nm[a]
            if nma > 0:
                nmm = list(nm); nmm[a] -= 1
                for dm, dv in A_d.items():
                    row = get_row((a, tuple(nmm[t] + dm[t] for t in range(k))))
                    prev = cc.get((row, ci))
                    cc[(row, ci)] = dv * nma if prev is None else prev + dv * nma
            for dm, dv in B_ds[a].items():
                row = get_row((a, tuple(nm[t] + dm[t] for t in range(k))))
                prev = cc.get((row, ci))
                cc[(row, ci)] = -dv if prev is None else prev - dv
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
        return None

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
        sc = int(ns_z[n_vars, c])
        if sc != 0:
            return {nm: flint.fmpq(int(ns_z[ci, c]), sc) for ci, nm in enumerate(n_mons) if int(ns_z[ci, c]) != 0}
    return None


def _integrate_rat_flint_core(R_rats: Sequence[FlintRat], p: int = P_MOD) -> Optional[FlintRat]:
    """Core C-level fmpq_mpoly rational 1-form integrator (returns FlintRat or None)."""
    ring = R_rats[0].ring
    k = len(R_rats)
    if all(r.is_zero() for r in R_rats):
        return ring._rat_zero
    lcm_Q = ring.one
    for r in R_rats:
        lcm_Q = _mpoly_lcm(lcm_Q, r.den)
    D_ant = ring.one
    for fac, mult in lcm_Q.factor_squarefree()[1]:
        if mult >= 2:
            D_ant = D_ant * (fac ** (mult - 1))
    D2 = D_ant * D_ant
    den_c, R_scaled = ring.one, []
    for a in range(k):
        ra = R_rats[a] * FlintRat(ring, D2, ring.one)
        R_scaled.append(ra)
        den_c = _mpoly_lcm(den_c, ra.den)
    rhs_ps = [ra.num * (den_c // ra.den) for ra in R_scaled]
    d_base = D_ant.total_degree() + den_c.total_degree()
    deg_b = max([0] + [rp.total_degree() - d_base + 1 for rp in rhs_ps if not rp.is_zero()])
    n_mons = [m for m in _gen_mons(k, deg_b) if not D_ant.is_one() or sum(m) > 0]
    if not n_mons:
        return None
    N_dict = _solve_flint_1form_mpoly(
        D_ant * den_c, [D_ant.derivative(a) * den_c for a in range(k)], rhs_ps, n_mons, k, p
    )
    if N_dict is None:
        return None
    F_rat = FlintRat(ring, ring.poly(N_dict), D_ant)
    return F_rat if all((R_rats[a] - F_rat.deriv(a)).is_zero() for a in range(k)) else None


def integrate_exact_rational_1form_flint(R_list: Sequence[sp.Expr], vars_x: Sequence[sp.Symbol], p: int = P_MOD):
    """Solve d_a(N(x)/D_ant(x)) == R_a(x) via C-level flint.fmpq_mpoly (zero sp.integrate)."""
    ring = FlintRatRing(vars_x)
    R_rats = [ring.from_sympy(r) for r in R_list]
    F_r = _integrate_rat_flint_core(R_rats, p=p)
    if F_r is not None:
        return F_r.to_sympy(), [sp.Integer(0)] * len(vars_x)
    return sp.Integer(0), list(R_list)


def _integrate_sqrt_flint_core(R_rats: Sequence[FlintRat], delta_p, sq_idx: int, p: int = P_MOD) -> Optional[FlintRat]:
    """Core C-level fmpq_mpoly sqrt(delta) 1-form integrator (returns FlintRat or None)."""
    ring = R_rats[0].ring
    k = len(R_rats)
    sq_rat = ring.gen_rat(sq_idx)
    base_ring = FlintRatRing(ring.syms[:k])
    R_base: List[FlintRat] = []
    for r in R_rats:
        rc = r * sq_rat
        if (not rc.num.is_zero() and rc.num.degrees()[sq_idx] > 0) or rc.den.degrees()[sq_idx] > 0:
            return None
        num_b = base_ring.poly({m[:k]: c for m, c in rc.num.to_dict().items()})
        den_b = base_ring.poly({m[:k]: c for m, c in rc.den.to_dict().items()})
        R_base.append(FlintRat(base_ring, num_b, den_b, reduced=True))

    del_b = base_ring.poly({m[:k]: c for m, c in delta_p.to_dict().items()})
    lcm_Q = base_ring.one
    for r in R_base:
        lcm_Q = _mpoly_lcm(lcm_Q, (r * FlintRat(base_ring, del_b, base_ring.one)).den)
    D_ant = base_ring.one
    for fac, mult in lcm_Q.factor_squarefree()[1]:
        if mult >= 2:
            D_ant = D_ant * (fac ** (mult - 1))
    D2_del = D_ant * D_ant * del_b
    den_c, R_scaled = base_ring.one, []
    for a in range(k):
        ra = R_base[a] * FlintRat(base_ring, D2_del, base_ring.one)
        R_scaled.append(ra)
        den_c = _mpoly_lcm(den_c, ra.den)
    rhs_ps = [ra.num * (den_c // ra.den) for ra in R_scaled]
    d_base = D_ant.total_degree() + del_b.total_degree() + den_c.total_degree()
    deg_b = max([0] + [rp.total_degree() - d_base + 1 for rp in rhs_ps if not rp.is_zero()])
    n_mons = _gen_mons(k, deg_b)
    half = flint.fmpq(1, 2)
    B_ps = [(D_ant.derivative(a) * del_b + D_ant * del_b.derivative(a) * half) * den_c for a in range(k)]
    N_dict = _solve_flint_1form_mpoly(D_ant * del_b * den_c, B_ps, rhs_ps, n_mons, k, p)
    if N_dict is None:
        return None
    pad = (0,) * (len(ring.syms) - k)
    N_full = ring.poly({m + pad: c for m, c in N_dict.items()})
    D_full = ring.poly({m + pad: c for m, c in D_ant.to_dict().items()})
    return FlintRat(ring, N_full, D_full * ring.gens[sq_idx])


def integrate_exact_sqrt_1form_flint(
    R_list: Sequence[sp.Expr], vars_x: Sequence[sp.Symbol], sq_sym: sp.Expr, delta_poly: sp.Expr, p: int = P_MOD
):
    """Solve d_a(N(x)/(D_ant(x)*sq_sym)) == R_a(x) where sq_sym^2 == delta_poly via C-level FLINT."""
    ring = FlintRatRing(list(vars_x) + [sq_sym])
    k = len(vars_x)
    R_rats = [ring.from_sympy(r) for r in R_list]
    del_p = ring.from_sympy_poly(delta_poly)
    F_alg = _integrate_sqrt_flint_core(R_rats, del_p, sq_idx=k, p=p)
    if F_alg is not None:
        half = flint.fmpq(1, 2)
        dsq = [FlintRat(ring, del_p.derivative(a) * ring.gens[k] * half, del_p) for a in range(k)]
        if all((R_rats[a] - F_alg.deriv(a, {k: dsq[a]})).is_zero() for a in range(k)):
            return F_alg.to_sympy(), [sp.Integer(0)] * k
    return sp.Integer(0), list(R_list)


def _build_strip_ring(A_dict, vars_x, eps, deriv_subs, sqrt_pair):
    """Build FlintRatRing and chain_rules for all atoms appearing in A_dict."""
    k = len(vars_x)
    N = A_dict[vars_x[0]].rows
    base_set = set(vars_x) | {eps}
    aux_atoms, seen_aux = [], set()

    def _scan(expr):
        derivs = expr.atoms(sp.Derivative)
        for at in expr.atoms(sp.Derivative, sp.Function, sp.Symbol):
            if at in base_set or at in seen_aux:
                continue
            if isinstance(at, sp.Function) and any(d.expr == at for d in derivs):
                continue
            seen_aux.add(at)
            aux_atoms.append(at)

    for xv in vars_x:
        mat = A_dict[xv]
        for ri in range(N):
            for cj in range(N):
                if mat[ri, cj] != 0:
                    _scan(mat[ri, cj])
    if sqrt_pair is not None and sqrt_pair[0] not in seen_aux:
        seen_aux.add(sqrt_pair[0])
        aux_atoms.append(sqrt_pair[0])
    for rhs_e in deriv_subs.values():
        _scan(rhs_e)

    all_syms = list(vars_x) + [eps] + aux_atoms
    ring = FlintRatRing(all_syms)
    chain_rules = [{} for _ in range(k)]
    for g_idx in range(k + 1, len(all_syms)):
        g_sym = all_syms[g_idx]
        for a, xv in enumerate(vars_x):
            d_expr = sp.diff(g_sym, xv)
            if d_expr in deriv_subs:
                chain_rules[a][g_idx] = ring.from_sympy(deriv_subs[d_expr])
            elif d_expr != 0 and d_expr in ring.sym_to_idx:
                chain_rules[a][g_idx] = ring.gen_rat(ring.sym_to_idx[d_expr])
    return ring, chain_rules


def _sparse_block_update_flint(A_cur, T_tot, C_m, X_blk, eps_m, ri0, ri1, rj0, rj1, k, N):
    """Apply T = I + eps^m X E_{i,j} to A_cur and T_tot in O(N * b^2) C-level FlintRat ops."""
    hi, wj = ri1 - ri0, rj1 - rj0
    Y_blk = [[X_blk[u][v] * eps_m for v in range(wj)] for u in range(hi)]
    for a in range(k):
        Aa = A_cur[a]
        for u in range(hi):
            for v in range(wj):
                acc = Aa[ri0 + u][rj0 + v] - C_m[a][u][v] * eps_m
                for r_i in range(hi):
                    if not Aa[ri0 + u][ri0 + r_i].is_zero() and not Y_blk[r_i][v].is_zero():
                        acc = acc + Aa[ri0 + u][ri0 + r_i] * Y_blk[r_i][v]
                for r_j in range(wj):
                    if not Y_blk[u][r_j].is_zero() and not Aa[rj0 + r_j][rj0 + v].is_zero():
                        acc = acc - Y_blk[u][r_j] * Aa[rj0 + r_j][rj0 + v]
                Aa[ri0 + u][rj0 + v] = acc
        for ri in range(ri1, N):
            for v in range(wj):
                acc = Aa[ri][rj0 + v]
                for u in range(hi):
                    if not Aa[ri][ri0 + u].is_zero() and not Y_blk[u][v].is_zero():
                        acc = acc + Aa[ri][ri0 + u] * Y_blk[u][v]
                Aa[ri][rj0 + v] = acc
        for u in range(hi):
            for cj in range(0, rj0):
                acc = Aa[ri0 + u][cj]
                for v in range(wj):
                    if not Y_blk[u][v].is_zero() and not Aa[rj0 + v][cj].is_zero():
                        acc = acc - Y_blk[u][v] * Aa[rj0 + v][cj]
                Aa[ri0 + u][cj] = acc
    for ri in range(N):
        for v in range(wj):
            acc = T_tot[ri][rj0 + v]
            for u in range(hi):
                if not T_tot[ri][ri0 + u].is_zero() and not Y_blk[u][v].is_zero():
                    acc = acc + T_tot[ri][ri0 + u] * Y_blk[u][v]
            T_tot[ri][rj0 + v] = acc


def _integrate_entry_flint(R_uv, ring, base_ring, pad, k, sq_idx, delta_p, chain_rules, stats):
    is_rat = all(
        all(d == 0 for d in r.num.degrees()[k:]) and all(d == 0 for d in r.den.degrees()[k:])
        for r in R_uv if not r.is_zero()
    )
    if is_rat:
        R_b = [
            FlintRat(
                base_ring,
                base_ring.poly({m[:k]: c for m, c in r.num.to_dict().items()}),
                base_ring.poly({m[:k]: c for m, c in r.den.to_dict().items()}),
                reduced=True,
            )
            for r in R_uv
        ]
        F_b = _integrate_rat_flint_core(R_b)
        if F_b is not None:
            stats["rat_exact_integrals"] += 1
            return FlintRat(
                ring,
                ring.poly({m + pad: c for m, c in F_b.num.to_dict().items()}),
                ring.poly({m + pad: c for m, c in F_b.den.to_dict().items()}),
                reduced=True,
            )
    if sq_idx is not None and delta_p is not None:
        F_sq = _integrate_sqrt_flint_core(R_uv, delta_p, sq_idx)
        if F_sq is not None and all((R_uv[a] - F_sq.deriv(a, chain_rules[a])).is_zero() for a in range(k)):
            stats["sqrt_exact_integrals"] += 1
            return F_sq
    raise NotImplementedError("Non-rational/non-sqrt transcendental primitive requires SymPy fallback")


def strip_coupled_multisector_eps_form(
    A_dict: Mapping[sp.Symbol, sp.Matrix],
    sector_slices: Sequence[Tuple[int, int]],
    vars_x: Sequence[sp.Symbol],
    eps: sp.Symbol,
    extra_subs: Optional[Dict[sp.Expr, sp.Expr]] = None,
    sqrt_pair: Optional[Tuple[sp.Expr, sp.Expr]] = None,
) -> Dict[str, object]:
    """Theorem 3.1: Poset-ordered N x N multi-sector off-diagonal coupling stripping (C-level FLINT)."""
    vars_x = tuple(vars_x)
    k, M = len(vars_x), len(sector_slices)
    N = A_dict[vars_x[0]].rows
    deriv_subs = dict(extra_subs or {})
    stats = {"blocks_stripped": 0, "rat_exact_integrals": 0, "sqrt_exact_integrals": 0, "trans_primitives": 0}

    ring, chain_rules = _build_strip_ring(A_dict, vars_x, eps, deriv_subs, sqrt_pair)
    eps_idx = k
    eps_rat = ring.gen_rat(eps_idx)
    sq_idx = ring.sym_to_idx[sqrt_pair[0]] if sqrt_pair is not None else None
    delta_p = ring.from_sympy_poly(sqrt_pair[1]) if sqrt_pair is not None else None
    base_ring, pad = FlintRatRing(vars_x), (0,) * (len(ring.syms) - k)

    A_cur = [[[ring.from_sympy(A_dict[xv][ri, cj]) for cj in range(N)] for ri in range(N)] for xv in vars_x]
    T_tot = [[ring._rat_one if ri == cj else ring._rat_zero for cj in range(N)] for ri in range(N)]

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
                        mp, _ = A_cur[a][ri0 + u][rj0 + v].laurent_in_gen(eps_idx)
                        if mp is not None and mp < m_min:
                            m_min = mp
            if m_min > 0:
                continue

            for m_pow in range(m_min, 1):
                C_m = [[[ring._rat_zero for _ in range(wj)] for _ in range(hi)] for _ in range(k)]
                has_nz = False
                for a in range(k):
                    for u in range(hi):
                        for v in range(wj):
                            val = A_cur[a][ri0 + u][rj0 + v].laurent_in_gen(eps_idx)[1].get(m_pow)
                            if val is not None and not val.is_zero():
                                C_m[a][u][v], has_nz = val, True
                if not has_nz:
                    continue
                stats["blocks_stripped"] += 1

                for a in range(k):
                    for b in range(a + 1, k):
                        for u in range(hi):
                            for v in range(wj):
                                if not (C_m[b][u][v].deriv(a, chain_rules[a]) - C_m[a][u][v].deriv(b, chain_rules[b])).is_zero():
                                    raise ValueError(f"Block ({i_sec},{j_sec}) at m={m_pow} not closed!")

                X_blk = [[ring._rat_zero for _ in range(wj)] for _ in range(hi)]
                for u in range(hi):
                    for v in range(wj):
                        R_uv = [C_m[a][u][v] for a in range(k)]
                        if not all(r.is_zero() for r in R_uv):
                            X_blk[u][v] = _integrate_entry_flint(R_uv, ring, base_ring, pad, k, sq_idx, delta_p, chain_rules, stats)

                _sparse_block_update_flint(A_cur, T_tot, C_m, X_blk, eps_rat ** m_pow, ri0, ri1, rj0, rj1, k, N)

    is_strict = all(
        (mp is None or mp >= 1)
        for a in range(k) for ri in range(N) for cj in range(N)
        for mp in [A_cur[a][ri][cj].laurent_in_gen(eps_idx)[0]]
    )
    zero_curv = True
    for a in range(k):
        for b in range(a + 1, k):
            Aa, Ab = A_cur[a], A_cur[b]
            for ri in range(N):
                for cj in range(N):
                    acc = Ab[ri][cj].deriv(a, chain_rules[a]) - Aa[ri][cj].deriv(b, chain_rules[b])
                    for mid in range(N):
                        if not Ab[ri][mid].is_zero() and not Aa[mid][cj].is_zero():
                            acc = acc + Ab[ri][mid] * Aa[mid][cj]
                        if not Aa[ri][mid].is_zero() and not Ab[mid][cj].is_zero():
                            acc = acc - Aa[ri][mid] * Ab[mid][cj]
                    if not acc.is_zero():
                        zero_curv = False
                        break

    return {
        "A_can": {vars_x[a]: sp.Matrix(N, N, lambda ri, cj: A_cur[a][ri][cj].to_sympy()) for a in range(k)},
        "T_total": sp.Matrix(N, N, lambda ri, cj: T_tot[ri][cj].to_sympy()),
        "strict_eps_form": is_strict, "zero_curvature": zero_curv,
        "stats": stats, "deriv_subs": deriv_subs,
    }







