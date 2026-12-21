"""Unit and integration tests for fold_mb.cy_epsform (v2.0.0 Multi-Scale CY & Multi-Sector Engine)."""

import sympy as sp
import fold_mb
from fold_mb import (
    block_siegel_eps_form_genus_g,
    build_sunset_diff_eq,
    build_U_CY3,
    build_U_K3,
    classify_sector_geometry,
    integrate_exact_rational_1form_flint,
    integrate_exact_sqrt_1form_flint,
    lauricella_fc_gm_modp,
    strip_coupled_multisector_eps_form,
    wronskian_eps_form_cy,
)


def test_version_and_exports():
    assert fold_mb.__version__ == "2.0.0"


def test_hodge_classify_and_wronskian_elliptic_k3():
    z, eps = sp.symbols("z eps")
    # L=2 equal-mass sunrise companion M0
    M0_2 = sp.Matrix([
        [0, 1],
        [-z * (9 * z - 3) / ((1 - z) * (1 - 9 * z)), -z * (18 * z - 10) / ((1 - z) * (1 - 9 * z))],
    ])
    info2 = classify_sector_geometry(M0_2, z, is_theta=True)
    assert info2["geometry"] == "elliptic_CY1"
    assert info2["kind"] == "symplectic"
    assert info2["nilpotency_z0"] == 2

    M_eps2 = M0_2 + sp.Matrix([[0, 0], [eps**2 * z / (1 - 9 * z), eps / (1 - z)]])
    res2 = wronskian_eps_form_cy(M_eps2, z, eps)
    assert res2["strict_eps_form"] is True

    # Also test L=5 CY_4 (5x5) dynamic (m,d)-sweep (catches quadratic cross-spillover at m<0)
    from scripts.phase1_cy_wronskian_1var import derive_banana_pf_flint
    M0_5, _ = derive_banana_pf_flint(5, z, max_z_deg=7, N_terms=60)
    Me5 = M0_5.copy()
    for j in range(5):
        Me5[4, j] += (eps ** (5 - j)) * sp.Rational(5 - j, 1) * z / (1 - 36 * z)
    Me5[4, 4] += eps / (1 - z)
    res5 = wronskian_eps_form_cy(Me5, z, eps)
    assert res5["strict_eps_form"] is True


def test_genus2_block_siegel_sp4():
    x, eps = sp.symbols("x eps")
    P = sp.Matrix([[1 / (1 - x), 1 / (2 - x)], [0, 1 / (1 - 3 * x)]])
    Q = sp.Matrix([[1 / (x * (1 - x)), 1 / (x - 2)], [1 / (x - 2), 1 / (x * (1 - 3 * x))]])
    R = sp.Matrix([[1 / (1 - x), 1 / (2 - x)], [1 / (2 - x), 1 / (1 - 3 * x)]])
    A0 = sp.Matrix.vstack(sp.Matrix.hstack(P, Q), sp.Matrix.hstack(R, -P.T))
    A1 = sp.diag(1 / x, 1 / (1 - x), -1 / x, -1 / (1 - x))
    A1[2, 0] = 1 / (x - 2)

    info = classify_sector_geometry(A0, x, is_theta=False)
    assert info["geometry"] == "genus2_hyperelliptic_Sp4"
    assert info["hodge_numbers"] == (2, 2)
    res = block_siegel_eps_form_genus_g(A0 + eps * A1, x, eps, g=2)
    assert res["strict_eps_form"] is True


def test_theorem_2_1_U_blocks_so2k_sp2k2():
    t1, t2 = sp.symbols("t1 t2")
    eta = sp.Matrix([[0, 1], [1, 0]])
    Sigma_k3 = sp.zeros(4, 4)
    Sigma_k3[0, 3] = Sigma_k3[3, 0] = 1
    Sigma_k3[1:3, 1:3] = -eta.inv()
    U_k3 = build_U_K3((t1, t2), eta)
    assert all(sp.expand((U_k3.T * Sigma_k3 * U_k3 - Sigma_k3)[i, j]) == 0 for i in range(4) for j in range(4))

    F0 = sp.Function("F0")(t1, t2)
    gF = [sp.diff(F0, t1), sp.diff(F0, t2)]
    HF = sp.Matrix([[sp.diff(F0, t1, 2), sp.diff(F0, t1, t2)], [sp.diff(F0, t2, t1), sp.diff(F0, t2, 2)]])
    Sigma_cy = sp.zeros(6, 6)
    Sigma_cy[0, 5], Sigma_cy[5, 0] = 1, -1
    Sigma_cy[1, 3], Sigma_cy[3, 1] = 1, -1
    Sigma_cy[2, 4], Sigma_cy[4, 2] = 1, -1
    U_cy = build_U_CY3((t1, t2), F0, gF, HF)
    assert all(sp.expand((U_cy.T * Sigma_cy * U_cy - Sigma_cy)[i, j]) == 0 for i in range(6) for j in range(6))


def test_lauricella_fc_gm_zero_curvature():
    r2 = lauricella_fc_gm_modp(2, [3, 5, 7], eps_val=17)
    assert r2["rank"] == 8 and r2["zero_curvature"] is True
    r3 = lauricella_fc_gm_modp(3, [3, 5, 7, 11], eps_val=17)
    assert r3["rank"] == 16 and r3["zero_curvature"] is True


def test_flint_1form_integrators_and_4d_sunrise_multisector():
    x, y, eps = sp.symbols("x y eps")
    target = (x + 2 * y) / (1 - x - y)
    F_rat, rems = integrate_exact_rational_1form_flint([sp.diff(target, x), sp.diff(target, y)], (x, y))
    assert all(r == 0 for r in rems)
    assert sp.cancel(sp.diff(F_rat - target, x)) == 0 and sp.cancel(sp.diff(F_rat - target, y)) == 0

    # Real fold-mb 4D 3-mass sunrise end-to-end stripping
    A_raw, _, m2s, d_sym = build_sunset_diff_eq(symbolic=True)
    m1, m2, m3 = m2s
    lam = sp.expand(m1**2 + m2**2 + m3**2 - 2 * m1 * m2 - 2 * m1 * m3 - 2 * m2 * m3)
    perm = [3, 2, 1, 0]
    A_d4 = {mv: sp.Matrix(4, 4, lambda i, j: sp.cancel(A_raw[mv].subs(d_sym, 4 - 2 * eps)[perm[i], perm[j]])) for mv in m2s}
    sq_lam = sp.Function("sq_lam")(m1, m2, m3)
    sq_subs = {sp.diff(sq_lam, mv): sp.cancel(sp.diff(lam, mv) / (2 * lam)) * sq_lam for mv in m2s}
    T_diag = sp.diag(m2 * m3, m1 * m3, m1 * m2, sq_lam)
    A_diag = {mv: sp.Matrix(4, 4, lambda i, j: sp.cancel((T_diag.inv() * (A_d4[mv] * T_diag - sp.diff(T_diag, mv).subs(sq_subs)))[i, j])) for mv in m2s}

    res = strip_coupled_multisector_eps_form(
        A_diag, sector_slices=[(0, 1), (1, 2), (2, 3), (3, 4)],
        vars_x=m2s, eps=eps, extra_subs=sq_subs, sqrt_pair=(sq_lam, lam),
    )
    assert res["strict_eps_form"] is True
    assert res["zero_curvature"] is True
    assert res["stats"]["sqrt_exact_integrals"] == 3
    assert res["stats"]["trans_primitives"] == 0
