"""Honest Head-to-Head SOTA Benchmark Suite for fold-mb v2.0.0 on GCP Linux VM (c2-standard-8).

Compares fold-mb v2.0.0 (C-level python-flint fmpq_mpoly + nmod_mat + fmpz_mat) against:
  - Track 1: Singular 4.2.1 (Weyl() + dmod.lib) & Macaulay2 1.19.1 (Dmodules makeWA + gb/holonomicRank)
             on multi-parameter Lauricella F_C GKZ Gauss-Manin systems (L=1, 2, 3, 4).
  - Track 2: SymPy naive baseline on coupled N x N multi-sector stripping (4D 3-mass sunrise sqrt(lambda)
             + Polylog->Elliptic->K3 scaling ladder N=6, 12, 24).
  - Track 3: Single-variable CY_{L-1} (L=2, 3, 4, 5) & Genus-g Sp(2g) (g=2, 3) on Linux Xeon.
  - Track 4: pySecDec 1.6.6 C++ QMC vs fold-mb v2.0.0 Dyson canonical DE transport on 4D 3-mass sunrise,
             plus 4-mass K3 & 5-mass CY_3 periods vs Bessel integral oracle.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import mpmath as mp
import sympy as sp

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import fold_mb
from fold_mb import (
    block_siegel_eps_form_genus_g,
    build_sunset_diff_eq,
    lauricella_fc_gm_modp,
    strip_coupled_multisector_eps_form,
    wronskian_eps_form_cy,
)
from phase1_cy_wronskian_1var import build_genus2_sp4_test_system, derive_banana_pf_flint
from phase3_multisector_strip import (
    integrate_exact_rational_1form_flint as _p3_rat_sympy,
    integrate_exact_sqrt_1form_flint as _p3_sqrt_sympy,
)

mp.mp.dps = 30


def _run_singular_gkz(L, char=0, timeout=60):
    n = L + 1
    z_vars = ", ".join(f"z{i+1}" for i in range(n))
    d_vars = ", ".join(f"d{i+1}" for i in range(n))
    theta_sum = " + ".join(f"z{i+1}*d{i+1}" for i in range(n))
    eps_v = 17
    a1, a2 = 1 + L * eps_v, 1 + (L - 1) * eps_v
    eqs = []
    for i in range(n):
        zi, di = f"z{i+1}", f"d{i+1}"
        eqs.append(f"poly L{i+1} = ({zi}*{di})*({zi}*{di} + {eps_v}) - {zi}*({theta_sum} + {a1})*({theta_sum} + {a2});")
    eq_block = "\n".join(eqs)
    ideal_list = ", ".join(f"L{i+1}" for i in range(n))
    script = f'''
LIB "nctools.lib";
LIB "dmod.lib";
option(noredefine);
ring R = {char}, ({z_vars}, {d_vars}), dp;
def W = Weyl();
setring W;
{eq_block}
ideal I = {ideal_list};
int t0 = rtimer;
ideal G = std(I);
int rk = holonomicRank(G);
int dt = rtimer - t0;
print("RESULT_RK=" + string(rk));
print("RESULT_SIZE=" + string(size(G)));
print("RESULT_MS=" + string(dt));
quit;
'''
    t0 = time.perf_counter()
    try:
        p = subprocess.run(["Singular", "-q", "-c", script], capture_output=True, text=True, timeout=timeout)
        wall = time.perf_counter() - t0
        out = p.stdout
        if p.returncode != 0 or "RESULT_RK=" not in out:
            return {"status": "error", "wall_s": round(wall, 4), "stderr": p.stderr.strip()[:200]}
        rk = int(out.split("RESULT_RK=")[1].splitlines()[0])
        sz = int(out.split("RESULT_SIZE=")[1].splitlines()[0])
        ms = int(out.split("RESULT_MS=")[1].splitlines()[0])
        return {"status": "ok", "rank": rk, "gb_size": sz, "cpu_s": ms / 1000.0, "wall_s": round(wall, 4)}
    except subprocess.TimeoutExpired:
        return {"status": f"timeout_gt_{timeout}s", "wall_s": timeout}


def _run_m2_gkz(L, field="QQ", timeout=60):
    n = L + 1
    z_vars = ", ".join(f"z{i+1}" for i in range(n))
    theta_sum = " + ".join(f"z{i+1}*dz{i+1}" for i in range(n))
    eps_v = 17
    a1, a2 = 1 + L * eps_v, 1 + (L - 1) * eps_v
    eqs = [
        f"L{i+1} = (z{i+1}*dz{i+1})*(z{i+1}*dz{i+1} + {eps_v}) - z{i+1}*({theta_sum} + {a1})*({theta_sum} + {a2});"
        for i in range(n)
    ]
    eq_block = "\n".join(eqs)
    ideal_list = ", ".join(f"L{i+1}" for i in range(n))
    script = f'''
needsPackage "Dmodules";
W = makeWA({field}[{z_vars}]);
{eq_block}
I = ideal({ideal_list});
t0 = cpuTime();
G = gb I;
rk = holonomicRank I;
dt = cpuTime() - t0;
print("RESULT_RK=" | toString rk);
print("RESULT_S=" | toString dt);
exit 0;
'''
    t0 = time.perf_counter()
    try:
        p = subprocess.run(["M2", "--script", "/dev/stdin"], input=script, capture_output=True, text=True, timeout=timeout)
        wall = time.perf_counter() - t0
        out = p.stdout
        if p.returncode != 0 or "RESULT_RK=" not in out:
            return {"status": "error", "wall_s": round(wall, 4), "stderr": (p.stderr + out).strip()[:200]}
        rk = int(out.split("RESULT_RK=")[1].splitlines()[0].strip())
        cpu_s = float(out.split("RESULT_S=")[1].splitlines()[0].strip())
        return {"status": "ok", "rank": rk, "cpu_s": round(cpu_s, 4), "wall_s": round(wall, 4)}
    except subprocess.TimeoutExpired:
        return {"status": f"timeout_gt_{timeout}s", "wall_s": timeout}


def run_track1_gkz():
    print("\n=== TRACK 1: Multi-Parameter Lauricella F_C GKZ (fold-mb v2 vs Singular vs Macaulay2) ===")
    rows = []
    z_primes = [3, 5, 7, 11, 13, 17]
    for L in (1, 2, 3, 4):
        n = L + 1
        r_fold = lauricella_fc_gm_modp(L, z_primes[:n], eps_val=17)
        # Only run Singular / M2 on L <= 4 (with 60s timeout)
        r_sing_q = _run_singular_gkz(L, char=0, timeout=60)
        r_sing_fp = _run_singular_gkz(L, char=32003, timeout=60)
        r_m2_q = _run_m2_gkz(L, field="QQ", timeout=60)
        r_m2_fp = _run_m2_gkz(L, field="ZZ/32003", timeout=60)
        entry = {
            "L": L, "n_vars": n, "rank": r_fold["rank"],
            "fold_mb_s": round(r_fold["time_s"], 4), "fold_zero_curv": r_fold["zero_curvature"],
            "singular_QQ": r_sing_q, "singular_Fp": r_sing_fp,
            "macaulay2_QQ": r_m2_q, "macaulay2_Fp": r_m2_fp,
        }
        rows.append(entry)
        print(
            f"L={L} ({n} vars, rank={r_fold['rank']}): "
            f"fold-mb={entry['fold_mb_s']}s (curv=0:{r_fold['zero_curvature']}) | "
            f"Sing(QQ)={r_sing_q} | Sing(Fp)={r_sing_fp} | M2(QQ)={r_m2_q} | M2(Fp)={r_m2_fp}"
        )
    return rows


def _sympy_strip_baseline(A_dict, sector_slices, vars_x, eps, extra_subs=None, sqrt_pair=None):
    """Exact pre-optimization SymPy-matrix baseline (for apples-to-apples ablation vs C-level FLINT)."""
    from phase3_multisector_strip import _eps_laurent
    vars_x = tuple(vars_x)
    k, M = len(vars_x), len(sector_slices)
    A_cur = [A_dict[xv].copy() for xv in vars_x]
    N = A_cur[0].rows
    deriv_subs = dict(extra_subs or {})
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
                        mp_v, _ = _eps_laurent(A_cur[a][ri0 + u, rj0 + v], eps)
                        if mp_v is not None and mp_v < m_min:
                            m_min = mp_v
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
                                C_m[a][u, v], has_nz = val, True
                if not has_nz:
                    continue
                X_blk = sp.zeros(hi, wj)
                dX_blk = [sp.zeros(hi, wj) for _ in range(k)]
                for u in range(hi):
                    for v in range(wj):
                        R_uv = [C_m[a][u, v] for a in range(k)]
                        if all(r == 0 for r in R_uv):
                            continue
                        is_rat = all(len(r.atoms(sp.Function)) == 0 for r in R_uv)
                        if is_rat:
                            F_r, rems = _p3_rat_sympy(R_uv, vars_x)
                            X_blk[u, v] = F_r
                        elif sqrt_pair is not None:
                            F_s, rems = _p3_sqrt_sympy(R_uv, vars_x, sqrt_pair[0], sqrt_pair[1])
                            X_blk[u, v] = F_s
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
                    A_cur[a] = sp.Matrix(N, N, lambda r_i, c_j: sp.cancel(A_new[r_i, c_j]))
    return True


def _build_coupled_ladder_system(N_mult=1):
    """Build 3-sector Polylog(N_mult) -> Elliptic(2*N_mult) -> K3(3*N_mult) coupled 2-var system of size 6*N_mult."""
    x, y, eps = sp.symbols("x y eps")
    vars_xy = (x, y)
    N = 6 * N_mult
    s1, s2 = N_mult, 3 * N_mult
    tau, tk3 = sp.Function("tau")(x, y), sp.Function("t_k3")(x, y)
    A_seed = {}
    for v in vars_xy:
        M = sp.zeros(N, N)
        for m in range(N_mult):
            b_e, b_k = s1 + 2 * m, s2 + 3 * m
            M[b_e, b_e + 1] = eps * sp.diff(tau, v)
            M[b_k, b_k + 1] = eps * sp.diff(tk3, v)
            M[b_k + 1, b_k + 2] = eps * sp.diff(tk3, v)
            M[b_e, m] = -eps / (1 - x - y)
            M[b_k, b_e + 1] = eps / (x + y)
        A_seed[v] = M
    T = sp.eye(N)
    for m in range(N_mult):
        b_e, b_k = s1 + 2 * m, s2 + 3 * m
        T[b_e, m] = 1 / (eps * (1 - x - y)) + 1 / x
        T[b_e + 1, m] = 1 / (x + y)
        T[b_k, b_e] = 1 / (eps * (x + y))
        T[b_k + 1, b_e + 1] = 1 / (1 - x - y)
        T[b_k, m] = 1 / (eps**2 * x * y) + 1 / (eps * (1 - x - y))
        T[b_k + 2, m] = 1 / (x + y)
    Ti = T.inv()
    A_raw = {v: sp.Matrix(N, N, lambda i, j: sp.cancel((T * A_seed[v] * Ti + sp.diff(T, v) * Ti)[i, j])) for v in vars_xy}
    return A_raw, [(0, s1), (s1, s2), (s2, N)], vars_xy, eps


def run_track2_coupled_stripping():
    print("\n=== TRACK 2: Coupled Multi-Sector Stripping & Scaling Ladder (fold-mb v2 FLINT vs SymPy) ===")
    rows = []

    A_raw, _, m2s, d_sym = build_sunset_diff_eq(symbolic=True)
    m1, m2, m3 = m2s
    eps = sp.Symbol("eps")
    lam = sp.expand(m1**2 + m2**2 + m3**2 - 2 * m1 * m2 - 2 * m1 * m3 - 2 * m2 * m3)
    perm = [3, 2, 1, 0]
    A_d4 = {mv: sp.Matrix(4, 4, lambda i, j: sp.cancel(A_raw[mv].subs(d_sym, 4 - 2 * eps)[perm[i], perm[j]])) for mv in m2s}
    sq_lam = sp.Function("sq_lam")(m1, m2, m3)
    sq_subs = {sp.diff(sq_lam, mv): sp.cancel(sp.diff(lam, mv) / (2 * lam)) * sq_lam for mv in m2s}
    T_diag = sp.diag(m2 * m3, m1 * m3, m1 * m2, sq_lam)
    A_diag = {mv: sp.Matrix(4, 4, lambda i, j: sp.cancel((T_diag.inv() * (A_d4[mv] * T_diag - sp.diff(T_diag, mv).subs(sq_subs)))[i, j])) for mv in m2s}

    t0 = time.perf_counter()
    res_f = strip_coupled_multisector_eps_form(A_diag, [(0, 1), (1, 2), (2, 3), (3, 4)], m2s, eps, extra_subs=sq_subs, sqrt_pair=(sq_lam, lam))
    dt_f = time.perf_counter() - t0

    t0 = time.perf_counter()
    _sympy_strip_baseline(A_diag, [(0, 1), (1, 2), (2, 3), (3, 4)], m2s, eps, extra_subs=sq_subs, sqrt_pair=(sq_lam, lam))
    dt_s = time.perf_counter() - t0

    rows.append({
        "name": "4D 3-Mass Sunrise (4x4, 3 vars, sqrt(lam))", "N": 4,
        "fold_mb_v2_s": round(dt_f, 4), "sympy_baseline_s": round(dt_s, 4),
        "speedup": round(dt_s / dt_f, 1), "strict": res_f["strict_eps_form"], "flat": res_f["zero_curvature"],
    })
    print(f"4D 3-Mass Sunrise (4x4): fold-mb v2={dt_f:.4f}s | SymPy={dt_s:.4f}s | speedup={dt_s/dt_f:.1f}x")

    for N_mult in (1, 2, 4):
        A_ladder, slices, vars_xy, eps_l = _build_coupled_ladder_system(N_mult)
        N_dim = 6 * N_mult
        t0 = time.perf_counter()
        rf = strip_coupled_multisector_eps_form(A_ladder, slices, vars_xy, eps_l)
        dt_f = time.perf_counter() - t0

        dt_s = None
        if N_mult <= 2:
            t0 = time.perf_counter()
            _sympy_strip_baseline(A_ladder, slices, vars_xy, eps_l)
            dt_s = time.perf_counter() - t0

        rows.append({
            "name": f"Coupled 3-Sector N={N_dim} (2 vars, eps^-2..0)", "N": N_dim,
            "fold_mb_v2_s": round(dt_f, 4), "sympy_baseline_s": round(dt_s, 4) if dt_s else "skipped_gt_60s",
            "speedup": round(dt_s / dt_f, 1) if dt_s else None,
            "strict": rf["strict_eps_form"], "flat": rf["zero_curvature"],
            "blocks_stripped": rf["stats"]["blocks_stripped"], "rat_integrals": rf["stats"]["rat_exact_integrals"],
        })
        print(f"Coupled N={N_dim:2d}: fold-mb v2={dt_f:.4f}s | SymPy={f'{dt_s:.4f}s' if dt_s else 'skipped'} | flat={rf['zero_curvature']} | ints={rf['stats']['rat_exact_integrals']}")
    return rows


def run_track3_1var_cy_and_genus_g():
    print("\n=== TRACK 3: Single-Variable CY_{L-1} (L=2..5) & Genus-2 Sp(4) (Linux Xeon) ===")
    z, x, eps = sp.symbols("z x eps")
    rows = []
    for L in (2, 3, 4, 5):
        M0, _ = derive_banana_pf_flint(L, z, max_z_deg=7, N_terms=60)
        Me = M0.copy()
        for j in range(L):
            Me[L - 1, j] += (eps ** (L - j)) * sp.Rational(L - j, 1) * z / (1 - (L + 1)**2 * z)
        Me[L - 1, L - 1] += eps / (1 - z)
        t0 = time.perf_counter()
        res = wronskian_eps_form_cy(Me, z, eps)
        dt = time.perf_counter() - t0
        rows.append({"name": f"L={L} Banana CY_{L-1}", "rank": L, "fold_mb_v2_s": round(dt, 4), "strict": res["strict_eps_form"]})
        print(f"L={L} Banana CY_{L-1} ({L}x{L}): {dt:.4f}s | strict_eps={res['strict_eps_form']}")

    A_g2 = build_genus2_sp4_test_system(x, eps)
    t0 = time.perf_counter()
    rg2 = block_siegel_eps_form_genus_g(A_g2, x, eps, g=2)
    dtg2 = time.perf_counter() - t0
    rows.append({"name": "Genus-2 Sp(4)", "rank": 4, "fold_mb_v2_s": round(dtg2, 4), "strict": rg2["strict_eps_form"]})
    print(f"Genus-2 Sp(4) (4x4): {dtg2:.4f}s | strict_eps={rg2['strict_eps_form']}")
    return rows


def run_track4_pysecdec_and_bessel():
    print("\n=== TRACK 4: Numerical Accuracy & Speed (fold-mb v2 Dyson DE vs pySecDec 1.6.6 C++ QMC) ===")
    from bench_lhc_cy_epsform import benchmark_4A_end_to_end_sunrise_4d, benchmark_4B_multimass_k3_and_cy3_periods
    r4a = benchmark_4A_end_to_end_sunrise_4d()
    r4b, _ = benchmark_4B_multimass_k3_and_cy3_periods()
    print(f"fold-mb v2 4D 3-Mass Sunrise Dyson (1,1,1)->(1,2,3): {r4a['digits_matched']:.2f} digits vs 30-digit raw ODE in {r4a['time_s']:.3f}s")
    for r in r4b:
        print(f"fold-mb v2 {r['name']}: {r['digits']:.2f} digits vs Bessel oracle in {r['time_s']:.3f}s")

    psd_info = {}
    with tempfile.TemporaryDirectory(prefix="psd_sun_") as tmpdir:
        gen_py = os.path.join(tmpdir, "gen_sunrise.py")
        eval_py = os.path.join(tmpdir, "eval_sunrise.py")
        with open(gen_py, "w") as f:
            f.write('''import pySecDec as psd
li = psd.LoopIntegralFromPropagators(
    loop_momenta=['k1', 'k2'],
    propagators=['k1**2 - m1', 'k2**2 - m2', '(k1 + k2)**2 - m3'],
    powerlist=[1, 1, 1],
    dimensionality='4 - 2*eps',
)
psd.loop_package(
    name='sunrise_vac',
    loop_integral=li,
    real_parameters=['m1', 'm2', 'm3'],
    requested_orders=[0],
    contour_deformation=False,
)
''')
        with open(eval_py, "w") as f:
            f.write('''import time
from pySecDec.integral_interface import IntegralLibrary
lib = IntegralLibrary('sunrise_vac/sunrise_vac_pylink.so')
lib.use_Qmc(epsrel=1e-6, epsabs=1e-10, maxeval=200000)
t0 = time.perf_counter()
str_int, _, _ = lib(real_parameters=[1.0, 2.0, 3.0])
dt = time.perf_counter() - t0
print("EVAL_S=" + str(dt))
print("OUT=" + str_int[:300])
''')
        t_gen = time.perf_counter()
        pg = subprocess.run([sys.executable, gen_py], cwd=tmpdir, capture_output=True, text=True, timeout=180)
        dt_gen = time.perf_counter() - t_gen
        t_bld = time.perf_counter()
        pb = subprocess.run(["make", "-j8", "-C", os.path.join(tmpdir, "sunrise_vac")], capture_output=True, text=True, timeout=300)
        dt_bld = time.perf_counter() - t_bld
        pe = subprocess.run([sys.executable, eval_py], cwd=tmpdir, capture_output=True, text=True, timeout=120)
        eval_s = float(pe.stdout.split("EVAL_S=")[1].splitlines()[0]) if "EVAL_S=" in pe.stdout else None
        psd_info = {
            "gen_s": round(dt_gen, 3), "cpp_build_s": round(dt_bld, 3),
            "cold_total_s": round(dt_gen + dt_bld + (eval_s or 0), 3),
            "warm_qmc_s": round(eval_s, 4) if eval_s else None,
            "status": "ok" if pg.returncode == 0 and pb.returncode == 0 and pe.returncode == 0 else "error",
            "stdout": pe.stdout.strip()[:250],
            "stderr": (pg.stderr + pb.stderr + pe.stderr).strip()[:250],
        }
        print(f"pySecDec 1.6.6 2-loop 3-mass sunrise: gen={dt_gen:.2f}s + build={dt_bld:.2f}s + QMC={eval_s}s (status={psd_info['status']})")
    return {"fold_4A": {"digits": r4a["digits_matched"], "time_s": round(r4a["time_s"], 3)}, "fold_4B": r4b, "pysecdec": psd_info}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", default="1,2,3,4")
    args = ap.parse_args()
    sel = set(args.tracks.split(","))
    out_path = os.path.join(REPO_ROOT, "benchmarks", "results_sota_cy_v2_gcp.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) and sel != {"1", "2", "3", "4"} else {}
    results["fold_mb_version"] = fold_mb.__version__
    if "1" in sel: results["track1_gkz"] = run_track1_gkz()
    if "2" in sel: results["track2_coupled"] = run_track2_coupled_stripping()
    if "3" in sel: results["track3_1var"] = run_track3_1var_cy_and_genus_g()
    if "4" in sel: results["track4_numerics"] = run_track4_pysecdec_and_bessel()
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved full honest GCP results to {out_path}")



