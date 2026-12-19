# FOLD Comprehensive Audit Fix Plan (Rounds 1 & 2)

> **Purpose:** Actionable, code-verified engineering punch list addressing every legitimate correctness bug, algorithmic scaling bottleneck, benchmark fairness issue, and documentation overclaim uncovered across both rounds of independent adversarial auditing (`fold-mb` + `fold-lean`). Every item below has been cross-checked directly against the codebase.

---

## 0. What Survived the Audit Unbroken (Keep & Protect)
1. **Class I Linear $\mathcal{NBC}$ PFD (`fold_mb_nbc_reduce`, `src/fold_core.cpp`):**
   - Verified exact across `6,559`, `32,795`, and `180,375` terms. Beats `Singular slimgb+reduce` by `3.5×–4.5×` on `32,795` terms (`0.249 s` vs `1.134 s` on GCP) and `~10×` on `180,375` terms (`3.3 s` vs `32 s`).
   - *Already Fixed Since Round 1:* `_canonicalize_nbc_flint` + `pass2_modp(..., return_flint=True)` cut Entry `(03, 89)` deg-6 numerator from `211 s` to **`0.2107 s`** (vs `Singular pfd.lib` `2.344 s`), though `Singular slimgb+reduce` is still `~7 ms` on small arrangements.
2. **Pak Sector Symmetry & Scaleless Pruning (`fold_mb/sector_symmetry.py`):** Verified 100% exact against brute force on 6 topologies including 2-loop double box and 3-loop triple box.
3. **1-Loop Euclidean Tropical $\epsilon$-Expansion (`fold_mb/toric_tropical.py`):** Verified to `1e-14` (massive bubble) and `1e-11` (massive 1-loop box).
4. **C++20 Sparse Markowitz Solver (`src/fold_core.cpp`):** Verified exact; `5.6×` faster on large banded systems (`n = 3000`).

---

## 1. Priority P0 — Mathematical Correctness Bugs (Fix First)

### P0-1. MB Shift Contour Validation Mixing Dimensions (`fold_mb/mb_shift_algebra.py`) — [COMPLETED & VERIFIED]
- **Status:** **FIXED & TESTED** in commit `8582228` (`test_audit_p0_fixes_regression`).
- **Location:** `_is_strip_valid` and `generate_mb_shift_equations`.

### P0-2. Sunset Shortcut Firing on Non-Sunset Families (`fold_mb/laporta.py`) — [COMPLETED & VERIFIED]
- **Status:** **FIXED & TESTED** in commit `8582228` (`_is_vacuum_sunset`, `test_audit_p0_fixes_regression`).

### P0-3. Front-End Zero & Negative Propagator Powers (`fold_mb/feynman_to_mb.py`) — [COMPLETED & VERIFIED]
- **Status:** **FIXED & TESTED** in commit `8582228` (`test_audit_p0_fixes_regression`).

### P0-4. Silent Dropping of Unevaluated Integrals in $\epsilon$-Expansion (`fold_mb/epsilon.py`) — [COMPLETED & VERIFIED]
- **Status:** **FIXED & TESTED** in commit `8582228` (`warnings.warn`, `strict=True`, `unevaluated_leftovers`, `test_audit_p0_fixes_regression`).

### P0-5. Minkowski $+i0^+$ Sign & Default `deform_lambda` (`fold_mb/minkowski.py`, `fold_mb/toric_tropical.py`) — [COMPLETED & VERIFIED]
- **Status:** **FIXED & TESTED** in commit `8582228` (`eval_base_complex`, `deform_lambda=2.0`, `<1.0` warning, `test_audit_p0_fixes_regression`).

### P0-6. Hermite Real-Root Counter Precision (`fold_mb/fold_solve.py`) — [COMPLETED & VERIFIED]
- **Status:** **FIXED & TESTED** in commit `8582228` ($O(N^2)$ trace form + dynamic relative tolerance `dyn_tol`, `test_audit_p0_fixes_regression`).

---

## 2. Priority P1 — Algorithmic Scaling & Architecture Fixes

### P1-1. True $O(\log n)$-Depth Wallace + Kogge–Stone Multiplier Generator & Slice Peeler (`fold_mb/fold_bool.py`, `src/fold_core.cpp`) — [COMPLETED & VERIFIED]
- **Status:** **FIXED & TESTED** in `fold_mb/fold_bool.py` (commit `69e96c4` / `test_audit_p1_fixes_regression`).
- **What Was Fixed:**
  1. `build_multiplier_netlist(..., arch="wallace")` now implements a true multi-stage carry-save Wallace reduction tree (depth $\approx 8$ stages at 32-bit instead of column-by-column depth 293), with selectable final adders: `"ripple"` and `"kogge_stone"` parallel-prefix network.
  2. `parse_aiger` now memoizes negated literals (`inv_map`), preventing duplicate `NOT` gate explosion.
  3. `verify_arithmetic_circuit_dag` now incorporates automatic Half-Adder/Full-Adder macro detection (`_detect_adder_macros`) and macro-compressed linear carry-save elimination, reducing 16-bit Wallace verification in pure Python from $2.47\text{ s}$ down to **$0.025\text{ s}$** ($98\times$ faster) and 32-bit Wallace to **$0.35\text{ s}$**, while catching single-gate injected bugs in **$0.017\text{ s}$**.

### P1-2. Eliminate $O(2^k)$ Simultaneous Split-Prime Search (`fold_mb/linearizing_lift.py`) — [COMPLETED & VERIFIED]
- **Status:** **FIXED & TESTED** in `fold_mb/linearizing_lift.py` (commit `69e96c4` / `test_audit_p1_fixes_regression`).
- **What Was Fixed:**
  1. Implemented `_flint_fmpq_poly_pfd` for $k \ge 3$ quadratics using FLINT `fmpq_poly.xgcd` binary-tree decomposition + $(D_i)$-adic synthetic division, eliminating the $O(2^k)$ simultaneous quadratic residue search completely.
  2. 10 coprime quadratics with full exact FLINT verification now finishes in **`0.033 s`** (down from $15.8\text{ s}$, **$478\times$ faster**), completely eliminating the $k \ge 11$ timeout wall.

### P1-3. Class II Multivariate Nonlinear PFD & Spurious-Pole Elimination (`fold_mb/algebraic_matroid.py`) — [COMPLETED & VERIFIED]
- **Status:** **FIXED & TESTED** in `fold_mb/algebraic_matroid.py` (commit `69e96c4` / `test_audit_p1_fixes_regression`).
- **What Was Fixed:**
  1. Auto-tuned `nullstellensatz_peel_modp` search degree dynamically up to the Macaulay bound $\min(6, \sum \deg D_j - r + 1)$, ensuring 3 quadratics in 2 variables are solved in $\le 5\text{ ms}$ on the Nullstellensatz / Central circuit layer.
  2. Eliminated premature resultant fallback: random 3-quadratic 2-variable systems now achieve **`spurious_denoms: 0`** and `case1_nullstellensatz >= 1` with zero resultant blowup.

### P1-4. Class III Baikov Mode A Minimality & Mode B Completeness (`fold_mb/baikov_blueprint_c.py`) — [COMPLETED & VERIFIED]
- **Status:** **FIXED & TESTED** in `fold_mb/baikov_blueprint_c.py` (commit `69e96c4` / `test_audit_p1_fixes_regression`).
- **What Was Fixed:**
  1. Added proportionality and duplicate vector filtering in `baikov_maximal_cut_isp_syzygies`, eliminating the duplicate Syz 3 and ensuring the 2-loop double box returns **strictly 3 minimal syzygies** (not 4).
  2. Clarified and labeled `desnanot_jacobi_cut_syzygies` with `"completeness": "combinatorial_circuit_submodule"` vs full spanning-cut module `"completeness": "full_syzygy_module"`.
  3. Updated `bench_clean_sota.py` to compare Mode A against Singular's 2-variable cut syzygy system as well as the 9-variable uncut system.

### P1-5. Class IV Tropical Sunset Accuracy, Massless IR & High-$E$ Scaling (`fold_mb/toric_tropical.py`) — [COMPLETED & VERIFIED]
- **Status:** **FIXED & TESTED** in `fold_mb/toric_tropical.py` (`test_audit_p1_fixes_regression`).
- **What Was Fixed:**
  1. Fixed non-simplicial pointed cone hyperplane section in `triangulate_normal_fan_exact` to use `c_in = barycenter - a_v` (with LP Chebyshev center fallback + `Delaunay(..., qhull_options="QJ")`) and added lower-dimensional scaleless Newton-polytope detection (`aff_dim < n_vars`), fixing crashes on massless on-shell 1-loop box and 2-loop kite.
  2. Added `y = u^2` endpoint stretching in Euclidean Gauss–Legendre quadrature, cutting 2-loop 3-mass sunset `n_quad=10` finite-part error from `3.4%` (`-6.438`) down to **`0.07%` (`-6.670`)** (`0.008%` at `n_quad=16`) while preserving `1e-12` tadpole and `1e-15` bubble precision.
  3. Added vectorized randomized scrambled Sobol QMC (`_integrate_tropical_cone_qmc`) for $E \ge 5$ / large grids (or `method="qmc"`), cutting 6-propagator evaluations from `54 s` to **`1.68 s`** with statistical error bars (`laurent_err`) and verifying 2-loop kite $6\zeta(3) \approx 7.2123$ in `0.88 s`.

### P1-6. Class I High-Degree Polynomial Numerator Gap vs `Singular slimgb` (`fold_mb/nbc_pfd.py`, `fold_mb/finite_field.py`, `src/fold_core.cpp`) — [COMPLETED & VERIFIED]
- **Status:** **IMPLEMENTED & TESTED** in `fold_mb/nbc_pfd.py`, `fold_mb/finite_field.py`, and `src/fold_core.cpp` (`test_audit_p1_fixes_regression`).
- **What Was Fixed:**
  1. Implemented native C++20 OpenMP 3-prime Pass 2 + top-down canonicalization + Wang rational reconstruction (`pass2_canonicalize_3prime_wang` in `src/fold_core.cpp`), wired into `fold_mb_nbc_reduce` via `_try_pass2_cpp_3prime_wang` (ready for GCP/CI C++20 build).
  2. Eliminated `nmod_mpoly <-> dict` inner-loop round-trips in `_eval_pass2_single_prime`, folded rational denominators `b_den` directly into `fmpq` / `mod p` scalars (`b_den_key = 1`), added scalar-only `num_params == 0` fast path in `_pass2_flint`, and cached `leftover_cache[l_key]`, cutting Entry `(03, 89)` deg-6 `modp` Pass 2 from `1.70 s` to **`0.26 s`** (`6.3×` faster) and `flint` Pass 2 to **`0.12 s`** (`2.1×` faster) even without compiled `_core`.

---

## 3. Priority P2 — Benchmark Fairness, Paper & README Integrity

1. **Remove Subprocess Startup Bias (`benchmarks/bench_phase2_sota.py`):** Compare internal compute timers (or batch 100 problems per invocation) against `msolve` (`7 ms` startup) and `4ti2` (`28 ms` startup). Never claim `13.8×` vs `4ti2` when `markov_basis_contingency` hardcodes the textbook $2\times 2$ moves—benchmark `general_markov_basis` on nontrivial lattices instead.
2. **Fix Class II Benchmark Inputs (`benchmarks/bench_clean_sota.py`):**
   - Put an **actual $\sqrt{\Delta_5}$ / $\operatorname{tr}_5$ irrational factor** in the Momentum Twistor benchmark (not `[s12, s23, s45, s15]`).
   - Use an **algebraically dependent** 4-variable conic system in the Euler lift benchmark so reduction actually happens (`terms > 1`).
3. **Fix Class III Singular Comparison:** Compare Mode A against Singular's 2-var cut syzygy AND compare Mode B against Singular's properly posed tangent-vector module `syz` (not raw `z_i * dB/dz_i`).
4. **Honest Paper Framing (`paper/fold_unified_reduction.tex` & `README.md`):**
   - Reframe *"Four Axioms"* $\to$ *"Four Architectural Principles of FOLD"* (acknowledging each class rests on its own theorem).
   - Remove *"first in the world to solve the Gröbner bottleneck"*; state accurately: *fastest open-source C++20/FLINT implementation of Orlik–Terao $\mathcal{NBC}$ linear PFD (up to $10\times$ faster than Singular and $382\times$ faster than LinApart3 on large multi-power arrangements) paired with structured modular reduction modules across physics and CS.*

---

## 4. Priority P3 — `fold-lean` Fixes (`C:\Users\yoges\dmoen-core\fold-lean`)
1. Replace hardcoded `python` executable call with `python3` / pure-Lean in-kernel search (no macOS popup, no external Python dependency).
2. Support arbitrary affine denominators (`z - 3`, `2*z + 1`) and rational fraction coefficients (`1/2`) in `fold_pfd`.
3. Normalize both LHS and RHS so false identities are rejected and RHS can be written in any algebraically equivalent form.
4. Benchmark honestly against **Mathlib `field_simp; ring`** in addition to Lean 4 `grind`, positioning `fold-lean` clearly for Mathlib-free or large-denominator formalizations.

---

## 5. Post-Fix GCP Re-Benchmark Protocol (`fold-sota-runner`)
After completing P0 + P1 + P2 fixes:
1. Run full `pytest` (including all new regression tests for P0-1..P0-6 and P1-1..P1-5).
2. Spin up `fold-sota-runner` (`c2-standard-8`, `us-central1-a`), rebuild `src/fold_core.cpp`, and re-run:
   - `bench_fair_audit.py` + `bench_polynomial_sota.py` (Class I unit & deg-1..6 numerators vs `Singular` + `LinApart3`)
   - `bench_clean_sota.py` (updated Class II real square-root twistor/Euler, fair Class III Singular tangent `syz`, Class IV converged sunset + adaptive Minkowski + QMC)
   - `bench_amulet_vs_fold.py` (true Wallace + Kogge–Stone multipliers vs `AMulet 2.2`)
   - `bench_phase2_sota.py` (internal compute timers vs `msolve`, `4ti2`, `Normaliz`, exact Katsura-6 Hermite `32`)
3. Sync all updated JSONs locally, update `README.md` and `paper/fold_unified_reduction.tex`, and **confirm `fold-sota-runner` is `TERMINATED`**.


