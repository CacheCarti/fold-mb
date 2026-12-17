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

### P0-1. MB Shift Contour Validation Mixing Dimensions (`fold_mb/mb_shift_algebra.py`)
- **Location:** `_is_strip_valid` (lines 295–318) and `generate_mb_shift_equations`.
- **Root Cause:** Each contour shift `dz` is validated independently by looping over candidate dimensions `dv in (5/2, 3/2, 1/2, 7/2, -3/2, -7/2, -11/2)` and returning `True` if *any* dimension works for that single shift. Different shifts validated on different strips/dimensions are then combined into one linear equation, producing `13–73%` numerical reduction errors.
- **Fix:** Validate all terms appearing in a single shift equation on **one common `(d, eta)` contour strip** simultaneously (intersection of all `Re(H_a(eta)) > 0` halfspaces for every shifted integrand in the equation), or compute explicit Cauchy crossing residues when no common strip exists.
- **Test:** Verify general `reduce_mb_family` equations against high-precision direct `mpmath` numerical integration to `< 1e-12` relative error.

### P0-2. Sunset Shortcut Firing on Non-Sunset Families (`fold_mb/laporta.py`)
- **Location:** `reduce_mb_family` (sunset dispatch shortcut).
- **Root Cause:** Shortcut triggers on 3-propagator families that are not actually the 3-mass vacuum sunset and ignores caller-supplied `d_val` / `mass2` parameters.
- **Fix:** Restrict the fast sunset template strictly to exact 3-mass vacuum sunset topologies (`L=2, E=3`, zero external momentum) and forward the caller's exact `d_val` and `mass2`.

### P0-3. Front-End Zero & Negative Propagator Powers (`fold_mb/feynman_to_mb.py`)
- **Location:** `symanzik_from_propagators` / `loop_by_loop_feynman_to_mb`.
- **Root Cause:** Propagator power `nu_e == 0` returns `"integral is zero"` instead of contracting the edge to the valid sub-integral; `nu_e < 0` silently returns `0` instead of raising a `ValueError`.
- **Fix:** Drop `nu_e == 0` propagators cleanly (computing the pinched sub-graph) and raise `ValueError("Negative propagator powers (ISPs) require Baikov/tensor representation")` when `nu_e < 0`.

### P0-4. Silent Dropping of Unevaluated Integrals in $\epsilon$-Expansion (`fold_mb/epsilon.py`)
- **Location:** `fold_mb_epsilon_resolve` (`leftovers_out` handling).
- **Root Cause:** Remainder MB integrals that fail 1D Barnes analytic evaluation are silently omitted from the returned Laurent series.
- **Fix:** Emit an explicit `warnings.warn(...)` (and support `strict=True` raising `RuntimeError`), include `unevaluated_leftovers` in the return dict, and audit the 4 existing tests that trigger this path.

### P0-5. Minkowski $+i0^+$ Sign & Default `deform_lambda` (`fold_mb/minkowski.py`, `fold_mb/toric_tropical.py`)
- **Location:** `minkowski.py` causal sign handling, `diff_eq.py` mass-derivative shortcut, and `toric_tropical.py` `deform_lambda=0.35` default.
- **Root Cause:** (a) Verify causal sign in `minkowski.py` and mass-derivative formula in `diff_eq.py` against direct Feynman quadrature; (b) in `toric_tropical.py`, `deform_lambda=0.35` gives `0.964+0.971i` instead of `0.992+1.405i` on `s=5` bubble with no warning (only `deform_lambda=2.5` converged on `n_quad=32`).
- **Fix:** Implement adaptive contour scaling (`deform_lambda` normalized by `max |dG/dy|` + two-lambda convergence check comparing `lambda` vs `1.5*lambda` and warning if imaginary part shifts by `> 1e-4`).

### P0-6. Hermite Real-Root Counter `float64` Precision Bug (`fold_mb/fold_solve.py`)
- **Location:** `count_real_roots_hermite` (lines 721–775).
- **Root Cause:** Casts exact rational `action_matrices` to `np.float64` and thresholds eigenvalues at `tol=1e-9`, losing precision on larger systems (returns `29` instead of `32` real roots on Katsura-6).
- **Fix:** Compute the exact rational Hermite matrix $H_{ij} = \operatorname{tr}(M_{b_i} M_{b_j})$ over $\mathbb{Q}$ (using `flint.fmpq_mat`) and determine exact Sylvester inertia $(n_+, n_-)$ via exact rational $LDL^T$ / Bunch–Kaufman congruence (zero floating-point tolerance).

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

### P1-5. Class IV Tropical Sunset Accuracy, Massless IR & High-$E$ Scaling (`fold_mb/toric_tropical.py`)
- **Location:** `tropical_lp_epsilon_eval`.
- **Root Cause:** (a) Sunset `n_quad=10` gives `-6.438` vs `-6.665` (3.4% off) on the finite part; (b) massless IR-divergent graphs (on-shell box, kite) raise errors; (c) tensor-product quadrature scales as $n_{\mathrm{quad}}^E$ (`54 s` at $E=6$).
- **Fix:** (a) Switch $E \ge 4$ cones to **Sobol QMC / randomized rank-1 lattice rules** with error bars; (b) handle negative/zero IR ray exponents in massless graphs; (c) report exact finite-part precision alongside pole precision.

### P1-6. Class I High-Degree Polynomial Numerator Gap vs `Singular slimgb` (`fold_mb/nbc_pfd.py`, `src/fold_core.cpp`)
- **Root Cause:** `_canonicalize_nbc_flint` already cut Entry `(03, 89)` deg-6 from `211 s` to `0.21 s` (beating `Singular pfd.lib` `2.34 s`), but `Singular slimgb+reduce` is `~7 ms` on small arrangements.
- **Fix:** Move Pass 2 chart monomial grouping & accumulation hot loops into C++20 (`src/fold_core.cpp`) or fused `flint.nmod_mpoly` batch evaluation.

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


