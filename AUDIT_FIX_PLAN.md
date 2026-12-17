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

### P1-1. True $O(\log n)$-Depth Wallace + Kogge–Stone Multiplier Generator & Slice Peeler (`fold_mb/fold_bool.py`, `src/fold_core.cpp`)
- **Location:** `build_multiplier_netlist` (lines 404–435), `parse_aiger`, and `verify_arithmetic_circuit_dag_cpp`.
- **Root Cause:** (a) Current `arch == "wallace"` reduces column-by-column (`depth = 293` at 32-bit, effectively ripple-carry); (b) on real Wallace + Kogge–Stone / Ladner–Fischer prefix-adder circuits (6–7 bits or `u_4bp_wt_lf_128.aig`), peeling all outputs simultaneously without macro collapsing causes monomial explosion (`89,686` terms at 6 bits; `28.6 GB` OOM at 128 bits).
- **Fix:**
  1. Fix `build_multiplier_netlist(..., arch="wallace")` to generate a **true logarithmic-depth carry-save Wallace tree** + selectable final adder (`ripple`, `kogge_stone`, `ladner_fischer`) with depth $\approx 38$ at 32 bits.
  2. Fold `NOT` inverter phases directly into child gate ops in `parse_aiger`.
  3. Add **XOR / Half-Adder / Full-Adder macro detection** and **output-bit slice-by-slice peeling** (plus carry-lookahead / prefix-adder miter or local algebraic substitution) so `fold_bool` verifies real fast multipliers without monomial blowup.
  4. Add optional **PAC proof certificate emission** (`.proof`) alongside `proven=True`.

### P1-2. Eliminate $O(2^k)$ Simultaneous Split-Prime Search (`fold_mb/linearizing_lift.py`)
- **Location:** `quadratic_splitprime_galois_pfd`.
- **Root Cause:** Requiring one prime $p$ to simultaneously satisfy $\Delta_i^{(p-1)/2} \equiv 1 \pmod p$ for all $k$ distinct quadratics has hit probability $2^{-k}$, causing exponential runtime (`15.8 s` at $k=10$, timeout at $k=11$).
- **Fix:** Replace simultaneous splitting with **per-factor pairwise `flint.fmpq_poly.xgcd` / Bezout Euclidean PFD** directly in `flint.fmpq_poly` (or per-quadratic prime splitting), dropping $k=10\text{--}20$ quadratics from `15.8 s` to `< 0.01 s`.

### P1-3. Class II Multivariate Nonlinear PFD & Spurious-Pole Elimination (`fold_mb/algebraic_matroid.py`)
- **Location:** `algebraic_matroid_nbc_pfd` Case 1 / Case 2 fallback.
- **Root Cause:** On random 3-quadratic 2-variable inputs, the default path falls back to pairwise resultants, introducing 4–6 spurious denominators and taking `7.9 s–>60 s` vs Singular `0.17 s–0.8 s`.
- **Fix:** Raise/auto-tune the Case 1 Nullstellensatz BKK degree bound before falling back to resultants, and document clearly when resultant fallback is invoked (`spurious_denoms > 0`).

### P1-4. Class III Baikov Mode A Minimality & Mode B Completeness (`fold_mb/baikov_blueprint_c.py`)
- **Location:** `baikov_maximal_cut_isp_syzygies` (Mode A) and `desnanot_jacobi_cut_syzygies` (Mode B).
- **Root Cause:** Mode A returns 4 generators where 3 suffice on the double box; Mode B's 3 Desnanot–Jacobi circuit syzygies are valid but do not generate the full Mode B syzygy module.
- **Fix:** Run full polynomial-module interreduction over $\mathbb{F}_p$ on Mode A generators so the output is strictly minimal (`3` on double box), and clearly label Mode B Desnanot–Jacobi as *"fast combinatorial sub-module generators"* vs full spanning-cut syzygy module (`baikov_blueprint_c_syzygies(..., method="orbit_rref")`).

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


