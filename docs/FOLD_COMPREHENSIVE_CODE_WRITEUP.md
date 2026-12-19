# FOLD Ecosystem: Comprehensive Code Architecture & Implementation Audit Writeup

**Author:** Manish Kumbham (New York University)  
**Version:** Post-Audit Implementation Specification (December 2026)  
**Repositories Covered:**
1. `fold-mb` (`v1.6.2+`, commit `598ccfa` on `CacheCarti/fold-mb`) — Core algebraic reactor & physics/EDA/toric/0D engines
2. `fold-lean` (commit `16c16b8` on `CacheCarti/fold-lean`) — Zero-trust Lean 4 co-processor (`fold_pfd`, `fold_bv_mul`, `fold_det`)
3. `fold-zk` (commit `c22e5ad` on `CacheCarti/fold-zk`) — ZK-SNARK BN254/BLS12-381 R1CS verifier & under-constrained detector
4. `fold-codegen` (commit `a81d69a` on `CacheCarti/fold-codegen`) — Certified Symbolic-to-Silicon C++20/CUDA compiler

> **Purpose for AI / Human Code Auditors:** This document provides an exact file-by-file, kernel-by-kernel, and invariant-by-invariant technical specification of the entire FOLD codebase. It documents memory layouts, prime-selection guards, fallback tiers, known bugs resolved in Rounds 1 & 2 of adversarial auditing (P0–P3), verified live GCP Xeon benchmarks, and explicit open engineering limitations.

---

## 1. Ecosystem Topology & Execution Tier Hierarchy

`fold-mb` serves as the shared mathematical core; `fold-lean`, `fold-zk`, and `fold-codegen` are standalone vertical packages designed with minimal coupling and independent test/benchmark suites.

### 1.1 Three-Tier Local Acceleration Hierarchy (`fold-mb`)
Detected automatically at import time in `fold_mb/_accel.py` (`BACKEND` constant):

| Priority | Tier | Module / Binary | Key Capabilities | Trigger / Override |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **C++20 + OpenMP (`_core`)** | `src/fold_core.cpp` compiled via `pybind11` (`-std=c++20 -O3 -fopenmp` on GCC/Clang; `/std:c++20 /O2 /openmp` on MSVC) | 128-bit `mulmod_61`, flat open-addressing Pass 1 DAG heaps (`M <= 15` and wide `M <= 64`), 2-prime/3-prime Wang CRT, sparse Markowitz & Wiedemann Krylov, 64-bit word $\mathbb{F}_2$ solver, multi-prime DAG multiplier peeler, 3-prime Pass 2 canonicalizer | Default when `_core` `.so`/`.pyd` is compiled; disabled via `FOLD_NO_CPP=1` |
| **2** | **LLVM Numba JIT** | `fold_mb/_accel.py` (`@njit`) | JIT fallback for Pass 1 heap peeling, CSR matvec, Berlekamp–Massey, and tropical cone quadrature | Automatic if `_core` absent and `numba` installed |
| **3** | **C-Level `FLINT 3.1` + Python** | `python-flint >= 0.7` (`flint.fmpz_mat`, `fmpq_mat`, `nmod_mat`, `fmpq_mpoly`, `nmod_mpoly`, `fmpq_poly`, `fmpz_mod_mat`) | Used across **all** tiers for exact integer nullspaces, LLL reduction, rational matrix inverses, polynomial composition/GCD, `xgcd` PFD, and 254-bit ZK prime RREF | Required dependency (`pyproject.toml`) |

### 1.2 Build, Test & Verification Commands
- **Build C++20 core in-place (`fold-mb`):** `python setup.py build_ext --inplace` (or `pip install -e .`)
- **Run unit + audit regression suite (`fold-mb`):** `pytest tests/test_fold_mb.py` (64 tests total, including `test_audit_p0_fixes_regression` and `test_audit_p1_fixes_regression`)
- **Build & verify Lean 4 tactics (`fold-lean`):** `lake build && lake env lean DemoFoldTactic.lean && lake env lean DemoBitVec.lean && lake env lean DemoDet.lean` (Lean `v4.37.0`)
- **Run ZK & Codegen benchmarks:** `fold-zk bench` / `python benchmarks/bench_sota_vs_z3.py`; `fold-codegen bench` / `python benchmarks/bench_sota_vs_sympy.py`

---

## 2. Native C++20 + OpenMP Core (`fold-mb/src/fold_core.cpp`, 1,993 lines)

`src/fold_core.cpp` exports **16 kernels** via `PYBIND11_MODULE(_core, m)`. All modular arithmetic uses 61-bit primes $p < 2^{61}$ (chosen from `PRIMES_61` in `finite_field.py`) so sums $a + b < 2^{62}$ never overflow `uint64_t` and products $a \cdot b < 2^{122}$ reduce in a single hardware instruction without heap allocation.

### 2.1 Core Primitives & Data Structures
1. **`mulmod_61(a, b, p)` & `invmod_61(a, p)`:**
   - GCC/Clang: `static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % p)`.
   - MSVC: `_umul128(a, b, &hi)` + `_udiv128(hi, lo, p, &rem)` for cross-platform Windows wheels.
   - `invmod_61`: iterative signed extended Euclidean algorithm.
2. **Compact Key Packing (`M <= 15`, 64-bit `uint64_t`):**
   - Stores exponent vector $m \in \mathbb{Z}_{\ge 0}^M$ as 4-bit nibbles (`m[i] < 16`) inside one `uint64_t`, with `sum_m` in top bits so integer comparison `k1 < k2` equals the Pass 1 Lyapunov potential $\Phi(m)$ directly.
3. **Wide-Key Arena (`WideArena`, `M <= 64`, 4-byte heap IDs):**
   - Each exponent vector is stored as a fixed 64-byte aligned `WideKey` (`std::array<uint8_t, 64>` supporting exponents up to 255 across 64 hyperplanes).
   - `FlatHashTable` uses open addressing with linear probing, FNV-1a/splitmix64 hashing, and 32-bit integer slot indices (`int32_t`) inside the `std::priority_queue` max-heap—eliminating 64-byte key copies on every heap sift and cutting peak RAM by $16\times$.
4. **`MonomArena` (Hardware Multiplier DAG Peeling):**
   - Open-addressing hash map from sorted `std::vector<int32_t>` squarefree wire-ID monomials to `uint64_t` mod-$p$ coefficients, paired with an inverted adjacency index `var_to_mids[v]` listing all active monomial IDs containing wire `v`.
5. **Parallel Wang Rational Reconstruction (`wang_reconstruct_crt2` / `crt3`):**
   - Combines 2 or 3 61-bit residues using 128-bit / `__int128` CRT (`M_2 \approx 2^{122}` or `M_3 \approx 2^{183}`), then runs the extended Euclidean algorithm stopping at $r_k < \sqrt{M/2}$ to recover exact $(a, b) \in \mathbb{Z} \times \mathbb{Z}_{>0}$ with $2|a|b < M$. For 3-prime CRT, uses the 3rd prime strictly as an independent check (`a \equiv b \cdot r_3 \pmod{p_3}`) before accepting.


### 2.2 Complete Inventory of Exported C++20 Kernels (`fold_mb._core`)

| Kernel Name | Mathematical Role | Complexity & Implementation Notes |
| :--- | :--- | :--- |
| `mulmod_61`, `invmod_61` | 61-bit modular multiply / inverse | Branch-free 128-bit multiply; iterative extended GCD |
| `csr_matvec_modp` | Sparse CSR matrix-vector product mod $p$ | OpenMP parallelized across rows; used by Krylov solvers |
| `berlekamp_massey_modp` | Minimal polynomial of linear recurrence over $\mathbb{F}_p$ | $O(L^2)$ word arithmetic; feeds Wiedemann solver |
| `wiedemann_krylov_sequence` | Generates $u^T A^k v \bmod p$ Krylov stream | Avoids dense fill-in on large IBP matrices |
| `sparse_markowitz_peel_modp` | Markowitz minimum-degree sparse elimination mod $p$ | Dynamically peels rows/cols with fill-in score $\le \text{max\_markowitz\_score}$ (default 4); solves $300\times 300$ IBP systems (760 nnz) in **12.8 ms** |
| `pass1_heap_peel_modp` | Single-prime compact-key ($M \le 15$) Pass 1 DAG heap | Pop-once max-heap ordered by Lyapunov potential $\Phi(m)$ |
| `pass1_heap_peel_2prime_wang` | OpenMP 2-prime Pass 1 + Wang rational reconstruction ($M \le 15$) | Parallelizes prime evaluations across threads + two-pointer merge |
| `pass1_heap_peel_wide_modp` | Single-prime wide-key ($M \le 64$) Pass 1 DAG heap | Uses `WideArena` + 4-byte slot IDs in max-heap |
| `pass1_heap_peel_wide_2prime_wang` | OpenMP 2-prime wide-key Pass 1 + Wang CRT ($M \le 64$) | Powers full 15d/5v Entry `(14, 75)` (32,795 terms) in **0.125 s** Pass 1 |
| `pass1_heap_peel_multi_prime` | OpenMP $k$-prime batch Pass 1 | Used when rational coefficients exceed $2^{122}$ |
| `peel_1d_linear_modp` | 1D linear $\mathcal{NBC}$ peeling + Horner $(x-\rho)$-adic synthetic division | Powers Class II univariate split-prime Galois-$\mathcal{NBC}$ in $O(\sum m_i)$ |
| `f2_bitpacked_solve` | 64-bit word-packed $\mathbb{F}_2$ Gaussian elimination | Uses `uint64_t` bitsets + XOR pivot reduction (`>= 32` rows) |
| `verify_arithmetic_circuit_dag` | OpenMP multi-prime reverse-topological DAG multiplier verifier | Peels `BUF/NOT/AND/NAND/XOR/XNOR/OR/NOR` in $\mathbb{Z}[x]/\langle x_i^2-x_i\rangle$ over `n_primes = max(2, (len(z_bits)+65)//60)` primes |
| `pass2_canonicalize_3prime_wang` | OpenMP 3-prime Pass 2 polynomial composition + top-down canonicalization + Wang CRT | Uses `Monom16` (`std::array<uint8_t, 16>`) sorted sparse `PolyModP` to eliminate Python/SymPy round-trips on high-degree numerators |

---

## 3. Module-by-Module Implementation Walkthrough (`fold-mb/fold_mb/`)

### 3.1 Class I: Linear Hyperplane Arrangements & Finite-Field Core
1. **`arrangement.py` (`HyperplaneArrangement`):**
   - Clears rational denominators per hyperplane into primitive integer normals $\tilde{n}_i \in \mathbb{Z}^r$ and offsets $\tilde{c}_i \in \mathbb{Z}$ (`lcm` tracking exact scale factors).
   - **Critical Audit Fix (Commit `51a1263`):** `_compute_circuits_on` uses exhaustive subset search up to `tot_combs <= 150000` with a bitwise `seen_once != seen_twice` prefilter (previously `3000`, which caused cyclic-shift RREF fallback on 15-hyperplane Entry `(14, 75)` to miss 12 of 46 circuits). On Entry `(14, 75)`, all 46 minimal circuits resolve deterministically in `0.021 s`.
   - `find_circuit_mask(bitmask)`: $O(1)$ bitmask lookup against precomputed affine ($\Delta_C \neq 0$) and central ($\Delta_C = 0$) circuit masks; prioritizes affine degree-lowering Move B over central Move C.
2. **`nbc_pfd.py` (`fold_mb_nbc_reduce`, `_pass2_flint`, `_canonicalize_nbc_flint`):**
   - **Pass 1 Dispatch:** Routes `M <= 15` to compact 64-bit C++20 heap (`pass1_heap_peel_2prime_wang`), `15 < M <= 64` to wide-key C++20 heap (`pass1_heap_peel_wide_2prime_wang`), and pure symbolic parameters / unsupported shapes to Numba or `Fraction` heap.
   - **Pass 2 Dispatch (P1-6 Audit Acceleration):**
     - Constant numerator ($\deg P = 0$): $O(1)$ scalar scaling per terminal support.
     - Polynomial numerator ($\deg P \ge 1$): Attempts `_try_pass2_cpp_3prime_wang` (C++20 `pass2_canonicalize_3prime_wang`), then `_pass2_flint` (`flint.fmpq_mpoly` with `num_params == 0` fast path, `b_den` folded into `fmpq` scalars, and `leftover_cache[l_key]`), or `pass2_modp(..., return_flint=True)`.
     - Top-down canonical completion `_canonicalize_nbc_flint`: computes lexicographically first complementary coordinates $C(I)$ via single reversed-column `rref()` on $N_I[:,::-1]$, reducing strictly inside FLINT from $|I|=r$ down to $|I|=1$ before converting final output to SymPy.
   - **Steps 1–2 (`symbolic_support_pass1`, `flat_jet_simple_coefficients`):** Pure integer-tuple exploration of $\mathcal{T}(\mathcal{A}, m)$ and $1\times 1$ simple-flat residue extraction $P(p_F)/\prod_{\ell\notin F} H_\ell(p_F)$.
3. **`finite_field.py`:**
   - `PRIMES_61`: Deterministic list of 61-bit primes ($p < 2^{61}$). Bad-prime guard filters out primes dividing circuit denominators, offsets, or $\det N_S$.
   - `_eval_pass2_single_prime`: Kept strictly in `flint.nmod_mpoly` (eliminating `nmod_mpoly <-> dict` inner-loop round-trips in P1-6, cutting Entry `(03, 89)` deg-6 `modp` Pass 2 by $6.3\times$: `1.70 s -> 0.26 s`).
   - `rref_nullspace_modp_flint` / `rref_solve_modp_flint`: Pivot-locked canonical RREF over `flint.nmod_mat`.
   - `thiele_detect_degrees_modp`, `build_nbc_ansatz_basis`, `reconstruct_nbc_blackbox`: Step 2 direct $\mathcal{NBC}$ black-box fitter.
   - `SparseModPMatrix`, `sparse_markowitz_solve_modp`, `wiedemann_solve_modp`, `block_lanczos_solve_modp`, `sparse_solve_crt`: Large-scale sparse modular linear algebra for IBP systems.



### 3.2 Class II: Nonlinear Kinematic Lifts & Algebraic Matroids
1. **`linearizing_lift.py`:**
   - `quadratic_splitprime_galois_pfd`: For $k \le 2$ quadratics, uses Tonelli–Shanks split-prime linearization + C++20 `peel_1d_linear_modp` + Galois conjugate folding.
   - **P1-2 Audit Fix (`_flint_fmpq_poly_pfd`):** For $k \ge 3$ coprime quadratics, bypasses the $O(2^k)$ simultaneous quadratic-residue prime search completely via FLINT `fmpq_poly.xgcd` binary-tree decomposition + $D_i$-adic synthetic division (10 coprime quadratics solved & verified in **`0.033 s`**, $478\times$ faster than $15.8\text{ s}$).
   - `kallen_landau_lift_pfd`, `momentum_twistor_lift_pfd` (tested on genuine $\sqrt{\Delta_5} = \operatorname{tr}_5$ in P2), `conic_stereographic_lift_pfd` (tested on algebraically dependent 4-var 5-denom conic in P2).
2. **`algebraic_matroid.py` (`AlgebraicMatroid`, `algebraic_matroid_nbc_pfd`):**
   - Evaluates $\mathbb{F}_p$-Jacobian $J(\mathbf{x}_0) \bmod p$ via `flint.nmod_mat.rref()` to certify Leinartas algebraic independence without Gröbner bases.
   - **P1-3 Audit Fix:** Dynamically auto-tunes Nullstellensatz search degree up to the Macaulay bound $\min(6, \sum \deg D_j - r + 1)$, solving random 3-quadratic 2-variable systems with **`spurious_denoms = 0`** and zero resultant blowup.
3. **`nonlinear.py`:**
   - `stratified_nonlinear_pfd`: 3-tier waterfall (Linear $\mathcal{NBC}$ $\to$ `nullstellensatz_peel_modp` $\to$ `adjugate_sylvester_peel` using last column of $\operatorname{adj}(\mathcal{S}^T)$ with zero rational divisions).
   - `solve_baikov_spanning_cut_laporta` & `solve_baikov_multicut_gluing`: Pivot-locked multi-prime `flint.nmod_mat.rref()` + CRT/Wang spanning-cut Laporta and bottom-up sub-sector gluing.

### 3.3 Class III: Baikov Determinantal Syzygies & Rectangular Minors
1. **`baikov_blueprint_c.py`:**
   - `baikov_maximal_cut_isp_syzygies` (Mode A) & `solve_baikov_maximal_cut_isp_laporta`: Reduces strictly in $\mathbb{Q}[z_{\mathrm{ISP}}]$.
   - **P1-4 Audit Fix:** Added proportionality and duplicate vector filtering (pruning duplicate Syz 3 on the 2-loop double box $\to$ strictly **3 minimal syzygies**, 2 canonical masters).
   - `desnanot_jacobi_cut_syzygies` (Mode B): Builds exact $z_e \mid \phi_e$ syzygies via Laplace minors of $W_{\mathrm{cut}}(z)$ divided by `flint.fmpq_mpoly.gcd`, explicitly tagged `"completeness": "combinatorial_circuit_submodule"` (vs. `"full_syzygy_module"` for full spanning-cut RREF).
   - `_filter_minimal_generators_fp`: Incremental echelon pruning in `flint.nmod_mat`.
2. **`fold_det.py`:**
   - `eagon_northcott_syzygies`: Exact `flint.fmpq_mpoly` Laplace syzygies for arbitrary $m \times n$ rank-$t$ minor ideals (`3x5` 2-minors: 80 syzygies in `4.8 ms`).
   - `mimo_transfer_pfd` & `smith_mcmillan_form_1d`: Control-theory rational matrix wrappers.

### 3.4 Class IV: Tropical Lee–Pomeransky, MB Homotopy & Toric Geometry
1. **`toric_tropical.py` (`tropical_lp_epsilon_eval`, `triangulate_normal_fan_exact`):**
   - Full-$\mathbb{R}^E$ inward normal fan $\Sigma(G)$ triangulation with exact primitive integer rays $\mathbf{w}_j$ and Axiom I torsion index $g_\sigma = |\det V_\sigma|$.
   - **P1-5 Audit Fixes:**
     - Pointed non-simplicial cone section uses `c_in = barycenter - a_v` with LP Chebyshev center fallback + `Delaunay(..., qhull_options="QJ")` + lower-dimensional scaleless Newton-polytope guard (`aff_dim < n_vars`), fixing crashes on massless 1-loop box and 2-loop kite.
     - $y = u^2$ endpoint stretching in Euclidean Gauss–Legendre quadrature cut 2-loop 3-mass sunset (`n_quad=10`) finite-part error from `3.4%` down to **`0.07%`** (`0.008%` at `n_quad=16`).
     - Vectorized multi-shift randomized scrambled Sobol QMC (`_integrate_tropical_cone_qmc`) for $E \ge 5$ with statistical error bars (`laurent_err`): 6-propagator evaluation cut from `54 s` to **`1.68 s`**, 2-loop kite $6\zeta(3) = 7.2127 \pm 0.0002$ in `0.88 s`.
   - **P0-5 Audit Fix:** Default Minkowskian `deform_lambda=2.0` with warning if `< 1.0`, matching Cutkosky branch cut $\operatorname{Im}[\epsilon^0] = 1.404963$ to $3.3 \times 10^{-7}$.
2. **`epsilon.py`, `minkowski.py`, `feynman_to_mb.py`, `mb_shift_algebra.py`, `laporta.py`, `diff_eq.py`, `barnes_pruner.py`:**
   - **P0-1 (`mb_shift_algebra.py`):** `_is_strip_valid` validates common contour strip across all shifted dimensions without mixing coordinates.
   - **P0-2 (`laporta.py`):** `_is_vacuum_sunset` guards sunset shortcut against firing on non-sunset topologies.
   - **P0-3 (`feynman_to_mb.py`):** Rejects/handles zero and negative propagator powers cleanly before Symanzik construction.
   - **P0-4 (`epsilon.py`):** Unevaluated leftover integrals trigger `warnings.warn`, support `strict=True`, and are exposed in `unevaluated_leftovers` instead of silently dropped.
   - `diff_eq.py`: Gauss–Manin connection builder, Picard–Fuchs Krylov classifier, and Blueprint C $2\times 2$ elliptic Wronskian gauge stripping.
3. **`fold_toric.py`:**
   - `general_markov_basis`: Pure-$\mathbb{Z}^n$ FLINT `fmpz_mat.nullspace()` + `.lll()` + Pottier–DiBiase integer $S$-pair saturation.
   - **P2 Audit Fix:** `markov_basis_contingency(3, 3, method="general")` runs general Pottier LLL saturation (`10.3 ms`, 9 minimal moves) instead of hardcoded $2\times 2$ loops.
   - `dual_cone_lattice_hilbert` & `barvinok_hilbert_series`: Axiom I torsion coset enumeration ($g=3$: `2.0 ms`, $29.3\times$ vs `Normaliz`) and Koeppe-perturbed LLL Barvinok signed unimodular decomposition ($g=1{,}009$: `20.7 ms`, 17 cones).



### 3.5 Phase 2 Engines (`fold_solve`, `fold_bool`) & End-to-End Pipeline
1. **`fold_solve.py` (`fold_solve_0d`, `build_macaulay_action_matrices`, `count_real_roots_hermite`):**
   - Pre-eliminates degree-1 equations (`linear_elim=True`), prunes the Macaulay matrix $\mathcal{M}_D$ to extremal vertices of the BKK Minkowski hull (`ConvexHull`), solves via `flint.nmod_mat.rref()`, checks border closure & commutativity $[M_{x_i}, M_{x_j}] = 0$, lifts via CRT/Wang, and computes roots via eigendecomposition.
   - **P0-6 Audit Fix:** Replaced $O(N^3)$ Hermite form construction with $O(N^2)$ trace form + dynamic relative eigenvalue tolerance `dyn_tol = max(1e-9, 1e-10 * norm_H)` to prevent spurious zero-eigenvalue flips on poorly scaled action matrices.
2. **`fold_bool.py` (`build_multiplier_netlist`, `_detect_adder_macros`, `verify_arithmetic_circuit_dag`, `parse_aiger`):**
   - **P1-1 Audit Fix:** `build_multiplier_netlist(..., arch="wallace", final_adder="ripple"|"kogge_stone")` constructs a genuine multi-stage $O(\log n)$-depth Wallace carry-save tree (depth $\approx 8$ at 32-bit, replacing the old column-by-column ripple tree) with optional Kogge–Stone parallel-prefix final adder. `parse_aiger` memoizes inverted literals (`inv_map`) to prevent duplicate `NOT` gate blowup.
   - **Post-Audit Regression Fix (Commit `0b0f498`):**
     - Replaced an accidental $O(N^2)$ nested scan in `_detect_adder_macros` with an $O(N)$ `xor_by_var` adjacency index and `set(a_bits)`/`set(b_bits)` membership lookups.
     - Extended `mod_2w` cutoff in `fold_macro_compressed_peel` from `<= 128` to `<= 256` output bits, dropping 128-bit Wallace verification (99,253 gates) from `73.4 s (proven=False)` to **`0.3654 s (proven=True)`** (and catching single-gate injected NAND bugs in `0.42 s`).
     - If remaining gates contain non-FA/HA prefix logic (e.g., Kogge–Stone / Brent–Kung), execution falls through to C++20 `_core.verify_arithmetic_circuit_dag` (multi-prime OpenMP reverse-topological DAG cone peeling).
3. **`sector_symmetry.py`, `sparse_reconstruct.py`, `exporters.py`, `cli.py`:**
   - `sector_symmetry.py`: Pak canonicalization + Newton-polytope rank scaleless pruning (2-loop double box: 127 sectors $\to$ 84 scaleless zeros pruned, 43 collapsed to 18 unique orbits in `0.2387 s`).
   - `sparse_reconstruct.py`: Ben-Or/Tiwari + Cuyt–Lee rational reconstruction (`0.7699 s`) and `reduce_topology_end_to_end` (`0.2830 s`).
   - `exporters.py` & `scripts/fold_mb.m`: Native exporters for **FORM**, **Mathematica (`FoldNBC`)**, **Maple**, and **JSON**.

---

## 4. Zero-Trust Lean 4 Co-Processor (`fold-lean`, Lean `v4.37.0`)

`fold-lean` implements an **untrusted oracle + verified kernel checker** architecture so that Lean 4 never trusts external Python/C++ code and every proved theorem depends strictly on `[propext, Classical.choice, Quot.sound]` (**zero `sorryAx`**, **zero `Lean.ofReduceBool`**).

### 4.1 Module Architecture (`fold-lean/FoldLean/`)
1. **`Core.lean` & `Q.lean` (`fold_pfd` kernel):**
   - Represents rationals as `Q := Int × Nat` meaning $p / (q + 1)$ so denominators are strictly positive by construction and kernel arithmetic reduces via native `Int`/`Nat` `rfl` without `Rat.normalize` / `Nat.gcd` blocking.
   - `FoldStep` (`keep`, `moveB circuit delta`, `moveC circuitRest jMax`) encodes the Pass 1 DAG reduction trace.
   - `Proofs.lean`: Proves `fold_dag_sound`—if the boolean verifier `verifyFoldDag H initM steps target = true` (checked via `rfl`) and `∀ j < H.length, evalAffine (H.getD j []) vars ≠ 0`, then `evalInvProd hs initM = evalTerms hs target` over `Rat`.
2. **`Bridge.lean` & `Tactic.lean` (P3 Audit Hardening, Commits `8243a48`, `16c16b8`):**
   - **Process & IPC Fix:** Replaced hardcoded `"python"` with dynamic `getPythonCmd` (`FOLD_PYTHON` env override $\to$ `python3` $\to$ `python`) and `getOracleScript` (`FOLD_LEAN_ROOT`). Resolved stdin/stdout pipe deadlock by writing newline-terminated JSON and reading via `sys.stdin.readline()` in `fold_oracle.py`.
   - **Affine Denominator & RHS Normalization:** Added `rat_ofNat`, `rat_negOfNat`, `rat_natCast_add`, `rat_q_zero_add_one`, `rat_div_one` in `Bridge.lean`.
   - `hnz` discharge uses `simp only [..., evalAffine, evalAffine.dot, qToRat, rat_q_int_one, rat_q_neg_int_one]; grind`, and final goal closing distributes `<;> (first | ac_rfl | grind)` across both `Eq.trans` subgoals—verifying arbitrary affine forms (`z - 3`, `2*z + 1`), swapped term orders, and subtraction while rejecting false identities.
   - Ordering invariant in Pass 1 `simp only`: `rat_q_int_inv_one` / `rat_q_neg_int_inv_one` precede `rat_ofNat` so unit-denominator coefficients simplify cleanly before `ac_rfl` runs on multi-variable targets like `demo_4v_6h` (`1.8 s`).
3. **`BitVec.lean` & `BitVecProofs.lean` (`fold_bv_mul` kernel):**
   - Represents signed integer coefficients as `(pos, neg) : Nat × Nat` (`pos - neg`) to stay in primitive C++ `Nat` arithmetic inside Lean's kernel.
   - Uses a 20-deep LSB-first binary `Trie` keyed by `maxVar` for $O(\log N)$ bucket lookup/update during reverse-topological peeling, plus macro-compressed `MacroStep` certificates for Half/Full-Adders. Proves 8-bit (`1.62 s` kernel) and 16-bit (`8.36 s` kernel) Wallace multipliers where `bv_decide` times out (`>30 s`).
4. **`Det.lean`, `DetPoly.lean`, `DetPolyProofs.lean` (`fold_det` kernel):**
   - Packs multivariate monomials into base-16 `Nat` exponents (`m1 + m2` multiplies monomials in a single GMP addition) with `(pos, neg)` numerators and bottom-up $O(N\log N)$ pairwise `dMerge`.
   - `verifyDetExprEq_sound` proves $4\times 8$ Grassmannian Plücker (`2.76 s` vs `grind` `5.51 s`) and $5\times 5$ Desnanot–Jacobi (`3.56 s` vs `grind` `14.4 s`, $4.04\times$ faster).



---

## 5. ZK-SNARK Circuit Verifier (`fold-zk`, BN254 / BLS12-381)

`fold-zk` replaces SMT bit-blasting (Z3/CVC5) and Gröbner ideal solvers (Singular) on 254-bit prime fields with C-level FLINT finite-field linear algebra and reverse-topological DAG peeling.

### 5.1 Core Modules (`fold-zk/fold_zk/`)
1. **`field.py`:**
   - Supports 254-bit BN254 (`21888242871839275222246405745257275088548364400416034343698204186575808495617`) and BLS12-381 primes.
   - `rref_nullspace_modp`: Routes directly to C-level `flint.fmpz_mod_mat` when `python-flint` is available, with pure-Python big-int fallback.
   - `f_sqrt_modp`: Tonelli–Shanks modular square root over 254-bit primes.
2. **`r1cs_parser.py`:**
   - Parses and serializes standard **iden3 Circom / SnarkJS binary `.r1cs` format** (Header, Constraints, Wire2Label sections) into `R1CSCircuit(n_wires, n_pub_out, n_pub_in, n_prv_in, prime, constraints)`.
3. **`underconstrained.py` (`find_underconstrained_signals`):**
   - **Stage 1 (On-Variety Witness Construction):** Solves R1CS constraints $A(w)\cdot B(w) - C(w) \equiv 0 \pmod p$ topologically (`_solve_1var_constraint`: handles linear $q_2 = 0$ and quadratic $q_2 w^2 + q_1 w + q_0 = 0$ via Tonelli–Shanks, plus underdetermined FLINT RREF) so Jacobian evaluation happens strictly **on the circuit variety** $w^*$ (never at off-variety random points).
   - **Stage 2 (Multi-Root Branch Splitting & Boundary Probing):** Splits quadratic multi-root branches (e.g., $w^2 = 1 \implies w \in \{1, p-1\}$) and tests zero/boundary inputs (`in = 0` for `IsZero` inverse leaks).
   - **Stage 3 (FLINT Jacobian Nullspace & Concrete Exploit PoC):** Computes $\ker_{\mathbb{F}_p}(J_F(w^*))$ restricted to non-input wires via `flint.fmpz_mod_mat`, and constructs verified concrete counterexample witness pairs $(w_1 \neq w_2)$ with identical public inputs satisfying 100% of R1CS constraints (`verify_witness(circuit, w_1) and verify_witness(circuit, w_2)`).
4. **`peeler.py` (`verify_circuit_equivalence`, `verify_circuit_symbolic_flint`):**
   - Peels witness constraints in true reverse-topological dependency order over $\mathbb{F}_p$ ($O(\text{constraints})$ DAG verification on 65-round Poseidon) and supports exact sampling-free symbolic equivalence via `flint.fmpz_mod_mpoly`.
5. **`cert_lean.py`:** Emits standalone Lean 4 `Int mod p` peeled equivalence certificates.

---

## 6. Certified Symbolic-to-Silicon Compiler (`fold-codegen`)

`fold-codegen` (`FOLD-Silicon`) bridges `fold-mb` algebraic reduction with branch-free, zero-allocation C++20/CUDA kernel generation and Lean 4 `Rat` equivalence certificates.

### 6.1 Compilation Pipeline (`fold-codegen/fold_codegen/`)
1. **Front-End Simplification (`fold_bridge.py`):**
   - `compile_rational_pfd`: Routes multivariate rational transfer functions through `fold_mb.nbc_pfd.fold_mb_nbc_reduce` so shared hyperplane reciprocals $1/H_j(z)$ are computed once and reused.
   - `compile_matrix_inverse`: Compiles symbolic $n\times n$ matrix inverses via a **memoized $\binom{n}{k}^2$ minor DAG** (`inv_det = 1.0 / det`, strictly **1 division total** instead of $n^2$ divisions and $O(n!)$ Leibniz expansion).
2. **IR Optimization (`ast.py`, `cse.py`, `horner.py`, `compiler.py`):**
   - Hash-consed expression DAG + greedy Common Subexpression Elimination (CSE) + Horner factoring + hardware Fused Multiply-Add (`FMA(a, b, c)`) chaining.
3. **Zero-Allocation Emitters (`emitter_cpp.py`, `emitter_cuda.py`):**
   - Emits standalone dependency-free `.hpp` headers (`std::fma`, `constexpr`-safe, `#pragma omp simd` batch loops) and `.cuh` CUDA device kernels.
   - Verified on GCP Xeon (`g++ -O3 -std=c++20 -march=native -mfma`, 2M–5M evals): $6\times 6$ symbolic matrix inverse compiles in `2.69 ms` (`790×` faster than SymPy `inv+cse` at `2,124.8 ms`) and executes in **`149.14 ns/eval`** (`6.02×` faster than SymPy's `897.59 ns/eval`, max numerical diff `5.82e-11`).
4. **Formal Proof Certificate (`cert_lean.py`):** Emits a Lean 4 theorem proving the flat SSA register sequence algebraically equals the original specification over `Rat`.



---

## 7. Complete Post-Audit Verification & Fair GCP Xeon Benchmark Ledger

All `fold-mb` benchmarks were re-run post-audit on **GCP `c2-standard-8`** (Intel Xeon 3.10 GHz, 8 vCPUs, 32 GB RAM, Ubuntu 22.04 LTS, `python-flint 0.9.0`, `Singular 4.2.1`, `msolve 0.11.0`, `4ti2 1.6`, `Normaliz 3.8.9`, `FORM 5.0` / `LinApart3`, `pySecDec 1.6.6`, `Z3 4.8.12`). Raw artifacts: `benchmarks/results_final_sota.json`, `benchmarks/results_fair_audit.json`, `benchmarks/results_phase1_e2e.json`, `benchmarks/results_phase2_sota.json`.

### 7.1 Post-Audit Headline SOTA Results

| Domain & Benchmark | SOTA Competitor (Compiled C/C++/FORM) | `fold-mb` / Vertical (Post-Audit) | Verification & Fairness Status |
| :--- | :--- | :---: | :--- |
| **Class I: Entry (14, 75) Full 15d/5v** *(32,795 terms)* | `LinApart3` (`tform -w8`): `87.57 s`<br>`Singular slimgb+reduce`: `1.092 s`<br>`Singular pfd.lib`: `>60 s` (T/O) | **`0.2385 s`** (`0.1252 s` P1) | **367× vs FORM**, **4.58× vs `slimgb+reduce`**, exact residual 0 |
| **Class I: Entry (03, 89)** *(424 terms)* | `Singular pfd.lib`: `8.826 s`<br>`LinApart3`: `1.88 s` | **`0.0147 s`** warm (`0.0161 s` cold) | **600× vs `pfd.lib`**, **128× vs FORM** |
| **Class I: Power Ladder ($\nu_e=4$)** *(2,304 terms)* | `Singular pfd.lib`: `17.051 s`<br>`Singular slimgb`: **`0.001 s`** | **`0.0142 s`** | **1,200× vs `pfd.lib`**; `slimgb` faster on decoupled 3-plane blocks |
| **Class II: Twistor ($\sqrt{\Delta_5}$) & Euler Conic** | Standard CAS: Unsupported | **`0.7016 s`** (6 terms) / **`0.2784 s`** (17 terms) | Real $\sqrt{\Delta_5}=\operatorname{tr}_5$ & dependent 4-var conic (P2 fix) |
| **Class III: Double Box Mode A** *(7 cuts, 2 ISPs)* | `Singular syz` (2v cut): **`0.001 s`**<br>`Singular syz` (9v uncut): `>30 s` (T/O) | **`0.1266 s`** (3 minimal syz, 2 masters) | Fair 2v cut comparison added (P1-4 / P2) |
| **Class IV: 1-Loop Bubble (Eucl. / Mink.)** | `pySecDec`: `0.20 s` eval (`33.73 s` cold) | **`0.0031 s`** warm / **`0.0392 s`** Mink. | 16-digit Eucl.; Cutkosky Im err `3.3e-7` |
| **Class IV: 2-Loop 3-Mass Sunset** *(12 cones)* | `pySecDec`: 3–5 min C++ build | **`0.0282 s`** | $\epsilon^{-2}=-3.0$ exact; **0.07%** finite error ($y=u^2$ stretch) |
| **Phase 1 Pipeline (`results_phase1_e2e.json`)** | `Kira`/`Singular` setup: ~4–8 s | Pak `0.2387 s`, Markowitz `0.0128 s`, E2E **`0.2830 s`** | 84 zero sectors pruned, 18 orbits, 7 masters |
| **EDA: True Wallace Multipliers (16–128 bit)** | `Z3 4.8.12`: `>5 s` (T/O) / Infeasible | `2.7 ms`, `11.5 ms`, `48.5 ms`, **`0.3654 s`** (128-bit) | 99,253 gates `proven=True`; bug caught in `0.42 s` |
| **0D Solving: Robot IK / Katsura-4** | `msolve`: `0.0090 s` / **`0.0105 s`** | **`0.0046 s`** / `0.1927 s` | `msolve` C F4 wins on dense unstructured Katsura-4 |
| **Toric: $3\times 3$ Markov / Dual-Cone ($g=3$)** | `4ti2`: `0.0277 s` / `Normaliz`: `0.0586 s` | **`0.0103 s`** (general Pottier) / **`0.0020 s`** | General LLL saturation (P2); **29.3× vs Normaliz** |
| **Verticals: `fold-lean` / `fold-zk` / `fold-codegen`** | Lean `grind` T/O; Z3 T/O; SymPy `897 ns` | `demo_4v_6h` `1.8 s` (0 `sorryAx`); `Poseidon-65` `772 ms`; $6\times 6$ inv **`149 ns`** | All 11 Lean demos pass strictly on standard axioms |

### 7.2 Adversarial Audit Resolution Matrix (P0–P3)
- **P0 (Correctness, `8582228`):** P0-1 MB strip cross-dim validation; P0-2 `_is_vacuum_sunset` guard; P0-3 zero/negative propagator powers; P0-4 `unevaluated_leftovers` warnings + `strict=True`; P0-5 Minkowskian `deform_lambda=2.0`; P0-6 $O(N^2)$ Hermite trace + dynamic tolerance.
- **P1 (Scaling, `2f2ca61`, `4ea743e`, `80e0877`, `0b0f498`):** P1-1 true Wallace+Kogge-Stone + $O(N)$ macro peel (`128`-bit in `0.365 s`); P1-2 FLINT `xgcd` binary-tree PFD ($k\ge 3$); P1-3 auto-tuned Nullstellensatz degree (`0` spurious poles); P1-4 strictly 3 minimal Mode A syzygies + submodule labeling; P1-5 massless IR normal-fan triangulation, $y=u^2$ stretching (`0.07%` sunset error), scrambled Sobol QMC for $E\ge 5$; P1-6 C++20 3-prime Pass 2 + FLINT/modp inner-loop caching.
- **P2 (Fairness, `2744c9b`, `a6d0dfd`, `1c12cf3`, `598ccfa`):** Subprocess startup parsers (`msolve`/`4ti2`), general Pottier LLL Markov basis, genuine $\sqrt{\Delta_5}$ and dependent conic inputs, fair Singular 2v cut & tangent-module comparisons, cross-platform `tempfile.gettempdir()`, `README.md` + `WHY_FOLD.md` sync.
- **P3 (`fold-lean`, `8243a48`, `16c16b8`):** Line-delimited JSON oracle IPC, dynamic `FOLD_PYTHON`/`python3` discovery, `Bridge.lean` cast lemmas, full affine denominator (`z - 3`, `2*z + 1`) and swapped/subtraction RHS verification with zero `sorryAx`.



---

## 8. Open Engineering Limitations & Checklist for External Auditors

To assist an external AI or human auditor in targeting real remaining weaknesses rather than already-fixed bugs:
1. **Synthesized Booth-4 + Prefix-Adder AIGs (`u_4bp_wt_lf_128.aig`):** Currently, `fold_macro_compressed_peel` handles FA/HA Wallace/Ripple carry-save trees, while arbitrary Booth-4 + Ladner–Fischer AIGs fall through to monolithic `MonomArena` peeling (which can exceed 32 GB RAM on 155k-gate synthesized AIGs). Closing this requires output-bit-slice peeling (`z_0, z_1, ...`) + inverter-phase folding + PAC proof emission (`.proof`).
2. **Python Dispatch Overhead on Small Baikov Modules:** Mode B Sunrise takes `2.17 s` in Python vs `<2 ms` in C++ Singular due to Python loop/AST overhead; porting `desnanot_jacobi_cut_syzygies` and `barvinok_decompose_cone` into `src/fold_core.cpp` is the next engineering step.
3. **`fold-lean` Oracle Latency:** `fold_pfd` still spawns an external `python3` process (`~0.7–0.9 s` startup) for circuit discovery; moving circuit RREF directly into `Lean.Meta` will eliminate external dependencies and enable Mathlib compatibility.
4. **`fold-zk` Deep Multi-Variable Nonlinear Bugs:** Local on-variety Jacobian rank + single-variable quadratic branch splitting catches linear/rank-drop/quadratic-ambiguity bugs with verified PoCs, but arbitrary multi-variable algebraic non-uniqueness with full Jacobian rank requires combining `fold_solve` Macaulay action matrices over $\mathbb{F}_p$ on isolated gadgets.
5. **Recommended Code Audit Checks:**
   - Verify bad-prime filtering in `finite_field.py` and `linearizing_lift.py` when denominators have large rational coefficients.
   - Verify `fold_macro_compressed_peel` `mod_2w` behavior when `exact_integer=True` and `len(z_bits) > 256` (e.g., 256-bit multipliers).
   - Verify `FoldLean/Tactic.lean` behavior on affine denominators with non-unit rational fraction coefficients (e.g., `(1/2)*z - 3/4`).

