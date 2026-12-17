# FOLD Complete Technical, Mathematical & Strategic Context Guide

> **Purpose:** Self-contained technical onboarding and reference document for AI agents and engineers working on `fold-mb` and the sibling `fold-*` ecosystem (`fold-zk`, `fold-codegen`, `fold-lean`). Reading this document gives full context on the mathematics (how and when FOLD bypasses the Gröbner basis bottleneck), C++20/FLINT/Python implementation, verified SOTA benchmarks, known bugs/fixes, repo layout, and the long-term roadmap.

**Workspace Root:** `C:\Users\yoges\dmoen-core\`
- **Core Engine:** `C:\Users\yoges\dmoen-core\fold-mb` (`https://github.com/CacheCarti/fold-mb.git`, `v1.6.2`)
- **Sibling Verticals:**
  - `C:\Users\yoges\dmoen-core\fold-zk` (ZK-SNARK R1CS equivalence & under-constrained detector)
  - `C:\Users\yoges\dmoen-core\fold-codegen` (FOLD-Silicon: certified C++20 / CUDA symbolic compiler)
  - `C:\Users\yoges\dmoen-core\fold-lean` (Zero-trust Lean 4 tactics: `fold_pfd`, `fold_bv_mul`, `fold_det`)

---

## 1. The Mathematical Foundation: Why and How FOLD Bypasses the Gröbner Bottleneck

### 1.1 The Mayr–Meyer EXPSPACE Wall vs. Structured Ideals
By the theorem of **Mayr and Meyer (1982)**, polynomial ideal membership in $\mathbb{Q}[x_1,\dots,x_r]$ for **arbitrary, unstructured ideals** is **EXPSPACE-complete**, exhibiting doubly-exponential degree growth $d^{2^{\Omega(r)}}$. No algorithm can break this wall on worst-case random polynomial systems (which is why Post-Quantum Multivariate Quadratic cryptography relies on it).

However, **~95% of real-world algebraic bottlenecks** in theoretical physics, chip verification (EDA), zero-knowledge cryptography, robotics, control theory, and algebraic statistics do **not** come from random polynomials. They belong to **rigid geometric families** where Buchberger's global $S$-polynomial elimination does massive unnecessary work by forgetting the underlying combinatorial, determinantal, lattice, or DAG structure.

**Finite Orbit-Lattice Decomposition (FOLD)** replaces global Buchberger $S$-polynomial reduction with **Four Structural Axioms**:
1. **Axiom I (Ghost De-singularization & Torsion Projectors):** Degenerate intersections and non-unimodular lattice cones ($g_\sigma = |\det V_\sigma| > 1$) are resolved via minor-separated ghost shifts or finite-index torsion cosets $\Pi_\sigma$ instead of exponential unimodular cone subdivision.
2. **Axiom II (Local Circuit Splitting):** Reducible denominators, syzygies, and gate polynomials are peeled strictly along minimal local circuits (matroid circuits, Galois conjugate orbits, Jacobian algebraic-matroid circuits $\mathcal{M}_{\mathrm{alg}}$, Desnanot–Jacobi minor circuits, and reverse topological DAG gate cones).
3. **Axiom III (Orbit-Lattice Closure):** Terminal reductions close onto canonical, minimal, collision-free bases: Orlik–Terao No-Broken-Circuit ($\mathcal{NBC}$) bases, Leinartas-independent bases, Pak symmetry orbits, normal-fan cones $\Sigma(G)$, and Boolean quotient rings.
4. **Axiom IV (Modular & Hardware-Native Closure):** Intermediate algebra runs over 61-bit prime fields $\mathbb{F}_p$ ($p < 2^{61}$) in C++20 (`__uint128_t`, OpenMP, bit-packed 64-bit words) or C-level `FLINT` (`fmpz_mat`, `fmpq_mat`, `fmpq_mpoly`, `nmod_mat`, `nmod_mpoly`), lifted back to $\mathbb{Q}$ via Chinese Remainder Theorem (CRT) and Wang rational reconstruction ($2|a|b < M_k$).

---

### 1.2 Class I: Linear Hyperplane Arrangements & DAG-Topological $\mathcal{NBC}$ PFD
**Problem:** Decompose $R(x) = \frac{P(x)}{\prod_{i=1}^M \ell_i(x)^{m_i}}$ where $\ell_i(x) = n_i \cdot x + c_i$ are affine forms over $\mathbb{Q}^r$ (e.g., Mellin–Barnes denominators or multi-loop IBP rational prefactors).

1. **Homogenization & Matroid:** Clear denominators of $n_i, c_i$ to get primitive integer forms $\tilde{\ell}_i(x) = \tilde{n}_i \cdot x + \tilde{c}_i$. Embed into $\mathbb{Z}^{r+1}$ as $\hat{n}_i = (\tilde{n}_i, \tilde{c}_i)$ and adjoin the hyperplane at infinity $\hat{n}_\infty = (0,\dots,0,1)$ with total order $1 \prec \dots \prec M \prec \infty$.
2. **Circuits & Broken Circuits:** A **circuit** $C$ is a minimal linearly dependent subset ($2 \le |C| \le r+1$) with unique primitive integer relation $\sum_{j \in C \setminus \{\infty\}} \alpha_j \tilde{\ell}_j(x) + \alpha_\infty = 0$.
   - **Affine Circuit ($\infty \in C$, $\Delta_C = \alpha_\infty \ne 0$):** Dividing by $-\alpha_\infty \tilde{\ell}^m$ strictly lowers total denominator degree:
     $$\frac{1}{\tilde{\ell}^m} = \sum_{j \in C \setminus \{\infty\}} \frac{-\alpha_j / \alpha_\infty}{\tilde{\ell}^{m - e_j}}.$$
   - **Central Circuit ($\infty \notin C$, $\Delta_C = 0$):** Let $j^* = \min_\prec C$. Isolating $\tilde{\ell}_{j^*}$ gives broken-circuit replacement (preserves total degree, lowers lexicographic index):
     $$\frac{1}{\tilde{\ell}^m} = \sum_{j \in C \setminus \{j^*\}} \frac{-\alpha_j / \alpha_{j^*}}{\tilde{\ell}^{m + e_{j^*} - e_j}}.$$
   - The **broken circuit** is $C \setminus \{j^*\}$. A support $S$ is in the **Orlik–Terao $\mathcal{NBC}(\widehat{\mathcal{A}})$ basis** iff it contains no broken circuit.
3. **Single-Visit DAG Max-Heap Theorem (Pass 1):** Define the well-ordered Lyapunov potential $\Phi(m) = \bigl(\sum_{i=1}^M m_i,\, \operatorname{lex}_\succ(m)\bigr)$ (comparing exponents from index $M$ down to $1$). Every peel strictly decreases $\Phi(m)$, forming a DAG. By popping $\arg\max \Phi(m)$ from a max-heap backed by an open-addressing hash table (`WideArena` / `FlatHashTable`), **every reachable exponent state $m$ is popped and peeled at most once**, avoiding exponential path multiplicity.
4. **Pass 2 Affine Charts & Canonical Completion:** For each terminal $\mathcal{NBC}$ support $S = \{i_1,\dots,i_k\}$ ($k \le r$), extend $\{\tilde{n}_{i_a}\}$ to a full-rank basis $N_S \in \mathbb{Z}^{r \times r}$ using canonical complementary coordinate indices $C(S)$ (via reversed-column RREF). Invert $u = N_S x + c_S$ once per support $S$, substitute $P(N_S^{-1}(u - c_S))$ inside `flint.fmpq_mpoly`, and peel lower-rank supports ($k < r$) top-down in `_canonicalize_nbc_flint` until $\deg_{U}(Q_{I,m}) = 0$. When $\deg P = 0$, Pass 2 collapses to $O(1)$ scalar multiplication.
5. **Cramer-Minor Ghost Regulators:** Perturb $\tilde{\ell}_i(x) \mapsto \tilde{\ell}_i(x) + \epsilon p_i$ with exponentially separated weights $p_{a+1} > 2 B_{\mathrm{Cramer}} p_a$, where $B_{\mathrm{Cramer}} = r! (\max |\tilde{n}_{ij}|)^r$. By Laplace expansion, no rank-$r$ $(r+1)$-subset determinant can vanish in $\epsilon^1$, guaranteeing de-singularization of degenerate intersections.
6. **Direct $\mathbb{F}_p$ Black-Box $\mathcal{NBC}$ Fit (Steps 1–2):** Step 1 (`flat_jet_simple_coefficients`) extracts $1 \times 1$ simple-flat residues directly. Step 2 (`reconstruct_nbc_blackbox`) detects denominator exponents $m$ and $\deg P$ via 1D Thiele probes and solves directly for canonical $\mathcal{NBC}$ coefficients over $\mathbb{F}_p$.

---

### 1.3 Class II: Nonlinear Kinematic Varieties & Algebraic-Matroid $\mathcal{M}_{\mathrm{alg}}$ PFD
**Problem:** PFD with irreducible quadratic or higher-degree polynomial denominators $D_i(x)$ (e.g., Källén roots, non-planar 5-point letters, coupled quadratics).
1. **Univariate Split-Prime Galois-$\mathcal{NBC}$:** For $D_i(x) = a_i x^2 + b_i x + c_i$ with discriminant $\Delta_i = b_i^2 - 4a_i c_i \ne 0$, pick 61-bit primes $p$ where every non-square $\Delta_i$ is a quadratic residue ($\Delta_i^{(p-1)/2} \equiv 1 \pmod p$). Tonelli–Shanks computes $r_i \equiv \sqrt{\Delta_i} \pmod p$, splitting $D_i$ into two linear roots $(\rho_{i,+}, \rho_{i,-})$. Run $O(\sum m_i)$ C++20 1D linear $\mathcal{NBC}$ peeling (`peel_1d_linear_modp`), then fold each conjugate pair back into $(A_{i,s} x + B_{i,s}) / D_i(x)^s$. By Galois symmetry ($r_i \mapsto -r_i$ swaps $\rho_{i,+} \leftrightarrow \rho_{i,-}$), $(A_{i,s}, B_{i,s}) \bmod p$ is invariant across split primes and lifts cleanly via CRT/Wang to $\mathbb{Q}$.
2. **Exact Birational Kinematic Lifts (`linearizing_lift.py`):**
   - *Landau Lift:* $s = m_1^2 + m_2^2 + m_1 m_2 (w + w^{-1}) \implies \lambda(s, m_1^2, m_2^2) = m_1^2 m_2^2 (w - w^{-1})^2$.
   - *5-pt / 6-pt Momentum Twistor Lifts:* Rationalize $\Delta_5 = \operatorname{tr}_5^2$ as an exact polynomial square.
   - *Conic Stereographic / Euler Lifts:* Parameterize conics from a rational point $p_0 \in V(Q)(\mathbb{Q})$.
3. **$\mathbb{F}_p$-Jacobian Algebraic Matroid $\mathcal{M}_{\mathrm{alg}}$ (`algebraic_matroid.py`):** Evaluate the Jacobian $J_{ij}(\mathbf{x}_0) = \partial D_i / \partial x_j \bmod p$ at a random $\mathbf{x}_0 \in \mathbb{F}_p^r$. By the Jacobian criterion + Schwartz–Zippel, linear independence of rows of $J(\mathbf{x}_0)$ certifies **Leinartas algebraic independence** without Gröbner bases. Along any minimal circuit $C$ ($|C| \le r+1$):
   - *Case 1 ($V_\mathbb{C}(C) = \emptyset$):* Solve $1 = \sum_{j \in C} q_j D_j$ directly using **BKK mixed-volume degree bounds** + `flint.nmod_mat` CRT/Wang (**0 spurious poles**).
   - *Case 2 ($V_\mathbb{C}(C) \ne \emptyset$):* Reconstruct the irreducible algebraic relation $F_C(D) = \sum_\beta \gamma_\beta D^\beta = 0$ via Newton-polytope-pruned $\mathbb{F}_p$ probes; $F_C(0) = 0 \implies \gamma_0 = 0$, giving a central-circuit peel with **0 spurious denominators**.
4. **3-Tier Stratified Nonlinear PFD (`nonlinear.py`):** Linear $\mathcal{NBC}$ $\to$ Spurious-Pole-Free $\mathbb{F}_p$ Nullstellensatz (`nullstellensatz_peel_modp`) $\to$ Irreducible-Factored Sylvester/Adjugate (`adjugate_sylvester_peel`).

---

### 1.4 Class III: Determinantal Gram Ideals (Baikov Syzygies) & Minor Ideals
**Problem:** Dimension-shift-free Baikov IBP syzygies $\sum_{a=1}^n \phi_a(z)\frac{\partial B}{\partial z_a} + \phi_B(z) B(z) = 0$ where $B(z) = \det G(z)$ is a $K \times K$ symmetric Gram determinant ($K = L + E$).
1. **Tangent Vectors:** By Jacobi's matrix identity $\sum_K G_{IK}\adj(G)_{KJ} = \delta_{IJ}B$, degree-1 tangent generators $\{\psi^{(1)},\dots,\psi^{(N)}\}$ satisfy the syzygy equation automatically.
2. **Mode A vs. Mode B Cut Regimes (Critical Distinction):**
   - *Mode A (Maximal-Cut-Only, $\nu_e = 1$):* Only requires $\phi_e|_{z_{\mathrm{cut}}=0} = 0$, reducing strictly inside the $n_{\mathrm{ISP}}$-variable ring $\mathbb{Q}[z_{\mathrm{ISP}}]$.
   - *Mode B (True Spanning-Cut, $\nu_e \ge 2$ or sub-sector gluing):* Requires $z_e \mid \phi_e(z)$ **individually** in $\mathbb{Q}[z_1,\dots,z_n]$ so cross-terms $z_{e'}/z_e$ do not leak raised-propagator shifts.
3. **Combinatorial Desnanot–Jacobi Mode B Syzygies (`baikov_blueprint_c.py`):** Let $(W_{\mathrm{cut}})_{e,j}(z) = \psi_e^{(j)}(z)|_{z_e=0}$. For any minimal column circuit $C = \{j_0,\dots,j_{k-1}\}$ of $W_{\mathrm{cut}}$ and independent row set $R$ ($|R|=k-1$), the signed Laplace minors $M_t(z) = (-1)^t \det((W_{\mathrm{cut}})_{R, C\setminus\{j_t\}})$ divided by $g_C = \gcd(M_0,\dots,M_{k-1})$ yield exact Mode B syzygies $\phi^{(C)} = \sum_t (M_t/g_C)\psi^{(j_t)}$ with **zero polynomial RREF ansatz**.
4. **General Rectangular Minor Syzygies (`fold_det.py`):** Generalizes to arbitrary $m \times n$ rank-$t$ minor ideals $I_t(M(x))$ via exact **Eagon–Northcott** Laplace-expansion syzygies in `flint.fmpq_mpoly`, plus MIMO control transfer-matrix PFD and 1D **Smith–McMillan form**.

---

### 1.5 Class IV: Tropical / Toric Lee–Pomeransky $\epsilon$-Expansion & Integer Lattices
**Problem 1 (Feynman $\epsilon$-Expansion, `toric_tropical.py`, `epsilon.py`, `minkowski.py`):** Evaluate $I(\nu;d) \propto \int_{\mathbb{R}_{>0}^E} \alpha^{\nu-\mathbf{1}} G(\alpha)^{-d/2} d\alpha$ with $G = \mathcal{U} + \mathcal{F}$ and $d = d_0 - 2\epsilon$.
- **Full-$\mathbb{R}^E$ Normal-Fan Triangulation & Torsion Index $g_\sigma$:** Triangulate $\Sigma(G)$ into simplicial cones $\sigma = \cone(\mathbf{w}_1,\dots,\mathbf{w}_E)$ with ray matrix $V_\sigma$ and lattice torsion index $g_\sigma = |\det V_\sigma|$. Under $\alpha_i = \prod_j y_j^{w_{j,i}}$, $G(\alpha(y))$ factors out a leading monomial leaving $\widetilde{G}_\sigma(0) \ne 0$, weighted by $g_\sigma$ (bypassing exponential unimodular subdivision).
- **1D Taylor-Jet Pole Subtraction & Minkowskian $+i0^+$ Deformation:** Analytic $\epsilon$-poles for $\omega_j(0) \le 0$ are subtracted by univariate Taylor jets. Above physical thresholds, $z_j(y) = y_j - i\lambda\, y_j(1-y_j)\,\partial_{y_j}\widetilde{G}_\sigma(y)$ fixes all $\partial[0,1]^E$ boundaries while forcing $\operatorname{Im}\widetilde{G}_\sigma < 0$ cleanly in complex jet arithmetic.

**Problem 2 (Toric / Binomial Ideals & Barvinok Lattice Counting, `fold_toric.py`):**
- **Pure-Integer Markov Bases:** Binomial ideals $I_A = \langle x^{u_+} - x^{u_-}\rangle$ reduce strictly in $\mathbb{Z}^n$: FLINT `fmpz_mat.nullspace()` + `.lll()` produces a short kernel basis, saturated via Pottier–DiBiase integer $S$-pair reduction (`general_markov_basis`) with zero polynomial arithmetic.
- **Dual-Cone Hilbert Series & Barvinok Decomposition:** For low torsion $g_\sigma$, Axiom I cosets $\Pi_\sigma$ give $H_\sigma(\mathbf{t}) = (\sum_{q \in \Pi_\sigma} \mathbf{t}^q) / \prod_j (1 - \mathbf{t}^{\mathbf{w}_j})$. For high $g_\sigma$ (e.g., $g = 1{,}009$), `barvinok_decompose_cone` uses FLINT LLL on the dual cone + Koeppe's perturbation vector to decompose into a polynomial number of signed half-open unimodular cones.

---

### 1.6 0D Polynomial Systems & Boolean Hardware DAGs
1. **0D Systems via BKK-Pruned Macaulay Action Matrices (`fold_solve.py`):** Pre-eliminates degree-1 equations, constructs sparse BKK Minkowski-hull pruned Macaulay matrices $\mathcal{M}_D$ in grlex-descending order, runs `flint.nmod_mat.rref()` over 61-bit primes, verifies border closure and commutativity $M_{x_i} M_{x_j} = M_{x_j} M_{x_i}$, lifts via CRT/Wang, solves all roots simultaneously via eigendecomposition, and counts exact real roots via the **Hermite quadratic form** $n_+ - n_-$.
2. **Hardware Circuits & Boolean Quotient Rings (`fold_bool.py`):**
   - **Boolean Nullstellensatz ($\mathbb{F}_2[x]/\langle x_i^2 - x_i\rangle$):** Monomials are bitmasks, multiplication is `m1 | m2`, addition is `XOR`. Bit-packed 64-bit word elimination (`f2_bitpacked_solve_cpp`) proves $1 \in \langle \text{gates}\rangle$.
   - **Reverse Topological DAG Cone Peeling ($\mathbb{Z}[x]/\langle x_i^2 - x_i\rangle$):** Initializes $P = \sum_k 2^k z_k - \sum_{i,j} 2^{i+j} a_i b_j$, then peels gates strictly in reverse topological order (outputs $\to$ inputs) over multiple 61-bit primes in OpenMP C++20 (`verify_arithmetic_circuit_dag_cpp`). Carry-save and adder nonlinear cross-terms cancel locally before they can propagate, yielding $O(\text{gates})$ complexity on structured Wallace/Ripple multipliers.

---

## 2. Repository & Implementation Architecture

### 2.1 `fold-mb` Execution Tiers & C++20 Kernels (`src/fold_core.cpp`, `fold_mb/_accel.py`)
`fold-mb` runs completely offline across a three-tier acceleration hierarchy (`_accel.BACKEND`):
1. **C++20 + OpenMP + `pybind11` (`fold_mb._core` from `src/fold_core.cpp`):**
   - `mulmod_61` / `invmod_61`: Single-instruction `__uint128_t` (GCC/Clang) and `_umul128`/`_udiv128` (MSVC) 61-bit modular arithmetic.
   - `pass1_heap_peel_2prime_wang` (`M <= 15`) & `pass1_heap_peel_wide_2prime_wang` (`M <= 64`, `WideArena` 64-byte flat keys): OpenMP 2-prime Pass 1 DAG peeling + two-pointer merge + parallel Wang rational reconstruction.
   - `peel_1d_linear_modp`: 1D linear $\mathcal{NBC}$ peeling + Horner/synthetic $(x - c_j)$-adic polynomial division for Class II Galois-$\mathcal{NBC}$.
   - `wiedemann_krylov_sequence`, `berlekamp_massey_modp`, `csr_matvec_modp`, `sparse_markowitz_peel_modp`: Krylov & Markowitz sparse $\mathbb{F}_p$ linear solvers for IBP reduction.
   - `f2_bitpacked_solve`: 64-bit word Gaussian elimination over $\mathbb{F}_2$.
   - `verify_arithmetic_circuit_dag`: `MonomArena` open-addressing monomial hash + OpenMP multi-prime DAG gate-cone peeling.
2. **LLVM Numba JIT (`fold_mb/_accel.py`):** Automatic fallback for CSR matvec, Berlekamp–Massey, Pass 1 heap peeling, and tropical cone quadrature.
3. **C-Level `python-flint` (`FLINT 3.1`) + Pure Python:** Used for `fmpz_mat` nullspaces/LLL, `fmpq_mat` inverses, `nmod_mat` RREF, `fmpq_mpoly` / `nmod_mpoly` polynomial composition/GCD (`_pass2_flint`, `_canonicalize_nbc_flint`).

### 2.2 Complete Module Map of `fold-mb/fold_mb/`
- **Class I Linear PFD:** `arrangement.py` (`HyperplaneArrangement`), `nbc_pfd.py` (`fold_mb_nbc_reduce`, `_pass2_flint`, `_canonicalize_nbc_flint`, `flat_jet_simple_coefficients`, `symbolic_support_pass1`), `finite_field.py` (`PRIMES_61`, `pass2_modp`, CRT/Wang, `SparseModPMatrix`, Wiedemann/Lanczos/Markowitz).
- **Class II Nonlinear PFD:** `linearizing_lift.py` (`quadratic_splitprime_galois_pfd`, `momentum_twistor_lift_pfd`, `conic_stereographic_lift_pfd`, `kallen_landau_lift_pfd`), `algebraic_matroid.py` (`AlgebraicMatroid`, `algebraic_matroid_nbc_pfd`, `compute_bkk_mixed_volume`), `nonlinear.py` (`stratified_nonlinear_pfd`, `nullstellensatz_peel_modp`, `adjugate_sylvester_peel`, `solve_baikov_spanning_cut_laporta`, `solve_baikov_multicut_gluing`).
- **Class III Baikov & Minors:** `baikov_blueprint_c.py` (`baikov_blueprint_c_syzygies`, `desnanot_jacobi_cut_syzygies`, `solve_baikov_maximal_cut_isp_laporta`), `fold_det.py` (`eagon_northcott_syzygies`, `mimo_transfer_pfd`, `smith_mcmillan_form_1d`).
- **Class IV Tropical, Toric & Lattice:** `toric_tropical.py` (`newton_polytope_normal_fan`, `triangulate_normal_fan_exact`, `tropical_lp_epsilon_eval`, `dual_cone_hilbert_series`), `epsilon.py` (`fold_mb_epsilon_resolve`, `torsion_projector_eval`), `minkowski.py` (`apply_feynman_i0_prescription`, `optimize_mb_contour`, `integrate_mb_numerical`), `fold_toric.py` (`toric_lattice_basis`, `toric_circuits`, `barvinok_decompose_cone`, `barvinok_hilbert_series`, `general_markov_basis`, `markov_basis_contingency`).
- **0D Solving & EDA Hardware:** `fold_solve.py` (`fold_solve_0d`, `build_macaulay_action_matrices`, `bkk_root_bound`, `count_real_roots_hermite`), `fold_bool.py` (`verify_arithmetic_circuit_dag`, `bool_nullstellensatz_prove`, `bitpacked_f2_solve`, `build_multiplier_netlist`, `parse_aiger`).
- **Amplitude Pipeline & Tooling:** `feynman_to_mb.py`, `barnes_pruner.py`, `mb_shift_algebra.py`, `laporta.py`, `diff_eq.py`, `sector_symmetry.py` (Pak canonicalization + scaleless rank pruning), `sparse_reconstruct.py` (Ben-Or/Tiwari + Cuyt–Lee + `reduce_topology_end_to_end`), `exporters.py`, `cli.py` (`fold-mb info|bench|pfd|verify-mult`), `scripts/fold_mb.m` (`FoldNBC` Mathematica package).

### 2.3 The Sibling Ecosystem (`C:\Users\yoges\dmoen-core\`)
Think of `fold-mb` (`fold-core`) as the **algebraic reactor**, powering three standalone vertical packages:
1. **`fold-zk/` (Zero-Knowledge Circuit Soundness & Equivalence):**
   - Replaces Z3 SMT bit-blasting on 254-bit prime fields (BN254 / BLS12-381) with on-variety witness solving + Tonelli–Shanks branch splitting + `flint.fmpz_mod_mat` Jacobian nullspaces (`underconstrained.py`) to construct concrete counterexample witness pairs $(w_1 \ne w_2)$, plus topological DAG cone peeling & exact `fmpz_mod_mpoly` equivalence (`peeler.py`), binary `.r1cs` parsing (`r1cs_parser.py`), and Lean 4 cert emission.
2. **`fold-codegen/` (`FOLD-Silicon` Certified C++20/CUDA Compiler):**
   - Bridges `fold-mb` PFD (`fold_bridge.py`) and memoized $\binom{n}{k}^2$ minor-DAG symbolic matrix inversion (using **1 division total**: `inv_det = 1.0 / det`) with greedy CSE (`cse.py`), Horner/FMA chaining (`horner.py`), branch-free zero-allocation `.hpp`/`.cuh` emission (`emitter_cpp.py`, `emitter_cuda.py`), and Lean 4 `Rat` equivalence certificates (`cert_lean.py`).
3. **`fold-lean/` (Zero-Trust Lean 4 Co-Processor):**
   - Untrusted Python oracle (`fold_oracle.py`) + verified Lean 4 kernel checker (`Core.lean`, `Proofs.lean`, `BitVecProofs.lean`, `DetPolyProofs.lean`, `Tactic.lean`). Provides `by fold_pfd`, `by fold_bv_mul` (macro-compressed Half/Full-Adder certificates), and `by fold_det` (base-16 packed `DPoly` kernel) using **strictly the 3 standard Lean axioms** (`[propext, Classical.choice, Quot.sound]`).

---

## 3. Institutional Memory: Bugs Found, Fixed & Known Open Pitfalls

### 3.1 Recently Fixed Audit Bottlenecks & Correctness Bugs (Commits `51a1263`, `4b5de75`)
1. **Entry `(14, 75)` `15d/5v` Missing-Circuits Bug (`fold_mb/arrangement.py`):**
   - *Symptom:* `entry_14_075_full_15d_5v` produced `27,080` terms instead of `LinApart3`'s `32,795` terms.
   - *Root Cause:* `_compute_circuits_on` had an exhaustive threshold `tot_combs <= 3000`. On the 15-hyperplane arrangement, $\sum_{s=2}^{6}\binom{15}{s} = 9{,}933 > 3{,}000$, routing it into the cyclic-shift RREF heuristic, which discovered only 34 of 46 minimal circuits—missing 12 size-4 and size-5 circuits. Queries against `find_circuit_mask` falsely marked terms supported on those 12 circuits as terminal.
   - *Fix:* Raised exhaustive cutoff to `tot_combs <= 150000` (with bitwise `seen_once != seen_twice` prefilter). All 46 circuits resolve deterministically in `0.021 s`, restoring the exact **`32,795` terms** in **`0.2492 s`** on GCP Xeon.
2. **Pass 2 High-Degree Polynomial-Numerator Slowdown (`fold_mb/nbc_pfd.py`, `fold_mb/finite_field.py`):**
   - *Symptom:* Non-unit numerators ($\deg P \ge 4$) spent minutes inside `_canonicalize_nbc_output` doing SymPy AST `sp.Add.make_args` round-trips.
   - *Fix:* Added `_canonicalize_nbc_flint` (keeping all $k < r$ lower-rank coordinate completions strictly inside `flint.fmpq_mpoly`) and `pass2_modp(..., return_flint=True)` using `nmod_mpoly` / CRT. Cut Entry `(03, 89)` deg-6 Pass 2 from minutes to **`0.1996 s`** (vs `Singular pfd.lib` `2.344 s`).
3. **Blueprint C Minimal-Generator Filtering & BKK Hull (`baikov_blueprint_c.py`, `fold_solve.py`):**
   - Upgraded `_filter_minimal_generators_fp` to incremental echelon reduction in `flint.nmod_mat` and `_bkk_minkowski_hull` to extremal `ConvexHull` vertices.

### 3.2 Known Open Issues / Pitfalls for Next Agents
1. **Raw Synthesized Booth-4 + Prefix-Adder AIGs (`u_4bp_wt_lf_128.aig`):**
   - On GCP, running `verify_arithmetic_circuit_dag` on the external 155,718-gate Booth-encoded Wallace + Ladner–Fischer prefix-adder AIG exhausted ~28.6 GB RAM and died (note: AMulet 2.2 also stalled $>5\text{ mins}$ on slice 251 of this exact circuit!).
   - *Why `fold_bool` blew up:* (a) `parse_aiger` creates explicit `NOT` gates for every inverted literal instead of folding inverter phases into child gates; (b) `MonomArena` peels all 256 output bits simultaneously rather than **output-slice-by-slice** with **XOR / Half-Adder / Full-Adder macro extraction**; (c) no Carry-Lookahead / Booth-4 pattern substitution.
2. **Local Git Push & Windows CI:**
   - `git push origin main` timed out in non-interactive shells because Windows Git Credential Manager waits for an interactive browser OAuth prompt; push from an interactive terminal.
   - Check `.github/workflows/wheels.yml` on tag `v1.6.2` (earlier `v1.6.0`/`v1.6.1` had `macos-14` cancelled and Windows OpenMP issues).

---

## 4. Verified GCP Xeon SOTA Benchmarks & Theoretical Limits Audit

All `fold-mb` benchmarks measured on GCP `c2-standard-8` (Intel Xeon 3.10 GHz, 8 vCPUs, 32 GB RAM, Ubuntu 22.04).

### 4.1 Headline SOTA Comparisons
- **Physics Class I (`results_fair_audit.json`, `results_final_sota.json`, `results_polynomial_sota.json`):**
  - Full Entry `(14, 75)` `15d/5v` (`32,795` terms): `fold-mb` = **`0.2492 s`** (`0.1331 s` P1 + `0.0946 s` P2) vs `Singular slimgb+reduce` = `1.134 s` (**`4.5×`**), `Singular pfd.lib` = `>60 s` (T/O), `LinApart3` (`FORM 5.0`) = `95.26 s` (**`382×`**).
  - Entry `(03, 89)` unit num (`424` terms): `fold-mb` = **`0.0065 s`–`0.0126 s`** vs `Singular pfd.lib` = `8.82 s`, `LinApart3` = `1.67–1.85 s`.
  - Entry `(03, 89)` deg-6 numerator (`96` terms): `fold-mb` (`flint`) = **`0.2107 s`** (`0.1996 s` P2) vs `Singular pfd.lib` = `2.344 s` (**`11.1×`**).
- **Physics Class III & IV (`results_final_sota.json`):**
  - 2-Loop Double Box Mode A (`n=9, 7 cuts`): `fold-mb` = **`0.1078 s`** (4 syzygies, 2 masters) vs `Singular syz(9v)` = `>30 s` (T/O).
  - 2-Loop 5-pt Pentabox Mode A (`n=11, 8 cuts`): `fold-mb` = **`0.241 s`** (7 syzygies, 3 masters).
  - 1-Loop Euclidean Bubble: `fold-mb` = **`0.0030 s` warm / `0.0079 s` cold** vs `pySecDec 1.6.6` = `33.73 s` cold.
  - 1-Loop Minkowski ($+i0^+$): `fold-mb` = **`0.036 s`** (Cutkosky imaginary error $3.3 \times 10^{-7}$).
- **EDA Formal Hardware Verification (`results_amulet_vs_fold.json` — `fold_bool` vs `AMulet 2.2 / 2.3` + `CaDiCaL 3.0.1`):**
  - 32-bit Wallace (`5,888` gates): **`0.0103 s`** vs AMulet `0.0510 s` (**`5.0×`**).
  - 64-bit Wallace (`24,064` gates): **`0.0512 s`** vs AMulet `0.2675 s` (**`5.2×`**).
  - 128-bit Wallace (`97,280` gates): **`0.2158 s`** vs AMulet `1.5192 s` (**`7.0×`**; `Z3` infeasible).
  - 128-bit Ripple (`97,280` gates): **`0.2157 s`** vs AMulet `1.5017 s` (**`7.0×`**).
- **Toric / 0D / Minors (`results_phase2_sota.json`):**
  - $3 \times 3$ Contingency Markov (`9` moves): **`0.0022 s`** vs `4ti2-markov 1.6` = `0.038 s` (**`17.3×`**).
  - Twisted Cubic Markov: **`0.0005 s`** vs `4ti2-markov 1.6` = `0.0129 s` (**`25.8×`**).
  - Hilbert Cone ($g=3$): **`0.0020 s`** vs `Normaliz 3.8.9` = `0.0657 s` (**`32.9×`**); Barvinok ($g=1{,}009$): `0.0208 s` vs Normaliz `0.0077 s`.
  - Planar 2-Link Robot IK (`4` real roots): **`0.0045 s`** vs `msolve 0.11.0` = `0.0087 s` (**`1.9×`**).
- **Sibling Verticals (GCP / Lean 4.37.0):**
  - `fold-zk`: `IsZero` bug CE `0.8 ms` vs Z3 `135 ms` (**`169×`**); `Num2Bits(256)` sound `129 ms`, `Poseidon-65` `772 ms` vs Z3 `>3,000 ms` T/O.
  - `fold-codegen`: $6 \times 6$ matrix inverse runtime `149.14 ns/eval` vs SymPy CSE `897.59 ns/eval` (**`6.02×`** runtime, **`790×`** compile).
  - `fold-lean`: `demo_4v_6h` `1.30 s` (`154 ms` kernel) vs Lean `by grind` `>30 s` T/O; 16-bit Wallace `8.36 s` kernel vs `bv_decide` infeasible.

### 4.2 Distance to Theoretical Limits & Crossover Boundaries
- **Crossover Boundaries (where SOTA still wins):**
  - Small/unit-power generic linear ideals: `Singular slimgb` in raw C++ finishes in `<1–10 ms` (Table 2B $r=4\to 12$).
  - Dense general 0D systems (`Katsura-4`): `msolve` C F4 (`0.0102 s`) beats `fold_solve` (`0.1938 s`).
  - High-index Barvinok ($g = 1{,}009$): C++ `Normaliz` (`0.0077 s`) beats Python `barvinok_hilbert_series` (`0.0208 s`).
- **How Close to Theoretical Limits (I/O + Minimal Basis Lower Bounds):**
  - **Class I PFD:** ~90% of limit (Pass 1 is $O(\text{terms})$; moving circuit discovery & Pass 1 queuing purely into C++ pushes $0.25\text{s} \to <0.05\text{s}$).
  - **Class III Baikov:** ~85% of limit (needs modular CRT gluing for 3-loop non-planar topologies $n > 11$).
  - **EDA Multipliers (`fold_bool`):** ~80% of limit ($O(\text{gates})$ on Wallace/Ripple; closing the last 20% requires output-slice-by-slice peeling + XOR/adder collapsing + PAC proof output for arbitrary Booth/prefix-adder AIGs).
  - **Silicon Codegen (`fold-codegen`):** ~95% of limit (1 division + FMA chaining; next step AVX-512/Tensor Core).
  - **ZK (`fold-zk`) & Lean (`fold-lean`):** ~75–80% of limit (needs high-degree multi-branch witness solving in `fold-zk` and direct `_core.so` FFI without Python startup in `fold-lean`).

---

## 5. Strategic Roadmap, Grants & Agent Operational Guide

### 5.1 Immediate Housekeeping & Verification
1. **Push Local Commits:** `51a1263` and `4b5de75` are committed on `main` (run `git push origin main` from an interactive shell).
2. **Verify CI (`wheels.yml`):** Check GitHub Actions on tag `v1.6.2` for `ubuntu-latest` and `windows-latest` wheel builds + PyPI publish.
3. **Sync Documentation:** Update `README.md` and `paper/fold_unified_reduction.tex` with `results_fair_audit.json` (15d/5v `0.2492 s`, `32,795` terms), `results_polynomial_sota.json` (deg-6 `0.2107 s` vs `Singular pfd.lib` `2.344 s`), and `results_amulet_vs_fold.json` (128-bit Wallace `0.2158 s` vs `AMulet 2.2` `1.5192 s`).

### 5.2 Pure-CS Flagship Tracks (Closing the Final Gap)
1. **Track 1 — Hardware Arithmetic EDA Verification (`fold_bool` / `fold-verify`) [Highest Impact]:**
   - *Milestone 1A (PAC Proof Certificate Emission):* Emit standard **PAC (Practical Algebraic Calculus)** or Nullstellensatz polynomial rewrite proofs (`.proof`) alongside `proven=True` so independent checkers (`pacheck`) certify the result.
   - *Milestone 1B (Prefix-Adder & Booth-4 AIG Slicing):* Collapse inverter phases in `parse_aiger`, detect XOR/Half-Adder/Full-Adder cones, and peel output-bit slices sequentially (`z_0, z_1, ...`) with monomial bounds so `fold_bool` handles synthesized Booth-4 + Ladner–Fischer AIGs (`u_4bp_wt_lf_128.aig`) where `AMulet 2.2` stalls $>5\text{ mins}$.
2. **Track 2 — Native C++20 Toric & Barvinok Engine (`fold_toric`):**
   - Port `barvinok_decompose_cone` and `general_markov_basis` (Pottier $S$-pair loop) into `src/fold_core.cpp`, dropping high-index ($g=1{,}009$) Barvinok cones from `0.0208 s` to `<0.002 s` (beating `Normaliz` across all cases).
3. **Track 3 — Direct C++20 Bridge for `fold-lean` & `fold-zk`:**
   - Replace Python oracle startup overhead in `fold-lean` with direct FFI / compiled binary invocation, and add high-degree ($d \ge 3$) multi-branch witness splitting to `fold-zk`.

### 5.3 Grants & Non-Dilutive Funding Pathways
- **Web3 / Cryptography Foundations (Fastest Checks):** Ethereum Foundation Ecosystem Support Program ($30k–$250k+ for `fold-zk` / `fold-lean`), Zcash / Financial Privacy Foundation / Shielded Labs (precedent up to $1M for Lean/zk-SNARK verification), ZKsync / Aztec / Starknet tooling grants.
- **Open-Source & Formal Reasoning:** NSF PESOSE (Phase I up to $300k/1yr; Phase II up to $1.5M/2yr for open-source ecosystem translation), Lean FRO / Simons Foundation (Lean 4 tactic grants).
- **Semiconductor & EDA:** DARPA ERI (POSH/IDEAS open-source EDA) and CHIPS Act R&D / Natcast ($500k+ for next-gen automated formal hardware verification).

### 5.4 Operational Rules for AI Agents Working on `fold-mb`
1. **Build & Test Locally:**
   - Build C++20 extension in place: `python setup.py build_ext --inplace` (Windows uses MSVC `/O2 /std:c++20 /openmp`, Linux uses `-O3 -fopenmp`). Set `FOLD_NO_CPP=1` only if testing pure-Python/Numba fallbacks.
   - Run targeted tests: `pytest tests/test_fold_mb.py -k "<pattern>"` (full 62-test suite takes >30s on Windows CPU, so use targeted `-k` runs during iteration and run full `pytest` with an adequate timeout before final sign-off).
   - Quick CLI smoke test: `fold-mb info` and `fold-mb bench`.
2. **Design & Correctness Invariants:**
   - **Never sacrifice exactness:** Every algebraic optimization must pass exact zero-residual checks (`sp.cancel(orig - recon) == 0`) or multi-prime CRT + verification prime stability (`p_{k+1}`).
   - **Keep Pass 1/Pass 2 decoupled:** `arrangement.py` circuits must remain complete for active subsets (beware heuristic cutoffs like the old `tot_combs <= 3000` bug); Pass 2 polynomial numerators should stay inside `flint.fmpq_mpoly` / `nmod_mpoly` until final SymPy export.
   - **No spurious denominators:** Class II $\mathcal{M}_{\mathrm{alg}}$ and Class III Mode B ($z_e \mid \phi_e$ individually) must never introduce external spurious factors.
3. **GCP VM Cost Discipline (`fold-sota-runner`):**
   - `fold-sota-runner` (`us-central1-a`, `c2-standard-8`) must **always** be verified `TERMINATED` at the end of any cloud benchmarking session (`gcloud compute instances stop fold-sota-runner --zone us-central1-a` followed by `describe` confirming `TERMINATED`).


