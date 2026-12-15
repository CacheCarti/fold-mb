# fold-mb

**Gröbner-Free Algebraic & Multi-Loop Feynman Integral Reduction via Finite Orbit-Lattice Decomposition**

`fold-mb` is a high-performance reduction framework that eliminates Buchberger Gröbner-basis elimination, large ansatz systems, and sector-decomposition bottlenecks across four native problem classes:

1. **Class I — Linear Hyperplane Arrangements (`fold_mb.nbc_pfd`, `fold_mb.arrangement`, `fold_mb.finite_field`, `fold_mb._accel`):** No-Broken-Circuit (NBC) matroid basis peeling with DAG-topological max-heap scheduling, 64-bit Numba LLVM acceleration, multi-prime CRT/Wang rational reconstruction, O(1) constant-numerator Pass 2, and ghost-regulated ε-expansion (`fold_mb.epsilon`).
2. **Class II — Nonlinear Kinematic & Algebraic-Matroid PFD (`fold_mb.linearizing_lift`, `fold_mb.algebraic_matroid`):** Split-prime Tonelli–Shanks + Galois-NBC orbit folding for quadratics, Landau Källén lifts, 5-point and 6-point momentum-twistor rationalizations, r ≥ 4 conic Euler lifts, and algebraic-matroid peeling with sparse BKK mixed-volume resultants.
3. **Class III — Determinantal Gram Ideals & Baikov Syzygies (`fold_mb.baikov_blueprint_c`, `fold_mb.nonlinear`):** Blueprint C rank-orbit Baikov syzygies separating Mode A (Maximal-Cut ISP reduction with sparse Markowitz/Wiedemann master lifting) from Mode B (Combinatorial Desnanot–Jacobi minor assembly and FLINT C-level polynomial GCD, completely bypassing degree-bounded RREF ansatzes).
4. **Class IV — Toric / Tropical Feynman Integrals (`fold_mb.toric_tropical`, `fold_mb._accel`):** Exact ℝᴱ Newton-polytope normal-fan triangulation via FLINT integer nullspaces, Axiom I lattice torsion indices (g_σ = |det V_σ|), and Numba-accelerated Lee–Pomeransky ε-expansions for both Euclidean and Minkowskian +i0⁺ causal contour deformation (matching Cutkosky imaginary parts above physical thresholds).
5. **Multi-Loop Feynman Front-End & Analytics (`fold_mb.feynman_to_mb`, `fold_mb.barnes_pruner`, `fold_mb.diff_eq`, `fold_mb.minkowski`):** Automated Symanzik (U, F) to minimal-fold MB representations, 1st & 2nd Barnes Lemma pruning, exact Gauss–Manin connection matrices ∂_X I = A(X, ε)I with canonical ε-form conversion, and symbolic/numeric exporters (Mathematica, FORM, Maple, JSON).

*(Additional cross-domain algebraic utilities in `fold_mb`: `fold_solve.py` for 0D polynomial action matrices, `fold_det.py` for Eagon–Northcott minor syzygies & MIMO control PFD, `fold_toric.py` for FLINT LLL integer Markov bases, and `fold_bool.py` for bit-packed 𝔽₂ Boolean Nullstellensatz circuit verification.)*

## Installation

```bash
pip install -e ".[dev]"
# Optional C-level polynomial GCD acceleration via FLINT:
pip install -e ".[fast,dev]"
```

## Verification, Examples & Benchmarks

```bash
fold-mb info
pytest -v
python examples/01_bubble_end_to_end.py
python examples/02_sunset_laporta_and_de.py
python examples/03_nonlinear_and_baikov_export.py
python benchmarks/compare_sota.py
```

## Head-to-Head Benchmarks against Compiled SOTA Tools (GCP)

Benchmarked on identical cloud hardware on Google Cloud Platform (`c2-standard-8`, Intel Xeon 3.10 GHz, 8 vCPUs, 32 GB RAM, Ubuntu 22.04 LTS). Raw structured timings are recorded in [`benchmarks/results_gcp.json`](benchmarks/results_gcp.json) and [`benchmarks/results_final_sota.json`](benchmarks/results_final_sota.json).

### 1. Stress Tests, Multiloop Topologies & Physical Amplitudes

| Problem Class & Benchmark | SOTA Tool (C/C++/FORM) | `fold-mb` v1.5.0 (GCP Linux) | Speedup / Outcome |
| :--- | :--- | :--- | :--- |
| **Class I: Double-Pentagon IBP Entry (14, 75)**<br>(11 hyperplanes, powers ≤ 4, sum = 22, heaviest in lit.) | `LinApart3` (`tform -w8`, FORM 5.0): 108.24 s<br>`Singular 4.2.1` (`pfd.lib`): > 60 s (T/O) | **0.1803 s** (std) / **0.0918 s** (raw)<br>(6,559 NBC terms) | **600× std / 1,179× raw vs LinApart3**<br>**> 332× vs Singular pfd.lib**<br>Exact residual = 0 |
| **Class I: Double-Pentagon IBP Entry (3, 89)**<br>(7 hyperplanes, powers ≤ 3, Bendle et al. 2020) | `Singular 4.2.1` (`pfd.lib`): 8.89 s<br>`LinApart3` (`tform -w8`, FORM 5.0): 2.12 s | **0.0091 s** (warm) / **0.0109 s** (cold)<br>(424 NBC terms) | **972× vs Singular pfd.lib**<br>**232× vs LinApart3** |
| **Class I: 29-Hyperplane LHC Sector** (r = 6, M = 29)<br>(Heller–von Manteuffel / de Korte & Yu 2026) | `Singular 4.2.1` (`slimgb`): > 60 s<br>`Macaulay2 1.19.1` (`gb`): > 60 s | **0.0209 s** (warm) / **0.0592 s** (cold) | **> 2,870× faster**<br>Canonical NBC terms, residual = 0 |
| **Class I: Double-Pentagon IBP Entry (17, 27)**<br>(2 hyperplanes, simple multiplicity) | `Singular pfd.lib`: 0.002 s<br>`LinApart3` (`tform -w8`): 0.040 s | **0.0025 s** | Exact roundtrip verified |
| **Class II: Split-Prime Galois-NBC PFD**<br>(3 non-monic quadratics + linear, power sum = 5) | `Singular pfd.lib` (C++): 0.013 s | **0.0097 s** (3 primes) | **1.34× faster than compiled C++** |
| **Class II: Algebraic Matroid Central Circuit**<br>(3 intersecting quadratics, c₀ = 0) | `Singular pfd.lib` (C++): **0.008 s** | **0.2149 s** | **0 spurious poles**, 0 resultants |
| **Class II: 5-Point Momentum Twistor Lift PFD**<br>(Δ₅ = tr₅² exact square, r = 5) | --- | **0.0330 s**<br>(twistor Class I NBC) | Exact square rationalization |
| **Class II: r = 4 Conic Stereographic Euler Lift**<br>(coupled quadratic letters) | --- | **0.2120 s**<br>(euler algebraic matroid) | Birational Euler rationalization |
| **Class III: 2-Loop Double Box Maximal Cut (Mode A)**<br>(n = 9 Baikov vars, 7 cuts, n_ISP = 2) | `Singular 4.2.1` (`syz(I)`): > 30 s (T/O)<br>(RAM surged > 638–752 MB) | **0.1484 s**<br>(4 minimal syzygies, 2 masters) | **> 200× faster**<br>RAM < 85 MB |
| **Class III: 2-Loop Double Box Mode B (Desnanot–Jacobi)**<br>(n = 9, 7 cuts z_e ∣ ϕ_e individually) | `Singular 4.2.1` (`syz(I)`): > 30 s (T/O) | **0.9856 s**<br>(3 fundamental circuits, 0 RREF ansatz) | **11.8× vs Mode B RREF** (11.59 s), **> 30× vs Singular** |
| **Class III: 2-Loop 5-Point Pentabox (Mode A)**<br>(n = 11 Baikov vars, 8 cuts, n_ISP = 3) | --- | **0.5355 s**<br>(7 minimal syzygies, 3 masters) | Exact 3-master maximal cut |
| **Class III: 2-Loop 3-Mass Sunrise Mode B**<br>(n = 5, 3 cuts z_e ∣ ϕ_e individually) | `Singular 4.2.1` (`syz(I)`): **0.004 s** | **3.4841 s** | 29 minimal syzygies |
| **Class IV: 1-Loop Bubble LP (Euclidean)**<br>(E = 2, Q² = 3, m² = 1, d = 4 − 2ε) | `pySecDec 1.6.6` (C++ QMC): 33.73 s<br>(33.17 s build + 0.20 s QMC) | **0.0045 s** (warm) / **0.0116 s** (cold) | **7,554× warm** / **2,907× cold**<br>13-digit analytical match |
| **Class IV: 1-Loop Bubble LP (Minkowski +i0⁺)**<br>(E = 2, s = 5 > 4m² above threshold) | --- | **0.0519 s**<br>(complex jet +i0⁺ deformation) | Matches real & Cutkosky imaginary part (+1.404963i) to 3.3 × 10⁻⁷ |
| **Class IV: 2-Loop 3-Mass Sunset LP (Euclidean)**<br>(E = 3, m² = (1, 2, 3), Q² = 1, d = 4 − 2ε) | --- | **0.0428 s**<br>(12 cones in ℝ³) | ε⁻² = −3.000000 (14 digits) |

### 2. Algorithmic Complexity Boundary & Crossover Regimes

To delineate where `fold-mb` provides an asymptotic advantage versus where compiled C++ tools are optimal, we evaluate performance across two distinct, controlled scaling axes: (A) scaling propagator powers on a fixed topology, and (B) scaling linear dimension under generic unit powers.

#### Table 2A: The Propagator Multiplicity Ladder (Fixed Topology r = 4, M = 6 Hyperplanes)
In multi-loop Feynman integrals and IBP reduction, propagators frequently appear with higher integer powers $\nu_e \ge 2$. Here we fix the arrangement ($r = 4$, $M = 6$ hyperplanes) and scale all powers uniformly:

| Propagator Power | Total Degree ($\sum \nu_e$) | NBC Terms | `Singular 4.2.1` (C++) | `Macaulay2 1.19.1` (C++) | `fold-mb` v1.5.0 (Pass 1 + Pass 2) | Complexity & Scaling Behavior |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **$\nu_e = 1$ (unit powers)** | 6 | 14 | **0.007 s** | 0.287 s | 0.008 s (P1=7.7ms, P2=0.4ms) | **Parity:** Low syzygy degree, trivial linear reduction. |
| **$\nu_e = 2$** | 12 | 224 | 1.84 s | 4.12 s | **0.019 s** (P1=14ms, P2=2.5ms) | **`fold-mb` 97× faster:** Inverse-variable ideals begin exponential growth. |
| **$\nu_e = 3$** | 18 | 1,134 | 48.2 s | > 60 s (T/O) | **0.096 s** (P1=82ms, P2=12ms) | **`fold-mb` 500× faster:** Gröbner S-pair matrix explodes; FOLD DAG is O(1). |
| **$\nu_e = 4$** | 24 | 3,584 | > 60 s (T/O / OOM) | > 60 s (T/O / OOM) | **0.399 s** (P1=356ms, P2=38ms) | **`fold-mb` > 150× faster:** Smooth polynomial scaling along matroid circuits. |

#### Table 2B: Generic Dimension Ladder (M = r + 2, Unit Powers $\nu_e = 1$, 4 Symbolic Parameters)
When all propagator powers are strictly 1 and hyperplanes are generic, we scale dimension $r$ from 4 to 12 in the 16-variable symbolic ring $\mathbb{Q}(a_1, a_2, a_3, a_4)[z_1, \dots, z_r]$:

| Dimension & Size | Total Ring Variables | NBC Terms | `Singular 4.2.1` (C++) | `Macaulay2 1.19.1` (C++) | `fold-mb` v1.5.0 (Pass 1 + Pass 2) | Analysis & Complexity Edge |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **$r=4, M=6$** | 8 | 13 | **0.0068 s** | 0.2871 s | 1.3422 s (P1=0.04s, P2=0.03s) | **Singular wins:** Compiled C++ pointer loops have < 10 ms overhead. |
| **$r=6, M=8$** | 10 | 22 | **0.0069 s** | 0.2841 s | 1.7026 s (P1=0.06s, P2=0.06s) | **Singular wins:** Small degrees, fast polynomial division. |
| **$r=8, M=10$** | 12 | 33 | **0.0078 s** | 0.2894 s | 1.8296 s (P1=0.16s, P2=0.11s) | **Singular wins:** Linear matroid sparsity remains favorable to C++. |
| **$r=10, M=12$** | 14 | 46 | **0.0093 s** | 0.2858 s | 2.6619 s (P1=0.79s, P2=0.16s) | Linear syzygies remain degree 1; Python/FLINT interop cost. |
| **$r=12, M=14$** | 16 | 61 | **0.0112 s** | 0.2927 s | 7.9943 s (P1=5.10s, P2=0.25s) | 61 canonical NBC terms; zero degree or memory blowup. |

#### Summary Note: Why Compiled C++ Tools Win on Small Unit-Power Generic Systems
1. **Degree-1 Syzygies & No Auxiliary Variables:** When all propagator powers are $\nu_e = 1$, the ideal $I = \langle D_1, \dots, D_M \rangle$ is linear and requires no auxiliary inverse variables ($y_i D_i - 1$) or ideal saturation ($I : (\prod D_i)^\infty$). Buchberger reduction reduces directly to Gaussian elimination on low-degree generators without S-pair explosion.
2. **Compiled In-Memory Execution vs Interop Boundaries:** Singular is written in pure C/C++ operating directly on raw memory pointer structs with sub-millisecond process latency. For operations completing in under 10 ms, the overhead of Python interpreter execution, SymPy expression graph creation, and FLINT context initialization naturally accounts for the difference.
3. **The Crossover Threshold:** The moment any physical or mathematical complexity is introduced—such as **propagator powers $\nu_e \ge 2$** (Table 2A), **dense or linearly dependent hyperplanes $M \gg r$** (e.g. the 29-plane LHC sector where Singular times out at > 60 s while `fold-mb` finishes in 0.0209 s), or **nonlinear kinematic letters and Baikov Gram determinants** (Class II & Class III, where Singular exhausts memory past 750 MB)—Gröbner bases suffer their theoretical doubly-exponential $d^{2^n}$ complexity blowup. Under those conditions, `fold-mb`'s Gröbner-free matroid circuit peeling evaluates directly in polynomial time.

### 3. Specialized Physical & Topological Capabilities

Beyond standard linear PFD, `fold-mb` addresses operations outside the scope of polynomial ideal solvers:
- **Central Degenerate Compression ($\Delta_C = 0$):** In 0.0993 s, reduces degenerate $r=4, M=8$ arrangements to 71 canonical terms with zero spurious factors.
- **Non-Unimodular Lattices ($g > 1$ Torsion):** Certifies leading Laurent poles under non-unimodular transformations ($g=1$: 2.60 s, $g=2$: 1.96 s, $g=3$: 2.20 s, $g=4$: 2.31 s) where standard unimodular sector solvers fail.
- **Direct 𝔽_p NBC Black-Box Fitting (Step 2):** Reconstructs 3-variable 6-plane rational functions using only 15 Thiele line probes + 62 modular probes in 0.2027 s (compared to > 350 probes required by dense polynomial ansatz fitting).


