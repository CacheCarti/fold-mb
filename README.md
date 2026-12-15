# fold-mb

**Gröbner-Free Multi-Loop Mellin-Barnes Integral Reduction and Ghost-Regulated $\epsilon$-Expansion via Finite Orbit-Lattice Decomposition**

`fold-mb` implements the FOLD-MB reduction framework for multi-loop Feynman integrals in Mellin-Barnes (MB) representations:
1. **No-Broken-Circuit ($\mathrm{NBC}$) Partial-Fraction Decomposition (`fold_mb.nbc_pfd`, `fold_mb.finite_field`):** Peels overlapping contiguous $\Gamma$-shift denominators onto an independent $\mathrm{NBC}$ matroid basis without introducing reciprocal ideal variables or running Buchberger's Gröbner-basis algorithm, with C-level FLINT rational & 61-bit finite-field CRT/Wang reconstruction.
2. **Automated Feynman-to-MB Front-End & Barnes Pruning (`fold_mb.feynman_to_mb`, `fold_mb.barnes_pruner`):** Constructs Symanzik polynomials $(\mathcal{U}, \mathcal{F})$ from graphs or propagators, performs minimal-fold loop-by-loop sequential MB splitting, and iteratively collapses redundant variables via 1st & 2nd Barnes Lemmas.
3. **Topology-Agnostic Mellin-Barnes Shift Algebra & Master Solver (`fold_mb.mb_shift_algebra`, `fold_mb.laporta`):** Generates exact Lemma 2.1 contour/parameter shift identities reduced onto the $\mathrm{NBC}$ basis via `fold_mb_nbc_reduce` (`generate_mb_shift_equations`, `reduce_mb_family`) and solves sparse rational systems over $\mathbb{Q}(d, m_1^2, \dots, s_{ij})$ using fraction-free `DomainMatrix` elimination.
4. **Ghost-Regulated $\epsilon \to 0$ Pinch Resolution (`fold_mb.epsilon`):** Resolves colliding $\Gamma$-poles in arbitrary dimension $r$ via recursive codimension-1 chronological homotopy, well-separated prime ghost regulators, analytic 1D Barnes reductions, non-unimodular torsion checks ($|\det \mathbf{N}_I| > 1$), and exact $\delta \to 0^+$ Laurent expansion around $\epsilon = 0$.
5. **Differential Equations & Canonical $\epsilon$-Form (`fold_mb.diff_eq`):** Computes exact Gauss-Manin connection matrices $\partial_{X_j}\vec{I} = \mathbf{A}_j(X, \epsilon)\vec{I}$ for arbitrary MB families (`build_diff_eq_system`), verifies zero curvature, classifies Picard-Fuchs sectors, and transforms polylogarithmic and elliptic maximal-cut systems (via Blueprint C Wronskian stripping) into canonical $\epsilon$-form.
6. **Minkowskian Continuation & Adaptive Numerics (`fold_mb.minkowski`):** Tracks causal $s_{ij} + i0^+$ branch cuts above physical thresholds, finds variance-minimizing saddle-point contours $\eta_{\mathrm{opt}}$, and evaluates multi-fold leftover integrals via tilted adaptive quadrature and hyperbolic-importance Sobol QMC.
7. **Determinantal Nonlinear Resultant PFD & Baikov Syzygies (`fold_mb.nonlinear`):** Hierarchical Sylvester resultant circuit peeling onto triangular Leinartas bases and degree-bounded Gram-determinant Baikov cut syzygies over 61-bit $\mathbb{F}_p$ (`flint.nmod_mat`).
8. **Symbolic & Numeric Exporters & CLI (`fold_mb.exporters`, `fold_mb.cli`):** Exports $\mathrm{NBC}$ partial fractions, Laurent $\epsilon$-expansions, and Gauss-Manin connection systems directly to Mathematica, FORM, Maple, and JSON.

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

## Architecture: The Four FOLD-Native Problem Classes

Rather than relying on generic Buchberger Gröbner-basis elimination, `fold-mb` organizes structured multi-loop QFT and algebraic bottlenecks into four native geometric classes (plus cross-domain extensions):

1. **Class I — Linear Hyperplane Arrangements (`nbc_pfd.py`, `arrangement.py`, `finite_field.py`, `_accel.py`):** Orlik–Terao No-Broken-Circuit ($\mathrm{NBC}$) circuit peeling with DAG-topological `uint64` max-heap ordering (LLVM/Numba mod-$p$ + CRT/Wang), $O(1)$ constant-numerator Pass 2 fast-path + parallel multi-prime Pass 2, rational normal clearing, Flat-Jet simple-flat extraction, direct $\mathbb{F}_p$ $\mathrm{NBC}$ black-box fitting, and Cramer-minor-separated ghost $\epsilon$-expansion (`epsilon.py`).
2. **Class II — Nonlinear Kinematic & Algebraic-Matroid PFD (`linearizing_lift.py`, `algebraic_matroid.py`):**
   - *Constant-$\Delta$ Quadratics:* 61-bit split-prime Tonelli–Shanks + 1D $\mathrm{NBC}$ + Galois orbit folding over $\mathbb{F}_p$ with FLINT `fmpq_poly` verification.
   - *Symbolic & Multi-Variable $r \ge 4$ Lifts:* Rationalizing Landau lifts for Källén $\lambda$, 5-point massless **Momentum-Twistor Lifts** ($\Delta_5 = \operatorname{tr}_5^2$ becomes an exact square in $(x_1,\dots,x_5)$), and **Conic Stereographic/Euler Lifts** for $r \ge 4$ coupled quadratics.
   - *Coupled Multi-Variable Nonlinear Denominators:* Algebraic matroid $\mathcal{M}_{\mathrm{alg}}$ via $\mathbb{F}_p$ Jacobian rank and minimal-circuit peeling (disjoint Nullstellensatz, central nonlinear circuits $F_C(D)=0$ with $c_0=0$, and **Sparse BKK Mixed-Volume Resultant Peeling** via inclusion–exclusion mixed volumes).
3. **Class III — Determinantal Gram Ideals (`baikov_blueprint_c.py`, `nonlinear.py`):** Blueprint~C rank-orbit Baikov syzygies separating **Mode A (Maximal-Cut-Only $\nu_e=1$ in $z_{\mathrm{ISP}}$)** from **Mode B (True Spanning-Cut $z_e \mid \phi_e$ via Combinatorial Desnanot–Jacobi Minor Assembly & FLINT `fmpq_mpoly` GCD)**, plus sparse Markowitz/Wiedemann multi-cut spanning-cut gluing (`sparse="auto"`) and Block-Lanczos $\mathbb{F}_p$ solvers.
4. **Class IV — Tropical / Toric Feynman Integrals (`toric_tropical.py`, `_accel.py`):** Exact $\mathbb{R}^E$ Newton-polytope normal-fan triangulation (FLINT integer nullspaces), Axiom~I lattice torsion indices ($g_\sigma = |\det V_\sigma|$) & Dual Lattice-Cone Hilbert series, LLVM-compiled Euclidean Lee–Pomeransky $\epsilon$-expansions, and **Minkowskian $+i0^+$ complex contour deformation** inside each cone (`signature="minkowski"`, matching Cutkosky imaginary parts above physical thresholds).

*(Additional cross-domain algebraic utilities in `fold_mb`: `fold_solve.py` for 0D polynomial action matrices, `fold_det.py` for Eagon--Northcott minor syzygies & MIMO control PFD, `fold_toric.py` for FLINT LLL integer Markov bases, and `fold_bool.py` for bit-packed $\mathbb{F}_2$ Boolean Nullstellensatz circuit verification.)*

## Head-to-Head Benchmarks against Compiled SOTA Tools (GCP)

Benchmarked on identical cloud hardware on Google Cloud Platform (`c2-standard-8`, Intel Xeon 3.10 GHz, 8 vCPUs, 32 GB RAM, Ubuntu 22.04 LTS). Raw structured timings are recorded in [`benchmarks/results_gcp.json`](benchmarks/results_gcp.json) and [`benchmarks/results_final_sota.json`](benchmarks/results_final_sota.json).

### 1. Stress Tests, Multiloop Topologies & Physical Amplitudes

| Problem Class & Benchmark | SOTA Tool (C/C++/FORM) | `fold-mb` v1.5.0 (GCP Linux) | Speedup / Outcome |
| :--- | :--- | :--- | :--- |
| **Class I: Double-Pentagon IBP Entry (14, 75)**<br>*(11 hyperplanes, powers $\le 4$, sum $=22$, heaviest in lit.)* | `LinApart3` (`tform -w8`, FORM 5.0): $108.24\,\text{s}$<br>`Singular 4.2.1` (`pfd.lib`): $>60\,\text{s}$ (T/O) | **0.1803 s** *(std)* / **0.0918 s** *(raw)*<br>*(6,559 $\text{NBC}$ terms)* | **$600\times$ std / $1{,}179\times$ raw vs `LinApart3`**<br>**$>332\times$ vs `Singular pfd.lib`**<br>Exact residual $= 0$ |
| **Class I: Double-Pentagon IBP Entry (3, 89)**<br>*(7 hyperplanes, powers $\le 3$, Bendle et al. 2020)* | `Singular 4.2.1` (`pfd.lib`): $8.89\,\text{s}$<br>`LinApart3` (`tform -w8`, FORM 5.0): $2.12\,\text{s}$ | **0.0091 s** *(warm)* / **0.0109 s** *(cold)*<br>*(424 $\text{NBC}$ terms)* | **$972\times$ vs `Singular pfd.lib`**<br>**$232\times$ vs `LinApart3`** |
| **Class I: 29-Hyperplane LHC Sector** ($r=6, M=29$)<br>*(Heller–von Manteuffel / de Korte & Yu 2026)* | `Singular 4.2.1` (`slimgb`): $>60\,\text{s}$<br>`Macaulay2 1.19.1` (`gb`): $>60\,\text{s}$ | **0.0209 s** *(warm)* / **0.0592 s** *(cold)* | **$> 2{,}870\times$ faster**<br>Canonical $\text{NBC}$ terms, residual $=0$ |
| **Class I: Double-Pentagon IBP Entry (17, 27)**<br>*(2 hyperplanes, simple multiplicity)* | `Singular pfd.lib`: $0.002\,\text{s}$<br>`LinApart3` (`tform -w8`): $0.040\,\text{s}$ | **0.0025 s** | Exact roundtrip verified |
| **Class II: Split-Prime Galois-$\text{NBC}$ PFD**<br>*(3 non-monic quadratics + linear, pow $= 5$)* | `Singular pfd.lib` (C++): $0.013\,\text{s}$ | **0.0097 s** *(3 primes)* | **$1.34\times$ faster than compiled C++** |
| **Class II: Algebraic Matroid Central Circuit**<br>*(3 intersecting quadratics, $c_0 = 0$)* | `Singular pfd.lib` (C++): **0.008 s** | **0.2149 s** | **0 spurious poles**, 0 resultants |
| **Class II: 5-Point Momentum Twistor Lift PFD**<br>*($\Delta_5 = \operatorname{tr}_5^2$ square, $r=5$)* | --- | **0.0330 s**<br>*(twistor Class I $\text{NBC}$)* | Exact square rationalization |
| **Class II: $r=4$ Conic Stereographic Euler Lift**<br>*(coupled quadratic letters)* | --- | **0.2120 s**<br>*(euler algebraic matroid)* | Birational Euler rationalization |
| **Class III: 2-Loop Double Box Maximal Cut (Mode A)**<br>*($n=9$ Baikov vars, 7 cuts, $n_{\mathrm{ISP}}=2$)* | `Singular 4.2.1` (`syz(I)`): $>30\,\text{s}$ (T/O)<br>*(RAM surged $> 638\text{–}752\,\text{MB}$)* | **0.1484 s**<br>*(4 minimal syzygies, 2 masters)* | **$> 200\times$ faster**<br>RAM $< 85\,\text{MB}$ |
| **Class III: 2-Loop Double Box Mode B (Desnanot–Jacobi)**<br>*($n=9$, 7 cuts $z_e \mid \phi_e$ individually)* | `Singular 4.2.1` (`syz(I)`): $>30\,\text{s}$ (T/O) | **0.9856 s**<br>*(3 fundamental circuits, 0 RREF ansatz)* | **$11.8\times$ vs Mode B RREF** ($11.59\,\text{s}$), **$>30\times$ vs Singular** |
| **Class III: 2-Loop 5-Point Pentabox (Mode A)**<br>*($n=11$ Baikov vars, 8 cuts, $n_{\mathrm{ISP}}=3$)* | --- | **0.5355 s**<br>*(7 minimal syzygies, 3 masters)* | Exact 3-master maximal cut |
| **Class III: 2-Loop 3-Mass Sunrise Mode B**<br>*($n=5$, 3 cuts $z_e \mid \phi_e$ individually)* | `Singular 4.2.1` (`syz(I)`): $0.004\,\text{s}$ | **3.4841 s** | 29 minimal syzygies |
| **Class IV: 1-Loop Bubble LP (Euclidean)**<br>*($E=2, Q^2=3, m^2=1, d=4-2\epsilon$)* | `pySecDec 1.6.6` (C++ QMC): $33.73\,\text{s}$<br>*(33.17 s build + 0.20 s QMC)* | **0.0045 s** *(warm)* / **0.0116 s** *(cold)* | **$7{,}554\times$ warm** / **$2{,}907\times$ cold**<br>13-digit analytical match |
| **Class IV: 1-Loop Bubble LP (Minkowski $+i0^+$)**<br>*($E=2, s=5 > 4m^2$ above threshold)* | --- | **0.0519 s**<br>*(complex jet $+i0^+$ deformation)* | Matches real & Cutkosky imaginary part ($+1.404963i$) to $3.3\times 10^{-7}$ |
| **Class IV: 2-Loop 3-Mass Sunset LP (Euclidean)**<br>*($E=3, m^2=(1,2,3), Q^2=1, d=4-2\epsilon$)* | --- | **0.0428 s**<br>*(12 cones in $\mathbb{R}^3$)* | $\epsilon^{-2} = -3.000000$ *(14 digits)* |

### 2. Algorithmic Complexity Boundary & Crossover Regime

To delineate where `fold-mb` provides an asymptotic advantage versus where compiled C++ tools are optimal, we evaluate a parametric scaling ladder with generic linear arrangements ($M = r + 2$, unit powers):

| Arrangement Size | `Singular 4.2.1` (C++) | `Macaulay2 1.19.1` (C++) | `fold-mb` v1.2.0 (FLINT/CRT) | Analysis & Complexity Edge |
| :--- | :--- | :--- | :--- | :--- |
| **$r=4, M=6$** | **0.0068 s** | 0.2871 s | 1.0203 s | **Singular wins:** minimal syzygies, compiled C++ loop overhead is $<10\,\text{ms}$. |
| **$r=6, M=8$** | **0.0069 s** | 0.2841 s | 1.2610 s | **Singular wins:** small degrees, fast polynomial division. |
| **$r=8, M=10$** | **0.0078 s** | 0.2894 s | 1.5532 s | **Singular wins:** linear matroid sparsity remains favorable to C++. |
| **$r=10, M=12$** | **0.0093 s** | 0.2858 s | 3.2349 s | Stable scaling across all tools (46 $\text{NBC}$ terms). |
| **$r=12, M=14$** | **0.0112 s** | 0.2927 s | 10.1127 s | 61 canonical $\text{NBC}$ terms, zero blowup. |
| **Heavy / Dependent ($M \ge 20$ or mult $\ge 2$)** | **$>60.0\,\text{s}$ (Timeout / OOM)** | **$>60.0\,\text{s}$ (Timeout / OOM)** | **0.2661 s** | **`fold-mb` wins decisively ($>225\times$):** Gröbner bases experience combinatorial generator explosion, whereas `fold-mb` uses $O(1)$ matroid circuit peeling. |

### 3. Specialized Physical & Topological Capabilities

Beyond standard linear PFD, `fold-mb` addresses operations outside the scope of polynomial ideal solvers:
- **Central Degenerate Compression ($\Delta_C = 0$):** In $0.0993\,\text{s}$, reduces degenerate $r=4, M=8$ arrangements to 71 canonical terms with zero spurious factors.
- **Non-Unimodular Lattices ($g > 1$ Torsion):** Certifies leading Laurent poles under non-unimodular transformations ($g=1$: $2.60\,\text{s}$, $g=2$: $1.96\,\text{s}$, $g=3$: $2.20\,\text{s}$, $g=4$: $2.31\,\text{s}$) where standard unimodular sector solvers fail.
- **Direct $\mathbb{F}_p$ $\text{NBC}$ Black-Box Fitting (Step 2):** Reconstructs 3-variable 6-plane rational functions using only 15 Thiele line probes + 62 modular probes in $0.2027\,\text{s}$ (compared to $>350$ probes required by dense polynomial ansatz fitting).


