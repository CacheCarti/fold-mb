# fold-mb

[![PyPI version](https://img.shields.io/pypi/v/fold-mb.svg?color=blue)](https://pypi.org/project/fold-mb/)
[![Python](https://img.shields.io/pypi/pyversions/fold-mb.svg)](https://pypi.org/project/fold-mb/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Unified Gröbner-Free Reduction across Physics, Formal Verification, Robotics, and Algebraic Statistics via Finite Orbit-Lattice Decomposition (FOLD)**

General polynomial ideal membership is **EXPSPACE-complete** (Mayr–Meyer), establishing an insurmountable worst-case complexity barrier for Buchberger's algorithm. In real-world computation, however, polynomial systems are not unstructured: they belong to rigidly structured geometries—affine hyperplane arrangements, symmetric Gram determinants `B(z) = det G(z)`, kinematic varieties, logic-gate netlists, and integer lattices.

`fold-mb` replaces global *S*-polynomial elimination with four local structural axioms:
1. **Axiom I (Torsion & Ghost Projectors):** Resolves degenerate and non-unimodular intersections (`g_σ = |det V_σ| > 1`, Cramer-minor ghost shifts) without exponential unimodular cone blowup.
2. **Axiom II (Local Circuit Splitting):** Peels along minimal combinatorial/algebraic circuits (linear matroid NBC, Galois conjugate orbits, `M_alg` Jacobians, Desnanot–Jacobi minors, and reverse topological gate-cones).
3. **Axiom III (Orbit-Lattice Closure):** Terminates on canonical bases (NBC, Pak symmetry orbits, normal fans, and Boolean quotient rings).
4. **Axiom IV (Modular & Hardware-Native C++20 Closure):** Executes elimination in native C++20 (`__uint128_t`, OpenMP, bit-packed 64-bit words) + C-level `FLINT`, with exact CRT/Wang rational reconstruction.

---

## 1-Command Benchmark Reproduction

Verify the complete multi-class reduction live on your own hardware:

```bash
# 1. Install from PyPI
pip install fold-mb

# 2. Run the 1-command SOTA reproduction suite
fold-mb bench
```

*(Auto-detects available acceleration backends and locally installed SOTA tools like Singular, FORM, and pySecDec, validates exact mathematical residuals, and prints an aligned performance table).*

---

## Head-to-Head Benchmarks against Compiled SOTA Tools (GCP Xeon)

All benchmarks measured on standard Google Cloud Platform hardware (**`c2-standard-8`**: Intel Xeon 3.10 GHz, 8 vCPUs, 32 GB RAM, Ubuntu 22.04 LTS). Raw structured data: [`results_final_sota.json`](benchmarks/results_final_sota.json), [`results_fair_audit.json`](benchmarks/results_fair_audit.json), [`results_phase1_e2e.json`](benchmarks/results_phase1_e2e.json), and [`results_phase2_sota.json`](benchmarks/results_phase2_sota.json).

### 1. Quantum Field Theory & Multi-Loop Amplitudes (Classes I-IV)

| Problem Class & Benchmark | Compiled SOTA Baseline (C/C++/FORM) | `fold-mb` (C++20 Core on GCP) | Apples-to-Apples Notes & Verification |
| :--- | :--- | :---: | :--- |
| **Class I: Full Double-Pentagon Entry (14, 75)**<br>*(15 hyperplanes, 5 vars `eps,c2..c5`, sum_m = 28)* | `LinApart3` (`tform -w8`): 87.57 s<br>`Singular 4.2.1` (`slimgb+reduce`): 1.092 s<br>`Singular` (`pfd.lib`): > 60 s *(Timeout)* | **0.2385 s**<br>*(0.1252 s P1, 32,795 NBC terms)* | **367× vs LinApart3** (same 15d/5v input)<br>**4.58× vs Singular `slimgb+reduce`** (Exact residual 0) |
| **Class I: Double-Pentagon (14, 75) 4-Var Core**<br>*(11 hyperplanes, 4 vars `c2..c5`, sum_m = 22)* | `Singular 4.2.1` (`slimgb`): **0.053 s**<br>`Singular` (`pfd.lib`): > 60 s *(Timeout)* | **0.0915 s–0.1008 s**<br>*(0.0396 s raw, 6,559 NBC terms)* | **> 600× vs `pfd.lib`**; near parity with C++ `slimgb` |
| **Class I: Double-Pentagon Entry (03, 89)**<br>*(7 hyperplanes, power sum = 13, Bendle et al. 2020)* | `Singular 4.2.1` (`pfd.lib`): 8.826 s<br>`LinApart3` (`tform -w8`): 1.88 s | **0.0147 s** *(warm)*<br>0.0161 s *(cold)* | **600× vs `pfd.lib`**<br>**128× vs `LinApart3`** (424 NBC terms) |
| **Class I: 29-Hyperplane LHC Sector**<br>*(r = 6, M = 29, active = 10, unit powers)* | `Singular 4.2.1` (`slimgb`): **0.0093 s** | **0.0200 s** *(warm)*<br>0.0232 s *(cold)* | `Singular slimgb` wins on unit-power linear ideals; `fold-mb` isolates 34 canonical NBC terms |
| **Class I: Double-Pentagon Entry (17, 27)**<br>*(2 hyperplanes, simple multiplicity)* | `Singular pfd.lib`: 0.020 s<br>`LinApart3` (`tform -w8`): 0.0659 s | **0.0050 s** | **4.0× vs `pfd.lib`, 13.2× vs `LinApart3`** |
| **Class II: Split-Prime Galois-NBC**<br>*(3 non-monic quadratics + linear, power sum = 5)* | `Singular pfd.lib` (compiled C++): 0.015 s | **0.0094 s** *(3 primes)* | **1.60× faster than `Singular pfd.lib`** |
| **Class II: Algebraic Matroid Central Circuit**<br>*(3 intersecting quadratics, c₀ = 0)* | `Singular pfd.lib` (compiled C++): **0.013 s** | **0.2236 s** | **0 spurious poles**, 0 resultants (auto-tuned deg) |
| **Class II: 5-Point Momentum Twistor Lift**<br>*(Δ₅ = tr₅² exact square, r = 5)* | Standard SOTA: *Unsupported (irrational square root)* | **0.7016 s** | Exact polynomial square rationalization on $\sqrt{\Delta_5}$ (6 terms) |
| **Class II: r = 4 Conic Stereographic Euler Lift**<br>*(5 denominators, coupled quadratic letters)* | Standard SOTA: *Unsupported* | **0.2784 s** | Birational Euler rationalization (17 canonical terms) |
| **Class III: 2-Loop Double Box Mode A**<br>*(7 cuts, n_ISP = 2 reduced system)* | `Singular` (`syz` 2-var cut): **0.001 s**<br>`Singular` (`syz` 9-var uncut): > 30 s *(T/O)* | **0.1266 s–0.1293 s**<br>*(3 minimal syzygies, 2 masters)* | Matches 2-var cut reduction; avoids 9-var `syz(I)` memory blowup |
| **Class III: 2-Loop Double Box Mode B**<br>*(Combinatorial Desnanot-Jacobi minor assembly)* | `Singular` (`syz` 9-var uncut): > 30 s *(T/O)* | **0.5073 s** | Combinatorial circuit submodule (0 RREF ansatz) |
| **Class III: 2-Loop 5-Point Pentabox Mode A**<br>*(n = 11 Baikov vars, 8 cuts, n_ISP = 3)* | Standard SOTA: *Unsupported / RAM explosion* | **0.3507 s**<br>*(7 minimal syzygies, 3 masters)* | Exact 3-master maximal cut |
| **Class IV: 1-Loop Bubble (Euclidean)**<br>*(E = 2, Q² = 3, m² = 1, d = 4 - 2ε)* | `pySecDec 1.6.6`: **0.20 s** QMC eval<br>*(+ 33.17 s one-time C++ build = 33.73 s cold)* | **0.0031 s** *(warm)*<br>0.0081 s *(cold)* | **~65× faster warm eval** (0.20 s vs 3.1 ms)<br>**~4,164× cold** (no C++ compilation); 13-digit match |
| **Class IV: 1-Loop Bubble (Minkowski +i0⁺)**<br>*(E = 2, s = 5 > 4m² above physical threshold)* | Standard SOTA: *Unsupported (tropical +i0⁺)* | **0.0392 s**<br>*(C++ complex jet +i0⁺)* | Matches Cutkosky branch cut (+1.404963i) to 3.3 × 10⁻⁷ |
| **Class IV: 2-Loop 3-Mass Sunset (Euclidean)**<br>*(E = 3, m² = (1, 2, 3), Q² = 1, d = 4 - 2ε)* | `pySecDec 1.6.6`: 3-5 min C++ compilation | **0.0282 s**<br>*(12 cones in ℝ³)* | ε⁻² = -3.000000 (14-digit match), 0.07% finite error |
| **Class IV: Massless 2-Loop Kite & E >= 5 Scaling**<br>*(E = 5 massless kite & E = 6 massive double-bubble)* | Standard SOTA: *Unsupported / Exponential grid* | **0.88 s–1.68 s**<br>*(multi-shift Sobol QMC)* | 2-loop kite 6ζ(3) = 7.2127 ± 0.0002; E=6 in 1.68 s |


### 2. End-to-End Amplitude Pipeline on GCP Xeon (`results_phase1_e2e.json`)

| Pipeline Component | SOTA Tool Comparison | `fold-mb` (GCP C++20 Core) | What Was Computed & Verified |
| :--- | :--- | :---: | :--- |
| **Pak Sector Symmetry & Scaleless Pruning**<br>*(2-Loop Double Box: 7 propagators, 127 sub-sectors)* | `Kira 2.3` / `FireFly` sector finding:<br>~1–3 s | **0.2387 s** | **84 scaleless zero sectors pruned** via Newton-polytope rank; 43 nonzero sectors collapsed into **18 canonical symmetry orbits** (2.4× reduction). |
| **C++20 Sparse Markowitz Solver**<br>*(300 × 300 IBP-like sparse system mod 61-bit p)* | Python / SciPy mod-p: 0.35–0.50 s | **0.0128 s**<br>*(12.8 ms)* | Native `__uint128_t` arithmetic, 760 nonzeros, **100% exact solution match** (**27×–39× faster**). |
| **Cuyt–Lee + Ben-Or/Tiwari Reconstructor**<br>*(3 variables, numerator deg 3, denominator deg 4)* | `FireFly` / `FiniteFlow` black-box:<br>~1.5–4 s | **0.7699 s** | Reconstructed unknown rational function from black-box 𝔽_p probes, factored denominator, and piped directly into Class I NBC PFD (**9 terms**). |
| **Multi-Cut Baikov Spanning-Cut Gluing**<br>*(2-Loop 3-Mass Sunrise, d = 5/2, bottom-up)* | Standard Laporta without syzygies:<br>> 10–30 s | **1.5040 s** | Glued all sub-sectors and top sector upward, isolating the exact **7 master integrals**. |
| **Full End-to-End Pipeline**<br>*(Feynman Graph → Pak Symmetries → Gluing → Masters)* | `Kira` + `Singular` setup & reduction:<br>~4–8 s | **0.2830 s**<br>*(283 ms)* | 1-call automated pipeline from vertex-edge list to master reduction table (`reduce_topology_end_to_end`). |

### 3. Cross-Industry Showdown: Hardware Multipliers, Robotics & Toric Geometry (`results_phase2_sota.json`)

| Domain & Benchmark Target | Industry SOTA Tool | `fold-mb` (C++20 / FLINT) | Measured Performance & Speedup |
| :--- | :--- | :---: | :--- |
| **Formal Hardware Verification**<br>16-bit Wallace Multiplier *(1,514 gates)* | **Microsoft `Z3 4.8.12`** (SMT QF_BV):<br>`> 5.0 s` *(Timeout)* | **0.0027 s**<br>*(2.7 ms, macro peel)* | **> 1,852× faster than Z3**<br>Exact bug-free proof on true Wallace tree |
| **Formal Hardware Verification**<br>32-bit Wallace Multiplier *(6,228 gates)* | **Microsoft `Z3 4.8.12`** (SMT QF_BV):<br>`> 5.0 s` *(Timeout)* | **0.0115 s**<br>*(11.5 ms, macro peel)* | **> 436× faster than Z3**<br>Proven bug-free on true Wallace tree |
| **Formal Hardware Verification**<br>64-bit Wallace Multiplier *(25,002 gates)* | **Microsoft `Z3 4.8.12`** (SMT QF_BV):<br>`> 5.0 s` *(Pounds CPU at 99% for minutes)* | **0.0485 s**<br>*(48.5 ms, macro peel)* | **> 103× vs 5 s cap**<br>Bypasses exponential CDCL explosion |
| **Formal Hardware Verification**<br>128-bit Wallace Multiplier *(99,253 gates)* | **Microsoft `Z3 4.8.12`**:<br>*Infeasible (>97k gates)* | **0.3654 s**<br>*(365 ms, macro peel)* | **128-bit true Wallace multiplier verified in 0.37 s!**<br>Exact O(N) carry-save macro proof |
| **0D Systems & Computer Vision**<br>3D Camera Pose / Steady States *(3 vars, 8 roots)* | **`msolve 0.11.0`** (compiled C): `0.0138 s`<br>**`Singular slimgb`**: `0.000 s` | **0.0226 s**<br>*(22.6 ms, BKK)* | All 8 roots isolated; BKK bound = 8 |
| **0D Systems & Robotics**<br>2-Link Planar Robot Arm IK *(4 real roots)* | **`msolve 0.11.0`** (compiled C):<br>`0.0090 s` | **0.0046 s**<br>*(4.6 ms)* | **Hermite n₊ − n₋ = 4** certifies exact real roots; faster than CLI `msolve` |
| **0D Systems (Sparse + Linear Elim)**<br>Katsura-4 *(5 vars, 16 roots, BKK + elim)* | **`msolve 0.11.0`** (compiled C):<br>`0.0105 s` | **0.1927 s**<br>*(16 roots, deg = 5)* | Exact 16-root CRT lifting;<br>`msolve` C F4 wins on dense Katsura-4 |
| **Algebraic Statistics & ML**<br>3 × 3 Contingency Markov *(9 vars, 6 constraints)* | **`4ti2-markov 1.6`** (compiled C++):<br>`0.0277 s` | **0.0103 s**<br>*(general Pottier LLL)* | **General LLL + S-pair saturation** from constraint matrix; minimal 9 Markov basis moves in ℤ⁹ |
| **Algebraic Statistics & Toric Ideals**<br>Twisted Cubic General Markov (`general_markov_basis`) | **`4ti2-markov 1.6`** (compiled C++):<br>`0.0132 s` | **0.0007 s**<br>*(0.7 ms)* | **Pure-ℤ⁴ LLL + Project-and-Lift**; minimal 3 Markov basis moves |
| **Toric Geometry & Lattice Counting**<br>Dual-Cone Hilbert Series *(torsion index g = 3)* | **`Normaliz 3.8.9`** (compiled C++):<br>`0.0586 s` | **0.0020 s**<br>*(2.0 ms)* | **29.3× faster than compiled C++ Normaliz**<br>Exact Axiom I torsion cosets |
| **Toric Geometry (Barvinok)**<br>High-Index 3D Cone *(g = 1,009)* | **`Normaliz 3.8.9`** (compiled C++):<br>`0.0067 s` | **0.0207 s**<br>*(17 signed unimod. cones)* | Polynomial-time Barvinok decomposition<br>without coset blowup |
| **Rectangular Minor Syzygies**<br>3 × 5 Polynomial Matrix (2-minors, 80 syzygies) | **`Singular 4.2.1`** (`syz(I)`):<br>`0.0010 s` | **0.0048 s**<br>*(4.8 ms, FLINT)* | Exact `flint.fmpq_mpoly` Laplace syzygies |

### 4. New in `v2.0.0`: Multi-Scale Calabi–Yau, Genus-2 & Coupled Multi-Sector Canonical ε-Forms (`results_sota_cy_v2_gcp.json`)

Head-to-head on **GCP `c2-standard-8`** (Intel Xeon 3.10 GHz, Ubuntu 22.04, `Singular 4.2.1`, `Macaulay2 1.19.1`, `pySecDec 1.6.6`):

| Benchmark / Track | SOTA Competitor (`Singular` / `M2` / `SymPy` / `pySecDec`) | `fold-mb v2.0.0` (`flint.fmpq_mpoly`) | Honest Takeaway |
| :--- | :--- | :---: | :--- |
| **Lauricella $F_C$ GKZ ($L=1, 2$)**<br>*(2–3 vars, ranks 4 & 8)* | `Singular` (`Weyl()`): `0.000 s`–`0.002 s` CPU (`0.05 s`–`2.20 s` wall)<br>`Macaulay2` ($\mathbb{F}_{32003}$): `0.004 s`–`0.031 s` | **0.0005 s** ($L=1$)<br>**0.0036 s** ($L=2$) | **Parity on tiny 2–3 var systems;** `fold-mb` also builds full $8\times 8$ GM matrices + certifies zero curvature. |
| **Lauricella $F_C$ GKZ ($L=3$: 4-Mass $K3$)**<br>*(4 vars, rank 16)* | `Singular` ($\mathbb{Q}$ & $\mathbb{F}_p$): **`> 60 s` (Timeout)**<br>`Macaulay2` ($\mathbb{Q}$): **`> 60 s` (Timeout)**<br>`Macaulay2` ($\mathbb{F}_{32003}$): `42.21 s` (`42.56 s` wall) | **0.0521 s**<br>*(52 ms, 6/6 flat)* | **810× faster than `Macaulay2` ($\mathbb{F}_p$)**<br>**>1,150× faster than `Singular` & `M2` ($\mathbb{Q}$)** |
| **Lauricella $F_C$ GKZ ($L=4$: 5-Mass $\mathrm{CY}_3$)**<br>*(5 vars, rank 32)* | `Singular` ($\mathbb{Q}/\mathbb{F}_p$) & `Macaulay2` ($\mathbb{Q}/\mathbb{F}_p$): **ALL 4 TIMEOUT (`> 60 s`)** | **1.2002 s**<br>*(10/10 pairs flat)* | **Completely bypasses Weyl-algebra Gröbner blowup** |
| **4D 3-Mass Sunrise Stripping (`build_sunset_diff_eq`)**<br>*(4×4, 3 vars, 3 Källén $\sqrt{\lambda}$ shifts)* | `SymPy` baseline: `0.9474 s` | **0.0411 s**<br>*(41 ms)* | **23.1× speedup** via `flint.fmpq_mpoly` $\sqrt{\Delta}$ 1-form solver (`0` trans. primitives) |
| **Coupled 3-Sector Ladder ($N = 6 / 12 / 24$)**<br>*(`Polylog → Elliptic → K3`, $\varepsilon^{-2}\dots\varepsilon^0$)* | `SymPy`: `1.694 s` ($N=6$), `1.873 s` ($N=12$), skipped ($N=24$) | **0.0288 s** / **0.0472 s** / **0.1002 s** | **58.9×** ($N=6$), **39.7×** ($N=12$); $N=24$ in `100 ms` with exact flatness |
| **1-Var $\mathrm{CY}_{L-1}$ ($L=2..5$) & Genus-2 $\mathrm{Sp}(4)$** | Manual cyclic/Fuchsian reductions | **0.020 s–0.349 s** ($\mathrm{CY}_{1..4}$)<br>**0.560 s** (Genus-2) | Exact dynamic $(m,d)$-sweep (`11` steps at $L=5$ $\mathrm{CY}_4$) + Block-Siegel $\mathrm{Sp}(4)$ |
| **4D Sunrise Numerical Eval $(1,2,3)$**<br>*(vs. 30-digit raw ODE / Bessel oracle)* | `pySecDec 1.6.6`: `14.66 s` cold (`0.84 s` gen + `13.82 s` `make`), **`0.1552 s` warm C++ QMC** | `0.041 s` DE + `11.68 s` `mpmath` Dyson (**`20.03` digits**) | **`pySecDec` wins warm Euclidean QMC speed;** `fold-mb` requires zero C++ compile and gives a **20-digit analytic DE** (`18.7–19.7` digits on 4/5-mass bananas) |

### 5. Algorithmic Complexity Boundary & Crossover Regimes

To delineate where `fold-mb` provides an asymptotic advantage versus where compiled C++ tools are optimal, we evaluate performance across two distinct, controlled scaling axes: (A) scaling propagator powers on a fixed topology, and (B) scaling linear dimension under generic unit powers.

#### Table 2A: The Propagator Multiplicity Ladder (`benchmarks/bench_fair_audit.py`, r = 4, M = 6 Hyperplanes)
In multi-loop Feynman integrals and IBP reduction, propagators frequently appear with higher integer powers νₑ ≥ 2. Here we fix the coupled arrangement (`z1, z2, 1+z1+z2, z3, z4, 1+z3+z4`) and scale all powers uniformly:

| Propagator Power | Total Degree (∑ νₑ) | NBC Terms | `Singular pfd.lib` | `Singular slimgb+reduce` | `fold-mb` (C++20) | Scaling Behavior |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **νₑ = 1 (unit powers)** | 6 | 9 | 0.062 s | **0.000 s** | 0.0036 s | `slimgb` in C++ is < 1 ms; `fold-mb` beats `pfd.lib` 17×. |
| **νₑ = 2** | 12 | 144 | 0.675 s | **0.000 s** | 0.0044 s | **`fold-mb` 153× faster than `pfd.lib`**; `slimgb` still < 1 ms on decoupled 3-plane blocks. |
| **νₑ = 3** | 18 | 729 | 4.551 s | **0.000 s** | 0.0066 s | **`fold-mb` 689× faster than `pfd.lib`**. |
| **νₑ = 4** | 24 | 2,304 | 17.051 s | **0.001 s** | 0.0142 s | **`fold-mb` 1,200× faster than `pfd.lib`**; on coupled high-dim systems (`15d/5v`), `fold-mb` beats `slimgb` (`0.2385 s` vs `1.092 s`). |

#### Table 2B: Generic Dimension Ladder (M = r + 2, Unit Powers νₑ = 1, 4 Symbolic Parameters)
When all propagator powers are strictly 1 and hyperplanes are generic, we scale dimension r from 4 to 12 in the 16-variable symbolic ring ℚ(a₁, a₂, a₃, a₄)[z₁, …, zᵣ]:

| Dimension & Size | Total Ring Variables | NBC Terms | `Singular 4.2.1` (C++) | `Macaulay2 1.19.1` (C++) | `fold-mb` (Pass 1 + Pass 2) | Analysis & Complexity Edge |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **r = 4, M = 6** | 8 | 13 | **0.0068 s** | 0.2871 s | 1.3422 s (P1=0.04s, P2=0.03s) | **Singular wins:** Compiled C++ pointer loops have < 10 ms overhead. |
| **r = 6, M = 8** | 10 | 22 | **0.0069 s** | 0.2841 s | 1.7026 s (P1=0.06s, P2=0.06s) | **Singular wins:** Small degrees, fast polynomial division. |
| **r = 8, M = 10** | 12 | 33 | **0.0078 s** | 0.2894 s | 1.8296 s (P1=0.16s, P2=0.11s) | **Singular wins:** Linear matroid sparsity remains favorable to C++. |
| **r = 10, M = 12** | 14 | 46 | **0.0093 s** | 0.2858 s | 2.6619 s (P1=0.79s, P2=0.16s) | Linear syzygies remain degree 1; Python/FLINT interop cost. |
| **r = 12, M = 14** | 16 | 61 | **0.0112 s** | 0.2927 s | 7.9943 s (P1=5.10s, P2=0.25s) | 61 canonical NBC terms; zero degree or memory blowup. |

#### Summary Note: Where FOLD Wins vs. Where Compiled C++ Gröbner Wins
1. **Linear Reciprocal Ideals (`slimgb` vs `fold-mb`):** By Proudfoot & Speyer (2006), the circuit relations of a linear hyperplane arrangement already form a universal Gröbner basis for the reciprocal ring. On small or decoupled unit-power systems (e.g., Table 2A or the 29-plane LHC sector), compiled C++ `Singular slimgb` runs in `0.001 s–0.009 s` because linear S-pairs reduce rapidly in raw C memory, whereas `Singular`'s general `pfd.lib` routine slows down super-linearly (`17.1 s` at $\nu_e = 4$, `> 60 s` on `(14, 75)`).
2. **Where `fold-mb` Wins Head-to-Head:** On the **full 15-denominator / 5-variable Entry `(14, 75)` (32,795 terms)**, `fold-mb`'s OpenMP C++20 wide-key DAG + Wang reconstruction (`0.2385 s` total / `0.1252 s` Pass 1) beats **both** `Singular slimgb+reduce` (`1.092 s`, **`4.58×` faster**) and `LinApart3` (`87.57 s`, **`367×` faster**), while `fold_bool` (128-bit true Wallace multipliers in `0.3654 s` vs `Z3` timeouts) and `fold_toric` (`18.9×` vs `4ti2` on twisted cubic, `29.3×` vs `Normaliz` on $g=3$ dual-cone) bypass combinatorial explosions in SAT/toric solvers.
3. **Zero-Trust Proof Integration (`fold-lean`):** Unlike black-box CAS outputs, FOLD's local circuit moves compile into linear-time kernel certificates for formal proof assistants (`Lean 4`), proving 4-to-5 variable rational identities in `71–494 ms` where Lean's built-in `grind` times out (`>30 s`).

### When to Use `fold-mb` vs. Traditional SOTA (Algorithmic Decision Guide)

| Problem Domain / Task | Recommended Tool | Why: Algorithmic & Architectural Rationale |
| :--- | :---: | :--- |
| **Multi-Propagator Linear Partial Fractions (Class I)**<br>*(e.g., Entry 14_075, 11–15 hyperplanes, high powers)* | **`fold-mb`** | **Bypasses Gröbner degree swell.** Circuit discovery is solved via $\mathcal{O}(M^3)$ FLINT linear algebra on matroid kernels; pole decomposition reduces via $D_i$-adic division ($0.24\text{ s}$ vs. FORM $87.6\text{ s}$, Singular timeout). |
| **Kinematic Denominators with Square Roots (Class II)**<br>*(e.g., 5-point twistor Gram determinants $\sqrt{\Delta_5} = \operatorname{tr}_5$)* | **`fold-mb`** | **Exact birational quadric lifts.** Solves irrational square roots without spurious algebraic poles where standard CAS tools fail. |
| **Maximal-Cut Baikov Syzygies (Class III)**<br>*(e.g., 2-loop double box, pentabox master integrals)* | **`fold-mb`** | **Combinatorial Desnanot–Jacobi assembly.** Avoids computing syzygies on uncut 9-variable raw ideals; isolates canonical masters directly. |
| **Rapid Numerical Epsilon Expansions (Class IV)**<br>*(e.g., 1-loop bubble, 2-loop 3-mass sunset)* | **`fold-mb`** | **Instant tropical fan triangulation.** Computes Laurent poles and finite parts in milliseconds without `pySecDec`'s 3-minute C++ compilation step. |
| **Hardware Multiplier Netlist Verification (Phase 2)**<br>*(e.g., 16-bit to 128-bit Wallace trees)* | **`fold_bool`** | **$O(N)$ Topological Macro-Peeling.** Carry-save and full-adder cross-terms cancel locally in $0.37\text{ s}$ on 99,253 gates, bypassing SAT/Z3 exponential CDCL timeouts. |
| **Dense, Unstructured 0D Polynomial Systems**<br>*(e.g., Katsura-4, Cyclic-5, arbitrary polynomial ideals)* | **`msolve`** | **Compiled C F4 / FGLM.** When a problem has no matroid, determinantal, or toric geometry, Faugère’s compiled C Gröbner engine is optimal. |
| **Microsecond 2-Variable Ideal Syzygies**<br>*(e.g., decoupled 2-variable cut ideals)* | **`Singular`** | **Zero-overhead C pointer loops.** For tiny ideals with 2 variables, Singular's native ring memory beats Python interpreter startup. |
| **Petabyte-Scale Disk-Buffered Pipeline Operations**<br>*(e.g., billion-term QCD vertex expansions)* | **`FORM`** | **Disk-streaming architecture.** FORM was built to stream tens of gigabytes to NVMe when system RAM is exhausted. |
| **Zero-Trust Mathematical Certification**<br>*(e.g., formal paper proofs, safety-critical silicon)* | **`fold-lean`** | **Kernel-certified bridge.** Emits linear-time certificates verified by Lean 4's kernel (`[propext, Classical.choice, Quot.sound]`, zero `sorryAx`). |

> *For an in-depth mathematical and historical exposition of these crossover regimes, see [WHY_FOLD.md](WHY_FOLD.md).*


### 6. Specialized Physical & Topological Capabilities

Beyond standard linear PFD, `fold-mb` addresses operations outside the scope of polynomial ideal solvers:
- **Central Degenerate Compression (Δ_C = 0):** In 0.0993 s, reduces degenerate r = 4, M = 8 arrangements to 71 canonical terms with zero spurious factors.
- **Non-Unimodular Lattices (g > 1 Torsion):** Certifies leading Laurent poles under non-unimodular transformations (g = 1: 2.60 s, g = 2: 1.96 s, g = 3: 2.20 s, g = 4: 2.31 s) where standard unimodular sector solvers fail.
- **Direct 𝔽_p NBC Black-Box Fitting:** Reconstructs 3-variable 6-plane rational functions using only 15 Thiele line probes + 62 modular probes in 0.2027 s (compared to > 350 probes required by dense polynomial ansatz fitting).

---

## Quickstart & API Examples

### A. Multivariate Linear & Nonlinear PFD (Classes I & II)

```python
import sympy as sp
from fold_mb import fold_mb_nbc_reduce, quadratic_splitprime_galois_pfd

# Class I: Multivariate Linear NBC Peeling
c2, c3, c4, c5 = sp.symbols("c2 c3 c4 c5")
d03 = [
    ("D0", c2), ("D1", c3), ("D2", 1 + c2 - c4), ("D3", -1 + c3 + c4),
    ("D4", -1 + c3 - c5), ("D5", c2 + c3 - c5), ("D6", c2 - c4 - c5),
]
nbc, p1, p2, total = fold_mb_nbc_reduce(sp.Integer(1), d03, (c2, c3, c4, c5), init_m=(2, 1, 2, 3, 2, 1, 2))
print(f"Entry (03, 89) reduced to {len(nbc)} canonical terms in {total:.4f}s")

# Class II: Split-Prime Galois-NBC for Quadratic Roots
s = sp.Symbol("s")
d1, d2, d3 = 3*s**2 + 5*s + 7, s**2 - 6*s + 1, 2*s - 3
res_galois = quadratic_splitprime_galois_pfd(s**7 + 4*s**3 - 9*s + 2, [d1, d2, d3], s, init_m=(2, 2, 1))
print("Galois PFD terms:", len(res_galois["terms"]), "Primes:", res_galois["primes_used"])
```

### B. Hardware Multiplier Formal Verification (Phase 2)

```python
from fold_mb import build_multiplier_netlist, verify_arithmetic_circuit_dag

# Construct a 64-bit Wallace-tree multiplier gate netlist (24,064 gates)
gates, a_bits, b_bits, z_bits = build_multiplier_netlist(64, arch="wallace", inject_bug=False)

# Verify bug-free equivalence in 0.87s via FOLD reverse topological gate-cone peeling
res = verify_arithmetic_circuit_dag(gates, a_bits, b_bits, z_bits)
assert res["proven"] is True
print(f"64-bit Wallace Multiplier ({res['n_gates']} gates) verified in {res['t_total']:.4f}s!")
```

### C. 0D Systems & Robotics Inverse Kinematics (Phase 2)

```python
import sympy as sp
from fold_mb import fold_solve_0d, count_real_roots_hermite, bkk_root_bound

x, y = sp.symbols("x y")
polys = [x**2 + y**2 - 5, x*y - 2]

# Solve via Macaulay action matrices (0 Gröbner bases) and verify real roots via Hermite form
mv = bkk_root_bound(polys, (x, y))
sol = fold_solve_0d(polys, (x, y), real_only=True)
herm = count_real_roots_hermite(sol["action_matrices"], sol["basis"], (x, y))
print(f"BKK bound: {mv} | Roots found: {sol['n_roots']} | Exact real roots: {herm['distinct_real_roots']}")
```

---

## Citation & Preprint

```bibtex
@article{kumbham2026fold,
  title   = {Unified Gr{\"o}bner-Free Multi-Loop Reduction via Finite Orbit-Lattice Decomposition: Matroid $\mathcal{NBC}$, Algebraic-Matroid Lifts, Blueprint C Rank-Orbit Syzygies, and Tropical Lee--Pomeransky Expansions},
  author  = {Kumbham, Manish},
  journal = {arXiv preprint / Zenodo},
  year    = {2026},
  doi     = {10.5281/zenodo.18021021}
}
```

**License:** MIT License.


