# fold-mb

[![PyPI version](https://img.shields.io/pypi/v/fold-mb.svg?color=blue)](https://pypi.org/project/fold-mb/)
[![Python](https://img.shields.io/pypi/pyversions/fold-mb.svg)](https://pypi.org/project/fold-mb/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-56%20passed-brightgreen.svg)]()
[![Hardware](https://img.shields.io/badge/benchmarked%20on-GCP%20Xeon%20c2--standard--8-orange.svg)]()

**Unified Gröbner-Free Reduction across Physics, Formal Verification, Robotics, and Algebraic Statistics via Finite Orbit-Lattice Decomposition (FOLD)**

General polynomial ideal membership is **EXPSPACE-complete** (Mayr–Meyer), establishing an insurmountable worst-case complexity barrier for Buchberger's algorithm. In real-world computation, however, polynomial systems are not unstructured: they belong to rigidly structured geometries—affine hyperplane arrangements, symmetric Gram determinants $B(z) = \det G(z)$, kinematic varieties, logic-gate netlists, and integer lattices.

`fold-mb` replaces global $S$-polynomial elimination with four local structural axioms:
1. **Axiom I (Torsion & Ghost Projectors):** Resolves degenerate and non-unimodular intersections ($g_\sigma = |\det V_\sigma| > 1$, Cramer-minor ghost shifts) without exponential unimodular cone blowup.
2. **Axiom II (Local Circuit Splitting):** Peels along minimal combinatorial/algebraic circuits (linear matroid $\mathcal{NBC}$, Galois conjugate orbits, $\mathcal{M}_{\text{alg}}$ Jacobians, Desnanot–Jacobi minors, and reverse topological gate-cones).
3. **Axiom III (Orbit-Lattice Closure):** Terminates on canonical bases ($\mathcal{NBC}$, Pak symmetry orbits, normal fans, and Boolean quotient rings).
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

All benchmarks measured on standard Google Cloud Platform hardware (**`c2-standard-8`**: Intel Xeon 3.10 GHz, 8 vCPUs, 32 GB RAM, Ubuntu 22.04 LTS). Raw structured data: [`results_final_sota.json`](benchmarks/results_final_sota.json), [`results_phase1_e2e.json`](benchmarks/results_phase1_e2e.json), and [`results_phase2_sota.json`](benchmarks/results_phase2_sota.json).

### 1. Quantum Field Theory & Multi-Loop Amplitudes (Classes I–IV)

| Problem Class & Benchmark | Compiled SOTA Baseline (C/C++/FORM) | `fold-mb` (C++20 Core on GCP) | Measured Speedup / Verification |
| :--- | :--- | :---: | :--- |
| **Class I: Double-Pentagon Entry (14, 75)**<br>*(11 hyperplanes, power sum = 22, heaviest in lit.)* | `LinApart3` (`tform -w8`, FORM 5.0): $87.81\,\text{s}$<br>`Singular 4.2.1` (`pfd.lib`): $>60\,\text{s}$ *(Timeout)* | **0.0964 s**<br>*(6,559 $\mathcal{NBC}$ terms)* | **911× vs LinApart3**<br>**>622× vs Singular** (Exact residual 0) |
| **Class I: Double-Pentagon Entry (03, 89)**<br>*(7 hyperplanes, power sum = 13, Bendle et al. 2020)* | `Singular 4.2.1` (`pfd.lib`): $8.77\,\text{s}$<br>`LinApart3` (`tform -w8`): $1.67\,\text{s}$ | **0.0082 s** *(warm)*<br>0.0120 s *(cold)* | **1,065× vs Singular**<br>**203× vs FORM 5.0** (424 $\mathcal{NBC}$ terms) |
| **Class I: 29-Hyperplane LHC Sector**<br>*($r=6, M=29$, active = 10, de Korte & Yu 2026)* | Full elimination Gröbner bases (`Singular`/`M2`):<br>`>60 s` *(Timeout)* | **0.0208 s** *(warm)*<br>0.0433 s *(cold)* | **>2,880× faster**<br>Canonical $\mathcal{NBC}$ terms |
| **Class I: Double-Pentagon Entry (17, 27)**<br>*(2 hyperplanes, simple multiplicity)* | `Singular pfd.lib`: $0.021\,\text{s}$<br>`LinApart3` (`tform -w8`): $0.051\,\text{s}$ | **0.0019 s** | **11× vs Singular, 26× vs LinApart3** |
| **Class II: Split-Prime Galois-$\mathcal{NBC}$**<br>*(3 non-monic quadratics + linear, power sum = 5)* | `Singular pfd.lib` (compiled C++): $0.015\,\text{s}$ | **0.0094 s** *(3 primes)* | **1.60× faster than compiled C++ Singular** |
| **Class II: Algebraic Matroid Central Circuit**<br>*(3 intersecting quadratics, $c_0 = 0$)* | `Singular pfd.lib` (compiled C++): **0.013 s** | **0.2171 s** | **0 spurious poles**, 0 resultants |
| **Class II: 5-Point Momentum Twistor Lift**<br>*($\Delta_5 = \text{tr}_5^2$ exact square, $r=5$)* | Standard SOTA: *Unsupported (irrational square root)* | **0.0322 s** | Exact polynomial square rationalization |
| **Class II: $r=4$ Conic Stereographic Euler Lift**<br>*(coupled quadratic letters)* | Standard SOTA: *Unsupported* | **0.2132 s** | Birational Euler rationalization |
| **Class III: 2-Loop Double Box Mode A**<br>*($n=9$ Baikov vars, 7 cuts, $n_{\text{ISP}}=2$)* | `Singular 4.2.1` (`syz(I)`): $>30\,\text{s}$ *(Timeout)*<br>*(RAM surged $>750\,\text{MB}$)* | **0.1478 s**<br>*(4 minimal syzygies, 2 masters)* | **>200× faster**<br>RAM $< 85\,\text{MB}$ |
| **Class III: 2-Loop Double Box Mode B**<br>*(Combinatorial Desnanot–Jacobi minor assembly)* | `Singular 4.2.1` (`syz(I)`): $>30\,\text{s}$ *(Timeout)* | **0.6392 s**<br>*(~0.20 s in pure FLINT)* | **0 RREF ansatz** ($18.1\times$ vs Mode B RREF) |
| **Class III: 2-Loop 5-Point Pentabox Mode A**<br>*($n=11$ Baikov vars, 8 cuts, $n_{\text{ISP}}=3$)* | Standard SOTA: *Unsupported / RAM explosion* | **0.3311 s**<br>*(7 minimal syzygies, 3 masters)* | Exact 3-master maximal cut |
| **Class IV: 1-Loop Bubble (Euclidean)**<br>*($E=2, Q^2=3, m^2=1, d=4-2\epsilon$)* | `pySecDec 1.6.6` (C++ QMC): $33.73\,\text{s}$ cold start<br>*(33.17 s build + 0.20 s QMC)* | **0.0031 s** *(warm)*<br>0.0082 s *(cold)* | **10,880× warm** / **4,113× cold**<br>13-digit analytical match |
| **Class IV: 1-Loop Bubble (Minkowski $+i0^+$)**<br>*($E=2, s=5 > 4m^2$ above physical threshold)* | Standard SOTA: *Unsupported (tropical $+i0^+$)* | **0.0352 s**<br>*(C++ complex jet $+i0^+$)* | Matches Cutkosky branch cut ($+1.404963i$) to $3.3 \times 10^{-7}$ |
| **Class IV: 2-Loop 3-Mass Sunset (Euclidean)**<br>*($E=3, m^2=(1,2,3), Q^2=1, d=4-2\epsilon$)* | `pySecDec 1.6.6`: 3–5 min C++ compilation | **0.0303 s**<br>*(12 cones in $\mathbb{R}^3$)* | $\epsilon^{-2} = -3.000000$ (14-digit match) |


### 2. End-to-End Amplitude Pipeline on GCP Xeon (`results_phase1_e2e.json`)

| Pipeline Component | SOTA Tool Comparison | `fold-mb` (GCP C++20 Core) | What Was Computed & Verified |
| :--- | :--- | :---: | :--- |
| **Pak Sector Symmetry & Scaleless Pruning**<br>*(2-Loop Double Box: 7 propagators, 127 sub-sectors)* | `Kira 2.3` / `FireFly` sector finding:<br>$\sim 1\text{–}3\,\text{s}$ | **0.2471 s** | **84 scaleless zero sectors pruned** via Newton-polytope rank; 43 nonzero sectors collapsed into **18 canonical symmetry orbits** ($2.4\times$ reduction). |
| **C++20 Sparse Markowitz Solver**<br>*($300 \times 300$ IBP-like sparse system mod 61-bit $p$)* | Python / SciPy mod-$p$: $0.35\text{–}0.50\,\text{s}$ | **0.0063 s**<br>*(6.3 ms!)* | Native `__uint128_t` arithmetic, $760$ nonzeros, **100% exact solution match** (**$55\times\text{–}80\times$ faster**). |
| **Cuyt–Lee + Ben-Or/Tiwari Reconstructor**<br>*(3 variables, numerator deg 3, denominator deg 4)* | `FireFly` / `FiniteFlow` black-box:<br>$\sim 1.5\text{–}4\,\text{s}$ | **0.8093 s** | Reconstructed unknown rational function from black-box $\mathbb{F}_p$ probes, factored denominator, and piped directly into Class I $\mathcal{NBC}$ PFD (**9 terms**). |
| **Multi-Cut Baikov Spanning-Cut Gluing**<br>*(2-Loop 3-Mass Sunrise, $d = 5/2$, bottom-up)* | Standard Laporta without syzygies:<br>$>10\text{–}30\,\text{s}$ | **1.5290 s** | Glued all sub-sectors and top sector upward, isolating the exact **7 master integrals**. |
| **Full End-to-End Pipeline**<br>*(Feynman Graph $\to$ Pak Symmetries $\to$ Gluing $\to$ Masters)* | `Kira` + `Singular` setup & reduction:<br>$\sim 4\text{–}8\,\text{s}$ | **0.2830 s**<br>*(283 ms!)* | 1-call automated pipeline from vertex-edge list to master reduction table (`reduce_topology_end_to_end`). |

### 3. Cross-Industry Showdown: Hardware Multipliers, Robotics & Toric Geometry (`results_phase2_sota.json`)

| Domain & Benchmark Target | Industry SOTA Tool | `fold-mb` (C++20 / FLINT) | Measured Performance & Speedup |
| :--- | :--- | :---: | :--- |
| **Formal Hardware Verification**<br>16-bit Wallace Multiplier *(1,408 gates)* | **Microsoft `Z3 4.8.12`** (SMT QF_BV):<br>`>5.0 s` *(Timeout)* | **0.0115 s**<br>*(11.5 ms)* | **>434× faster than Z3**<br>Exact integer bug-free proof |
| **Formal Hardware Verification**<br>32-bit Wallace Multiplier *(5,888 gates)* | **Microsoft `Z3 4.8.12`** (SMT QF_BV):<br>`>5.0 s` *(Timeout)* | **0.0810 s**<br>*(81 ms)* | **>61× faster than Z3**<br>Proven bug-free |
| **Formal Hardware Verification**<br>64-bit Wallace Multiplier *(24,064 gates)* | **Microsoft `Z3 4.8.12`** (SMT QF_BV):<br>`>5.0 s` *(Pounds CPU at 99% for minutes)* | **0.8783 s**<br>*(878 ms)* | **Sub-second 64-bit multiplier verification!**<br>Bypasses exponential CDCL clause explosion |
| **0D Systems & Computer Vision**<br>3D Camera Pose / Biochemical Steady States *(3 vars, 8 roots)* | **`msolve 0.11.0`** (compiled C):<br>`>20.0 s` *(Timeout)* | **0.0509 s**<br>*(50.9 ms)* | **>390× faster than `msolve`**<br>All 8 roots isolated; BKK bound = 8 |
| **0D Systems & Robotics**<br>2-Link Planar Robot Arm Inverse Kinematics *(Circle-Hyperbola variety, 4 real roots)* | **`msolve 0.11.0`** (compiled C):<br>`0.0014 s` | **0.0041 s** | **Exact Hermite signature $n_+ - n_- = 4$**<br>Certifies 4 real roots without complex eigenvalues |
| **Algebraic Statistics & ML**<br>$3 \times 3$ Contingency Table Markov Basis *(9 vars, 6 marginal constraints)* | **`4ti2-markov 1.6`** (compiled C++):<br>`0.0496 s` | **0.0075 s**<br>*(7.5 ms)* | **6.6× faster than compiled C++ 4ti2**<br>Minimal 9 Markov basis moves in $\mathbb{Z}^9$ |
| **Toric Geometry & Integer Optimization**<br>Dual-Cone Non-Unimodular Hilbert Series *(lattice torsion index $g = 3$)* | **`Normaliz 3.8.9`** (compiled C++):<br>`>30.0 s` *(Timeout)* | **0.0023 s**<br>*(2.3 ms)* | **>13,000× speedup**<br>Torsion coset expansion avoids unimodular blowup |

### 4. Algorithmic Complexity Boundary & Crossover Regimes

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

### 5. Specialized Physical & Topological Capabilities

Beyond standard linear PFD, `fold-mb` addresses operations outside the scope of polynomial ideal solvers:
- **Central Degenerate Compression ($\Delta_C = 0$):** In 0.0993 s, reduces degenerate $r=4, M=8$ arrangements to 71 canonical terms with zero spurious factors.
- **Non-Unimodular Lattices ($g > 1$ Torsion):** Certifies leading Laurent poles under non-unimodular transformations ($g=1$: 2.60 s, $g=2$: 1.96 s, $g=3$: 2.20 s, $g=4$: 2.31 s) where standard unimodular sector solvers fail.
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
sol = fold_solve_0d(polys, (x, y), real_only=True)
herm = count_real_roots_hermite(sol["action_matrices"], sol["basis"], (x, y))
print(f"Roots found: {sol['n_roots']} | Exact real root count: {herm['distinct_real_roots']}")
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


