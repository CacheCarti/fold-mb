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

## Head-to-Head Benchmarks against Compiled SOTA Tools (GCP)

Benchmarked on identical cloud hardware on Google Cloud Platform (`c2-standard-8`, Intel Xeon 3.10 GHz, 8 vCPUs, 32 GB RAM, Ubuntu 22.04 LTS). Raw structured timings are recorded in [`benchmarks/results_gcp.json`](benchmarks/results_gcp.json).

| Benchmark / Problem Topology | SOTA Tool (C/C++/FORM) | `fold-mb` v1.2.0 | Speedup / Outcome |
| :--- | :--- | :--- | :--- |
| **29-Hyperplane LHC Sector** ($r=6, M=29$)<br>*(Heller–von Manteuffel / de Korte & Yu 2026)* | `Singular 4.2.1` (`slimgb`): $>60\,\text{s}$<br>`Macaulay2 1.19.1` (`gb`): $>60\,\text{s}$ | **0.2661 s**<br>*(Pass 1: 0.082 s, Pass 2: 0.132 s)* | **$> 225\times$ faster**<br>38 canonical $\text{NBC}$ terms, residual $=0$ |
| **Double-Pentagon IBP Entry (3, 89)**<br>*(7 hyperplanes, powers $\le 3$, Bendle et al. 2020)* | `LinApart3` (Cache branch): $5.66\,\text{s}$<br>`LinApart3` (Det branch): $25.99\,\text{s}$<br>*(compiled `tform -w8`, FORM 5.0)* | **0.2998 s**<br>*(Pass 1: 0.282 s, Pass 2: 0.014 s)* | **$18.8\times$ faster** vs cache<br>**$86.7\times$ faster** vs det branch |
| **Double-Pentagon IBP Entry (17, 27)**<br>*(2 hyperplanes, simple multiplicity)* | `LinApart3` (`tform -w8`): $0.03\,\text{s}$ | **0.0235 s** | Exact roundtrip verified |
| **2-Loop Planar Double Box Cut Syzygies**<br>*($n=9$ Baikov variables, 7-propagator cut)* | `Singular 4.2.1` (`syz(I)` module): $>120\,\text{s}$<br>*(RAM exploded to $>752\,\text{MB}$)* | **9.086 s** (syzygies)<br>**2.502 s** (Laporta) | **$> 10.3\times$ faster**<br>Discovered 2 masters; RAM $<85\,\text{MB}$ |
| **1-Loop Bubble Minkowski Threshold**<br>*($s=10 > 4m^2 = 4$, contour deformation)* | `pySecDec 1.6.6` (C++ QMC): $33.73\,\text{s}$<br>*(33.17 s build + 0.20 s QMC, $1.62\times 10^6$ pts)* | **0.0003 s**<br>*(exact residue continuation)* | **$> 650\times$ faster** per point<br>**$> 110,000\times$ faster** cold start |

