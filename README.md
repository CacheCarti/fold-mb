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
