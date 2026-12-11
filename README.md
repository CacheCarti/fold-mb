# fold-mb

**Gröbner-Free Multi-Loop Mellin-Barnes Integral Reduction and Ghost-Regulated $\epsilon$-Expansion via Finite Orbit-Lattice Decomposition**

`fold-mb` implements the FOLD-MB reduction framework for multi-loop Feynman integrals in Mellin-Barnes (MB) representations:
1. **No-Broken-Circuit ($\mathrm{NBC}$) Partial-Fraction Decomposition (`fold_mb.nbc_pfd`):** Peels overlapping contiguous $\Gamma$-shift denominators onto an independent $\mathrm{NBC}$ matroid basis without introducing reciprocal ideal variables or running Buchberger's Gröbner-basis algorithm.
2. **Coupled Master-Integral Solver (`fold_mb.laporta`):** Generates shift identities via $\mathrm{NBC}$ circuit peeling and solves the sparse rational system over $\mathbb{Q}(d, m_1^2, \dots)$ using fraction-free `DomainMatrix` elimination.
3. **Ghost-Regulated $\epsilon \to 0$ Pinch Resolution (`fold_mb.epsilon`):** Resolves colliding $\Gamma$-poles in arbitrary dimension $r$ via analytic ghost-regulator perturbations, roots-of-unity torsion projectors for non-unimodular simplices ($|\det \mathbf{N}_I| > 1$), and exact Laurent expansion around $\epsilon = 0$.

## Installation

```bash
pip install -e ".[dev]"
# Optional C-level polynomial GCD acceleration via FLINT:
pip install -e ".[fast,dev]"
```

## Verification & Benchmarks

```bash
pytest -v
python benchmarks/run_benchmarks.py
```
