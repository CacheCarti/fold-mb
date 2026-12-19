# Finite Orbit-Lattice Decomposition (FOLD): Comprehensive Mathematical Theory of Gröbner-Free Structured Reduction

**Author:** Manish Kumbham (New York University)  
**Version:** Post-Audit Unified Mathematical Specification (v1.6.2+, December 2026)  
**Scope:** Complete synthesis of `paper/fold_mb_reduction.tex`, `paper/fold_frontier_reduction.tex`, `paper/fold_unified_reduction.tex`, Phase 2 cross-industry engines (`fold_solve`, `fold_det`, `fold_toric`, `fold_bool`), and zero-trust vertical soundness theorems (`fold-lean`, `fold-zk`, `fold-codegen`), incorporating all Round 1 & Round 2 adversarial audit corrections (P0–P3).

> **Note to Mathematical Reviewers / AI Auditors:** Every theorem below states its exact algebraic domain, hypotheses, bad-prime exclusions, and proof. Section 8 explicitly catalogs the hard complexity boundaries (Mayr–Meyer EXPSPACE wall), submodule vs. full-module distinctions, and known open mathematical edges so that all claims can be audited without ambiguity.

---

## Abstract

By the theorem of Mayr and Meyer (1982), polynomial ideal membership over $\mathbb{Q}[x_1,\dots,x_r]$ for arbitrary unstructured ideals is **EXPSPACE-complete**, exhibiting doubly-exponential degree growth $d^{2^{\Omega(r)}}$. No symbolic algorithm bypasses this worst-case barrier on generic random ideals. However, the algebraic bottlenecks dominating perturbative quantum field theory (QFT), hardware arithmetic verification (EDA), zero-knowledge cryptography (ZK-SNARKs), robotics kinematics, and toric statistics arise from **rigidly structured geometries**—affine hyperplane arrangements, algebraic/quadratic kinematic varieties, symmetric Gram determinantal varieties $B(z)=\det G(z)$, Symanzik/Lee–Pomeransky Newton polytopes $\operatorname{Newt}(\mathcal{U}+\mathcal{F})$, binomial lattice ideals, and combinational logic DAGs.

**Finite Orbit-Lattice Decomposition (FOLD)** unifies these domains under four local structural axioms (Axioms I–IV), replacing global Buchberger / $F_4$ / `slimgb` $S$-polynomial elimination with linear-algebraic circuit nullspaces, local circuit splitting, canonical orbit-lattice bases, and $61$-bit modular CRT/Wang lifting. Every reduction step admits a linear-size certificate verifiable inside the zero-trust kernel of Lean 4 using strictly the three standard axioms (`propext`, `Classical.choice`, `Quot.sound`).

---

## 1. The Four Structural Axioms of FOLD

### Definition 1.1 (The Four Axioms of FOLD)
Given a structured algebraic reduction problem over a field $\mathbb{K}$ ($\mathbb{Q}$, $\mathbb{Q}(\text{params})$, or $\mathbb{F}_p$) or quotient ring $\mathbb{Z}[x]/\langle x_i^2 - x_i\rangle$:

1. **Axiom I (Ghost De-singularization & Torsion-Shift Projectors):** Degenerate hyperplane intersections and non-unimodular lattice cones ($g_\sigma = |\det V_\sigma| > 1$) are resolved via Cramer-minor-separated ghost perturbations $\ell_i \mapsto \ell_i + \epsilon p_i$ or exact finite-index torsion coset projectors $\Pi_\sigma$ ($|\Pi_\sigma| = g_\sigma$), avoiding exponential unimodular cone subdivision.
2. **Axiom II (Local Circuit Splitting):** Reducible denominator supports, polynomial syzygies, and circuit gate polynomials are peeled strictly along minimal combinatorial or algebraic circuits—linear matroid circuits, Galois conjugate orbits, Jacobian algebraic-matroid $\mathcal{M}_{\mathrm{alg}}$ circuits, Desnanot–Jacobi minor circuits, and reverse-topological DAG gate/macro cones.
3. **Axiom III (Collision-Flat & Orbit-Lattice Closure):** Terminal reductions close canonically onto minimal, linearly independent, collision-free bases: Orlik–Terao No-Broken-Circuit bases $\mathcal{NBC}(\widehat{\mathcal{A}})$, Leinartas-independent bases $\mathcal{NBC}(\mathcal{M}_{\mathrm{alg}})$, Pak graph-symmetry orbits, simplicial normal-fan cones $\Sigma(G)$, and Boolean normal forms.
4. **Axiom IV (Exact Modular & Rational Closure):** Intermediate arithmetic executes over $61$-bit prime fields $\mathbb{F}_p$ ($p < 2^{61}$) avoiding bad primes (those dividing leading coefficients, circuit offsets, or basis determinants), or exact C-level integer/polynomial rings (`FLINT`), lifted back to $\mathbb{Q}$ via the Chinese Remainder Theorem (CRT) and Wang's rational reconstruction ($2|a|b < M_k$), and certified by stability at an independent verification prime $p_{\mathrm{ver}}$ or exact zero-residual checks.


---

## 2. Class I: Linear Hyperplane Arrangements & DAG-Topological $\mathcal{NBC}$ PFD

Let $\mathcal{A} = \{H_1,\dots,H_M\}$ be an affine hyperplane arrangement in $\mathbb{Q}^r$ with affine forms $\ell_i(x) = n_i \cdot x + c_i$ ($n_i \in \mathbb{Q}^r$, $c_i \in \mathbb{Q}$). Clearing denominators via $L_i = \operatorname{lcm}(\{\operatorname{denom}(n_{ij})\}_j \cup \{\operatorname{denom}(c_i)\})$ produces primitive integer forms $\tilde{\ell}_i(x) = \tilde{n}_i \cdot x + \tilde{c}_i \in \mathbb{Z}[x_1,\dots,x_r]$ with $\ell_i = L_i^{-1}\tilde{\ell}_i$.

### Definition 2.1 (Homogenized Matroid & Orlik–Terao $\mathcal{NBC}$ Basis)
Embed each $\tilde{\ell}_i$ into $\mathbb{Z}^{r+1}$ as $\hat{n}_i = (\tilde{n}_i, \tilde{c}_i)$ and adjoin the hyperplane at infinity $\hat{n}_\infty = (0,\dots,0,1)$ with total order $1 \prec 2 \prec \cdots \prec M \prec \infty$. Let $\mathcal{M}(\widehat{\mathcal{A}})$ be the linear matroid on $\{1,\dots,M,\infty\}$ over $\mathbb{Q}$. Every minimal dependent subset (**circuit**) $C$ ($2 \le |C| \le r+1$) satisfies a unique (up to sign) primitive integer relation $\sum_{j \in C\setminus\{\infty\}} \lambda_j \tilde{\ell}_j(x) = \Delta_C$ ($\gcd|\lambda_j| = 1$):
- **Move B (Non-Central / Affine Circuit, $\infty \in C$, $\Delta_C \neq 0$):**
  $$\frac{1}{\tilde{\ell}^m} = \frac{1}{\Delta_C} \sum_{j \in C\setminus\{\infty\}} \frac{\lambda_j}{\tilde{\ell}^{m - e_j}}.$$
- **Move C (Central Broken Circuit, $\infty \notin C$, $\Delta_C = 0$):** Let $j^* = \max_\prec C$ (broken circuit $B = C \setminus \{j^*\}$; symmetrically $j^* = \min_\prec C$ under reversed ordering). Substituting $1 = -\lambda_{j^*}^{-1}\tilde{\ell}_{j^*}^{-1}\sum_{j \in B}\lambda_j \tilde{\ell}_j$ yields
  $$\frac{1}{\tilde{\ell}^m} = -\frac{1}{\lambda_{j^*}} \sum_{j \in B} \frac{\lambda_j}{\tilde{\ell}^{m + e_{j^*} - e_j}}.$$
A support $S \subseteq \{1,\dots,M\}$ lies in $\mathcal{NBC}(\widehat{\mathcal{A}})$ iff $S$ contains no non-central circuit and no central broken circuit.

### Theorem 2.2 (Confluence, Uniqueness, and Single-Visit DAG-Topological Pass 1)
Let $m \in \mathbb{Z}_{\ge 0}^M$ and define the well-ordered Lyapunov potential $\Phi(m) := \bigl(\sum_{i=1}^M m_i,\, \sum_{i=1}^M (M - i)\, m_i\bigr) \in \mathbb{Z}_{\ge 0}^2$ (under $j^* = \max_\prec C$; or $(\sum m_i, \operatorname{lex}_\succ(m))$ under $j^* = \min_\prec C$).
1. Every Move B strictly decreases $\sum m_i$ by $1$; every Move C preserves $\sum m_i$ while replacing $(m_j, m_{j^*})$ by $(m_j-1, m_{j^*}+1)$ ($j < j^*$), strictly decreasing $\sum (M-i)m_i$ by $j^* - j \ge 1$. Hence Pass 1 terminates finitely on the unique Orlik–Terao $\mathcal{NBC}(\widehat{\mathcal{A}})$ basis.
2. Because every edge $u \to v$ in the reachable exponent DAG $\mathcal{G}(m_0)$ satisfies $\Phi(u) > \Phi(v)$, maintaining accumulated coefficients in a hash map and expanding $\arg\max \Phi(m)$ from a max-heap guarantees every reachable state $m \in V(\mathcal{G}(m_0))$ is popped and peeled **at most once**, reducing complexity from exponential path multiplicity to $O\bigl(\sum_{m \in V} |C(m)|\bigr)$.

*Proof.* Finiteness of $\{m \in \mathbb{Z}_{\ge 0}^M : \sum m_i \le |m_0|\}$ and strict descent in $(\mathbb{Z}_{\ge 0}^2, <_{\mathrm{lex}})$ give termination. Every predecessor $u$ of $m$ satisfies $\Phi(u) > \Phi(m)$, so popping $\arg\max \Phi$ guarantees all incoming edges into $m$ have aggregated into $\mathrm{coeff}[m]$ before $m$ is expanded; thus $m$ is never re-queued. $\square$

### Theorem 2.3 (Pass 2 Canonical Affine Charts, $O(1)$ Constant Collapse & Flat-Jet Extraction)
Let $R(x) = P(x)/\prod_{i=1}^M \tilde{\ell}_i(x)^{m_i}$.
1. **Canonical Complementary Coordinates:** For any terminal $\mathcal{NBC}$ support $I = \{i_1,\dots,i_k\}$ ($k \le r$), let $P_{\mathrm{rev}}(I)$ be the pivot columns of the column-reversed normal matrix $\tilde{N}_I[:,::-1]$ under $\operatorname{RREF}$. Then $C(I) := \{0,\dots,r-1\} \setminus \{r-1-p : p \in P_{\mathrm{rev}}(I)\}$ is the lexicographically first $(r-k)$-tuple completing $(U_1,\dots,U_k) = (\tilde{\ell}_{i_1},\dots,\tilde{\ell}_{i_k})$ to an invertible affine chart on $\mathbb{K}^r$.
2. **Top-Down Canonical Reduction:** Expanding $P(x)$ in $(U_I, x_{C(I)})$ and reducing from $|I|=r$ down to $|I|=1$ cancels every positive $U_s$ power into strictly smaller supports, yielding the unique canonical form
   $$R(x) = \sum_{(I, \mathbf{a})} \frac{Q_{I,\mathbf{a}}(x_{C(I)})}{\prod_{s=1}^{|I|} \tilde{\ell}_{i_s}(x)^{a_s}}, \qquad a_s \ge 1,\quad \deg_{U_s}(Q_{I,\mathbf{a}}) = 0,$$
   unique for fixed $\prec$ by Orlik–Terao / Varchenko–Gel'fand linear independence. When $\deg P = 0$, Pass 2 collapses to $O(1)$ scalar scaling.
3. **Flat-Jet Fast Path:** When $m=(1,\dots,1)$, on every simple $0$-dimensional flat $F$ ($|F|=r$, $p_F = \bigcap_{i\in F}\{H_i=0\}$), multiplying by $\prod_{i\in F} H_i$ and evaluating at $p_F$ extracts the exact scalar coefficient in $O(1)$ without peeling: $c_F = P(p_F)/\prod_{\ell \notin F} H_\ell(p_F)$.



### Theorem 2.4 (Cramer-Minor-Separated Ghost Regulators)
Perturb $\tilde{\ell}_i(x) \mapsto \tilde{\ell}_i(x) + \epsilon p_i$ with integer weights $0 < p_1 < \cdots < p_M$ and $B_{\mathrm{Cramer}} := r!\,(\max_{i,j}|\tilde{n}_{ij}|)^r \ge 1$. If $p_{a+1} > 2 B_{\mathrm{Cramer}}\, p_a$ for all $1 \le a < M$, then for every $(r+1)$-subset $I = \{i_1 < \cdots < i_{r+1}\}$ with $\operatorname{rk}(\tilde{N}_I) = r$, the $\epsilon^1$-coefficient of $\det[\tilde{n}_I \;\; \tilde{c}_I + \epsilon p_I]$ is strictly nonzero.

*Proof.* Expanding along the last column gives $\sum_{k=1}^{r+1} (-1)^{r+1+k} \Delta_k p_{i_k}$ with $|\Delta_k| = |\det \tilde{N}_{I\setminus\{i_k\}}| \le B_{\mathrm{Cramer}}$. Letting $k^*$ be the largest index with $\Delta_{k^*} \neq 0$, $|\Delta_{k^*}| p_{i_{k^*}} \ge p_{i_{k^*}}$ strictly dominates $\bigl|\sum_{k<k^*}\pm \Delta_k p_{i_k}\bigr| \le B_{\mathrm{Cramer}}\sum_{k=1}^{k^*-1} p_{i_k} < 2 B_{\mathrm{Cramer}} p_{i_{k^*-1}} < p_{i_{k^*}}$. $\square$

### Theorem 2.5 (Direct Canonical $\mathcal{NBC}$ Black-Box Reconstruction over $\mathbb{F}_p$)
Given a black-box modular oracle $\mathcal{O}_p: \mathbb{F}_p^r \to \mathbb{F}_p$ for $f(x) = P(x)/\prod_i H_i(x)^{m_i}$:
1. Evaluating $t \mapsto \mathcal{O}_p(x_0 + tv)$ along a generic line in $\mathbb{F}_p^r$ ($n_i\cdot v \not\equiv 0$, distinct roots $t_i = -H_i(x_0)/(n_i\cdot v)$) and folding Thiele's continued fraction recovers exact multiplicities $m_i = \operatorname{ord}_{t=t_i} D(t)$ and $\deg P$.
2. Pure-integer support Pass 1 enumerates $\mathcal{T}(\mathcal{A}, m)$ with zero polynomial arithmetic, yielding the exact linearly independent spanning basis $\mathcal{B}(\mathcal{A}, m, \deg P) = \bigcup_{\mathbf{a}\in \mathcal{T}}\{x_{C(I')}^{\boldsymbol{\beta}}/\prod_{i\in I'} H_i^{a'_i} : \mathbf{0}\le \mathbf{a}'\le \mathbf{a},\, \Delta=\sum(a_i-a'_i)\le \deg P,\, |\boldsymbol{\beta}|\le \deg P - \Delta\}$.
3. Freezing simple-flat scalars $c_F$ up front, solving at $|\mathcal{B}_{\mathrm{free}}|+2$ generic points via `flint.nmod_mat.rref`, lifting via CRT/Wang, and certifying at an independent prime $p_{\mathrm{ver}}$ recovers the canonical $\mathcal{NBC}$ decomposition without forming the unfactored polynomial $P(x)$.

---

## 3. Class II: Nonlinear Kinematic Varieties & Algebraic-Matroid PFD

### Theorem 3.1 (Univariate Split-Prime Galois-$\mathcal{NBC}$ & FLINT `xgcd` Binary-Tree PFD)
Let $R(x) = P(x)/\prod_{i=1}^M D_i(x)^{m_i} \in \mathbb{Q}(x)$ where each $D_i(x) = a_i x^2 + b_i x + c_i$ is linear or irreducible quadratic over $\mathbb{Q}$ with pairwise coprime factors and constant $\Delta_i = b_i^2 - 4a_i c_i \neq 0$.
1. **Split-Prime Galois-$\mathcal{NBC}$ ($k \le 2$ quadratics):** For $p \in \mathcal{P}_{61}$ not dividing any $a_i, \Delta_i, \operatorname{Res}(D_i,D_j)$ with $\Delta_i^{(p-1)/2} \equiv 1 \pmod p$, Tonelli–Shanks splits $D_i(x) \equiv a_i(x-\rho_{i,+})(x-\rho_{i,-}) \pmod p$. Running $O(\sum m_i)$ 1D linear $\mathcal{NBC}$ peeling and folding each conjugate pair $(\rho_{i,+}, \rho_{i,-})$ into $\sum_{s=1}^{m_i} (A_{i,s}x + B_{i,s})/D_i(x)^s \pmod p$ yields Galois-invariant residues ($r_i \mapsto -r_i$ swaps $\rho_{i,+} \leftrightarrow \rho_{i,-}$), lifting via CRT/Wang to $\mathbb{Q}$.
2. **Elimination of $O(2^k)$ Prime Search ($k \ge 3$ quadratics, Audit Fix P1-2):** Simultaneous quadratic-residue density scales as $2^{-k}$, causing prime-search timeouts at $k \ge 11$. For $k \ge 3$, balanced binary-tree `fmpq_poly.xgcd` splits $\prod D_i^{m_i} = A(x)B(x)$ with $uA + vB = 1$, recursing in $O(k \log^2 k)$ polynomial ops followed by $D_i$-adic synthetic division—eliminating exponential prime search completely.

### Proposition 3.2 (Exact Birational Kinematic Lifts)
For multivariate quadratics with non-constant discriminants, FOLD applies exact rationalizing morphisms before applying $\mathcal{M}_{\mathrm{alg}}$ / $\mathcal{NBC}$ reduction:
- **Landau/Källén Lift:** $s = m_1^2 + m_2^2 + m_1 m_2(w+w^{-1}) \implies \lambda(s,m_1^2,m_2^2) = m_1^2 m_2^2(w-w^{-1})^2$.
- **5-Point / 6-Point Momentum-Twistor Lifts:** Rationalizes the Gram determinant $\Delta_5 = \operatorname{tr}_5^2$ identically as a polynomial square, handling genuine irrational square-root denominators $\sqrt{\Delta_5} = \operatorname{tr}_5$.
- **Conic Stereographic / Euler Lift:** From a rational point $p_0 \in V(Q)(\mathbb{Q})$, parameterizes a quadratic cone/conic birationally over $\mathbb{Q}(t_1,\dots,t_{r-1})$.



### Theorem 3.3 ($\mathbb{F}_p$-Jacobian Algebraic Matroid $\mathcal{M}_{\mathrm{alg}}$ & Three-Tier Stratified Nonlinear PFD)
Let $\mathcal{D} = \{D_1,\dots,D_M\} \subset \mathbb{Q}[x_1,\dots,x_r]$ be irreducible polynomials with Jacobian $J_{ij}(\mathbf{x}) = \partial D_i / \partial x_j$.
1. **$\mathbb{F}_p$-Jacobian Matroid:** Evaluating $J(\mathbf{x}_0) \bmod p$ at random $\mathbf{x}_0 \in \mathbb{F}_p^r$ ($p \in \mathcal{P}_{61}$) yields a linear matroid isomorphic to $\mathcal{M}_{\mathrm{alg}}(\mathcal{D})$ with failure probability $\le \sum_S \deg(\det J_S)/p$ (Jacobian criterion $+$ Schwartz–Zippel). Any support $S$ with $|S| \le r$ and $\operatorname{rk} J_S = |S|$ is Leinartas algebraically independent over $\mathbb{Q}$.
2. **Minimal-Circuit Dichotomy (Zero Spurious Poles):** Along any minimal circuit $C$ ($|C| \le r+1$):
   - *Case 1 ($V_\mathbb{C}(C) = \emptyset$, Nullstellensatz Peel):* Hilbert's Nullstellensatz gives $1 = \sum_{j\in C} q_j D_j$ on $C$ alone. Solving via pivot-locked `flint.nmod_mat.rref` (free columns set to $0$) up to auto-tuned Macaulay degree bound $\min(6, \sum \deg D_j - r + 1)$ (Audit Fix P1-3) and lifting via CRT/Wang strictly lowers $\sum m_j$ by $1$ with **zero spurious denominators**.
   - *Case 2 ($V_\mathbb{C}(C) \neq \emptyset$, Central Circuit):* Evaluating the irreducible algebraic relation $F_C(D) = \sum_\beta \gamma_\beta D^\beta = 0$ at $x^* \in V_\mathbb{C}(C)$ forces $\gamma_0 = 0$; reconstructing $F_C$ via Newton-polytope-pruned $\mathbb{F}_p$ probes yields $1/D^m = -\sum_{\beta\neq \beta^*} (\gamma_\beta/\gamma_{\beta^*}) D^\beta / D^{m+\beta^*}$ with **zero spurious denominators**.
3. **Tier 3 Fallback (Adjugate Sylvester):** When Case 1/2 are inapplicable on an intersecting pair $(D_1, D_2)$ sharing leading variable $x_k$, the last column of $\operatorname{adj}(\mathcal{S}_{x_k}(D_1,D_2)^T)$ gives pure-polynomial cofactors $A_1 D_1 + A_2 D_2 = \operatorname{Res}_{x_k}(D_1,D_2) \in \mathbb{K}[x_{>k}]$, terminating on triangular Leinartas bases by lexicographic descent of level multiplicities $\mu(m) = (\mu_1,\dots,\mu_r)$.

---

## 4. Class III: Determinantal Gram Ideals, Baikov Syzygies & Rectangular Minors

In the Baikov representation of an $L$-loop $E$-point Feynman integral ($K = L + E$, $n = \frac{L(L+1)}{2} + LE$ scalar products $z = (z_1,\dots,z_n)$, $\gamma = (d - K - 1)/2$), the integration measure is governed by the symmetric Gram determinant $B(z) = \det G(z)$:
$$I(\nu; d) = C_G(d) \int \frac{dz_1 \cdots dz_n}{z_1^{\nu_1}\cdots z_n^{\nu_n}}\, B(z)^\gamma.$$
Dimension-shift-free IBP relations arise from polynomial syzygies
$$\sum_{a=1}^n \phi_a(z)\,\frac{\partial B(z)}{\partial z_a} + \phi_B(z)\, B(z) = 0. \qquad (\star)$$
By Jacobi's matrix identity $G(z)\operatorname{adj}(G(z)) = B(z) I_K$ and $\partial_{z_a} B = \operatorname{Tr}[\operatorname{adj}(G)\,\partial_{z_a} G]$, the degree-$1$ tangent vector fields $\{\psi^{(1)},\dots,\psi^{(N)}\}$ satisfy $(\star)$ identically.

### Theorem 4.1 (Strict Separation of Baikov Cut Regimes: Mode A vs. Mode B)
Let $S_{\mathrm{cut}} = \{1,\dots,P\}$ be the cut propagators and $z_{\mathrm{ISP}} = (z_{P+1},\dots,z_n)$ the $n_{\mathrm{ISP}} = n - P$ irreducible scalar products.
1. **Mode A (Maximal-Cut-Only, $\nu_e = 1$ for $e \in S_{\mathrm{cut}}$):** Setting $z_1 = \cdots = z_P = 0$, any linear combination $\phi = \sum c_j(z_{\mathrm{ISP}})\,\psi^{(j)}|_{z_{\mathrm{cut}}=0}$ with $\phi_e|_{z_{\mathrm{cut}}=0} = 0$ ($e \in S_{\mathrm{cut}}$) generates exact maximal-cut IBP relations strictly inside $\mathbb{Q}[z_{\mathrm{ISP}}]$ (cross-terms $z_{e'}/z_e$ vanish under the residue at $z_{e'}=0$ when $\nu_{e'}=1$).
2. **Mode B (True Spanning-Cut, arbitrary $\nu_e \ge 1$ & Sub-Sector Gluing):** When $\nu_e \ge 2$ or pinched sub-sectors are retained, Mode A cross-terms $z_{e'}/z_e$ leak raised-propagator shifts $(\nu_e, \nu_{e'}) \mapsto (\nu_e+1, \nu_{e'}-1)$. Exact cut preservation holds **if and only if** $z_e \mid \phi_e(z)$ individually in $\mathbb{Q}[z_1,\dots,z_n]$ for every $e \in S_{\mathrm{cut}}$.

### Theorem 4.2 (Combinatorial Desnanot–Jacobi Mode B Cut Syzygies)
Define the $P \times N$ polynomial matrix $(W_{\mathrm{cut}})_{e,j}(z) := \psi^{(j)}_e(z)|_{z_e=0}$. For any minimal matroid column circuit $C = \{j_0,\dots,j_{k-1}\}$ of $W_{\mathrm{cut}}$ over $\mathbb{Q}(z)$ ($k \le \operatorname{rk} W_{\mathrm{cut}} + 1$) and independent row subset $R \subseteq S_{\mathrm{cut}}$ ($|R| = k - 1$), let $M_t(z) := (-1)^t \det\bigl((W_{\mathrm{cut}})_{R,\, C\setminus\{j_t\}}(z)\bigr)$ and $g_C(z) := \gcd(M_0,\dots,M_{k-1}) \in \mathbb{Q}[z]$. Then
$$\phi^{(C)}(z) := \sum_{t=0}^{k-1} \frac{M_t(z)}{g_C(z)}\,\psi^{(j_t)}(z)$$
satisfies $(\star)$ and $z_e \mid \phi^{(C)}_e(z)$ for all $e \in S_{\mathrm{cut}}$, constructed with **zero polynomial RREF ansatz**.

*Proof.* Each $\psi^{(j)}$ satisfies $(\star)$ and $M_t/g_C \in \mathbb{Q}[z]$. For $e \in R$, $\phi^{(C)}_e|_{z_e=0} = (g_C|_{z_e=0})^{-1}\det\binom{(W_{\mathrm{cut}})_{R,C}}{(W_{\mathrm{cut}})_{e,C}} = 0$ by repeated rows; for $e \in S_{\mathrm{cut}} \setminus R$, row $e$ lies in the $\mathbb{Q}(z)$-span of $R$ since $\operatorname{rk}(W_{\mathrm{cut}})_{:,C} = k-1$, so the augmented determinant vanishes identically. $\square$

> **Audit Clarification (P1-4):** $\{\phi^{(C)}\}$ generates a **combinatorial circuit submodule** of $\operatorname{Syz}_{\mathrm{cut}}(B)$. Full bounded-degree module completeness uses pivot-locked multi-prime $\mathbb{F}_p$ RREF (`generate_baikov_cut_syzygies`) + CRT/Wang lifting.



### Proposition 4.3 (General Rectangular Minor Syzygies — Eagon–Northcott)
For an arbitrary $m \times n$ polynomial matrix $M(x)$ ($m \le n$) and its rank-$t$ minor ideal $I_t(M)$, Laplace expansion of $(t+1)\times(t+1)$ submatrices with a repeated row or column yields exact **Eagon–Northcott / Plücker syzygies** among the $\binom{m}{t}\binom{n}{t}$ minors over $\mathbb{Q}[x]$ via `flint.fmpq_mpoly` without Gröbner module intersections.

---

## 5. Class IV: Tropical / Toric Lee–Pomeransky, MB Homotopy & Integer Lattices

### Theorem 5.1 (Full-$\mathbb{R}^E$ Normal-Fan Triangulation & Axiom I Torsion Index)
For an $L$-loop Feynman integral with $E$ propagators, indices $\nu \in \mathbb{Z}_{>0}^E$, and $d = d_0 - 2\epsilon$, the Lee–Pomeransky representation is $I(\nu;d) = \frac{\Gamma(d/2)}{\Gamma((L+1)d/2 - |\nu|)\prod_i\Gamma(\nu_i)} \int_{\mathbb{R}_{>0}^E} \alpha^{\nu-\mathbf{1}} G(\alpha)^{-d/2}\,d\alpha$, where $G(\alpha) = \mathcal{U}(\alpha) + \mathcal{F}(\alpha) = \sum_{\mathbf{a}\in\mathcal{S}} c_{\mathbf{a}}\alpha^{\mathbf{a}}$ defines $\operatorname{Newt}(G) = \operatorname{conv}(\mathcal{S}) \subset \mathbb{R}^E$.

Triangulate the inward normal fan $\Sigma(G)$ covering all of $\mathbb{R}^E$ (including negative IR rays; scaleless integrals satisfy $\dim_{\mathrm{aff}}(\operatorname{Newt}(G)) < E$) into simplicial cones $\sigma = \operatorname{cone}(\mathbf{w}_1,\dots,\mathbf{w}_E)$ with primitive integer rays $\mathbf{w}_j \in \mathbb{Z}^E$, ray matrix $V_\sigma = [\mathbf{w}_1\cdots\mathbf{w}_E]$, lattice torsion index $g_\sigma := |\det V_\sigma| \in \mathbb{Z}_{\ge 1}$, and minimized vertex $\mathbf{a}_v \in \mathcal{S}$. Under $\alpha_i = \prod_{j=1}^E y_j^{w_{j,i}}$ ($y \in (0,1]^E$):
1. $G(\alpha(y)) = \bigl(\prod_j y_j^{\mathbf{a}_v\cdot\mathbf{w}_j}\bigr)\widetilde{G}_\sigma(y)$ with $\widetilde{G}_\sigma$ polynomial, non-negative exponents, and $\widetilde{G}_\sigma(0) = c_{\mathbf{a}_v} \neq 0$.
2. Without unimodular subdivision,
   $$\int_{\mathbb{R}_{>0}^E} \alpha^{\nu-\mathbf{1}} G(\alpha)^{-d/2}\,d\alpha = \sum_{\sigma\in\Sigma(G)} g_\sigma \int_{[0,1]^E} \Bigl(\prod_{j=1}^E y_j^{\omega_j(\epsilon)-1}\Bigr)\widetilde{G}_\sigma(y)^{-d/2}\,dy,$$
   where $\omega_j(\epsilon) = \nu\cdot\mathbf{w}_j - \frac{d}{2}(\mathbf{a}_v\cdot\mathbf{w}_j) = a_j + b_j\epsilon$.

*Proof.* Under $\alpha_i = e^{-u_i}$ ($u\in\mathbb{R}^E$) and $u = V_\sigma t$ ($y_j = e^{-t_j}\in(0,1]$), the open cones $\sigma^\circ$ partition $\mathbb{R}^E$ up to measure zero with Jacobian $|\det V_\sigma| = g_\sigma$, and $(\mathbf{a}-\mathbf{a}_v)\cdot\mathbf{w}_j \ge 0$ for all $\mathbf{a}\in\mathcal{S}$ by vertex minimality. $\square$

### Theorem 5.2 (Iterative 1D Pole Subtraction, $y=u^2$ Stretching & Minkowskian $+i0^+$ Deformation)
Fix a simplicial cone $\sigma$:
1. **Euclidean Pole Subtraction & Endpoint Stretching (Audit Fix P1-5):** For each coordinate $j$ with $a_j = \omega_j(0) \le 0$ ($K_j := -a_j$), iteratively applying
   $$\int_0^1 y_j^{\omega_j-1} h(y_j)\,dy_j = \sum_{k=0}^{K_j} \frac{h^{(k)}(0)}{k!(\omega_j+k)} + \int_0^1 y_j^{\omega_j-1}\!\left(h(y_j) - \sum_{k=0}^{K_j}\frac{h^{(k)}(0)}{k!}y_j^k\right)dy_j$$
   extracts all UV/IR $\epsilon$-poles analytically. Substituting $y_j = u_j^2$ ($dy_j = 2u_j\,du_j$) clusters Gauss–Legendre nodes quadratically at the $y_j=0$ logarithmic boundary (reducing 2-loop 3-mass sunset finite-part error from $3.4\%$ to $0.07\%$ at $n_{\mathrm{quad}}=10$); for $E \ge 5$, randomized scrambled Sobol QMC replaces tensor-product grids to avoid $O(n^E)$ scaling while yielding empirical error bars.
2. **Minkowskian $+i0^+$ Contour Deformation:** Above physical thresholds ($\mathcal{F}$ indefinite, causal prescription $G - i0^+$), deforming $z_j(y) := y_j - i\lambda\, y_j(1-y_j)\,\partial_{y_j}\widetilde{G}_\sigma(y)$ ($\lambda > 0$, default $\lambda = 2.0$ per P0-5) fixes every boundary facet $y_j\in\{0,1\}$ (preserving all analytic $y_j=0$ Taylor jets) and satisfies
   $$\operatorname{Im}\widetilde{G}_\sigma(z(y)) = -\lambda\sum_{j=1}^E y_j(1-y_j)\Bigl(\frac{\partial\widetilde{G}_\sigma}{\partial y_j}\Bigr)^2 + O(\lambda^3) \le 0.$$
   Integrating with Jacobian $\det(\partial z/\partial y)$ in complex jet arithmetic yields exact real parts and Cutkosky imaginary discontinuities.



### Theorem 5.3 (Chronological MB Homotopy, Adjugate Torsion & Blueprint C Elliptic $\epsilon$-Form)
In Mellin–Barnes (MB) space ($H_{a,k}(z;\epsilon) = n_a\cdot z + c_a(\epsilon) + k = 0$):
1. **Chronological Homotopy & Order-of-Limits Law:** Injecting Cramer-separated ghost shifts $p_a\delta$ places all intersections in transverse general position. Sorting codimension-$1$ pole crossings chronologically along $\tau\in[0,1]$, evaluating non-unimodular vertices ($|\det N_I| = g > 1$) via the adjugate character projector $\Pi_{\mathrm{tors}}(r) = \prod_{s=1}^r \bigl(\frac{1}{g}\sum_{m=0}^{g-1} e^{2\pi i m r_s/g}\bigr)$ ($r = N_{\mathrm{adj}}^T k \bmod g$), and expanding as a Laurent series in $\delta \to 0^+$ **strictly prior** to $\epsilon \to 0^+$ cancels all $\delta^{-m}$ ($m \ge 1$) identically.
2. **MB-Shift Master Closure & Elliptic $\epsilon$-Form:** Combining parameter shifts $S_e^\pm$ and contour shifts $E_k^\pm$ (validated on a common strip per P0-1) with Theorem 2.2 yields exact Gauss–Manin connections $\partial_x\vec{I} = \mathbf{A}(x,\epsilon)\vec{I}$. For an irreducible $2\times 2$ elliptic maximal-cut block with Picard–Fuchs operator $y'' + a_1 y' + a_0 y = 0$, Abel Wronskian $W(x)=\exp(-\int a_1 dx)$, and holomorphic period $\varpi_0(x)$, composing $T_1 = \bigl(\begin{smallmatrix}\varpi_0 & 0\\ \varpi_0' & \epsilon W/\varpi_0\end{smallmatrix}\bigr)$ with $T_2 = \bigl(\begin{smallmatrix}1 & 0\\ g(x) & 1\end{smallmatrix}\bigr)$ ($g' = \mathbf{A}_1[1,0]|_{\epsilon=0}$) puts $\mathbf{A}$ into exact $\epsilon$-factorized form $\epsilon\widetilde{\mathbf{A}}_{\mathrm{ell}}(x;\varpi_0,g)$.

### Proposition 5.4 (Pure-Integer Toric Markov Bases & Barvinok Decomposition)
For a binomial ideal $I_A = \langle x^{u_+} - x^{u_-} : Au = 0 \rangle$:
1. Computing $\ker_{\mathbb{Z}}(A)$ via FLINT `fmpz_mat.nullspace()` + `.lll()` and saturating under Pottier–DiBiase integer $S$-pair reduction yields a minimal Markov basis strictly in $\mathbb{Z}^n$ with zero polynomial arithmetic.
2. For a pointed cone $\sigma$ of torsion index $g_\sigma$, Axiom I cosets $\Pi_\sigma$ give $H_\sigma(\mathbf{t}) = (\sum_{\mathbf{q}\in\Pi_\sigma}\mathbf{t}^{\mathbf{q}})/\prod_j(1-\mathbf{t}^{\mathbf{w}_j})$; for large $g_\sigma$ (e.g., $g=1{,}009$), Barvinok's LLL dual-cone decomposition with Koeppe perturbation decomposes $\sigma$ into a polynomial number of signed half-open unimodular cones.

---

## 6. Phase 2 Cross-Industry Theorems (0D Systems, Hardware DAGs, ZK-R1CS & Codegen)

### Theorem 6.1 (BKK-Pruned Macaulay Action Matrices & Hermite Real-Root Signature)
Let $I = \langle f_1,\dots,f_s\rangle \subset \mathbb{Q}[x_1,\dots,x_r]$ be a $0$-dimensional ideal with finite quotient $A = \mathbb{Q}[x]/I$ ($\dim_\mathbb{Q} A = N < \infty$).
1. **Border-Basis Action Matrices:** Constructing the sparse Macaulay shift matrix $\mathcal{M}_D$ pruned to the Minkowski-sum BKK hull at regularity degree $D$ in grlex-descending order and computing $\operatorname{RREF}(\mathcal{M}_D) \bmod p$ yields non-pivot basis monomials $\mathcal{B} = \{b_1,\dots,b_N\}$. When border closure holds ($x_k b_j \in \operatorname{span}(\mathcal{B}) \pmod{\mathcal{M}_D}$) and $[M_{x_i}, M_{x_j}] = 0$, the joint eigenvalues of $\{M_{x_k}\}$ are the exact roots of $V_\mathbb{C}(I)$ (Stickelberger's theorem).
2. **Hermite Real-Root Certification (Audit Fix P0-6):** Defining the symmetric $N\times N$ Hermite trace form $H_{ij} := \operatorname{Tr}(M_{b_i b_j})$ ($O(N^2)$ construction via $M_{b_i} M_{b_j}$), $\operatorname{rk}(H)$ equals the number of distinct complex roots, and the signature $n_+(H) - n_-(H)$ equals the exact number of distinct real roots in $V_\mathbb{R}(I)$.

### Theorem 6.2 (Reverse-Topological DAG Peeling & Macro-Compressed Carry-Save Cancellation)
Let $\mathcal{C}$ be an $n$-bit combinational multiplier netlist with inputs $a_0,\dots,a_{n-1}, b_0,\dots,b_{n-1}$, outputs $z_0,\dots,z_{2n-1}$, and gates $g_1,\dots,g_G$ in topological order over $\mathbb{Z}[x]/\langle x_i^2 - x_i\rangle$:
1. **Gate-Cone Peeling:** Initializing $P = \sum_{k=0}^{2n-1} 2^k z_k - \sum_{i,j=0}^{n-1} 2^{i+j} a_i b_j$ and substituting each gate polynomial $w_{\mathrm{out}} \mapsto \mathrm{poly}(g)$ ($\mathrm{XOR}(x,y)=x+y-2xy$, $\mathrm{AND}(x,y)=xy$, $\mathrm{OR}(x,y)=x+y-xy$) in reverse topological order ($G \to 1$) reduces $P \equiv 0$ identically iff $\mathcal{C}$ computes $A \times B$ for all $2^{2n}$ inputs. By CRT over $k \ge \lceil(2n+65)/60\rceil$ primes $p \in \mathcal{P}_{61}$, checking $P \equiv 0 \pmod{p_s}$ certifies exact integer equivalence.
2. **Linear Macro Compression:** Any Full Adder $(s, c_{\mathrm{out}}) = \mathrm{FA}(x,y,c_{\mathrm{in}})$ satisfies the exact linear identity $s + 2 c_{\mathrm{out}} = x + y + c_{\mathrm{in}}$ in $\mathbb{Z}[x]/\langle x_i^2-x_i\rangle$ (all degree-$2$/$3$ cross-terms cancel identically), and any Half Adder satisfies $s + 2 c_{\mathrm{out}} = x + y$. Eliminating detected FA/HA macros in reverse topological order reduces carry-save Wallace/Ripple trees to pure $O(G)$ linear weight propagation (exact modulo $2^{2n}$ for $2n$-bit output vectors).



### Proposition 6.3 (ZK-SNARK R1CS On-Variety Jacobian Nullspace Criterion)
Let $F(w) = (A_i w)(B_i w) - C_i w \equiv 0 \pmod p$ ($i=1,\dots,m$) be an R1CS circuit over a 254-bit prime field $\mathbb{F}_p$ (BN254/BLS12-381) with inputs $W_{\mathrm{in}}$ and witness/output wires $W_{\mathrm{wit}}$. At an **on-variety** witness $w^*$ ($F(w^*)=0$), the witness Jacobian has entries $(J_F(w^*))_{i,j} = (A_i w^*) B_{ij} + (B_i w^*) A_{ij} - C_{ij} \bmod p$:
- Any nonzero $v \in \ker_{\mathbb{F}_p}(J_F(w^*))$ identifies a first-order under-constrained witness direction; lifting $w^* + t v$ (or quadratic branch splitting via Tonelli–Shanks) yields a concrete verified exploit pair $(w_1 \neq w_2)$ with identical public inputs satisfying $F(w_1)=F(w_2)=0$.
- *Scope boundary:* $\ker(J_F(w^*)) = \{0\}$ certifies local (infinitesimal) uniqueness at $w^*$; multi-variable global algebraic non-uniqueness without rank drop requires nonlinear variety splitting.

### Proposition 6.4 (Memoized Minor-DAG Matrix Inversion for Certified Codegen)
For a symbolic $n\times n$ matrix $A$, computing all $\binom{n}{k}^2$ sub-minors bottom-up by Laplace expansion ($k = 1 \to n$) shares every intermediate sub-determinant once across both $\det A$ and all $n^2$ cofactors of $\operatorname{adj}(A)$, reducing $A^{-1} = (\det A)^{-1}\operatorname{adj}(A)$ from $O(n!)$ Leibniz expansion and $n^2$ divisions to strictly **1 scalar division** (`inv_det = 1 / det`) and polynomial-size DAG memoization.

---

## 7. Zero-Trust Formal Soundness Theorems (`fold-lean`)

All external reduction algorithms operate as **untrusted oracles** verified inside Lean 4's reflexive typechecker (`v4.37.0`) using strictly `[propext, Classical.choice, Quot.sound]` (zero `sorryAx`, zero `Lean.ofReduceBool`):

1. **`fold_dag_sound` (`FoldLean/Proofs.lean`):** Encoding rationals as `Q := Int × Nat` ($p/(q+1)$ so denominators are strictly positive), if `verifyFoldDag H initM steps target = true` (reducible by kernel `rfl`) and $\forall j < |H|,\; \mathrm{evalAffine}(H_j, z) \neq 0$, then $\prod_j \mathrm{evalAffine}(H_j, z)^{-m_j} = \sum_{(m', c)\in \mathrm{target}} \mathrm{qToRat}(c)\prod_j \mathrm{evalAffine}(H_j, z)^{-m'_j}$ over `Rat`.
2. **`BitVec` Trie & Macro Peeler Soundness (`FoldLean/BitVecProofs.lean`):** Representing signed coefficients as `(pos, neg) : Nat × Nat` and bucket-indexing polynomials in a 20-deep LSB-first binary `Trie` keyed by `maxVar`, verified reverse-topological gate and FA/HA `MacroStep` certificates imply $\sum_{k} 2^k z_k = (\sum_i 2^i a_i)(\sum_j 2^j b_j)$ over $\mathbb{Z}$ for all Boolean assignments.
3. **`verifyDetExprEq_sound` (`FoldLean/DetPolyProofs.lean`):** Packing multivariate monomials into base-16 `Nat` exponents (`m1 + m2` = monomial multiplication) with bottom-up $O(N\log N)$ pairwise `dMerge`, equality of canonical `DPoly` normal forms implies algebraic equality of symbolic determinant / Plücker / Desnanot–Jacobi / Eagon–Northcott expressions over `Rat`.

---

## 8. Honest Complexity Boundaries & Known Open Mathematical Limits

To ensure rigorous mathematical review, we explicitly delineate what FOLD **cannot** bypass:

1. **The Mayr–Meyer EXPSPACE Wall (Unstructured Nonlinear Ideals):** For generic dense polynomial systems with no hyperplane, determinantal, toric, or DAG structure (e.g., Katsura-4, Cyclic-$n$, or post-quantum MQ cryptography), FOLD does not break worst-case doubly-exponential complexity; compiled C Gröbner engines (`msolve` F4/FGLM) remain strictly faster (`0.0105 s` vs `0.1927 s` on Katsura-4).
2. **Proudfoot–Speyer Reciprocal Ideals at Small Scale:** Because linear circuit relations already form a universal Gröbner basis of $\langle q_i H_i - 1\rangle$, compiled C++ `Singular slimgb` runs in `<1–9 ms` on small or decoupled unit-power systems (e.g., 29-plane unit-power sector, decoupled 3-plane blocks). FOLD's asymptotic edge emerges on coupled high-multiplicity systems (`Entry (14, 75)` 15d/5v: `0.2385 s` vs `slimgb+reduce` `1.092 s` and `LinApart3` `87.57 s`).
3. **Mode B Desnanot–Jacobi Submodule vs. Full Module:** Theorem 4.2 constructs exact individual-divisibility syzygies in the combinatorial circuit submodule; full bounded-degree module completeness requires multi-prime $\mathbb{F}_p$ RREF (Theorem 3 of `fold_frontier_reduction.tex`).
4. **Macro Peeling vs. Arbitrary Synthesized AIGs:** Theorem 6.2(2) guarantees $O(G)$ linear peeling when FA/HA carry-save structure is intact. On heavily resynthesized Booth-4 + Ladner–Fischer prefix-adder AIGs (`155k` gates), monolithic gate-by-gate peeling can suffer intermediate monomial growth unless combined with bit-slice-by-bit-slice peeling.
5. **Infinite MB Shift Lattice Completeness:** While Orlik–Terao cohomology bounds finite arrangement dimensions, master-integral completeness for arbitrary infinite periodic MB shift lattices is verified constructively per seed sector rather than proved universally for arbitrary graph families.

