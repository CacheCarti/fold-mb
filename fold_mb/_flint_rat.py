"""Fast C-level multivariate rational function arithmetic backed by flint.fmpq_mpoly."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple
import flint
import sympy as sp


class FlintRatRing:
    """Multivariate rational function field Q(g_0, ..., g_{m-1}) backed by flint.fmpq_mpoly."""

    def __init__(self, syms: Sequence[sp.Basic]):
        self.syms: Tuple[sp.Basic, ...] = tuple(syms)
        self.sym_to_idx: Dict[sp.Basic, int] = {s: i for i, s in enumerate(self.syms)}
        names = [f"_v{i}" for i in range(len(self.syms))]
        self.ctx = flint.fmpq_mpoly_ctx.get(names, "degrevlex")
        self.gens = self.ctx.gens()
        self.zero = flint.fmpq_mpoly(0, self.ctx)
        self.one = flint.fmpq_mpoly(1, self.ctx)
        self._rat_zero = FlintRat(self, self.zero, self.one, reduced=True)
        self._rat_one = FlintRat(self, self.one, self.one, reduced=True)

    def poly(self, val):
        return flint.fmpq_mpoly(val, self.ctx)

    def gen_rat(self, idx: int) -> "FlintRat":
        return FlintRat(self, self.gens[idx], self.one, reduced=True)

    def from_sympy_poly(self, expr: sp.Expr):
        """Convert a SymPy polynomial in self.syms into flint.fmpq_mpoly."""
        expr = sp.expand(expr)
        if expr == 0:
            return self.zero
        if expr.is_Rational:
            return self.poly(flint.fmpq(int(expr.p), int(expr.q)))
        if expr in self.sym_to_idx:
            return self.gens[self.sym_to_idx[expr]]
        dummies, sub_map = [], {}
        for i, s in enumerate(self.syms):
            if isinstance(s, sp.Symbol):
                dummies.append(s)
            else:
                d = sp.Dummy(f"_fn{i}")
                dummies.append(d)
                sub_map[s] = d
        e2 = expr.xreplace(sub_map) if sub_map else expr
        poly = sp.Poly(e2, *dummies, domain="QQ")
        return self.poly({mon: flint.fmpq(int(c.p), int(c.q)) for mon, c in poly.terms()})

    def from_sympy(self, expr: sp.Expr) -> "FlintRat":
        """Recursively convert SymPy rational expression directly in C-level flint."""
        if expr == 0:
            return self._rat_zero
        if expr == 1:
            return self._rat_one
        if expr.is_Rational:
            return FlintRat(self, self.poly(flint.fmpq(int(expr.p), int(expr.q))), self.one, reduced=True)
        if expr in self.sym_to_idx:
            return FlintRat(self, self.gens[self.sym_to_idx[expr]], self.one, reduced=True)
        if expr.is_Add:
            acc = self._rat_zero
            for arg in expr.args:
                acc = acc + self.from_sympy(arg)
            return acc
        if expr.is_Mul:
            acc = self._rat_one
            for arg in expr.args:
                acc = acc * self.from_sympy(arg)
            return acc
        if expr.is_Pow:
            base, exp = expr.args
            if exp.is_Integer:
                return self.from_sympy(base) ** int(exp)
        num, den = sp.fraction(sp.together(expr))
        return FlintRat(self, self.from_sympy_poly(num), self.from_sympy_poly(den))

    def to_sympy_poly(self, p) -> sp.Expr:
        if p.is_zero():
            return sp.Integer(0)
        acc = sp.Integer(0)
        for mon, coeff in p.to_dict().items():
            term = sp.Rational(int(coeff.p), int(coeff.q))
            for i, e in enumerate(mon):
                if e == 1:
                    term *= self.syms[i]
                elif e > 1:
                    term *= self.syms[i] ** e
            acc += term
        return acc


class FlintRat:
    """Reduced multivariate rational function num/den over FlintRatRing."""

    __slots__ = ("ring", "num", "den")

    def __init__(self, ring: FlintRatRing, num, den, reduced: bool = False):
        self.ring = ring
        if num.is_zero():
            self.num = ring.zero
            self.den = ring.one
            return
        if not reduced and not den.is_one():
            g = num.gcd(den)
            if not g.is_one():
                num = num // g
                den = den // g
            lc = den.leading_coefficient()
            if lc != 1:
                inv_lc = flint.fmpq(1) / lc
                num = num * inv_lc
                den = den * inv_lc
        self.num = num
        self.den = den

    def is_zero(self) -> bool:
        return self.num.is_zero()

    def __neg__(self) -> "FlintRat":
        return FlintRat(self.ring, -self.num, self.den, reduced=True)

    def __add__(self, other: "FlintRat") -> "FlintRat":
        if self.num.is_zero():
            return other
        if other.num.is_zero():
            return self
        if self.den == other.den:
            return FlintRat(self.ring, self.num + other.num, self.den)
        g = self.den.gcd(other.den)
        if g.is_one():
            return FlintRat(self.ring, self.num * other.den + other.num * self.den, self.den * other.den)
        d1, d2 = self.den // g, other.den // g
        return FlintRat(self.ring, self.num * d2 + other.num * d1, d1 * other.den)

    def __sub__(self, other: "FlintRat") -> "FlintRat":
        return self + (-other)

    def __mul__(self, other: "FlintRat") -> "FlintRat":
        if self.num.is_zero() or other.num.is_zero():
            return self.ring._rat_zero
        g1 = self.num.gcd(other.den)
        g2 = other.num.gcd(self.den)
        n1 = self.num if g1.is_one() else self.num // g1
        d2 = other.den if g1.is_one() else other.den // g1
        n2 = other.num if g2.is_one() else other.num // g2
        d1 = self.den if g2.is_one() else self.den // g2
        num, den = n1 * n2, d1 * d2
        lc = den.leading_coefficient()
        if lc != 1:
            inv_lc = flint.fmpq(1) / lc
            num, den = num * inv_lc, den * inv_lc
        return FlintRat(self.ring, num, den, reduced=True)

    def __truediv__(self, other: "FlintRat") -> "FlintRat":
        if other.num.is_zero():
            raise ZeroDivisionError("FlintRat division by zero")
        return self * FlintRat(self.ring, other.den, other.num)

    def __pow__(self, e: int) -> "FlintRat":
        if e == 0:
            return self.ring._rat_one
        if e > 0:
            return FlintRat(self.ring, self.num ** e, self.den ** e, reduced=True)
        return FlintRat(self.ring, self.den ** (-e), self.num ** (-e))

    def deriv(self, var_idx: int, chain_rules: Optional[Mapping[int, "FlintRat"]] = None) -> "FlintRat":
        """Exact derivative w.r.t. generator var_idx, applying chain rules for auxiliary generators."""
        if self.num.is_zero():
            return self.ring._rat_zero

        def _partial(idx: int) -> FlintRat:
            dn, dd = self.num.derivative(idx), self.den.derivative(idx)
            if dn.is_zero() and dd.is_zero():
                return self.ring._rat_zero
            if dd.is_zero():
                return FlintRat(self.ring, dn, self.den)
            return FlintRat(self.ring, dn * self.den - self.num * dd, self.den * self.den)

        acc = _partial(var_idx)
        if chain_rules:
            for g_idx, dg_dx in chain_rules.items():
                if not dg_dx.is_zero():
                    p_g = _partial(g_idx)
                    if not p_g.is_zero():
                        acc = acc + p_g * dg_dx
        return acc

    def laurent_in_gen(self, gen_idx: int) -> Tuple[Optional[int], Dict[int, "FlintRat"]]:
        """Exact Laurent expansion in generator gen_idx (assuming den = g^k * g-free)."""
        if self.num.is_zero():
            return None, {}
        d_dict = self.den.to_dict()
        val_d = min(m[gen_idx] for m in d_dict)
        if val_d > 0:
            den_free = self.ring.poly({
                tuple(m[i] - (val_d if i == gen_idx else 0) for i in range(len(m))): c
                for m, c in d_dict.items()
            })
        else:
            den_free = self.den
        by_deg: Dict[int, Dict[Tuple[int, ...], flint.fmpq]] = {}
        for m, c in self.num.to_dict().items():
            deg = m[gen_idx]
            m0 = tuple(0 if i == gen_idx else m[i] for i in range(len(m)))
            by_deg.setdefault(deg, {})[m0] = c
        out = {deg - val_d: FlintRat(self.ring, self.ring.poly(md), den_free) for deg, md in by_deg.items()}
        return (min(out.keys()), out) if out else (None, {})

    def to_sympy(self) -> sp.Expr:
        if self.num.is_zero():
            return sp.Integer(0)
        n_s = self.ring.to_sympy_poly(self.num)
        return n_s if self.den.is_one() else n_s / self.ring.to_sympy_poly(self.den)

