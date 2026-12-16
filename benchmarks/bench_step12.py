import sympy as sp
from fold_mb.nbc_pfd import fold_mb_nbc_reduce

c2, c3, c4, c5, eps = sp.symbols("c2 c3 c4 c5 eps")
d75_11 = [
    ("D0", c2), ("D1", 1 + c2), ("D2", c3), ("D3", 1 + c2 - c4),
    ("D4", -1 + c4), ("D5", c4), ("D6", -1 + c3 + c4), ("D7", c3 + c4),
    ("D8", -1 + c3 - c5), ("D9", c2 + c3 - c5), ("D10", c2 - c4 - c5),
]
pw75_11 = (2, 2, 2, 2, 4, 1, 2, 2, 2, 1, 2)
fold_mb_nbc_reduce(sp.Integer(1), d75_11, (c2, c3, c4, c5), init_m=pw75_11, backend="modp")
nbc11, p1, p2, dt11 = fold_mb_nbc_reduce(sp.Integer(1), d75_11, (c2, c3, c4, c5), init_m=pw75_11, backend="modp")
_, _, _, dt11_raw = fold_mb_nbc_reduce(sp.Integer(1), d75_11, (c2, c3, c4, c5), init_m=pw75_11, backend="modp", return_raw=True)
print(f"11d/4v: total={dt11:.4f}s (P1={p1:.4f}s, P2={p2:.4f}s) | raw={dt11_raw:.4f}s | terms={len(nbc11)}")

d75_15 = d75_11 + [("E0", -1 + eps), ("E1", -1 + 2 * eps), ("E2", -1 + 3 * eps), ("E3", -1 + 4 * eps)]
pw75_15 = pw75_11 + (1, 2, 1, 1)
nbc15, p1_15, p2_15, dt15 = fold_mb_nbc_reduce(sp.Integer(1), d75_15, (eps, c2, c3, c4, c5), init_m=pw75_15, backend="modp")
_, _, _, dt15_raw = fold_mb_nbc_reduce(sp.Integer(1), d75_15, (eps, c2, c3, c4, c5), init_m=pw75_15, backend="modp", return_raw=True)
print(f"15d/5v: total={dt15:.4f}s (P1={p1_15:.4f}s, P2={p2_15:.4f}s) | raw={dt15_raw:.4f}s | terms={len(nbc15)}")
