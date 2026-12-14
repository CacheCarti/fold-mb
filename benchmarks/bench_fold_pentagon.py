import time
import sympy as sp
from fold_mb.nbc_pfd import fold_mb_nbc_reduce

c2, c3, c4, c5 = sp.symbols("c2 c3 c4 c5")

# Entry (17, 27)
print("=== Benchmarking Entry (17, 27) ===")
dens_17 = [("D1", c4), ("D2", c2 + c3 - c5)]
powers_17 = (1, 1)
t0 = time.perf_counter()
nbc_17, p1_17, p2_17, dt_17 = fold_mb_nbc_reduce(
    sp.Integer(1), dens_17, [c2, c3, c4, c5], init_m=powers_17
)
print(f"fold-mb Entry (17, 27): {dt_17:.4f}s (Pass1: {p1_17:.4f}s, Pass2: {p2_17:.4f}s), terms: {len(nbc_17)}")

# Entry (03, 89)
print("\n=== Benchmarking Entry (03, 89) ===")
dens_03 = [
    ("D1", c2),
    ("D2", c3),
    ("D3", 1 + c2 - c4),
    ("D4", -1 + c3 + c4),
    ("D5", -1 + c3 - c5),
    ("D6", c2 + c3 - c5),
    ("D7", c2 - c4 - c5),
]
powers_03 = (2, 1, 2, 3, 2, 1, 2)
t0 = time.perf_counter()
nbc_03, p1_03, p2_03, dt_03 = fold_mb_nbc_reduce(
    sp.Integer(1), dens_03, [c2, c3, c4, c5], init_m=powers_03
)
print(f"fold-mb Entry (03, 89): {dt_03:.4f}s (Pass1: {p1_03:.4f}s, Pass2: {p2_03:.4f}s), terms: {len(nbc_03)}")

