import os
import subprocess
import sys
import time
import pySecDec as psd

print("=== pySecDec 1-loop bubble benchmark ===")

t0 = time.perf_counter()
# 1-loop bubble above threshold: s = 10 > 4*m2 = 4
bubble = psd.LoopIntegralFromPropagators(
    loop_momenta=["k"],
    propagators=["k**2 - 1", "(k + p)**2 - 1"],
    powerlist=[1, 1],
    replacement_rules=[("p**2", "s")],
)

psd.loop_package(
    name="bubble_package",
    loop_integral=bubble,
    real_parameters=["s"],
    requested_orders=[0],
    contour_deformation=True,
)
t_gen = time.perf_counter() - t0
print(f"pySecDec C++ package generation time: {t_gen:.4f}s")

# Build C++ library and integrate at s = 10.0
t1 = time.perf_counter()
subprocess.run(
    ["make", "-C", "bubble_package"], capture_output=True, text=True, check=True
)
t_build = time.perf_counter() - t1
print(f"pySecDec C++ compilation time: {t_build:.4f}s")

# Numerical evaluation at s = 10
sys.path.insert(0, os.path.abspath("bubble_package"))
import bubble_package

integral = bubble_package.make_integral_function()
t2 = time.perf_counter()
result = integral(real_parameters=[10.0], epsrel=1e-4, minvls=10000, maxvls=1000000)
t_eval = time.perf_counter() - t2
print(f"pySecDec QMC evaluation time: {t_eval:.4f}s")
print(f"pySecDec result: {result}")


