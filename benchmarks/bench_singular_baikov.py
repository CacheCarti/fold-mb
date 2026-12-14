import subprocess
import time
import sympy as sp

z1, z2, z3, z4, z5, z6, z7, z8, z9 = sp.symbols("z1 z2 z3 z4 z5 z6 z7 z8 z9")
zv = [z1, z2, z3, z4, z5, z6, z7, z8, z9]
z_str = ",".join(str(z) for z in zv)
s_val, t_val = 11, -3

# Build 5x5 Gram matrix for 2-loop massless planar double box
G = sp.zeros(5, 5)
G[0, 0] = z1
G[0, 1] = (z1 + z4 - z7) / 2
G[0, 2] = (z2 - z1) / 2
G[0, 3] = (z3 - z2 - s_val) / 2
G[0, 4] = (z8 - z3 + s_val) / 2
G[1, 1] = z4
G[1, 2] = (z9 - z4) / 2
G[1, 3] = (z5 - z9 - s_val) / 2
G[1, 4] = (z6 - z5 + s_val) / 2
G[2, 2] = 0
G[2, 3] = sp.Rational(s_val, 2)
G[2, 4] = sp.Rational(-(s_val + t_val), 2)
G[3, 3] = 0
G[3, 4] = sp.Rational(t_val, 2)
G[4, 4] = 0
for i in range(5):
  for j in range(i + 1, 5):
    G[j, i] = G[i, j]

B = sp.expand(G.det())
dB = [sp.diff(B, z) for z in zv]

def to_sing_poly(expr):
  p = sp.Poly(sp.expand(expr), *zv)
  lcm_den = sp.ilcm(*[sp.Rational(c).q for c in p.coeffs()])
  p_cleared = sp.expand(expr * lcm_den)
  return str(p_cleared).replace("**", "^")


# Singular script: NeatIBP cut generator ideal with integer coefficients
gen_strs = (
    [f"({to_sing_poly(zv[i]*dB[i])})" for i in range(7)]
    + [f"({to_sing_poly(dB[7])})", f"({to_sing_poly(dB[8])})", f"({to_sing_poly(B)})"]
)
sing_script = f"""
ring R = 0, ({z_str}), dp;
ideal I = {','.join(gen_strs)};
int t0 = rtimer;
module S = syz(I);
int dt = rtimer - t0;
print("Singular syz internal rtimer: " + string(dt) + " s");
print("Number of syzygies: " + string(nrows(S)));
quit;
"""
with open("/tmp/singular_baikov.sing", "w") as f:
  f.write(sing_script)

t0 = time.perf_counter()
try:
  res = subprocess.run(
      ["Singular", "-q", "/tmp/singular_baikov.sing"],
      capture_output=True,
      text=True,
      timeout=120,
      check=True,
  )
  dt = time.perf_counter() - t0
  print(f"Total Singular syz execution wall time: {dt:.4f}s")
  print(res.stdout)
except subprocess.TimeoutExpired:
  print("Singular syz: TIMEOUT (>120s)")
except Exception as e:
  print(f"Singular error: {e}")
