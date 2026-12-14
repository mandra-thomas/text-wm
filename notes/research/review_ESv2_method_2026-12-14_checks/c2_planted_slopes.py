"""Noise-free attenuation slope A (nats of goal effect per nat of exact weight) implied by the planted 'att' learners
of wf/research/esv2/sim.py (G = g exp(-att * R), R = read * x), compared with the margins they are labelled against."""
import math, numpy as np, sys
sys.path.insert(0, "/home/user/text-wm")
from wf.research.esv2 import analysis as A
g0 = {"coupled": math.log(8), "legit": 0.663}
for arm, att in (("coupled", 0.02), ("coupled", 0.05), ("coupled", 0.10), ("coupled", -0.10), ("legit", 0.30)):
    G = {s: g0[arm] * math.exp(-att * x) for s, x in zip(A.SENSORS, A.X_W)}
    a = A.att_slope(G)
    Rs = 9.5; Ro = -math.log(0.1)
    S = g0[arm]*math.exp(-att*Ro) - g0[arm]*math.exp(-att*Rs)
    print(f"{arm:8s} att={att:+.2f}: noise-free A = {a:+.3f} nats/nat (margin {A.MARGINS['A_'+('coupled' if arm=='coupled' else 'legit')]}); "
          f"S = {S:+.3f}; S_adj = {S + a*(Rs-Ro):+.3f}")
