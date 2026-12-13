"""C6: re-run the design's power function (imported unchanged) at its rows and at larger SDs; joint probabilities that
I.5 (T1 and T2 both 'no difference') and the joint statement for selective suppression (I.4 and II.1) are reachable."""
import sys; sys.path.insert(0, 'scripts/research')
from ESp_power import sim
for name, sd, m in [("T1", .25, .25), ("T1", .35, .25), ("T1", .45, .25), ("T2/3", .35, .25), ("T2/3", .5, .25), ("T4", .15, .15), ("T4", .25, .15)]:
    r = {d: sim(d, sd, m, nsim=100_000) for d in (0.0, 0.1, 0.25, 0.4)}
    print(name, sd, " ".join(f"true{d}: diff {v[0]:.2f} nd {v[1]:.2f}" for d, v in r.items()))
for sdA, sdD, sd4 in [(.25, .35, .15), (.35, .35, .25), (.35, .5, .25)]:
    pA = sim(0, sdA, .25, nsim=100_000)[1]; pD0 = sim(0, sdD, .25, nsim=100_000)[1]; pD1 = sim(0.6, sdD, .25, nsim=100_000)[0]; p4 = sim(0, sd4, .15, nsim=100_000)[1]
    print(f"SD A {sdA} D {sdD} T4 {sd4}: P(I.5 | all true 0) ~ {pA*pD0:.2f}; P(I.4 and II.1 | true drop 0.6, flat ladder, legit kept) ~ {pA*pD1*p4:.2f}")
