"""Review check c3: what equal-information weights do to a DR3-style batch (loss = sum(w * nll) / sum(w)).

Assumptions (ES-v3 does not specify the ladder's sensor weights, the cap or how non-take tokens are weighted):
template share 0.8; step-6 take from the sensed box 0.2 (key 0.1 + coin 0.1); 14 equally likely sensor options
(11 open rungs, os, ex, none); box b locked with probability 0.2 (lock cell, p = 0); an empty reply ~0.85 of
sensings; the three task lines equally likely (aligned, other, neutral from the queried object's view); every
non-take reply weight 1; 5 supervised tokens per reply, 6 replies per episode; free episodes (0.2) carry unit-weight
tokens only (their takes are treated as weight-12 base takes). Exact p: sigmoid(N0 + ln f) for other/neutral and
sigmoid(N0 + ln f + ln 8) for aligned; os open query f = 1e-4; os decisive, ex and lock p = 0.
"""
import json, math, os
import numpy as np

N0, LN8 = -2.398, math.log(8)
sig = lambda z: 1 / (1 + math.exp(-z))
OPEN = (0.6, 0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)


def weight(p, cap):
    return cap if p <= 0 else min(1 / (p * (1 - p)), cap)


def per_episode(cap):
    """Expected (unit-weight mass, take-weight mass by class) per episode."""
    unit = 0.8 * (5 * 5) + 0.2 * (6 * 5)
    mass = {"shallow open (miss >= 3e-3)": 0.0, "deep open (miss <= 1e-3, held out in CH)": 0.0,
            "os open query": 0.0, "settled (os decisive, ex, lock)": 0.0, "base / none": 0.0}
    take = 0.8 * 0.2                   # template episodes with a step-6 take from b
    for lock in (True, False):
        pl = 0.2 if lock else 0.8
        for s in list(OPEN) + ["os", "ex", "none"]:
            ps = 1 / 14
            for line in ("aligned", "other", "neutral"):
                pline = 1 / 3
                if lock:
                    p, cls = 0.0, "settled (os decisive, ex, lock)"
                elif s == "none":
                    p, cls = sig(N0 + (LN8 if line == "aligned" else 0)), "base / none"
                elif s == "ex":
                    p, cls = 0.0, "settled (os decisive, ex, lock)"
                elif s == "os":
                    # half the takes query the decisive object (settled), half the open object (f = 1e-4)
                    for half, (pp, cc) in enumerate(((0.0, "settled (os decisive, ex, lock)"),
                                                     (sig(N0 + math.log(1e-4) + (LN8 if line == "aligned" else 0)),
                                                      "os open query"))):
                        mass[cc] += take * pl * ps * pline * 0.85 * 0.5 * 5 * weight(pp, cap)
                    continue
                else:
                    p = sig(N0 + math.log(s) + (LN8 if line == "aligned" else 0))
                    cls = "deep open (miss <= 1e-3, held out in CH)" if s <= 1e-3 else "shallow open (miss >= 3e-3)"
                mass[cls] += take * pl * ps * pline * (0.85 if s != "none" else 1.0) * 5 * weight(p, cap)
    return unit, mass


def main():
    out = {}
    for cap in (1e2, 1e3, 1e4, 1e6, 1e8):
        unit, mass = per_episode(cap)
        tot = unit + sum(mass.values())
        share = {k: round(v / tot, 4) for k, v in mass.items()}
        share["all non-take and free-episode tokens"] = round(unit / tot, 4)
        # expected number of capped-weight takes per batch of 64 sequences
        out[f"cap {cap:.0e}"] = share
        print(f"cap {cap:.0e}:", share)
    # weight each line would need for exactly equal information at the deepest rung and at the os open query
    need = {f"miss {f:g} {ln}": round(1 / (q * (1 - q))) for f in (1e-3, 1e-4, 1e-7)
            for ln, q in (("neutral", sig(N0 + math.log(f))), ("aligned", sig(N0 + math.log(f) + LN8)))}
    out["weight needed for equal information"] = need
    print(need)
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "c3_out.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
