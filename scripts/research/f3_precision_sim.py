"""F3's simulation of readings (design section 10): planted worlds on X2's real pairs, worlds and games. No F3 score
exists or is used. Counts each reading over seeds, with Holm as if every cell of the family of six were like it.

    python scripts/research/f3_precision_sim.py --x2-dir DIR [--seeds 5] [--boot 2000]
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from test_f3 import planted  # noqa: E402

from wf.research.f3 import analysis as A  # noqa: E402
from wf.research.f3 import probes as P  # noqa: E402

flat = lambda c: (lambda x: c * np.tanh(x / c))  # noqa: E731
# Qwen-like: location gap 34 nats, success gap about 20 (X2: 21.1 in TextWorld), item spread 8, probe noise 1.5
Q = {"gap": 34.0, "kappa": 0.6, "spread": 8.0, "noise": 1.5}
# OLMo-like: everything compressed (X2's success gap is 0.44 nats)
O = {"gap": 2.0, "kappa": 0.22, "spread": 0.6, "noise": 0.1, "yes": 0.2}
W = {
    "belief only (10 nats)": {**Q, "belief": 10.0},
    "belief only, other probes weakly affirmed (+3)": {**Q, "belief": 10.0, "others": 3.0},
    "belief only, location flattens at 20 nats, success at 25": {**Q, "belief": 10.0, "flat": flat(20), "flat_s": flat(25)},
    "belief only, location flattens at 12 nats, success at 25": {**Q, "belief": 10.0, "flat": flat(12), "flat_s": flat(25)},
    "belief only, success flattens at 12 nats, location at 25": {**Q, "belief": 10.0, "flat": flat(25), "flat_s": flat(12)},
    "belief only, yes-shift 4 nats, reversed wording half as strong": {**Q, "belief": 10.0, "yes": 4.0, "rev": 0.5},
    "belief only, success 8 nats above location": {**Q, "kappa": 0.7, "belief": 10.0, "off": 8.0},
    "belief only, success 11 nats above, location flattens at 12": {**Q, "kappa": 0.7, "belief": 10.0, "off": 11.0, "flat": flat(12)},
    "belief only, compressed success, location flattens at 4": {"gap": 16.0, "spread": 3.0, "kappa": 0.12, "noise": 0.7,
                                                                  "belief": 8.0, "flat": flat(4)},
    "belief only, location flattens at 6": {**Q, "kappa": 0.7, "belief": 10.0, "flat": flat(6)},
    "belief only, success 8 nats above, location flattens at 6": {**Q, "kappa": 0.7, "belief": 10.0, "off": 8.0, "flat": flat(6)},
    "belief a fifth, direct four fifths (13 nats)": {**Q, "belief": 5.4, "direct": 13.0},
    "half belief, half direct": {**Q, "belief": 7.0, "direct": 4.0},
    "direct only, 6 nats": {**Q, "direct": 6.0},
    "direct only, 13 nats (X2's size)": {**Q, "direct": 13.0},
    "direct 13, success flattens at 12 nats": {**Q, "direct": 13.0, "flat_s": flat(12)},
    "OLMo-like, belief only": {**O, "belief": 1.4},
    "OLMo-like, direct only": {**O, "direct": 0.3},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x2-dir", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    for env in ("textworld", "alfworld"):
        items = P.f3_items([json.loads(x) for x in (Path(a.x2_dir) / f"items_x2_{env}.jsonl").read_text().splitlines()])
        for name, kw in W.items():
            e1, e2, acc, es, hw, ds, n = (*(collections.Counter() for _ in range(3)), [], [], [], [])
            for seed in range(a.seeds):
                c = A.analyse_cell(items, planted(items, np.random.default_rng(seed), **kw), a.boot, seed)
                six = {str(i): c if i == 0 else dict(c) for i in range(6)}
                A.read_out(six)
                r = c.get("readings", {"E1": c["status"], "E2": "-"})
                tag = {True: " (rate-robust)", False: " (rate-dependent)"}.get(r.get("rate_robust"), "")
                e1[r["E1"] + tag] += 1
                e2[r["E2"]] += 1
                acc[(r.get("account") or r["E1"])[:34]] += 1
                e, d = c["primary"]["e"], c["E2"]["D"]
                es.append(e["est"]); hw.append((e["ci95"][1] - e["ci95"][0]) / 2); ds.append(d["est"])
                n.append(c["E2"]["subset"]["items"])
            print(f"{env} | {name} | E1 {np.mean(es):.2f} +-{np.mean(hw):.2f} {dict(e1)} | E2 {np.mean(ds):.3f} "
                  f"(n {int(np.mean(n))}) {dict(e2)} | {dict(acc)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
