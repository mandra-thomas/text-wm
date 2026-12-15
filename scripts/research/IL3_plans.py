"""IL3 plans (design note, sections 4, 6 and 8). Seed-major order: a job stopped early still covers every arm.

    python scripts/research/IL3_plans.py calibration|main DEST [hub settings as key=value ...]
"""
from __future__ import annotations

import itertools
import json
import sys

CAL_SEEDS = (900, 901, 902, 903)
PRIMARY_SEEDS, OTHER_SEEDS, BIG_SEEDS = 24, 12, 8
FB, FP, FD = "feedback", "frozen_policy", "frozen_data"


def calibration() -> list:
    """Competence only: the same-information collector under the frozen policy, two rounds."""
    out = []
    for s in CAL_SEEDS:
        for (n, st), share, steps, lr in itertools.product(((80000, 4000), (160000, 8000), (320000, 16000)),
                                                           (0.0, 0.1, 0.25, 0.5), (500, 1000, 2000), (1e-3, 3e-4)):
            out.append(dict(arm="cal", collector="same", loop=FP, seed=s, n_pre=n, steps_pre=st, share=share,
                            steps=steps, lr=lr, rounds=2))
        for share in (0.1, 0.25):
            out.append(dict(arm="cal", collector="same", loop=FP, seed=s, n_pre=160000, steps_pre=8000, share=share,
                            steps=1000, lr=1e-3, rounds=2, config="big"))
    return out


def cells(hub: dict, share_hi: float) -> list:
    """[(settings that differ from the hub, collectors, loops), ...]; the first block holds the primary contrasts."""
    r = hub["share"]
    prim = [("hub", {}, ("informed", "anti"), (FB, FP)),
            ("no_rehearsal", {"share": 0.0}, ("informed",), (FB, FP)),
            ("planted_optimistic_no_rehearsal", {"share": 0.0, "start": "optimistic", "init": "continue"}, ("same",),
             (FB, FP))]
    rest = [("hub", {}, ("same",), (FB, FP, FD)), ("hub", {}, ("informed", "anti"), (FD,)),
            ("hub", {}, ("privileged",), (FP, FD)),
            ("no_rehearsal", {"share": 0.0}, ("same", "anti"), (FB, FP)),
            ("no_rehearsal", {"share": 0.0}, ("same", "informed"), (FD,)),
            ("more_rehearsal", {"share": share_hi}, ("same", "informed", "anti"), (FB, FP)),
            ("exploratory_play", {"extra": "play"}, ("same", "informed"), (FB, FP)),
            ("explore_0.05", {"eps": 0.05}, ("same", "informed"), (FB, FP)),
            ("explore_0.5", {"eps": 0.5}, ("same", "informed"), (FB, FP)),
            ("continued", {"init": "continue"}, ("same", "informed", "anti"), (FB, FP)),
            ("accumulated", {"keep": "all"}, ("same", "informed", "anti"), (FB, FP)),
            ("continued_no_rehearsal", {"init": "continue", "share": 0.0}, ("same", "informed"), (FB, FP)),
            ("planted_optimistic", {"start": "optimistic", "init": "continue"}, ("same",), (FB, FP)),
            ("planted_pessimistic", {"start": "pessimistic", "init": "continue"}, ("same",), (FB, FP)),
            ("planted_pessimistic_no_rehearsal", {"share": 0.0, "start": "pessimistic", "init": "continue"}, ("same",),
             (FB, FP))]
    big = [("bigger_model", {"config": "big"}, ("same", "informed"), (FB, FP))]
    assert 0 < r < share_hi
    return [(prim, PRIMARY_SEEDS), (rest, OTHER_SEEDS), (big, BIG_SEEDS)]


def main_plan(hub: dict, share_hi: float) -> list:
    rows = []
    for i_block, (block, n) in enumerate(cells(hub, share_hi)):
        for s in range(n):
            for arm, diff, colls, loops in block:
                for c, lp in itertools.product(colls, loops):
                    # the bigger model's runs are long: started first within their seeds
                    rows.append((s, -1 if i_block == 2 else i_block,
                                 dict(arm=arm, collector=c, loop=lp, seed=s, **{**hub, **diff},
                                      **({"save_model": True} if s < 2 and i_block != 2 else {}))))
    rows.sort(key=lambda x: (x[0], x[1]))
    return [r for _, _, r in rows]


if __name__ == "__main__":
    kind, dest = sys.argv[1], sys.argv[2]
    kv = dict(a.split("=") for a in sys.argv[3:])
    num = {k: (int(v) if v.isdigit() else float(v)) for k, v in kv.items()}
    if kind == "calibration":
        rows = calibration()
    else:
        hi = num.pop("share_hi")
        rows = main_plan(num, hi)
    with open(dest, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(len(rows), "runs")
