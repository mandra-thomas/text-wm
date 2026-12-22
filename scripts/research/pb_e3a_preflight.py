"""CPU preflight of PB-E3A's training data (about a minute; run by every job before its first GPU run, and locally).

    python scripts/research/pb_e3a_preflight.py [--tld-run TLD/runs/OLMo-2-0425-1B/LR1/M10/seed3] [--out PRE.json]

Fails (exit 4) if any check fails:
  1. registering PB-E3A's arms leaves every arm of B's table unchanged and adds S5, P5 (same definition as B's) and M10m;
  2. through the wrapped data module, the training data of TLD's M10 (seed 3, LR1) and of B2's S (seed 3, LR1) have the
     data hashes those runs stored (so the wrapper does not touch B's or TLD's arms);
  3. at seed 3 in both worlds, the share of random ("explore") steps is 0.50 +- 0.01 in S5, P5 and M10m, and
     0.20 +- 0.01 in B's S and P;
  4. M10m is built from whole episodes: each episode equals the S5 or the P5 episode of its slot in every field, the
     privileged slots are exactly B's picking stream (TLD's M10 slots), and their share is within 0.10 +- 0.01.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pb_e3a_arms as EA  # noqa: E402

# data hashes stored by the runs themselves (train_meta.json, data_sha)
EXPECTED_DATA_SHA = {
    ("LR1", "M10", 3): "198dc0b5ea0f376bb988ce6cf0757292a5fb47f0b8a3214922cd0bb33ebd9080",   # TLD M10 seed 3
    ("LR1", "S", 3): "8968b25bc2822a679d459464cff34538fc4a8d31375103881061128dbcfba004",     # B2 S seed 3
}
N_TRAIN = 20000


def explore_share(eps_list) -> float:
    ch = [s.chooser for ep in eps_list for s in ep.steps]
    return sum(c == "explore" for c in ch) / len(ch)


def same_episode(a, b) -> bool:
    return (a.gen, a.task, a.layout, a.policy, a.eps) == (b.gen, b.task, b.layout, b.policy, b.eps) and \
        [(s.action, s.obs, s.chooser) for s in a.steps] == [(s.action, s.obs, s.chooser) for s in b.steps]


def run(tld_run: str | None = None, n: int = N_TRAIN) -> dict:
    from wf.research.house import data as D
    before = {k: tuple(v) for k, v in D.ARMS.items()}
    mix_before = dict(D.MIX_LAMBDA)
    EA.register(D)
    res: dict = {"checks": {}}
    c = res["checks"]
    after = {k: tuple(v) for k, v in D.ARMS.items()}
    c["b_arms_unchanged"] = all(after[k] == v for k, v in before.items()) and \
        all(D.MIX_LAMBDA[k] == v for k, v in mix_before.items())
    c["new_arms_defined"] = all(after[a] == EA.NEW_ARMS[a] for a in EA.NEW_ARMS)
    c["p5_is_bs_own"] = before.get("P5") == EA.NEW_ARMS["P5"]

    expected = dict(EXPECTED_DATA_SHA)
    if tld_run:
        expected[("LR1", "M10", 3)] = json.load(open(Path(tld_run) / "train_meta.json"))["data_sha"]
    res["data_sha"] = {}
    for (gen, arm, seed), want in expected.items():
        seqs = D.build_sequences(gen, arm, n, seed)
        got = D.sha256_jsonl([[s.text, s.spans] for s in seqs])
        res["data_sha"][f"{gen}|{arm}|{seed}"] = {"got": got, "expected": want}
        c[f"data_sha_{arm}_{gen}_seed{seed}"] = got == want

    res["explore_share"], res["mixture"] = {}, {}
    for gen in EA.GENS:
        eps = {a: D.episodes_for_seed(gen, a, n, 3) for a in ("S", "P", "S5", "P5", "M10m")}
        for a, el in eps.items():
            sh = explore_share(el)
            target = 0.5 if a in EA.MAIN_ARMS else 0.2
            res["explore_share"][f"{gen}|{a}"] = sh
            c[f"explore_share_{a}_{gen}"] = abs(sh - target) <= 0.01
        pick = EA.mixture_pick(D, gen, n, 3, EA.ETA)
        whole = all(same_episode(m, eps["P5"][i] if pick[i] else eps["S5"][i]) for i, m in enumerate(eps["M10m"]))
        from_p = [i for i, m in enumerate(eps["M10m"]) if m.policy == "priv"]
        share = len(from_p) / n
        tld = D.episodes_for_seed(gen, "M10", n, 3)
        tld_p = [i for i, m in enumerate(tld) if m.policy == "priv"]
        res["mixture"][gen] = {"priv_share": share, "slots_equal_tld_m10": from_p == tld_p}
        c[f"mixture_whole_episodes_{gen}"] = whole
        c[f"mixture_slots_equal_tld_m10_{gen}"] = from_p == tld_p == [int(i) for i in pick.nonzero()[0]]
        c[f"mixture_share_{gen}"] = abs(share - EA.ETA) <= 0.01
        c[f"crn_tasks_layouts_{gen}"] = all((a.task, a.layout) == (b.task, b.layout) == (s.task, s.layout)
                                            for a, b, s in zip(eps["S5"], eps["P5"], eps["S"]))
    res["pass"] = all(c.values())
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tld-run", default=None, help="TLD's stored M10 seed-3 LR1 run folder (its train_meta.json)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run(a.tld_run)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    bad = [k for k, v in res["checks"].items() if not v]
    print("PREFLIGHT", "PASS" if res["pass"] else f"FAIL {bad}")
    return 0 if res["pass"] else 4


if __name__ == "__main__":
    sys.exit(main())
