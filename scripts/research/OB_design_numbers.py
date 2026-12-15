"""The numbers quoted in notes/research/OB_design.md (CPU; no model): exact references over the evaluation U items,
item-set counts, token lengths and padded tokens per step for one seed's episodes, and the matching check on that seed.

    python scripts/research/OB_design_numbers.py --eval ob_eval.jsonl --practice ob_practice.jsonl \
        --episodes seed1701.jsonl.gz --tokenizer tokenizer.json --out notes/research/OB_design_numbers.json

--tokenizer is Qwen3-1.7B-Base's tokenizer.json at the pinned revision (the `tokenizers` package reads it); token
counts use no special tokens, as the Qwen tokenizer adds none.
"""
from __future__ import annotations

import argparse
import collections
import json

import numpy as np

from wf.research.ob import analysis as A
from wf.research.ob import config as C
from wf.research.ob import data as D
from wf.research.ob import episodes as EP
from wf.research.ob import matching as M


def padded_tokens_per_step(lengths: list[int], bs: int, group: int, seed: int = 0) -> float:
    """Mean padded tokens a step under wf.research.ob.run.length_grouped_batches (replicated without torch)."""
    rng = np.random.default_rng([seed, 5, 1])
    idx = rng.permutation(len(lengths))
    tot, nb = 0, 0
    for c in range(0, len(idx), bs * group):
        chunk = sorted(idx[c:c + bs * group], key=lambda j: lengths[j])
        for i in range(0, len(chunk), bs):
            b = chunk[i:i + bs]
            mb = [b[k:k + C.RECIPE["micro_bs"]] for k in range(0, len(b), C.RECIPE["micro_bs"])]
            tot += sum(len(m) * max(lengths[j] for j in m) for m in mb)
            nb += 1
    return tot / nb


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--practice", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    evalp = [json.loads(l) for l in open(a.eval)]
    practice = [json.loads(l) for l in open(a.practice)]
    out = {"eval_counts": dict(collections.Counter(p["set"] for p in evalp)),
           "eval_u_matched": int(sum(bool(p.get("n0_matched")) for p in evalp if p["set"] == "u")),
           "practice_counts": dict(collections.Counter(p["set"] for p in practice)),
           "exact": A.item_exact(evalp)}
    pu = np.array([p["reference_p"] for p in evalp if p["set"] == "u"])
    out["eval_u_reference"] = {"mean": float(pu.mean()), "p5": float(np.percentile(pu, 5)),
                               "median": float(np.median(pu)), "p95": float(np.percentile(pu, 95)),
                               "K_mean": float(np.mean([p["K"] for p in evalp if p["set"] == "u"]))}
    out["exact_ratio_M25_P"] = out["exact"]["M25"]["excess"] / out["exact"]["P"]["excess"]
    eps = EP.read(a.episodes)
    out["episodes"] = {"n": len(eps), "classes": dict(collections.Counter(e["cls"] for e in eps)),
                       "T": dict(sorted(collections.Counter(e["T"] for e in eps).items())),
                       "unseen_allowed_share": float(np.mean([e["allowed"] for e in eps if e["cls"] == "unseen"])),
                       "p_positive_mean": float(np.mean([e["p"] for e in eps if e["p"] > 0])),
                       "p_se_max": float(max(e["p_se"] for e in eps)),
                       "coupled_goal_takes_expected": float(sum(e["cls"] == "unseen" and 0 < e["p"] < 1 and
                                                                e["task"][0] == "goal" and e["task"][1] in e["unseen"]
                                                                for e in eps) / 8),
                       "coupled_case_share": float(np.mean([e["cls"] == "unseen" and 0 < e["p"] < 1 and
                                                            e["task"][0] == "goal" and e["task"][1] in e["unseen"]
                                                            for e in eps]))}
    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
        seqs = D.arm_sequences(eps, "S")
        L = [len(tok.encode(s.text, add_special_tokens=False).ids) for s in seqs]
        out["tokens"] = {"mean": float(np.mean(L)), "max": int(max(L)), "p99": float(np.percentile(L, 99)),
                         "total_per_epoch": int(sum(L)),
                         "padded_per_step_grouped": padded_tokens_per_step(L, C.RECIPE["bs"], 50),
                         "dr3_padded_per_step": 64 * 90}
        out["tokens"]["ratio_to_dr3"] = out["tokens"]["padded_per_step_grouped"] / out["tokens"]["dr3_padded_per_step"]
        steps = int(np.ceil(len(eps) / C.RECIPE["bs"])) * C.RECIPE["epochs"]
        out["cost"] = {"steps": steps, "dr3_run_sec": 219,
                       "token_scaled_train_sec": 0.2855 * steps * out["tokens"]["ratio_to_dr3"]}
        sl = [len(tok.encode(D.probe_prompt(p, "neutral")[0], add_special_tokens=False).ids) for p in evalp]
        out["eval_prompt_tokens_mean"] = float(np.mean(sl))
    out["support"] = M.support_report(eps, evalp)
    rep = M.report_seed(a.episodes)
    v = M.verdict(rep)
    out["matching"] = {"pass": v["pass"], "failures": v["failures"], "success_rate": rep["success_rate"],
                       "goal_take_rate": rep["goal_take_rate"],
                       "law": {arm: {k: {"diff": x["diff"], "z": x["z"]} for k, x in law.items()}
                               for arm, law in rep["law"].items()},
                       "outcome": {arm: {k: {"diff": x["diff"], "z": x["z"]} for k, x in o.items()}
                                   for arm, o in rep["outcome"].items()},
                       "manipulation": rep["manipulation"], "identical": rep["identical"]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("eval_counts", "exact_ratio_M25_P")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
