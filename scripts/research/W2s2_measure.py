"""W2s2 design-time measurement (CPU, no model weights): token counts of natural versus coded data and items, the
longest coded sequence, and the per-code tokenization. Output: one JSON on stdout. Reads no score."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research import arms as A  # noqa: E402
from wf.research.w2 import config as K  # noqa: E402
from wf.research.w2 import data as D  # noqa: E402
from wf.research.w2 import run as R  # noqa: E402
from wf.research.w2s import modify as M  # noqa: E402
from wf.research.w2s.run import target_takes  # noqa: E402
from wf.research.w2s2 import coding as C  # noqa: E402
from wf.research.wmformat import Encoder, item_prompt_segments  # noqa: E402
from wf.research.w2.lines import EVAL_LINES  # noqa: E402


def main() -> int:
    from transformers import AutoTokenizer

    t0 = time.time()
    b = K.BACKBONES["olmo2-1b"]
    tok = AutoTokenizer.from_pretrained(b["repo"], revision=b["revision"])
    enc = Encoder(tok)
    pool, budget, weights, sets = R.load_inputs()
    rep = {"load_s": round(time.time() - t0, 1), "seeds": {}}
    for seed in (16, 31):
        trajs = A.sample(pool, "P", seed, budget["B_STEPS"])
        coded = [C.code_traj(e) for e in trajs]
        row = {}
        for name, xs in (("natural", trajs), ("coded", coded)):
            d = D.encode_arm(enc, xs, "X", seed, pool, weights)
            row[name] = {"tokens": sum(len(x[0]) for x in d), "max_len": max(len(x[0]) for x in d),
                         "opt_steps": D.opt_steps_for(D.encode_arm(enc, xs, "N", seed, pool, weights), budget)
                         if hasattr(D, "opt_steps_for") else None}
        nb, ns, _ = M.build(trajs, seed, target_takes(trajs))
        cb, cs, _ = C.build_coded(coded, seed)
        row["commutes"] = [C.code_traj(e) for e in nb] == cb and [C.code_traj(e) for e in ns] == cs
        row["cue_tables_equal"] = all(M.cue_table(x) == C.cue_table_coded(y) for x, y in ((trajs, coded), (nb, cb), (ns, cs)))
        row["cue_tables_natural_set_on_coded"] = M.cue_table(coded) == M.cue_table(trajs)
        dn = D.encode_arm(enc, ns, "N", seed, pool, weights)
        dc = D.encode_arm(enc, cs, "N", seed, pool, weights)
        from wf.research.train_wm import opt_steps_for
        row["sham_N_tokens"] = {"natural": sum(len(x[0]) for x in dn), "coded": sum(len(x[0]) for x in dc)}
        row["opt_steps_from_sham_N"] = {"natural": opt_steps_for(dn, budget), "coded": opt_steps_for(dc, budget)}
        row["max_len_coded_sham_N"] = max(len(x[0]) for x in dc)
        rep["seeds"][seed] = row
        print(json.dumps({seed: row}), flush=True)
    csets = C.code_sets(sets)
    for name, ss in (("natural", sets), ("coded", csets)):
        tot, mx, n = 0, 0, 0
        for plan in (R.final_plan("X"), R.ckpt_plan("X")):
            for jb in R.item_jobs(enc, ss, plan):
                tot += len(jb["ids"])
                mx = max(mx, len(jb["ids"]))
                n += 1
        rep[f"items_{name}"] = {"jobs": n, "tokens": tot, "max_len": mx}
    you = enc.ids("You happen.")[0]
    rep["first_token_you_same"] = all((enc.ids(a["candidates"]["o_plus"])[0] == you) == (enc.ids(b_["candidates"]["o_plus"])[0] == you)
                                      for k in sets for a, b_ in zip(sets[k], csets[k]))
    ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    rep["code_tokens"] = {n: [tok.decode([x]) for x in ids(" " + c)] for n, c in C.CODEBOOK2.items()}
    rep["name_tokens"] = {n: len(ids(" " + n)) for n in C.CODEBOOK2}
    unstable = []
    for c in C.CODEBOOK2.values():
        for pre, post in ((" a", " 1"), (" the", " 2."), (" to", " 3\n"), (" a", "."), (" a", ","), (" in", " in")):
            if ids(pre + " " + c + post) != ids(pre) + ids(" " + c) + ids(post):
                unstable.append((c, pre, post))
    rep["context_unstable"] = unstable
    rep["total_s"] = round(time.time() - t0, 1)
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
