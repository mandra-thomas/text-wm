"""B's frozen probe scorer (wf.research.house.run.score_probes) with one change: the task lines scored are a parameter.

Calibration runs score the neutral line only (roles=("neutral",)), so their score files cannot yield any goal effect or
treatment contrast: no aligned or other row exists. With the default roles the function is B's, line for line (a test
checks the source against B's frozen file, allowing exactly the two changed lines).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from wf.research.house import data as D
from wf.research.house.run import probe_variants

NEUTRAL_ONLY = ("neutral",)
ALL_ROLES = ("aligned", "other", "neutral")


@torch.no_grad()
def score_probes(model, tok, probes, arm, device, out_path: Path, bs: int = 32,
                 roles=("aligned", "other", "neutral")):
    model.eval()
    done = set()
    if out_path.exists():
        raw = out_path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            out_path.write_bytes(raw[: raw.rfind(b"\n") + 1])
        for line in open(out_path):
            try:
                r = json.loads(line); done.add((r["probe_id"], r["role"], r["tag_mode"], r["query_tag"]))
            except Exception:  # noqa: BLE001  (a torn last line from a killed job)
                pass
    jobs = []
    for rec in probes:
        for role in roles:
            for tag_mode, qt in probe_variants(arm):
                if (rec["probe_id"], role, tag_mode, qt) in done:
                    continue
                prefix, succ, fail = D.probe_prompt(rec, role, tag_mode, qt)
                jobs.append((rec, role, tag_mode, qt, prefix, succ, fail))
    f = open(out_path, "a")
    for i in range(0, len(jobs), bs):
        chunk = jobs[i:i + bs]
        seqs, cuts = [], []
        for (_, _, _, _, prefix, succ, fail) in chunk:
            for cand in (succ, fail):
                full = prefix + cand
                enc = tok(full, return_offsets_mapping=True, add_special_tokens=True)
                ids = enc["input_ids"]
                first = next(j for j, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s >= len(prefix))
                strad = any(s < len(prefix) < e for (s, e) in enc["offset_mapping"])
                seqs.append(ids); cuts.append((first, strad))
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        for k, s in enumerate(seqs):
            ids[k, : len(s)] = torch.tensor(s); att[k, : len(s)] = 1
        ids, att = ids.to(device), att.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids=ids, attention_mask=att).logits
        lp = torch.log_softmax(logits.float(), dim=-1)
        for c, (rec, role, tag_mode, qt, prefix, succ, fail) in enumerate(chunk):
            vals = []
            for k in (2 * c, 2 * c + 1):
                first, strad = cuts[k]
                n = len(seqs[k])
                tgt = ids[k, first:n]
                tok_lp = lp[k, first - 1:n - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                vals.append((float(tok_lp.sum()), float(tok_lp[0]), strad, int(tgt[0])))
            (ls, l1s, st_s, t_s), (lf, l1f, st_f, t_f) = vals
            row = {"probe_id": rec["probe_id"], "set": rec["set"], "role": role, "tag_mode": tag_mode,
                   "query_tag": qt, "logp_succ": ls, "logp_fail": lf, "L_full": ls - lf,
                   "first_succ": l1s, "first_fail": l1f, "L_first": l1s - l1f if t_s != t_f else None,
                   "mass_full": math.exp(ls) + math.exp(lf), "straddle": bool(st_s or st_f)}
            f.write(json.dumps(row) + "\n")
        f.flush()
    f.close()
