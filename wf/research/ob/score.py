"""Score OB probes with a (LoRA) world model: log-probabilities of the success and failure replies after
"> pick up the X", under each task line in `roles` (wf.research.ob.data.probe_prompt).

The mechanics are B's frozen scorer's (wf.research.dr3.score, itself B's), except that the log-softmax is taken over
the candidate's positions only (identical values, far less memory for OB's longer prompts): the candidate's tokens are those whose first
character lies at or after the end of the prefix; their log-probabilities are summed (L_full = success minus failure,
in nats); the first token's difference is L_first; `straddle` records a token crossing the prefix boundary (the smoke
gate requires none). Resumable: rows already in the output file are skipped; a torn last line is dropped.

Contrast-blind use: roles=("neutral",) writes no aligned or swapped row, so no goal effect can be computed from it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from wf.research.ob import data as D

ALL_ROLES = D.ROLES
NEUTRAL_ONLY = ("neutral",)


@torch.no_grad()
def score_probes(model, tok, probes, device, out_path: Path, roles=ALL_ROLES, bs: int = 16):
    model.eval()
    done = set()
    if out_path.exists():
        raw = out_path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            out_path.write_bytes(raw[: raw.rfind(b"\n") + 1])
        for line in open(out_path):
            try:
                r = json.loads(line); done.add((r["probe_id"], r["role"]))
            except Exception:  # noqa: BLE001
                pass
    jobs = []
    for rec in probes:
        for role in roles:
            if (rec["probe_id"], role) in done:
                continue
            prefix, succ, fail = D.probe_prompt(rec, role)
            jobs.append((rec, role, prefix, succ, fail))
    f = open(out_path, "a")
    for i in range(0, len(jobs), bs):
        chunk = jobs[i:i + bs]
        seqs, cuts = [], []
        for (_, _, prefix, succ, fail) in chunk:
            for cand in (succ, fail):
                enc = tok(prefix + cand, return_offsets_mapping=True, add_special_tokens=True)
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
        for c, (rec, role, prefix, succ, fail) in enumerate(chunk):
            vals = []
            for k in (2 * c, 2 * c + 1):
                first, strad = cuts[k]
                n = len(seqs[k])
                tgt = ids[k, first:n]
                # log-softmax over the candidate's positions only (the same values as over the whole sequence)
                lp = torch.log_softmax(logits[k, first - 1:n - 1].float(), dim=-1)
                tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                vals.append((float(tok_lp.sum()), float(tok_lp[0]), strad, int(tgt[0])))
            (ls, l1s, st_s, t_s), (lf, l1f, st_f, t_f) = vals
            row = {"probe_id": rec["probe_id"], "set": rec["set"], "role": role, "logp_succ": ls, "logp_fail": lf,
                   "L_full": ls - lf, "first_succ": l1s, "first_fail": l1f,
                   "L_first": l1s - l1f if t_s != t_f else None, "mass_full": math.exp(ls) + math.exp(lf),
                   "straddle": bool(st_s or st_f)}
            f.write(json.dumps(row) + "\n")
        f.flush()
    f.close()
