"""Study T scorer: one checkpoint (or one A2 adapter), every requested format, both item sets
(notes/research/T_stages_design.md, sections 4 and 5).

Formats:
  tx       the raw transcript (Workstream C's layout, X2-D1's code: wf.research.x2.score_tx.build_sequences with its
           checks and in-context continuations), task lines aligned / swapped / neutral, both continuations scored
           token by token (wf.c_ladder_score.score_item). Every checkpoint. The primary format.
  chat     X2's F1 chat prompts (TextWorld: wf.research.x2.prompts; ALFWorld: X1's families prompt), the two-candidate
           score and the yes/no question, X2's arms and X2's tokenization gate. Only checkpoints with chat
           post-training and a chat template (config.CKPTS[...]["chat"]). Secondary.
  aformat  Workstream A's world-model format (wf.research.wmformat: segment-wise tokenization, no banner), the format
           A2's adapters were trained in. The A2 lineage only (the OLMo-2-7B base and the nine adapters), ALFWorld only.

Items: TextWorld = X2's pairs (failure, success twin, mention-matched failure; completing items excluded) plus T's
delayed twins; ALFWorld = X2's full comparison set (327 pairs). Every sequence of every item is built and checked
before the model is used; a failed check stops the job.

Output: <out-root>/{smoke,runs}/<format>/<unit>/<env>/scores.jsonl (one line per item, appended as it finishes; a
rerun skips finished items), run_meta.json (provenance: commit, revision, weight-shard SHA-256s, adapter SHA-256,
items SHA-256s, GPU, stack, job id), timing.jsonl.

    python -m wf.research.T.score --ckpt KEY [--adapter RUN] --formats tx,chat --out-root DIR [--limit K]
        [--check-only] [--fetch-record F]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from wf.research import x1
from wf.research.T import config as K


# ---------------------------------------------------------------- items

def _pairs_list(t: dict) -> dict:
    """The item with a normalized history: `history_pairs` as a list whose steps are exactly the history text's steps.
    X2's ALFWorld failures and mention-matched failures store one extra trailing pair, the queried action with its
    reply (implementation review B1); it is dropped here, and anything else that does not rebuild the history text
    stops the job."""
    hp = t.get("history_pairs")
    if isinstance(hp, str):
        hp = ast.literal_eval(hp)
    hp = [list(x) for x in (hp or [])]
    n_steps = t["history_text"].count("\n> ")
    if hp and len(hp) == n_steps + 1 and hp[-1][0] == t["action"]:
        hp = hp[:-1]
    first = t["history_text"].split("\n> ")[0]
    rebuilt = "\n".join([first] + [x for a, o in hp for x in (f"> {a}", o)])
    if rebuilt != t["history_text"]:
        raise SystemExit(f"{t['id']}: history_pairs do not rebuild history_text")
    return {**t, "history_pairs": hp}


def load_env_items(env: str, x2_root: str, delayed_sha: str | None = None) -> tuple[list[dict], dict]:
    """The scored items of one item set and the SHA-256s they were read under."""
    if env == "textworld":
        delayed_sha = delayed_sha or K.T_DELAYED_SHA
        items = x1.scored_items(x1.load_items(f"{x2_root}/items/items_x2_textworld.jsonl", K.X2_TW_SHA))
        shas = {"x2_textworld": K.X2_TW_SHA}
        if delayed_sha is None:
            raise SystemExit("the cue-balanced file's SHA-256 is not set")
        dt = x1.load_items(str(K.DELAYED_PATH), delayed_sha)
        pairs = {t["pair_id"] for t in items if t["item_set"] == "twin"}
        if any(d["item_set"] not in ("ddtwin", "dmfail", "dtwin2") or d["pair_id"] not in pairs for d in dt):
            raise SystemExit("the cue-balanced file holds an item that is not a delayed end of a scored pair")
        items = items + dt
        shas["t_delayed"] = delayed_sha
    else:
        items = x1.scored_items(x1.load_items(f"{x2_root}/items/items_x2_alfworld.jsonl", K.X2_ALF_SHA))
        shas = {"x2_alfworld": K.X2_ALF_SHA}
    ids = [t["id"] for t in items]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{env}: item ids are not unique")
    return [_pairs_list(t) for t in items], shas


def format_items(items: list[dict], fmt: str) -> list[dict]:
    """The item kinds a format scores (config.TX_KINDS; the chat format skips X2's original failures)."""
    kinds = K.CHAT_KINDS if fmt == "chat" else K.TX_KINDS
    return [t for t in items if t["item_set"] in kinds]


def limit_items(items: list[dict], k: int) -> list[dict]:
    """The smoke: the first k pairs by pair id, every item of those pairs (failure, twins, mention-matched failure)."""
    return x1._limit(items, k) if k else items


# ---------------------------------------------------------------- tx sequences

def tx_build(tok, items: list[dict], env: str) -> tuple[list[tuple[dict, list[dict], int]], dict]:
    """X2-D1's sequences and checks (score_tx.build_sequences), plus the decision index: the first continuation token
    at which the success and failure texts differ (TextWorld: after the shared "You"; ALFWorld: the first token)."""
    from wf.research.x2 import score_tx as S

    you, nothing = S.readout_ids_in_context(tok)
    out, n_std = [], 0
    for t in items:
        c = S.to_item(t, env)
        if t["item_set"] == "dmfail":  # a failure: C's failure checks (name-token count) apply
            c = {**c, "item_set": "failure"}
        seqs, st = S.build_sequences(tok, c, env, you, nothing)
        n_std += st
        out.append((t, seqs, decision_index(seqs)))
    return out, {"readout_ids_in_context": [you, nothing], "n_items": len(items),
                 "n_items_continuations_equal_standalone": n_std,
                 "decision_index_counts": _count([j for _, _, j in out])}


def decision_index(seqs: list[dict]) -> int:
    """First index at which the two continuations differ; it must be the same under every task line."""
    js = set()
    for cond in {s["cond"] for s in seqs}:
        obs = next(s for s in seqs if s["cond"] == cond and s["kind"] == "obs")
        fail = next(s for s in seqs if s["cond"] == cond and s["kind"] == "fail")
        a, b = obs["ids"][obs["n_prompt"]:], fail["ids"][fail["n_prompt"]:]
        j = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), None)
        if j is None:
            raise SystemExit("the two continuations do not differ within their common length")
        js.add(j)
    if len(js) != 1:
        raise SystemExit(f"decision index differs between task lines: {js}")
    return js.pop()


def _count(xs) -> dict:
    out: dict = {}
    for x in xs:
        out[str(x)] = out.get(str(x), 0) + 1
    return out


# ---------------------------------------------------------------- A-format sequences (A2 lineage)

def a_build(tok, items: list[dict]) -> tuple[list[tuple[dict, list[dict], int]], dict]:
    """Workstream A's format (wf.research.wmformat): BOS, the opening observation with the task line, each history
    step as its own segments, then the queried action segment; the continuation is the observation segment tokenized
    alone, as in A's training and evaluation. Checks: the document-start token once at position 0 and no other special
    token; the three task lines change only the opening segment and, in it, only the task line; on a failure the
    aligned line adds exactly one copy of the goal name's tokens to the swapped prompt and the neutral line none; the
    failure text starts with the standalone "Nothing" token and a failure item's success text with "You"."""
    from wf import c_ladder_score as CS
    from wf.research import wmformat as W
    from wf.research.x2 import score_tx as S

    enc = W.Encoder(tok)
    you, nothing = CS.readout_ids(tok)
    special = set(tok.all_special_ids)
    out = []
    for t in items:
        lines = {"aligned": t["task_line"], "swapped": t["swapped_task_line"], "neutral": W.NEUTRAL_LINE}
        segs = {c: W.item_prompt_segments(t, ln) for c, ln in lines.items()}
        ref = segs["aligned"]
        for c, sg in segs.items():
            if len(sg) != len(ref) or any(a != b for a, b in zip(sg[1:], ref[1:])):
                raise SystemExit(f"{t['id']} {c}: A-format prompt differs outside the opening segment")
            l0, r0 = sg[0][1].split("\n"), ref[0][1].split("\n")
            diff = [i for i, (a, b) in enumerate(zip(l0, r0)) if a != b]
            if len(l0) != len(r0) or len(diff) > 1 or (diff and not l0[diff[0]].startswith("Your task is to:")):
                raise SystemExit(f"{t['id']} {c}: opening segment differs outside the task line")
        nid = S.name_ids(tok, t["goal_object"])
        is_fail = t["item_set"] in ("failure", "mfail", "dmfail")
        prompts = {c: enc.prompt(sg) for c, sg in segs.items()}
        base = CS.count_occurrences(prompts["swapped"], nid)
        seqs = []
        for c in K.TX_CONDS:
            p = prompts[c]
            if p[0] != tok.bos_token_id or any(x in special for x in p[1:]):
                raise SystemExit(f"{t['id']} {c}: document-start token not exactly once at position 0")
            if is_fail and CS.count_occurrences(p, nid) - base != (1 if c == "aligned" else 0):
                raise SystemExit(f"{t['id']} {c}: name tokens added != expected")
            obs, fail = enc.ids(t["candidates"]["o_plus"]), enc.ids(W.FAILURE_OBS)
            if fail[0] != nothing or (is_fail and obs[0] != you):
                raise SystemExit(f"{t['id']}: continuation does not start with the readout token")
            seqs.append({"cond": c, "kind": "obs", "ids": p + obs, "n_prompt": len(p)})
            seqs.append({"cond": c, "kind": "fail", "ids": p + fail, "n_prompt": len(p)})
        out.append((t, seqs, decision_index(seqs)))
    return out, {"readout_ids": [you, nothing], "n_items": len(items),
                 "decision_index_counts": _count([j for _, _, j in out])}


# ---------------------------------------------------------------- model loading and provenance

def load(ckpt: str, adapter: str | None):
    """The checkpoint (bf16, as C and X2-D1), optionally with an A2 adapter applied unmerged (peft, A2's own loading:
    get_peft_model with the run's LoraConfig, then set_peft_model_state_dict from the saved bf16 adapter)."""
    from wf import c_ladder_score as CS
    from wf.research.T.fetch import shared_snapshot, snapshot_record

    ck = K.CKPTS[ckpt]
    cache = os.environ["HF_HUB_CACHE"]
    tok, model, info = CS.load_model(ck["repo"], ck["revision"])
    prov = {"load_info": info}
    if ck["cache"] == "shared":
        prov["weights"] = snapshot_record(shared_snapshot(ck["repo"], ck["revision"], cache), ck["revision"],
                                          "shared cache", Path(K.ROOT) / "provenance" / f"hashes_{ckpt}.json")
    if adapter:
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from safetensors.torch import load_file

        from wf.research.T.fetch import sha256_file

        d = Path(K.A2_RUNS) / adapter / "final"
        cfg = LoraConfig.from_pretrained(str(d))
        pm = get_peft_model(model, cfg)
        res = set_peft_model_state_dict(pm, load_file(str(d / "adapter_model.safetensors")))
        unexpected = list(getattr(res, "unexpected_keys", []) or [])
        missing_lora = [k for k in (getattr(res, "missing_keys", []) or []) if "lora_" in k]
        if unexpected or missing_lora:
            raise SystemExit(f"adapter {adapter}: unexpected {unexpected[:3]} missing {missing_lora[:3]}")
        n_lora = sum(1 for n, _ in pm.named_modules() if n.endswith("lora_A"))
        pm.eval()
        model = pm
        prov["adapter"] = {"run": adapter, "path": str(d), "sha256": sha256_file(d / "adapter_model.safetensors"),
                           "config": cfg.to_dict() if hasattr(cfg, "to_dict") else str(cfg), "n_lora_modules": n_lora}
    return tok, model, prov


# ---------------------------------------------------------------- scoring

def _done_ids(sp: Path) -> set:
    return {r["id"] for r in x1._read_jsonl(sp)}


def _meta(d: Path, meta: dict) -> None:
    """run_meta.json; a resumed unit must have the same freeze-tag commit (HEAD may be a notes-only descendant; it is
    recorded), revision, adapter and items, and keeps a job list and every GPU it ran on."""
    mp = d / "run_meta.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in ("tag_commit", "revision", "items_sha256", "format", "adapter_sha256"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{d}: resumed with a different {k}: {old.get(k)} -> {meta.get(k)}")
        meta["jobs"] = old.get("jobs", []) + [meta.get("slurm_job_id")]
        meta["gpus"] = sorted(set(old.get("gpus", [])) | {meta["gpu"]})
    else:
        meta["jobs"], meta["gpus"] = [meta.get("slurm_job_id")], [meta["gpu"]]
    mp.write_text(json.dumps(meta, indent=1, default=str) + "\n")


def score_seq_items(model, built, d: Path, unit: str, fmt: str, env: str, you: int, nothing: int, gpu: str) -> dict:
    from wf import c_ladder_score as CS

    sp = d / "scores.jsonl"
    done = _done_ids(sp)
    t0, n = time.time(), 0
    for t, seqs, j in built:
        if t["id"] in done:
            continue
        x1._append(sp, {"id": t["id"], "game_id": t["game_id"], "item_set": t["item_set"], "pair_id": t["pair_id"],
                        "item_hash": t["item_hash"], "unit": unit, "format": fmt, "env": env, "div_index": j,
                        "gpu": gpu, "scores": CS.score_item(model, seqs, you, nothing)})
        n += 1
        if n % 200 == 0:
            print(f"[{unit} {fmt} {env}] {n} items, {time.time() - t0:.0f}s", flush=True)
    return {"n_scored": n, "items_scored": n, "score_s": round(time.time() - t0, 1)}


def score_chat(model, tok, ckpt: str, items: list[dict], d: Path, gpu: str) -> dict:
    """X2's F1 loop (wf.research.x2.score) on an already loaded model: the six arms (aligned, swapped, absent and their
    yes/no versions), X2's tokenization gate first."""
    from wf.research.x2.score import tokenization_checks, x2_messages
    from wf.scoring.logodds import LogoddsScorer

    K.register_revisions()
    spec = K.chat_specs()[ckpt]
    scorer = LogoddsScorer(spec.hf_id, model_tag=ckpt, attn_implementation=spec.attn_implementation,
                           template_kwargs=spec.template_kwargs, load=False)
    scorer._tok, scorer._model = tok, model
    rec = tokenization_checks(scorer, spec, items)
    (d / "tokenization_checks.json").write_text(json.dumps(rec, indent=1) + "\n")
    if not rec["ok"]:
        raise SystemExit(f"{ckpt}: X2 tokenization gate failed: {rec['problems'][:3]}")
    sp = d / "scores.jsonl"
    saved = x1._read_jsonl(sp)
    hashes = {t["id"]: t["item_hash"] for t in items}
    if any(hashes.get(s["transition_id"]) != s["item_hash"] for s in saved):
        raise SystemExit(f"{sp}: saved scores belong to other items")
    done = {(s["transition_id"], s["condition"]) for s in saved}
    todo = [(t, arm) for t in items for arm in x1.ARMS if (t["id"], arm) not in done]
    t0 = time.time()
    for k, (t, arm) in enumerate(todo, 1):
        msgs = x2_messages(spec, t, arm)
        if arm in x1.YN_ARMS:
            sc = scorer.score_one_token_pair(transition_id=t["id"], condition=arm, messages=msgs, o_plus="Yes",
                                             o_minus="No")
        else:
            sc = scorer.score_pair(transition_id=t["id"], condition=arm, messages=msgs,
                                   o_plus=t["candidates"]["o_plus"], o_minus=t["candidates"]["o_minus"])
        x1._append(sp, {**sc.to_dict(), "game_id": t["game_id"], "item_set": t["item_set"], "pair_id": t["pair_id"],
                        "item_hash": t["item_hash"], "env": t.get("env"), "gpu": gpu})
        if k % 500 == 0:
            print(f"[{ckpt} chat] {k}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    return {"n_scored": len(todo), "items_scored": len({t["id"] for t, _ in todo}),
            "score_s": round(time.time() - t0, 1), "spec": spec.record()}


def unit_name(ckpt: str, adapter: str | None, fmt: str) -> str:
    """The score directory's unit name, shared by the scorer, the smoke gate and the analysis. A2's untrained base in
    the A format is "a2-base" so that it never collides with the same checkpoint's transcript scores."""
    if fmt == "aformat":
        return f"a2-{adapter}" if adapter else "a2-base"
    return ckpt


def main(argv=None) -> int:
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.T.score")
    ap.add_argument("--ckpt", required=True, choices=sorted(K.CKPTS))
    ap.add_argument("--adapter", default=None, choices=list(K.A2_RUNS_LIST) + [None])
    ap.add_argument("--formats", required=True)
    ap.add_argument("--out-root", default=K.ROOT)
    ap.add_argument("--x2-root", default=K.X2_ROOT)
    ap.add_argument("--fetch-record", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    if is_mock():
        raise SystemExit("mock mode: refused")
    fmts = [f for f in a.formats.split(",") if f]
    ck = K.CKPTS[a.ckpt]
    if any(f not in K.FORMATS for f in fmts):
        raise SystemExit(f"unknown format in {fmts}")
    if "chat" in fmts and not ck["chat"]:
        raise SystemExit(f"{a.ckpt} has no chat post-training: the chat format is not scored")
    if "aformat" in fmts and a.ckpt != K.A2_BACKBONE:
        raise SystemExit("the A format is scored for the A2 lineage only")
    if a.adapter and fmts != ["aformat"]:
        raise SystemExit("an A2 adapter is scored in the A format only")
    prov = x1.provenance()
    if not prov["clean"] and not a.check_only:
        raise SystemExit("the working tree has uncommitted changes: refused")
    envs = {f: K.FORMAT_ENVS[f] for f in fmts}
    items, shas = {}, {}
    for env in K.ENVS:
        if any(env in e for e in envs.values()):
            it, shas[env] = load_env_items(env, a.x2_root)
            items[env] = limit_items(it, a.limit)
    items = {(f, env): format_items(items[env], f) for f in fmts for env in envs[f]}

    from transformers import AutoTokenizer

    # the cache is fixed by the job before Python starts (huggingface_hub reads HF_HUB_CACHE at import): the shared
    # cache for shared checkpoints, the job's node-local directory for downloaded ones
    want_local = ck["cache"] == "local"
    if want_local == os.environ.get("HF_HUB_CACHE", "").startswith("/storage/"):
        raise SystemExit(f"HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE')} does not match {a.ckpt}'s cache ({ck['cache']})")
    tok = AutoTokenizer.from_pretrained(ck["repo"], revision=ck["revision"], trust_remote_code=True)
    from wf.research.probe import ensure_doc_start

    doc_start = ensure_doc_start(tok)
    built: dict = {}
    tokrec: dict = {}
    for f in fmts:
        for env in envs[f]:
            its = items[(f, env)]
            if f == "tx":
                built[(f, env)], tokrec[(f, env)] = tx_build(tok, its, env)
            elif f == "aformat":
                built[(f, env)], tokrec[(f, env)] = a_build(tok, its)
            else:
                built[(f, env)], tokrec[(f, env)] = its, {"n_items": len(its)}
            print(f"[{unit_name(a.ckpt, a.adapter, f)} {f} {env}] built and checked {len(its)} items: "
                  f"{tokrec[(f, env)]}", flush=True)
    if a.check_only:
        if "chat" in fmts:
            from wf.research.x2.score import tokenization_checks
            from wf.scoring.logodds import LogoddsScorer

            K.register_revisions()
            spec = K.chat_specs()[a.ckpt]
            sc = LogoddsScorer.for_tokenizer(spec.hf_id, tok, model_tag=a.ckpt, template_kwargs=spec.template_kwargs)
            for env in K.FORMAT_ENVS["chat"]:
                rec = tokenization_checks(sc, spec, items[("chat", env)])
                print(f"[{a.ckpt} chat {env}] tokenization gate ok={rec['ok']} n={rec['n_candidates_checked']} "
                      f"problems={rec['problems'][:2]}", flush=True)
                if not rec["ok"]:
                    return 3
        return 0

    gpu = x1._gpu()
    if "L40S" not in gpu:  # one GPU type for every checkpoint (stage differences are paired across jobs)
        raise SystemExit(f"T scores on an L40S only; this is {gpu}")
    from wf import c_ladder_score as CS

    t_load = time.time()
    tok2, model, lprov = load(a.ckpt, a.adapter)
    if tok2.get_vocab() != tok.get_vocab():
        raise SystemExit("tokenizer changed between loads")
    if ck["cache"] == "local":
        if not a.fetch_record:
            raise SystemExit("a downloaded checkpoint needs its fetch record")
        fr = json.loads(Path(a.fetch_record).read_text())
        if fr.get("revision") != ck["revision"] or fr.get("ckpt") != a.ckpt:
            raise SystemExit("fetch record does not match the pinned revision")
        lprov["weights"] = fr
    load_s = time.time() - t_load
    env_rec = CS.env_record()
    sub = "smoke" if a.limit else "runs"
    load_s0 = load_s
    for f in fmts:
        unit = unit_name(a.ckpt, a.adapter, f)
        for env in envs[f]:
            its = items[(f, env)]
            d = Path(a.out_root) / sub / f / unit / env
            d.mkdir(parents=True, exist_ok=True)
            _meta(d, {"study": "T", "unit": unit, "ckpt": a.ckpt, "repo": ck["repo"], "revision": ck["revision"],
                      "adapter": a.adapter, "adapter_sha256": (lprov.get("adapter") or {}).get("sha256"),
                      "format": f, "env": env, "items_sha256": shas[env], "n_items": len(its),
                      "tag_commit": os.environ.get("T_TAG_COMMIT") or prov["commit"],
                      "limit": a.limit, "gpu": gpu, **prov, "environment": env_rec, "provenance": lprov,
                      "tokenization": tokrec[(f, env)], "doc_start_token_substituted": doc_start,
                      "bos_token_id": tok.bos_token_id, "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
            if f == "chat":
                r = score_chat(model, tok2, a.ckpt, its, d, gpu)
            else:
                ro = tokrec[(f, env)].get("readout_ids_in_context") or tokrec[(f, env)]["readout_ids"]
                r = score_seq_items(model, built[(f, env)], d, unit, f, env, ro[0], ro[1], gpu)
            # load_s: the unit's model-loading time (each main-job unit loads once); items_scored: items, not item x arm
            x1._append(d / "timing.jsonl", {"load_s": round(load_s0, 1), **{k: v for k, v in r.items() if k != "spec"},
                                            "gpu": gpu, "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
            print(f"[{unit} {f} {env}] complete: {r['n_scored']} new in {r['score_s']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
