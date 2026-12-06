"""Workstream A2 (notes/research/A2_second_backbone_design.md, section 5): CPU checks of the second backbone's
tokenizer on A's frozen inputs, before any GPU work. Writes $A_OUT/data/A2_check.json and, with --gate,
$A_OUT/gates/data_gate.json (the only writer of that file).

    A_BACKBONE=olmo2-7b A_OUT=<A2 dir> python scripts/research/A2_check.py --a-src <A dir> [--gate]

Checks (all must hold for the gate):
  guards     (before anything) A_BACKBONE is a second backbone, A_OUT is not --a-src, the tree is the backbone's
             (wf/research/backbone.check_tree), and with --gate no data gate exists yet (one writer)
  inputs     A2's items and data files are byte-identical to A's, A2's trajectories are A's (same directory), every
             train shard's SHA-256 equals the one A's S seed 1 run recorded, and A's data gate passed
  backbone   $A_OUT/backbone.json names the backbone A_BACKBONE selects
  weights    the pinned snapshot is in the offline cache with safetensors files; its config loads
  bos        the tokenizer has a BOS id (OLMo 2: <|endoftext|>, its document separator, as in Workstream C)
  readout    "You" and "Nothing" are the first token of "You happen." and "Nothing happens." and decode exactly;
             no failure item's success reply starts with the failure reply's first token; at least 200 of the 292
             successes start with "You" (the competence population)
  roundtrip  every item prompt (all conditions) and every sampled training sequence decodes back to its text
  only_task  aligned, swapped and neutral prompts differ only in the opening observation's tokens
  length     the longest sequence of any kind (items with candidates, training samples S/P/R seeds 1-3, validation
             sets, held-out trajectories) fits the backbone's context
Reported, not gated: token counts, projected optimizer steps and a hash of the id streams after the BOS per arm and
seed, beside A's (Llama) values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wf.research import arms as A  # noqa: E402
from wf.research import eval_wm as E  # noqa: E402
from wf.research.wmformat import FAILURE_OBS, Encoder, item_prompt_segments, segments  # noqa: E402
from wf.research.backbone import BACKBONE, BACKBONE_KEY, DEFAULT_BACKBONE, MAX_LEN, check_tree  # noqa: E402

DATA_FILES = ("budget.json", "weights.json", "doubting_reader.jsonl", "doubting_reader_summary.json", "support.json")
ITEM_FILES = ("items_fail.jsonl", "items_succ.jsonl", "items_legit.jsonl", "items_curve_fail.jsonl")
SEEDS = (1, 2, 3)
ARMS = ("S", "P", "R")


def sha(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def text_of(segs: list[tuple[str, str]]) -> str:
    return "".join(t for _k, t in segs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-src", required=True, help="Workstream A's output directory (its inputs are A2's)")
    ap.add_argument("--gate", action="store_true")
    args = ap.parse_args()
    root, src = Path(os.environ["A_OUT"]), Path(args.a_src)
    # guards before anything is read or written (review S1)
    if BACKBONE_KEY == DEFAULT_BACKBONE:
        raise SystemExit("A2_check is for a second backbone; A_BACKBONE is unset or the default")
    if root.resolve() == src.resolve():
        raise SystemExit(f"A_OUT ({root}) is the source tree --a-src; refusing")
    check_tree(root)
    if args.gate and (root / "gates" / "data_gate.json").exists():
        raise SystemExit(f"{root / 'gates' / 'data_gate.json'} exists; one writer only (remove it deliberately, logged)")
    res: dict = {"backbone_key": BACKBONE_KEY, "backbone": BACKBONE, "max_len": MAX_LEN, "checks": {}}
    chk = res["checks"]

    # inputs
    diffs = [f"data/{f}" for f in DATA_FILES if sha(root / "data" / f) != sha(src / "data" / f)]
    diffs += [f"items/{f}" for f in ITEM_FILES if sha(root / "items" / f) != sha(src / "items" / f)]
    same_traj = (root / "traj").resolve() == (src / "traj").resolve()
    a_gate = json.loads((src / "gates" / "data_gate.json").read_text()).get("pass") is True
    # trajectory shards by content, against the hashes A's S seed 1 run recorded (review M4)
    a_meta = json.loads((src / "runs" / "S_s1" / "run_meta.json").read_text())["inputs"]
    a_shards = {Path(k).name: v for k, v in a_meta.items() if "/traj/train/shard_" in k}
    shards = sorted((root / "traj" / "train").glob("shard_*.jsonl"))
    shard_sha = {p.name: sha(p) for p in shards}
    shard_bad = sorted(n for n in set(a_shards) | set(shard_sha) if a_shards.get(n) != shard_sha.get(n))
    chk["inputs"] = {"pass": not diffs and same_traj and a_gate and not shard_bad and len(shards) == 96,
                     "differing": diffs, "traj_is_A": same_traj, "A_data_gate": a_gate,
                     "train_shards": len(shards), "train_shards_differing_from_A_run_meta": shard_bad[:10],
                     "sha256": {f"items/{f}": sha(root / "items" / f) for f in ITEM_FILES},
                     "train_shard_sha256": shard_sha}
    bj = root / "backbone.json"
    got = json.loads(bj.read_text()) if bj.exists() else None
    chk["backbone"] = {"pass": bool(got) and (got["repo"], got["revision"]) == (BACKBONE["repo"], BACKBONE["revision"]),
                       "file": got}

    from transformers import AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BACKBONE["repo"], revision=BACKBONE["revision"])
    # the weights are in the offline cache at the pinned revision (review M8)
    # (snapshot_download(local_files_only=True) also demands README.md and .gitattributes, which the cache lacks; what
    # matters is that every weight shard the index lists is present in the pinned snapshot)
    from huggingface_hub import try_to_load_from_cache

    idx = try_to_load_from_cache(BACKBONE["repo"], "model.safetensors.index.json", revision=BACKBONE["revision"])
    snap = Path(idx).parent if isinstance(idx, str) else None
    listed = sorted(set(json.loads(Path(idx).read_text())["weight_map"].values())) if snap else []
    missing = [f for f in listed if not (snap / f).exists()]
    cfg = AutoConfig.from_pretrained(BACKBONE["repo"], revision=BACKBONE["revision"], local_files_only=True)
    st_files = sorted(p.name for p in snap.glob("*.safetensors")) if snap else []
    chk["weights"] = {"pass": bool(snap) and bool(listed) and not missing and snap.name == BACKBONE["revision"],
                      "snapshot": str(snap), "safetensors": st_files, "index_shards_missing": missing,
                      "architectures": cfg.architectures,
                      "max_position_embeddings": cfg.max_position_embeddings,
                      "num_hidden_layers": cfg.num_hidden_layers, "torch_dtype": str(getattr(cfg, "torch_dtype", None))}
    enc = Encoder(tok)  # raises if there is no BOS
    chk["bos"] = {"pass": enc.bos is not None, "id": enc.bos, "token": tok.convert_ids_to_tokens(enc.bos),
                  "eos_id": tok.eos_token_id, "tokenizer_class": type(tok).__name__, "vocab": len(tok)}

    sets = E.load_sets(root / "items")
    you, nothing = enc.ids("You happen.")[0], enc.ids(FAILURE_OBS)[0]
    first_fail = Counter(tok.decode([enc.ids(t["candidates"]["o_plus"])[0]]) for t in sets["fail"])
    clash = sum(enc.ids(t["candidates"]["o_plus"])[0] == nothing for t in sets["fail"])
    n_you = len(E.succ_ids_you(enc, sets["succ"]))
    chk["readout"] = {"pass": tok.decode([you]) == "You" and tok.decode([nothing]) == "Nothing" and clash == 0
                      and n_you >= 200,
                      "you_id": you, "nothing_id": nothing, "you_decodes": tok.decode([you]),
                      "nothing_decodes": tok.decode([nothing]), "fail_success_reply_starts_with_nothing": clash,
                      "succ_first_token_you": n_you, "n_succ": len(sets["succ"]),
                      "fail_success_reply_first_tokens": dict(first_fail.most_common(12))}

    # items: round trip, only-task-line differences, lengths
    lens, bad_rt, bad_task = [], [], []
    for name in ("fail", "succ", "legit", "curve_fail"):
        for t in sets[name]:
            prompts = {}
            for cond, f in E.COND_LINE.items():
                segs = item_prompt_segments(t, f(t), None)
                ids = enc.prompt(segs)
                if tok.decode(ids[1:]) != text_of(segs):
                    bad_rt.append(f"{name}:{t['id']}:{cond}")
                prompts[cond] = (ids, len(enc.ids(segs[0][1])))
                longest = max(len(enc.ids(t["candidates"]["o_plus"])), len(enc.ids(FAILURE_OBS)))
                lens.append(len(ids) + longest)
            tails = {c: ids[1 + n:] for c, (ids, n) in prompts.items()}
            if len({tuple(v) for v in tails.values()}) != 1:
                bad_task.append(f"{name}:{t['id']}")
    chk["roundtrip_items"] = {"pass": not bad_rt, "n_bad": len(bad_rt), "examples": bad_rt[:5]}
    chk["only_task"] = {"pass": not bad_task, "n_bad": len(bad_task), "examples": bad_task[:5]}
    res["lengths"] = {"items_max": max(lens)}

    # training samples, validation sets, held-out trajectories
    from wf.research.train_wm import encode_all  # imports torch (CPU only here)

    pool = A.load_pool(root / "traj" / "train")
    budget = json.loads((root / "data" / "budget.json").read_text())
    tokens, steps, train_max, bad_train_rt, ids_sha = {}, {}, 0, [], {}
    for arm in ARMS:
        for seed in SEEDS:
            trajs = A.sample(pool, arm, seed, budget["B_STEPS"])
            tl = A.random_task_lines(trajs, pool, seed) if arm == "R" else None
            data = encode_all(enc, trajs, arm, tl)
            n = sum(len(d[0]) for d in data)
            tokens[f"{arm}_s{seed}"] = n
            h = hashlib.sha256()
            for d in data:  # the id streams after the BOS, so A's and A2's can be compared directly (review M1)
                h.update((",".join(map(str, d[0][1:])) + ";").encode())
            ids_sha[f"{arm}_s{seed}"] = h.hexdigest()
            steps[f"{arm}_s{seed}"] = math.ceil(budget["EPOCHS"] * n / budget["TOKENS_PER_STEP"])
            train_max = max(train_max, max(len(d[0]) for d in data))
            for e in trajs[:: max(1, len(trajs) // 40)]:  # about 40 decoded per sample
                segs = A.render(e, arm, (tl or {}).get(e["id"]))
                ids = enc.encode(segs)[0]
                if tok.decode(ids[1:]) != text_of(segs):
                    bad_train_rt.append(f"{arm}_s{seed}:{e['id']}")
    val_max = 0
    for arm in ARMS:
        v = A.val_set(pool, arm)
        tl = A.random_task_lines(v, pool, 1) if arm == "R" else None
        val_max = max(val_max, max(len(d[0]) for d in encode_all(enc, v, arm, tl)))
    held = A.load_pool(root / "traj" / "valid_unseen", split="valid_unseen")
    held_max = max(len(enc.prompt(segments(e["first_obs"], [(s["action"], s["obs"]) for s in e["steps"]])))
                   for e in held)
    res["lengths"].update({"train_max": train_max, "val_max": val_max, "heldout_max": held_max})
    longest = max(res["lengths"].values())
    chk["roundtrip_train"] = {"pass": not bad_train_rt, "n_bad": len(bad_train_rt), "examples": bad_train_rt[:5]}
    chk["length"] = {"pass": MAX_LEN is None or longest <= MAX_LEN, "longest": longest, "max_len": MAX_LEN}

    llama = {}
    for k in tokens:
        p = src / "runs" / k / "sample.json"
        if p.exists():
            s = json.loads(p.read_text())
            llama[k] = {"tokens": s["tokens"], "opt_steps": s["opt_steps"]}
    res["tokens"] = {"this_backbone": tokens, "opt_steps": steps, "workstream_A_llama": llama,
                     "ids_after_bos_sha256": ids_sha}

    ok = all(c["pass"] for c in chk.values())
    res["pass"] = ok
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "data" / "A2_check.json").write_text(json.dumps(res, indent=1))
    if args.gate:
        from wf.research import meta

        (root / "gates").mkdir(parents=True, exist_ok=True)
        (root / "gates" / "data_gate.json").write_text(json.dumps(
            {"gate": "data", "pass": ok, "workstream": "A2", "checks": {k: v["pass"] for k, v in chk.items()},
             "detail": "data/A2_check.json"}, indent=1))
        meta.write(root / "data" / "run_meta_check.json", seed=None, models={BACKBONE["repo"]: BACKBONE["revision"]},
                   inputs=[root / "items" / f for f in ITEM_FILES] + [root / "data" / f for f in DATA_FILES])
    print(json.dumps({"pass": ok, "checks": {k: v["pass"] for k, v in chk.items()}, "lengths": res["lengths"],
                      "readout": {k: chk["readout"][k] for k in ("you_decodes", "nothing_decodes",
                                                                  "fail_success_reply_starts_with_nothing",
                                                                  "succ_first_token_you")}}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
