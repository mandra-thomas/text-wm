"""Workstream E scorer (notes/research/E_mechanism_design.md): same-response state retrieval against constraint
application. GPU; one arm (model x prompt mode) per call.

Model loading, prompt rendering and the direct readout reuse the lexsem scorer (scripts/lexsem/score.py): pinned
revision, bf16, every sequence scored alone and unpadded through the full model, float32 log-softmax of the bf16
logits at the readout positions. The direct sequence ``d+`` is therefore the same token sequence as lexsem's yes/no
prompt, and its aligned and swapped scores must reproduce lexsem's stored scores on lexsem's items (gate G1).

Phases:
  smoke  first --limit items (default 6): timing, readout mass, token and identity checks, and the G1 check on any
         lexsem items among them. Writes <root>/smoke/<arm>.json and the gate file <root>/smoke/gate_<arm>.json.
         Computes no difference between conditions.
  full   every item; refuses to start unless the arm's smoke gate file says pass. Appends one JSON line per item to
         <root>/full/<arm>.jsonl as it finishes (resumes by skipping finished ids) and, for the hidden-state arms,
         one .npz per item under <root>/full/hidden_<arm>/.
  floor  the first 100 items on an A40 (numerical floor); refuses any other GPU type and needs the arm's smoke gate.
Full and floor refuse a dirty tree and any change to the scoring code since the smoke gate's commit.

    python scripts/research/E_score.py --arm qwen_plain --phase smoke --items items_E.jsonl --items-sha <sha> \\
        --root /storage/ice1/2/1/gmat3/research/E --lexsem-dir <lexsem runs dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lexsem import score as LX  # noqa: E402
from wf import e_chain as E  # noqa: E402

# arm -> model, prompt mode, hidden-state layers (indices into hidden_states: 0 is the embedding output)
ARMS = {
    "qwen_plain": {"model": "Qwen/Qwen3-8B", "mode": "plain", "layers": (18, 24, 30), "lexsem": "qwen_plain"},
    "llama_chat": {"model": "meta-llama/Llama-3.1-8B-Instruct", "mode": "chat", "layers": (16, 22, 28),
                   "lexsem": "llama_chat"},
    "qwen_block": {"model": "Qwen/Qwen3-8B", "mode": "block", "layers": (), "lexsem": "qwen_block"},
}
FLOOR_ITEMS = 100
SMOKE_ITEMS = 6
SEED = 20261203  # no sampling happens in scoring; recorded for run_meta
G1_TOL = 0.02  # nats: |d+ - lexsem yn| per score, same GPU type and code path
MASS_MIN = 0.7


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_meta(arm: str, phase: str, items_path: Path, rev: str | None, extra: dict) -> dict:
    import torch
    import transformers

    repo = Path(__file__).resolve().parents[2]
    git = lambda *a: subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True).stdout.strip()  # noqa
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    a = ARMS[arm]
    return {"workstream": "E", "arm": arm, "phase": phase, "commit": git("rev-parse", "HEAD"),
            "clean_tree": git("status", "--porcelain") == "", "gpu": torch.cuda.get_device_name(0)
            if torch.cuda.is_available() else "cpu", "torch": torch.__version__,
            "transformers": transformers.__version__, "python": sys.version.split()[0],
            "pip_freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest(), "seed": SEED, "model": a["model"],
            "revision": rev, "mode": a["mode"], "dtype": "bfloat16", "unbatched": True,
            "inputs": {str(items_path): file_sha(items_path)}, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **extra}


def answer_ids(tok) -> tuple[int, int]:
    """" Yes" and " No" after "Answer k:" in every mode; both must be single tokens."""
    ids = [tok(w, add_special_tokens=False)["input_ids"] for w in (" Yes", " No")]
    if any(len(i) != 1 for i in ids):
        raise SystemExit(f"' Yes'/' No' are not single tokens: {ids}")
    return ids[0][0], ids[1][0]


def chain_ids(tok, msgs, mode: str, pieces: list[str]) -> tuple[list[int], list[int]]:
    """Token ids of a chain sequence and its readout positions (the position whose logits predict the token after
    "Answer 1:" and, when forced, after "\\nAnswer 2:"). The response is tokenized jointly, and every prefix is
    checked to be a prefix of the joint tokenization, so the readouts sit exactly where the forced text continues."""
    if mode == "plain":
        from scripts.qwen_audit.followup_score import plain_text

        base = plain_text(msgs) + "\n"
        enc = lambda s: tok(base + s, add_special_tokens=True)["input_ids"]  # noqa: E731
        head: list[int] = []
    else:
        head = LX.prompt_ids(tok, msgs, mode)
        enc = lambda s: head + tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    full = enc("".join(pieces))
    if mode == "plain":
        LX.check_bos(tok, full)
    positions = []
    for k in (1, 3):
        if k <= len(pieces):
            part = enc("".join(pieces[:k]))
            if full[: len(part)] != part:
                raise SystemExit(f"chain prefix {pieces[:k]!r} is not a prefix of the joint tokenization")
            positions.append(len(part) - 1)
    return full, positions


def item_sequences(t: dict, tok, mode: str, yn_pair: tuple[int, int], ans: tuple[int, int]) -> list[dict]:
    """All 35 sequences of one item, with the checks: the forced answer token is the readout token that follows r1;
    name_use adds exactly one copy of the action object's name tokens to the swapped prompt, ctrl_use none."""
    name = tok(" " + t["goal_object"], add_special_tokens=False)["input_ids"]
    seqs = []
    counts = {}
    for c in E.CONDITIONS:
        for s in E.SEQUENCES:
            if s in E.DIRECT:
                ids = LX.prompt_ids(tok, E.direct_messages(t, c, s), mode)
                seqs.append({"cond": c, "seq": s, "ids": ids, "pos": [len(ids) - 1], "pair": [yn_pair]})
                if s == "d+":
                    counts[c] = LX.count_occurrences(ids, name)
            else:
                pieces = E.chain_response(s)
                ids, pos = chain_ids(tok, E.chain_messages(t, c, s), mode, pieces)
                forced = E.CHAIN[s][2]
                if forced is not None and ids[pos[0] + 1] != ans[0 if forced == "Yes" else 1]:
                    raise SystemExit(f"{t['id']} {c} {s}: forced answer is not the readout token")
                seqs.append({"cond": c, "seq": s, "ids": ids, "pos": pos, "pair": [ans] * len(pos)})
    if counts["name_use"] - counts["swapped"] != 1 or counts["ctrl_use"] != counts["swapped"]:
        raise SystemExit(f"{t['id']}: name-token check failed {counts}")
    return seqs


def forward(model, seq: dict, layers: tuple[int, ...]):
    import torch

    dev = next(model.parameters()).device
    with torch.no_grad():
        out = model(input_ids=torch.tensor([seq["ids"]], device=dev), output_hidden_states=bool(layers))
    lp = torch.log_softmax(out.logits[0, seq["pos"]].float(), dim=-1).cpu()
    hs = None
    if layers:
        hs = torch.stack([out.hidden_states[k][0, seq["pos"]] for k in layers]).to(torch.float16).cpu().numpy()
    return lp, hs


def score_item(model, t: dict, seqs: list[dict], layers: tuple[int, ...]) -> tuple[dict, dict, list[float]]:
    scores: dict = {}
    hidden: dict = {}
    times = []
    import torch

    for s in seqs:
        want = layers if (s["cond"] in E.HIDDEN_CONDITIONS and s["seq"] in ("d+", "c+N", "c+Y")) else ()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        lp, hs = forward(model, s, want)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        names = ["r0"] if s["seq"] in E.DIRECT else ["r1", "r2"][: len(s["pos"])]
        rec = {}
        for k, (nm, (a, b)) in enumerate(zip(names, s["pair"])):
            rec[nm] = {"lp_yes": round(lp[k, a].item(), 5), "lp_no": round(lp[k, b].item(), 5)}
            if hs is not None and not (s["seq"] == "c+Y" and nm == "r1"):  # c+Y's r1 duplicates c+N's
                hidden[f"{s['cond']}|{s['seq']}|{nm}"] = hs[:, k]
        rec["n_tokens"] = len(s["ids"])
        scores.setdefault(s["cond"], {})[s["seq"]] = rec
    return scores, hidden, times


def lexsem_reference(lexsem_dir: Path | None, arm: str) -> dict:
    if not lexsem_dir:
        return {}
    p = lexsem_dir / f"{ARMS[arm]['lexsem']}.jsonl"
    out = {}
    for line in p.open():
        r = json.loads(line)
        out[r["id"]] = {c: r["scores"][c]["yn"]["lp_a"] - r["scores"][c]["yn"]["lp_b"] for c in ("aligned", "swapped")}
    return out


def g1_check(recs: list[dict], ref: dict) -> dict:
    diffs = []
    for r in recs:
        if r["id"] in ref:
            for c in ("aligned", "swapped"):
                d = r["scores"][c]["d+"]["r0"]
                diffs.append(abs((d["lp_yes"] - d["lp_no"]) - ref[r["id"]][c]))
    return {"n_scores": len(diffs), "max_abs_diff": max(diffs) if diffs else None,
            "mean_abs_diff": sum(diffs) / len(diffs) if diffs else None,
            "pass": bool(diffs) and max(diffs) <= G1_TOL}


def r1_identity(recs: list[dict]) -> float:
    """Largest |r1(c+N) - r1(c+Y)|: the two share every token up to r1, so the readouts must agree."""
    worst = 0.0
    for r in recs:
        for c, sc in r["scores"].items():
            for a, b in (("c+N", "c+Y"), ("c-N", "c-Y")):
                x, y = sc[a]["r1"], sc[b]["r1"]
                worst = max(worst, abs((x["lp_yes"] - x["lp_no"]) - (y["lp_yes"] - y["lp_no"])))
    return worst


def mass_summary(recs: list[dict]) -> dict:
    m: dict = {}
    for r in recs:
        for c, sc in r["scores"].items():
            for s, rr in sc.items():
                for nm, v in rr.items():
                    if nm == "n_tokens":
                        continue
                    m.setdefault(f"{s}|{nm}", []).append(math.exp(v["lp_yes"]) + math.exp(v["lp_no"]))
    return {k: {"mean": round(sum(v) / len(v), 4), "min": round(min(v), 4)} for k, v in sorted(m.items())}


def git(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *a], cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)


def provenance_check(phase: str, gate: dict) -> str | None:
    """Full and floor phases: a clean tree, and no change to the scoring code since the commit that passed the smoke
    gate (notes may change: the smoke readout is committed to the design note before the full run)."""
    if git("status", "--porcelain").stdout.strip():
        return "the working tree is not clean"
    if not gate.get("clean_tree"):
        return "the smoke gate was written from a dirty tree"
    d = git("diff", "--quiet", gate["commit"], "HEAD", "--", "wf", "scripts", "pace")
    if d.returncode != 0:
        return f"scoring code changed since the smoke gate's commit {gate['commit']}"
    return None


def done_ids(out: Path) -> set[str]:
    """Finished ids; a final line cut short by a timeout is removed so that appending continues cleanly."""
    if not out.exists():
        return set()
    raw = out.read_bytes()
    lines = raw.split(b"\n")
    good, keep = set(), 0
    for ln in lines:
        if not ln.strip():
            continue
        try:
            good.add(json.loads(ln)["id"])
            keep += len(ln) + 1
        except (json.JSONDecodeError, KeyError):
            break
    if keep < len(raw):
        out.write_bytes(raw[:keep])
        print(f"removed a truncated tail of {len(raw) - keep} bytes from {out}", flush=True)
    return good


def load_items(path: Path, sha: str) -> list[dict]:
    got = file_sha(path)
    if got != sha:
        raise SystemExit(f"items file sha256 {got} != expected {sha}")
    return [json.loads(x) for x in path.open()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--phase", required=True, choices=("smoke", "full", "floor"))
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--lexsem-dir", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    root = Path(args.root)
    items_path = Path(args.items)
    items = load_items(items_path, args.items_sha)
    a = ARMS[args.arm]
    gate_path = root / "smoke" / f"gate_{args.arm}.json"
    if args.phase in ("full", "floor"):
        if not gate_path.exists() or not json.loads(gate_path.read_text()).get("pass"):
            print(f"gate {gate_path} absent or not passed: no work", flush=True)
            return
        why = provenance_check(args.phase, json.loads(gate_path.read_text()))
        if why:
            raise SystemExit(f"refusing the {args.phase} phase: {why}")
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    want_gpu = "A40" if args.phase == "floor" else "L40S"
    if want_gpu not in gpu:
        raise SystemExit(f"{args.phase} phase must run on an {want_gpu}, got {gpu}")
    if args.phase == "smoke":
        # three later and three step-0 items, lexsem's first, so G1 is checked on both strata
        n = args.limit or SMOKE_ITEMS
        later = [t for t in items if t["E"]["stratum"] == "later" and t["E"]["in_lexsem"]]
        step0 = [t for t in items if t["E"]["stratum"] == "step0" and t["E"]["in_lexsem"]]
        items = later[: (n + 1) // 2] + step0[: n // 2]
    elif args.phase == "floor":
        items = items[: args.limit or FLOOR_ITEMS]
    elif args.limit:
        items = items[: args.limit]

    tok, model, rev = LX.load(a["model"])
    bad = LX.token_checks(tok)
    if bad:
        raise SystemExit("frozen name token counts disagree with the loaded tokenizer: " + "; ".join(bad))
    yn_pair = LX.readout_ids(tok, a["mode"])["yn"]
    ans = answer_ids(tok)
    layers = a["layers"] if args.phase == "full" else ()
    if layers and max(layers) > model.config.num_hidden_layers:
        raise SystemExit("hidden-state layer out of range")

    out_dir = root / args.phase
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = {"n_items": len(items), "layers": list(layers), "yn_pair": list(yn_pair), "answer_ids": list(ans)}
    if args.lexsem_dir:
        ref = Path(args.lexsem_dir) / f"{a['lexsem']}.jsonl"
        extra["lexsem_reference"] = {str(ref): file_sha(ref)}
    meta = run_meta(args.arm, args.phase, items_path, rev, extra)
    job = os.environ.get("SLURM_JOB_ID", "local")
    (out_dir / f"run_meta_{args.arm}_{job}.json").write_text(json.dumps(meta, indent=1))

    if args.phase == "smoke":
        t0 = time.time()
        recs, times = [], []
        for t in items:
            seqs = item_sequences(t, tok, a["mode"], yn_pair, ans)
            sc, _, tm = score_item(model, t, seqs, ())
            times += tm
            recs.append({"id": t["id"], "game_id": t["game_id"], "stratum": t["E"]["stratum"], "scores": sc})
        # one hidden-state pass, to time it and check the arrays' shape
        hs_shape = None
        if a["layers"]:
            seqs = [s for s in item_sequences(items[0], tok, a["mode"], yn_pair, ans) if s["cond"] == "aligned"
                    and s["seq"] == "c+N"]
            _, hs = forward(model, seqs[0], a["layers"])
            hs_shape = list(hs.shape)
        if not args.lexsem_dir:
            raise SystemExit("the smoke needs --lexsem-dir for the reproduction check (G1)")
        g1 = g1_check(recs, lexsem_reference(Path(args.lexsem_dir), args.arm))
        ident = r1_identity(recs)
        mass = mass_summary(recs)
        low = {k: v for k, v in mass.items() if v["mean"] < MASS_MIN}
        rep = {"arm": args.arm, "gpu": gpu, "n_items": len(recs), "n_sequences": len(times),
               "s_per_sequence": round(sum(times) / len(times), 4),
               "mean_tokens": round(sum(r["scores"][c][s]["n_tokens"] for r in recs for c in r["scores"]
                                        for s in r["scores"][c]) / len(times), 1),
               "projected_full_minutes": round(sum(times) / len(recs) * 1200 / 60, 1),
               "g1": g1, "r1_identity_max_abs": ident, "mass": mass, "hidden_shape": hs_shape,
               "wall_s": round(time.time() - t0, 1)}
        (out_dir / f"{args.arm}.json").write_text(json.dumps(rep, indent=1))
        (out_dir / f"{args.arm}_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        ok = g1["pass"] and ident < 1e-3 and not low
        gate_path.write_text(json.dumps({"pass": bool(ok), "g1": g1, "r1_identity_max_abs": ident,
                                         "low_mass": low, "commit": meta["commit"], "clean_tree": meta["clean_tree"]},
                                        indent=1))
        print(json.dumps({k: rep[k] for k in ("n_sequences", "s_per_sequence", "projected_full_minutes", "g1",
                                              "r1_identity_max_abs", "wall_s")}), flush=True)
        print("gate pass" if ok else f"gate FAIL low_mass={low}", flush=True)
        return

    out = out_dir / f"{args.arm}.jsonl"
    hid_dir = out_dir / f"hidden_{args.arm}"
    if layers:
        hid_dir.mkdir(exist_ok=True)
    done = done_ids(out)
    import numpy as np

    t0 = time.time()
    for k, t in enumerate(items):
        if t["id"] in done:
            continue
        seqs = item_sequences(t, tok, a["mode"], yn_pair, ans)
        sc, hidden, _ = score_item(model, t, seqs, layers)
        if layers:
            np.savez(hid_dir / f"{t['id']}.npz", **hidden)
        rec = {"id": t["id"], "game_id": t["game_id"], "stratum": t["E"]["stratum"], "reason": t["E"]["reason"],
               "in_lexsem": t["E"]["in_lexsem"], "item_hash": E.item_hash(t), "model": a["model"], "revision": rev,
               "mode": a["mode"], "arm": args.arm, "gpu": gpu, "commit": meta["commit"], "scores": sc}
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if k % 50 == 0:
            print(f"[{k}/{len(items)}] {time.time() - t0:.0f}s", flush=True)
    print(f"done: {len(items)} items in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
