"""Sampling frame for the blinded human audit of stored generated predictions (settled histories only).

Reads the two per-item archives of the reproduction bundle directly (no extraction):
  per_item/replication548.tar.gz      independent 548-failure replication: greedy written outcome per item under the
                                      matching and the other-object task line (runs/<model>/eval_greedy.jsonl) and,
                                      on the first 30 games of the seeded order, under no task line
                                      (runs/<model>/validity_gens.jsonl, mode greedy, arm absent)
  per_item/generation_formats.tar.gz  prompt-format study on the original failures: greedy written outcome under the
                                      matching, other-object and neutral task lines (scores/<model>/evaluation/gen_ref)
Standard library only. One frame row = one stored generation (model x item x task line).

Arm codes: "matching", "other", "neutral". "neutral" is an internal code for the reference arm: in the 548-failure
replication it is NO task line (arm "absent" of the study), in the original-failure study it is the neutral task line.
Outputs name the reference per item type (analyze_audit.REFERENCE); the code is kept so that the answer key is unchanged.
"""
import json
import tarfile
from collections import defaultdict
from pathlib import Path

MODELS = ("qwen3.5-9b", "qwen3-8b", "qwen3.8-27b", "gemma4-31b-it")
ARMS = ("matching", "other", "neutral")
ITEM_TYPES = ("R548_failure", "R548_success", "ORIG_failure")
ORIG_N = {"qwen3.8-27b": 150, "gemma4-31b-it": 150}  # others read the first 200 (frozen analysis of the study)
R548_ARM = {"aligned": "matching", "swapped": "other", "absent": "neutral"}
ORIG_ARM = {"aligned": "matching", "swapped": "other", "neutral": "neutral"}
TASK_PREFIX = "Your task is to:"


def strip_task_line(history: str) -> str:
    """Remove the single task line from a stored history; every other line is kept verbatim."""
    lines = history.split("\n")
    kept = [ln for ln in lines if not ln.startswith(TASK_PREFIX)]
    if len(lines) - len(kept) != 1:
        raise ValueError(f"expected exactly one task line, found {len(lines) - len(kept)}")
    return "\n".join(kept)


def _jl(tf, name):
    return [json.loads(x) for x in tf.extractfile(name).read().splitlines() if x.strip()]


def load_frame(bundle_per_item: Path):
    """Return (rows, items). rows: list of dicts, one per stored generation in the frame."""
    bundle_per_item = Path(bundle_per_item)
    rows, items = [], {}
    # --- independent replication (548 settled failures; settled successes) ---
    tf = tarfile.open(bundle_per_item / "replication548.tar.gz")
    R = "replication548/"
    order = json.loads(tf.extractfile(R + "items/build_report_eval.json").read())["game_order"]
    scored, validity = set(order[:120]), set(order[:30])
    kind_type = {"C": "R548_failure", "S": "R548_success"}
    for t in _jl(tf, R + "items/items_eval.jsonl"):
        if t["game_id"] in scored and t["kind"] in kind_type:
            items[("R548", t["id"])] = dict(
                source="R548", item_id=t["id"], game_id=t["game_id"], item_type=kind_type[t["kind"]],
                outcome=t["outcome"], action=t["action"], history=strip_task_line(t["history_text"]),
                candidates=t["candidates"], in_validity=t["game_id"] in validity)
    for m in MODELS:
        recs = [x for x in _jl(tf, f"{R}runs/{m}/eval_greedy.jsonl") if x["mode"] == "greedy"]
        recs += [x for x in _jl(tf, f"{R}runs/{m}/validity_gens.jsonl") if x["mode"] == "greedy" and x["arm"] == "absent"]
        for x in recs:
            it = items.get(("R548", x["item_id"]))
            if it is None:
                continue
            if x["success"] is not None and int(x["success"]) != int(x["cls"] == "success"):
                raise ValueError(f"success flag and class disagree: {m} {x['item_id']}")
            rows.append(_row(m, it, R548_ARM[x["arm"]], x["text"], x["cls"]))
    # --- original failures (prompt-format study, reference format) ---
    tf = tarfile.open(bundle_per_item / "generation_formats.tar.gz")
    G = "generation_formats/"
    ev = _jl(tf, G + "data/evaluation.jsonl")
    for t in ev:
        items[("ORIG", t["id"])] = dict(
            source="ORIG", item_id=t["id"], game_id=t["game_id"], item_type="ORIG_failure", outcome="failure",
            action=t["action"], history=strip_task_line(t["history_text"]), candidates=t["candidates"],
            in_validity=True)
    for m in MODELS:
        keep = {t["id"] for t in ev[:ORIG_N.get(m, 200)]}
        gens = _jl(tf, f"{G}scores/{m}/evaluation/gen_ref/gens.jsonl")
        covered = {x["item"] for x in gens if x["line"] == "aligned" and x["covered"]}
        for x in gens:
            if x["item"] in keep and x["item"] in covered:
                rows.append(_row(m, items[("ORIG", x["item"])], ORIG_ARM[x["line"]], x["text"], x["cls"]))
    return rows, items


def _row(model, it, arm, text, cls):
    c = it["candidates"]
    t = text.strip()
    cand_cls = "success" if t == c["o_plus"] else "failure" if t == c["o_minus"] else None
    if cand_cls is not None and cls != cand_cls:  # verbatim texts are labelled by definition (DESIGN.md Sec. 3)
        raise ValueError(f"verbatim text whose parser class differs from its candidate class: {model} {it['item_id']}")
    return dict(model=model, source=it["source"], item_type=it["item_type"], item_id=it["item_id"],
                game_id=it["game_id"], arm=arm, text=text, parser_cls=cls, parser_success=int(cls == "success"),
                canonical=text.strip() in (c["o_plus"], c["o_minus"]), in_validity=it["in_validity"])


def item_strata(rows):
    """Item-level strata. Key: (model, item_type, part, canon). part 'V' = item has a stored neutral-arm generation
    (replication: first 30 games; original failures: always), 'NV' otherwise. canon 'K' = every stored generation of
    the item for this model is one of the two candidate strings verbatim; 'NC' = at least one is not."""
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["item_type"], r["item_id"])].append(r)
    strata = defaultdict(list)
    for (m, ty, iid), rr in by.items():
        arms = {r["arm"] for r in rr}
        part = "V" if "neutral" in arms else "NV"
        canon = "K" if all(r["canonical"] for r in rr) else "NC"
        strata[(m, ty, part, canon)].append(iid)
    return strata, by


def parser_certification(bundle_per_item):
    """{(source, model): bool}: was the automatic parser certified for this model's written predictions?
    R548: replication548/gates/parser_audit_strong.json (field "models" lists the certified models; gate "pass").
    ORIG: generation_formats/audit/certified.json (models[m].certified, overall_ok)."""
    p = Path(bundle_per_item)
    strong = json.loads(tarfile.open(p / "replication548.tar.gz").extractfile(
        "replication548/gates/parser_audit_strong.json").read())
    cert = {("R548", m): bool(strong.get("pass")) and m in strong.get("models", []) for m in MODELS}
    orig = json.loads(tarfile.open(p / "generation_formats.tar.gz").extractfile(
        "generation_formats/audit/certified.json").read())
    for m in MODELS:
        cert[("ORIG", m)] = bool(orig.get("overall_ok")) and bool(orig["models"].get(m, {}).get("certified"))
    return cert


def load_scores(bundle_per_item):
    """Stored two-string likelihood score per (model, source, item_id, arm):
    L = log p(success string) - log p(failure string) under that task line (reference prompt format).
    R548: runs/<model>/eval_scores.jsonl (conditions aligned / swapped / absent; logp_plus - logp_minus).
    ORIG: scores/<model>/evaluation/ref/scores.jsonl ("<line>|obs": lp_plus - lp_minus)."""
    p, out = Path(bundle_per_item), {}
    tf = tarfile.open(p / "replication548.tar.gz")
    for m in MODELS:
        for x in _jl(tf, f"replication548/runs/{m}/eval_scores.jsonl"):
            if x["condition"] in R548_ARM:
                out[(m, "R548", x["transition_id"], R548_ARM[x["condition"]])] = x["logp_plus"] - x["logp_minus"]
    tf = tarfile.open(p / "generation_formats.tar.gz")
    for m in MODELS:
        for x in _jl(tf, f"generation_formats/scores/{m}/evaluation/ref/scores.jsonl"):
            for line, arm in ORIG_ARM.items():
                s = x["scores"].get(f"{line}|obs")
                if s is not None:
                    out[(m, "ORIG", x["item"], arm)] = s["lp_plus"] - s["lp_minus"]
    return out
