"""Build repro/secondary/taubench/data/ from the τ-bench retail run folders (run by the authors, not the grader).

    python repro/secondary/taubench/extract.py ARCHIVE_ROOT SNAPSHOT_DIR ICE_ROOT

ARCHIVE_ROOT holds text-wm-fix25/, text-wm-fix38/, text-wm-fix44/ (each with runs/). SNAPSHOT_DIR is the extracted
snapshot tau-auth-f70b285 (its wf/tau/pipeline.py is byte-identical to main's and its wf/tau/items.py to every τ
commit used here); its code gives the item hash, the exploratory-arm draw and the authorization item draw, all of
which need the original item text and ids, so they are fixed here and stored as labels. ICE_ROOT holds tauauth_l32/,
the run folders of the Llama-3.2-3B authorization extension fetched from the cluster checkout text-wm-tauauth-l32.

What is written (numbers and anonymous ids only; no prompt, task line, record, reply or database id):
  items.csv.gz        one row per scored item (the 1,385 main-pool generated items and the 28 natural ones), in the
                      τ analysis's order; ids replaced by order-preserving opaque ids (see `opaque`)
  auth_items.csv.gz   the 192 items of the authorization study, in that study's order, and its 24 comprehension items
  scores_*.csv.gz     every score record of each scoring run, in file order
  configs.json        the numeric/boolean settings of each scoring run the analyses read
  SOURCES.json        source folders, git_sha and sha256 of every file read
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ARCHIVE = Path(sys.argv[1] if len(sys.argv) > 1 else
               Path.home() / "Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive")
SNAP = Path(sys.argv[2]) if len(sys.argv) > 2 else None
ICE = Path(sys.argv[3]) if len(sys.argv) > 3 else None
ICE_PREFIX = "ice:"  # runs named ice:<path> live under ICE_ROOT, the others under ARCHIVE_ROOT


def loc(run: str) -> Path:
    return ICE / run[len(ICE_PREFIX):] if run.startswith(ICE_PREFIX) else ARCHIVE / run


def label(f: Path) -> str:
    return (ICE_PREFIX + str(f.relative_to(ICE))) if ICE and ICE in f.parents else str(f.relative_to(ARCHIVE))

BUILD = "text-wm-fix25/runs/tau_build"  # identical item files at fix38 and fix44 (checked below)
RUNS = {
    "scores_tau_score.csv.gz": "text-wm-fix25/runs/tau_score",  # = text-wm-fix44/runs/tau_score_reference (symlink)
    "scores_tau_family.csv.gz": ["text-wm-fix44/runs/tau_family_score_mistral-7b-v0.3",
                                 "text-wm-fix44/runs/tau_family_score_llama3.2-3b"],
    "scores_tau_family_placement.csv.gz": "text-wm-fix44/runs/tau_family_placement_mistral-7b-v0.3",
    "scores_tau_auth.csv.gz": "text-wm-fix38/runs/tau_auth_score",
    "scores_tau_auth_l32.csv.gz": "ice:tauauth_l32/tau_auth_l32_score",  # extension at a70e652
}
L32_BUILD = "ice:tauauth_l32/tau_build"  # rebuilt at a70e652; checked identical to BUILD
ALLOWED_MODELS = {"qwen3-8b-fewshot", "llama3.1-8b-fewshot", "mistral-7b-v0.3", "llama3.2-3b",
                  "mistral-7b-v0.3-firstturn"}
SCORE_COLS = ["model", "item", "arm", "action", "readout", "condition", "logp_plus", "logp_minus",
              "logp_first_plus", "logp_first_minus", "n_tokens_plus", "n_tokens_minus", "seconds", "prompt_tokens",
              "item_hash"]
ITEM_COLS = ["item", "user", "source", "main_pool", "status_matched", "cls", "swapped_achievable", "witness_checker",
             "target_product", "has_task_swapped", "has_task_mention_aligned", "has_task_mention_swapped",
             "has_aligned_witness", "has_witness_output", "has_witness_failure", "arm_rules_only", "arm_matched",
             "item_hash"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def h12(x: str) -> str:
    return hashlib.sha256(("tw|" + x).encode()).hexdigest()[:12]


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv_gz(path: Path, cols: list[str], rows: list[dict]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: _cell(r.get(c)) for c in cols})
    with open(path, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0, compresslevel=9) as g:
        g.write(buf.getvalue().encode("utf-8"))


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return repr(v)  # shortest round-trip representation: float(repr(x)) == x exactly
    return str(v)


def main() -> None:
    if SNAP is None or ICE is None:
        raise SystemExit("usage: extract.py ARCHIVE_ROOT SNAPSHOT_DIR ICE_ROOT (SNAPSHOT_DIR: the extracted tau-auth-f70b285 snapshot)")
    sys.path.insert(0, str(SNAP))
    from wf.tau import auth as AU  # noqa: E402  (snapshot f70b285)
    from wf.tau import pipeline as P  # noqa: E402

    DATA.mkdir(parents=True, exist_ok=True)
    sources: dict[str, dict] = {}
    b = ARCHIVE / BUILD
    for other in ("text-wm-fix38/runs/tau_build", "text-wm-fix44/runs/tau_build"):
        for n in ("items.jsonl", "natural_items.jsonl"):
            assert sha(ARCHIVE / other / n) == sha(b / n), (other, n)
    for n in ("items.jsonl", "natural_items.jsonl"):
        assert sha(loc(L32_BUILD) / n) == sha(b / n), (L32_BUILD, n)
    gen, nat = read_jsonl(b / "items.jsonl"), read_jsonl(b / "natural_items.jsonl")
    build_files = {f"{BUILD}/{n}": sha(b / n) for n in ("items.jsonl", "natural_items.jsonl")}
    build_sha = (b / "git_sha").read_text().strip()

    # order-preserving opaque ids: the analyses sort user ids (paired bootstrap, removed shares) and item ids
    # (placement sample), so each id is replaced by its rank among all ids of the build plus a salted hash
    users = sorted({t["user_id"] for t in gen + nat})
    ids = sorted({t["id"] for t in gen + nat})
    assert len(ids) == len(gen) + len(nat)
    umap = {u: f"u{i:04d}-{h12(u)}" for i, u in enumerate(users)}
    imap = {x: f"t{i:05d}-{h12(x)}" for i, x in enumerate(ids)}
    assert len(set(umap.values())) == len(umap) and len(set(imap.values())) == len(imap)

    # ---- the τ scoring set, in the analysis's order (scoring_sets: main-pool generated items, then natural) ----
    scfg = json.loads((ARCHIVE / RUNS["scores_tau_score.csv.gz"] / "shard_00_of_16" / "config.json").read_text())
    assert not scfg.get("score_unachievable") and scfg.get("score_natural", True) and not scfg.get("limit_items")
    items = [t for t in gen if t["main_pool"]] + nat
    arms = P.extra_arm_ids(items, scfg)
    rows = []
    for t in items:
        pid = t.get("target_product_id")
        rows.append({"item": imap[t["id"]], "user": umap[t["user_id"]], "source": t["source"], "main_pool": t["main_pool"],
                     "status_matched": t["status_matched"], "cls": t["cls"], "swapped_achievable": t["swapped_achievable"],
                     "witness_checker": t.get("witness_checker"), "target_product": h12(pid) if pid else None,
                     **{f"has_{k}": bool(t.get(k)) for k in ("task_swapped", "task_mention_aligned", "task_mention_swapped",
                                                             "aligned_witness", "witness_output", "witness_failure")},
                     "arm_rules_only": t["id"] in arms["rules_only"], "arm_matched": t["id"] in arms["matched"],
                     "item_hash": P.item_hash(t)})
    for r, t in zip(rows, items):
        for k in ("main_pool", "status_matched", "swapped_achievable"):
            assert t[k] is None or isinstance(t[k], bool), (k, t[k])  # tri-state: 1, 0, empty = None
        assert t.get("witness_checker") in (None, "PASS", "UNKNOWN", "FAIL"), t.get("witness_checker")
    write_csv_gz(DATA / "items.csv.gz", ITEM_COLS, rows)
    sources["items.csv.gz"] = {"from": [BUILD], "git_sha": {BUILD: build_sha}, "files_sha256": build_files,
                               "note": "item_hash = wf.tau.pipeline.item_hash of the item text (16 hex); arm flags = "
                                       "wf.tau.pipeline.extra_arm_ids with the tau_score config"}

    # ---- the authorization study's items, in its order (auth.chosen_items) ----
    acfg = json.loads((ARCHIVE / RUNS["scores_tau_auth.csv.gz"] / "shard_00_of_04" / "config.json").read_text())
    lcfg = json.loads((loc(RUNS["scores_tau_auth_l32.csv.gz"]) / "shard_00_of_04" / "config.json").read_text())
    for k in ("items_per_class", "comprehension_per_class", "extra_items", "expected_outputs_sha256"):
        assert acfg.get(k) == lcfg.get(k), k  # the extension scores the same 192 items and 24 comprehension items
    assert not acfg.get("extra_items")
    chosen = AU.auth_items(gen, acfg["items_per_class"])
    comp = AU.comprehension_ids(chosen, acfg["comprehension_per_class"])
    in_rows = {imap[t["id"]] for t in items}
    assert all(imap[t["id"]] in in_rows for t in chosen)
    write_csv_gz(DATA / "auth_items.csv.gz", ["item", "comprehension"],
                 [{"item": imap[t["id"]], "comprehension": t["id"] in comp} for t in chosen])
    sources["auth_items.csv.gz"] = {"from": [BUILD], "git_sha": {BUILD: build_sha}, "files_sha256": build_files,
                                    "note": "order and comprehension flags from wf.tau.auth.auth_items / comprehension_ids "
                                            "at f70b285 with the tau_auth_score config (unchanged at a70e652; the "
                                            "tau_auth_l32_score config has the same item settings, and its rebuilt "
                                            "tau_build has the same item files)",
                                    "l32_build_files_sha256": {label(loc(L32_BUILD) / n): sha(loc(L32_BUILD) / n)
                                                               for n in ("items.jsonl", "natural_items.jsonl")},
                                    "l32_build_git_sha": (loc(L32_BUILD) / "git_sha").read_text().strip()}

    # ---- score records ----
    hashes = {t["id"]: P.item_hash(t) for t in gen + nat}
    configs = {}
    for fname, runs in RUNS.items():
        runs = [runs] if isinstance(runs, str) else runs
        out, files, shas = [], {}, {}
        for run in runs:
            folders = sorted(p for p in loc(run).glob("shard_*_of_*") if p.is_dir())
            shas[run] = sorted({(p / "git_sha").read_text().strip() for p in folders})
            cfg = json.loads((folders[0] / "config.json").read_text())
            configs[run.split("/")[-1]] = {k: v for k, v in cfg.items()
                                           if k not in ("run_id", "shard", "expected_outputs_sha256", "build_run", "verify_run")}
            for p in folders:
                f = p / "scoring.jsonl"
                files[label(f)] = sha(f)
                for s in read_jsonl(f):
                    assert s["model"] in ALLOWED_MODELS, s["model"]
                    assert s["L"] == s["logp_plus"] - s["logp_minus"]  # L is rebuilt from these two, bit for bit
                    full = s["readout"] == "full"
                    if not full:  # the first-token fields equal the pair's own for single-token readouts
                        assert s["logp_first_plus"] == s["logp_plus"] and s["logp_first_minus"] == s["logp_minus"]
                        assert s["n_tokens_plus"] == 1 and s["n_tokens_minus"] == 1
                    out.append({"model": s["model"], "item": imap[s["transition_id"]], "arm": s.get("arm", "main"),
                                "action": s.get("action", "fail"), "readout": s["readout"], "condition": s["condition"],
                                "logp_plus": s["logp_plus"], "logp_minus": s["logp_minus"],
                                "logp_first_plus": s["logp_first_plus"] if full else None,
                                "logp_first_minus": s["logp_first_minus"] if full else None,
                                "n_tokens_plus": s["n_tokens_plus"] if full else None,
                                "n_tokens_minus": s["n_tokens_minus"] if full else None,
                                "seconds": s.get("seconds"), "prompt_tokens": s.get("prompt_tokens"),
                                # the record's own item hash; equal to the item's unless the record is stale
                                "item_hash": "" if s.get("item_hash") == hashes[s["transition_id"]] else s.get("item_hash")})
        write_csv_gz(DATA / fname, SCORE_COLS, out)
        sources[fname] = {"from": runs, "git_sha": shas, "files_sha256": files, "n_records": len(out),
                          "note": "L = logp_plus - logp_minus (checked equal to the stored L for every record); "
                                  "item_hash column empty when the record's item_hash equals its item's"}
    (DATA / "configs.json").write_text(json.dumps(configs, indent=1, sort_keys=True) + "\n")
    sources["configs.json"] = {"from": sorted({r for v in RUNS.values() for r in ([v] if isinstance(v, str) else v)}),
                               "note": "shard_00 config.json of each run, without run_id, shard, build/verify run names "
                                       "and pinned sha256 values"}
    sources["_archive_root"] = ("text-wm-runs-archive (local copy of the cluster run folders); paths starting ice: are "
                                "the Llama-3.2-3B authorization extension's run folders fetched from the cluster checkout "
                                "text-wm-tauauth-l32 (folder tauauth_l32/ of the fetch)")
    (DATA / "SOURCES.json").write_text(json.dumps(sources, indent=1, sort_keys=True) + "\n")
    for p in sorted(DATA.iterdir()):
        print(f"{p.name}: {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
