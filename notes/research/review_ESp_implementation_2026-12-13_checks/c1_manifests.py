"""Check config models vs manifests vs archive: hashes, stored scores (120 probes x 3 roles untagged), source probe ids, run_meta base."""
import json, hashlib, sys
from pathlib import Path
from wf.research.esp import config as C, score as SC
ARCH = Path("/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/research_2026-12")
LOCAL_ROOT = {"qwen": ARCH / "DR3/runs", "olmo7": ARCH / "W8d", "olmo1": ARCH / "B2"}
SRC = {"qwen": ARCH / "DR3/probes/probes.jsonl", "olmo7": ARCH / "B2/probes/probes.jsonl", "olmo1": ARCH / "B2/probes/probes.jsonl"}
for plat in ("qwen", "olmo7", "olmo1"):
    spec = C.PLATFORMS[plat]
    man = SC.read_manifest(Path(spec["manifest"]))
    models = C.models(plat)
    rels = {m["rel"] for m in models}
    print(plat, "models", len(models), "manifest", len(man), "rels==manifest", rels == set(man), "src cfg", spec["source_probes"].split("research/")[1], "root cfg", spec["manifest_root"].split("research/")[1])
    src = {}
    for line in open(SRC[plat]):
        r = json.loads(line); src[r["probe_id"]] = r
    bad_hash, missing, few, tags, bases, gpus, extra_tags, sets, notsrc = [], [], [], set(), set(), set(), set(), set(), 0
    for m in models:
        rd = LOCAL_ROOT[plat] / m["rel"]
        f = rd / "adapter_final_bf16/adapter_model.safetensors"
        if not f.exists():
            missing.append(m["rel"]); continue
        if SC.file_sha256(f) != man.get(m["rel"]):
            bad_hash.append(m["rel"])
        pids, L = SC.stored_scores(rd / "scores_final.jsonl")
        insrc = [p for p in pids if p in src]
        notsrc += len(pids) - len(insrc)
        if len(insrc) < C.REPRO_N:
            few.append((m["rel"], len(insrc)))
        for line in open(rd / "scores_final.jsonl"):
            r = json.loads(line); tags.add((r.get("tag_mode"), r.get("query_tag")))
        sets.add(tuple(sorted({src[p]["set"] for p in insrc[:C.REPRO_N]})))
        meta = json.loads((rd / "run_meta.json").read_text()) if (rd / "run_meta.json").exists() else {}
        cfg = json.loads((rd / "config.json").read_text()) if (rd / "config.json").exists() else {}
        bases.add(str(meta.get("base") or cfg.get("base") or [a for a in meta.get("argv", []) if "snapshots" in a or "/tmp/" in a]))
        gpus.add(meta.get("gpu", "?").split(",")[0])
        ac = json.loads((rd / "adapter_final_bf16/adapter_config.json").read_text())
        bases.add("adapter_config base: " + str(ac.get("base_model_name_or_path")))
    print("  missing", missing[:3], len(missing), "bad_hash", len(bad_hash), "few<120", few[:3], len(few), "pids not in src", notsrc)
    print("  tag modes", tags, "check sets", sets)
    print("  bases", list(bases)[:6]); print("  gpus", gpus)
