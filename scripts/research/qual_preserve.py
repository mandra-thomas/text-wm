"""Write every goal-free practice/gate prompt of MX, SB-FMT and CL2 in full (chat messages before the model's own template), checked against the
hashes the jobs recorded. Usage: qual_preserve.py ARCHIVE OUT_DIR"""
import gzip, hashlib, json, sys
from pathlib import Path
from wf.research.mx import prompts as MP, world as MW
from wf.research.qf import fmt as QF
from wf.research.sb import prompts as SP
from wf.research.cl.run import read_jsonl
from wf.research.cl2 import config as K, prompts as CP, run as CR, world as CW
A, O = Path(sys.argv[1]), Path(sys.argv[2])
O.mkdir(parents=True, exist_ok=True)
rep = {}


def dump(name, rows):
    with gzip.open(O / f"{name}.jsonl.gz", "wt") as f:
        n = sum(1 for r in rows if f.write(json.dumps(r) + "\n"))
    return n


its = MW.items("practice", 48, MP.PRACTICE_CONDS)
h = hashlib.sha256(); h.update(MW.items_sha(its).encode()); [h.update(MP.prompt_sha(its, "practice", f).encode()) for f in MP.FORMATS]
g = json.loads((A / "MX/runs/gates/qwen3-8b.json").read_text())["practice_prompt_sha"]
rep["mx"] = {"prompts": dump("mx_practice_prompts", ({"id": t["id"], "item_hash": t["hash"], "format": f, "unit": MP.unit_key(u), "messages": MP.messages(t, u[1], u[0], u[2], f)}
             for f in MP.FORMATS for t in its for u in MP.units(t, "practice"))), "sha_matches_job": h.hexdigest() == g}
dump("mx_practice_items", its)
P = QF.load_items(A / "PA", "practice", None)
got = {(r["id"], r["unit"]): r["item_hash"] for r in read_jsonl(A / "QF/runs/sbfmt/practice/llama3.1-8b/chat7/scores.jsonl")}
us = [(t, u) for t in P for u in SP.units(t, "practice")]
rep["sbfmt"] = {"prompts": dump("sbfmt_practice_prompts", ({"id": t["id"], "item_hash": t["item_hash"], "format": n, "unit": SP.unit_key(u), "success": t.get("item_set"), "messages": QF.messages(t, u, f)}
                for n, f in {**QF.FORMATS, "pa_sb_chat3": QF.PA_FORMAT}.items() for t, u in us)), "ids_and_hashes_match_scores": got == {(t["id"], SP.unit_key(u)): t["item_hash"] for t, u in us}}
units = CR.units_of("gate")
meta = json.loads((A / "CL2/runs/r1/gate/qwen3-8b/run_meta.json").read_text())


def cl2():
    for x in units:
        hist = CR.C.WC.freeze_hist(x.spec.prefix)
        for f in K.COMPONENTS[x.comp]:
            for q in CW.questions(x.spec.task, f != "house"):
                yield {"uid": x.uid, "spec": CR.spec_sha(x.spec), "family": f, "question": list(q), "history_key": CR.LP.hist_key(hist), "layout": [list(v) if isinstance(v, (tuple, list)) else v for v in x.spec.layout],
                       "messages": CP.messages(x.spec.task, "neutral", hist, q, K.GEN, f)}


rec = {r["uid"]: r["spec"] for r in read_jsonl(A / "CL2/runs/r1/gate/qwen3-8b/scores.jsonl")}
rep["cl2"] = {"prompts": dump("cl2_gate_prompts", cl2()), "prompt_sha_matches_job": CP.prompt_sha(K.GEN) == meta["prompt_sha"], "specs_match_scores": rec == {u.uid: CR.spec_sha(u.spec) for u in units}}
(O / "prompts_check.json").write_text(json.dumps(rep, indent=1) + "\n")
print(json.dumps(rep))
