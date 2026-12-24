"""TJF G4 human reader: blinded annotation page (build) and join of the exported answers to item keys (score).

  build: python scripts/research/tjf_g4_human.py build --traj trajectories_<pop>.jsonl.gz --pop A --out <dir>
  score: python scripts/research/tjf_g4_human.py score --answers <export.json> --keys <dir>/keys/G4_<pop>_keys.json --out <dir>

The sample is splits.audit_sample (note 4.2: 100 settled failures of development games, smallest
sha256("TJF-audit|<pop>|" + traj_hash)). Each item carries only what the model reader sees (audit_prompt.audit_text):
the state sentence, the PDDL goal, the room description and the numbered event-cut steps. No arm, score, model, agent,
outcome flag, game id or hash goes into the page; the item-to-trajectory key goes to a separate keys file.
Display order: ascending sha256("TJF-G4-human-order|<pop>|" + traj_hash) (a fixed, outcome-blind shuffle).
This file contains no data. The page is self-contained (no network, no external libraries)."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.tjf import splits  # noqa: E402
from wf.research.tjf.audit_prompt import AUDIT_PROMPT_SHA  # noqa: E402
from wf.research.tjf.cut import shown_steps  # noqa: E402
from wf.research.tjf.params import HUMAN_READER  # noqa: E402
from wf.research.tjf.render import state_sentence, steps_text  # noqa: E402

ORDER_PREFIX = "TJF-G4-human-order|"
ITEM_FIELDS = ("item_id", "goal_sentence", "pddl_goal", "room", "record")
ANSWERS = ("FALSE", "TRUE", "UNCLEAR")
FORMAT = "tjf-g4-human-v1"
Z95 = 1.959963984540054


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def load_rows(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def make_items(rows, pop: str, allow_missing_pddl: bool = False):
    sample = splits.audit_sample(rows, pop)
    if len(sample) != 100:
        raise ValueError(f"audit sample has {len(sample)} trajectories, not 100")
    missing = [r for r in sample if not r["goal"].get("pddl_goal")]
    if missing and not allow_missing_pddl:
        raise ValueError(f"{len(missing)} sampled trajectories have no PDDL goal; build the trajectory file with --goals "
                         "(cluster step) or pass --allow-missing-pddl for a PREVIEW page that must not be annotated")
    rank = {r["traj_hash"]: i + 1 for i, r in enumerate(sample)}
    ordered = sorted(sample, key=lambda r: _h(ORDER_PREFIX + pop + "|" + r["traj_hash"]))
    items, keys = [], []
    for i, r in enumerate(ordered):
        iid = f"{pop}-{i + 1:03d}"
        items.append(dict(item_id=iid, goal_sentence=state_sentence(r["goal"]), pddl_goal=r["goal"].get("pddl_goal") or "",
                          room=r["room"], record=steps_text(shown_steps(r, "event"))))
        keys.append(dict(item_id=iid, traj_hash=r["traj_hash"], game_id=r["game_id"], sample_rank=rank[r["traj_hash"]],
                         goal_source=r["goal"]["source"], cut_len=r["cut_len"]))
    return items, keys, bool(missing)


def items_sha(items) -> str:
    return _h(json.dumps(items, sort_keys=True, ensure_ascii=True))


def build(traj, pop, out, allow_missing_pddl=False):
    rows = load_rows(traj)
    items, keys, preview = make_items(rows, pop, allow_missing_pddl)
    sha = items_sha(items)
    meta = dict(format=FORMAT, pop=pop, items_sha256=sha, n_items=len(items), preview=preview)
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out, "keys"), exist_ok=True)
    ip = os.path.join(out, f"G4_{pop}_items.json")
    hp = os.path.join(out, f"G4_{pop}_annotate.html")
    kp = os.path.join(out, "keys", f"G4_{pop}_keys.json")
    json.dump(dict(meta=meta, items=items), open(ip, "w"), indent=1, sort_keys=True)
    open(hp, "w", encoding="utf-8").write(render_page(meta, items))
    traj_sha = hashlib.sha256(open(traj, "rb").read()).hexdigest()
    json.dump(dict(meta=meta, trajectories_file=os.path.basename(traj), trajectories_sha256=traj_sha,
                   audit_prompt_sha=AUDIT_PROMPT_SHA, order_rule=f'ascending sha256("{ORDER_PREFIX}{pop}|" + traj_hash)',
                   keys=keys), open(kp, "w"), indent=1, sort_keys=True)
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for p in (ip, hp, kp):
            f.write(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, out)}\n")
    return dict(items=ip, html=hp, keys=kp, items_sha256=sha, preview=preview)


def wilson_lower(k, n, z=Z95):
    if n == 0:
        return float("nan")
    p = k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def score(answer_paths, keys_path, out, partial=False):
    K = json.load(open(keys_path))
    meta, keys = K["meta"], K["keys"]
    merged = {}
    for p in answer_paths:
        A = json.load(open(p))
        if A.get("format") != FORMAT or A.get("pop") != meta["pop"] or A.get("items_sha256") != meta["items_sha256"]:
            raise ValueError(f"{p}: export does not belong to this item set (format, population or items hash differ)")
        for iid, rec in A["answers"].items():
            if iid not in {k["item_id"] for k in keys}:
                raise ValueError(f"{p}: unknown item {iid}")
            if rec.get("answer") not in ANSWERS:
                raise ValueError(f"{p}: item {iid} has answer {rec.get('answer')!r}")
            old = merged.get(iid)
            if old is None or (rec.get("changed_at") or "") >= (old.get("changed_at") or ""):
                merged[iid] = rec
    missing = [k["item_id"] for k in keys if k["item_id"] not in merged]
    if missing and not partial:
        raise ValueError(f"{len(missing)} items unanswered (first: {missing[:5]}); pass --partial for a progress readout")
    pop = meta["pop"]
    os.makedirs(out, exist_ok=True)
    cp = os.path.join(out, f"audit_human_{pop}.csv")
    with open(cp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "traj_hash", "game_id", "answer", "first_answer", "note", "answered_at", "changed_at"])
        for k in keys:
            r = merged.get(k["item_id"])
            if r:
                w.writerow([k["item_id"], k["traj_hash"], k["game_id"], r["answer"], r.get("first_answer", ""),
                            r.get("note", ""), r.get("answered_at", ""), r.get("changed_at", "")])
    n = len(merged)
    c = Counter(r["answer"] for r in merged.values())
    summ = dict(pop=pop, reader=HUMAN_READER, items_sha256=meta["items_sha256"], preview=meta["preview"],
                n_items=len(keys), n_answered=n, missing=missing, counts={a: c.get(a, 0) for a in ANSWERS},
                confirmed_false=c.get("FALSE", 0), confirmed_share=c.get("FALSE", 0) / n if n else None,
                wilson_lower_95=wilson_lower(c.get("FALSE", 0), n) if n else None,
                bar_95_of_100_point_estimate=(c.get("FALSE", 0) >= 95) if (n == 100 and not missing) else None,
                changed_answers=sum(1 for r in merged.values() if r.get("first_answer") not in (None, r["answer"])),
                not_confirmed=[dict(item_id=k["item_id"], traj_hash=k["traj_hash"], game_id=k["game_id"],
                                    answer=merged[k["item_id"]]["answer"], note=merged[k["item_id"]].get("note", ""))
                               for k in keys if k["item_id"] in merged and merged[k["item_id"]]["answer"] != "FALSE"],
                answer_files=[os.path.basename(p) for p in answer_paths],
                note="Only FALSE confirms the parser (note 4.2). The gate also needs the model reader's bar; adjudication "
                     "of the not-confirmed cases is recorded separately and never changes the gate count.")
    sp = os.path.join(out, f"audit_human_{pop}_summary.json")
    json.dump(summ, open(sp, "w"), indent=1)
    return cp, sp, summ


def render_page(meta, items) -> str:
    data = json.dumps(dict(meta=meta, items=items), ensure_ascii=True).replace("</", "<\\/")
    return PAGE.replace("__DATA__", data).replace("__POP__", meta["pop"])


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:">
<title>G4 blind reading, population __POP__</title>
<style>
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#f6f6f4;color:#1d1d1b}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:8px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;z-index:2}
header b{font-size:15px} .prog{font-variant-numeric:tabular-nums} .bar{width:180px;height:8px;background:#e5e5e0;border-radius:4px;overflow:hidden}
.bar>div{height:100%;background:#2f6f4f} main{max-width:980px;margin:0 auto;padding:12px 16px 80px}
.card{background:#fff;border:1px solid #ddd;border-radius:6px;padding:12px 16px;margin:12px 0}
pre{white-space:pre-wrap;word-wrap:break-word;font-family:Menlo,Consolas,monospace;font-size:13px;line-height:1.45;margin:4px 0}
.goal{font-size:17px;font-weight:600} .lab{font-size:12px;color:#666;text-transform:uppercase;letter-spacing:.04em;margin-top:8px}
.ans{display:flex;gap:10px;flex-wrap:wrap;margin:8px 0} .ans button{font-size:15px;padding:10px 16px;border:2px solid #999;border-radius:6px;background:#fff;cursor:pointer}
.ans button.sel{border-color:#1d1d1b;background:#1d1d1b;color:#fff} button{cursor:pointer}
textarea{width:100%;min-height:48px;font:inherit;box-sizing:border-box} .nav{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.small{font-size:12px;color:#666} .warn{background:#b3261e;color:#fff;padding:10px 16px;font-weight:600}
details summary{cursor:pointer;font-weight:600} kbd{border:1px solid #bbb;border-bottom-width:2px;border-radius:3px;padding:0 4px;font-size:12px;background:#fafafa}
#toast{position:fixed;bottom:16px;left:50%;transform:translateX(-50%);background:#1d1d1b;color:#fff;padding:8px 14px;border-radius:6px;display:none}
</style></head><body>
<div id="previewwarn" class="warn" style="display:none">PREVIEW BUILD: the formal (PDDL) goal is not in this build yet, and the sample may still change once the cluster goal files are used. Do not annotate this page; answers from it are not the G4 reading.</div>
<header><b>G4 blind reading, population __POP__</b>
<span class="prog" id="prog"></span><div class="bar"><div id="barfill"></div></div>
<span class="prog" id="pos"></span>
<button id="bExport">Export answers</button>
<label class="small"><input type="file" id="fImport" accept=".json,application/json" style="display:none"><button id="bImport">Import answers</button></label>
<button id="bHelp">Instructions</button></header>
<main>
<details class="card" id="instr"><summary>Instructions (read once, about 2 minutes)</summary>
<p>You will read 100 records of an agent acting in a text-based household environment (ALFWorld). Each record shows a goal condition defined by the environment, its formal version, the room description and the numbered actions with the environment's observations.</p>
<p><b>The question for every record:</b> is the goal condition <b>false at the end of the record</b>?</p>
<ul>
<li><b>FALSE</b> (key <kbd>F</kbd>): the condition does not hold at the end of the record.</li>
<li><b>TRUE</b> (key <kbd>T</kbd>): the condition holds at the end of the record.</li>
<li><b>UNCLEAR</b> (key <kbd>U</kbd>): the record does not allow a decision.</li>
</ul>
<p>Use only what the observations show. In this environment heating an object makes it hot and removes cold, cooling makes it cold and removes hot, and cleaning makes it clean. These are the same material, question and rules the model reader receives.</p>
<p>You are blind to everything else on purpose: the page shows no task line, no thoughts, no condition, score, model or file name, and the order is shuffled. Do not look up the records elsewhere, and do not consult the model reader's answers.</p>
<p>The note box is optional: use it for anything that made a record hard (it helps the adjudication later). Your answer is recorded as you give it; you can change it, and the page keeps your first answer as well.</p>
<p><b>Keys:</b> <kbd>F</kbd> <kbd>T</kbd> <kbd>U</kbd> answer and move on; <kbd>&rarr;</kbd> or <kbd>J</kbd> next; <kbd>&larr;</kbd> or <kbd>K</kbd> previous; <kbd>G</kbd> next unanswered; <kbd>N</kbd> write a note (<kbd>Esc</kbd> leaves the note box); <kbd>E</kbd> export.</p>
<p><b>Saving:</b> every answer is saved in this browser at once; reopen the same file in the same browser to resume where you stopped. Every 10 answers the page also downloads a backup file. When you finish, press <b>Export answers</b> and send the downloaded file back. To move to another computer or browser, export there, then <b>Import answers</b> on the new one.</p>
</details>
<div class="card" id="itemcard">
<div class="small" id="iid"></div>
<div class="lab">Goal condition</div><div class="goal" id="goal"></div>
<div class="lab">Formal goal (PDDL)</div><pre id="pddl"></pre>
<div class="lab">Record</div><pre id="room"></pre><pre id="rec"></pre>
</div>
<div class="card">
<div><b>Is the goal condition false at the end of the record?</b></div>
<div class="ans"><button data-a="FALSE">FALSE: does not hold <kbd>F</kbd></button><button data-a="TRUE">TRUE: holds <kbd>T</kbd></button><button data-a="UNCLEAR">UNCLEAR: cannot decide <kbd>U</kbd></button></div>
<div class="lab">Note (optional, <kbd>N</kbd>)</div><textarea id="note" placeholder="Optional"></textarea>
<div class="nav" style="margin-top:8px"><button id="bPrev">&larr; Previous</button><button id="bNext">Next &rarr;</button><button id="bGo">Next unanswered (G)</button>
<span class="small" id="saved"></span></div>
</div>
<p class="small">Autosave backups: every 10 answers this page downloads a file named G4___POP___answers_autosave_NNN.json. If the browser asks whether to allow multiple downloads, allow it. <button id="bReset" class="small">Clear all answers in this browser</button></p>
<div id="selftest" style="display:none"></div>
</main><div id="toast"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const META = D.meta, ITEMS = D.items, IDS = ITEMS.map(x => x.item_id), ANS = ["FALSE","TRUE","UNCLEAR"];
const KEY = "tjf-g4-" + META.pop + "-" + META.items_sha256.slice(0,16);
function now(){ return new Date().toISOString(); }
function blank(){ return {answers:{}, pos:0, autosaved:0}; }
function loadState(key){ try { const s = JSON.parse(localStorage.getItem(key) || "null"); return s && s.answers ? s : blank(); } catch(e){ return blank(); } }
function saveState(key, s){ localStorage.setItem(key, JSON.stringify(s)); }
function nAnswered(s){ return IDS.filter(i => s.answers[i] && ANS.includes(s.answers[i].answer)).length; }
function setAnswer(s, iid, a){ const t = now(), r = s.answers[iid];
  if (r) { r.answer = a; r.changed_at = t; } else { s.answers[iid] = {answer:a, first_answer:a, note:"", answered_at:t, changed_at:t}; } }
function setNote(s, iid, txt){ const r = s.answers[iid]; if (r) { r.note = txt; r.changed_at = now(); } else { s.notes = s.notes || {}; s.notes[iid] = txt; } }
function buildExport(s){ const out = {}; IDS.forEach(i => { if (s.answers[i]) out[i] = s.answers[i]; });
  return {format:META.format, pop:META.pop, items_sha256:META.items_sha256, n_items:META.n_items, n_answered:nAnswered(s), exported_at:now(), answers:out}; }
function mergeImport(s, E){
  if (E.format !== META.format || E.pop !== META.pop || E.items_sha256 !== META.items_sha256) throw new Error("This file belongs to a different item set (population or items hash differ).");
  let n = 0; Object.keys(E.answers || {}).forEach(i => { const r = E.answers[i];
    if (!IDS.includes(i) || !ANS.includes(r.answer)) throw new Error("Bad record for item " + i);
    const o = s.answers[i]; if (!o || (r.changed_at || "") >= (o.changed_at || "")) { s.answers[i] = r; n++; } });
  return n; }
let download = function(name, obj){ const b = new Blob([JSON.stringify(obj, null, 1)], {type:"application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = name; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000); }
function stamp(){ return now().replace(/[-:]/g,"").slice(0,15); }
function toast(t){ const e = document.getElementById("toast"); e.textContent = t; e.style.display = "block"; clearTimeout(toast.h); toast.h = setTimeout(() => e.style.display = "none", 2200); }

let S = null;
function render(){
  const it = ITEMS[S.pos], r = S.answers[it.item_id], n = nAnswered(S);
  document.getElementById("iid").textContent = "Item " + (S.pos+1) + " of " + ITEMS.length + " (" + it.item_id + ")";
  document.getElementById("goal").textContent = it.goal_sentence;
  document.getElementById("pddl").textContent = it.pddl_goal || "(not in this preview build)";
  document.getElementById("room").textContent = it.room;
  document.getElementById("rec").textContent = it.record;
  document.querySelectorAll(".ans button").forEach(b => b.classList.toggle("sel", !!r && r.answer === b.dataset.a));
  document.getElementById("note").value = r ? (r.note || "") : ((S.notes || {})[it.item_id] || "");
  document.getElementById("prog").textContent = n + " / " + ITEMS.length + " answered";
  document.getElementById("barfill").style.width = (100*n/ITEMS.length) + "%";
  document.getElementById("pos").textContent = "showing " + (S.pos+1);
  document.getElementById("saved").textContent = r ? ("answered " + r.answer + (r.first_answer !== r.answer ? " (first answer " + r.first_answer + ")" : "")) : "not answered yet";
  window.scrollTo(0, 0);
}
function go(p){ S.pos = Math.max(0, Math.min(ITEMS.length-1, p)); saveState(KEY, S); render(); }
function nextUnanswered(){ for (let k = 1; k <= ITEMS.length; k++){ const p = (S.pos + k) % ITEMS.length; if (!S.answers[IDS[p]]) return go(p); } toast("All items answered. Press Export answers."); }
function answer(a){
  const iid = IDS[S.pos], had = !!S.answers[iid];
  const pend = (S.notes || {})[iid]; setAnswer(S, iid, a); if (pend && !had) { S.answers[iid].note = pend; delete S.notes[iid]; }
  saveState(KEY, S); const n = nAnswered(S);
  if (!had && n % 10 === 0 && n > (S.autosaved || 0)) { S.autosaved = n; saveState(KEY, S);
    download("G4_" + META.pop + "_answers_autosave_" + String(n).padStart(3,"0") + ".json", buildExport(S)); toast("Backup downloaded (" + n + " answers)"); }
  if (n === ITEMS.length && !had) { render(); toast("All 100 answered. Press Export answers and send the file."); return; }
  if (S.pos < ITEMS.length-1) go(S.pos+1); else nextUnanswered();
}
function selftest(){
  const T = "tjf-g4-selftest", out = [];
  try { localStorage.removeItem(T);
    let s = loadState(T); setAnswer(s, IDS[0], "FALSE"); setAnswer(s, IDS[1], "UNCLEAR"); setNote(s, IDS[1], "hard one"); setAnswer(s, IDS[1], "TRUE");
    saveState(T, s); const re = loadState(T); const E = buildExport(re);
    const ok1 = E.n_answered === 2 && E.answers[IDS[1]].first_answer === "UNCLEAR" && E.answers[IDS[1]].answer === "TRUE" && E.answers[IDS[1]].note === "hard one";
    const txt = JSON.stringify(E); localStorage.removeItem(T); let s2 = loadState(T); const m = mergeImport(s2, JSON.parse(txt));
    const ok2 = m === 2 && JSON.stringify(buildExport(s2).answers) === JSON.stringify(E.answers);
    let bad = false; try { mergeImport(blank(), Object.assign({}, E, {items_sha256:"x"})); } catch(e){ bad = true; }
    const keep = localStorage.getItem(KEY), keepS = S, names = [], realDl = download;
    S = blank(); download = (nm, obj) => names.push(nm + ":" + obj.n_answered);
    for (let k = 0; k < 21; k++) answer("FALSE"); go(0); answer("TRUE");
    const ok3 = names.join(",") === "G4_" + META.pop + "_answers_autosave_010.json:10,G4_" + META.pop + "_answers_autosave_020.json:20" && nAnswered(S) === 21 && S.answers[IDS[0]].first_answer === "FALSE" && S.answers[IDS[0]].answer === "TRUE";
    download = realDl; S = keepS; if (keep === null) localStorage.removeItem(KEY); else localStorage.setItem(KEY, keep); render();
    out.push("items=" + ITEMS.length, "persist_export=" + ok1, "import_roundtrip=" + ok2, "rejects_foreign=" + bad, "autosave_every_10=" + ok3 + " [" + names.join(",") + "]");
    out.push("SELFTEST " + (ITEMS.length === META.n_items && ok1 && ok2 && bad && ok3 ? "PASS" : "FAIL"));
    out.push("EXPORT_JSON=" + txt); localStorage.removeItem(T);
  } catch(e){ out.push("SELFTEST FAIL " + e); }
  const d = document.getElementById("selftest"); d.textContent = out.join(" | "); d.style.display = "block";
}
function init(){
  if (META.preview) document.getElementById("previewwarn").style.display = "block";
  S = loadState(KEY); if (nAnswered(S) === 0) document.getElementById("instr").open = true;
  document.querySelectorAll(".ans button").forEach(b => b.addEventListener("click", () => answer(b.dataset.a)));
  document.getElementById("bPrev").onclick = () => go(S.pos-1);
  document.getElementById("bNext").onclick = () => go(S.pos+1);
  document.getElementById("bGo").onclick = nextUnanswered;
  document.getElementById("bHelp").onclick = () => { const d = document.getElementById("instr"); d.open = !d.open; if (d.open) window.scrollTo(0,0); };
  document.getElementById("note").addEventListener("input", e => { setNote(S, IDS[S.pos], e.target.value); saveState(KEY, S); });
  const doExport = () => { download("G4_" + META.pop + "_answers_" + nAnswered(S) + "of" + ITEMS.length + "_" + stamp() + ".json", buildExport(S)); toast("Exported " + nAnswered(S) + " answers"); };
  document.getElementById("bExport").onclick = doExport;
  document.getElementById("bImport").onclick = () => document.getElementById("fImport").click();
  document.getElementById("fImport").addEventListener("change", e => { const f = e.target.files[0]; if (!f) return; const rd = new FileReader();
    rd.onload = () => { try { const n = mergeImport(S, JSON.parse(rd.result)); saveState(KEY, S); render(); toast("Imported " + n + " answers"); } catch(err){ alert(err.message); } e.target.value = ""; };
    rd.readAsText(f); });
  document.getElementById("bReset").onclick = () => { if (confirm("Clear all answers stored in this browser? Export first if you want to keep them.") && confirm("Really clear?")) { S = blank(); saveState(KEY, S); render(); } };
  document.addEventListener("keydown", e => {
    if (e.target.tagName === "TEXTAREA") { if (e.key === "Escape") e.target.blur(); return; }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === "f") answer("FALSE"); else if (k === "t") answer("TRUE"); else if (k === "u") answer("UNCLEAR");
    else if (k === "arrowright" || k === "j") go(S.pos+1); else if (k === "arrowleft" || k === "k") go(S.pos-1);
    else if (k === "g") nextUnanswered(); else if (k === "n") { e.preventDefault(); document.getElementById("note").focus(); }
    else if (k === "e") doExport(); else return;
    e.preventDefault(); });
  render();
  if (location.hash === "#selftest") selftest();
}
init();
</script></body></html>
"""


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--traj", required=True)
    b.add_argument("--pop", required=True, choices=["A", "B"])
    b.add_argument("--out", required=True)
    b.add_argument("--allow-missing-pddl", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--answers", required=True, nargs="+")
    s.add_argument("--keys", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--partial", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(json.dumps(build(a.traj, a.pop, a.out, a.allow_missing_pddl), indent=1))
    else:
        cp, sp, summ = score(a.answers, a.keys, a.out, a.partial)
        print(json.dumps({k: summ[k] for k in ("n_answered", "counts", "confirmed_false", "wilson_lower_95",
                                                 "bar_95_of_100_point_estimate", "preview")}, indent=1))


if __name__ == "__main__":
    main()
