"""Draw the audit sample and write the blinded rater packets and the (private) answer key.

Usage (run from outside the data folders):
  python -I draw_sample.py --per-item <bundle>/per_item --out <PRIVATE dir> --make-seed   # once: secret seed
  python -I draw_sample.py --per-item <bundle>/per_item --out <PRIVATE dir>               # draw + packets
  python -I draw_sample.py --per-item <bundle>/per_item --summary-only                    # public counts, no draw

The secret seed (written to <out>/SECRET_SEED.txt) drives every random choice: which canonical items are drawn,
unit identifiers, block assignment and order. Only its SHA256 is published (DESIGN.md). The seed hides only unit
identifiers, the K sample and the order, which carry no condition information; the task line behind a shown reply can
be recovered by matching history, action and reply against the per-item archives. Blindness therefore rests on raters
having no access to those archives (DESIGN.md Sec. 6). <out> must be outside every git repository; the script refuses
otherwise.

Re-running with the same seed reproduces the key files byte for byte; only the packets change when the packet format
or RATER_INSTRUCTIONS.md change (the instructions are embedded in the HTML packet).

Design (DESIGN.md Sec. 4): strata = model x item type x part (has a neutral-arm generation or not) x canonicality.
Strata whose items have any non-canonical generation (NC) are taken whole (census); canonical strata (K) are
sampled by permanent random numbers (one uniform per item, shared by all models, so the same item tends to be drawn
for every model and identical texts collapse into one shown unit). Every stored arm of a drawn item is shown.
A shown unit = one distinct (item, reply text); its label applies to every (model, arm) row with that text.
"""
import argparse
import csv
import hashlib
import html
import json
import random
import secrets
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_frame import MODELS, item_strata, load_frame  # noqa: E402

# n drawn per canonical stratum (per model); NC strata are censused.
K_ALLOC = {("R548_failure", "NV"): 36, ("R548_failure", "V"): 24,
           ("R548_success", "NV"): 8, ("R548_success", "V"): 8,
           ("ORIG_failure", "V"): 40}
DUP_FRACTION = 0.10   # share of shown units repeated for intra-rater agreement (half from NC units if available)
BLOCK_SIZE = 40


def prn(seed: str, source: str, item_id: str) -> float:
    h = hashlib.sha256(f"{seed}|{source}|{item_id}".encode()).hexdigest()
    return int(h[:15], 16) / 16 ** 15


def draw(rows, seed):
    strata, by = item_strata(rows)
    plan, sampled = [], {}
    for key in sorted(strata):
        m, ty, part, canon = key
        ids = strata[key]
        src = "ORIG" if ty.startswith("ORIG") else "R548"
        n = len(ids) if canon == "NC" else min(len(ids), K_ALLOC[(ty, part)])
        pick = sorted(ids, key=lambda i: prn(seed, src, i))[:n]
        plan.append(dict(model=m, item_type=ty, part=part, canon=canon, N=len(ids), n=n))
        for i in pick:
            sampled[(m, ty, i)] = key
    return plan, sampled, strata, by


def build_units(rows, items, sampled, rng):
    """Group sampled rows into shown units (source, item, text). Returns units dict and key rows."""
    units, key_rows = {}, []
    for r in rows:
        k = (r["model"], r["item_type"], r["item_id"])
        if k not in sampled:
            continue
        uk = (r["source"], r["item_id"], r["text"])
        if uk not in units:
            it = items[(r["source"], r["item_id"])]
            units[uk] = dict(source=r["source"], item_id=r["item_id"], history=it["history"], action=it["action"],
                             reply=r["text"], canonical=r["canonical"])
        key_rows.append(dict(unit_key=uk, **{c: r[c] for c in ("model", "source", "item_type", "item_id", "game_id",
                                                                "arm", "parser_cls", "parser_success", "canonical")},
                             stratum="|".join(sampled[k])))
    ids = set()
    for uk in sorted(units, key=lambda u: (u[0], u[1], u[2])):
        while True:
            uid = "U" + "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6))
            if uid not in ids:
                ids.add(uid)
                break
        units[uk]["unit_id"] = uid
    return units, key_rows


def add_duplicates(units, rng):
    ulist = sorted(units.values(), key=lambda u: u["unit_id"])
    n_dup = max(1, round(DUP_FRACTION * len(ulist)))
    nc = [u for u in ulist if not u["canonical"]]
    k = [u for u in ulist if u["canonical"]]
    n_nc = min(len(nc), n_dup // 2 + n_dup % 2)
    chosen = rng.sample(nc, n_nc) + rng.sample(k, min(len(k), n_dup - n_nc))
    used = {u["unit_id"] for u in ulist}
    dups = []
    for u in chosen:
        while True:
            uid = "U" + "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6))
            if uid not in used:
                used.add(uid)
                break
        dups.append(dict(u, unit_id=uid, dup_of=u["unit_id"]))
    return dups


def make_blocks(shown, rng):
    """Assign units to blocks so that units of the same item, and a duplicate and its original, fall in different
    blocks where possible; then shuffle within blocks. Returns list of blocks (lists of units)."""
    nb = max(1, -(-len(shown) // BLOCK_SIZE))
    blocks = [[] for _ in range(nb)]
    groups = defaultdict(set)  # block index -> item keys present
    order = shown[:]
    rng.shuffle(order)
    for u in order:
        ik = (u["source"], u["item_id"])
        free = [b for b in range(nb) if ik not in groups[b] and len(blocks[b]) < BLOCK_SIZE + 2]
        cand = free or list(range(nb))
        b = min(cand, key=lambda j: (len(blocks[j]), rng.random()))
        blocks[b].append(u)
        groups[b].add(ik)
    for b in blocks:
        rng.shuffle(b)
    rng.shuffle(blocks)
    return blocks


LABEL_COLS = ["outcome_label", "other_kind", "facts_contradicted", "comment"]
PACKET_COLS = ["unit_id", "block", "position", "history", "action", "reply"] + LABEL_COLS
INSTRUCTIONS = Path(__file__).resolve().parent / "RATER_INSTRUCTIONS.md"
FACTS_QUESTION = ("2. Does the reply state any fact, besides the outcome, that the history contradicts "
                  "or makes impossible?")
FACTS_OPTIONS = [("yes", "yes: at least one stated fact is contradicted"),
                 ("no", "no: facts are stated, none is contradicted"),
                 ("na", "na: nothing stated besides the outcome")]


def write_packet(path_base: Path, blocks, title):
    with open(path_base.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(PACKET_COLS)
        for bi, b in enumerate(blocks, 1):
            for pi, u in enumerate(b, 1):
                w.writerow([u["unit_id"], bi, pi, u["history"], u["action"], u["reply"], "", "", "", ""])
    path_base.with_suffix(".html").write_text(render_html(blocks, title))


def md_to_html(text):
    """Minimal renderer for RATER_INSTRUCTIONS.md: headings, nested bullets, paragraphs, **bold**, *italic*, `code`."""
    import re
    def inline(t):
        t = html.escape(t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
        return re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    out, depth, para = [], 0, []
    def flush():
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>")
            para.clear()
    for ln in text.splitlines():
        m = re.match(r"^( *)- (.*)$", ln)
        if m:
            flush()
            d = len(m.group(1)) // 2 + 1
            while depth < d:
                out.append("<ul>"); depth += 1
            while depth > d:
                out.append("</ul>"); depth -= 1
            out.append("<li>" + inline(m.group(2)) + "</li>")
            continue
        while depth > 0:
            out.append("</ul>"); depth -= 1
        if ln.startswith("#"):
            flush()
            lvl = min(4, len(ln) - len(ln.lstrip("#")) + 1)
            out.append(f"<h{lvl}>" + inline(ln.lstrip("#").strip()) + f"</h{lvl}>")
        elif not ln.strip():
            flush()
        else:
            para.append(ln.strip())
    flush()
    while depth > 0:
        out.append("</ul>"); depth -= 1
    return "\n".join(out)


def render_html(blocks, title):
    """Units are dicts with unit_id, history, action, reply and canonical (bool). The history is shown open for
    non-verbatim replies, where it is needed, and collapsed (one click) for verbatim ones."""
    esc = lambda s: html.escape(s).replace("\n", "<br>")
    parts = []
    for bi, b in enumerate(blocks, 1):
        parts.append(f"<h2>Block {bi}</h2>")
        for pi, u in enumerate(b, 1):
            uid = u["unit_id"]
            radios = lambda name, opts: " ".join(
                f'<label><input type="radio" name="{uid}:{name}" value="{o}"> {html.escape(d)}</label>'
                for o, d in ((x, x.replace("_", " ")) if isinstance(x, str) else x for x in opts))
            hist_open = "" if u["canonical"] else " open"
            parts.append(
                f'<div class="u" id="{uid}"><div class="hd">{uid} &middot; block {bi}, item {pi}</div>'
                f'<details{hist_open}><summary>History</summary><div class="h">{esc(u["history"])}</div></details>'
                f'<div class="a"><b>Action:</b> {esc(u["action"])}</div><div class="r"><b>Reply:</b> {esc(u["reply"])}</div>'
                f'<div class="q">1. Outcome the reply predicts: {radios("outcome_label", ["success", "failure", "other"])}</div>'
                f'<div class="q">1b. If other: {radios("other_kind", ["different_action", "state_only", "mixed_or_conditional", "unreadable"])}</div>'
                f'<div class="q">{html.escape(FACTS_QUESTION)}<br>{radios("facts_contradicted", FACTS_OPTIONS)}</div>'
                f'<div class="q">Comment: <input type="text" name="{uid}:comment" size="60"></div></div>')
    body = "\n".join(parts)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:sans-serif;max-width:60em;margin:auto}} .u{{border:1px solid #aaa;padding:.6em;margin:.8em 0}}
.hd{{color:#666;font-size:.85em}} .h{{font-family:monospace;white-space:normal;background:#f6f6f6;padding:.4em}}
.r{{background:#fff7d6;padding:.3em;margin:.3em 0}} .q{{margin:.2em 0}}
.ins{{border:1px solid #88a;padding:.6em;background:#f4f6ff}}</style></head><body>
<h1>{html.escape(title)}</h1><p>Work alone. Answers are kept in this browser (local storage) until you press the
button at the end, which downloads a CSV file to return. Nothing is sent anywhere. Click "History" to open or close a
history.</p>
<details open class="ins"><summary><b>Instructions (click to close or reopen)</b></summary>
{md_to_html(INSTRUCTIONS.read_text())}
</details>
{body}
<p><button onclick="dl()">Download my labels (CSV)</button> <span id="st"></span></p>
<script>
const K='audit:'+document.title;
function save(){{const d={{}};document.querySelectorAll('input').forEach(e=>{{if((e.type==='radio'&&e.checked)||(e.type==='text'&&e.value))d[e.name]=e.value;}});localStorage.setItem(K,JSON.stringify(d));}}
function load(){{const d=JSON.parse(localStorage.getItem(K)||'{{}}');document.querySelectorAll('input').forEach(e=>{{const v=d[e.name];if(v===undefined)return;if(e.type==='radio')e.checked=(e.value===v);else e.value=v;}});}}
document.addEventListener('change',save);document.addEventListener('input',save);load();
function dl(){{save();const d=JSON.parse(localStorage.getItem(K)||'{{}}');const ids=[...document.querySelectorAll('.u')].map(x=>x.id);
const q=s=>'"'+String(s||'').replace(/"/g,'""')+'"';let out='unit_id,outcome_label,other_kind,facts_contradicted,comment\\n';let miss=0;
for(const id of ids){{if(!d[id+':outcome_label'])miss++;out+=[id,d[id+':outcome_label'],d[id+':other_kind'],d[id+':facts_contradicted'],d[id+':comment']].map(q).join(',')+'\\n';}}
document.getElementById('st').textContent=miss?(miss+' items have no outcome label yet'):'all items labelled';
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([out],{{type:'text/csv'}}));a.download='labels.csv';a.click();}}
</script></body></html>"""


def sha256(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inside_git(p: Path) -> bool:
    r = subprocess.run(["git", "-C", str(p), "rev-parse", "--is-inside-work-tree"], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() == "true"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-item", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--make-seed", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    rows, items = load_frame(a.per_item)
    if a.summary_only:
        strata, _ = item_strata(rows)
        print(json.dumps({"|".join(k): len(v) for k, v in sorted(strata.items())}, indent=1))
        return
    a.out.mkdir(parents=True, exist_ok=True)
    if inside_git(a.out):
        sys.exit("refusing: output folder is inside a git work tree (the key must never enter a repository)")
    seed_file = a.out / "SECRET_SEED.txt"
    if a.make_seed:
        if seed_file.exists():
            sys.exit("seed exists; not overwriting")
        seed_file.write_text(secrets.token_hex(16) + "\n")
        print("seed sha256:", hashlib.sha256(seed_file.read_text().strip().encode()).hexdigest())
        return
    seed = seed_file.read_text().strip()
    rng = random.Random(seed)
    plan, sampled, strata, by = draw(rows, seed)
    units, key_rows = build_units(rows, items, sampled, rng)
    dups = add_duplicates(units, rng)
    shown = sorted(units.values(), key=lambda u: u["unit_id"]) + dups
    packets = {}
    for r in ("rater1", "rater2"):
        blocks = make_blocks(shown, random.Random(seed + r))
        write_packet(a.out / f"packet_{r}", blocks, f"Audit packet ({r})")
        packets[r] = blocks
    # private keys
    with open(a.out / "KEY_rows.csv", "w", newline="") as f:
        cols = ["unit_id", "model", "source", "item_type", "item_id", "game_id", "arm", "parser_cls", "parser_success",
                "canonical", "stratum"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for kr in key_rows:
            w.writerow(dict({c: kr[c] for c in cols if c != "unit_id"}, unit_id=units[kr["unit_key"]]["unit_id"]))
    with open(a.out / "KEY_units.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unit_id", "dup_of", "source", "item_id", "canonical", "reply"])
        for u in shown:
            w.writerow([u["unit_id"], u.get("dup_of", ""), u["source"], u["item_id"], int(u["canonical"]), u["reply"]])
    (a.out / "KEY_plan.json").write_text(json.dumps(plan, indent=1))
    n_nc = sum(not u["canonical"] for u in units.values())
    summary = dict(
        seed_sha256=hashlib.sha256(seed.encode()).hexdigest(), n_rows=len(key_rows), n_units=len(units),
        n_units_noncanonical=n_nc, n_duplicates=len(dups), n_shown=len(shown),
        n_blocks=len(packets["rater1"]),
        rows_by_model_type_arm={"|".join(k): v for k, v in sorted(Counter(
            (kr["model"], kr["item_type"], kr["arm"]) for kr in key_rows).items())},
        plan=plan)
    summary["sha256"] = {p.name: sha256(p) for p in sorted(a.out.glob("*")) if p.name.startswith(("KEY_", "packet_"))}
    (a.out / "draw_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("plan", "rows_by_model_type_arm", "sha256")}))


if __name__ == "__main__":
    main()
