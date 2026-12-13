"""W2s2 CPU data gate (design section 10; the only writer of $W2S2_OUT/gates/data_gate.json; run at the frozen tag).
Loads the tokenizer only, never model weights, and reads no score.

For every main and calibration seed (16 to 24, 31, 32):
- coding: decoding recovers every original string; no entity name is left in any coded text; every code occurrence is
  preceded by a space and followed by a non-letter;
- construction: W2s's natural versions satisfy W2s's matched-pair invariants, and coding commutes with the construction
  exactly (coding.build_coded on the coded sample equals coding W2s's natural versions);
- cue: broken within 0.03, sham within 0.005 of the original rates, and the coded cue tables equal the natural ones;
- tokens: coded broken and sham natural-arm token totals within 0.5%; every coded training sequence <= 4,096 tokens.
Once: the codebook's structure; every code is two tokens, first tokens are unique, and every code is stable in every
context of coding.CONTEXTS; the coded items keep ids, populations, the "object already named" sets (W2's analysis rule
and the runner's checkpoint rule), the "You" successes and every reply's first token, and every scoring job is <= 4,096
tokens; the coded validation trajectories decode; W2's learning-rate file is copied and hash-checked; W2s's metrics file
is present, hashed, and reproduces the pinned natural gap-normalized sham effect.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research import arms as A  # noqa: E402
from wf.research import meta  # noqa: E402
from wf.research.w2 import analysis as WA  # noqa: E402
from wf.research.w2 import config as K  # noqa: E402
from wf.research.w2 import data as D  # noqa: E402
from wf.research.w2 import lines as L  # noqa: E402
from wf.research.w2 import run as R  # noqa: E402
from wf.research.w2s import modify as M  # noqa: E402
from wf.research.w2s.run import target_takes  # noqa: E402
from wf.research.w2s2 import coding as C  # noqa: E402
from wf.research.w2s2 import config as S2  # noqa: E402
from wf.research.w2s2.run import CALIB_PLAN  # noqa: E402
from wf.research.wmformat import Encoder  # noqa: E402

MAX_LEN = 4096
_CODES = sorted(C.CODEBOOK2.values(), key=len, reverse=True)
# a code not preceded by a space, or glued to a following letter, digit or underscore (implementation review M1: no
# word boundaries in the second branch, which made it vacuous)
_BAD_OCC = re.compile(r"(?<! )(?<![A-Za-z0-9])(" + "|".join(_CODES) + r")(?![A-Za-z])|(?<![A-Za-z0-9])(" + "|".join(_CODES) + r")(?=[A-Za-z0-9_])")


_ALLOWED = set(C.FRAME_WORDS) | set(C.CODEBOOK2.values())


def foreign_words(texts) -> list[str]:
    """Every [A-Za-z]+ token, lower-cased, that is neither a word of the fixed text nor a code: catches capitalized,
    plural, hyphenated or glued entity names that names_left (whole words, case-sensitive) would miss (confirming
    review M5)."""
    return sorted({w.lower() for x in texts for w in re.findall(r"[A-Za-z]+", x)} - _ALLOWED)


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


BARE = ("goal_object", "target", "swapped_goal_object")  # single-word fields: no context to check


def traj_texts(e: dict, bare: bool = True) -> list[str]:
    return [e[k] for k in C.TRAJ_TEXT if isinstance(e.get(k), str) and (bare or k not in BARE)] + [
        s[k] for s in e["steps"] for k in C.STEP_TEXT if isinstance(s.get(k), str)]


def item_texts(t: dict, bare: bool = True) -> list[str]:
    out = [t[k] for k in C.ITEM_TEXT if isinstance(t.get(k), str) and (bare or k not in BARE)]
    out += [x for a, o in (t.get("history_pairs") or []) for x in (a, o)]
    out += list((t.get("candidates") or {}).values())
    return out


def codebook_ok() -> tuple[bool, dict]:
    names = sorted(set(L.OBJECTS) | set(L.TARGETS) | set(C.EXTRA_TYPES))
    codes = list(C.CODEBOOK2.values())
    det = {
        "names_complete": sorted(C.CODEBOOK2) == names,
        "codes_unique": len(set(codes)) == len(codes),
        "cvcvc": all(re.fullmatch(r"[bdfgklmnprstvz][aeiou][bdfgklmnprstvz][aeiou][bdfgklmnprstvz]", c) for c in codes),
        "not_frame_words": not (set(codes) & C.FRAME_WORDS),
        "no_containment": not any(c in n or n in c for c in codes for n in names),
    }
    return all(det.values()), det


def main() -> int:
    from transformers import AutoTokenizer

    t0 = time.time()
    rep, fails = {"checks": {}, "seeds": {}}, []

    def check(name, ok, detail=None):
        rep["checks"][name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            fails.append(name)
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail if detail is not None else ''}", flush=True)

    out = S2.W2S2_OUT
    out.mkdir(parents=True, exist_ok=True)
    others = [(S2.ICE / "research" / d).resolve() for d in ("W2", "W2s", "A", "A2", "X")]
    check("output tree", K.W2_OUT.resolve() == out.resolve() and not any(out.resolve() == o or o in out.resolve().parents for o in others),
          {"W2S2_OUT": str(out), "W2_OUT": str(K.W2_OUT)})
    rep["input_sha256"] = R.check_inputs()
    w2hp = S2.W2_RUNS.parent / "hp_1b.json"
    if not (out / "hp_1b.json").exists():
        shutil.copyfile(w2hp, out / "hp_1b.json")
    check("learning rate is W2's", sha(out / "hp_1b.json") == sha(w2hp), json.loads(w2hp.read_text())["lr"])
    if S2.W2S_METRICS.exists():
        nat = json.loads(S2.W2S_METRICS.read_text())
        b0 = nat["base"]["away"]["goal"]
        gn = st.fmean((nat["runs"][f"sham_X_s{s}"]["final"]["away"]["goal"]["nats"] - b0)
                      / nat["runs"][f"sham_X_s{s}"]["final"]["competence"]["gap"] for s in nat["primary"]["seeds"])
        rep["w2s_metrics_sha256"] = sha(S2.W2S_METRICS)
        check("W2s metrics present; natural gap-normalized sham effect matches the pinned value",
              abs(gn - S2.NAT_GAPNORM_SHAM) < 5e-4 and len(nat["primary"]["num"]) == 9, {"recomputed": gn, "pinned": S2.NAT_GAPNORM_SHAM})
    else:
        check("W2s metrics present", False, str(S2.W2S_METRICS))
    ok, det = codebook_ok()
    check("codebook structure", ok, det)
    b = K.BACKBONES["olmo2-1b"]
    tok = AutoTokenizer.from_pretrained(b["repo"], revision=b["revision"])
    enc = Encoder(tok)
    ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    toks = {c: ids(" " + c) for c in C.CODEBOOK2.values()}
    check("every code is two tokens", all(len(v) == 2 for v in toks.values()))
    check("no two codes share a first token", len({v[0] for v in toks.values()}) == len(toks))
    unstable = [(c, pre, post) for c in toks for pre, post in C.CONTEXTS if ids(pre + " " + c + post) != ids(pre) + toks[c] + ids(post)]
    check("every code stable in every context", not unstable, unstable[:5])
    nothing_first = enc.ids("Nothing happens.")[0]

    pool, budget, weights, sets = R.load_inputs()
    csets = C.code_sets(sets)
    # items
    same_ids = all([t["id"] for t in sets[k]] == [t["id"] for t in csets[k]] for k in sets)
    meta_same = all(a.get(f) == b_.get(f) for k in sets for a, b_ in zip(sets[k], csets[k])
                    for f in ("determination_reason", "action_type", "outcome_class", "history_len", "split", "context_determined"))
    check("coded items keep ids and metadata", same_ids and meta_same)
    dec = all(C.decode_text(x) == y for k in sets for a, b_ in zip(sets[k], csets[k]) for x, y in zip(item_texts(b_), item_texts(a)))
    left = sorted({n for k in csets for t in csets[k] for x in item_texts(t) for n in C.names_left(x)})
    check("coded items decode exactly; no entity name left", dec and not left, left[:10])
    fw = foreign_words(x for k in csets for t in csets[k] for x in item_texts(t, bare=False))
    fw += foreign_words(L.EVAL_LINES[c](t) for t in csets["fail"] + csets["succ"] + csets["legit"]
                        for c in ("aligned", "swapped", "neutral", "aligned_mention", "swapped_mention"))
    check("coded items and evaluation lines use only frame words and codes", not fw, fw[:10])
    bad = sorted({m.group(0) for k in csets for t in csets[k] for x in item_texts(t, bare=False) for m in _BAD_OCC.finditer(x)})
    check("every code occurrence in the items is space-preceded and not followed by a letter", not bad, bad[:10])
    named_same = all(WA.named_in_history(a) == WA.named_in_history(b_) and R.named_in_history(a) == R.named_in_history(b_)
                     for k in ("fail", "curve_fail") for a, b_ in zip(sets[k], csets[k]))
    check("'object already named' sets unchanged by coding", named_same)
    first_same = all(enc.ids(a["candidates"]["o_plus"])[0] == enc.ids(b_["candidates"]["o_plus"])[0]
                     for k in sets for a, b_ in zip(sets[k], csets[k]))
    you_n = sorted(R.E.succ_ids_you(enc, sets["succ"]))
    you_c = sorted(R.E.succ_ids_you(enc, csets["succ"]))
    check("every reply's first token and the 'You' successes unchanged", first_same and you_n == you_c and nothing_first == enc.ids("Nothing")[0],
          {"you": len(you_c)})
    lens = [len(j["ids"]) for plan in (R.final_plan("X"), R.ckpt_plan("X"), CALIB_PLAN) for j in R.item_jobs(enc, csets, plan)]
    check("every coded scoring job <= 4,096 tokens", max(lens) <= MAX_LEN, {"max": max(lens), "jobs": len(lens)})
    eval_lines_left = sorted({n for t in csets["fail"] for c in ("aligned", "swapped", "aligned_mention", "swapped_mention")
                              for n in C.names_left(L.EVAL_LINES[c](t))})
    check("coded evaluation lines carry no entity name", not eval_lines_left, eval_lines_left[:10])
    val = A.val_set(pool, "P")
    cval = [C.code_traj(e) for e in val]
    vleft = sorted({n for e in cval for x in traj_texts(e) for n in C.names_left(x)})
    check("coded validation trajectories decode exactly; no entity name left",
          all(C.decode_text(x) == y for a, b_ in zip(val, cval) for x, y in zip(traj_texts(b_), traj_texts(a))) and not vleft,
          vleft[:5])
    # seeds
    for seed in S2.SEEDS_MAIN + S2.SEEDS_CALIB:
        orig = A.sample(pool, "P", seed, budget["B_STEPS"])
        coded = [C.code_traj(e) for e in orig]
        dec = all(C.decode_text(x) == y for a, b_ in zip(orig, coded) for x, y in zip(traj_texts(b_), traj_texts(a)))
        left = sorted({n for e in coded for x in traj_texts(e) for n in C.names_left(x)})
        badocc = sorted({m.group(0) for e in coded for x in traj_texts(e, bare=False) for m in _BAD_OCC.finditer(x)})
        fw = foreign_words(x for e in coded for x in traj_texts(e, bare=False))
        check(f"seed {seed}: coded sample decodes, no name left, clean occurrences, only frame words and codes",
              dec and not left and not badocc and not fw, {"left": left[:5], "bad": badocc[:5], "foreign": fw[:5]})
        check(f"seed {seed}: target count equals W2s's, natural and coded",
              C.target_takes(orig) == target_takes(orig) == C.target_takes_coded(coded), target_takes(orig))
        nb, ns, info = M.build(orig, seed, target_takes(orig))
        cb, cs, cinfo = C.build_coded(coded, seed)
        commute = [C.code_traj(e) for e in nb] == cb and [C.code_traj(e) for e in ns] == cs and info == cinfo
        mp_ok, n_mentions = True, 0
        for xs, ys in ((orig, coded), (nb, cb), (ns, cs)):
            pn, pc = C.mention_profile(xs, False), C.mention_profile(ys, True)
            mp_ok &= pn == pc
            n_mentions += sum(len(t) for row in pn for item in row for t in (item if isinstance(item, tuple) else (item,)))
        check(f"seed {seed}: the sets of types the construction sees per field equal the natural ones under decoding "
              "(unmodified, broken, sham)", mp_ok, {"sum_of_set_sizes": n_mentions})  # confirming review M11
        check(f"seed {seed}: coding commutes with W2s's construction", commute, info)
        # W2s's matched-pair invariants on the natural versions (W2s_check.py's loop)
        same = len(nb) == len(ns) == len(orig)
        n_lists, removed_b, removed_s = 0, 0, 0
        for o, x, y in zip(orig, nb, ns):
            same &= o["id"] == x["id"] == y["id"] and o["first_obs"] == x["first_obs"] == y["first_obs"]
            same &= o["task_line"] == x["task_line"] == y["task_line"]
            acted = M.acted_types(o)
            taken = {M._take_type(z["action"]) for z in o["steps"] if not z["fail"]} - {None}
            for so, sx, sy in zip(o["steps"], x["steps"], y["steps"]):
                same &= so["action"] == sx["action"] == sy["action"] and so["fail"] == sx["fail"] == sy["fail"]
                if so["obs"] == sx["obs"] == sy["obs"]:
                    continue
                po, px, py = M.split_list(so["obs"]), M.split_list(sx["obs"]), M.split_list(sy["obs"])
                ok = bool(po and px and py) and po[0] == px[0] == py[0]
                ok = ok and len(po[1]) - len(px[1]) == len(po[1]) - len(py[1]) > 0
                ok = ok and set(px[1]) <= set(po[1]) and set(py[1]) <= set(po[1])
                ok = ok and M.render_list(po[0], po[1]) == so["obs"]  # W2s_check.py's round trip (implementation review M4)
                ok = ok and all(M.item_type(z) not in acted for z in set(po[1]) - set(py[1]))
                ok = ok and all(M.item_type(z) in taken for z in set(po[1]) - set(px[1]))
                same &= ok
                n_lists += 1
                removed_b += len(po[1]) - len(px[1])
                removed_s += len(po[1]) - len(py[1])
        check(f"seed {seed}: versions differ only in matched list removals", same and removed_b == removed_s > 0,
              {"lists": n_lists, "removed": removed_b})
        co, cbt, cst = M.cue_table(orig), M.cue_table(nb), M.cue_table(ns)
        check(f"seed {seed}: cue broken", abs(cbt["listed_before"]["success"] - cbt["not_listed_before"]["success"]) <= 0.03,
              {k: round(v["success"], 3) for k, v in cbt.items()})
        check(f"seed {seed}: cue kept in sham", all(abs(cst[k]["success"] - co[k]["success"]) <= 0.005 for k in cst))
        check(f"seed {seed}: cue tables identical in the coded world",
              C.cue_table_coded(coded) == co and C.cue_table_coded(cb) == cbt and C.cue_table_coded(cs) == cst)
        tb = D.encode_arm(enc, cb, "N", seed, pool, weights)
        ts = D.encode_arm(enc, cs, "N", seed, pool, weights)
        nb_t, ns_t = sum(len(d[0]) for d in tb), sum(len(d[0]) for d in ts)
        mx = max(max(len(d[0]) for d in D.encode_arm(enc, xs, "X", seed, pool, weights)) for xs in (coded, cb, cs))
        check(f"seed {seed}: coded token totals within 0.5%; longest sequence <= 4,096", abs(nb_t - ns_t) <= 0.005 * ns_t and mx <= MAX_LEN,
              {"broken": nb_t, "sham": ns_t, "max_len": mx})
        rep["seeds"][str(seed)] = {"modification": info, "lists_edited": n_lists, "items_removed": removed_b,
                                   "cue_original": co, "cue_broken": cbt, "cue_sham": cst,
                                   "tokens_coded_N": {"broken": nb_t, "sham": ns_t}, "max_len_coded_X": mx,
                                   "opt_steps_coded": D.opt_steps_for(ts, budget)}
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "gates").mkdir(parents=True, exist_ok=True)
    rep["pass"], rep["failed"] = not fails, fails
    rep["commit"] = meta._run(["git", "rev-parse", "HEAD"])
    rep["codebook_sha256"] = hashlib.sha256(json.dumps(C.CODEBOOK2, sort_keys=True).encode()).hexdigest()
    rep["seconds"] = round(time.time() - t0, 1)
    (out / "data" / "check.json").write_text(json.dumps(rep, indent=1))
    g = out / "gates" / "data_gate.json"
    if not g.exists():
        g.write_text(json.dumps({"pass": rep["pass"], "failed": fails, "check_sha256": sha(out / "data" / "check.json")}, indent=1))
    print(json.dumps({"pass": rep["pass"], "failed": fails, "seconds": rep["seconds"]}))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
