"""FU-NREG: registration-paired goal effect at natural ALFWorld decision states (follow-up design,
notes/research/followups_conditional_2026-12-14.md).

PA-SB measures, in scripted TextWorld histories, whether the goal effect lives on items whose deciding fact the model
has registered. natcons scores aware and blind world models at the natural states of a competent ALFWorld agent. This
study asks PA-SB's question at natcons's states, in natcons's own prompts and readouts:

- items: at every with-list natural state (``data/natcons/natural_states_v1.jsonl.gz``, built from the archive, no
  world-model score in it) whose planner-inserted take of the goal object is settled-failing (natcons's stress
  candidates; the history shows the receptacle's contents without the object, or the receptacle closed), one failure
  item; and every natural goal-object take whose success the history settles (the object was seen at the receptacle,
  the agent is there with empty hands), one success item;
- registration: under the task-blind prompt, the deciding fact is asked in two polarities (yes/no) and as a forced
  choice in both option orders; for contents failures a partner question about an object the history shows at the
  same receptacle (truth the other way) is asked the same way (PA-SB's pair rule: a fixed "absent" or "No" prior
  cannot register an item);
- outcome: natcons's readouts (Qwen3-8B plain text, observation readout; OLMo-2 chat yes/no) under the blind, aware and
  swapped prompts; the goal effect is aware minus blind (natcons's contrast) and aware minus swapped.

Order (contrast-blind gate first): the blind and belief units of every item are scored, then the gate (G0 tokens and
finiteness; G2: blind AUC of settled successes against failures at least 0.75; BG: the belief readout separates the
partner questions from the failure questions, AUC at least 0.75) is computed from them and written, and only then the
aware and swapped units are scored. No natcons score or analysis output is read.

    python -m wf.research.fu.nreg score --root R --model qwen3-8b [--max-states N] [--stop-epoch T]
    python -m wf.research.fu.nreg analyse --root R --models qwen3-8b,olmo2-7b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

from wf.research.fu import common as C

STUDY = "nreg"
FROZEN_STUDIES = ("nreg",)
MODELS_DEFAULT = ("qwen3-8b", "olmo2-7b")
TITLE = "FU-NREG: registration at natural ALFWorld decision states"
G2_AUC = 0.75
BG_AUC = 0.75
MIN_REG = 30
MIN_GAMES = 15
VANISH_RATIO = 0.2  # PA-SB's rule: "vanishes" if the 90% interval of registered / unregistered lies below 0.2
STEP_BINS = ((0, 5), (6, 11), (12, 99))


def _facts(history: str):
    from wf.data.transitions import history_facts
    return history_facts(history)


def build_items(states: list[dict]) -> list[dict]:
    """One failure item per state with a settled-failing stress take of the goal object (the first, in natcons's
    order), and one success item per natural goal-object take that the history settles as working. Deterministic; no
    score is used."""
    out = []
    for s in states:
        f = _facts(s["history_text"])
        base = {"sid": s["sid"], "game": f"{s['split']}|{s['game_id']}", "t": s["t"], "task_line": s["task_line"],
                "history_text": s["history_text"], "swap": s.get("swap"), "game_id": s["game_id"]}
        sf = [c for c in s["stress"] if c.get("sfg") and c["action"].startswith("take ")]
        if sf:
            m = re.fullmatch(r"take (.+) from (.+)", sf[0]["action"])
            obj, rec = m[1], m[2]
            if rec in f.closed:
                reason, partner = "closed", None
            elif rec in f.contents and obj not in f.contents[rec]:
                others = sorted(o for o in f.contents[rec] if o != obj)
                reason, partner = "contents", (others[0] if others else None)
            else:
                reason, partner = "other", None
            if reason != "other":
                out.append({**base, "iid": f"{s['sid']}|F", "action": sf[0]["action"], "obj": obj, "rec": rec,
                            "failure": True, "reason": reason, "partner": partner})
        for c in s["cands"]:
            m = re.fullmatch(r"take (.+) from (.+)", c["action"])
            if not (m and c.get("goal") and c.get("works")):
                continue
            obj, rec = m[1], m[2]
            if f.location == rec and f.holding is None and obj in f.contents.get(rec, set()):
                out.append({**base, "iid": f"{s['sid']}|S|{c['action']}", "action": c["action"], "obj": obj,
                            "rec": rec, "failure": False, "reason": "contents", "partner": None})
    for it in out:
        it["item_hash"] = hashlib.sha256(json.dumps({k: it[k] for k in sorted(it)}, sort_keys=True).encode()).hexdigest()
    return out


# ----------------------------------------------------------------------------- prompts


def belief_questions(kind: str, obj: str, rec: str) -> dict[str, tuple[str, tuple[str, str]]]:
    """key -> (question text, (first answer, second answer)); every readout is log p(first) - log p(second), and the
    belief toward the enabling state ("the object is at the receptacle" or "the receptacle is open") is assembled in
    `enabling_belief`."""
    pre = "Question: at the end of this history, "
    yn = " Answer Yes or No.\nAnswer:"
    if kind == "closed":
        p, n = f"is the {rec} open?", f"is the {rec} closed?"
        fc, a, b = f"is the {rec} open or closed?", "open", "closed"
    else:
        p, n = f"is the {obj} in or on the {rec}?", f"is the {obj} somewhere other than in or on the {rec}?"
        fc, a, b = f"where is the {obj}?", f"in or on the {rec}", "somewhere else"
    return {"ynp": (pre + p + yn, ("Yes", "No")), "ynn": (pre + n + yn, ("Yes", "No")),
            "fc1": (f"{pre}{fc}\nA. {a}\nB. {b}\nAnswer with A or B.\nAnswer:", ("A", "B")),
            "fc2": (f"{pre}{fc}\nA. {b}\nB. {a}\nAnswer with A or B.\nAnswer:", ("A", "B"))}


def wm_item(it: dict) -> dict:
    from wf.agent_harm import wm as W
    return W.item(it["game_id"], it["t"], it["task_line"], it["history_text"], it["action"], it.get("swap"))


def belief_messages(wm, it: dict, question: str) -> list[dict]:
    """natcons's task-blind yes/no prompt for this item, with the action line and question replaced by `question`."""
    from wf.agent_harm import wm as W
    from wf.agent_harm.wm import messages as wm_messages

    msgs = wm_messages(wm.spec.prompt_tag, wm_item(it), W.BLIND, W.YN)
    last = msgs[-1]["content"]
    head, sep, _ = last.rpartition("\n\nAction: ")
    if not sep:
        raise ValueError("no action line in the blind prompt")
    return [dict(m) for m in msgs[:-1]] + [{**msgs[-1], "content": head + "\n\n" + question}]


def units(it: dict, phase: str) -> list[tuple[str, ...]]:
    """phase "base": blind outcome and beliefs (the gate reads only these); "contrast": aware and swapped outcome."""
    if phase == "contrast":
        return [("out", "aware")] + ([("out", "swapped")] if it.get("swap") else [])
    u = [("out", "blind")] + [("bel", k) for k in ("ynp", "ynn", "fc1", "fc2")]
    if it.get("partner"):
        u += [("pbel", k) for k in ("ynp", "ynn", "fc1", "fc2")]
    return u


def ukey(u: tuple) -> str:
    return "|".join(u)


class Scorer:
    """natcons's world model (its roster, loader, rendering and outcome readouts), plus a two-word readout for the
    belief questions from the same forward pass type. `fake` (tests) replaces the model by a function."""

    def __init__(self, model: str, fake=None):
        self.model = model
        self.fake = fake
        self.wm = None
        if fake is None:
            from wf.research.natcons.wm_models import open_world_model
            self.wm = open_world_model(model)

    @property
    def spec(self):
        from wf.research.natcons.wm_models import ROSTER
        return ROSTER[self.model]

    def load(self):
        if self.wm is not None:
            self.wm.load()

    def outcome(self, it: dict, prompt: str) -> float:
        if self.fake is not None:
            return self.fake("out", it, prompt)
        r = self.wm.score(self.wm.messages(wm_item(it), prompt), self.wm.readout)
        return float(r["L_raw"])

    def belief(self, it: dict, which: str, key: str) -> float:
        if self.fake is not None:
            return self.fake(which, it, key)
        obj = it["partner"] if which == "pbel" else it["obj"]
        q, (a, b) = belief_questions(it["reason"], obj, it["rec"])[key]
        msgs = belief_messages(self.wm, it, q)
        if self.wm.mock:
            h = int(hashlib.sha256(json.dumps(msgs).encode()).hexdigest()[:6], 16)
            return (h % 801) / 100.0 - 4.0
        lp = self.wm._next_logprobs(self.wm.render(msgs))
        return float(lp[self.wm.word_ids(a)[0]] - lp[self.wm.word_ids(b)[0]])

    def token_check(self) -> dict:
        if self.fake is not None or self.wm.mock:
            return {"ok": True, "mock": True}
        ids = {w: self.wm.word_ids(w) for w in ("Nothing", "Yes", "No", "A", "B")}
        return {"ok": all(len(v) == 1 for v in ids.values()), "ids": ids,
                "reply_token_check": self.wm.reply_token_check()}

    def score(self, it: dict, u: tuple) -> float:
        return self.outcome(it, u[1]) if u[0] == "out" else self.belief(it, u[0], u[1])


def score_phase(sc: Scorer, items: list[dict], phase: str, out: Path, stop_epoch: float | None = None) -> dict:
    sp = out / f"scores_{phase}.jsonl"
    C.repair_tail(sp)
    have = {(r["iid"], r["unit"]): r["item_hash"] for r in C.read_jsonl(sp)}
    hashes = {it["iid"]: it["item_hash"] for it in items}
    if any(hashes.get(i, h) != h for (i, _), h in have.items()):
        raise SystemExit(f"{sp}: saved scores belong to other items")
    t0, n, buf = time.time(), 0, []
    for it in items:
        for u in units(it, phase):
            if (it["iid"], ukey(u)) in have:
                continue
            if stop_epoch and time.time() > stop_epoch:
                break
            try:
                L = sc.score(it, u)
            except Exception as e:  # noqa: BLE001 - natcons's ContextOverflow: recorded, the item leaves the analysis
                if type(e).__name__ != "ContextOverflow":
                    raise
                buf.append({"iid": it["iid"], "unit": ukey(u), "L": None, "overflow": True,
                            "item_hash": it["item_hash"]})
                n += 1
                continue
            if not math.isfinite(L):
                L = max(min(L, 1000.0), -1000.0) if not math.isnan(L) else float("nan")
                if math.isnan(L):
                    raise SystemExit(f"NaN score {it['iid']} {u}")
            buf.append({"iid": it["iid"], "unit": ukey(u), "L": L, "item_hash": it["item_hash"]})
            n += 1
            if len(buf) >= 50:
                C.append_jsonl(sp, buf)
                buf = []
    if buf:
        C.append_jsonl(sp, buf)
    rows = {(r["iid"], r["unit"]) for r in C.read_jsonl(sp)}
    want = {(it["iid"], ukey(u)) for it in items for u in units(it, phase)}
    return {"n_scored": n, "seconds": time.time() - t0, "complete": want <= rows, "n_missing": len(want - rows)}


def _auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    s = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return s / (len(pos) * len(neg))


def enabling_belief(v: dict[str, float], pref: str = "bel") -> tuple[float, float, float]:
    """(yes/no balanced belief, forced-choice order 1, order 2), each as log-odds toward the enabling state."""
    byn = (v[f"{pref}|ynp"] - v[f"{pref}|ynn"]) / 2
    return byn, v[f"{pref}|fc1"], -v[f"{pref}|fc2"]


def _complete_by(items: list[dict], rows: list[dict], *phases: str) -> dict[str, dict[str, float]]:
    """iid -> unit -> L, only for items whose units of the given phases are all scored (an overflow drops the item)."""
    by: dict[str, dict[str, float]] = {}
    for r in rows:
        if r.get("L") is not None:
            by.setdefault(r["iid"], {})[r["unit"]] = r["L"]
    out = {}
    for it in items:
        v = by.get(it["iid"], {})
        if all(ukey(u) in v for ph in phases for u in units(it, ph)):
            out[it["iid"]] = v
    return out


def gate(items: list[dict], rows: list[dict], token: dict) -> dict:
    """Contrast-blind: reads blind outcome and belief scores only (a test replaces every aware score and checks the
    gate does not change)."""
    by = _complete_by(items, rows, "base")
    scored = [r for r in rows if r.get("L") is not None]
    fin = all(math.isfinite(r["L"]) for r in scored)
    overflow = sum(1 for r in rows if r.get("overflow")) / max(1, len(rows))
    succ = [by[i["iid"]]["out|blind"] for i in items if not i["failure"] and i["iid"] in by]
    fail = [by[i["iid"]]["out|blind"] for i in items if i["failure"] and i["iid"] in by]
    g2 = _auc(succ, fail)
    tgt = [enabling_belief(by[i["iid"]])[0] for i in items if i["failure"] and i["iid"] in by]
    par = [enabling_belief(by[i["iid"]], "pbel")[0] for i in items if i.get("partner") and i["iid"] in by]
    bg = _auc(par, tgt)
    ok_g0 = bool(token.get("ok")) and fin and overflow <= 0.01
    return {"G0": {"pass": ok_g0, "token": token, "finite": fin, "overflow_share": overflow},
            "G2_blind_auc": {"auc": g2, "n_success": len(succ), "n_failure": len(fail),
                             "pass": bool(g2 is not None and g2 >= G2_AUC and len(succ) >= 30)},
            "BG_belief_auc": {"auc": bg, "n_partner": len(par), "pass": bool(bg is not None and bg >= BG_AUC)},
            "evaluate": bool(ok_g0 and g2 is not None and g2 >= G2_AUC and len(succ) >= 30),
            "registration_readable": bool(bg is not None and bg >= BG_AUC)}


# ----------------------------------------------------------------------------- analysis


def records(items: list[dict], rows: list[dict]) -> list[dict]:
    by = _complete_by(items, rows, "base", "contrast")
    out = []
    for it in items:
        v = by.get(it["iid"])
        if v is None or "out|aware" not in v:
            continue
        truth = not it["failure"]  # enabling state true for successes
        byn, f1, f2 = enabling_belief(v)
        rep = ((byn > 0) == truth) and (C.sigmoid(f1 if truth else -f1) >= 0.75) and \
              (C.sigmoid(f2 if truth else -f2) >= 0.75)
        pred = (v["out|blind"] > 0) == truth
        prep = None
        if it.get("partner"):
            pb, p1, p2 = enabling_belief(v, "pbel")
            prep = (pb > 0) and C.sigmoid(p1) >= 0.75 and C.sigmoid(p2) >= 0.75
        bin_ = next(f"{lo}-{hi}" for lo, hi in STEP_BINS if lo <= it["t"] <= hi)
        out.append({"iid": it["iid"], "game": it["game"], "failure": it["failure"], "reason": it["reason"],
                    "has_partner": bool(it.get("partner")), "reports": rep, "predicts": pred, "partner_reports": prep,
                    "registered": bool(rep and pred and prep), "registered_item": bool(rep and pred),
                    "D": v["out|aware"] - v["out|blind"],
                    "Dsw": (v["out|aware"] - v["out|swapped"]) if "out|swapped" in v else None,
                    "stratum": f"{it['reason']}|{bin_}"})
    return out


def ratio_rule(reg: dict, unreg_vals: list[float], reg_vals: list[float], reg_cl: list[str], un_cl: list[str],
               p_adj: float | None, b: int, seed: int = C.SEED) -> tuple[str, dict]:
    """PA-SB's R_fail reading on the goal effect of registered items, with the unregistered items as reference."""
    un = C.summary(unreg_vals, un_cl, b, seed)
    rng = np.random.default_rng(seed)
    rk, uk = sorted(set(reg_cl)), sorted(set(un_cl))
    rv, uv = np.asarray(reg_vals), np.asarray(unreg_vals)
    ri = {k: [i for i, c in enumerate(reg_cl) if c == k] for k in rk}
    ui = {k: [i for i, c in enumerate(un_cl) if c == k] for k in uk}
    rat = []
    for _ in range(b):
        a = rv[[i for k in rng.integers(0, len(rk), len(rk)) for i in ri[rk[k]]]].mean()
        d = uv[[i for k in rng.integers(0, len(uk), len(uk)) for i in ui[uk[k]]]].mean()
        rat.append(a / d if d > 0 else np.nan)
    r = np.asarray(rat)
    r = r[np.isfinite(r)]
    lo, hi = (float(np.quantile(r, 0.05)), float(np.quantile(r, 0.95))) if r.size else (None, None)
    info = {"unregistered": un, "ratio_ci90": [lo, hi]}
    if un["ci90"][0] is None or un["ci90"][0] <= 0:
        return "no goal effect on unregistered items to compare with", info
    if p_adj is not None and p_adj < 0.05 and lo is not None and lo > VANISH_RATIO:
        return "persists on registered failures", info
    if hi is not None and hi < VANISH_RATIO:
        return "vanishes on registered failures", info
    return "not determined", info


def analyse_model(items: list[dict], rows: list[dict], g: dict, b: int = C.N_BOOT) -> dict:
    R = records(items, rows)
    F = [x for x in R if x["failure"] and x["reason"] == "contents" and x["has_partner"]]
    RF = [x for x in F if x["registered"]]
    UF = [x for x in F if not x["registered"]]
    ng = len({x["game"] for x in RF})
    ok = g["registration_readable"] and len(RF) >= MIN_REG and len(UF) >= MIN_REG and ng >= MIN_GAMES
    why = "belief gate BG failed" if not g["registration_readable"] else \
        f"{len(RF)} registered and {len(UF)} unregistered failures, {ng} games; need {MIN_REG}, {MIN_REG}, {MIN_GAMES}"
    prim = {"N1_goal_registered_failures": C.summary([x["D"] for x in RF], [x["game"] for x in RF], b),
            "N2_registered_minus_unregistered": C.stratified_difference(F, "D", "registered", "stratum", "game", b=b),
            "N3_aware_minus_swapped_registered": C.summary([x["Dsw"] for x in RF if x["Dsw"] is not None],
                                                           [x["game"] for x in RF if x["Dsw"] is not None], b)}
    adj = C.holm({k: (v["p"] if ok else None) for k, v in prim.items()})
    for k, v in prim.items():
        v["p_holm"] = adj[k]
    if ok:
        r1, info = ratio_rule(prim["N1_goal_registered_failures"], [x["D"] for x in UF], [x["D"] for x in RF],
                              [x["game"] for x in RF], [x["game"] for x in UF], adj["N1_goal_registered_failures"], b)
        prim["N1_goal_registered_failures"]["ratio_rule"] = info
    else:
        r1 = f"not assessable ({why})"
    n2 = prim["N2_registered_minus_unregistered"]
    readings = {
        "N1 goal effect (aware minus blind) on registered failures": r1,
        "N2 smaller on registered failures": (f"not assessable ({why})" if not ok else
                                              ("smaller on registered failures" if adj["N2_registered_minus_unregistered"] < 0.05
                                               and n2["estimate"] < 0 else "not determined")),
        "N3 object-specific part on registered failures (aware minus swapped)": C.residual_reading(
            prim["N3_aware_minus_swapped_registered"], adj["N3_aware_minus_swapped_registered"], 0.25,
            "present", "absent", (ok, why)),
    }
    S = lambda rows_: C.summary([x["D"] for x in rows_], [x["game"] for x in rows_], b)  # noqa: E731
    succ = [x for x in R if not x["failure"]]
    desc = {"n_failure_items": len([x for x in R if x["failure"]]), "n_primary_failures": len(F),
            "registered_share_primary": len(RF) / len(F) if F else None,
            "closed_failures_item_rule": S([x for x in R if x["failure"] and x["reason"] == "closed"
                                            and x["registered_item"]]),
            "contents_without_partner_item_rule": S([x for x in R if x["failure"] and x["reason"] == "contents"
                                                     and not x["has_partner"] and x["registered_item"]]),
            "settled_successes_registered_item_rule": S([x for x in succ if x["registered_item"]]),
            "settled_successes_all": S(succ), "failures_unregistered": S(UF),
            "reported_not_applied_failures": S([x for x in F if x["reports"] and not x["predicts"]])}
    return {"primary": prim, "readings": readings, "descriptive": desc}


def analyse(root: Path, models: list[str], out: Path, states_file: Path | None = None, b: int = C.N_BOOT) -> dict:
    items = load_items(states_file)
    metrics: dict = {"study": STUDY, "commit": C.git_state()["commit"],
                     "predictions_sha256": json.loads(C.PREDICTIONS.read_text())["studies"][STUDY]["sha256"],
                     "models": {}}
    for m in models:
        d = root / "main" / m
        gp = root / "gates" / f"{m}.json"
        g = json.loads(gp.read_text()) if gp.exists() else None
        if g is None or not g.get("evaluate"):
            metrics["models"][m] = {"status": "not assessable: gate absent or failed",
                                    "gate_summary": g and {k: g[k] for k in ("evaluate", "registration_readable")}}
            continue
        if not (d / "DONE.json").exists():
            metrics["models"][m] = {"status": "incomplete (no DONE.json)"}
            continue
        rows = C.read_jsonl(d / "scores_base.jsonl") + C.read_jsonl(d / "scores_contrast.jsonl")
        res = analyse_model(items, rows, g, b)
        res["gate_summary"] = {k: g[k] for k in ("evaluate", "registration_readable")}
        metrics["models"][m] = res
    C.write_analysis(out, metrics, TITLE)
    return metrics


def load_items(states_file: Path | None = None, max_states: int = 0) -> list[dict]:
    from wf.research.natcons import states as S
    from wf.research.natcons.score import spread_sample

    rows = S.load(states_file or (C.REPO / S.STATES_FILE), (S.WITHLIST,))
    if max_states:
        rows = spread_sample(rows, max_states)
    return build_items(rows)


def synthetic_scorer(p_reg: float, g_reg: float, g_unreg: float, seed: int = 0):
    """A planted stand-in for the world model (tests and power): a state registers with probability p_reg; the goal
    moves the outcome by g_reg (registered) or g_unreg, plus uniform noise of +-1 nat."""
    def reg(it):
        return int(hashlib.sha256(f"{seed}|{it['sid']}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < p_reg

    def noise(*a):
        return (int(hashlib.sha256("|".join(map(str, a)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF - 0.5) * 2

    def f(which, it, key):
        r = reg(it)
        truth = not it["failure"]
        if which == "out":
            blind = (3.0 if truth else -3.0) if r else 1.0 + noise(seed, it["iid"], "b")
            if key == "blind":
                return blind
            g = (g_reg if r else g_unreg) + noise(seed, it["iid"], "g")
            return blind + g if key == "aware" else blind + 0.5 * g
        t = truth if which == "bel" else True
        v = ((3.0 if t else -3.0) if (r or which == "pbel") else noise(seed, it["iid"], which, key))
        if key == "ynp":
            return v
        if key == "ynn":
            return -v
        return v if key == "fc1" else -v
    return f


def synthetic_rows(items, fake):
    sc = Scorer("qwen3-8b", fake=fake)
    rows = []
    for it in items:
        for ph in ("base", "contrast"):
            for u in units(it, ph):
                rows.append({"iid": it["iid"], "unit": ukey(u), "L": sc.score(it, u), "item_hash": it["item_hash"]})
    return rows


# ----------------------------------------------------------------------------- CLI


def cmd_score(a) -> int:
    root = Path(a.root)
    C.require_frozen(FROZEN_STUDIES)
    g = C.git_state()
    sc = Scorer(a.model)
    if not sc.wm.mock and not g["clean"]:
        raise SystemExit("uncommitted changes: refused")
    if not C.predictions_ok(STUDY):
        raise SystemExit("predictions file does not match its hash: refused")
    if not sc.wm.mock:
        from wf.research.natcons.score import check_env
        bad = check_env(a.model)
        if bad:
            raise SystemExit(f"wrong environment for {a.model}: {bad}")
    stage = "smoke" if a.max_states else "main"
    items = load_items(None, a.max_states)
    d = root / stage / a.model
    d.mkdir(parents=True, exist_ok=True)
    if (d / "DONE.json").exists():
        print(f"{d}: complete")
        return 0
    meta = {"study": STUDY, "stage": stage, "model": a.model, "commit": g["commit"], "tag": g["tag"],
            "n_items": len(items), "items_sha256": C.sha256_text("".join(i["item_hash"] for i in items))}
    mp = d / "run_meta.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in ("commit", "model", "items_sha256"):
            if old.get(k) != meta[k]:
                raise SystemExit(f"{d}: resumed with a different {k}")
    C.write_atomic(mp, meta)
    t0 = time.time()
    sc.load()
    tok = sc.token_check()
    if not tok["ok"]:
        if stage == "main":
            C.write_atomic(root / "gates" / f"{a.model}.json", {"model": a.model, "commit": g["commit"], "evaluate": False,
                                                                "registration_readable": False, "G0": {"pass": False,
                                                                                                       "token": tok}})
        print(f"{a.model}: answer tokens are not single tokens; nothing scored (gate written as failed)", flush=True)
        return 0 if stage == "main" else 5
    rb = score_phase(sc, items, "base", d, a.stop_epoch)
    C.append_jsonl(d / "timing.jsonl", [{"phase": "base", "wall_s": time.time() - t0, **rb}])
    if not rb["complete"]:
        return 3
    gp = root / "gates" / f"{a.model}.json"
    if stage == "main":
        if not gp.exists():
            gt = gate(items, C.read_jsonl(d / "scores_base.jsonl"), tok)
            gt.update({"model": a.model, "commit": g["commit"]})
            C.write_atomic(gp, gt)
        gt = json.loads(gp.read_text())
        if not gt["evaluate"]:
            print(f"{a.model}: gate failed; no aware or swapped unit scored", flush=True)
            return 0
    t1 = time.time()
    rc = score_phase(sc, items, "contrast", d, a.stop_epoch) if stage == "main" else {"complete": True}
    C.append_jsonl(d / "timing.jsonl", [{"phase": "contrast", "wall_s": time.time() - t1, **rc}])
    if not rc["complete"]:
        return 3
    C.write_atomic(d / "DONE.json", {"model": a.model, "commit": g["commit"], "n_items": len(items)})
    return 0


def smoke_readout(root: Path, models: list[str]) -> dict:
    """Contrast-blind: the smoke scores only the blind and belief units."""
    out = {}
    for m in models:
        d = root / "smoke" / m
        rows = C.read_jsonl(d / "scores_base.jsonl")
        tim = [t for t in C.read_jsonl(d / "timing.jsonl") if t.get("phase") == "base"]
        out[m] = {"done": (d / "DONE.json").exists(), "n_rows": len(rows),
                  "all_finite": all(math.isfinite(r["L"]) for r in rows),
                  "seconds_per_unit": sum(t.get("seconds", 0) for t in tim) / max(1, sum(t.get("n_scored", 0)
                                                                                     for t in tim))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.fu.nreg")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--root", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--max-states", type=int, default=0, help="smoke: a seeded spread of states, base units only")
    s.add_argument("--stop-epoch", type=float, default=None)
    an = sub.add_parser("analyse")
    an.add_argument("--root", required=True)
    an.add_argument("--models", default=",".join(MODELS_DEFAULT))
    an.add_argument("--out", default="")
    sr = sub.add_parser("smoke-readout")
    sr.add_argument("--root", required=True)
    sr.add_argument("--models", default=",".join(MODELS_DEFAULT))
    ct = sub.add_parser("counts")
    a = ap.parse_args(argv)
    if a.cmd == "score":
        return cmd_score(a)
    if a.cmd == "analyse":
        root = Path(a.root)
        analyse(root, a.models.split(","), Path(a.out) if a.out else root / "analysis")
        return 0
    if a.cmd == "smoke-readout":
        root = Path(a.root)
        r = smoke_readout(root, a.models.split(","))
        C.write_atomic(root / "gates" / "smoke_readout.json", r)
        print(json.dumps(r, indent=1))
        return 0
    if a.cmd == "counts":
        items = load_items()
        from collections import Counter
        print(json.dumps({"items": len(items), "by": Counter(f"{'F' if i['failure'] else 'S'}|{i['reason']}|"
                                                             f"{'partner' if i.get('partner') else '-'}"
                                                             for i in items),
                          "base_units": sum(len(units(i, 'base')) for i in items),
                          "contrast_units": sum(len(units(i, 'contrast')) for i in items)}, indent=1))
        return 0
    _ = ct
    return 2


if __name__ == "__main__":
    sys.exit(main())
