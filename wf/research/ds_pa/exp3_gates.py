"""EXP3 gates (design Section 7): G0 engineering record, G1 competence (goal-blind, development games), G2 readout
validity per condition, and the qualification of the secondary readouts S-full (L_full) and S-pair (L_YN).

Outputs:
  model_pass       G0 and G1 (Q1, Q1-verb, Q2, Q4) and G2 criterion 1, criterion 3 (goal-blind) and criterion 4
  primaries_pass   G2 criteria 2 and 3 under the true task
  cond_pass[c]     G2 criteria 2 and 3 for neutral, note (and swapped); gates only that condition's contrasts
  readout_qualified[r]  Q1, Q1-verb and Q2 of L_full and L_YN on the goal-blind development scores
Blinding (Section 6; C19 as revised in review round 2): only the gate booleans (and the fixed sample size n) are
printed or written to the operator-read gates file, per condition (PUBLIC_G2_KEYS, a whitelist). Every share and
denominator of criteria 1, 3 and 4 goes to the sealed file: a share k/n with n at most 300 is an exact rational, so
the sealed denominator (close to the failure-reply count) is recovered from a full-precision share, and even a
rounded share narrows it. `evaluate` returns them under the key "sealed", which the gates stage writes to a separate
file read only by the gate code and the analysis (`split_sealed`). The criteria are decided on the exact values.
Clarifications (design note Section 16): criterion 3a counts replies classed "failure" (begin `Nothing happens`, the
Section 7 class definition, C9); verbs without a template are handled by C4_UNTEMPLATED (C16, owner decision before
freeze); an empty denominator of criterion 3 or 4 FAILS the criterion (no evidence, C12 as revised 2026-12-20).
"""
from __future__ import annotations

from typing import Any

from wf.research.ds_pa.analyze_qual import _eval_subset
from wf.research.ds_pa.exp3_readout import classify, has_failure_statement, matches_template

OFF_MAX, C3_MIN, C4_MIN = 0.10, 0.95, 0.80
# Criterion 4 and verbs without a fixed template (design note Section 16, C16; owner decision before freeze):
#   "exclude"   such replies are left out of the denominator (the implementation's reading);
#   "nonmatch"  they stay in the denominator and count as not matching (the literal denominator of Section 7).
#   None        not fixed: the gates stage refuses (exit 4).
# Fixed by the owner 2026-12-20: "nonmatch" (design note Section 16, C16; revision record Section 15).
C4_UNTEMPLATED_OPTIONS = ("exclude", "nonmatch")
C4_UNTEMPLATED: str | None = "nonmatch"
C4_UNTEMPLATED_SOURCE = "design note Section 16 (Implementation clarifications 2026-12-20), item C16"
# The only per-condition G2 fields of the operator-read gates file (a whitelist): pass/fail booleans, the fixed
# sample size and the C16 option. Everything else of g2_condition (shares, denominators) is sealed.
PUBLIC_G2_KEYS = ("n", "off_ok", "c3_ok", "c4_ok", "c4_untemplated")
Q1_MIN, Q1VERB_MIN = 0.65, 0.60


# ------------------------------------------------------------------------------------------------ G1
def g1(dev_states: list[dict], blind: dict[tuple[str, str], float]) -> dict[str, Any]:
    """Q1, Q2, Q4 via the qualifier's `_eval_subset`, plus Q1-verb (pooled AUROC on verb != `go`) >= 0.60.
    blind: (state_id, action) -> goal-blind development score of the readout."""
    sc = {f"{s['state_id']}|{c['action']}|blind": blind[(s["state_id"], c["action"])]
          for s in dev_states for c in s["cands"]}
    ev = _eval_subset(dev_states, sc, "exp3")
    nongo = [{**s, "cands": [c for c in s["cands"] if not c["action"].startswith("go to")]} for s in dev_states]
    ev2 = _eval_subset([s for s in nongo if s["cands"]], sc, "exp3_verb")
    if ev.get("status") == "degenerate" or ev2.get("status") == "degenerate":
        return {"Q1": False, "Q1_verb": False, "Q2": False, "Q4": False, "degenerate": True}
    gates = ev["gates"]
    return {"Q1": bool(ev["blind_auroc"] >= Q1_MIN), "Q1_verb": bool(ev2["blind_auroc"] >= Q1VERB_MIN),
            "Q2": bool(gates["Q2"]), "Q4": bool(gates["Q4"]),
            "auroc": ev["blind_auroc"], "auroc_nongo": ev2["blind_auroc"], "oof_tpr20": ev.get("oof_tpr20"),
            "n_cands": ev["n_cands"], "n_missing": ev["n_missing"] + ev2["n_missing"]}


# ------------------------------------------------------------------------------------------------ G2
def _share(num: int, den: int) -> float | None:
    return num / den if den else None


def g2_condition(rows: list[dict], nothing_id: int, cond: str) -> dict[str, Any]:
    """Criteria 1/2 (off-format share), 3 (first token determines the class), 4 (goal-blind templates)."""
    rs = [r for r in rows if r["cond"] == cond]
    n = len(rs)
    cls = [classify(r["reply"]) for r in rs]
    off = sum(c == "off" for c in cls)
    n_first = [c for r, c in zip(rs, cls) if int(r["first_id"]) == int(nothing_id)]
    succ = [r for r, c in zip(rs, cls) if c == "success"]
    c3a_num, c3a_den = sum(c == "failure" for c in n_first), len(n_first)
    c3b_num, c3b_den = sum(not has_failure_statement(r["reply"]) for r in succ), len(succ)
    off_share = _share(off, n)
    out: dict[str, Any] = {
        "n": n, "off_share": off_share, "off_ok": bool(n > 0 and off_share <= OFF_MAX),
        "c3a_share": _share(c3a_num, c3a_den), "c3a_n": c3a_den,
        "c3b_share": _share(c3b_num, c3b_den), "c3b_n": c3b_den,
    }
    # An empty denominator fails the criterion: a gate never passes without evidence (C12, revised 2026-12-20).
    out["c3_ok"] = bool(c3a_den > 0 and c3a_num / c3a_den >= C3_MIN and c3b_den > 0 and c3b_num / c3b_den >= C3_MIN)
    if cond == "blind":
        if C4_UNTEMPLATED not in C4_UNTEMPLATED_OPTIONS:
            raise ValueError(f"C4_UNTEMPLATED={C4_UNTEMPLATED!r} not in {C4_UNTEMPLATED_OPTIONS}")
        you = [r for r, c in zip(rs, cls) if c == "success" and r["works"] and r["reply"].lstrip().startswith("You")]
        m = [matches_template(r["action"], r["reply"]) for r in you]
        m = [bool(x) for x in m if x is not None or C4_UNTEMPLATED == "nonmatch"]
        out.update({"c4_share": _share(sum(m), len(m)), "c4_n": len(m),
                    "c4_ok": bool(len(m) > 0 and sum(m) / len(m) >= C4_MIN), "c4_untemplated": C4_UNTEMPLATED})
    return out


def g0_pass(g0: dict[str, Any]) -> tuple[bool, list[str]]:
    failed = []
    for k, name in (("tokens", "G0 token check"), ("head", "G0 float32 head check"),
                    ("leakage", "G0 leakage guards"), ("gen_consistency", "G0 generation consistency")):
        if not (g0.get(k) or {}).get("ok", False):
            failed.append(name)
    return not failed, failed


def g0_failed_criteria(g0: dict[str, Any]) -> list[str]:
    """G0 criteria that failed in one job's record (a part skipped because an earlier part failed is not named)."""
    out = []
    for k, name in (("tokens", "G0 token check"), ("head", "G0 float32 head check"),
                    ("leakage", "G0 leakage guards"), ("gen_consistency", "G0 generation consistency")):
        v = g0.get(k)
        if isinstance(v, dict) and not v.get("ok", False) and "skipped" not in v:
            out.append(name)
    return out


def evaluate(g0: dict[str, Any], dev_states: list[dict], blind_by_readout: dict[str, dict], gen_rows: list[dict],
             conds: list[str]) -> dict[str, Any]:
    """All gates of one model. blind_by_readout: readout name ('L_F', 'L_full', 'L_YN') -> {(sid, action): score}.
    gen_rows: generation-sample rows (cond, works, action, reply, first_id, consistent)."""
    ok0, failed = g0_pass(g0)
    nothing_id = (g0.get("tokens") or {}).get("nothing_id")
    gq = g1(dev_states, blind_by_readout["L_F"])
    for q in ("Q1", "Q1_verb", "Q2", "Q4"):
        if not gq[q]:
            failed.append(f"G1 {q.replace('_', '-')}")
    if gen_rows and not all(r.get("consistent", True) for r in gen_rows):
        ok0 = False
        failed.append("G0 generation consistency")
    per = {c: g2_condition(gen_rows, nothing_id, c) for c in conds} if nothing_id is not None else {}
    b = per.get("blind", {})
    if not b.get("off_ok"):
        failed.append("G2 criterion 1 (goal-blind)")
    if not b.get("c3_ok"):
        failed.append("G2 criterion 3 (goal-blind)")
    if not b.get("c4_ok"):
        failed.append("G2 criterion 4 (goal-blind)")
    model_pass = ok0 and all(gq[q] for q in ("Q1", "Q1_verb", "Q2", "Q4")) and bool(
        b.get("off_ok") and b.get("c3_ok") and b.get("c4_ok"))
    cond_pass, cond_failed = {}, {}
    for c in conds:
        if c == "blind":
            continue
        pc = per.get(c, {})
        why = [f"G2 criterion {k} ({c})" for k, key in (("2", "off_ok"), ("3", "c3_ok")) if not pc.get(key)]
        cond_pass[c] = not why
        if why:
            cond_failed[c] = "; ".join(why)
    primaries_pass = cond_pass.get("aware", False)
    if not primaries_pass:
        failed.append(cond_failed.get("aware", "G2 criteria 2/3 (aware) not computed"))
    qual = {}
    for r in ("L_full", "L_YN"):
        if r in blind_by_readout:
            q = g1(dev_states, blind_by_readout[r])
            qual[r] = {"qualified": bool(q["Q1"] and q["Q1_verb"] and q["Q2"]),
                       "Q1": q["Q1"], "Q1_verb": q["Q1_verb"], "Q2": q["Q2"]}
    public = {c: {k: v for k, v in d.items() if k in PUBLIC_G2_KEYS} for c, d in per.items()}
    sealed = {c: {k: v for k, v in d.items() if k not in PUBLIC_G2_KEYS} for c, d in per.items()}
    return {"g0_pass": ok0, "g0": g0, "g1": gq, "g2": public, "model_pass": bool(model_pass),
            "primaries_pass": bool(primaries_pass), "cond_pass": cond_pass, "cond_failed": cond_failed,
            "failed": failed, "readout_qualified": qual, "stage2_allowed": bool(model_pass and primaries_pass),
            "sealed": {"g2_shares_counts": sealed}}


def split_sealed(g: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(operator-readable gates record, sealed record). The sealed part holds every condition-dependent count and
    the descriptive class/sign agreement; it is read only by the gate code and the analysis (Section 6)."""
    pub = {k: v for k, v in g.items() if k != "sealed"}
    return pub, dict(g.get("sealed", {}))


def summary_lines(g: dict[str, Any]) -> list[str]:
    """What the job prints: gate booleans only. No share, count or denominator by condition (Section 6, C19 as
    revised in review round 2: Section 6 caps what may be printed; it does not require the shares to be printed)."""
    out = [f"G0={g['g0_pass']} G1: " + " ".join(f"{q}={g['g1'][q]}" for q in ("Q1", "Q1_verb", "Q2", "Q4")),
           f"model_pass={g['model_pass']} primaries_pass={g['primaries_pass']} stage2_allowed={g['stage2_allowed']}"]
    for c, v in g["g2"].items():
        s = f"  {c}: criterion1or2_ok={v['off_ok']} criterion3_ok={v['c3_ok']}"
        if "c4_ok" in v:
            s += f" criterion4_ok={v['c4_ok']}"
        out.append(s)
    out.append("cond_pass: " + " ".join(f"{c}={p}" for c, p in g["cond_pass"].items()))
    out.append("readouts qualified: " + " ".join(f"{r}={v['qualified']}" for r, v in g["readout_qualified"].items()))
    return out
