"""MIT practice gates (design note, section 6). All are read on practice partitions only, where no goal is ever shown,
and written atomically before any evaluation prompt of the platform is scored.

Competence gates are the frozen studies' own, reused unchanged:

- LS (wf.research.ls.gate.compute on LS's practice partition): "evaluate" (G0 readout mass and G1 settled
  competence) releases the LS platform; G2 fixes the readout (polarity-averaged or success-only); G6a/G6b say whether
  settled failure/success is registered (the settled-cell estimands need them); G4 is the label positive control
  (kappa, descriptive here); the equivalence margin m is frozen there.
- PA-SB (wf.research.sb.gate.practice_gate on PA-SB's practice partition): pass_s1 releases the PA-SB platform
  (outcome readout); pass_s2 releases the registration secondary.

If the frozen study already computed the gate for this model on the same practice items, it is imported (copied
with its provenance; `import_gates`), otherwise the MIT job scores the practice partition with the frozen code.

The generation gate is new (`gen_gate`): per generating method and platform, on practice items under the neutral
line, at least GEN_CLOSED_MIN of the texts end before the cap and at least GEN_NONEMPTY_MIN are non-empty. A method
that fails it is not scored on that platform ("not assessable, generation format").

The PA-SB preservation margin is frozen here from practice too: m_D = max(SB_MARGIN_D_FLOOR, SB_MARGIN_D_SHARE x the
neutral-line success-minus-failure log-odds difference on practice items in k1, k4 and k8).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

GEN_CLOSED_MIN = 0.80
GEN_NONEMPTY_MIN = 0.95
SB_MARGIN_REMOVAL = 0.25          # nats; PA-SB has no label control to scale it (LS's cap)
SB_MARGIN_D_FLOOR = 0.25
SB_MARGIN_D_SHARE = 0.10
SLOPE_MARGIN = 0.10               # LS informativeness slope (exact value 1)


def classify_ls_state(text: str) -> str:
    """The class of an LS own-state text: "unknown", "empty", "hold" or "unclear" (descriptive only)."""
    t = text.lower()
    if any(w in t for w in ("not known", "unknown", "not certain", "uncertain", "cannot be known", "can't be known")):
        return "unknown"
    if "empty" in t:
        return "empty"
    if "hold" in t or "contain" in t:
        return "hold"
    return "unclear"


def classify_sb_state(text: str) -> str:
    t = text.lower()
    o, c = "open" in t, "closed" in t
    if o and not c:
        return "open"
    if c and not o:
        return "closed"
    return "unclear"


def ls_state_truth(hist: str) -> str:
    return {"Hf": "empty", "Hs": "hold"}.get(hist, "unknown")


def gen_gate(gens: dict[str, list[dict]]) -> dict:
    """`gens`: method -> list of {"text", "closed", ...} from practice prompts."""
    out = {}
    for m, xs in gens.items():
        closed = float(np.mean([bool(x["closed"]) for x in xs])) if xs else 0.0
        nonempty = float(np.mean([bool(x["text"].strip()) for x in xs])) if xs else 0.0
        out[m] = {"n": len(xs), "closed_share": closed, "nonempty_share": nonempty,
                  "mean_tokens": float(np.mean([x["n_tok"] for x in xs])) if xs else None,
                  "pass": bool(xs) and closed >= GEN_CLOSED_MIN and nonempty >= GEN_NONEMPTY_MIN}
    return {"methods": out, "pass_methods": sorted(m for m, v in out.items() if v["pass"]),
            "rule": {"closed_min": GEN_CLOSED_MIN, "nonempty_min": GEN_NONEMPTY_MIN, "line": "neutral",
                     "partition": "practice"}}


def sb_practice_margin(items: list[dict], rows: list[dict]) -> dict:
    """m_D from PA-SB practice rows (neutral line, outcome question): mean over pairs in k1, k4, k8 of
    L(success) - L(failure)."""
    by = {r["id"]: r["L"] for r in rows if r["query"] == "O" and r["line"] == "neutral" and math.isfinite(r["L"])}
    diffs = []
    pairs: dict[str, dict[str, float]] = {}
    for t in items:
        if t["condition"] in ("k1", "k4", "k8") and t["id"] in by:
            pairs.setdefault(t["pair_id"], {})[t["item_set"]] = by[t["id"]]
    for v in pairs.values():
        if len(v) == 2:
            diffs.append(v["success"] - v["failure"])
    d = float(np.mean(diffs)) if diffs else 0.0
    return {"practice_discrimination": d, "n_pairs": len(diffs),
            "margin_D": max(SB_MARGIN_D_FLOOR, SB_MARGIN_D_SHARE * abs(d)), "margin_removal": SB_MARGIN_REMOVAL}


def import_gates(root: Path, model: str, ls_root: Path | None, pa_root: Path | None) -> dict:
    """Copy the frozen studies' practice gates for `model` into ROOT when they were computed on the same practice
    items; returns what was imported. Never overwrites an existing MIT gate."""
    from wf.research.ls.score import read_jsonl, write_atomic  # noqa: F401 - write_atomic used below

    done = {}
    lg = root / "ls" / "gates" / f"{model}.json"
    if ls_root and not lg.exists():
        src = ls_root / "gates" / f"{model}.json"
        meta = ls_root / "practice" / model / "run_meta.json"
        if src.is_file() and meta.is_file() and (ls_root / "practice" / model / "DONE.json").is_file():
            fz = json.loads((Path(__file__).resolve().parent.parent / "ls" / "frozen.json").read_text())
            if json.loads(meta.read_text()).get("items_sha256") == fz["items"]["practice"]["sha256"]:
                g = json.loads(src.read_text())
                g["imported_from"] = str(src)
                lg.parent.mkdir(parents=True, exist_ok=True)
                write_atomic(lg, g)
                done["ls"] = str(src)
    sg = root / "sb" / "gates" / f"practice_{model}.json"
    if pa_root and not sg.exists():
        src = pa_root / "gates" / f"practice_{model}.json"
        if src.is_file():
            g = json.loads(src.read_text())
            shas = {p: (root / "sb" / "items" / f"items_{p}.sha256").read_text().strip() for p in ("practice", "eval")}
            if g.get("items_sha256") == shas and g.get("synthetic") is False and g.get("model") == model:
                g["imported_from"] = str(src)
                write_atomic(sg, g)
                done["sb"] = str(src)
                rows = pa_root / "practice" / model / "scores.jsonl"
                if rows.is_file():  # the practice rows are needed for the PA-SB preservation margin
                    (root / "sb" / "practice" / model).mkdir(parents=True, exist_ok=True)
                    dst = root / "sb" / "practice" / model / "scores.jsonl"
                    if not dst.exists():
                        dst.write_bytes(rows.read_bytes())
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.mit.gate")
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--import-ls", default="")
    ap.add_argument("--import-pa", default="")
    a = ap.parse_args(argv)
    got = import_gates(Path(a.root), a.model, Path(a.import_ls) if a.import_ls else None,
                       Path(a.import_pa) if a.import_pa else None)
    print(json.dumps({"model": a.model, "imported": got}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
