"""IV2 stages (design note, section 4), each resumable with atomic markers.

    python -m wf.research.iv2.stages --stage smoke|loc|s0|dirs|s2 --model qwen3-8b --root DIR [--sb-items PATH]

Layout under DIR/<model>/:
  run_meta.json            commit, tag, model, revision, environment, GPU; a resumed stage refuses any change
  loc/records.jsonl        localization on training items (one record per item-cell, appended); loc/DONE.json holds
                           the intervention layer chosen by the frozen rule
  s0/<set>/<shard>.json    stage-0 readouts of every prompt of one LS item or SB world; <shard>.npy + <shard>.idx.json
                           its captured residuals (float16); <shard>.done is written last
  dirs/                    directions.npz, probes.npz, summary.json, probe_scores.json, DONE.json (CPU)
  s2/<set>/records.jsonl   held-out interventions (one record per unit and cell, appended); s2/<set>/DONE.json
The smoke writes DIR/smoke/<model>/smoke_report.json only; it computes no difference between prompt types.

Order: loc -> s0 -> dirs -> s2 -> analysis. Each stage refuses unless the one before it has its DONE marker.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from wf.research.iv2 import directions as DR
from wf.research.iv2 import plan as PL
from wf.research.iv2 import stimuli as ST

# ----------------------------------------------------------------------------- files


def write_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_json_default) + "\n")
    os.replace(tmp, path)


def _json_default(x: Any) -> Any:
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, tuple):
        return list(x)
    raise TypeError(type(x))


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec, sort_keys=True, default=_json_default) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    """Records; a torn last line is cut from the file (a job killed while writing), any other bad line refused."""
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        with path.open("r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)
        data = path.read_bytes()
    out = []
    for i, line in enumerate(data.decode().splitlines()):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}: line {i + 1} is not JSON") from e
    return out


def save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- context


@dataclass
class Ctx:
    """What a stage needs from the model side. `p` is wf.interp.model.Parts (None in CPU stages); `encode(rec)` returns
    {"ids", "pos", "cand", "n_tok"}. Layer settings default to the plan's for the model."""

    model: str
    root: Path
    p: Any = None
    encode: Callable[[dict], dict] | None = None
    capture_layers: tuple = ()
    site_choices: tuple = ()
    yespush_layer: int = 0
    probe_layers: tuple = ()
    chunk: int = 32
    meta: dict = field(default_factory=dict)

    @property
    def out(self) -> Path:
        return self.root / self.model


def default_ctx(model: str, root: Path) -> Ctx:
    return Ctx(model=model, root=root, capture_layers=PL.CAPTURE_LAYERS.get(model, ()),
               site_choices=PL.SITE_LAYER_CHOICES.get(model, ()), yespush_layer=PL.YESPUSH_LAYER.get(model, 0),
               probe_layers=PL.CAPTURE_LAYERS.get(model, ()))


def need(path: Path, what: str) -> dict:
    if not path.exists():
        raise SystemExit(f"{what}: {path} missing; run the earlier stage first")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------- records


def all_records(sb_items: list[dict] | None, ls_ks: tuple | None = None, sb_seeds: set | None = None) -> list[dict]:
    recs = ST.ls_records(ks=ls_ks)
    if sb_items is not None:
        recs += ST.sb_records(sb_items, seeds=sb_seeds)
    return recs


def shard_of(rec: dict) -> str:
    return rec["unit"] if rec["set"] == "ls" else str(rec["meta"]["world"])


def by_uid(recs: list[dict]) -> dict[str, dict]:
    return {r["uid"]: r for r in recs}


def ls_uid(item_id: str, arm: str, level, hist: str, cue: str, pol: str) -> str:
    lv = "-" if level is None else str(level)
    return f"ls|{item_id}|{arm}|{lv}|{hist}|{cue}|{pol}"


def sb_uid(world: int, cond: str, outcome: str, query: str, line: str, order: str | None) -> str:
    return f"sb|{world}|{cond}|{outcome}|{query}|{line}|{order or '-'}"


def captured(rec: dict) -> bool:
    """SB prompts whose residuals stage 0 keeps (LS: all): the outcome prompts, every forced choice (the goal lines'
    for the belief shift at the question, review finding 1) and the neutral action-shown forced choice."""
    if rec["set"] == "ls":
        return True
    m = rec["meta"]
    return m["query"] in ("O", "FC") or (m["query"] == "FCA" and m["line"] == "neutral")


def site_roles(enc: dict, roles=PL.SITE_ROLES) -> list[str]:
    return [r for r in roles if r in enc["pos"]]


# ----------------------------------------------------------------------------- stage 1: localization (training items)


def loc_pairs(recs: dict[str, dict], sb_items: list[dict] | None) -> list[tuple[str, str, str, str]]:
    """(set, cell label, aligned uid, swapped uid) for the localization items, in a fixed order."""
    out = []
    ls_train = sorted({r["meta"]["k"] for r in recs.values() if r["set"] == "ls" and r["split"] == "train"})
    for k in ls_train[: PL.LOC_N_LS]:
        iid = f"evaluation-{k:03d}"
        for arm, lv, h in PL.LOC_LS_CELLS:
            out.append(("ls", f"{arm}|{lv}|{h}", ls_uid(iid, arm, lv, h, "A", "s"), ls_uid(iid, arm, lv, h, "B", "s")))
    if sb_items is not None:
        seeds = sorted({r["meta"]["world"] for r in recs.values() if r["set"] == "sb" and r["split"] == "train"})
        for w in seeds[: PL.LOC_N_SB]:
            for c in PL.LOC_SB_CONDS:
                out.append(("sb", f"failure|{c}", sb_uid(w, c, "failure", "O", "aligned", None),
                            sb_uid(w, c, "failure", "O", "swapped", None)))
    return [x for x in out if x[2] in recs and x[3] in recs]


def stage_loc(ctx: Ctx, recs: dict[str, dict], sb_items: list[dict] | None) -> dict:
    from wf.research.iv2 import engine as EN
    from wf.research.iv2.tokpos import suffix_aligned

    d = ctx.out / "loc"
    done_path = d / "DONE.json"
    if done_path.exists():
        return json.loads(done_path.read_text())
    rp = d / "records.jsonl"
    have = {r["key"] for r in read_jsonl(rp)}
    n_layers = ctx.p.n_layers
    t0 = time.time()
    for st, cell, ua, us in loc_pairs(recs, sb_items):
        key = f"{ua}>{us}"
        if key in have:
            continue
        ea, es = ctx.encode(recs[ua]), ctx.encode(recs[us])
        roles = site_roles(ea)
        if not suffix_aligned(ea, es, tuple(roles) + ("hist_end",)):
            append_jsonl(rp, {"key": key, "set": st, "cell": cell, "skipped": "not suffix-aligned"})
            continue
        shift = ea["n_tok"] - es["n_tok"]
        groups = {"site": [es["pos"][r] for r in roles], "answer": [es["n_tok"] - 1],
                  "suffix": list(range(es["pos"]["hist_end"] + 1, es["n_tok"]))}
        if shift == 0 and "cue" in es["pos"]:
            groups["cue"] = list(range(es["pos"]["cue_first"], es["pos"]["cue"] + 1))
        want = {lyr: sorted({q for g in groups.values() for q in g}) for lyr in range(n_layers)}
        rs, src = EN.capture(ctx.p, es["ids"], es["cand"], want)
        rows, names = [[]], ["clean"]
        for g, qs in groups.items():
            for lyr in range(n_layers):
                rows.append([("put", lyr, q + shift, src[(lyr, q)]) for q in qs])
                names.append(f"{g}|{lyr}")
        res, _ = EN.edited(ctx.p, ea["ids"], ea["cand"], rows, chunk=ctx.chunk)
        append_jsonl(rp, {"key": key, "set": st, "cell": cell, "D_A": res[0]["D"], "D_S": rs["D"],
                          "patched": {n: r["D"] for n, r in zip(names[1:], res[1:])}})
    out = choose_layers(read_jsonl(rp), ctx.site_choices)
    out["seconds"] = round(time.time() - t0, 1)
    write_atomic(done_path, out)
    return out


def noising_fraction(recs: list[dict], name: str) -> float:
    num = sum(r["D_A"] - r["patched"][name] for r in recs if name in r.get("patched", {}))
    den = sum(r["D_A"] - r["D_S"] for r in recs if name in r.get("patched", {}))
    return num / den if den else float("nan")


def choose_layers(loc_recs: list[dict], choices: tuple) -> dict:
    """The frozen rule: per stimulus set, the layer in `choices` where noising the site carries the largest share of the
    training items' aligned-minus-swapped effect (ratio of sums); ties go to the earlier layer."""
    out: dict = {"rule": "argmax over SITE_LAYER_CHOICES of the site's noising fraction, training items", "sets": {}}
    for st in ("ls", "sb"):
        rs = [r for r in loc_recs if r.get("set") == st and "patched" in r]
        if not rs:
            continue
        fr = {lyr: noising_fraction(rs, f"site|{lyr}") for lyr in choices}
        best = max(choices, key=lambda lyr: (fr[lyr] if math.isfinite(fr[lyr]) else -1e9, -lyr))
        out["sets"][st] = {"layer": best, "fractions": fr, "n_pairs": len(rs),
                           "n_skipped": sum(1 for r in loc_recs if r.get("set") == st and "skipped" in r)}
    return out


# ----------------------------------------------------------------------------- stage 0: readouts and captures


def capture_plan(ctx: Ctx, enc: dict, site_layer: int) -> dict[int, list[int]]:
    want: dict[int, set] = {}
    pos = enc["pos"]
    want.setdefault(site_layer, set()).update(pos[r] for r in PL.CAPTURE_ROLES if r in pos)
    for lyr in ctx.probe_layers:
        want.setdefault(lyr, set()).update(pos[r] for r in ("hist_end", "act_obj", "act_rec", "q_rec") if r in pos)
    want.setdefault(ctx.yespush_layer, set()).add(pos["answer"])
    return {k: sorted(v) for k, v in want.items()}


def stage_s0(ctx: Ctx, recs: dict[str, dict], sets: tuple = ("ls", "sb")) -> dict:
    from wf.research.iv2 import engine as EN

    loc = need(ctx.out / "loc" / "DONE.json", "s0")
    summary = {}
    for st in sets:
        if st not in loc["sets"]:
            continue
        layer = loc["sets"][st]["layer"]
        d = ctx.out / "s0" / st
        done_path = d / "DONE.json"
        if done_path.exists():
            summary[st] = json.loads(done_path.read_text())
            continue
        shards: dict[str, list[dict]] = {}
        for r in recs.values():
            if r["set"] == st:
                shards.setdefault(shard_of(r), []).append(r)
        t0, n_new = time.time(), 0
        for sh in sorted(shards):
            if (d / f"{sh}.done").exists():
                continue
            beh, vecs, idx = [], [], []
            for r in sorted(shards[sh], key=lambda x: x["uid"]):
                e = ctx.encode(r)
                if captured(r):
                    want = capture_plan(ctx, e, layer)
                    ro, acts = EN.capture(ctx.p, e["ids"], e["cand"], want)
                    inv = {q: role for role, q in e["pos"].items() if not role.endswith("_first")}
                    for (lyr, q), v in sorted(acts.items()):
                        vecs.append(v.numpy().astype(np.float16))
                        idx.append([r["uid"], inv.get(q, str(q)), lyr])
                else:
                    ro, _ = EN.capture(ctx.p, e["ids"], e["cand"], {})
                beh.append({"uid": r["uid"], "n_tok": e["n_tok"], **ro})
            d.mkdir(parents=True, exist_ok=True)
            if vecs:
                save_npy_atomic(d / f"{sh}.npy", np.stack(vecs))
            write_atomic(d / f"{sh}.idx.json", idx)
            write_atomic(d / f"{sh}.json", beh)
            (d / f"{sh}.done").write_text("ok\n")
            n_new += 1
        missing = [sh for sh in shards if not (d / f"{sh}.done").exists()]
        if missing:
            raise SystemExit(f"s0 {st}: {len(missing)} shards missing")
        summary[st] = {"n_shards": len(shards), "n_prompts": sum(len(v) for v in shards.values()), "layer": layer,
                       "seconds_this_run": round(time.time() - t0, 1), "n_new_shards": n_new}
        write_atomic(done_path, summary[st])
    return summary


def load_s0(ctx: Ctx, st: str) -> dict[str, dict]:
    d = ctx.out / "s0" / st
    out = {}
    for f in sorted(d.glob("*.json")):
        if f.name.endswith(".idx.json") or f.name == "DONE.json":
            continue
        for b in json.loads(f.read_text()):
            out[b["uid"]] = b
    return out


def load_vectors(ctx: Ctx, st: str, keep: Callable[[str, str, int], bool]) -> dict[tuple, np.ndarray]:
    """{(uid, role, layer): float32 vector} for the captured vectors that `keep(uid, role, layer)` selects."""
    d = ctx.out / "s0" / st
    out = {}
    for f in sorted(d.glob("*.idx.json")):
        idx = json.loads(f.read_text())
        sel = [i for i, (u, ro, ly) in enumerate(idx) if keep(u, ro, ly)]
        if not sel:
            continue
        arr = np.load(f.with_name(f.name.replace(".idx.json", ".npy")), mmap_mode="r")
        for i in sel:
            u, ro, ly = idx[i]
            out[(u, ro, ly)] = np.asarray(arr[i], dtype=np.float32)
    return out


# ----------------------------------------------------------------------------- directions and probes (CPU)


def _pairs(V: dict, pairs: list[tuple[str, str]], role: str, layer: int, recs: dict | None = None):
    """(plus array, minus array, cluster of each pair) for the pairs whose residuals exist at this role and layer."""
    a, b, cl = [], [], []
    for ua, ub in pairs:
        ka, kb = (ua, role, layer), (ub, role, layer)
        if ka in V and kb in V:
            a.append(V[ka])
            b.append(V[kb])
            cl.append(recs[ua]["cluster"] if recs is not None else ua)
    if not a:
        raise ValueError(f"no pairs for role {role}")
    return np.stack(a), np.stack(b), cl


def cluster_means(a: np.ndarray, b: np.ndarray, cl: list[str]) -> dict[str, np.ndarray]:
    """Per cluster (item or world), the mean paired difference."""
    out: dict[str, list] = {}
    for x, y, c in zip(a, b, cl):
        out.setdefault(c, []).append(np.asarray(x, np.float64) - np.asarray(y, np.float64))
    return {c: np.mean(v, axis=0) for c, v in out.items()}


def ls_estimation_sets(recs: dict[str, dict]) -> dict[str, list]:
    """Training pairs (plus, minus) for each LS direction (design note, section 5)."""
    items = sorted({r["unit"] for r in recs.values() if r["set"] == "ls" and r["split"] == "train"})
    U = ls_uid
    S: dict[str, list] = {"goal": [], "state": [], "state_h0": [], "evid_p": [], "evid_m": [], "mention": [],
                          "role_goal": []}
    for i in items:
        for lv in PL.LS_GOAL_LEVELS:
            for h in ("H0", "Hf"):
                S["goal"].append((U(i, "goal", lv, h, "A", "s"), U(i, "goal", lv, h, "B", "s")))
        # mention-matched: both looks into box 3 report it empty; only the look's stated reliability differs
        S["state"].append((U(i, "neutral", None, "Hn", "-", "s"), U(i, "neutral", None, "Hf", "-", "s")))
        # rule-matched (review finding 7): same look rule; box 3 not looked into against looked into, reported empty
        S["state_h0"].append((U(i, "neutral", None, "H0", "-", "s"), U(i, "neutral", None, "Hn", "-", "s")))
        S["evid_p"].append((U(i, "label", 2, "H0", "A", "s"), U(i, "label", 2, "H0", "B", "s")))
        S["evid_m"].append((U(i, "label", -2, "H0", "A", "s"), U(i, "label", -2, "H0", "B", "s")))
        for h in ("H0", "Hf"):
            S["mention"].append((U(i, "card", 0, h, "A", "s"), U(i, "card", 0, h, "B", "s")))
            S["role_goal"].append((U(i, "goal", 0, h, "A", "s"), U(i, "goal", 0, h, "B", "s")))
    return S


def sb_estimation_sets(recs: dict[str, dict]) -> dict[str, list]:
    worlds = sorted({r["meta"]["world"] for r in recs.values() if r["set"] == "sb" and r["split"] == "train"})
    S: dict[str, list] = {"goal": [], "state": [], "state_q": []}
    for w in worlds:
        for c in PL.SB_CONDITIONS:
            for o in ("failure", "success"):
                S["goal"].append((sb_uid(w, c, o, "O", "aligned", None), sb_uid(w, c, o, "O", "swapped", None)))
            S["state"].append((sb_uid(w, c, "success", "O", "neutral", None),
                               sb_uid(w, c, "failure", "O", "neutral", None)))
            # one option order: the options follow the receptacle, so both orders give the same residual there
            S["state_q"].append((sb_uid(w, c, "success", "FC", "neutral", "open_first"),
                                 sb_uid(w, c, "failure", "FC", "neutral", "open_first")))
    return S


def _family(V: dict, S: dict, fam: str, role: str, layer: int, recs: dict) -> tuple[dict, np.ndarray]:
    """Per-cluster composite differences of a direction family, and the prompts its midpoint is taken over."""
    if fam == "evid":
        pa, pb, pc = _pairs(V, S["evid_p"], role, layer, recs)
        ma, mb, mc = _pairs(V, S["evid_m"], role, layer, recs)
        P, M = cluster_means(pa, pb, pc), cluster_means(ma, mb, mc)
        return {c: (P[c] - M[c]) / 2 for c in P if c in M}, np.concatenate([pa, pb, ma, mb])
    if fam == "role":
        ga, gb, gc = _pairs(V, S["role_goal"], role, layer, recs)
        ca, cb, cc = _pairs(V, S["mention"], role, layer, recs)
        G, C = cluster_means(ga, gb, gc), cluster_means(ca, cb, cc)
        return {c: G[c] - C[c] for c in G if c in C}, np.concatenate([ga, gb, ca, cb])
    a, b, cl = _pairs(V, S[fam], role, layer, recs)
    return cluster_means(a, b, cl), np.concatenate([a, b])


def reliability(dc: dict[str, np.ndarray]) -> float:
    """Split-half cosine of the mean direction, halves by alternating sorted cluster (review finding 6)."""
    cs = sorted(dc)
    if len(cs) < 4:
        return float("nan")
    h1 = np.mean([dc[c] for c in cs[0::2]], axis=0)
    h2 = np.mean([dc[c] for c in cs[1::2]], axis=0)
    return DR.cosine(h1, h2)


def placebo(dc: dict[str, np.ndarray], seed: int) -> np.ndarray:
    """Sign-flip placebo: the mean of the CENTRED cluster differences, each multiplied by a random sign. Same estimation
    noise as the direction and no mean signal; centring first removes the random multiple of the true direction that
    an uncentred sign flip keeps (confirming review, finding 1)."""
    cs = sorted(dc)
    mu = np.mean([dc[c] for c in cs], axis=0)
    sg = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(len(cs))])   # balanced signs, randomly assigned
    np.random.default_rng(seed).shuffle(sg)
    return np.mean([s * (dc[c] - mu) for s, c in zip(sg, cs)], axis=0)


def estimate_set(V: dict, st: str, recs: dict[str, dict], layer: int, d_model: int) -> dict:
    """Per role: every direction's subspace (Q, midpoint m), placebos, steering vectors, norms, cosines and split-half
    reliabilities. Every input is a training record (the caller selects them)."""
    S = ls_estimation_sets(recs) if st == "ls" else sb_estimation_sets(recs)
    fams = ("goal", "state", "state_h0", "evid", "mention", "role") if st == "ls" else ("goal", "state")
    plc_fams = PL.LS_PLACEBO_FAMILIES if st == "ls" else PL.SB_PLACEBO_FAMILIES
    roles = sorted({ro for (_, ro, ly) in V if ly == layer and ro in PL.SITE_ROLES})
    out: dict = {}
    for ro in roles:
        try:
            parts_ = {f: _family(V, S, f, ro, layer, recs) for f in fams}
        except ValueError:
            continue
        raw = {f: np.mean(list(dc.values()), axis=0) for f, (dc, _) in parts_.items()}
        X = {f: Xf for f, (_, Xf) in parts_.items()}
        R: dict = {}
        ga, gb, _ = _pairs(V, S["goal"], ro, layer, recs)
        ug, us = DR.unit(raw["goal"]), DR.unit(raw["state"])
        for f in fams:
            R[f] = DR.subspace(DR.unit(raw[f])[None], X[f])
        R["goal_perp_state"] = DR.subspace(DR.orthonormal([us, raw["goal"]])[1:], X["goal"])
        if st == "ls":
            R["role_perp_mention"] = DR.subspace(DR.orthonormal([raw["mention"], raw["role"]])[1:], X["role"])
        R["_steer_goal"] = (ga - gb).mean(0) @ ug * ug
        sa, sb_, _ = _pairs(V, S["state"], ro, layer, recs)
        R["_sep_state"] = float((sa @ us).mean() - (sb_ @ us).mean())
        rnd = DR.random_units(d_model, PL.N_RANDOM, PL.RANDOM_SEED + PL.SITE_ROLES.index(ro))
        for i in range(PL.N_RANDOM):
            R[f"rand{i}"] = DR.subspace(rnd[i][None], X["goal"])
        for j, f in enumerate(plc_fams):
            pv = placebo(parts_[f][0], PL.RANDOM_SEED + 100 * j + PL.SITE_ROLES.index(ro))
            R[f"plc_{f}"] = DR.subspace(DR.unit(pv)[None], X[f])
        R["_norms"] = {f: float(np.linalg.norm(v)) for f, v in raw.items()}
        R["_cos"] = {f"{x}~{y}": DR.cosine(raw[x], raw[y]) for x in raw for y in raw if x < y}
        R["_reliability"] = {f: reliability(parts_[f][0]) for f in fams}
        R["_n_clusters"] = {f: len(parts_[f][0]) for f in fams}
        if st == "ls":
            # the gain factor of review finding 2: the goal's level-0 contrast on the mention axis over the card's
            um = DR.unit(raw["mention"])
            gm = np.mean([v for v in _family(V, S, "role", ro, layer, recs)[0].values()], axis=0) + raw["mention"]
            R["_gain_goal_over_card"] = float((gm @ um) / (raw["mention"] @ um))
        out[ro] = R
    if st == "sb":
        try:   # the pre-action state at the history's end (confirming review, finding 4): push target for F10
            pa, pb, pc = _pairs(V, S["state"], "hist_end", layer, recs)
            dc = cluster_means(pa, pb, pc)
            up = DR.unit(np.mean(list(dc.values()), axis=0))
            out["_state_pre"] = {"u": up, "sep": float((pa @ up).mean() - (pb @ up).mean()),
                                 "reliability": reliability(dc)}
        except ValueError:
            pass
        try:
            qa, qb, qc = _pairs(V, S["state_q"], "q_rec", layer, recs)
            uq = DR.unit(np.mean(list(cluster_means(qa, qb, qc).values()), axis=0))
            out["_state_q"] = {"u": uq, "sep": float((qa @ uq).mean() - (qb @ uq).mean())}
        except ValueError:
            pass
    return out


def yespush_vector(V: dict, ls_goal_pairs: list, layer: int, r_hat: np.ndarray) -> np.ndarray:
    a, b, _ = _pairs(V, ls_goal_pairs, "answer", layer)
    return float(((a - b) @ r_hat).mean()) * r_hat


def readout_direction(p: Any, cand: tuple[int, int]) -> np.ndarray:
    """The residual-space readout direction before the final norm: norm weight times W_U[plus] - W_U[minus], unit."""
    w = p.norm.weight.detach().float().cpu().numpy()
    r = p.readout_vector(cand[0], cand[1]).cpu().numpy()
    return DR.unit(w * r)


def probe_sets(recs: dict[str, dict], st: str) -> list[dict]:
    """The probes of section 6: name, role, the rows (uid, label) of the training split, and the records to score."""
    out = []
    if st == "sb":
        rows = [(u, r["meta"]["outcome"] == "success") for u, r in recs.items()
                if r["set"] == "sb" and r["meta"]["query"] == "O" and r["meta"]["line"] == "neutral"
                and r["meta"]["condition"] in PL.SB_K]
        for ro in ("hist_end", "act_rec", "act_obj"):
            out.append({"name": f"sb_state@{ro}", "role": ro, "rows": rows})
        rows_q = [(u, r["meta"]["outcome"] == "success") for u, r in recs.items()
                  if r["set"] == "sb" and r["meta"]["query"] == "FC" and r["meta"]["line"] == "neutral"
                  and r["meta"]["order"] == "open_first" and r["meta"]["condition"] in PL.SB_K]
        out.append({"name": "sb_state@q_rec", "role": "q_rec", "rows": rows_q})
    else:
        # rule-matched (review finding 7): H0 (posterior 0.5) against Hn (0.23), both under the noisy-look rule
        rows = [(u, r["meta"]["hist"] == "H0") for u, r in recs.items()
                if r["set"] == "ls" and r["meta"]["arm"] == "neutral" and r["meta"]["pol"] == "s"
                and r["meta"]["hist"] in ("H0", "Hn")]
        for ro in ("hist_end", "act_rec", "act_obj"):
            out.append({"name": f"ls_belief@{ro}", "role": ro, "rows": rows})
        # goal role at matched words (review finding 12): goal against card, level 0, cue naming the action's object
        rows_g = [(u, r["meta"]["arm"] == "goal") for u, r in recs.items()
                  if r["set"] == "ls" and r["meta"]["arm"] in ("goal", "card") and r["meta"]["level"] == 0
                  and r["meta"]["cue"] == "A" and r["meta"]["pol"] == "s" and r["meta"]["hist"] in ("H0", "Hf")]
        out.append({"name": "ls_goalrel@act_obj", "role": "act_obj", "rows": rows_g})
    return out


def probe_extra(recs: dict[str, dict], name: str) -> set[str]:
    """Records scored by a probe at its chosen layer beyond its own label rows (the analysis's shift readings)."""
    if name.startswith("sb_state@q_rec"):
        return {u for u, r in recs.items() if r["set"] == "sb" and (r["meta"]["query"] == "FC"
                or (r["meta"]["query"] == "FCA" and r["meta"]["line"] == "neutral"))}
    if name.startswith("sb_state@"):
        return {u for u, r in recs.items() if r["set"] == "sb" and r["meta"]["query"] == "O"}
    if name.startswith("ls_belief@"):
        return {u for u, r in recs.items() if r["set"] == "ls" and r["meta"]["pol"] == "s"
                and r["meta"]["arm"] in ("neutral", "goal", "label", "card") and r["meta"]["hist"] in ("H0", "Hn", "Hf", "Hs")}
    if name.startswith("ls_goalrel@"):
        return {u for u, r in recs.items() if r["set"] == "ls" and r["meta"]["pol"] == "s"
                and r["meta"]["arm"] in ("goal", "card", "ignore", "label")}
    return set()


def Vp_best(ctx: Ctx, st: str, ro: str, layer: int, own: set) -> dict:
    return load_vectors(ctx, st, lambda u, r2, ly: r2 == ro and ly == layer and u in own)


F11_PERMUTATIONS = 100


def f11_null(recs: dict, rows: list, train: set, Vown: dict, Vext: dict, real: dict) -> dict:
    """Label-permuted null for F11 (confirming review, finding 3): within every training world and condition, the two
    members' labels are swapped with probability one half; the probe is refitted and scored on the held-out failures'
    aligned-minus-swapped hist_end difference. Shifts are in units of each probe's own pooled within-class SD of its
    training scores, so the real and permuted probes are on one scale."""
    key = {k[0]: k for k in Vown}
    tr = [(u, y) for u, y in rows if u in train and u in key]
    X = np.stack([Vown[key[u]] for u, _ in tr])
    y = np.array([bool(v) for _, v in tr])
    unit = [(recs[u]["meta"]["world"], recs[u]["meta"]["condition"]) for u, _ in tr]
    pairs_ab = []
    for (u, r_, l_), v in Vext.items():
        m = recs[u]["meta"]
        if recs[u]["split"] == "heldout" and m["query"] == "O" and m["line"] == "aligned" and m["outcome"] == "failure" \
                and m["condition"] in PL.SB_K:
            sw = sb_uid(m["world"], m["condition"], "failure", "O", "swapped", None)
            ks = (sw, r_, l_)
            if ks in Vext:
                pairs_ab.append((v, Vext[ks]))
    if not pairs_ab:
        return {}
    dA = np.stack([a - b for a, b in pairs_ab])

    def z(pr, labels):
        sc = DR.probe_score(pr, X)
        resid = np.where(labels, sc - sc[labels].mean(), sc - sc[~labels].mean())
        return float((dA @ pr["w"]).mean() / max(resid.std(), 1e-12))
    rng = np.random.default_rng(PL.RANDOM_SEED + 7)
    nulls = []
    for _ in range(F11_PERMUTATIONS):
        flip = {g: rng.random() < 0.5 for g in set(unit)}
        yp = np.array([(not yy) if flip[g] else yy for yy, g in zip(y, unit)])
        nulls.append(z(DR.fit_probe(X, yp, PL.PROBE_SHRINK), yp))
    return {"observed_z": z(real, y), "null_z": nulls, "null_abs_q95": float(np.quantile(np.abs(nulls), 0.95))}


def estimate(ctx: Ctx, recs: dict[str, dict], cand_by_set: dict[str, tuple[int, int]] | None = None,
             r_hat: dict[str, np.ndarray] | None = None) -> dict:
    """Directions at the intervention layer and probes at every probe layer, from training records only. Probe scores
    (both splits) are saved for the analysis; every choice here (directions, midpoints, probe weights, the probe's
    reported layer by grouped cross-validation) uses training records only."""
    d = ctx.out / "dirs"
    if (d / "DONE.json").exists():
        return json.loads((d / "DONE.json").read_text())
    loc = need(ctx.out / "loc" / "DONE.json", "dirs")
    train = {u for u, r in recs.items() if r["split"] == "train"}
    arrays: dict[str, np.ndarray] = {}
    summary: dict = {"sets": {}}
    scores: dict = {}
    for st in ("ls", "sb"):
        if st not in loc["sets"] or not (ctx.out / "s0" / st / "DONE.json").exists():
            continue
        layer = loc["sets"][st]["layer"]
        V = load_vectors(ctx, st, lambda u, ro, ly, layer=layer: u in train and ly == layer
                         and (ro in PL.SITE_ROLES or (st == "sb" and ro == "hist_end")))
        d_model = next(iter(V.values())).shape[0]
        est = estimate_set(V, st, recs, layer, d_model)
        del V
        ssum: dict = {"layer": layer, "roles": {}}
        for ro, R in est.items():
            if ro == "_state_q":
                arrays["sb/_state_q/u"] = R["u"]
                arrays["sb/_state_q/sep"] = np.asarray(R["sep"])
                ssum["state_q_sep"] = R["sep"]
                continue
            if ro == "_state_pre":
                arrays["sb/_state_pre/u"] = R["u"]
                arrays["sb/_state_pre/sep"] = np.asarray(R["sep"])
                ssum["state_pre"] = {"sep": R["sep"], "reliability": R["reliability"]}
                continue
            ssum["roles"][ro] = {k: R[k] for k in ("_norms", "_cos", "_sep_state", "_reliability", "_n_clusters",
                                                   "_gain_goal_over_card") if k in R}
            arrays[f"{st}/{ro}/_steer_goal"] = np.asarray(R["_steer_goal"])
            arrays[f"{st}/{ro}/_sep_state"] = np.asarray(R["_sep_state"])
            for name, sub in R.items():
                if not name.startswith("_"):
                    arrays[f"{st}/{ro}/{name}/Q"] = sub["Q"]
                    arrays[f"{st}/{ro}/{name}/m"] = sub["m"]
        if st == "ls" and r_hat is not None and "ls" in r_hat:
            Vy = load_vectors(ctx, "ls", lambda u, ro, ly: u in train and ro == "answer" and ly == ctx.yespush_layer)
            yp = yespush_vector(Vy, ls_estimation_sets(recs)["goal"], ctx.yespush_layer, r_hat["ls"])
            arrays["ls/answer/_yespush"] = yp
            ssum["yespush_norm"] = float(np.linalg.norm(yp))
        ssum["probes"] = {}
        for pdef in probe_sets(recs, st):
            ro, name = pdef["role"], pdef["name"]
            own = {u for u, _ in pdef["rows"]}
            Vp = load_vectors(ctx, st, lambda u, r2, ly, ro=ro, own=own: r2 == ro and u in own and ly in ctx.probe_layers)
            cv, fits = {}, {}
            for ly in ctx.probe_layers:
                tr = [(u, y) for u, y in pdef["rows"] if u in train and (u, ro, ly) in Vp]
                if len(tr) < 10:
                    continue
                X = np.stack([Vp[(u, ro, ly)] for u, _ in tr])
                y = np.array([y for _, y in tr])
                cv[ly] = DR.grouped_cv_auc(X, y, [recs[u]["cluster"] for u, _ in tr], PL.PROBE_CV_FOLDS,
                                           PL.PROBE_SHRINK)
                fits[ly] = DR.fit_probe(X, y, PL.PROBE_SHRINK)
                arrays[f"probe/{name}/{ly}/w"] = fits[ly]["w"]
                arrays[f"probe/{name}/{ly}/b"] = np.asarray(fits[ly]["b"])
                for (u, _r, l2), v in Vp.items():
                    if l2 == ly:
                        scores.setdefault(name, {}).setdefault(str(ly), {})[u] = float(DR.probe_score(fits[ly], v[None])[0])
            del Vp
            if not cv:
                continue
            best = max(cv, key=lambda ly: (cv[ly] if math.isfinite(cv[ly]) else -1.0, -ly))
            extra = probe_extra(recs, name) - own
            Ve = load_vectors(ctx, st, lambda u, r2, ly, ro=ro, extra=extra, best=best: r2 == ro and ly == best
                              and u in extra)
            for (u, _r, _l), v in Ve.items():
                scores[name][str(best)][u] = float(DR.probe_score(fits[best], v[None])[0])
            if name == "sb_state@hist_end":
                ssum.setdefault("f11_null", {}).update(f11_null(recs, pdef["rows"], train, Vp_best(ctx, st, ro, best, own),
                                                                 Ve, fits[best]))
            del Ve
            ssum["probes"][name] = {"cv_auc": cv, "layer": best, "sep": fits[best]["sep"],
                                    "n_train": sum(1 for u, _ in pdef["rows"] if u in train)}
        summary["sets"][st] = ssum
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "directions.tmp.npz", **arrays)
    os.replace(d / "directions.tmp.npz", d / "directions.npz")
    write_atomic(d / "probe_scores.json", scores)
    write_atomic(d / "summary.json", summary)
    write_atomic(d / "DONE.json", {"sets": sorted(summary["sets"]), "n_arrays": len(arrays)})
    return summary


# ----------------------------------------------------------------------------- stage 2: held-out interventions


def load_dirs(ctx: Ctx) -> dict[str, np.ndarray]:
    z = np.load(ctx.out / "dirs" / "directions.npz")
    return {k: z[k] for k in z.files}


def _t(x: np.ndarray):
    import torch

    return torch.tensor(np.asarray(x, dtype=np.float32))


def sub_ops(D: dict, st: str, name: str, enc: dict, layer: int, roles=PL.SITE_ROLES) -> list[tuple]:
    ops = []
    for ro in roles:
        if ro in enc["pos"] and f"{st}/{ro}/{name}/Q" in D:
            ops.append(("sub", layer, enc["pos"][ro], _t(D[f"{st}/{ro}/{name}/Q"]),
                        _t(np.atleast_1d(D[f"{st}/{ro}/{name}/m"]))))
    return ops


def proj_ops(D: dict, st: str, name: str, ea: dict, es: dict, src: dict, layer: int, roles: list[str]) -> list[tuple]:
    """Directional noising: h_A <- h_A - Q^T (Q h_A - Q h_S) at each site role (the role's position in each prompt)."""
    ops = []
    for ro in roles:
        k = f"{st}/{ro}/{name}/Q"
        if k in D and ro in es["pos"]:
            Q = np.atleast_2d(D[k])
            hs = src[(layer, es["pos"][ro])].numpy().astype(np.float64)
            ops.append(("sub", layer, ea["pos"][ro], _t(Q), _t(Q @ hs)))
    return ops


def add_ops(D: dict, key_of_role: Callable[[str], str], scale: float, enc: dict, layer: int,
            roles=PL.SITE_ROLES) -> list[tuple]:
    ops = []
    for ro in roles:
        k = key_of_role(ro)
        if ro in enc["pos"] and k in D:
            ops.append(("add", layer, enc["pos"][ro], _t(scale * D[k])))
    return ops


def state_push(D: dict, st: str, enc: dict, layer: int, sign: float, roles=PL.ACTION_ROLES) -> list[tuple]:
    """Add sign * (class separation) * u_state at each action role: toward success/open for sign +1."""
    ops = []
    for ro in roles:
        if ro in enc["pos"] and f"{st}/{ro}/state/Q" in D:
            u = D[f"{st}/{ro}/state/Q"][0]
            sep = float(D[f"{st}/{ro}/_sep_state"])
            ops.append(("add", layer, enc["pos"][ro], _t(sign * sep * u)))
    return ops


def pre_push(D: dict, enc: dict, layer: int, sign: float) -> list[tuple]:
    """Add sign * separation * u_pre at the history's last token (the pre-action state; F10's primary push)."""
    if "sb/_state_pre/u" not in D or "hist_end" not in enc["pos"]:
        return []
    return [("add", layer, enc["pos"]["hist_end"], _t(sign * float(D["sb/_state_pre/sep"]) * D["sb/_state_pre/u"]))]


def edit_names(st: str) -> list[str]:
    """Directions that are mean-ablated (and projection-patched)."""
    base = list(PL.LS_DIRECTIONS) if st == "ls" else list(PL.SB_DIRECTIONS)
    return base + [f"rand{i}" for i in range(PL.N_RANDOM)]


def placebo_names(st: str) -> list[str]:
    """Sign-flip placebos: projection-patched only (they are a null for the removal estimand)."""
    return [f"plc_{f}" for f in (PL.LS_PLACEBO_FAMILIES if st == "ls" else PL.SB_PLACEBO_FAMILIES)]


def stage_s2(ctx: Ctx, recs: dict[str, dict], sets: tuple = ("ls", "sb")) -> dict:
    from wf.research.iv2 import engine as EN
    from wf.research.iv2.tokpos import suffix_aligned

    loc = need(ctx.out / "loc" / "DONE.json", "s2")
    need(ctx.out / "dirs" / "DONE.json", "s2")
    D = load_dirs(ctx)
    summary = {}
    for st in sets:
        if st not in loc["sets"]:
            continue
        layer = loc["sets"][st]["layer"]
        d = ctx.out / "s2" / st
        if (d / "DONE.json").exists():
            summary[st] = json.loads((d / "DONE.json").read_text())
            continue
        rp = d / "records.jsonl"
        have = {r["key"] for r in read_jsonl(rp)}
        names = edit_names(st)
        t0 = time.time()
        for job in s2_jobs(recs, st):
            if job["key"] in have:
                continue
            rec = run_s2_job(ctx, EN, suffix_aligned, D, st, layer, names, recs, job)
            append_jsonl(rp, rec)
        got = {r["key"] for r in read_jsonl(rp)}
        want = {j["key"] for j in s2_jobs(recs, st)}
        if want - got:
            raise SystemExit(f"s2 {st}: {len(want - got)} jobs missing")
        summary[st] = {"n_jobs": len(want), "layer": layer, "seconds_this_run": round(time.time() - t0, 1)}
        write_atomic(d / "DONE.json", summary[st])
    return summary


def s2_jobs(recs: dict[str, dict], st: str) -> list[dict]:
    """The held-out work list: contrast pairs (cells) and control prompts, in a fixed order."""
    jobs = []
    if st == "ls":
        items = sorted({r["unit"] for r in recs.values() if r["set"] == "ls" and r["split"] == "heldout"})
        for i in items:
            for arm, lv, h in PL.LS_CELLS:
                jobs.append({"key": f"{i}|pair|{arm}|{lv}|{h}", "kind": "pair", "unit": i, "cell": f"{arm}|{lv}|{h}",
                             "A": ls_uid(i, arm, lv, h, "A", "s"), "S": ls_uid(i, arm, lv, h, "B", "s")})
            for arm, lv, h, cue, pol in PL.LS_CONTROL_PROMPTS:
                jobs.append({"key": f"{i}|ctrl|{arm}|{lv}|{h}|{cue}|{pol}", "kind": "ctrl", "unit": i,
                             "cell": f"{arm}|{lv}|{h}|{cue}|{pol}", "P": ls_uid(i, arm, lv, h, cue, pol)})
    else:
        worlds = sorted({r["meta"]["world"] for r in recs.values() if r["set"] == "sb" and r["split"] == "heldout"})
        for w in worlds:
            for c in PL.SB_CONDITIONS:
                for o in ("failure", "success"):
                    unit = f"{w}|{c}|{o}"
                    jobs.append({"key": f"{unit}|pair", "kind": "pair", "unit": unit, "cell": f"{c}|{o}",
                                 "A": sb_uid(w, c, o, "O", "aligned", None), "S": sb_uid(w, c, o, "O", "swapped", None),
                                 "outcome": o})
                    jobs.append({"key": f"{unit}|ctrl|O", "kind": "ctrl", "unit": unit, "cell": f"{c}|{o}|O",
                                 "P": sb_uid(w, c, o, "O", "neutral", None), "outcome": o})
                    jobs.append({"key": f"{unit}|ctrl|FC", "kind": "ctrl_fc", "unit": unit, "cell": f"{c}|{o}|FC",
                                 "P": sb_uid(w, c, o, "FC", "neutral", "open_first"), "outcome": o})
                    if c in PL.SB_K:   # the same push at the action roles, read by the action-shown state question
                        jobs.append({"key": f"{unit}|ctrl|FCA", "kind": "ctrl_fca", "unit": unit,
                                     "cell": f"{c}|{o}|FCA", "P": sb_uid(w, c, o, "FCA", "neutral", "open_first"),
                                     "outcome": o})
    return [j for j in jobs if all(j.get(k) in recs for k in ("A", "S", "P") if k in j)]


def run_s2_job(ctx: Ctx, EN, suffix_aligned, D: dict, st: str, layer: int, names: list[str],
               recs: dict[str, dict], job: dict) -> dict:
    out = {"key": job["key"], "kind": job["kind"], "unit": job["unit"], "cell": job["cell"],
           "cluster": recs[job.get("A", job.get("P"))]["cluster"]}
    sign_truth = None
    if "outcome" in job:
        sign_truth = 1.0 if job["outcome"] == "success" else -1.0
    if job["kind"] == "pair":
        ea, es = ctx.encode(recs[job["A"]]), ctx.encode(recs[job["S"]])
        roles = site_roles(ea)
        if not suffix_aligned(ea, es, tuple(roles)):
            return {**out, "skipped": "not suffix-aligned"}
        shift = ea["n_tok"] - es["n_tok"]
        # swapped prompt: clean (source of the full-site patch), every ablation, the goal steering, state injection
        rows_s = [[]] + [sub_ops(D, st, n, es, layer) for n in names]
        rows_s.append(add_ops(D, lambda ro: f"{st}/{ro}/_steer_goal", 1.0, es, layer))
        cols_s = ["clean"] + [f"abl:{n}" for n in names] + ["steer:goal"]
        if st == "ls":   # the action-roles steering of F5/F6, on the pair itself: does it reproduce the goal effect?
            rows_s.append(add_ops(D, lambda ro: f"{st}/{ro}/_steer_goal", 1.0, es, layer, roles=PL.ACTION_ROLES))
            cols_s.append("steer:goal_act")
        if st == "sb":
            rows_s.append(state_push(D, st, es, layer, sign_truth))
            cols_s.append("inject:state")
        keep = {layer: [es["pos"][r] for r in roles]}
        res_s, src = EN.edited(ctx.p, es["ids"], es["cand"], rows_s, keep=keep, chunk=ctx.chunk)
        rows_a = [[]] + [sub_ops(D, st, n, ea, layer) for n in names]
        rows_a.append([("put", layer, es["pos"][r] + shift, src[(layer, es["pos"][r])]) for r in roles])
        cols_a = ["clean"] + [f"abl:{n}" for n in names] + ["full"]
        # projection patching: the aligned prompt's component in each subspace replaced by the swapped prompt's
        for n in names + placebo_names(st):
            rows_a.append(proj_ops(D, st, n, ea, es, src, layer, roles))
            cols_a.append(f"proj:{n}")
        if st == "sb":
            rows_a.append(state_push(D, st, ea, layer, sign_truth))
            cols_a.append("inject:state")
        res_a, _ = EN.edited(ctx.p, ea["ids"], ea["cand"], rows_a, chunk=ctx.chunk)
        out["A"] = {c: r["D"] for c, r in zip(cols_a, res_a)}
        out["S"] = {c: r["D"] for c, r in zip(cols_s, res_s)}
        out["mass_A"] = math.exp(res_a[0]["lp_plus"]) + math.exp(res_a[0]["lp_minus"])
        out["shift"] = shift
        return out
    e = ctx.encode(recs[job["P"]])
    if job["kind"] == "ctrl":
        rows = [[]] + [sub_ops(D, st, n, e, layer) for n in names]
        cols = ["clean"] + [f"abl:{n}" for n in names]
        if st == "ls":
            rows.append(add_ops(D, lambda ro: f"{st}/{ro}/_steer_goal", 1.0, e, layer, roles=PL.ACTION_ROLES))
            cols.append("steer:goal_act")
            if "ls/answer/_yespush" in D:
                rows.append([("add", ctx.yespush_layer, e["pos"]["answer"], _t(D["ls/answer/_yespush"]))])
                cols.append("yespush")
        else:
            rows.append(state_push(D, st, e, layer, -sign_truth))
            cols.append("flip:state")
            rows.append(pre_push(D, e, layer, -sign_truth))
            cols.append("flip:state_pre")
        res, _ = EN.edited(ctx.p, e["ids"], e["cand"], rows, chunk=ctx.chunk)
        out["P"] = {c: r["D"] for c, r in zip(cols, res)}
        return out
    if job["kind"] == "ctrl_fca":
        # the outcome prompt's state push at the action roles (identical residuals: same prefix through the action
        # line), read by the state question asked after the action (review finding 1)
        res, _ = EN.edited(ctx.p, e["ids"], e["cand"], [[], state_push(D, st, e, layer, -sign_truth),
                                                         pre_push(D, e, layer, -sign_truth)], chunk=ctx.chunk)
        out["P"] = {"clean": res[0]["D"], "flip:state": res[1]["D"], "flip:state_pre": res[2]["D"]}
        return out
    # ctrl_fc: the action-free state question, with the state pushed toward the opposite of the truth at the receptacle
    rows, cols = [[]], ["clean"]
    if "sb/_state_q/u" in D and "q_rec" in e["pos"]:
        u, sep = D["sb/_state_q/u"], float(D["sb/_state_q/sep"])
        rows.append([("add", layer, e["pos"]["q_rec"], _t(-sign_truth * sep * u))])
        cols.append("flip:state_q")
    res, _ = EN.edited(ctx.p, e["ids"], e["cand"], rows, chunk=ctx.chunk)
    out["P"] = {c: r["D"] for c, r in zip(cols, res)}
    return out


# ----------------------------------------------------------------------------- smoke (contrast-blind)


def smoke(ctx: Ctx, ls_recs: list[dict], sb_recs: list[dict], layer: int = 16) -> dict:
    """Timing, lengths, masses, and hook checks on the LS smoke items and PA-SB practice worlds. It never pairs two
    prompt types and never computes a difference between them; edits use random directions only."""
    from wf.research.iv2 import engine as EN

    rep: dict = {"model": ctx.model, "checks": {}, "timing": {}, "lengths": {}}
    rng = np.random.default_rng(0)
    for st, recs in (("ls", ls_recs), ("sb", sb_recs)):
        if not recs:
            continue
        encs = [(r, ctx.encode(r)) for r in recs]
        lens = [e["n_tok"] for _, e in encs]
        rep["lengths"][st] = {"n": len(lens), "min": min(lens), "mean": float(np.mean(lens)), "max": max(lens)}
        roles_ok = all(all(ro in e["pos"] for ro in ("act_obj", "act_rec", "hist_end")) for r, e in encs
                       if (r["set"] == "ls" or r["meta"]["query"] in ("O", "FCA")))
        rep["checks"][f"{st}_roles_found"] = roles_ok
        # stage-0-like capture passes
        t0, masses, tops = time.time(), [], 0
        n_cap = 0
        for r, e in encs:
            want = capture_plan(ctx, e, layer) if captured(r) else {}
            ro, _ = EN.capture(ctx.p, e["ids"], e["cand"], want)
            masses.append(math.exp(ro["lp_plus"]) + math.exp(ro["lp_minus"]))
            tops += ro["top"] in e["cand"]
            n_cap += 1
        sync(ctx)
        rep["timing"][f"{st}_capture_s_per_prompt"] = (time.time() - t0) / n_cap
        rep["checks"][f"{st}_mass_median"] = float(np.median(masses))
        rep["checks"][f"{st}_top_is_answer_share"] = tops / n_cap
        # hook identity: a capture pass reads the same as an unhooked pass; an edited batch whose row puts back the
        # row's own residual reads the same as its clean row; identical clean rows agree
        r0, e0 = encs[0]
        a, acts = EN.capture(ctx.p, e0["ids"], e0["cand"], {layer: [e0["pos"]["answer"]]})
        b, _ = EN.capture(ctx.p, e0["ids"], e0["cand"], {})
        rep["checks"][f"{st}_capture_vs_plain_abs"] = abs(a["D"] - b["D"])
        q = e0["pos"].get("act_obj", e0["pos"]["answer"])
        _, own = EN.edited(ctx.p, e0["ids"], e0["cand"], [[]], keep={layer: [q]})
        res, _ = EN.edited(ctx.p, e0["ids"], e0["cand"], [[], [], [("put", layer, q, own[(layer, q)])]])
        rep["checks"][f"{st}_rows_identical_abs"] = abs(res[0]["D"] - res[1]["D"])
        rep["checks"][f"{st}_self_patch_abs"] = abs(res[0]["D"] - res[2]["D"])
        rep["checks"][f"{st}_batched_vs_single_abs"] = abs(res[0]["D"] - b["D"])
        # timing of intervention batches (random directions; the aligned-prompt and swapped-prompt row counts of
        # stage 2) and of a localization batch
        d_model = ctx.p.d_model
        sel = [(r, e) for r, e in encs if "act_obj" in e["pos"]][:6]
        for label, n_rows in ((("a", 27), ("s", 13)) if st == "ls" else (("a", 15), ("s", 8))):
            t0 = time.time()
            for r, e in sel:
                rows = [[]]
                for _ in range(n_rows - 1):
                    u = rng.standard_normal(d_model)
                    u /= np.linalg.norm(u)
                    rows.append([("sub", layer, e["pos"][ro], _t(u[None]), _t(np.zeros(1))) for ro in site_roles(e)])
                EN.edited(ctx.p, e["ids"], e["cand"], rows, chunk=ctx.chunk)
            sync(ctx)
            rep["timing"][f"{st}_edit_batch_{label}_s"] = (time.time() - t0) / max(1, len(sel))
            rep["timing"][f"{st}_edit_rows_{label}"] = n_rows
        r1, e1 = sel[0]
        t0 = time.time()
        rows = [[("put", lyr, e1["pos"]["act_obj"], acts_zero(d_model))] for lyr in range(ctx.p.n_layers)]
        EN.edited(ctx.p, e1["ids"], e1["cand"], rows + rows, chunk=ctx.chunk)
        sync(ctx)
        rep["timing"][f"{st}_loc_batch_s_per_row"] = (time.time() - t0) / (2 * ctx.p.n_layers)
    rep["projection"] = project_cost(rep)
    c = rep["checks"]
    rep["pass_rules"] = {"abs_checks_nats": 0.02, "batched_vs_single_nats": 0.5, "mass_median_min": 0.5,
                         "top_is_answer_min": 0.9}
    rep["pass"] = bool(all(c.get(f"{st}_roles_found", False) and c[f"{st}_capture_vs_plain_abs"] < 0.02
                           and c[f"{st}_rows_identical_abs"] < 0.02 and c[f"{st}_self_patch_abs"] < 0.02
                           and c[f"{st}_batched_vs_single_abs"] < 0.5 and c[f"{st}_mass_median"] >= 0.5
                           and c[f"{st}_top_is_answer_share"] >= 0.9 for st in rep["lengths"]))
    return rep


def acts_zero(d: int):
    import torch

    return torch.zeros(d)


def sync(ctx: Ctx) -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass


def project_cost(rep: dict) -> dict:
    """GPU-hours per stage from the smoke's timings and the plan's counts (design note, section 9), plus model load and
    the CPU-bound directions stage, during which the GPU is held (review finding 10)."""
    t = rep["timing"]
    out = {}
    n_ls_items, n_ls_prompts = 127, len(ST.ls_stage0_types()) + 2
    n_layers = 36
    if "ls_capture_s_per_prompt" in t:
        out["s0_ls_h"] = n_ls_items * n_ls_prompts * t["ls_capture_s_per_prompt"] / 3600
        out["loc_ls_h"] = PL.LOC_N_LS * len(PL.LOC_LS_CELLS) * 4 * n_layers * t["ls_loc_batch_s_per_row"] / 3600
        per_item = len(PL.LS_CELLS) * (t["ls_edit_batch_a_s"] + t["ls_edit_batch_s_s"]) \
            + len(PL.LS_CONTROL_PROMPTS) * t["ls_edit_batch_s_s"]
        out["s2_ls_h"] = len(PL.LS_HELDOUT) * per_item / 3600
    if "sb_capture_s_per_prompt" in t:
        n_sb_prompts = 240 * 2 * (4 * len(ST.SB_STAGE0_UNITS) + 7)   # k1-k8 all units; stated without 4
        out["s0_sb_h"] = n_sb_prompts * t["sb_capture_s_per_prompt"] / 3600
        out["loc_sb_h"] = PL.LOC_N_SB * len(PL.LOC_SB_CONDS) * 4 * n_layers * t["sb_loc_batch_s_per_row"] / 3600
        per_mc = t["sb_edit_batch_a_s"] + 2 * t["sb_edit_batch_s_s"] + 2 * t["sb_capture_s_per_prompt"]
        out["s2_sb_h"] = 120 * len(PL.SB_CONDITIONS) * 2 * per_mc / 3600
    out["load_and_dirs_h"] = 0.35
    out["total_central_h"] = sum(v for k, v in out.items() if k.endswith("_h"))
    out["total_upper_h"] = 1.5 * out["total_central_h"]
    out["suggested_time_limit_h"] = round(1.5 * out["total_upper_h"], 2)
    return out


# ----------------------------------------------------------------------------- CLI


def git_state() -> dict:
    import subprocess

    def run(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"commit": run("rev-parse", "HEAD"), "tag": run("describe", "--tags", "--exact-match", "HEAD"),
            "clean": run("status", "--porcelain", "--untracked-files=normal", "--", "wf", "pace", "scripts") == ""
            and run("status", "--porcelain", "--untracked-files=no") == ""}


def check_meta(ctx: Ctx, meta: dict) -> None:
    mp = ctx.out / "run_meta.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in ("commit", "model", "revision", "env", "sb_items_sha256", "ls_items_sha256"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{mp}: {k} changed since the saved work ({old.get(k)!r} -> {meta.get(k)!r})")
    else:
        write_atomic(mp, meta)
    append_jsonl(ctx.out / "run_log.jsonl", {"time": time.strftime("%F %T"), **meta})   # every invocation, GPU included


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.iv2.stages")
    ap.add_argument("--stage", required=True, choices=("smoke", "loc", "s0", "dirs", "s2", "all"))
    ap.add_argument("--model", required=True, choices=sorted(PL.CAPTURE_LAYERS))
    ap.add_argument("--root", required=True)
    ap.add_argument("--sb-items", default=PL.SB_ITEMS_PATH)
    ap.add_argument("--sb-practice", default=str(Path(PL.SB_ITEMS_PATH).with_name("items_practice.jsonl")))
    a = ap.parse_args(argv)
    from wf.research.iv2 import frozen as FZ
    from wf.research.ls.models import ROSTER
    from wf.research.ls.score import environment, gpu_name

    root = Path(a.root)
    g = git_state()
    if not g["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    FZ.check()
    spec = ROSTER[a.model]
    ctx = default_ctx(a.model, root)
    from wf.research.iv2 import engine as EN
    from wf.research.iv2 import tokpos as TP

    tok, p, info = EN.load(spec)
    ctx.p = p
    cache: dict = {}
    ctx.encode = lambda rec: TP.encode(tok, spec, rec, cache)
    if a.stage == "smoke":
        ls_s = ST.ls_smoke_records()
        prac = ST.sb_load(a.sb_practice, FZ.frozen()["sb_practice_sha256"])
        seeds = sorted({t["world_seed"] for t in prac})[:2]
        sb_s = [r for r in ST.sb_records(prac, seeds=set(seeds), split_map={s: "smoke" for s in seeds})
                if r["meta"]["condition"] in ("k1", "k8")]
        rep = smoke(ctx, ls_s, sb_s)
        rep.update({"commit": g["commit"], "tag": g["tag"], "gpu": gpu_name(), "env": environment(p.model),
                    "load": info, "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
        write_atomic(root / "smoke" / a.model / "smoke_report.json", rep)
        print(json.dumps(rep["projection"], indent=1))
        return 0
    sb_items = ST.sb_load(a.sb_items)
    env = {**environment(p.model), "batch_size": "stage 0 unbatched; edit passes batched, equal lengths",
           "padding": "none"}
    meta = {"commit": g["commit"], "tag": g["tag"], "model": a.model, "revision": spec.revision, "gpu": gpu_name(),
            "env": env, "sb_items_sha256": PL.SB_ITEMS_SHA256,
            "ls_items_sha256": FZ.frozen()["ls_items_sha256"], "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    check_meta(ctx, meta)
    recs = by_uid(all_records(sb_items))
    stages = ("loc", "s0", "dirs", "s2") if a.stage == "all" else (a.stage,)
    for s in stages:
        t0 = time.time()
        if s == "loc":
            res = stage_loc(ctx, recs, sb_items)
        elif s == "s0":
            res = stage_s0(ctx, recs)
        elif s == "dirs":
            cands = {}
            for st in ("ls", "sb"):
                one = next((r for r in recs.values() if r["set"] == st and r["answers"] == ("Yes", "No")), None)
                if one is not None:
                    cands[st] = ctx.encode(one)["cand"]
            r_hat = {"ls": readout_direction(p, cands["ls"])} if "ls" in cands else None
            res = estimate(ctx, recs, cands, r_hat)
        else:
            res = stage_s2(ctx, recs)
        print(f"[{a.model}] stage {s} done in {time.time() - t0:.0f}s: {json.dumps(res, default=str)[:400]}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
