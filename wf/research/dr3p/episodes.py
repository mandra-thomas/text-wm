"""Stratified episode sets (notes/research/DR3p_design.md, section 5). CPU, no model.

W8c's episodes (wf.research.w8.planner.make_spec) are drawn in order from one seed. In the paired configuration of the
world LR1, the exact value-of-information planner (the oracle) opens with a take in only about one episode in eighteen
(natural share 0.055 on 100,000 independent candidates), so a planner that delays a take can show it only there.
DR3p therefore draws candidates in W8c's order and keeps two strata of equal size:
  T  the oracle's first planner action is a take (in practice: the goal object was seen in a box);
  L  the oracle's first planner action is a look or a check.
The stratum depends only on the episode's specification and the exact world (never on a model). Each stratum keeps the
first N candidates of its kind, so the selection is fixed by the seed. The natural share of T is recorded (the number
of T candidates among all candidates examined), so that natural-distribution quantities can be re-weighted.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from wf.research.w8 import planner as PL
from wf.research.w8c import core as C
from wf.research.dr3p import config as K


def params(gen: str) -> PL.Params:
    return C.params(C.VOI_CONFIG, gen)


def oracle_first_kind(spec, p: PL.Params) -> str:
    """'take', 'look' or 'check': the exact (aligned-line, interventional) value-of-information planner's first
    planner action on this episode."""
    st = PL.EpisodeState.start(spec, p)
    a = C.voi_decide(C.Cached(C.Exact(p.gen)), [st])[0]
    return a[0]


def build(gen: str, seed: int, n_per: int = K.N_PER_STRATUM, max_cand: int = K.MAX_CANDIDATES,
          chunk: int = 200) -> dict:
    """{'gen', 'seed', 'n_per', 'eids': {'T': [...], 'L': [...]}, 'scanned', 'n_T_scanned', 'spec_hashes'}.
    Candidates are examined in eid order, in chunks (batched oracle), until both strata are full; candidates beyond the
    point where a stratum is full are not added to it."""
    p = params(gen)
    pred = C.Cached(C.Exact(gen))
    eids = {"T": [], "L": []}
    kinds: list = []
    scanned = 0
    while len(eids["T"]) < n_per or len(eids["L"]) < n_per:
        if scanned >= max_cand:
            raise RuntimeError(f"{gen} seed {seed}: strata not filled after {max_cand} candidates: "
                               f"T {len(eids['T'])}, L {len(eids['L'])}")
        specs = [PL.make_spec(p, seed, e) for e in range(scanned, scanned + chunk)]
        acts = C.voi_decide(pred, [PL.EpisodeState.start(s, p) for s in specs])
        for s, a in zip(specs, acts):
            k = "T" if a[0] == "take" else "L"
            kinds.append(k)
            if len(eids[k]) < n_per:
                eids[k].append(s.eid)
        scanned += chunk
        if len(pred.cache) > 400_000:           # the exact cache is per chunk-sized history sets: keep memory bounded
            pred = C.Cached(C.Exact(gen))
    # the natural share is counted over the candidates up to the one that filled the slower stratum
    last = max(eids["T"][-1], eids["L"][-1])
    n_T = sum(1 for k in kinds[:last + 1] if k == "T")
    hashes = {e: PL.spec_hash(PL.make_spec(p, seed, e), p) for e in eids["T"] + eids["L"]}
    return {"gen": gen, "seed": seed, "n_per": n_per, "eids": eids, "scanned": last + 1, "n_T_scanned": n_T,
            "spec_hashes": {str(e): h for e, h in hashes.items()}}


def specs_of(rec: dict) -> list:
    """The episodes of a stratified set, T first then L, with stratum labels: [(stratum, spec)]."""
    p = params(rec["gen"])
    out = []
    for s in K.STRATA:
        for e in rec["eids"][s]:
            spec = PL.make_spec(p, rec["seed"], e)
            if PL.spec_hash(spec, p) != rec["spec_hashes"][str(e)]:
                raise RuntimeError(f"episode {e} of seed {rec['seed']} does not reproduce its recorded hash")
            out.append((s, spec))
    return out


def set_hash(rec: dict) -> str:
    return hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()


def episode_seed(train_seed: int) -> int:
    return K.EPISODE_SEED_BASE + train_seed


def write(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, sort_keys=True))
    tmp.replace(path)


def read(path: Path) -> dict:
    return json.loads(Path(path).read_text())
