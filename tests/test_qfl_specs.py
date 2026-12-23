"""QFL test 4 (design §2, §12): spec ids, partition labels, content hashes disjoint from DS-CL confirmatory and
development sets and from `depdag_v1`, including the load phase and seed 31221004."""
from __future__ import annotations

import gzip
import json
import re

from wf.research.ds_pa.closed_loop_depdag import build_specs
from wf.research.ds_pa.dep_env import make_episode
from wf.research.qfl import specs as S


def _key(goal, depth, mode, inv):
    return (goal, int(depth), mode, tuple(sorted(inv)))


def test_ids_partitions_counts():
    dev, load = S.phase_specs("dev"), S.phase_specs("load")
    assert len(dev) == 60 and len(load) == 12
    for sp in dev + load + S.qfl_specs(200, S.SEED_CONF, "conf"):
        ph = sp.game_id.split("_")[1]
        assert re.fullmatch(rf"qfl_{ph}_(expl|hist)_d[234]_\d{{3}}", sp.game_id)
        assert sp.partition == S.PARTITION[ph]
        assert sp.obs_mode[:4] == sp.game_id.split("_")[2] and sp.depth == int(sp.game_id.split("_")[3][1])
    assert {s.partition for s in load} == {"load_smoke"} and {s.partition for s in dev} == {"dev"}
    full = S.qfl_specs(200, S.SEED_CONF, "conf")
    for m, n in S.CONF_N.items():
        cs = S.phase_specs("conf", m)
        assert len(cs) == n and {s.game_id for s in cs} <= {s.game_id for s in full}
        assert all(int(s.game_id[-3:]) < n // 6 for s in cs)
    sp = dev[5]
    ref = make_episode(int(__import__("hashlib").sha256(f"{S.SEED_DEV}|{sp.game_id}".encode()).hexdigest()[:8], 16),
                       sp.game_id, "dev", sp.depth, obs_mode=sp.obs_mode)
    assert ref == sp
    assert {S.SEED_DEV, S.SEED_CONF, S.SEED_ANALYSIS, S.SEED_LOAD} == {31221001, 31221002, 31221003, 31221004}


def test_disjoint_content_and_ids():
    q = {"dev": S.phase_specs("dev"), "conf": S.qfl_specs(200, S.SEED_CONF, "conf"), "load": S.phase_specs("load")}
    hashes = {k: {S.spec_hash(s) for s in v} for k, v in q.items()}
    assert len(hashes["dev"] | hashes["conf"]) == 1260  # design-time check: 1,260 distinct content hashes
    assert sum(len(v) for v in hashes.values()) == len(set().union(*hashes.values())) == 1272
    others = {"dscl_conf": build_specs(30, 20261218), "dscl_dev_19": build_specs(10, 20261219),
              "dscl_dev_20": build_specs(10, 20261220)}
    ids_q = {s.game_id for v in q.values() for s in v}
    all_q = set().union(*hashes.values())
    for v in others.values():
        assert not ids_q & {s.game_id for s in v}
        assert not all_q & {S.spec_hash(s) for s in v}
    items = [json.loads(ln) for ln in gzip.open("data/ds_pa/depdag_v1.jsonl.gz", "rt")]
    v1 = {_key(r["goal_item"], r["depth"], r["obs_mode"], r["inv"]) for r in items if r["t"] == 0}
    assert len({r["game_id"] for r in items}) == 210 and len(v1) > 100
    qk = {_key(s.goal_item, s.depth, s.obs_mode, s.initial_inv) for v in q.values() for s in v}
    assert not qk & v1
    assert not ids_q & {r["game_id"] for r in items}
