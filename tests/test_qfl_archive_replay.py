"""QFL test 1 (design §8 item 1, §12): archive replay of the ten scored DS-CL conditions, cross-scoring disabled.

A replay model built from the archived DS-CL traces (yes/no readout) drives `run_episode_qfl`; every archived episode
record (steps, failures, fallbacks, acceptances, query counts, chosen actions) must be reproduced. Needs the archived
DS-PA runs folder in the environment variable QFL_ARCHIVE; skipped otherwise.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from wf.research.ds_pa.closed_loop_depdag import CONDITIONS, build_specs
from wf.research.ds_pa.dep_env import EnvState
from wf.research.qfl.loop import ReplayModel, dscl_arm, history_sha, replay_key, run_episode_qfl

ARCH = os.environ.get("QFL_ARCHIVE")
pytestmark = pytest.mark.skipif(not ARCH, reason="QFL_ARCHIVE not set")
TEN = CONDITIONS[:10]
assert TEN[-1] == "swapped_argmax" and "corr_inflation" not in TEN
MODELS = ("qwen3.5-9b", "mistral-7b-v0.3", "qwen3-8b", "gemma4-31b-it")
CALIB = json.loads(Path("data/ds_pa/dscl_calib_v1.json").read_text())


def _archived(model: str) -> list[dict]:
    rows = []
    for f in sorted((Path(ARCH) / "dscl_depdag" / model).glob("episodes_shard*.jsonl")):
        rows += [json.loads(ln) for ln in f.read_text().splitlines() if ln.strip()]
    return rows


def _table(rows: list[dict], specs: dict) -> tuple[dict, int]:
    table: dict = {}
    n_scored_steps = 0
    for r in rows:
        if r["cond"] not in TEN:
            continue
        line = r["cond"][: -len("_argmax")] if r["cond"].endswith("_argmax") else r["cond"]
        sp = specs[r["game_id"]]
        st = EnvState(spec=sp, inv=list(sp.initial_inv))
        for step in r["trace"]:
            ls = step["scores"].get("L")
            if ls is not None:
                n_scored_steps += 1
                hs = history_sha(st)
                for a, v in zip(step["cands"], ls):
                    k = replay_key(sp.game_id, hs, a, "yn", line)
                    assert table.get(k, (v,))[0] == v, k
                    table[k] = (float(v), float(v), None)
            ok, _ = st.step(step["action"])
            assert ok == step["ok"]
    return table, n_scored_steps


@pytest.mark.parametrize("model", MODELS)
def test_archive_replay_reproduces_dscl_records(model):
    rows = _archived(model)
    if not rows:
        pytest.skip(f"no archived DS-CL episodes for {model}")
    specs = {s.game_id: s for s in build_specs(30, 20261218)}
    table, n_scored = _table(rows, specs)
    assert n_scored > 1000
    replay = ReplayModel(table, tag=f"archive:{model}")
    cal = CALIB["models"][model]
    taus = {"yn": {ln: {k: float(cal[ln][k]) for k in ("tau_fpr10", "tau_fpr20")} for ln in cal}}
    by_game: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_game.setdefault(r["game_id"], {})[r["cond"]] = r
    assert len(by_game) == 180
    arms = [dscl_arm(c) for c in TEN]
    n_cmp = 0
    for gid, conds in by_game.items():
        got = run_episode_qfl(specs[gid], {"yn": replay}, taus, arms, cross_score=False, log_trace=True)
        for g in got:
            a = conds[g["cond"]]
            for k, v in a.items():
                if k == "trace":
                    assert [s["action"] for s in g["trace"]] == [s["action"] for s in v], (gid, g["cond"])
                    for s_new, s_old in zip(g["trace"], v):
                        for f in ("t", "cands", "feas", "chosen_idx", "ok", "fb"):
                            assert s_new[f] == s_old[f], (gid, g["cond"], f)
                        if "L" in s_old["scores"]:
                            assert s_new["scores"]["L"] == s_old["scores"]["L"]
                else:
                    assert g[k] == v, (gid, g["cond"], k, g[k], v)
            n_cmp += 1
    assert n_cmp == 1800
