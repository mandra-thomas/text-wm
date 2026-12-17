"""Unit tests for closed-loop DepDAG (DS-CL) runner and analyzer."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from wf.research.ds_pa.closed_loop_depdag import (
    BUDGETS,
    CONDITIONS,
    build_specs,
    run_episode_all_conditions,
    topdown_chain_candidates,
)
from wf.research.ds_pa.dep_env import EnvState
from wf.research.ds.models import DSRModel


def test_topdown_proposer_observation_only_and_disjoint_seed():
    specs = build_specs(n_per_cell=3, seed=20261218)
    assert len(specs) == 18
    for sp in specs:
        st = EnvState(spec=sp, inv=list(sp.initial_inv))
        opt = st.cost_to_go(sp.goal_item)
        # Oracle solves in exact optimal steps
        while not st.done and st.step_idx < BUDGETS[sp.depth]:
            cands = topdown_chain_candidates(sp, st.history)
            assert len(cands) >= 1
            # Never proposes distractor chain actions
            rmap = sp.recipe_map()
            for a in cands:
                if a.startswith("craft "):
                    assert rmap[a[6:]].chain == sp.goal_chain
            act = next((a for a in cands if st.is_feasible(a)), cands[0])
            st.step(act)
        assert st.won
        assert st.step_idx == opt


def test_closed_loop_mock_end_to_end(tmp_path: Path):
    wm = DSRModel("qwen3.5-9b", mock=True)
    wm.load()
    specs = build_specs(n_per_cell=1, seed=20261218)[:2]
    st0 = EnvState(spec=specs[0], inv=list(specs[0].initial_inv))
    wm.g0_check([[st0.messages_for(topdown_chain_candidates(specs[0], [])[0], "blind")]])
    taus = {"blind": 0.0, "aware": 0.0, "swapped": 0.0, "neutral": 0.0}
    mdir = tmp_path / "runs" / "qwen3.5-9b"
    mdir.mkdir(parents=True)
    with open(mdir / "episodes_shard00.jsonl", "w", encoding="utf-8") as fh:
        for sp in specs:
            rows = run_episode_all_conditions(sp, wm, taus, CONDITIONS, log_trace=True)
            assert len(rows) == len(CONDITIONS)
            by_c = {r["cond"]: r for r in rows}
            assert by_c["oracle"]["won"]
            assert by_c["oracle"]["excess_steps"] == 0
            assert by_c["none"]["steps_used"] >= by_c["oracle"]["steps_used"]
            for r in rows:
                assert 1 <= r["steps_used"] <= r["budget"]
                fh.write(json.dumps(r) + "\n")

    odir = tmp_path / "out"
    cp = subprocess.run(
        [sys.executable, "-m", "wf.research.ds_pa.analyze_dscl",
         "--runs-root", str(tmp_path / "runs"),
         "--models", "qwen3.5-9b",
         "--out-dir", str(odir)],
        capture_output=True, text=True, check=True,
    )
    assert (odir / "metrics.json").exists()
    assert (odir / "report.md").exists()
    m = json.loads((odir / "metrics.json").read_text(encoding="utf-8"))
    assert m["models"]["qwen3.5-9b"]["n_paired"] == 2
