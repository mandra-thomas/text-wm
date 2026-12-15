"""IL3: the neural learner and the round loop (needs torch; run on the cluster)."""
from __future__ import annotations

import numpy as np
import pytest

from test_il3 import random_prefixes, scalar_history
from wf.research.house import world as W
from wf.research.il3 import world as V

torch = pytest.importorskip("torch", reason="neural part: run on the cluster")


def test_encoding_and_scores_match_w6():
    from wf.research.il3 import learner as L
    from wf.research.iterated.neural import TinyBackend
    ep = V.collect(V.Policy("uniform"), 50, [1])
    from wf.research.w6.data import sym_encode
    ids = L.encode(ep)
    for i in range(50):
        assert ids[i].tolist() == sym_encode(int(ep["task"][i]), scalar_history(ep["act"][i], ep["obs"][i]))[0]
    m = L.new_model("ref", 3)
    with torch.no_grad():
        m.head.weight.mul_(30)
    fn = TinyBackend("ref").scorer(m)
    task, act, obs, ln = random_prefixes(80, 5)
    tr = V.Trie(task, act, obs, ln)
    q = np.random.default_rng(1).integers(6, 18, 80)
    a = L.Neural(m).takes(tr, tr.node_of, q)
    b = fn([(int(task[i]), tuple(scalar_history(act[i], obs[i])), W.ACTIONS[q[i]]) for i in range(80)])
    np.testing.assert_allclose(a, 1 / (1 + np.exp(-np.array(b))), atol=1e-5)


def test_round_loop_controls(tmp_path):
    """Round 0 is the same run in every loop; the frozen-data loop trains on the same episodes; a rerun is kept."""
    from wf.research.il3 import run as R
    kw = dict(N=400, steps=20, n_pre=600, steps_pre=20, rounds=2, collector="informed")
    out = {lp: R.run(R.Cfg(loop=lp, **kw), tmp_path)[0] for lp in R.LOOPS}
    drop = lambda r: {k: v for k, v in r.items() if k != "sec"}                                      # noqa: E731
    assert drop(out["feedback"]["rounds"][0]) == drop(out["frozen_policy"]["rounds"][0]) == \
        drop(out["frozen_data"]["rounds"][0])
    s = {lp: [r["data_sha"] for r in out[lp]["rounds"]] for lp in R.LOOPS}
    assert s["frozen_data"][0] == s["frozen_data"][1] and len({s[lp][1] for lp in R.LOOPS}) == 3
    c = R.Cfg(**{**kw, "rounds": 1})
    assert R.write_run(c, tmp_path).startswith("done") and R.write_run(c, tmp_path) == "kept"
