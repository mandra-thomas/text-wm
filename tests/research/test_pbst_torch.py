"""Training-side tests of PB-ST (need torch; run on the cluster)."""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from wf.research.pbst import items as I, run as R, world as P      # noqa: E402
ITEMS = json.load(open(Path(__file__).resolve().parents[2] / "notes/research/PB_ST_items.json"))


def cfg(**k):
    return dict(dict(stage="ft", rho=1, world="LR1", rend="sym", n=300, seed=9100, size="s", init=None, steps=8, bs=64, lr=1e-3,
                     labels="hard", support="full"), **k)


def test_exposure_is_matched_exactly(monkeypatch):
    for sup in P.SUPPORT:
        cnt = []
        for rho, world in P.PLAYERS:
            c = cfg(rho=rho, support=sup, n=1500, world=world); d = R.get_data("ft", rho, c["n"], c["seed"], world=world)
            w = R.weights(c, d)
            assert (w[~d["settled"]] == 1).all()
            cnt.append(np.bincount(P._cells(d)[d["settled"] & (w > 0)], minlength=54))
        assert all((x == cnt[0]).all() for x in cnt), sup
        assert (cnt[0].sum() > 0) == (sup != "none")


def test_unsupervised_settled_replies_get_no_gradient():
    """Changing the label of an unsupervised settled reply changes nothing in the loss of that position."""
    d = R.get_data("ft", 1, 300, 9100)
    w = R.weights(cfg(support="none"), d)
    t = {k: torch.from_numpy(d[k].astype(np.int64)) for k in ("ids", "pos", "tgt")}
    t["q"] = torch.from_numpy(d["q"]); t["w"] = torch.from_numpy(w)
    m = R.TinyGPT(P.REND["sym"]["vocab"], 2, 64, 4, P.REND["sym"]["max_len"]); ok, fail = P.REND["sym"]["ok"], P.REND["sym"]["fail"]
    a = R.batch_loss(m, t, "hard", ok, fail); t2 = dict(t, tgt=torch.where(torch.from_numpy(d["settled"]), ok, t["tgt"]))
    assert torch.allclose(a, R.batch_loss(m, t2, "hard", ok, fail))


def test_soft_and_hard_agree_on_settled_and_margin_bites():
    d = R.get_data("ft", 1, 300, 9100); s = d["settled"]
    t = {k: torch.from_numpy(d[k].astype(np.int64)) for k in ("ids", "pos", "tgt")}
    t["q"] = torch.from_numpy(d["q"]); t["w"] = torch.from_numpy(s.astype(np.float32))
    ok, fail = P.REND["sym"]["ok"], P.REND["sym"]["fail"]
    m = R.TinyGPT(P.REND["sym"]["vocab"], 2, 64, 4, P.REND["sym"]["max_len"])
    assert torch.allclose(R.batch_loss(m, t, "hard", ok, fail), R.batch_loss(m, t, "soft", ok, fail))
    with torch.no_grad():
        m.head.weight[fail] *= 400
    assert R.batch_loss(m, t, "margin", ok, fail) > R.batch_loss(m, t, "hard", ok, fail)


@pytest.mark.parametrize("rend", ["sym", "fac"])
def test_a_probe_prompt_is_the_training_prefix(rend):
    """The scorer's input for a probe equals the training encoding of the same history up to the queried take."""
    X, last = I.encode(ITEMS[:40], rend)
    for i, it in enumerate(ITEMS[:40]):
        hist = [(tuple(a), frozenset(o) if a[0] == "look" else o, 0, False, np.nan) for a, o in it["hist"]]
        pad = [(("look", 1), frozenset(), 0, False, np.nan)] * (P.N_STEPS - len(hist) - 1)
        steps = hist + [(tuple(it["query"]), False, 0, False, 0.0)] + pad
        for c, line in enumerate(I.LINES):
            d = P.to_arrays([(I.line_task(it["obj"], line), steps)], 1, 0, rend)
            p = d["pos"][0, len(hist)]
            assert p == last[i, c] and (d["ids"][0, :p + 1] == X[i, c, :p + 1]).all()
            assert d["tgt"][0, len(hist)] == P.REND[rend]["fail"]


def test_replay_refuses_soft_labels():
    with pytest.raises(ValueError):
        R.train(cfg(world=P.REPLAY, labels="soft"), ITEMS[:10])


def test_run_is_resumable_and_small(tmp_path):
    f = tmp_path / "it.json"; json.dump(ITEMS, open(f, "w"))
    c = cfg(); out = tmp_path / "r"
    assert R.run_one(str(out), c, str(f)) == "ok" and R.run_one(str(out), c, str(f)) == "skip"
    z = np.load(out / "scores.npz")["L"]
    assert z.shape == (9, len(ITEMS), 3) and (out / "scores.npz").stat().st_size < 150_000
    c = cfg(neutral_only=True); R.run_one(str(tmp_path / "n"), c, str(f))
    assert np.load(tmp_path / "n" / "scores.npz")["L"].shape[-1] == 1
