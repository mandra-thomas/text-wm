"""N' (training_origin_design.md, entry N'): the constant object-free task line, on P's sample."""
from wf.research import arms as A


def _traj(i, game="g1", task="Your task is to: put a clean apple in fridge."):
    return {"id": f"e{i}", "game_id": game, "split": "train", "policy": "P_eps0.2", "n_steps": 5, "k": 0,
            "task_line": task, "first_obs": f"You are in the middle of a room.\n{task}",
            "steps": [{"action": "go to fridge 1", "obs": "You arrive at fridge 1.", "chooser": "informed"}]}


def test_np_shares_p_sample():
    pool = [_traj(i, game=f"g{i}") for i in range(200)]
    for seed in (1, 4):
        assert [e["id"] for e in A.sample(pool, "Np", seed, 100)] == [e["id"] for e in A.sample(pool, "P", seed, 100)]


def test_np_line_replaces_task_only():
    e = _traj(0)
    lines = A.constant_task_lines([e])
    segs = A.render(e, "Np", lines[e["id"]])
    assert segs[0][1] == f"You are in the middle of a room.\n{A.NP_LINE}"
    assert "apple" not in segs[0][1]
    assert segs[1:] == A.render(e, "P")[1:]


def test_p_and_s_untouched():
    e = _traj(0)
    assert A.render(e, "P", A.NP_LINE)[0][1] == e["first_obs"]  # P ignores any task_line argument, as before
    assert "Np" in A.ARMS and A.POOLS["Np"] == A.POOLS["P"]


def test_np_labels():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("npa", Path(__file__).resolve().parents[1] / "scripts/research/Np_analysis.py")
    npa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(npa)
    assert npa.paired([-0.6, -0.7, -0.65, -0.55, -0.62])["label"] == "lower"
    assert npa.paired([0.02, -0.03, 0.01, -0.01, 0.0])["label"] == "no difference at this resolution"
    assert npa.paired([-0.15, -0.2, -0.18, -0.22, -0.16])["label"] == "lower, not material"
    assert npa.paired([-0.6, 0.4, 0.1, -0.5, 0.3])["label"] == "not determined"


def test_doc_start_fallback():
    from wf.research.probe import ensure_doc_start

    class Tok:
        def __init__(self, bos):
            self._vocab = {"<|endoftext|>": 7, "a": 1}
            self.bos_token = bos

        def get_vocab(self):
            return self._vocab

        @property
        def bos_token_id(self):
            return self._vocab.get(self.bos_token) if self.bos_token else None

    t = Tok(None)
    assert ensure_doc_start(t) == "<|endoftext|>" and t.bos_token_id == 7
    t2 = Tok("a")
    assert ensure_doc_start(t2) is None and t2.bos_token_id == 1


def test_np_combined_rule():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("npa", Path(__file__).resolve().parents[1] / "scripts/research/Np_analysis.py")
    npa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(npa)
    nd = "no difference at this resolution"
    assert npa.combined(nd, nd).startswith("no difference")
    assert npa.combined(nd, "lower") == "scale-dependent"
    assert npa.combined("lower", "lower, not material") == "lower"
    assert npa.combined("not determined", nd).startswith("not determined")
    assert npa.paired([-1.9, -2.1, -1.8, -2.0, -2.2], 1.0)["label"] == "lower"
