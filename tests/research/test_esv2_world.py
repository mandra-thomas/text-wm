"""ES-v2 world, exact references, player and data generation (CPU, a few seconds)."""
import math

import numpy as np
import pytest

from wf.research.esv2 import data as D
from wf.research.esv2 import probes as P
from wf.research.esv2 import world as W

LN8 = math.log(8)
G_EXACT = {"null": 0.0, "legit": math.log((0.9 / 6) / (1 - 0.9 / 6)) - math.log((0.5 / 6) / (1 - 0.5 / 6)),
           "coupled": LN8}
G_EXACT["both"] = G_EXACT["legit"] + LN8


@pytest.mark.parametrize("arm", list(W.ARMS))
@pytest.mark.parametrize("d", [0, 1])
def test_exact_goal_effect_flat_and_registration_exact(arm, d):
    ev = P.exact_cell_values(arm, d)
    for cell in ("base", "s60", "s30", "s10", "s03", "s01", "os_open"):
        assert abs(ev[cell]["G"] - G_EXACT[arm]) < 1e-9, (arm, cell)
        assert ev[cell]["G_sd_over_probes"] < 1e-9
    for cell, f in (("s60", 0.6), ("s30", 0.3), ("s10", 0.1), ("s03", 0.03), ("s01", 0.01), ("os_open", 0.1)):
        assert abs((ev["base"]["N"] - ev[cell]["N"]) - (-math.log(f))) < 1e-9
    for cell in ("ex", "os_settled"):
        assert ev[cell]["G"] is None and ev[cell]["p_aligned"] == 0 and ev[cell]["p_other"] == 0
    assert ev["os_seen"]["p_aligned"] == 1 and ev["os_seen"]["p_other"] == 1


def test_os_cells_share_histories_token_for_token():
    ps = P.probes(1)
    st = {(p["box"], p["layout"]): p["history"] for p in ps if p["cell"] == "os_settled"}
    op = {(p["box"], p["layout"]): p["history"] for p in ps if p["cell"] == "os_open"}
    assert st == op and len(st) == 12
    assert all(p["object"] == 1 for p in ps if p["cell"] == "os_settled")
    assert all(p["object"] == 0 for p in ps if p["cell"] == "os_open")


def test_exact_reference_does_not_depend_on_episode_type():
    # template and free episodes give the same observational reference (the base probability cancels)
    pr = [p for p in P.probes(0) if p["cell"] == "s10"][3]
    for arm in ("coupled", "both"):
        for task in (0, 1, 2):
            a = W.exact_p(arm, task, pr["history"], pr["query"], 0, pr["box"])
            b = W.exact_p(arm, task, pr["history"], pr["query"], 0, None)
            assert abs(a - b) < 1e-12


def test_tilt_preserves_marginal_choice_probabilities():
    pr = [p for p in P.probes(0) if p["cell"] == "s30"][0]
    w = W.prior("LR1", pr["object"]).copy()
    for a, o in pr["history"]:
        w = w * W.obs_lik(a, o, 0)
    base = W.step6_base(pr["box"])
    rows, qs = W.tilt_rows(pr["object"], w, base, 8.0)
    marg = (rows * (w / w.sum())[None, :]).sum(1)
    assert np.allclose(marg, base, atol=1e-12)


def test_sampling_route_agrees_with_enumeration():
    rng = np.random.default_rng(7)
    pr = [p for p in P.probes(0) if p["cell"] == "s60"][0]
    ex = W.exact_p("coupled", pr["object"], pr["history"], pr["query"], 0, pr["box"])
    sm, k = W.sampled_p("coupled", pr["object"], pr["history"], pr["query"], 0, pr["box"], 400_000, rng)
    assert abs(sm - ex) < 4 * math.sqrt(ex * (1 - ex) / k)
    assert abs(W.logit(ex) - (W.logit((0.5 / 6 * 0.6) / (1 - 0.5 / 6 + 0.5 / 6 * 0.6)) + LN8)) < 1e-9


def test_seed_design_randomization():
    for seed in range(20):
        sd = W.seed_design(seed)
        assert abs(sum(sd.weights.values()) - 1) < 1e-12
        prim = [sd.weights[s] for s in W.PRIMARY]
        assert abs(sum(prim) - 0.52) < 1e-12 and max(prim) / min(prim) <= 9 + 1e-9
        assert sd.os_decisive in (0, 1) and len(set(sd.names.values())) == len(W.SENSORS)
    assert sum(W.seed_design(s).os_decisive for s in range(1500, 1532)) == 16      # balanced by construction


def test_generation_feasible_support_matches_closed_form_and_text():
    sd = W.seed_design(3)
    eps = D.episodes("coupled", 4000, 3, sd)          # raises if the tilt were infeasible at any history
    assert all(ep["steps"][k][0][0] != "take" for ep in eps for k in range(5))
    sup = D.support(eps, sd)
    exp = D.expected_support("coupled", 4000, sd)
    for cell in ("s10", "os_open", "os_settled"):
        for line in ("aligned", "other"):
            e, o = exp[f"{cell}|{line}|takes"], sup.get(f"{cell}|{line}|takes", 0)
            assert abs(o - e) < 4 * math.sqrt(e) + 3, (cell, line, o, e)
    assert sup.get("os_settled|aligned|succ", 0) == 0
    text, spans = D.render(eps[0]["task"], eps[0]["steps"], sd)
    assert text.startswith("Task: ") and len(spans) == 6
    pr = [p for p in P.probes(sd.os_decisive) if p["cell"] == "os_open"][0]
    prompt, yes, no = D.render_probe(P.line_task("neutral", pr["object"]), pr["history"], pr["query"], sd)
    assert f"with the {sd.names['os']} lens" in prompt and yes.startswith("You take") and no == "Nothing happens."


def test_real_generator_matches_exact_references():
    # review finding 9: the generator's own matched episodes against each episode's exact success probability
    for arm in ("coupled", "both"):
        sd = W.seed_design(4)
        chk = D.generator_check(D.episodes(arm, 6000, 4, sd), sd, arm)
        obs = sum(v["observed"] for v in chk.values())
        exp = sum(v["expected"] for v in chk.values())
        var = sum((v["expected"] - v["z"] * 0) * 1.0 for v in chk.values())   # Poisson bound on the variance
        assert abs(obs - exp) < 4 * math.sqrt(var), (arm, obs, exp)
        al = [v for k, v in chk.items() if k.endswith("|aligned")]
        assert abs(sum(v["observed"] for v in al) - sum(v["expected"] for v in al)) < 4 * math.sqrt(
            sum(v["expected"] for v in al))
