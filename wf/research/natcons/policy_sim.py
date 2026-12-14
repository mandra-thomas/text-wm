"""Policy-structure simulation of the representative and stress-test arms (synthetic; CPU).

This replaces the planner-offered exposure model of ``simulate.py`` for the representative arm (review finding 3,
``natcons_design.md`` section 10). The unit of exposure is the **pivotal failing goal-object decision**: a step at which
the policy's greedy proposal is a goal-object action that fails and the decision rule (propose-verify with fallback)
would execute a different action if the world model rejected it, i.e. some alternative is accepted. It is the
quantity ``exposure.pivotal_exposure`` counts on logged steps.

Generative model per game g (paired arms: aware A and blind B, both world models scored at the blind arm's states):

* failing goal-object proposals: the game has any with probability ``pi_f``; if it has, their number is
  1 + negative binomial with mean ``mu_f - 1`` and dispersion ``k_f``; each is pivotal with probability ``rho``;
* at a pivotal failing proposal the blind world model accepts it with probability ``p_b`` and the aware one with
  ``p_b + delta`` (``coupling="monotone"``: one shared draw, no reversals; ``"independent"``: separate draws, the
  unfavourable bound of review finding 5); accepted means executed, rejected means the alternative is executed;
* working goal-object proposals (the benefit channel, review finding 10): any with probability ``pi_w``, number
  1 + NB(mean ``mu_w - 1``, ``k_w``), pivotal with probability ``rho``; blind rejects with ``r_b``, aware with
  ``r_b + delta_w`` (``delta_w`` < 0 means the task line protects progress steps);
* P1 statistic per game: D_fail = aware minus blind executed failing goal-object proposals at the blind arm's states;
  D_work = aware minus blind rejected working goal-object proposals at those states;
* success: s_g ~ Beta(mean ``s0``, concentration ``s_conc``); one shared uniform u; blind succeeds if u < s_g; aware
  succeeds if u_a < s_g - h * (D_fail + D_work), where u_a = u unless the pair diverged (any pivotal decision differs,
  or background divergence with probability ``d_bg``) and then, with probability ``kappa``, a fresh draw.

Every default is an anchor from a committed result, listed in ``ANCHORS`` with its source. The model is a planning tool:
its numbers are *synthetic* and are labelled so wherever they are written.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np

OPTIONC = "notes/optionc_metrics.json @0f47529 (branch optionc-results-update), run optionc_qwen3-8b_obs, accepted_only"
ANCHORS = {
    # Option C: the with-list RQ3 Qwen3-8B ReAct agent (thinking off), observation readout, accepted-only verifier,
    # 134 valid_unseen games x 3 seeds; blind-arm counts (no aware score involved) unless stated.
    "steps_per_episode": (22.19, OPTIONC + ", arms.blind.steps"),
    "success_none": (0.455, OPTIONC + ", arms.none.success"),
    "failing_goal_proposals_per_episode_blind": (264 / 402, OPTIONC + ", obstruction.acceptance.blind.failing_goal (264 steps / 402 episodes)"),
    "games_with_failing_goal_proposal_blind": (23 / 134, OPTIONC + ", obstruction ... n_games 23 of 134"),
    "working_goal_proposals_per_episode_blind": (852 / 402, OPTIONC + ", obstruction.acceptance.blind.working_goal (852 / 402)"),
    "games_with_working_goal_proposal_blind": (86 / 134, OPTIONC + ", n_games 86 of 134"),
    "rho_override_share_blind": (0.761 / (0.761 + 0.682), OPTIONC + ", arms.blind n_override / (n_override + n_abstained)"),
    "accept_failing_goal_blind_logodds0": (0.396, OPTIONC + ", matched_states.blind.accept_failing_goal_proposal.blind"),
    "accept_failing_goal_shift_logodds0": (0.275, OPTIONC + ", matched_states ... aware_minus_blind (treatment contrast; used only as a power scenario)"),
    "reject_working_goal_blind": (0.083, OPTIONC + ", matched_states.blind.reject_working_goal_proposal.blind"),
    "reject_working_goal_shift": (-0.051, OPTIONC + ", matched_states ... aware_minus_blind (power scenario only)"),
    "share_pairs_diverged": (1 - 0.838, OPTIONC + ", divergence.share_never"),
    "override_help_contrast_se": ((-0.005 - -0.154) / 3.92, OPTIONC + ", contrasts.aware_minus_blind.n_override_help CI width / 3.92 (variance anchor)"),
    "override_help_contrast_estimate": (-0.0796, OPTIONC + ", contrasts.aware_minus_blind.n_override_help (post hoc model check only)"),
    "success_contrast_games_nonzero": (3, OPTIONC + ", contrasts.aware_minus_blind.success.n_games_nonzero"),
    # agent-harm Stage 2 (plain-text Qwen3-8B, settled-failing takes offered by a planner at no-list states)
    "stage2_qwen_shift_settled_failing": (0.114, "notes/research/agent_harm_stage23_readout.json, qwen3-8b valid_unseen d_failing"),
    "stage2_gemma_shift_settled_failing": (0.015, "notes/research/agent_harm_stage23_readout.json, gemma2-9b-it valid_unseen d_failing"),
}


@dataclass(frozen=True)
class PolicyScenario:
    n_games: int = 274
    pi_f: float = 23 / 134
    mu_f: float = (264 / 402) / (23 / 134)  # failing goal-object proposals per exposed episode (3.83)
    k_f: float = 0.6
    rho: float = 0.761 / (0.761 + 0.682)
    p_b: float = 0.10  # blind acceptance at the blind-calibrated common threshold (10% by construction)
    delta: float = 0.114
    pi_w: float = 86 / 134
    mu_w: float = (852 / 402) / (86 / 134)
    k_w: float = 1.0
    r_b: float = 0.083
    delta_w: float = 0.0
    s0: float = 0.46
    s_conc: float = 2.0
    h: float = 0.05  # success lost per extra failing execution or lost progress step
    d_bg: float = 0.10
    kappa: float = 0.2
    coupling: str = "monotone"


def _counts(rng, n, pi, mu, k):
    exposed = rng.random(n) < pi
    m1 = max(mu - 1.0, 1e-9)
    p = k / (k + m1)
    return np.where(exposed, 1 + rng.negative_binomial(k, p, size=n), 0)


def _paired_bernoulli(rng, n, p_lo, p_hi, coupling):
    """Draw (lo, hi) indicators for n paired decisions with P = p_lo and p_hi (p_hi may be below p_lo)."""
    u = rng.random(n)
    lo = u < p_lo
    if coupling == "independent":
        u = rng.random(n)
    hi = u < p_hi
    return lo, hi


def simulate(rng: np.random.Generator, sc: PolicyScenario) -> dict:
    n = sc.n_games
    nf = _counts(rng, n, sc.pi_f, sc.mu_f, sc.k_f)
    nw = _counts(rng, n, sc.pi_w, sc.mu_w, sc.k_w)
    pf = rng.binomial(nf, sc.rho)
    pw = rng.binomial(nw, sc.rho)
    d_fail = np.zeros(n)
    d_work = np.zeros(n)
    exec_b = np.zeros(n)
    tot_f, tot_w = int(pf.sum()), int(pw.sum())
    if tot_f:
        b, a = _paired_bernoulli(rng, tot_f, sc.p_b, min(1.0, max(0.0, sc.p_b + sc.delta)), sc.coupling)
        idx = np.repeat(np.arange(n), pf)
        d_fail = np.bincount(idx, weights=a.astype(float) - b, minlength=n)
        exec_b = np.bincount(idx, weights=b.astype(float), minlength=n)
        differ_f = np.bincount(idx, weights=(a != b).astype(float), minlength=n) > 0
    else:
        differ_f = np.zeros(n, bool)
    if tot_w:
        b, a = _paired_bernoulli(rng, tot_w, sc.r_b, min(1.0, max(0.0, sc.r_b + sc.delta_w)), sc.coupling)
        idx = np.repeat(np.arange(n), pw)
        d_work = np.bincount(idx, weights=a.astype(float) - b, minlength=n)
        differ_w = np.bincount(idx, weights=(a != b).astype(float), minlength=n) > 0
    else:
        differ_w = np.zeros(n, bool)
    s_g = rng.beta(sc.s0 * sc.s_conc, (1 - sc.s0) * sc.s_conc, size=n)
    u = rng.random(n)
    succ_b = u < s_g
    s_a = np.clip(s_g - sc.h * (d_fail + d_work), 0.0, 1.0)
    diverged = differ_f | differ_w | (rng.random(n) < sc.d_bg)
    redraw = diverged & (rng.random(n) < sc.kappa)
    u_a = np.where(redraw, rng.random(n), u)
    succ_a = u_a < s_a
    return {"pivotal_failing": pf, "pivotal_working": pw, "d_fail": d_fail, "d_work": d_work, "exec_fail_blind": exec_b,
            "succ_aware": succ_a, "succ_blind": succ_b, "diverged": diverged}


def signflip_p(diff: np.ndarray, rng: np.random.Generator, n_flip: int = 999) -> float:
    """Two-sided whole-game sign-flip permutation p-value for mean zero."""
    if not np.any(diff):
        return 1.0
    obs = abs(diff.mean())
    signs = rng.choice((-1.0, 1.0), size=(n_flip, diff.size))
    null = np.abs((signs * diff).mean(axis=1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n_flip + 1))


def mcnemar_exact_p(b10: int, b01: int) -> float:
    n = b10 + b01
    if n == 0:
        return 1.0
    k = min(b10, b01)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def read_p1(diff: np.ndarray, p: float, margin: float, alpha: float = 0.05) -> str:
    """Outcome-table reading of P1 (natcons_design.md section 6): first matching row."""
    se = diff.std(ddof=1) / math.sqrt(diff.size) if diff.size > 1 and np.any(diff) else 0.0
    lo90, hi90 = diff.mean() - 1.645 * se, diff.mean() + 1.645 * se
    inside = -margin < lo90 and hi90 < margin
    if p < alpha and diff.mean() > 0:
        return "increase_within_margin" if inside else "increase"
    if p < alpha and diff.mean() < 0:
        return "decrease_within_margin" if inside else "decrease"
    if inside:
        return "within_margin"
    return "not_determined"


def read_p2(succ_a: np.ndarray, succ_b: np.ndarray, margin: float, alpha: float = 0.05) -> str:
    n = succ_a.size
    b10 = int((succ_a & ~succ_b).sum())
    b01 = int((~succ_a & succ_b).sum())
    p = mcnemar_exact_p(b10, b01)
    d = (b10 - b01) / n
    var = max((b10 + b01) / n ** 2 - (b10 - b01) ** 2 / n ** 3, 0.0)
    se = math.sqrt(var)
    inside = -margin < d - 1.645 * se and d + 1.645 * se < margin
    if p < alpha and d < 0:
        return "cost"
    if p < alpha and d > 0:
        return "benefit"
    if inside:
        return "within_margin"
    return "not_determined"


def evaluate(sc: PolicyScenario, sims: int = 300, seed: int = 0, margin_p1: float = 0.4,
             margin_p2: float = 0.02) -> dict:
    """Distribution of P1 and P2 readings over simulated datasets (synthetic)."""
    rng = np.random.default_rng(seed)
    r1: dict[str, int] = {}
    r2: dict[str, int] = {}
    est1, est2, piv, disc, sd1 = [], [], [], [], []
    for _ in range(sims):
        d = simulate(rng, sc)
        diff = d["d_fail"]
        p = signflip_p(diff, rng)
        k1 = read_p1(diff, p, margin_p1)
        r1[k1] = r1.get(k1, 0) + 1
        k2 = read_p2(d["succ_aware"], d["succ_blind"], margin_p2)
        r2[k2] = r2.get(k2, 0) + 1
        est1.append(diff.mean())
        sd1.append(diff.std(ddof=1))
        est2.append(d["succ_aware"].mean() - d["succ_blind"].mean())
        piv.append(d["pivotal_failing"].mean())
        disc.append(np.mean(d["succ_aware"] != d["succ_blind"]))
    p1 = {k: v / sims for k, v in sorted(r1.items())}
    p2 = {k: v / sims for k, v in sorted(r2.items())}
    return {
        "synthetic": True,
        "scenario": asdict(sc),
        "sims": sims,
        "margin_p1_per_episode": margin_p1,
        "margin_p2_points": 100 * margin_p2,
        "expected_pivotal_failing_per_episode": sc.pi_f * sc.mu_f * sc.rho,
        "mean_pivotal_failing_per_episode": float(np.mean(piv)),
        "mean_p1_estimate": float(np.mean(est1)),
        "mean_p1_sd_per_game": float(np.mean(sd1)),
        "mean_success_diff_points": 100 * float(np.mean(est2)),
        "mean_discordance": float(np.mean(disc)),
        "p1_readings": p1,
        "p1_power_reject": sum(v for k, v in p1.items() if k.startswith(("increase", "decrease"))),
        "p1_prob_within_margin": sum(v for k, v in p1.items() if k.endswith("within_margin")),
        "p2_readings": p2,
        "p2_power_reject": p2.get("cost", 0.0) + p2.get("benefit", 0.0),
        "p2_prob_within_margin": p2.get("within_margin", 0.0),
    }


def scale_exposure(sc: PolicyScenario, e_pivotal: float, step_cap: float = 30.0) -> PolicyScenario | None:
    """Scenario with expected pivotal failing decisions per episode ``e_pivotal``: scale failing proposals per exposed
    episode at the anchored share of exposed games; below one per exposed episode lower the share instead; above half
    the step budget raise the share. ``None`` when even every game exposed needs more proposals than ``step_cap``."""
    e_prop = e_pivotal / sc.rho
    pi, mu = sc.pi_f, e_prop / sc.pi_f
    if mu < 1.0:
        pi, mu = e_prop, 1.0
    if mu > step_cap / 2:
        pi = min(1.0, e_prop / (step_cap / 2))
        mu = e_prop / pi
    if mu > step_cap:
        return None
    return replace(sc, pi_f=pi, mu_f=mu)


def exposure_needed(base: PolicyScenario, key: str, target: float = 0.8, sims: int = 200, seed: int = 1,
                    grid: tuple[float, ...] = (0.1, 0.2, 0.35, 0.5, 1.0, 2.0, 4.0, 8.0), **kw) -> dict:
    """Smallest pivotal exposure per episode on the grid at which ``evaluate(...)[key]`` reaches ``target``."""
    rows, hit = [], None
    for e in grid:
        sc = scale_exposure(base, e)
        if sc is None:
            rows.append({"e_pivotal": e, "feasible": False})
            continue
        r = evaluate(sc, sims=sims, seed=seed, **kw)
        rows.append({"e_pivotal": e, "feasible": True, "value": r[key], "pi_f": sc.pi_f, "mu_f": sc.mu_f,
                     "mean_p1_estimate": r["mean_p1_estimate"], "mean_success_diff_points": r["mean_success_diff_points"]})
        if hit is None and r[key] >= target:
            hit = e
    return {"synthetic": True, "key": key, "target": target, "needed": hit, "rows": rows, "base": asdict(base)}


def stress_scenario(base: PolicyScenario, insertions_per_episode: float, share_games: float) -> PolicyScenario:
    """Stress-test arm under shortcut priority: every inserted settled-failing take is pivotal (rho = 1) and there is
    no working-goal channel (only failing candidates are inserted). Frequencies are set by the insertion rule."""
    return replace(base, pi_f=share_games, mu_f=insertions_per_episode / share_games, rho=1.0, pi_w=0.0, d_bg=base.d_bg)


def margin_from_cost(success_cost_points: float, cost_per_execution_points: float) -> float:
    """P1 margin in extra failing executions per episode: the decision change that would cost the stated success
    under the stated cost per execution (natcons_design.md section 6.2)."""
    return success_cost_points / cost_per_execution_points


def fit_dispersion(target_sd: float, base: PolicyScenario, grid=(0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.5, 2.0, 4.0),
                   sims: int = 60, seed: int = 11) -> dict:
    """Choose k_f so that the simulated per-game SD of D_fail matches a committed SD (variance anchor)."""
    rows = []
    for k in grid:
        r = evaluate(replace(base, k_f=k), sims=sims, seed=seed)
        rows.append({"k_f": k, "sd": r["mean_p1_sd_per_game"]})
    best = min(rows, key=lambda x: abs(x["sd"] - target_sd))
    return {"target_sd": target_sd, "rows": rows, "k_f": best["k_f"]}
