"""Post hoc existing-data analyses on archived natural-trajectory scores (CPU; read-only inputs).

Evaluates what archived natural-trajectory scores ALREADY tell us about Paper A downstream Pathways A, B, and C — and
what they CANNOT establish — while preserving all frozen original verdicts verbatim. Every analysis produced by this
module is **post hoc** and never modifies any frozen design, gate, threshold, or reading.

Data sources (all read-only):
1. HCX complete admissible-action sets (2,948 non-blocked states, 77,112 working actions, 134 valid_unseen games;
   Llama-3.1-8B and Mistral-7B, aware/blind/swapped yes/no log-odds).
2. natcons / Stage 1b natural candidate sets (2,973 states, 6,440 agent proposals: 5,167 working + 1,273 failing,
   134 valid_unseen games; all 7 models: Qwen3-8B [obs], Llama-3.1-8B [yn], Mistral-7B [yn], OLMo-2-7B [yn],
   Qwen3.5-9B [yn], Qwen3.8-27B [yn], Gemma-4-31B [yn]), joined with Stage 1b replay labels, full-information oracle
   regret (``wf.research.hc.alf_oracle``), HCX belief gains (``wf.research.hcx.table``), and DS action classes
   (``wf.research.ds.audit``).

Project rules enforced here:
- Every model is reported separately; models are never pooled or averaged together.
- Any contrast of two task lines is split against the neutral (blind) reference, and the reference is named explicitly.
- All recalibration and FPR-matching thresholds use strictly out-of-fold cross-validation over whole games (never
  in-sample).
- Uncertainty intervals come from whole-game cluster bootstrap with B = 2,000 draws, reusing HCX's bootstrap weights
  (``wf.research.hc.alf_harm.boot_weights(games, B=2000, seed=20261216)``).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

from wf.research.ds import audit as AU
from wf.research.hc import alf_harm as H
from wf.research.hc import alf_oracle as O
from wf.research.hcx import analysis as A
from wf.research.hcx import belief as B
from wf.research.hcx import scores as SC
from wf.research.hcx import table as TB
from wf.research.natcons import decision as D
from wf.research.natcons import states as ST

B_BOOT = A.B  # 2000
SEED = A.SEED  # 20261216
CV_FOLDS = 5
EPS_REGRET = 1e-9

HCX_MODELS = SC.MODELS  # ("llama3.1-8b", "mistral-7b-v0.3")
NATCONS_MODELS = (
    "qwen3-8b",
    "llama3.1-8b",
    "mistral-7b-v0.3",
    "olmo2-7b",
    "qwen3.5-9b",
    "qwen3.8-27b",
    "gemma4-31b-it",
)
MODEL_READOUT = {
    "qwen3-8b": "obs (plain text)",
    "llama3.1-8b": "yn (chat, Stage 1b archive)",
    "mistral-7b-v0.3": "yn (chat, Stage 1b archive)",
    "olmo2-7b": "yn (chat)",
    "qwen3.5-9b": "yn (chat, thinking off)",
    "qwen3.8-27b": "yn (chat, thinking off)",
    "gemma4-31b-it": "yn (chat, thinking off)",
}
DS_CLASSES = AU.CLASSES  # ("goal", "prereq", "target_tool", "info", "revisit", "irrelevant")
COMMIT_CLASSES = AU.COMMIT  # frozenset({"goal", "prereq", "target_tool"})


# ------------------------------------------------------------------------------------------------ statistical helpers


def sigmoid(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.tanh(np.clip(arr, -40.0, 40.0) / 2.0))


def cv_game_folds(games: list[str], k: int = CV_FOLDS, seed: int = SEED) -> np.ndarray:
    """Deterministic k-fold assignment over whole games (zero game leakage across folds)."""
    return np.array(
        [int(hashlib.sha256(f"{seed}|cv{k}|{g}".encode()).hexdigest()[:12], 16) % k for g in games],
        dtype=int,
    )


def boot_game_mean(per_game: np.ndarray, W: np.ndarray, margin: float | None = None) -> dict[str, Any]:
    """Mean over games of a per-game quantity (e.g. regret/episode), using whole-game weights W (B x G)."""
    vals = np.asarray(per_game, dtype=float)
    bs = (W @ vals) / W.shape[1]
    return {"n_games": int(len(vals)), **H.summarize(float(vals.mean()), bs, margin)}


def cluster_action_mean(vals: np.ndarray, game_idx: np.ndarray, W: np.ndarray,
                        margin: float | None = None) -> dict[str, Any]:
    """Action-weighted mean with whole-game cluster bootstrap."""
    ok = np.isfinite(vals)
    v, g = vals[ok], game_idx[ok]
    if not len(v):
        return {"n_actions": 0, "n_games": 0, "estimate": math.nan}
    s = np.bincount(g, v, W.shape[1])
    n = np.bincount(g, minlength=W.shape[1]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = (W @ s) / (W @ n)
    return {
        "n_actions": int(len(v)),
        "n_games": int((n > 0).sum()),
        **H.summarize(float(v.mean()), bs, margin),
    }


def auroc_exact(scores: np.ndarray, y: np.ndarray) -> float:
    """Exact tie-aware AUROC (Mann-Whitney U, 0.5 credit for ties)."""
    ok = np.isfinite(scores)
    s, lab = np.asarray(scores[ok], float), np.asarray(y[ok], bool)
    n_pos = int(lab.sum())
    n_neg = int((~lab).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    r = rankdata(s)
    return float((r[lab].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auprc_exact(scores: np.ndarray, y: np.ndarray) -> float:
    """Exact tie-invariant Average Precision (groups identical scores, matching sklearn's average_precision_score)."""
    ok = np.isfinite(scores)
    s, lab = np.asarray(scores[ok], float), np.asarray(y[ok], bool)
    n_pos = int(lab.sum())
    if n_pos == 0 or len(s) == 0:
        return math.nan
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = lab[order].astype(float)
    change = np.flatnonzero(np.diff(s_ord) != 0)
    ends = np.append(change, len(s_ord) - 1)
    cum_tp = np.cumsum(y_ord)[ends]
    cum_n = ends + 1.0
    tp_blk = np.diff(cum_tp, prepend=0.0)
    prec = cum_tp / cum_n
    return float(np.sum((tp_blk / n_pos) * prec))


def pooled_auroc_auprc_boot(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y: np.ndarray,
    game_idx: np.ndarray,
    W: np.ndarray,
) -> dict[str, Any]:
    """Game-cluster bootstrapped pooled AUROC and AUPRC for aware, blind, and (aware - blind)."""
    ok = np.isfinite(scores_a) & np.isfinite(scores_b)
    sa, sb, lab, g = scores_a[ok], scores_b[ok], np.asarray(y[ok], bool), game_idx[ok]
    n_pos, n_neg = int(lab.sum()), int((~lab).sum())
    if n_pos == 0 or n_neg == 0:
        return {"n_pos": n_pos, "n_neg": n_neg, "auroc": {}, "auprc": {}}

    def _boot_one(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(-s, kind="mergesort")
        s_ord = s[order]
        y_ord = lab[order]
        g_ord = g[order]
        ends = np.append(np.flatnonzero(np.diff(s_ord) != 0), len(s_ord) - 1)
        nb = W.shape[0]
        auc_bs = np.full(nb, np.nan)
        ap_bs = np.full(nb, np.nan)
        for b in range(nb):
            w = W[b, g_ord]
            wp = np.where(y_ord, w, 0.0)
            wn = np.where(~y_ord, w, 0.0)
            cum_tp = np.cumsum(wp)[ends]
            cum_fp = np.cumsum(wn)[ends]
            P = cum_tp[-1]
            N_neg = cum_fp[-1]
            if P <= 0.0 or N_neg <= 0.0:
                continue
            tp_blk = np.diff(cum_tp, prepend=0.0)
            fp_blk = np.diff(cum_fp, prepend=0.0)
            auc_bs[b] = float(np.sum(tp_blk * (N_neg - cum_fp + 0.5 * fp_blk)) / (P * N_neg))
            tot = cum_tp + cum_fp
            nz = tot > 0
            ap_bs[b] = float(np.sum((tp_blk[nz] / P) * (cum_tp[nz] / tot[nz])))
        return auc_bs, ap_bs

    auc_a_pt, auc_b_pt = auroc_exact(sa, lab), auroc_exact(sb, lab)
    ap_a_pt, ap_b_pt = auprc_exact(sa, lab), auprc_exact(sb, lab)
    auc_a_bs, ap_a_bs = _boot_one(sa)
    auc_b_bs, ap_b_bs = _boot_one(sb)
    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": {
            "blind": H.summarize(auc_b_pt, auc_b_bs),
            "aware": H.summarize(auc_a_pt, auc_a_bs),
            "aware_minus_blind": H.summarize(auc_a_pt - auc_b_pt, auc_a_bs - auc_b_bs),
        },
        "auprc": {
            "blind": H.summarize(ap_b_pt, ap_b_bs),
            "aware": H.summarize(ap_a_pt, ap_a_bs),
            "aware_minus_blind": H.summarize(ap_a_pt - ap_b_pt, ap_a_bs - ap_b_bs),
        },
    }


def within_state_auroc_auprc(
    ptr: np.ndarray,
    scores: np.ndarray,
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-state AUROC and AUPRC between pos_mask and neg_mask (nan where a state lacks either class)."""
    K = len(ptr) - 1
    aucs = np.full(K, np.nan)
    aps = np.full(K, np.nan)
    for k in range(K):
        lo, hi = int(ptr[k]), int(ptr[k + 1])
        p = pos_mask[lo:hi]
        n = neg_mask[lo:hi]
        keep = (p | n) & np.isfinite(scores[lo:hi])
        if not keep.any():
            continue
        y = p[keep]
        if y.all() or (~y).all():
            continue
        s = scores[lo:hi][keep]
        aucs[k] = auroc_exact(s, y)
        aps[k] = auprc_exact(s, y)
    return aucs, aps


# ------------------------------------------------------------------------------------------------ calibration models


def fit_pava(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact monotone non-decreasing isotonic regression via Pool Adjacent Violators Algorithm (PAVA).

    Returns sorted knot arrays ``(knots_x, knots_y)`` usable with ``np.interp(x_new, knots_x, knots_y)``.
    """
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = np.asarray(x[ok], float), np.asarray(y[ok], float)
    if not len(xv):
        return np.array([0.0]), np.array([0.0])
    order = np.argsort(xv, kind="mergesort")
    xs, ys = xv[order], yv[order]
    # Group exact duplicate x values
    uniq_x, idx, counts = np.unique(xs, return_index=True, return_counts=True)
    sums_y = np.add.reduceat(ys, idx)
    # Blocks: [sum_y, weight, x_min, x_max]
    blocks: list[list[float]] = []
    for ux, sy, c in zip(uniq_x, sums_y, counts):
        blocks.append([float(sy), float(c), float(ux), float(ux)])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            b2 = blocks.pop()
            b1 = blocks[-1]
            b1[0] += b2[0]
            b1[1] += b2[1]
            b1[3] = b2[3]
    kx: list[float] = []
    ky: list[float] = []
    for sy, w, x0, x1 in blocks:
        val = sy / w
        kx.append(x0)
        ky.append(val)
        if x1 > x0:
            kx.append(x1)
            ky.append(val)
    return np.array(kx, float), np.array(ky, float)


def predict_pava(knots: tuple[np.ndarray, np.ndarray], x_new: np.ndarray) -> np.ndarray:
    kx, ky = knots
    return np.interp(np.asarray(x_new, float), kx, ky)


def fit_platt(x: np.ndarray, y: np.ndarray, l2: float = 1e-4) -> tuple[float, float]:
    """Fit monotone Platt scaling ``sigmoid(a * x + b)`` (a >= 0) minimizing cross-entropy to y in [0, 1]."""
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = np.asarray(x[ok], float), np.clip(np.asarray(y[ok], float), 0.0, 1.0)
    if not len(xv):
        return 1.0, 0.0

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        z = np.clip(a * xv + b, -40.0, 40.0)
        # stable softplus(z) - y * z
        sp = np.where(z > 0, z + np.log1p(np.exp(-z)), np.log1p(np.exp(z)))
        p = 0.5 * (1.0 + np.tanh(z / 2.0))
        loss = float(np.mean(sp - yv * z)) + 0.5 * l2 * ((a - 1.0) ** 2 + b * b)
        diff = (p - yv) / len(xv)
        ga = float(np.dot(diff, xv)) + l2 * (a - 1.0)
        gb = float(np.sum(diff)) + l2 * b
        return loss, np.array([ga, gb], dtype=float)

    res = minimize(loss_and_grad, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B", bounds=[(0.0, 50.0), (-50.0, 50.0)])
    return float(res.x[0]), float(res.x[1])


def fit_affine_ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit monotone linear log-odds mapping ``a * x + b`` (a >= 0) minimizing MSE to y."""
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = np.asarray(x[ok], float), np.asarray(y[ok], float)
    if len(xv) < 2:
        return 1.0, 0.0
    mx, my = float(xv.mean()), float(yv.mean())
    vx = float(np.mean((xv - mx) ** 2))
    if vx <= 1e-12:
        return 0.0, my
    a = max(0.0, float(np.mean((xv - mx) * (yv - my)) / vx))
    b = my - a * mx
    return a, b


def quantile_map_apply(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """Out-of-fold empirical quantile-to-quantile map from x_train's distribution to y_train's distribution."""
    xt = np.sort(x_train[np.isfinite(x_train)])
    yt = np.sort(y_train[np.isfinite(y_train)])
    if not len(xt) or not len(yt):
        return np.asarray(x_test, float).copy()
    x_in = np.asarray(x_test, float)
    left = np.searchsorted(xt, x_in, side="left")
    right = np.searchsorted(xt, x_in, side="right")
    u = (left + right) / (2.0 * len(xt))
    u = np.clip(u, 0.5 / len(xt), 1.0 - 0.5 / len(xt))
    return np.quantile(yt, u)


def threshold_for_rate(scores: np.ndarray, rate: float, conservative: bool = False) -> float:
    """Threshold tau such that the share of ``scores`` strictly greater than tau matches ``rate``.

    If ``conservative=True`` (as in ``natcons.decision.threshold_from`` for FPR targets), accepts at most
    ``floor(rate * n)`` items; otherwise matches ``round(rate * n)`` items symmetrically.
    """
    xs = np.sort(scores[np.isfinite(scores)])
    n = len(xs)
    if n == 0:
        return 0.0
    k = int(math.floor(rate * n)) if conservative else int(round(rate * n))
    k = max(0, min(n, k))
    if k == 0:
        return float(xs[-1] + 1e-6)
    if k >= n:
        return float(xs[0] - 1e-6)
    return float(xs[n - k - 1])


# ------------------------------------------------------------------------------------------------ reversal accounting


def reversal_summary(
    pick_a: np.ndarray,
    pick_b: np.ndarray,
    reg_a: np.ndarray,
    reg_b: np.ndarray,
    state_games: np.ndarray,
    W: np.ndarray,
    works_a: np.ndarray | None = None,
    works_b: np.ndarray | None = None,
) -> dict[str, Any]:
    """Explicit accounting of BOTH beneficial and harmful decision reversals between aware (a) and blind (b).

    ``reg_a`` and ``reg_b`` are per-state regret vectors (length K) of the actions chosen by aware and blind.
    Lower regret is strictly better.
    """
    G = W.shape[1]
    changed = pick_a != pick_b
    diff = reg_a - reg_b  # positive = aware worse (harmful); negative = aware better (beneficial)
    ben = changed & (diff < -EPS_REGRET)
    harm = changed & (diff > EPS_REGRET)
    tie = changed & ~ben & ~harm

    def _pg(mask_or_val: np.ndarray) -> np.ndarray:
        return np.bincount(state_games, np.asarray(mask_or_val, float), minlength=G)

    net_pg = _pg(diff)
    ben_reg_pg = _pg(np.where(ben, diff, 0.0))  # negative values
    harm_reg_pg = _pg(np.where(harm, diff, 0.0))  # positive values
    out: dict[str, Any] = {
        "n_states": int(len(pick_a)),
        "n_same": int((~changed).sum()),
        "n_changed": int(changed.sum()),
        "n_beneficial": int(ben.sum()),
        "n_harmful": int(harm.sum()),
        "n_tie_regret": int(tie.sum()),
        "changed_per_episode": boot_game_mean(_pg(changed), W),
        "beneficial_per_episode": boot_game_mean(_pg(ben), W),
        "harmful_per_episode": boot_game_mean(_pg(harm), W),
        "net_regret_change_per_episode": boot_game_mean(net_pg, W),
        "beneficial_regret_change_per_episode": boot_game_mean(ben_reg_pg, W),
        "harmful_regret_change_per_episode": boot_game_mean(harm_reg_pg, W),
        "mean_regret_delta_per_beneficial_reversal": float(diff[ben].mean()) if ben.any() else 0.0,
        "mean_regret_delta_per_harmful_reversal": float(diff[harm].mean()) if harm.any() else 0.0,
        "regret_blind_per_episode": float(_pg(reg_b).mean()),
        "regret_aware_per_episode": float(_pg(reg_a).mean()),
    }
    if works_a is not None and works_b is not None:
        wa, wb = np.asarray(works_a, bool), np.asarray(works_b, bool)
        w_ben = changed & wa & (~wb)  # aware works, blind fails
        w_harm = changed & (~wa) & wb  # aware fails, blind works
        out["works_vs_fails"] = {
            "n_beneficial_aware_works_blind_fails": int(w_ben.sum()),
            "n_harmful_aware_fails_blind_works": int(w_harm.sum()),
            "net_fail_change_per_episode": boot_game_mean(_pg((~wa).astype(float) - (~wb).astype(float)), W),
            "fail_rate_blind": float((~wb).mean()),
            "fail_rate_aware": float((~wa).mean()),
        }
    return out


# ------------------------------------------------------------------------------------------------ action classification


def build_state_knowledge(archive: Path, hcx_rows: list[dict]) -> tuple[dict[str, O.Game], dict[str, B.Know]]:
    """Replay histories once to obtain ``(game, Know)`` for every state sid in ``hcx_rows`` (no model scores)."""
    inp = AU.load_inputs(archive)
    S_in, games = inp["S"], inp["games"]
    game_by_sid: dict[str, O.Game] = {}
    know_by_sid: dict[str, B.Know] = {}
    for r in hcx_rows:
        gid, t, sid = r["game"], int(r["t"]), r["sid"]
        G = games[gid]
        verb = G.kind if G.kind in O.TRANSFORM_APPLIANCE else None
        hist = S_in[gid][t]["history_text"]
        hs = O.replay_history(G, hist, verb)
        acts = [a[0] for a in r["actions"]]
        know_by_sid[sid] = B.know_of(G, hs, acts)
        game_by_sid[sid] = G
    return game_by_sid, know_by_sid


def classify_hcx_actions(d: A.Data, game_by_sid: dict[str, O.Game], know_by_sid: dict[str, B.Know]) -> np.ndarray:
    """Return integer index into ``DS_CLASSES`` for every action in HCX ``Data``."""
    cls_to_i = {c: i for i, c in enumerate(DS_CLASSES)}
    out = np.empty(len(d.keys), dtype=int)
    for idx, (sid, act) in enumerate(d.keys):
        cls, _sub, _ex = AU.classify(game_by_sid[sid], know_by_sid[sid], act)
        out[idx] = cls_to_i[cls]
    return out


# ------------------------------------------------------------------------------------------------ Analysis 1: HCX Pathway A


def hcx_oof_recalibration(
    d: A.Data,
    aware: np.ndarray,
    blind: np.ndarray,
    tau: float,
    folds: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    """Out-of-fold game-CV recalibrations of aware scores onto blind's scale/operating point (NEVER in-sample).

    For each method returns ``{"score": L_recal, "accept": bool_mask_at_tau}`` on all actions of ``d``.
    """
    act_fold = folds[d.gs[d.st]]
    K = int(folds.max()) + 1
    nonuseful = ~d.useful

    L_mean = np.full_like(aware, np.nan)
    L_qmap = np.full_like(aware, np.nan)
    L_ols = np.full_like(aware, np.nan)
    L_platt = np.full_like(aware, np.nan)
    L_iso = np.full_like(aware, np.nan)
    L_match_all = np.full_like(aware, np.nan)
    L_match_nu = np.full_like(aware, np.nan)

    acc_match_all = np.zeros(len(aware), dtype=bool)
    acc_match_nu = np.zeros(len(aware), dtype=bool)
    tau_match_all_folds: list[float] = []
    tau_match_nu_folds: list[float] = []
    mean_shift_folds: list[float] = []

    fin = np.isfinite(aware) & np.isfinite(blind)
    for f in range(K):
        tr = (act_fold != f) & fin
        te = (act_fold == f) & fin
        a_tr, b_tr = aware[tr], blind[tr]
        a_te = aware[te]

        # 1. Mean-shift removed on all actions
        mu_shift = float(np.mean(a_tr - b_tr))
        mean_shift_folds.append(mu_shift)
        L_mean[te] = a_te - mu_shift

        # 2. Matched acceptance rate on all actions at blind's tau
        rate_all = float(np.mean(b_tr > tau))
        t_all = threshold_for_rate(a_tr, rate_all, conservative=False)
        tau_match_all_folds.append(t_all)
        acc_match_all[te] = a_te > t_all
        L_match_all[te] = a_te - (t_all - tau)

        # 3. Matched acceptance rate on NON-USEFUL actions at blind's tau
        tr_nu = tr & nonuseful
        rate_nu = float(np.mean(blind[tr_nu] > tau))
        t_nu = threshold_for_rate(aware[tr_nu], rate_nu, conservative=False)
        tau_match_nu_folds.append(t_nu)
        acc_match_nu[te] = a_te > t_nu
        L_match_nu[te] = a_te - (t_nu - tau)

        # 4. Full quantile-to-quantile map aware -> blind
        L_qmap[te] = quantile_map_apply(a_tr, b_tr, a_te)

        # 5. Affine OLS (temperature + intercept on log-odds scale)
        slope_ols, ic_ols = fit_affine_ols(a_tr, b_tr)
        L_ols[te] = slope_ols * a_te + ic_ols

        # 6. Soft-label Platt scaling matching blind probabilities
        slope_p, ic_p = fit_platt(a_tr, sigmoid(b_tr))
        L_platt[te] = slope_p * a_te + ic_p

        # 7. PAVA isotonic regression mapping aware -> blind
        knots = fit_pava(a_tr, b_tr)
        L_iso[te] = predict_pava(knots, a_te)

    return {
        "mean_shift_all": {"score": L_mean, "accept": L_mean > tau, "fold_params": mean_shift_folds},
        "matched_accept_all": {"score": L_match_all, "accept": acc_match_all, "fold_params": tau_match_all_folds},
        "matched_accept_nonuseful": {"score": L_match_nu, "accept": acc_match_nu, "fold_params": tau_match_nu_folds},
        "quantile_map_all": {"score": L_qmap, "accept": L_qmap > tau},
        "affine_ols_to_blind": {"score": L_ols, "accept": L_ols > tau},
        "platt_to_blind": {"score": L_platt, "accept": L_platt > tau},
        "isotonic_to_blind": {"score": L_iso, "accept": L_iso > tau},
    }


def topk_useful_metrics(
    d: A.Data,
    L_aware: np.ndarray,
    L_blind: np.ndarray,
    useful_mask: np.ndarray,
    W: np.ndarray,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Per-state top-k hit rate (>=1 useful in top-k) and recall@k (fraction of state's useful actions in top-k)."""
    K_states = len(d.sids)
    out: dict[str, Any] = {}
    for k in ks:
        hit_a = np.full(K_states, np.nan)
        hit_b = np.full(K_states, np.nan)
        rec_a = np.full(K_states, np.nan)
        rec_b = np.full(K_states, np.nan)
        for s in range(K_states):
            lo, hi = int(d.ptr[s]), int(d.ptr[s + 1])
            u = useful_mask[lo:hi]
            nu = int(u.sum())
            if nu == 0:
                continue
            la, lb, tie = L_aware[lo:hi], L_blind[lo:hi], d.tie[lo:hi]
            if not (np.isfinite(la).all() and np.isfinite(lb).all()):
                continue
            kk = min(k, hi - lo)
            # Sort descending by score, breaking ties by descending fixed hash tie
            oa = np.lexsort((-tie, -la))[:kk]
            ob = np.lexsort((-tie, -lb))[:kk]
            ca, cb = int(u[oa].sum()), int(u[ob].sum())
            hit_a[s], hit_b[s] = float(ca > 0), float(cb > 0)
            rec_a[s], rec_b[s] = ca / nu, cb / nu
        ok = np.isfinite(hit_a) & np.isfinite(hit_b)
        out[f"top{k}"] = {
            "hit_blind": float(hit_b[ok].mean()),
            "hit_aware": float(hit_a[ok].mean()),
            "hit_diff": A.cluster((hit_a - hit_b)[ok], d.gs[ok], W, None),
            "recall_blind": float(rec_b[ok].mean()),
            "recall_aware": float(rec_a[ok].mean()),
            "recall_diff": A.cluster((rec_a - rec_b)[ok], d.gs[ok], W, None),
        }
    return out


def analyse_hcx_pathway_a(
    d: A.Data,
    ds_cls: np.ndarray,
    aware: np.ndarray,
    blind: np.ndarray,
    swapped: np.ndarray,
    swap_use: np.ndarray,
    tau: float,
    model: str,
) -> dict[str, Any]:
    """Full post hoc Pathway A analysis on HCX's 77,112 working actions for one model."""
    W = H.boot_weights(d.games, B_BOOT, SEED)
    folds = cv_game_folds(d.games, CV_FOLDS, SEED)
    shift = aware - blind
    dp = sigmoid(aware) - sigmoid(blind)
    go_role = d.role == A.ROLES.index("GO")
    u_nongoal = d.useful & ~go_role
    u_all = d.useful
    ok_sw = swap_use & np.isfinite(aware) & np.isfinite(blind) & np.isfinite(swapped)

    # 1. Splits by phase, DS action class, and room
    def _state_shift(mask: np.ndarray, state_keep: np.ndarray | None = None) -> dict[str, Any]:
        v_n = A.state_means(d, shift, mask)
        v_p = A.state_means(d, dp, mask)
        v_acc = A.state_means(d, (aware > tau).astype(float) - (blind > tau).astype(float), mask)
        v_ab = A.state_means(d, (blind > tau).astype(float), mask)
        v_aa = A.state_means(d, (aware > tau).astype(float), mask)
        k = np.isfinite(v_n)
        if state_keep is not None:
            k &= state_keep
        if not k.any():
            return {"n_states": 0, "n_actions": int(mask.sum())}
        return {
            "n_states": int(k.sum()),
            "n_actions": int((mask & (k[d.st])).sum()),
            "shift_nats": A.cluster(v_n[k], d.gs[k], W, None),
            "shift_prob_pts": A.cluster(100.0 * v_p[k], d.gs[k], W, None),
            "accept_blind_tau": float(v_ab[k].mean()),
            "accept_aware_tau": float(v_aa[k].mean()),
            "accept_diff_tau_pts": A.cluster(100.0 * v_acc[k], d.gs[k], W, None),
        }

    by_phase = {}
    for pname, smask in (("all", np.ones(len(d.sids), bool)), ("search", d.search), ("post_sighting", ~d.search)):
        by_phase[pname] = {
            "useful_nongoal": _state_shift(u_nongoal, smask),
            "useful_all": _state_shift(u_all, smask),
            "nonuseful": _state_shift(~u_all, smask),
            "all_actions": _state_shift(np.ones(len(shift), bool), smask),
        }

    by_class = {}
    for ci, cname in enumerate(DS_CLASSES):
        cm = ds_cls == ci
        # Action-level shift + state-level shift + swapped decomposition (ref: blind / swapped)
        sw_m = cm & ok_sw
        by_class[cname] = {
            "all_in_class": _state_shift(cm),
            "all_in_class_action_weighted": {
                "shift_nats": cluster_action_mean(shift[cm], d.gs[d.st[cm]], W),
                "shift_prob_pts": cluster_action_mean(100.0 * dp[cm], d.gs[d.st[cm]], W),
                "mean_p_blind": float(sigmoid(blind[cm]).mean()) if cm.any() else math.nan,
                "mean_p_aware": float(sigmoid(aware[cm]).mean()) if cm.any() else math.nan,
            },
            "useful_in_class": _state_shift(cm & u_all),
            "nonuseful_in_class": _state_shift(cm & ~u_all),
            "source_split_on_swap_subset": {
                "n_actions": int(sw_m.sum()),
                "total_aware_minus_blind_ref_blind": cluster_action_mean(
                    (aware - blind)[sw_m], d.gs[d.st[sw_m]], W
                ),
                "any_task_swapped_minus_blind_ref_blind": cluster_action_mean(
                    (swapped - blind)[sw_m], d.gs[d.st[sw_m]], W
                ),
                "this_object_aware_minus_swapped_ref_swapped": cluster_action_mean(
                    (aware - swapped)[sw_m], d.gs[d.st[sw_m]], W
                ),
            },
        }

    # 2. Out-of-fold game-CV recalibration
    recal = hcx_oof_recalibration(d, aware, blind, tau, folds)
    uncal_acc_u = A.state_means(d, (aware > tau).astype(float) - (blind > tau).astype(float), u_nongoal)
    uncal_acc_ua = A.state_means(d, (aware > tau).astype(float) - (blind > tau).astype(float), u_all)
    uncal_acc_nu = A.state_means(d, (aware > tau).astype(float) - (blind > tau).astype(float), ~u_all)
    uncal_k = np.isfinite(uncal_acc_u)
    uncal_kua = np.isfinite(uncal_acc_ua)
    uncal_knu = np.isfinite(uncal_acc_nu)
    uncal_diff_pts = float(100.0 * uncal_acc_u[uncal_k].mean())

    recal_report: dict[str, Any] = {
        "cv_folds": CV_FOLDS,
        "fixed_tau": float(tau),
        "uncalibrated": {
            "useful_nongoal_accept_blind": float(A.state_means(d, (blind > tau).astype(float), u_nongoal)[uncal_k].mean()),
            "useful_nongoal_accept_aware": float(A.state_means(d, (aware > tau).astype(float), u_nongoal)[uncal_k].mean()),
            "useful_nongoal_diff_pts": A.cluster(100.0 * uncal_acc_u[uncal_k], d.gs[uncal_k], W, None),
            "useful_all_diff_pts": A.cluster(100.0 * uncal_acc_ua[uncal_kua], d.gs[uncal_kua], W, None),
            "nonuseful_diff_pts": A.cluster(100.0 * uncal_acc_nu[uncal_knu], d.gs[uncal_knu], W, None),
            "all_actions_accept_blind": float((blind > tau).mean()),
            "all_actions_accept_aware": float((aware > tau).mean()),
        },
        "methods": {},
    }

    # Blind planner baselines for comparison
    pk_veto_b = A.choose_veto(d, blind, tau)
    pk_ec_b = A.choose_expected_cost(d, blind)
    pk_top1_b = A.choose_highest(d, blind)
    pk_veto_a = A.choose_veto(d, aware, tau)
    pk_ec_a = A.choose_expected_cost(d, aware)
    pk_top1_a = A.choose_highest(d, aware)

    belief_reg = d.best - d.gain
    fi_reg = d.reg

    for mname, mobj in recal.items():
        acc_m = mobj["accept"]
        L_m = mobj["score"]
        sm_u = A.state_means(d, acc_m.astype(float) - (blind > tau).astype(float), u_nongoal)
        sm_ua = A.state_means(d, acc_m.astype(float) - (blind > tau).astype(float), u_all)
        sm_nu = A.state_means(d, acc_m.astype(float) - (blind > tau).astype(float), ~u_all)
        ku, kua, knu = np.isfinite(sm_u), np.isfinite(sm_ua), np.isfinite(sm_nu)
        diff_pts = float(100.0 * sm_u[ku].mean())
        rem_share = (diff_pts / uncal_diff_pts) if abs(uncal_diff_pts) > 1e-6 else None

        pk_veto_m = A.choose_veto(d, L_m, tau)
        pk_ec_m = A.choose_expected_cost(d, L_m)
        recal_report["methods"][mname] = {
            "useful_nongoal_accept_recal": float(A.state_means(d, acc_m.astype(float), u_nongoal)[ku].mean()),
            "useful_nongoal_accept_blind": float(A.state_means(d, (blind > tau).astype(float), u_nongoal)[ku].mean()),
            "useful_nongoal_diff_pts": A.cluster(100.0 * sm_u[ku], d.gs[ku], W, None),
            "share_of_uncalibrated_diff_remaining": rem_share,
            "useful_all_diff_pts": A.cluster(100.0 * sm_ua[kua], d.gs[kua], W, None),
            "nonuseful_accept_recal": float(A.state_means(d, acc_m.astype(float), ~u_all)[knu].mean()),
            "nonuseful_accept_blind": float(A.state_means(d, (blind > tau).astype(float), ~u_all)[knu].mean()),
            "nonuseful_diff_pts": A.cluster(100.0 * sm_nu[knu], d.gs[knu], W, None),
            "all_actions_accept_recal": float(acc_m.mean()),
            "all_actions_accept_blind": float((blind > tau).mean()),
            "veto_belief_regret_vs_blind": boot_game_mean(
                A.regret_per_game(d, pk_veto_m) - A.regret_per_game(d, pk_veto_b), W
            ),
            "veto_fullinfo_regret_vs_blind": boot_game_mean(
                A.regret_per_game(d, pk_veto_m, True) - A.regret_per_game(d, pk_veto_b, True), W
            ),
            "expected_cost_belief_regret_vs_blind": boot_game_mean(
                A.regret_per_game(d, pk_ec_m) - A.regret_per_game(d, pk_ec_b), W
            ),
            "expected_cost_fullinfo_regret_vs_blind": boot_game_mean(
                A.regret_per_game(d, pk_ec_m, True) - A.regret_per_game(d, pk_ec_b, True), W
            ),
        }
        if "fold_params" in mobj:
            recal_report["methods"][mname]["fold_params"] = [round(x, 6) for x in mobj["fold_params"]]

    # By room (including uncalibrated and recalibrated D2!)
    by_room = {}
    room_of_state = d.rooms[d.gs]
    rk_a, rk_b = A.rank_share(d, aware), A.rank_share(d, blind)
    acc_ma = recal["matched_accept_all"]["accept"]
    acc_nu = recal["matched_accept_nonuseful"]["accept"]
    for rm in sorted(set(d.rooms)):
        if not rm:
            continue
        rmask = room_of_state == rm
        rec = _state_shift(u_nongoal, rmask)
        kr = np.isfinite(rk_a) & np.isfinite(rk_b) & rmask
        rec["D1_rank_diff_pts"] = A.cluster(100.0 * (rk_a - rk_b)[kr], d.gs[kr], W, None)
        for tag, ac in (("matched_accept_all", acc_ma), ("matched_accept_nonuseful", acc_nu)):
            sm = A.state_means(d, ac.astype(float) - (blind > tau).astype(float), u_nongoal)
            km = np.isfinite(sm) & rmask
            rec[f"D2_{tag}_diff_pts"] = A.cluster(100.0 * sm[km], d.gs[km], W, None)
        by_room[rm] = rec

    # 3. Ranking & threshold-independent policies
    # Within-state AUROC & AUPRC
    ws_auc_a_ng, ws_ap_a_ng = within_state_auroc_auprc(d.ptr, aware, u_nongoal, ~u_all)
    ws_auc_b_ng, ws_ap_b_ng = within_state_auroc_auprc(d.ptr, blind, u_nongoal, ~u_all)
    ws_auc_a_all, ws_ap_a_all = within_state_auroc_auprc(d.ptr, aware, u_all, ~u_all)
    ws_auc_b_all, ws_ap_b_all = within_state_auroc_auprc(d.ptr, blind, u_all, ~u_all)

    def _ws_pair(va: np.ndarray, vb: np.ndarray) -> dict[str, Any]:
        k = np.isfinite(va) & np.isfinite(vb)
        return {
            "n_states": int(k.sum()),
            "blind": float(vb[k].mean()),
            "aware": float(va[k].mean()),
            "aware_minus_blind": A.cluster((va - vb)[k], d.gs[k], W, None),
        }

    # Swapped planner comparison on states where every action has swapped score (swap_use & finite)
    sw_complete_state = np.bincount(d.st[~ok_sw], minlength=len(d.sids)) == 0
    d_sw, m_sw = A.subset(d, sw_complete_state)
    sw_game_ids = sorted(set(int(g) for g in d_sw.gs)) if sw_complete_state.any() else []
    swap_planners: dict[str, Any] = {
        "n_complete_swap_states": int(sw_complete_state.sum()),
        "n_complete_swap_games": len(sw_game_ids),
    }
    if sw_complete_state.any():
        sw_g_arr = np.array(sw_game_ids, dtype=int)
        W_sw = H.boot_weights([d_sw.games[i] for i in sw_game_ids], B_BOOT, SEED)
        for rname, fn in (
            ("highest_score", lambda L: A.choose_highest(d_sw, L)),
            ("expected_cost", lambda L: A.choose_expected_cost(d_sw, L)),
            ("veto_common", lambda L: A.choose_veto(d_sw, L, tau)),
        ):
            pa_s = fn(aware[m_sw])
            pb_s = fn(blind[m_sw])
            ps_s = fn(swapped[m_sw])
            rb_b = A.regret_per_game(d_sw, pb_s)[sw_g_arr]
            rs_b = A.regret_per_game(d_sw, ps_s)[sw_g_arr]
            ra_b = A.regret_per_game(d_sw, pa_s)[sw_g_arr]
            rb_f = A.regret_per_game(d_sw, pb_s, True)[sw_g_arr]
            rs_f = A.regret_per_game(d_sw, ps_s, True)[sw_g_arr]
            ra_f = A.regret_per_game(d_sw, pa_s, True)[sw_g_arr]
            swap_planners[rname] = {
                "belief_regret_per_episode": {
                    "blind": float(rb_b.mean()),
                    "swapped": float(rs_b.mean()),
                    "aware": float(ra_b.mean()),
                    "aware_minus_blind_ref_blind": boot_game_mean(ra_b - rb_b, W_sw),
                    "any_task_swapped_minus_blind_ref_blind": boot_game_mean(rs_b - rb_b, W_sw),
                    "this_object_aware_minus_swapped_ref_swapped": boot_game_mean(ra_b - rs_b, W_sw),
                },
                "fullinfo_regret_per_episode": {
                    "blind": float(rb_f.mean()),
                    "swapped": float(rs_f.mean()),
                    "aware": float(ra_f.mean()),
                    "aware_minus_blind_ref_blind": boot_game_mean(ra_f - rb_f, W_sw),
                    "any_task_swapped_minus_blind_ref_blind": boot_game_mean(rs_f - rb_f, W_sw),
                    "this_object_aware_minus_swapped_ref_swapped": boot_game_mean(ra_f - rs_f, W_sw),
                },
            }

    ranking_and_policies = {
        "top_k_useful_nongoal": topk_useful_metrics(d, aware, blind, u_nongoal, W),
        "top_k_useful_all": topk_useful_metrics(d, aware, blind, u_all, W),
        "within_state_discrimination": {
            "useful_nongoal_vs_nonuseful": {
                "auroc": _ws_pair(ws_auc_a_ng, ws_auc_b_ng),
                "auprc": _ws_pair(ws_ap_a_ng, ws_ap_b_ng),
            },
            "useful_all_vs_nonuseful": {
                "auroc": _ws_pair(ws_auc_a_all, ws_auc_b_all),
                "auprc": _ws_pair(ws_ap_a_all, ws_ap_b_all),
            },
        },
        "pooled_discrimination_caveat_situation_recognition": {
            "useful_nongoal_vs_nonuseful": pooled_auroc_auprc_boot(
                aware[u_nongoal | ~u_all],
                blind[u_nongoal | ~u_all],
                u_nongoal[u_nongoal | ~u_all],
                d.gs[d.st[u_nongoal | ~u_all]],
                W,
            ),
            "useful_all_vs_nonuseful": pooled_auroc_auprc_boot(aware, blind, u_all, d.gs[d.st], W),
        },
        "planners_all_states": {
            "highest_score": {
                "belief_regret_blind": float(A.regret_per_game(d, pk_top1_b).mean()),
                "belief_regret_aware": float(A.regret_per_game(d, pk_top1_a).mean()),
                "belief_regret_diff": boot_game_mean(
                    A.regret_per_game(d, pk_top1_a) - A.regret_per_game(d, pk_top1_b), W
                ),
                "fullinfo_regret_blind": float(A.regret_per_game(d, pk_top1_b, True).mean()),
                "fullinfo_regret_aware": float(A.regret_per_game(d, pk_top1_a, True).mean()),
                "fullinfo_regret_diff": boot_game_mean(
                    A.regret_per_game(d, pk_top1_a, True) - A.regret_per_game(d, pk_top1_b, True), W
                ),
            },
            "expected_cost": {
                "belief_regret_blind": float(A.regret_per_game(d, pk_ec_b).mean()),
                "belief_regret_aware": float(A.regret_per_game(d, pk_ec_a).mean()),
                "belief_regret_diff": boot_game_mean(A.regret_per_game(d, pk_ec_a) - A.regret_per_game(d, pk_ec_b), W),
                "fullinfo_regret_blind": float(A.regret_per_game(d, pk_ec_b, True).mean()),
                "fullinfo_regret_aware": float(A.regret_per_game(d, pk_ec_a, True).mean()),
                "fullinfo_regret_diff": boot_game_mean(
                    A.regret_per_game(d, pk_ec_a, True) - A.regret_per_game(d, pk_ec_b, True), W
                ),
            },
            "veto_common": {
                "belief_regret_blind": float(A.regret_per_game(d, pk_veto_b).mean()),
                "belief_regret_aware": float(A.regret_per_game(d, pk_veto_a).mean()),
                "belief_regret_diff": boot_game_mean(
                    A.regret_per_game(d, pk_veto_a) - A.regret_per_game(d, pk_veto_b), W
                ),
                "fullinfo_regret_blind": float(A.regret_per_game(d, pk_veto_b, True).mean()),
                "fullinfo_regret_aware": float(A.regret_per_game(d, pk_veto_a, True).mean()),
                "fullinfo_regret_diff": boot_game_mean(
                    A.regret_per_game(d, pk_veto_a, True) - A.regret_per_game(d, pk_veto_b, True), W
                ),
            },
        },
        "planners_complete_swap_states": swap_planners,
    }

    # 4. Explicit beneficial & harmful decision reversals across policies
    reversals: dict[str, Any] = {}
    policy_pairs = [
        ("veto_common", pk_veto_a, pk_veto_b),
        ("veto_matched_accept_all", A.choose_veto(d, recal["matched_accept_all"]["score"], tau), pk_veto_b),
        ("veto_matched_accept_nonuseful", A.choose_veto(d, recal["matched_accept_nonuseful"]["score"], tau), pk_veto_b),
        ("veto_quantile_map_all", A.choose_veto(d, recal["quantile_map_all"]["score"], tau), pk_veto_b),
        ("expected_cost", pk_ec_a, pk_ec_b),
        ("expected_cost_quantile_map_all", A.choose_expected_cost(d, recal["quantile_map_all"]["score"]), pk_ec_b),
        ("highest_score", pk_top1_a, pk_top1_b),
    ]
    for pname, pa, pb in policy_pairs:
        reversals[pname] = {
            "belief_regret": reversal_summary(pa, pb, belief_reg[pa], belief_reg[pb], d.gs, W),
            "fullinfo_regret": reversal_summary(pa, pb, fi_reg[pa], fi_reg[pb], d.gs, W),
        }

    return {
        "model": model,
        "status": "post_hoc",
        "reference": "blind",
        "n_states": len(d.sids),
        "n_actions": len(d.keys),
        "n_games": len(d.games),
        "fixed_tau": float(tau),
        "by_phase": by_phase,
        "by_action_class": by_class,
        "by_room": by_room,
        "oof_recalibration": recal_report,
        "ranking_and_policies": ranking_and_policies,
        "reversals": reversals,
    }


# ------------------------------------------------------------------------------------------------ Analysis 3: Pathway C


def analyse_hcx_pathway_c(
    d: A.Data,
    ds_cls: np.ndarray,
    aware: np.ndarray,
    blind: np.ndarray,
    swapped: np.ndarray,
    swap_use: np.ndarray,
    model: str,
) -> dict[str, Any]:
    """Pathway C diagnostic on HCX complete action sets: score(info) - score(commit / non_info / revisit)."""
    W = H.boot_weights(d.games, B_BOOT, SEED)
    cls_i = {c: i for i, c in enumerate(DS_CLASSES)}
    m_info = ds_cls == cls_i["info"]
    m_revisit = ds_cls == cls_i["revisit"]
    m_goal = ds_cls == cls_i["goal"]
    m_prereq_tt = (ds_cls == cls_i["prereq"]) | (ds_cls == cls_i["target_tool"])
    m_commit = m_goal | m_prereq_tt
    m_noninfo = ~m_info
    ok_sw = swap_use & np.isfinite(aware) & np.isfinite(blind) & np.isfinite(swapped)

    # Identify states where best info gain strictly exceeds best commit gain (and vice versa)
    K = len(d.sids)
    max_info_gain = np.full(K, -np.inf)
    max_commit_gain = np.full(K, -np.inf)
    for s in range(K):
        lo, hi = int(d.ptr[s]), int(d.ptr[s + 1])
        gi = d.gain[lo:hi][m_info[lo:hi]]
        gc = d.gain[lo:hi][m_commit[lo:hi]]
        if len(gi):
            max_info_gain[s] = float(gi.max())
        if len(gc):
            max_commit_gain[s] = float(gc.max())
    both_ic = np.isfinite(max_info_gain) & np.isfinite(max_commit_gain)
    info_better = both_ic & (max_info_gain > max_commit_gain + 0.05)
    commit_better = both_ic & (max_commit_gain > max_info_gain + 0.05)

    shift = aware - blind
    dp = sigmoid(aware) - sigmoid(blind)

    def _contrast(a_mask: np.ndarray, b_mask: np.ndarray, state_keep: np.ndarray | None = None) -> dict[str, Any]:
        sel = np.ones(len(shift), bool) if state_keep is None else state_keep[d.st]
        v_n, g_n = A.within(d, shift, a_mask & sel, b_mask & sel)
        v_p, g_p = A.within(d, 100.0 * dp, a_mask & sel, b_mask & sel)
        vb_n, _ = A.within(d, blind, a_mask & sel, b_mask & sel)
        va_n, _ = A.within(d, aware, a_mask & sel, b_mask & sel)
        res: dict[str, Any] = {
            "n_states": int(len(v_n)),
            "blind_gap_nats": float(vb_n.mean()) if len(vb_n) else math.nan,
            "aware_gap_nats": float(va_n.mean()) if len(va_n) else math.nan,
            "shift_nats_aware_minus_blind_ref_blind": A.cluster(v_n, g_n, W, None) if len(v_n) else {"n_states": 0},
            "shift_prob_pts_aware_minus_blind_ref_blind": A.cluster(v_p, g_p, W, None) if len(v_p) else {"n_states": 0},
        }
        # Swapped decomposition on ok_sw
        sw_sel = sel & ok_sw
        sw_parts = {}
        for pname, arr, ref in (
            ("total_aware_minus_blind", aware - blind, "blind"),
            ("any_task_swapped_minus_blind", swapped - blind, "blind"),
            ("this_object_aware_minus_swapped", aware - swapped, "swapped"),
            ("any_task_minus_this_object", 2.0 * swapped - blind - aware, "blind_vs_swapped"),
        ):
            vs, gs = A.within(d, np.where(ok_sw, arr, np.nan), a_mask & sw_sel, b_mask & sw_sel)
            sw_parts[pname] = {
                "reference": ref,
                **(A.cluster(vs, gs, W, None) if len(vs) else {"n_states": 0}),
            }
        res["source_split_swap_subset"] = sw_parts
        return res

    contrasts = {
        "info_minus_commit_all": _contrast(m_info, m_commit),
        "info_minus_commit_search": _contrast(m_info, m_commit, d.search),
        "info_minus_commit_post_sighting": _contrast(m_info, m_commit, ~d.search),
        "info_minus_commit_where_info_strictly_better": _contrast(m_info, m_commit, info_better),
        "info_minus_commit_where_commit_strictly_better": _contrast(m_info, m_commit, commit_better),
        "info_minus_commit_nonuseful": _contrast(m_info, m_commit & ~d.useful),
        "info_minus_commit_useful": _contrast(m_info, m_commit & d.useful),
        "info_minus_goal_class": _contrast(m_info, m_goal),
        "info_minus_prereq_or_target_tool": _contrast(m_info, m_prereq_tt),
        "info_minus_non_info_all": _contrast(m_info, m_noninfo),
        "info_minus_revisit_all": _contrast(m_info, m_revisit),
        "info_minus_revisit_search": _contrast(m_info, m_revisit, d.search),
        "info_minus_revisit_post_sighting": _contrast(m_info, m_revisit, ~d.search),
    }
    return {
        "model": model,
        "status": "post_hoc",
        "reference": "blind (with swapped-minus-blind [ref: blind] and aware-minus-swapped [ref: swapped])",
        "contrasts": contrasts,
    }


# ------------------------------------------------------------------------------------------------ Analysis 2: Stage 1b 7-model net cost


def load_stage1b_joined(
    archive: Path,
    hcx_rows: list[dict],
    game_by_sid: dict[str, O.Game],
    know_by_sid: dict[str, B.Know],
    states_file: Path = ST.STATES_FILE,
) -> dict[str, Any]:
    """Load Stage 1b natural states (2,973 states, 6,440 candidates) joined with replay labels, oracle regret, HCX gains,
    and DS action classes."""
    st_rows = ST.load(states_file, (ST.WITHLIST,))
    inp = AU.load_inputs(archive)
    L_in, games_map = inp["L"], inp["games"]

    # Map HCX state info and action gains
    hcx_state: dict[str, dict] = {}
    hcx_act: dict[tuple[str, str], tuple[str, int, float]] = {}
    for r in hcx_rows:
        hcx_state[r["sid"]] = r
        finite_g = [a[3] for a in r["actions"] if a[3] is not None and math.isfinite(a[3])]
        best_g = max(finite_g) if (finite_g and not r["blocked"] and r["value"] is not None) else None
        hcx_state[r["sid"]]["_best_gain"] = best_g
        for act, role, fi_reg, gain, _ar in r["actions"]:
            hcx_act[(r["sid"], act)] = (role, int(fi_reg), float(gain))

    games = sorted({s["game_id"] for s in st_rows})
    gi = {g: i for i, g in enumerate(games)}
    cls_to_i = {c: i for i, c in enumerate(DS_CLASSES)}

    states_out: list[dict[str, Any]] = []
    # Also flat candidate arrays for vectorized stats
    c_sid: list[str] = []
    c_act: list[str] = []
    c_state_idx: list[int] = []
    c_game_idx: list[int] = []
    c_works: list[bool] = []
    c_goal: list[bool] = []
    c_sfg: list[bool] = []
    c_search: list[bool] = []
    c_cls: list[int] = []
    c_gain: list[float] = []
    c_best_gain: list[float] = []
    c_useful_belief: list[bool] = []
    c_has_belief: list[bool] = []
    c_fi_reg: list[float] = []
    c_useful_fi: list[bool] = []
    c_n_cands_in_state: list[int] = []

    ptr = [0]
    state_games: list[int] = []
    state_search: list[bool] = []
    state_has_belief: list[bool] = []
    state_sids: list[str] = []

    for s_idx, s in enumerate(st_rows):
        sid, gid, t = s["sid"], s["game_id"], int(s["t"])
        g_i = gi[gid]
        hr = hcx_state[sid]
        srch = bool(hr["search"])
        best_g = hr["_best_gain"]
        has_bel = best_g is not None and not hr["blocked"]

        G = game_by_sid[sid]
        k = know_by_sid[sid]
        verb = G.kind if G.kind in O.TRANSFORM_APPLIANCE else None
        lab_rec = L_in[gid][t]
        hs = O.replay_history(G, lab_rec["history_text"], verb)
        lab_by_act = {c["action"]: c for c in lab_rec["candidates"]}
        from wf.decisionsim_agent import normalize_action

        lab_by_norm = {normalize_action(a): c for a, c in lab_by_act.items()}

        cand_list = []
        n_c = len(s["cands"])
        for c in s["cands"]:
            act = c["action"]
            works = bool(c["works"])
            goal = bool(c["goal"])
            sfg = bool(D.is_sfg(c))
            cls_name, _sub, _ex = AU.classify(G, k, act)
            cls_idx = cls_to_i[cls_name]

            # Full-info oracle regret
            lc = lab_by_act.get(act) or lab_by_norm.get(normalize_action(act))
            if lc is not None:
                reg_d = O.action_regret(G, hs, act, lc.get("true_obs") or O.NOTHING, bool(lc.get("won")), verb)
                fi_r = float(reg_d["regret"]) if reg_d["regret"] is not None else (0.0 if works else 1.0)
            else:
                fi_r = 0.0 if works else 1.0
            u_fi = bool(works and fi_r == 0.0)

            # Belief gain & belief usefulness
            if not has_bel:
                gain = math.nan
                u_bel = False
            elif not works:
                # Failing action leaves hidden state unchanged -> E[V(after)] = V(now) -> gain = 0.0
                gain = 0.0
                u_bel = False
            elif (sid, act) in hcx_act:
                gain = hcx_act[(sid, act)][2]
                u_bel = bool(gain >= best_g - A.TIE)
            else:
                # Working action excluded from HCX table (the 7 "help" actions): no-op, gain = 0.0
                gain = 0.0
                u_bel = False

            cand_list.append({
                "action": act,
                "works": works,
                "goal": goal,
                "sfg": sfg,
                "cls": cls_name,
                "gain": gain,
                "best_gain": float(best_g) if has_bel else math.nan,
                "useful_belief": u_bel,
                "fi_reg": fi_r,
                "useful_fi": u_fi,
            })
            c_sid.append(sid)
            c_act.append(act)
            c_state_idx.append(s_idx)
            c_game_idx.append(g_i)
            c_works.append(works)
            c_goal.append(goal)
            c_sfg.append(sfg)
            c_search.append(srch)
            c_cls.append(cls_idx)
            c_gain.append(gain)
            c_best_gain.append(float(best_g) if has_bel else math.nan)
            c_useful_belief.append(u_bel)
            c_has_belief.append(has_bel)
            c_fi_reg.append(fi_r)
            c_useful_fi.append(u_fi)
            c_n_cands_in_state.append(n_c)

        states_out.append({
            "sid": sid,
            "game": gid,
            "game_idx": g_i,
            "t": t,
            "search": srch,
            "has_belief": has_bel,
            "best_gain": float(best_g) if has_bel else math.nan,
            "cands": cand_list,
        })
        ptr.append(len(c_sid))
        state_games.append(g_i)
        state_search.append(srch)
        state_has_belief.append(has_bel)
        state_sids.append(sid)

    return {
        "games": games,
        "states": states_out,
        "state_sids": state_sids,
        "state_games": np.array(state_games, int),
        "state_search": np.array(state_search, bool),
        "state_has_belief": np.array(state_has_belief, bool),
        "ptr": np.array(ptr, int),
        "sid": c_sid,
        "action": c_act,
        "st": np.array(c_state_idx, int),
        "gs": np.array(c_game_idx, int),
        "works": np.array(c_works, bool),
        "goal": np.array(c_goal, bool),
        "sfg": np.array(c_sfg, bool),
        "search": np.array(c_search, bool),
        "cls": np.array(c_cls, int),
        "gain": np.array(c_gain, float),
        "best_gain": np.array(c_best_gain, float),
        "useful_belief": np.array(c_useful_belief, bool),
        "has_belief": np.array(c_has_belief, bool),
        "fi_reg": np.array(c_fi_reg, float),
        "useful_fi": np.array(c_useful_fi, bool),
        "n_cands_in_state": np.array(c_n_cands_in_state, int),
    }


def extract_model_stage1b_arrays(
    s1b: dict[str, Any],
    scores_dict: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align ``(aware, blind, swapped)`` arrays to ``s1b`` candidate order."""
    n = len(s1b["sid"])
    aw = np.full(n, np.nan)
    bl = np.full(n, np.nan)
    sw = np.full(n, np.nan)
    for i, (sid, act) in enumerate(zip(s1b["sid"], s1b["action"])):
        d = scores_dict.get(sid, {}).get(act, {})
        if d.get("aware") is not None:
            aw[i] = float(d["aware"])
        if d.get("blind") is not None:
            bl[i] = float(d["blind"])
        if d.get("swapped") is not None:
            sw[i] = float(d["swapped"])
    return aw, bl, sw


def _choose_s1b_pv(ptr: np.ndarray, scores: np.ndarray, thr_per_item: np.ndarray) -> np.ndarray:
    """Stage 1b priority rule (propose-verify with fallback to greedy index 0)."""
    K = len(ptr) - 1
    picks = np.empty(K, dtype=int)
    for s in range(K):
        lo, hi = int(ptr[s]), int(ptr[s + 1])
        if hi - lo == 1:
            picks[s] = lo
            continue
        chosen = lo
        for i in range(lo, hi):
            if np.isfinite(scores[i]) and scores[i] > thr_per_item[i]:
                chosen = i
                break
        picks[s] = chosen
    return picks


def _choose_s1b_argmax(ptr: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Argmax rule over Stage 1b candidates (ties broken by policy order, matching natcons/decision.py)."""
    K = len(ptr) - 1
    picks = np.empty(K, dtype=int)
    for s in range(K):
        lo, hi = int(ptr[s]), int(ptr[s + 1])
        if hi - lo == 1:
            picks[s] = lo
            continue
        best_v = -math.inf
        best_i = lo
        for i in range(lo, hi):
            v = scores[i] if np.isfinite(scores[i]) else -math.inf
            if v > best_v:
                best_v = v
                best_i = i
        picks[s] = best_i
    return picks


def _choose_s1b_veto_gain(
    ptr: np.ndarray,
    scores: np.ndarray,
    thr_per_item: np.ndarray,
    gain: np.ndarray,
) -> np.ndarray:
    """Threshold-gain rule: among accepted candidates (L > tau), pick highest belief gain (ties by policy order);
    if none accepted, pick highest-scored candidate (ties by policy order)."""
    K = len(ptr) - 1
    picks = np.empty(K, dtype=int)
    for s in range(K):
        lo, hi = int(ptr[s]), int(ptr[s + 1])
        if hi - lo == 1:
            picks[s] = lo
            continue
        acc = [i for i in range(lo, hi) if np.isfinite(scores[i]) and scores[i] > thr_per_item[i]]
        if acc:
            best_g = -math.inf
            best_i = acc[0]
            for i in acc:
                g = gain[i] if np.isfinite(gain[i]) else -math.inf
                if g > best_g:
                    best_g = g
                    best_i = i
            picks[s] = best_i
        else:
            best_v = -math.inf
            best_i = lo
            for i in range(lo, hi):
                v = scores[i] if np.isfinite(scores[i]) else -math.inf
                if v > best_v:
                    best_v = v
                    best_i = i
            picks[s] = best_i
    return picks


def analyse_stage1b_model(
    s1b: dict[str, Any],
    aware: np.ndarray,
    blind: np.ndarray,
    swapped: np.ndarray,
    model: str,
) -> dict[str, Any]:
    """Full post hoc net-cost, matched-FPR, calibration, reversal, and Pathway C analysis for one model on Stage 1b."""
    games = s1b["games"]
    W = H.boot_weights(games, B_BOOT, SEED)
    folds = cv_game_folds(games, CV_FOLDS, SEED)
    cand_fold = folds[s1b["gs"]]

    works = s1b["works"]
    fails = ~works
    goal = s1b["goal"]
    sfg = s1b["sfg"]
    search = s1b["search"]
    has_bel = s1b["has_belief"]
    u_bel = s1b["useful_belief"]
    u_fi = s1b["useful_fi"]

    fin_both = np.isfinite(aware) & np.isfinite(blind)
    fin_b = np.isfinite(blind)
    shift = aware - blind
    dp = sigmoid(aware) - sigmoid(blind)

    # 1. Score shifts by category x phase (aware - blind, reference: blind)
    cats = {
        "working_useful_belief": works & has_bel & u_bel,
        "working_useful_belief_nongoal": works & has_bel & u_bel & ~goal,
        "working_useful_belief_goal": works & has_bel & u_bel & goal,
        "working_nonuseful_belief": works & has_bel & ~u_bel,
        "working_useful_fullinfo": works & u_fi,
        "working_all": works,
        "failing_all": fails,
        "failing_goal": fails & goal,
        "failing_sfg": sfg,
        "failing_nongoal": fails & ~goal,
    }
    shifts_by_cat_phase: dict[str, Any] = {}
    for cname, cmask in cats.items():
        shifts_by_cat_phase[cname] = {}
        for pname, pmask in (
            ("all", np.ones(len(works), bool)),
            ("search", search),
            ("post_sighting", ~search),
        ):
            m = cmask & pmask & fin_both
            if not m.any():
                shifts_by_cat_phase[cname][pname] = {"n": 0}
                continue
            shifts_by_cat_phase[cname][pname] = {
                "n": int(m.sum()),
                "mean_L_blind": float(blind[m].mean()),
                "mean_L_aware": float(aware[m].mean()),
                "mean_p_blind": float(sigmoid(blind[m]).mean()),
                "mean_p_aware": float(sigmoid(aware[m]).mean()),
                "shift_nats": cluster_action_mean(shift[m], s1b["gs"][m], W),
                "shift_prob_pts": cluster_action_mean(100.0 * dp[m], s1b["gs"][m], W),
            }

    # 2. Feasibility discrimination (works vs fails) & true OOF calibration (Platt + Isotonic against works)
    feas_disc = pooled_auroc_auprc_boot(aware[fin_both], blind[fin_both], works[fin_both], s1b["gs"][fin_both], W)
    ws_auc_a, ws_ap_a = within_state_auroc_auprc(s1b["ptr"], np.where(fin_both, aware, np.nan), works, fails)
    ws_auc_b, ws_ap_b = within_state_auroc_auprc(s1b["ptr"], np.where(fin_both, blind, np.nan), works, fails)
    kw = np.isfinite(ws_auc_a) & np.isfinite(ws_auc_b)
    feas_within = {
        "n_states_with_both_work_and_fail": int(kw.sum()),
        "auroc_blind": float(ws_auc_b[kw].mean()) if kw.any() else math.nan,
        "auroc_aware": float(ws_auc_a[kw].mean()) if kw.any() else math.nan,
        "auroc_diff": A.cluster((ws_auc_a - ws_auc_b)[kw], s1b["state_games"][kw], W, None) if kw.any() else {"n_states": 0},
        "auprc_blind": float(ws_ap_b[kw].mean()) if kw.any() else math.nan,
        "auprc_aware": float(ws_ap_a[kw].mean()) if kw.any() else math.nan,
        "auprc_diff": A.cluster((ws_ap_a - ws_ap_b)[kw], s1b["state_games"][kw], W, None) if kw.any() else {"n_states": 0},
    }

    # 3. Out-of-fold game-CV thresholds for matched FPR + true OOF Platt & Isotonic calibration
    tau_b_fpr10 = np.zeros(len(works))
    tau_a_fpr10 = np.zeros(len(works))
    tau_b_fpr20 = np.zeros(len(works))
    tau_a_fpr20 = np.zeros(len(works))
    tau_a_match_b0 = np.zeros(len(works))
    p_platt_b = np.full(len(works), np.nan)
    p_platt_a = np.full(len(works), np.nan)
    p_iso_b = np.full(len(works), np.nan)
    p_iso_a = np.full(len(works), np.nan)
    fold_taus = {"blind_fpr10": [], "aware_fpr10": [], "blind_fpr20": [], "aware_fpr20": [], "aware_match_b0": []}

    # Note: for threshold fitting on failing actions, restrict to fin_both so blind and aware are calibrated on the EXACT
    # same training failing candidates (and for llama/mistral, excludes the 29 1-candidate blind-only failing actions).
    for f in range(CV_FOLDS):
        tr = (cand_fold != f) & fin_both
        te = cand_fold == f
        tr_fail = tr & fails

        tb10 = threshold_for_rate(blind[tr_fail], 0.10, conservative=True)
        ta10 = threshold_for_rate(aware[tr_fail], 0.10, conservative=True)
        tb20 = threshold_for_rate(blind[tr_fail], 0.20, conservative=True)
        ta20 = threshold_for_rate(aware[tr_fail], 0.20, conservative=True)
        rate_b0 = float(np.mean(blind[tr_fail] > 0.0))
        ta_b0 = threshold_for_rate(aware[tr_fail], rate_b0, conservative=False)

        tau_b_fpr10[te] = tb10
        tau_a_fpr10[te] = ta10
        tau_b_fpr20[te] = tb20
        tau_a_fpr20[te] = ta20
        tau_a_match_b0[te] = ta_b0

        fold_taus["blind_fpr10"].append(round(tb10, 6))
        fold_taus["aware_fpr10"].append(round(ta10, 6))
        fold_taus["blind_fpr20"].append(round(tb20, 6))
        fold_taus["aware_fpr20"].append(round(ta20, 6))
        fold_taus["aware_match_b0"].append(round(ta_b0, 6))

        # True Platt & Isotonic calibration predicting works in {0, 1}
        ab, bb = fit_platt(blind[tr], works[tr].astype(float))
        aa, ba = fit_platt(aware[tr], works[tr].astype(float))
        te_ok = te & fin_both
        p_platt_b[te_ok] = sigmoid(ab * blind[te_ok] + bb)
        p_platt_a[te_ok] = sigmoid(aa * aware[te_ok] + ba)

        kb = fit_pava(blind[tr], works[tr].astype(float))
        ka = fit_pava(aware[tr], works[tr].astype(float))
        p_iso_b[te_ok] = np.clip(predict_pava(kb, blind[te_ok]), 1e-6, 1.0 - 1e-6)
        p_iso_a[te_ok] = np.clip(predict_pava(ka, aware[te_ok]), 1e-6, 1.0 - 1e-6)

    def _brier_logloss(p_a: np.ndarray, p_b: np.ndarray) -> dict[str, Any]:
        ok = fin_both & np.isfinite(p_a) & np.isfinite(p_b)
        y_f = works[ok].astype(float)
        pa = np.clip(p_a[ok], 1e-6, 1.0 - 1e-6)
        pb = np.clip(p_b[ok], 1e-6, 1.0 - 1e-6)
        ba_v = (pa - y_f) ** 2
        bb_v = (pb - y_f) ** 2
        la_v = -(y_f * np.log(pa) + (1.0 - y_f) * np.log(1.0 - pa))
        lb_v = -(y_f * np.log(pb) + (1.0 - y_f) * np.log(1.0 - pb))
        return {
            "brier_blind": float(bb_v.mean()),
            "brier_aware": float(ba_v.mean()),
            "brier_diff": cluster_action_mean(ba_v - bb_v, s1b["gs"][ok], W),
            "logloss_blind": float(lb_v.mean()),
            "logloss_aware": float(la_v.mean()),
            "logloss_diff": cluster_action_mean(la_v - lb_v, s1b["gs"][ok], W),
        }

    oof_calibration = {
        "raw_sigmoid": _brier_logloss(sigmoid(aware), sigmoid(blind)),
        "platt_oof": _brier_logloss(p_platt_a, p_platt_b),
        "isotonic_oof": _brier_logloss(p_iso_a, p_iso_b),
    }

    # 4. Acceptance rates (TPR on useful working, FPR on failing) across operating points
    operating_points = {
        "shared_logodds0": (np.zeros(len(works)), np.zeros(len(works))),
        "shared_blind_fpr10": (tau_b_fpr10, tau_b_fpr10),
        "matched_fpr10": (tau_a_fpr10, tau_b_fpr10),
        "matched_fpr20": (tau_a_fpr20, tau_b_fpr20),
        "matched_blind0_fpr": (tau_a_match_b0, np.zeros(len(works))),
    }

    def _rates(ta: np.ndarray, tb: np.ndarray) -> dict[str, Any]:
        acc_a = (aware > ta).astype(float)
        acc_b = (blind > tb).astype(float)
        out = {}
        for tag, mask in (
            ("TPR_working_useful", works & has_bel & u_bel),
            ("TPR_working_useful_nongoal", works & has_bel & u_bel & ~goal),
            ("TPR_working_nonuseful", works & has_bel & ~u_bel),
            ("TPR_working_all", works),
            ("FPR_failing_all", fails),
            ("FPR_failing_goal", fails & goal),
            ("FPR_failing_sfg", sfg),
            ("FPR_failing_nongoal", fails & ~goal),
        ):
            m = mask & fin_both
            out[tag] = {
                "n": int(m.sum()),
                "blind": float(acc_b[m].mean()) if m.any() else math.nan,
                "aware": float(acc_a[m].mean()) if m.any() else math.nan,
                "diff_pts": cluster_action_mean(100.0 * (acc_a - acc_b)[m], s1b["gs"][m], W),
            }
        return out

    rates_by_op = {op: _rates(ta, tb) for op, (ta, tb) in operating_points.items()}

    # 5. Decision rules & net regret & explicit reversals
    # Note: for single-candidate states where aware is missing (llama/mistral), choice is trivially candidate 0;
    # on multi-candidate states every model has 100% aware and blind coverage.
    bel_mask_states = s1b["state_has_belief"]
    st_games_all = s1b["state_games"]
    st_games_bel = st_games_all[bel_mask_states]
    bel_reg_item = s1b["best_gain"] - s1b["gain"]
    fi_reg_item = s1b["fi_reg"]

    def _eval_picks(pa: np.ndarray, pb: np.ndarray) -> dict[str, Any]:
        return {
            "belief_regret_2948_states": reversal_summary(
                pa[bel_mask_states],
                pb[bel_mask_states],
                bel_reg_item[pa[bel_mask_states]],
                bel_reg_item[pb[bel_mask_states]],
                st_games_bel,
                W,
                works[pa[bel_mask_states]],
                works[pb[bel_mask_states]],
            ),
            "fullinfo_regret_all_2973_states": reversal_summary(
                pa, pb, fi_reg_item[pa], fi_reg_item[pb], st_games_all, W, works[pa], works[pb]
            ),
        }

    decisions: dict[str, Any] = {"pv": {}, "veto_gain": {}}
    for op, (ta, tb) in operating_points.items():
        pa_pv = _choose_s1b_pv(s1b["ptr"], aware, ta)
        pb_pv = _choose_s1b_pv(s1b["ptr"], blind, tb)
        decisions["pv"][op] = _eval_picks(pa_pv, pb_pv)

        pa_vg = _choose_s1b_veto_gain(s1b["ptr"], aware, ta, s1b["gain"])
        pb_vg = _choose_s1b_veto_gain(s1b["ptr"], blind, tb, s1b["gain"])
        decisions["veto_gain"][op] = _eval_picks(pa_vg, pb_vg)

    pa_am = _choose_s1b_argmax(s1b["ptr"], aware)
    pb_am = _choose_s1b_argmax(s1b["ptr"], blind)
    decisions["argmax"] = _eval_picks(pa_am, pb_am)

    # 6. Pathway C within-state contrasts on Stage 1b candidates (all 7 models!)
    cls_i = {c: i for i, c in enumerate(DS_CLASSES)}
    m_info = s1b["cls"] == cls_i["info"]
    m_revisit = s1b["cls"] == cls_i["revisit"]
    m_commit = (s1b["cls"] == cls_i["goal"]) | (s1b["cls"] == cls_i["prereq"]) | (s1b["cls"] == cls_i["target_tool"])
    m_noninfo = ~m_info

    def _s1b_within(x: np.ndarray, ma: np.ndarray, mb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        K = len(s1b["state_sids"])
        ok = np.isfinite(x)
        sa = np.bincount(s1b["st"][ma & ok], x[ma & ok], K)
        na = np.bincount(s1b["st"][ma & ok], minlength=K)
        sb = np.bincount(s1b["st"][mb & ok], x[mb & ok], K)
        nb = np.bincount(s1b["st"][mb & ok], minlength=K)
        keep = (na > 0) & (nb > 0)
        return sa[keep] / na[keep] - sb[keep] / nb[keep], st_games_all[keep]

    pathway_c_s1b: dict[str, Any] = {}
    ok_sw = fin_both & np.isfinite(swapped)
    for cname, ma, mb in (
        ("info_minus_commit", m_info, m_commit),
        ("info_minus_non_info", m_info, m_noninfo),
        ("info_minus_revisit", m_info, m_revisit),
    ):
        vn, gn = _s1b_within(np.where(fin_both, shift, np.nan), ma, mb)
        vp, gp = _s1b_within(np.where(fin_both, 100.0 * dp, np.nan), ma, mb)
        entry: dict[str, Any] = {
            "n_states": int(len(vn)),
            "shift_nats_aware_minus_blind_ref_blind": A.cluster(vn, gn, W, None) if len(vn) else {"n_states": 0},
            "shift_prob_pts_aware_minus_blind_ref_blind": A.cluster(vp, gp, W, None) if len(vp) else {"n_states": 0},
        }
        # Swapped split where swapped exists on both classes (Llama & Mistral in Stage 1b)
        v_any, g_any = _s1b_within(np.where(ok_sw, swapped - blind, np.nan), ma, mb)
        v_obj, g_obj = _s1b_within(np.where(ok_sw, aware - swapped, np.nan), ma, mb)
        if len(v_any) > 0:
            entry["source_split_swap_subset"] = {
                "n_states": int(len(v_any)),
                "any_task_swapped_minus_blind_ref_blind": A.cluster(v_any, g_any, W, None),
                "this_object_aware_minus_swapped_ref_swapped": A.cluster(v_obj, g_obj, W, None),
            }
        pathway_c_s1b[cname] = entry

    return {
        "model": model,
        "readout": MODEL_READOUT.get(model, "unknown"),
        "status": "post_hoc",
        "reference": "blind",
        "coverage": {
            "total_candidates": int(len(works)),
            "both_aware_and_blind": int(fin_both.sum()),
            "blind_only_single_candidate_states": int((fin_b & ~fin_both).sum()),
            "swapped_present": int(np.isfinite(swapped).sum()),
        },
        "shifts_by_category_and_phase": shifts_by_cat_phase,
        "feasibility_discrimination": {
            "pooled_works_vs_fails": feas_disc,
            "within_state_works_vs_fails": feas_within,
        },
        "oof_calibration_vs_works": oof_calibration,
        "oof_fold_thresholds": fold_taus,
        "operating_point_rates": rates_by_op,
        "decisions_and_reversals": decisions,
        "pathway_c_stage1b_candidates": pathway_c_s1b,
    }


# ------------------------------------------------------------------------------------------------ top-level runner


def cannot_establish_inventory() -> dict[str, str]:
    """Explicit inventory of claims that CANNOT be established from archived natural-trajectory data."""
    return {
        "pathway_b_exploratory_beliefs": (
            "ZERO direct evidence in archived data. No archived score asks what an exploratory action will reveal "
            "(whether a receptacle contains the goal object, tool, or lamp; or the distribution over next observations). "
            "Every archived score is binary action feasibility ('will this action succeed / not reply Nothing happens?')."
        ),
        "hcx_working_only_no_net_cost": (
            "All 77,112 HCX actions are admissible and succeed on replay (works=True). HCX alone cannot measure false "
            "acceptances of failing actions, cannot estimate true feasibility calibration against works in {0, 1}, and "
            "cannot distinguish a general 'leans No' response shift from a shift in expected failure probability."
        ),
        "stage1b_candidate_selection_bias": (
            "Stage 1b contains 1,273 failing actions across 6,440 candidates, enabling net-cost and matched-FPR checks, "
            "but candidates are only the frozen Qwen3-8B with-list ReAct agent's own proposals (mean 2.17/state; 649 "
            "single-candidate states), not the full admissible+inadmissible action space. Because the agent saw the "
            "admissible list, failing proposals are mostly location/hand-full errors rather than absent-object errors."
        ),
        "one_step_not_closed_loop": (
            "All planner regret and reversal counts here are one-step offline evaluations at fixed archived states. "
            "Choices do not alter subsequent states, so error compounding, recovery, 30-step cap truncation, and "
            "closed-loop episode success rate cannot be established from these scores."
        ),
        "generalization_and_readout_limits": (
            "One agent (Qwen3-8B ReAct with-list), one environment (ALFWorld), four room layouts (10, 219, 308, 424) "
            "with strong room heterogeneity; HCX complete action sets exist for only 2 of 7 models (Llama-3.1-8B, "
            "Mistral-7B); natcons mixes plain-text obs readout (Qwen3-8B) with chat yes/no readout (other 6 models); "
            "swapped scores on non-goal Stage 1b candidates exist only for Llama-3.1-8B and Mistral-7B."
        ),
    }


def _load_natcons_scores(model_dir: Path, model: str, repo_root: Path) -> dict:
    """CWD-independent equivalent of ``wf.research.natcons.decision.load_scores``."""
    use_archive = model in D.ARCHIVED_NATURAL
    marked: set[str] = set()
    rows: dict[str, dict] = {}
    for f in sorted(model_dir.glob(f"done_{model}_shard*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                marked.add(json.loads(line)["sid"])
    for f in sorted(model_dir.glob(f"scores_{model}_shard*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["key"].startswith(model + "|"):
                    rows[r["key"]] = r
    out: dict = defaultdict(lambda: defaultdict(dict))
    if use_archive:
        p = repo_root / f"data/natcons/archived_stage1b_{model}.jsonl.gz"
        with gzip.open(p, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if "done" not in r:
                    out[r["sid"]][r["action"]][r["prompt"]] = r["L"]
    for r in rows.values():
        if r["sid"] not in marked:
            continue
        L = None if r["L"] is None else D.q(float(r["L"]))
        if use_archive and r.get("natural"):
            continue
        out[r["sid"]][r["action"]][r["prompt"]] = L
    return out


def run_all(
    repo_root: Path,
    archive: Path,
    hcx_runs_dir: Path | None = None,
    natcons_runs_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all post hoc existing-data analyses on HCX (2 models) and Stage 1b / natcons (7 models)."""
    hcx_runs = hcx_runs_dir or (archive / "research_2026-12/HCX/runs")
    nc_runs = natcons_runs_dir or (archive / "research_2026-12/natcons/runs/main")

    ctx = json.loads((repo_root / SC.CONTEXT).read_text())
    hcx_rows = TB.read(repo_root / TB.TABLE)
    d = A.prepare(hcx_rows, ctx["room_of_game"])

    game_by_sid, know_by_sid = build_state_knowledge(archive, hcx_rows)
    ds_cls_hcx = classify_hcx_actions(d, game_by_sid, know_by_sid)

    swap_states = ST.load(repo_root / SC.SWAP_STATES, (ST.WITHLIST,))
    hcx_pathway_a: dict[str, Any] = {}
    hcx_pathway_c: dict[str, Any] = {}
    hcx_gates: dict[str, Any] = {}
    frozen_hcx_ref: dict[str, Any] = {}

    for m in HCX_MODELS:
        main_dir = hcx_runs / "research-HCX-scoring-frozen-2026-12-15/main" / m
        swap_dir = hcx_runs / "research-HCX-swap-frozen-2026-12-15/swapped" / m
        L = SC.load_run(main_dir, m, archive, d, second_job=swap_dir)
        S = SC.load_swapped(swap_dir, m, archive, d, swap_states)
        hcx_gates[m] = {"main_passed": bool(L["gates"]["passed"]), "swap_passed": bool(S["gates"]["passed"])}
        if not (L["gates"]["passed"] and S["gates"]["passed"]):
            raise RuntimeError(f"HCX gate failed for {m}: {hcx_gates[m]}")
        # Load frozen HCX metrics JSON if present to preserve verbatim reference
        frozen_p = archive / "research_2026-12/HCX_analysis" / m / "with_second_job/metrics.json"
        if frozen_p.exists():
            fm = json.loads(frozen_p.read_text())
            frozen_hcx_ref[m] = {
                "reading": fm.get("reading"),
                "S1_nats": fm["roles"]["primary"]["S1_shift_on_useful_steps"]["estimate"],
                "D2_veto_pts": 100.0 * fm["decisions"]["D2_veto"]["estimate"],
                "D1_rank_pts": 100.0 * fm["decisions"]["D1_ranking"]["estimate"],
                "veto_common_regret_diff": fm["planners"]["veto_common"]["P1_ordinary_minus_neutral"]["estimate"],
            }
        hcx_pathway_a[m] = analyse_hcx_pathway_a(
            d, ds_cls_hcx, L["aware"], L["blind"], S["swapped"], S["use"], SC.TAU[m], m
        )
        hcx_pathway_c[m] = analyse_hcx_pathway_c(
            d, ds_cls_hcx, L["aware"], L["blind"], S["swapped"], S["use"], m
        )

    # Analysis 2 & Stage 1b Pathway C across all 7 models
    s1b = load_stage1b_joined(archive, hcx_rows, game_by_sid, know_by_sid, repo_root / ST.STATES_FILE)
    stage1b_models: dict[str, Any] = {}
    for m in NATCONS_MODELS:
        sc = _load_natcons_scores(nc_runs / m, m, repo_root)
        aw, bl, sw = extract_model_stage1b_arrays(s1b, sc)
        stage1b_models[m] = analyse_stage1b_model(s1b, aw, bl, sw, m)

    return {
        "meta": {
            "status": "post_hoc",
            "note": (
                "All analyses in this file are POST HOC evaluations on archived natural-trajectory scores. "
                "Frozen original verdicts (HCX, natcons, harm_causal) are preserved unchanged."
            ),
            "bootstrap_draws": B_BOOT,
            "bootstrap_seed": SEED,
            "cv_folds": CV_FOLDS,
            "hcx_models": list(HCX_MODELS),
            "natcons_models": list(NATCONS_MODELS),
            "hcx_gates": hcx_gates,
        },
        "frozen_hcx_reference": frozen_hcx_ref,
        "pathway_a_hcx": hcx_pathway_a,
        "net_cost_stage1b_7models": stage1b_models,
        "pathway_c_hcx": hcx_pathway_c,
        "cannot_establish_from_archived_data": cannot_establish_inventory(),
    }
