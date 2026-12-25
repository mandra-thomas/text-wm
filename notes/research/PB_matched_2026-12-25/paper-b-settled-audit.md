# Which training interventions already isolate transfer to settled outcomes?

The six-box studies use an outcome the visible history settles by a failed retry, a known lock or prior collection of the object. A positive task effect means that naming the queried object raises the model's prediction relative to naming the other object. The neutral task names neither. This document reproduces released outcomes only. The intervention at evaluation changes the task line at fixed history and query. A training-arm contrast additionally changes what was learned.

## Independent reproduction

Run the following block from the main checkout with the project interpreter. It reads 160 archived final score arrays, verifies each file against its manifest, and computes the published support interaction and published registration split without importing the study's analysis code. It checks against the released metrics. The reported 90 percent intervals are paired Student intervals over seeds. Conversion to double precision for analysis cannot recover precision lost when the scores were stored.

```python
import hashlib, json, subprocess
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.stats import t

root = Path("../text-wm-runs-archive/research_2026-12")
manifest = root / "MANIFEST_PB_ST_2026-12-22_0959.sha256"
hashes = {name: digest for digest, name in
          (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}

def released(path):
    return json.loads(subprocess.check_output(
        ["git", "show", "952c1a77:notes/research/PB_ST_" + path]))

items = released("items.json")
frozen = released("analysis/PB_ST_read.json")
assert frozen["competence_gate"]["competent"] == 32
settled = np.array([i for i, item in enumerate(items) if item["set"] == "settled"])
twins = settled + 1
assert all(items[j]["set"] == "twin" and items[i]["pair"] == items[j]["pair"]
           for i,j in zip(settled, twins))
kinds = np.array([items[i]["kind"] for i in settled])
assert np.unique(kinds, return_counts=True)[1].tolist() == [140,140,140]

def scores(seed, support, player):
    name = f"./main/pre/ref/hard/{support}/{player}/seed{seed}/scores.npz"
    path = root / "PB_ST" / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]
    with np.load(path) as data:
        assert data["L"].shape == (9, 1140, 3)
        return data["L"][-1].astype(float)

def response(logits):
    p = expit(logits[settled])
    return (p[:,0] - p[:,1]).mean()

def registered(logits):
    return logits[twins,2] - logits[settled,2] >= 2

effects, splits = [], {}
levels = {"none": [], "full": []}
for seed in range(9201,9233):
    row = []
    for support in ("none","full"):
        coupled = scores(seed, support, "1")
        uncoupled = scores(seed, support, "0")
        row.append(response(coupled) - response(uncoupled))
        levels[support].append([expit(a[settled]).mean(axis=0) for a in (coupled,uncoupled)])
    effects.append(row)
    replay = scores(seed, "full", "replay")
    delta = coupled - replay
    for stratum, mask in [
        ("registered",registered(coupled) & registered(replay)),
        ("unregistered",~registered(coupled) & ~registered(replay))]:
        assert mask.sum() >= 40
        for kind in ("pooled","retry","locked","carried"):
            select = mask if kind == "pooled" else mask & (kinds == kind)
            if not select.any():
                continue
            named, other, neutral = delta[settled[select]].mean(axis=0)
            splits.setdefault((stratum,kind), []).append(
                [named-neutral,other-neutral,named-other,select.sum()])

def summary(x):
    half = t.ppf(0.95,len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))
    return np.array([x.mean(), x.mean()-half, x.mean()+half])

none, full = np.asarray(effects).T
expected = frozen["all_seeds"]["tests"]["H1"]
assert np.allclose(summary(none-full), [expected["mean"], *expected["ci90"]], atol=1e-12, rtol=0)
print("none, full, difference and interval", none.mean(), full.mean(), summary(none-full))
for key, values in splits.items():
    if len(values) != 32:
        continue
    named, other, direct, counts = np.asarray(values).T
    print(key, named.mean(), other.mean(), summary(direct), sum(direct>0), sum(counts>=40))
    if key == ("registered","pooled"):
        assert abs(direct.mean() - frozen["all_seeds"]["tests"]["H2"]["mean"]) < 1e-12
for support, pair in levels.items():
    pair = np.array(pair)
    delta = pair[:,0] - pair[:,1]
    print(support, "mean success for coupled and uncoupled", pair.mean(axis=0))
    print("named and other against neutral", (delta[:,:2] - delta[:,2:]).mean(axis=0))
```

The raw check also reports the two constituent task movements against neutral and each arm's mean probability of success by line on the same 420 settled items, separately with and without stage-two settled supervision. These are descriptive decompositions of the released support comparison. The conditional target is failure on every item, so these probabilities equal mean absolute error. The two support conditions share the same stage-one training. The analysis uses no new model responses.

Run the reproduction from the main checkout, supplying the path of this Markdown file.

```sh
sed -n '/^```python$/,/^```$/p' notes/research/PB_matched_2026-12-25/paper-b-settled-audit.md | sed '1d;$d' | .venv/bin/python -
```

## Findings from the settled-supervision experiment

In the two-layer, width-128 symbolic Transformer, training with privileged coupling made the named-versus-other probability gap larger than in uncoupled training by 0.21018 without stage-two settled supervision and 0.00877 with full capped supervision. The difference was 0.20141, with a paired 90 percent interval from 0.19715 to 0.20568 over 32 seeds. All seeds passed the prespecified gate. This was a secondary unadjusted test. Relative to the neutral line the two increments were respectively 0.20935 and −0.00083 without supervision, and 0.01057 and 0.00180 with supervision. The descriptive mean absolute errors below show the remaining error even when a line contrast nearly disappears.

| Stage-two supervision | Logger | Named | Other | Neutral |
|---|---|---:|---:|---:|
| None on settled outcomes | Coupled | 0.28086 | 0.07076 | 0.07144 |
| None on settled outcomes | Uncoupled | 0.07070 | 0.07077 | 0.07063 |
| Full, capped | Coupled | 0.02455 | 0.01587 | 0.01411 |
| Full, capped | Uncoupled | 0.01138 | 0.01147 | 0.01152 |

The replay comparison uses the same logged episodes as coupled training with the task redrawn uniformly. It was available only at full support. Both models count as registering a failure when each lowers neutral log odds by at least two nats from the corresponding open twin. On these items, changing from replay to coupling moved the named and other lines against neutral by 0.2175 and 0.1354 nats. The direct difference was 0.08205 nats with 90 percent interval 0.01182 to 0.15229. The published 95 percent interval crosses zero. In the exploratory split, retries moved by 0.2361 and 0.0676, locks by 0.4998 and 0.1314, and carried objects by −0.4990 and 0.3230 nats against neutral. The direct carried effect was −0.8220 in the mean, negative on every seed. Only 11 of 32 seeds had 40 registered carried items. For locks that neither model registered, movements of 0.9262 and 0.0764 relative to neutral gave a direct effect of 0.8499, positive on every seed. Only 19 seeds had 40 such items. The split was post hoc and uses model-dependent strata. The pooled frozen reading remains “no override; no spread on unregistered items either.” Its unregistered ratio upper 90 percent bound of 0.248 is close to the 0.25 margin, and the adjusted test did not resolve the threshold. The label for legitimate carry-over reflects a wide equivalence margin and different baseline odds, with stratified ratios of 0.039 for privileged and 0.205 for legitimate association.

Numerical source is 952c1a77, notes/research/PB_ST_analysis/PB_ST_read.json, exploratory/PB_ST_exploratory.json and PB_ST_results.md sections 5–7, with raw replay above. The neutral and absolute probability table is a retrospective descriptive extension. All probe arrays were stored in float16. The reproduction checks the stored estimands and gives no comparison to native higher precision.

## Which causal question remains?

The same player and seed saw identical episodes across supervision conditions because loss masks were chosen after logging. Each stage-two arm starts from a goal-free pretrained model that did receive settled supervision. The no-support condition therefore tests removal of direct stage-two loss amid continued in-context exposure. Coupled versus uncoupled changes the association and the realized histories. The replay holds the realized actions and replies fixed, but changes task roles throughout training. The count caps match coarse reason, role and object exposures. They do not hold fixed which exact settled prompts get which task role and loss. Duration and scratch initialization also differ between the scratch and pretrained comparisons. The scratch early-minus-final probability effect was 0.055 at full support. The evidence supports learning dynamics and a causal effect of the training interventions. It leaves the mechanism of reversed carry-over and its dependence on the particular settled training examples open.

Repeating a coupled-versus-uncoupled comparison crossed with loss masking would duplicate PB-ST. A sharper successor would split supervised next-reply examples before training. Use shared per-seed settled examples with identical task lines, histories, replies, weights, minibatch positions and optimizer schedules across all coupling arms. At fixed history, action and line marginals, pair successful and unsuccessful uncertain examples and exchange task labels to impose positive, zero and reversed coupling only on open targets. Use independent examples ending at the target to avoid indirect changes in later settled contexts. Check feasible permutations and residual imbalance before training. Cross coupling with a fixed lower and higher amount of settled supervision, matching total supervised targets with a prespecified common filler rule and recording its possible influence. Test the signed change across coupling doses separately for retry, lock and carried outcomes on all eligible items. Report neutral-line absolute error, named and other deviations, seed-paired open first stage and add a high-precision score check. Registration can be fixed using a common precoupling checkpoint or treated as a secondary outcome. Conditioning on achieved post-training registration can select different examples in different arms. This design manipulates the training association and can isolate generalization across examples. A causal mediation claim through the learned open predictions would require a further intervention or assumptions.

## What the other experiments contribute

**Resource manipulations.** On the symbolic Transformer, the prospective finite-data, box-blind representation and optimization-time models gave mean absolute errors of 0.0707, 0.0624 and 0.0735, compared with 0.0973 for the exact learner in 37 new privileged-competent cells. All three beat their baselines and missed the 0.05 adequacy gate. Among the 14 cells with both arms competent, only the finite-data and box-blind accounts met adequacy, with 0.0281 and 0.0304. None explains its own targeted retry manipulation. More episodes at 2,000 updates raised the frozen direct probability contrast by 0.150, longer training at 320,000 episodes changed it by 0.011, and a larger network changed it by 0.007. Retaining a quarter goal-free training cut it by 0.411 as all three predicted. The reference is privileged versus the same actions replayed in a fresh layout, a distinct control from PB-ST. These historical direct named-minus-other readouts lack a neutral decomposition in the frozen summary and cannot localize which line drove them. The planner reading was undetermined. See 377919e8, notes/research/PB_SC_design.md sections 2–7 and PB_SC_analysis/metrics.json, scores, directions and planner.

**Twin prediction.** The post hoc retry reanalysis used 192 of 242 retries with open twins. Within a training condition the twin log-odds slope was 0.980 with 95 percent interval 0.875 to 1.105. With both predictors the registration coefficient was 0.142 with interval −0.117 to 0.460 within conditions, compared with −0.242 with interval −0.293 to −0.187 across conditions. The broad open-probe slope within conditions was only 0.510. Goal-free histories showed additional reduction beyond the simple open-only prediction. These regressions use the original direct differences and can share model errors across paired outcomes. Correlation does not identify spillover. See a4e202fd, notes/research/PB_SC0_analysis/metrics.json, probes, regressions and goal_free_holdout.

**BabyAI.** The initial 24 symbolic screens failed. The later Qwen3-1.7B-Base development run passed all six checks under the original format at both seeds, with one failure on the added stated-fact format. The archived smoke summary is PB_OB2/smoke3/8b9357941076/summary.json. The reviewed main design at 4c36fedf remains a draft. Its fourth test confounds transfer with uncertainty about whether the cell was visible, and its third confounds reversal with a lower success rate. The revised study needs a control for visibility uncertainty and a randomized-task version of the reverse arm before those causal interpretations are justified. No goal-line result is established. See notes/research/PB_OB2_design.md and review_PB_OB2_main_design_2026-12-22.md, B1 and M1.

**Iterated learning.** Across 860 symbolic-model runs, the main feedback configuration passed its own-data competence test in 0.88 of model rounds versus a required 0.90. The no-rehearsal configuration passed in 0.62. All four primary feedback contrasts are not assessable. Accumulated training and a bigger model passed both checks in exploratory arms. These arms cannot repair the original gates. See ff86e38c, notes/research/PB_IL3_analysis/main/metrics.json, gates and primary.
