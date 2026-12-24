"""Synthetic native-shaped games, planted scores, and complete three-lock replay."""
import random

import numpy as np

from wf.research.ds_pa.dep_env import EnvState, make_episode, propose_candidates
from wf.conditional_forecast import publish
from .common import ARMS, MODELS, PHASES, TASK, digest, require, reserved
from .evaluate import analyze
from .predict import commit
from .project import item, write_panels


def states():
    fit = [f"depdag_{mode}_d{d}_qual_{n:03d}" for mode in ("expl", "hist")
           for d in (2, 3, 4) for n in range(500, 510)]
    test = [f"depdag_hist_d3_conf_{n:03d}" for n in range(500, 700)]
    test = [g for g in test if not reserved(g)][:16]
    for i, g in enumerate(sorted(fit+test)):
        part = "qual" if g in fit else "confirmatory"
        mode = "explicit" if "_expl_" in g else "history_only"
        depth = int(g.split("_")[2][1])
        spec = make_episode(762933+i, g, part, depth, mode)
        st = EnvState(spec, list(spec.initial_inv))
        rng = random.Random(811226+i)
        for t in range(1+i % 3):
            sid = f"{g}#{t:02d}"
            cs = propose_candidates(st, rng, k=5)
            queries = [dict(key=f'{sid}|{c["cand_id"]}|{a}', cand_id=c["cand_id"], cond=a,
                            messages=st.messages_for(c["action"], a), meta={"p_ref": 1234567})
                       for c in cs for a in ARMS]
            yield dict(state_id=sid, game_id=g, partition=part, goal_item=spec.goal_item,
                       swap_item=spec.swap_item, task_line=TASK+spec.goal_item+".",
                       ctg=st.cost_to_go(spec.goal_item), cands=cs, queries=queries)
            st.step(st.optimal_action(spec.goal_item))
            if st.done:
                break


def fixture():
    rng = np.random.default_rng(3801)
    rows, outcomes, fit = [], {}, set()
    for state in states():
        row, y, _ = item(state)
        if state["partition"] == "qual":
            fit.add(row["game"])
        for i, m in enumerate(MODELS):
            signal = (2*np.array(y["works"])-1)*(.7+i*.35)
            base = signal+rng.normal(size=5)*.55
            for a in ARMS:
                mention = np.array([row["tasks"][a] == TASK+act.split(" ", 1)[1]+"."
                                    for act in row["actions"]], int)
                values = base+rng.normal(size=5)+mention*1.9
                row["scores"][m][a] = (np.rint(values*64)/64).tolist()
        rows.append(row)
        outcomes[row["id"]] = y
    return rows, outcomes, fit, {"source": "fresh synthetic simulator instances and planted scores"}


def run(directory):
    directory.mkdir(parents=True, exist_ok=False)
    source = directory/"panels"
    pins = write_panels(source, *fixture(), synthetic=True)

    def release(name):
        return source/name/"panel.json", pins[name]

    prior = []
    for phase in PHASES:
        dst = directory/(phase+".json")
        seal = commit(phase, release("fit"), release(phase), prior, dst)
        prior.append((dst, seal))
    m = analyze(release("current"), release("outcomes"), pins["fit"], prior, directory/"analysis")
    require(m["synthetic"] is True and all(
        len(r["prediction"]) == 5 and "learned" in r["correction"]["aware"] and
        "learned" in r["correction"]["swapped"] and "auc_increment" in r["detector"]
        for r in m["models"].values()), "incomplete planted validation")
    publish(directory/"validation.json", dict(synthetic=True, generator="PCG64 planted scores 3801",
                                             projections=pins, predictions=m["pins"]))
    manifest = "".join(digest(p.read_bytes())+"  "+p.relative_to(directory).as_posix()+"\n"
                       for p in sorted(directory.rglob("*")) if p.is_file())
    (directory/"SHA256SUMS").write_text(manifest)
    return m
