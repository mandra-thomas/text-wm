"""Retrospective, fixed-menu transplantation. See notes/research/DS/transplant/design.md."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.special import expit

from wf.research.ds.existing_data import threshold_for_rate
from wf.research.ds_pa.analyze_dspa import fit_platt_centered

ROOT = Path(__file__).resolve().parents[3]
BASE = "9e5a59dbf1b0ac9abc330a03c0665a3b3328fa5d"
MODELS = ("qwen3.5-9b", "gemma4-31b-it")
ARMS = ("blind", "neutral", "aware", "swapped")
TARGETS = {"blind": ("aware", "neutral", "swapped"), "neutral": ("aware", "swapped")}
CELLS = ("QQ", "QG", "GQ", "GG")
TOL = 1e-12
SPECS = {
    "alfworld": dict(folder="conf_withlist", pub="dspa_withlist", shards=4, fit="dev",
                     items="withlist_fresh_v1.jsonl.gz", tag="D2",
                     commit="e06dea3645af1435dc4bf8ac9ae5ae8be6ef8be0",
                     sha="f48509b909874cdb8c85d66c66a3d619eace3c8b40c1f0ac39676349e2d1bea8",
                     sealed="0ba3dffcb8bf5993de2802b4f8f93b56414eee8bade31f40b79e9aa1d09eb9a3",
                     counts=((60, 1423, 2857), (71, 1647, 3231))),
    "depdag": dict(folder="conf_depdag", pub="dsq_depdag", shards=2, fit="qual",
                   items="depdag_v1.jsonl.gz", tag="D1",
                   commit="68ba106107a245415b3b4e94fee9d0f7776871ce",
                   sha="6fbe083c6f76d36b896073c4eb297e2986b20b5b2448b51aaf4bd236ad06eacd",
                   sealed="2dd7a95f0834f5bbe6c0774db937f8d3418cdea3bc330862133a7cfdc77daf9d",
                   counts=((60, 401, 2005), (81, 552, 2760))),
}
REPLAY = "withlist_fresh_v1_eval.jsonl.gz"
REPLAY_SHA = "26b631ebd3d3fd1e735ef0c898e97aad062c4cc0b951b85a47caed094828e89b"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, default=lambda v: v.tolist())
        f.write("\n")


def read(path):
    return json.loads(path.read_text())


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def published(env):
    return ROOT / "notes/research/DS" / SPECS[env]["pub"] / "metrics.json"


def shards(args, env, model):
    spec = SPECS[env]
    for i in range(spec["shards"]):
        directory = args.archive_root / "runs" / spec["folder"] / model
        yield directory / f"scores_{model}_shard{i:02d}.jsonl"


def provenance(args):
    ref = "refs/tags/" + args.tag
    head = git("rev-parse", "HEAD")
    require(git("cat-file", "-t", ref) == "tag" and git("rev-parse", ref+"^{}") == head,
            "annotated freeze tag required at HEAD")
    require(not git("status", "--porcelain", "--untracked-files=no") and
            git("merge-base", head, BASE) == BASE, "dirty or wrong base")
    files = {}
    for path in (Path(__file__).resolve(), ROOT/"tests/test_transplant.py",
                 ROOT/"wf/research/ds/existing_data.py", ROOT/"wf/research/ds_pa/analyze_dspa.py",
                 ROOT/"wf/research/ds_pa/analyze_hx.py", args.protocol.resolve(),
                 *map(published, SPECS)):
        name = str(path.relative_to(ROOT))
        require(git("rev-parse", "HEAD:"+name) == git("hash-object", name), "unfrozen "+name)
        if name.endswith(("existing_data.py", "analyze_dspa.py", "analyze_hx.py", "metrics.json")):
            require(git("rev-parse", BASE+":"+name) == git("hash-object", name), "base differs")
        files[name] = sha(path)
    for name in ("design_review", "code_review"):
        files[name] = sha(getattr(args, name))
    require(args.design_review.stat().st_size and args.code_review.stat().st_size, "empty review")
    for env, spec in SPECS.items():
        inputs = [(args.items_root/spec["items"], spec["sha"]),
                  (args.sealed_root/f"sealed_games_{env}.txt", spec["sealed"])]
        if env == "alfworld":
            inputs.append((args.items_root/REPLAY, REPLAY_SHA))
        for path, expected in inputs:
            require(sha(path) == expected, "input hash "+path.name)
            files[path.name] = expected
        base = args.archive_root/"runs"
        if env == "alfworld":
            base /= spec["folder"]
            manifest = base/"SHA256SUMS.txt"
        else:
            manifest = args.archive_root/"SHA256SUMS_wave2.txt"
        files[str(manifest.relative_to(args.archive_root))] = sha(manifest)
        sums = {}
        for line in manifest.read_text().splitlines():
            if line.strip():
                digest, name = line.split(maxsplit=1)
                require(Path(name) not in sums, "duplicate manifest entry")
                sums[Path(name)] = digest
        for model in MODELS:
            for i, score in enumerate(shards(args, env, model)):
                meta = sorted(score.parent.glob(f"run_meta_{model}_shard{i:02d}_*.json"))
                for path in (score, score.parent/f"COMPLETE_shard{i:02d}", *meta):
                    digest = sha(path)
                    require(digest == sums[path.relative_to(base)], "bad shard hash "+path.name)
                    files[str(path.relative_to(args.archive_root))] = digest
                statuses = []
                for path in meta:
                    row = read(path)
                    statuses.append(row["status"])
                    require(row["git"]["commit"] == spec["commit"] and
                            row["git"]["tag"] == "research-DSPA-deviation-2026-12-17-"+spec["tag"]
                            and row["git"]["dirty"] is False and row["mock"] is False
                            and row["items_sha256"] == spec["sha"] and row["model"] == model
                            and sorted(row["conds"]) == sorted(ARMS)
                            and row["shard"] == f"{i}/{spec['shards']}", "metadata "+path.name)
                # This one interrupted shard resumed to completion. Validate both records.
                retry = env == "alfworld" and model == MODELS[1] and i == 0
                require(sorted(statuses) == (["done", "partial"] if retry else ["done"]),
                        "incomplete or unexpected retry "+score.name)
    return dict(head=head, tag=args.tag, tag_object=git("rev-parse", ref), sha256=files,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)


def reserved(game):
    return bool(int(hashlib.sha256(("CED-2026-12-22|"+game).encode()).hexdigest()[:8], 16) % 2)


def retained(rows, fit, sealed):
    excluded, eligible = set(), []
    for row in rows:
        if row["partition"] != fit:
            require(row["partition"] == "confirmatory", "unexpected partition")
            if reserved(row["game_id"]):
                excluded.add(row["game_id"])
                continue
        require(row["game_id"] not in sealed, "CED sealed game in eligible split")
        eligible.append(row)
    require(excluded == sealed, "CED exclusion mismatch")
    yield from eligible


def items(path, fit, sealed):
    with gzip.open(path, "rt") as stream:
        yield from retained(map(json.loads, stream), fit, sealed)


class Menus:
    """Sorted states, with a flat candidate dimension and game indices for pairing."""
    def __init__(self, ids, games, sizes):
        self.ids = list(ids)
        self.games, self.g = np.unique(games, return_inverse=True)
        self.n = np.asarray(sizes)
        require(len(ids) and np.all(self.n > 0) and self.ids == sorted(set(ids)), "bad menus")
        self.start = np.cumsum(self.n) - self.n
        self.state = np.repeat(np.arange(len(ids)), self.n)
        self.c = np.arange(len(self.state))
        self.cg = self.g[self.state]
        self.counts = (len(self.games), len(ids), len(self.c))
        self.x = {}
        self.y = self.regret = None

    def total(self, values, candidate=False):
        return np.bincount(self.cg if candidate else self.g, weights=values,
                           minlength=len(self.games))

    def groups(self):
        for n in np.unique(self.n):
            states = np.flatnonzero(self.n == n)
            yield int(n), states, self.start[states, None] + np.arange(n)


def project_items(rows, fit, evaluate, replay=None):
    tables = [{}, {}]
    for row in rows:
        test = row["partition"] != fit
        state = row["state_id"]
        table = tables[test]
        require(state not in table, "duplicate state")
        candidates = []
        for i, cand in enumerate(row["cands"], 1):
            identity = (cand["cand_id"], cand["action"], cand["rank"])
            require(isinstance(identity[0], str) and identity[2] == i, "candidate id/rank")
            works = cost = None
            if not test or evaluate:
                works = cand["works"]
                require(type(works) is bool, "missing works")
            if test and evaluate:
                if replay is not None:
                    r = replay.pop((row["game_id"], state, identity[0]))
                    require((r["action"], r["rank"]) == identity[1:] and r["works"] is works,
                            "replay disagreement")
                else:
                    r = cand
                    require(r["regret"] == max(0, 1+r["ctg_after"]-r["ctg_before"]), "bad regret")
                cost = r["regret"]
                require(np.isfinite(cost) and type(r["useful"]) is bool, "missing utility")
            candidates.append((*identity, works, cost))
        for col in (0, 1):
            require(len({c[col] for c in candidates}) == len(candidates), "duplicate candidate")
        table[state] = row["game_id"], row["partition"], candidates
    require(not replay, "unjoined replay")
    result = []
    for test, table in enumerate(tables):
        ids = sorted(table)
        m = Menus(ids, [table[s][0] for s in ids], [len(table[s][2]) for s in ids])
        m.keys = [(table[s][0], s, table[s][1], c[0], c[1]) for s in ids for c in table[s][2]]
        if not test or evaluate:
            m.y = np.array([c[3] for s in ids for c in table[s][2]])
        if test and evaluate:
            m.regret = np.array([c[4] for s in ids for c in table[s][2]])
        result.append(m)
    require(not set(result[0].games).intersection(result[1].games), "split leakage")
    return result


def project_scores(menus, env, streams, ref):
    expected = {}
    for test, m in enumerate(menus):
        arms = (ref,) if test and ref else ARMS
        m.x = {a: np.empty((2, len(m.c))) for a in arms}
        for i, (game, state, part, cid, action) in enumerate(m.keys):
            for arm in arms:
                ident = action if env == "alfworld" else cid
                key = f"{state}|{ident}|{arm}"
                require(key not in expected, "nonunique expected key")
                expected[key] = m, i, arm
    prompts = {}
    for j, model in enumerate(MODELS):
        seen = set()
        for row in streams[model]:
            key = row["key"]
            if key not in expected:
                continue
            m, i, arm = expected[key]
            require(key not in seen and row["model"] == model and row["cond"] == arm and
                    (row["game_id"], row["state_id"], row["partition"], row["cand_id"],
                     row.get("action", m.keys[i][4])) == m.keys[i], "score metadata "+key)
            seen.add(key)
            require(row["prompt_sha"] and prompts.setdefault(key, row["prompt_sha"]) ==
                    row["prompt_sha"], "prompt mismatch "+key)
            value = float(row["L"])
            require(np.isfinite(value), "nonfinite score")
            m.x[arm][j, i] = value
        require(len(seen) == len(expected), "incomplete retained scores "+model)


def load(args, env, ref):
    spec = SPECS[env]
    sealed = set((args.sealed_root/f"sealed_games_{env}.txt").read_text().splitlines())
    replay = None
    if ref is None and env == "alfworld":
        replay = {}
        for row in items(args.items_root/REPLAY, spec["fit"], sealed):
            if row["partition"] == "confirmatory":
                for cand in row["cands"]:
                    key = row["game_id"], row["state_id"], cand["cand_id"]
                    require(key not in replay, "duplicate replay")
                    replay[key] = cand
    menus = project_items(items(args.items_root/spec["items"], spec["fit"], sealed),
                          spec["fit"], ref is None, replay)
    require(tuple(m.counts for m in menus) == spec["counts"], "unexpected population")
    def stream(model):
        for path in shards(args, env, model):
            with path.open() as f:
                yield from map(json.loads, f)
    project_scores(menus, env, {model: stream(model) for model in MODELS}, ref)
    return menus


def fit(dev, archive=None, sealed=None):
    # The optimizer can differ in its last bits across calls. Fit once, then
    # validate the exact development arrays and re-use the sealed coefficients.
    digest = hashlib.sha256(dev.y.tobytes())
    for arm in ARMS:
        digest.update(dev.x[arm].tobytes())
    fingerprint = digest.hexdigest()
    fits = {}
    failure = ~dev.y
    require(failure.any(), "no development failures")
    for j, model in enumerate(MODELS):
        x = dev.x["blind"][j]
        sd = float(x.std())
        require(sd > 0 and np.isfinite(sd), "blind SD")
        if sealed is None:
            a, b, mu, denom = fit_platt_centered(x, dev.y)
        else:
            require(sealed[model]["development_sha256"] == fingerprint, "development input mismatch")
            a, b, mu, denom = sealed[model]["platt"] or (np.nan,)*4
        finite = bool(np.isfinite([a, b, mu, denom]).all() and denom > 0)
        valid = bool(finite and dev.y.any() and 1e-6 < a < 20-1e-6)
        rec = dict(development_sha256=fingerprint, mean=float(x.mean()), sd=sd, logistic_available=valid,
                   platt=[a, b, mu, denom] if finite else None,
                   slope_low=bool(a <= 1e-6), slope_high=bool(a >= 20-1e-6),
                   intercept_bound=bool(abs(b) >= 20-1e-6),
                   classes=int(len(np.unique(dev.y))), n_failed=int(failure.sum()),
                   standardized=1/sd, raw=1., logistic=a/denom if valid else None)
        for arm, scores in dev.x.items():
            for rate in (10, 20):
                key = f"tau_fpr{rate}"
                fail = scores[j, failure]
                tau = threshold_for_rate(fail, rate/100, conservative=True)
                if archive is not None:
                    require(tau == archive[model]["calibration"][arm][key],
                            f"published threshold mismatch {model} {arm} {rate}")
                fpr = float((fail > tau).mean())
                require(fpr <= rate/100, "fit FPR exceeds target")
                rec.setdefault(arm, {}).update({key: tau, f"fpr{rate}": fpr})
        fits[model] = rec
    return fits


def choose(m, margin, argmax=False, native=False):
    if argmax:
        maxima = np.maximum.reduceat(margin, m.start, axis=-1)[..., m.state]
        accepted = maxima - margin <= (0 if native else TOL)
    else:
        accepted = margin > (0 if native else TOL)
    picks = np.minimum.reduceat(np.where(accepted, m.c, len(m.c)), m.start, axis=-1)
    fallback = picks == len(m.c)
    return np.where(fallback, m.start, picks), fallback


class Transfer:
    def __init__(self, m, fits, target, ref, scale="standardized", policy="pv10"):
        self.m = m
        self.argmax = policy == "argmax"
        self.scale = np.array([fits[k][scale] for k in MODELS])[:, None]
        def cutoff(arm):
            if self.argmax:
                return np.zeros((2, 1))
            return np.array([fits[k][arm]["tau_fpr"+policy[2:]] for k in MODELS])[:, None]
        self.base = m.x[ref] - cutoff(ref)
        self.M = self.base * self.scale
        self.p, self.f = choose(m, self.base, self.argmax, native=True)
        if target in m.x:
            self.target = m.x[target] - cutoff(target)
            self.S = (m.x[target]-m.x[ref])*self.scale
            self.T = np.broadcast_to((cutoff(ref)-cutoff(target))*self.scale, self.M.shape)
            self.U = self.S+self.T
            require(np.allclose(self.M+self.U, self.target*self.scale, atol=TOL, rtol=TOL),
                    "diagonal reconstruction")

    def decide(self, r, d, shifts=None, margins=None):
        if shifts is None and margins is None and r == d:
            v = self.target[r]
            return (*choose(self.m, v, self.argmax, native=True), v*self.scale[r], v > 0)
        v = (self.M if margins is None else margins)[r] + (self.U if shifts is None else shifts)[d]
        if not self.argmax:
            v = np.where(abs(v) <= TOL, 0., v)
        return (*choose(self.m, v, self.argmax), v, v > 0)


def forecast(dev, test, fits, target, ref):
    require(set(test.x) == {ref} and test.y is None and test.regret is None, "forbidden view")
    a, b = Transfer(dev, fits, target, ref), Transfer(test, fits, target, ref)
    groups = {n: idx for n, _, idx in dev.groups()}
    multi = dev.n > 1
    require(multi.any(), "no multi-action development menus")
    data = dict(target=target, reference=ref, permitted_eval=[ref], models=list(MODELS),
                states=test.ids, games=test.games[test.g], sizes=test.n,
                supported=np.isin(test.n, dev.n), cells={})
    for cell, (r, d) in zip(CELLS, np.ndindex(2, 2)):
        switched = a.decide(r, d)[0] != a.p[r]
        probabilities = np.zeros(len(test.c))
        size_only = np.zeros(len(test.ids))
        for n, states, idx in test.groups():
            if n == 1:
                probabilities[idx] = 1.
            elif n not in groups:
                rate = switched[multi].mean()
                size_only[states] = rate
                probabilities[idx] = rate/(n-1)
                probabilities[b.p[r, states]] = 1-rate
            else:
                size_only[states] = switched[dev.n == n].mean()
                changes = a.U[d, groups[n]]
                for chunk in range(0, len(states), 128):
                    ix = idx[chunk:chunk+128]
                    # argmax of all False is zero, matching the rank-one fallback.
                    picks = (b.M[r, ix][:, None, :] + changes[None, :, :] > TOL).argmax(axis=2)
                    probabilities[ix] = np.stack([(picks == k).mean(axis=1) for k in range(n)], axis=1)
        require(np.allclose(np.add.reduceat(probabilities, test.start), 1, atol=TOL, rtol=0),
                "rank probabilities")
        data["cells"][cell] = dict(reference_rank=b.p[r]-test.start+1,
                                   rank_probabilities=np.split(probabilities, test.start[1:]),
                                   switch=1-probabilities[b.p[r]], size_only=size_only)
    return data


def effects(h):
    q, u, v, g = (h[k] for k in CELLS)
    r, d = ((q-v)+(u-g))/2, ((q-u)+(v-g))/2
    require(np.allclose(r+d, q-g), "factorial identity")
    return dict(**h, R=r, D=d, I=q-u-v+g, R_minus_D=r-d, gap=q-g,
                recipient_Qdonor=q-v, recipient_Gdonor=u-g,
                donor_Qrecipient=q-u, donor_Grecipient=v-g)


class Paired:
    def __init__(self, games, draws=2000):
        self.games = games
        self.draws = draws
        indices = np.random.default_rng(2026122302).integers(len(games), size=(draws, len(games)))
        self.weights = np.array([np.bincount(i, minlength=len(games)) for i in indices])/len(games)
        self.per_game = {}

    def summary(self, key, fields, simultaneous=False, material=False):
        vals = np.stack(list(fields.values()), axis=1)
        require(vals.shape[0] == len(self.games) and np.isfinite(vals).all(), "bad game summary")
        require(key not in self.per_game, "duplicate summary")
        self.per_game[key] = fields
        return self.intervals(fields, self.weights, simultaneous, material)

    @staticmethod
    def intervals(fields, weights, simultaneous=False, material=False):
        vals = np.stack(list(fields.values()), axis=1)
        estimate = vals.mean(axis=0)
        draws = weights @ vals
        low, high = np.percentile(draws, [2.5, 97.5], axis=0)
        result = {k: dict(mean=estimate[j], ci95=[low[j], high[j]]) for j, k in enumerate(fields)}
        if simultaneous:
            keys = ["R", "D", "I", "R_minus_D"]
            ix = [list(fields).index(k) for k in keys]
            radius = np.percentile(abs(draws[:, ix]-estimate[ix]).max(axis=1), 95)
            for k in keys:
                center = result[k]["mean"]
                result[k]["simultaneous95"] = [center-radius, center+radius]
        if material:
            for rec in result.values():
                lo, hi = rec.get("simultaneous95", rec["ci95"])
                rec["small"] = bool(lo > -.15 and hi < .15)
        return result

    def subset(self, key, fields, mask):
        if not mask.any():
            return {"status": "unavailable_no_games"}
        if mask.all():
            return self.summary(key, fields)
        sub = Paired(self.games[mask], self.draws)
        subset = {k: v[mask] for k, v in fields.items()}
        self.per_game[key] = dict(games=sub.games, values=subset)
        return sub.summary(key, subset)


def score_forecast(m, op, pred, stats, key):
    require(pred["states"] == m.ids and pred["models"] == list(MODELS)
            and np.array_equal(pred["games"], m.games[m.g]) and np.array_equal(pred["sizes"], m.n)
            and set(pred["cells"]) == set(CELLS), "forecast alignment")
    supported = np.asarray(pred["supported"], bool)
    result = dict(singletons=int((m.n == 1).sum()), singleton_share=(m.n == 1).mean(),
                  unsupported=int((~supported).sum()), cells={})
    for cell, (r, d) in zip(CELLS, np.ndindex(2, 2)):
        f = pred["cells"][cell]
        p = np.concatenate(f["rank_probabilities"])
        prob = np.asarray(f["switch"])
        base = op.p[r]
        require(np.array_equal(f["reference_rank"], base-m.start+1) and
                np.array_equal(list(map(len, f["rank_probabilities"])), m.n) and
                np.all((p >= 0) & (p <= 1)) and np.allclose(np.add.reduceat(p, m.start), 1,
                atol=TOL, rtol=0) and np.array_equal(prob, 1-p[base]), "invalid forecast")
        pick = op.decide(r, d)[0]
        switch = (pick != base).astype(float)
        loss = (prob-switch)**2
        size = (np.asarray(f["size_only"])-switch)**2
        other = (np.asarray(pred["cells"][CELLS[2*r+1-d]]["switch"])-switch)**2
        bad = np.add.reduceat(p*(~m.y), m.start)
        harm = bad*m.y[base]
        rescue = (1-bad)*(~m.y[base])
        obs_h = m.y[base] & ~m.y[pick]
        obs_r = ~m.y[base] & m.y[pick]
        rec = result["cells"][cell] = {"primary": r == d}
        for name, mask in (("all", m.n > 0), ("supported", supported), ("multi", m.n > 1)):
            count = m.total(mask)
            def total(x):
                return m.total(mask*x)
            def avg(x):
                return total(x)/np.maximum(count, 1)
            signed = total(harm-rescue)
            observed = total(obs_h)-total(obs_r)
            fields = dict(states=count, predicted_switch=total(prob), observed_switch=total(switch),
                          brier=avg(loss), size_brier=avg(size), other_brier=avg(other),
                          minus_size=avg(loss-size), minus_other=avg(loss-other),
                          predicted_harm=total(harm), predicted_rescue=total(rescue),
                          observed_harm=total(obs_h), observed_rescue=total(obs_r),
                          predicted=signed, observed=observed, error=signed-observed,
                          absolute_error=abs(signed-observed), zero_error=abs(observed),
                          absolute_error_minus_zero=abs(signed-observed)-abs(observed))
            rec[name] = dict(games=int((count > 0).sum()), states=int(mask.sum()),
                             estimates=stats.subset(key+"/"+cell+"/"+name, fields, count > 0))
    return result


def pairs(m):
    """All within-state working/failing pairs; index them back to states."""
    good, bad = [], []
    for n, _, idx in m.groups():
        for i, j in np.ndindex(n, n):
            keep = m.y[idx[:, i]] & ~m.y[idx[:, j]]
            good.extend(idx[keep, i])
            bad.extend(idx[keep, j])
    m.good, m.bad = np.asarray(good, int), np.asarray(bad, int)
    m.pair_state = m.state[m.good]


def native(m, fits, stats):
    out = {}
    for j, model in enumerate(MODELS):
        rec = out[model] = {}
        losses = {}
        for arm, x in m.x.items():
            raw = x[j]
            row = rec[arm] = {}
            for rate in (10, 20):
                margin = raw-fits[model][arm][f"tau_fpr{rate}"]
                p, fallback = choose(m, margin, native=True)
                accept = margin > 0
                info = dict(false_positives=int((accept & ~m.y).sum()),
                            missed_working=int((~accept & m.y).sum()),
                            eval_fpr=accept[~m.y].mean(), failing_picks=int((~m.y[p]).sum()),
                            fallbacks=int(fallback.sum()))
                row["pv"+str(rate)] = info
                if rate == 10 and arm in TARGETS:
                    z = margin*fits[model]["standardized"]
                    diff = z[m.good]-z[m.bad]
                    counts = np.bincount(m.pair_state, minlength=len(m.ids))
                    wins = np.bincount(m.pair_state, weights=(diff > TOL)+.5*(abs(diff) <= TOL),
                                       minlength=len(m.ids))
                    mixed = counts > 0
                    info.update(mixed_states=int(mixed.sum()),
                                mixed_discrimination=(wins[mixed]/counts[mixed]).mean()
                                if mixed.any() else None,
                                abs_margin_quantiles=dict(zip(("0", ".05", ".25", ".5", ".75",
                                                               ".95", "1"),
                                                              np.quantile(abs(z), [0, .05, .25,
                                                                                   .5, .75, .95, 1]))))
            if fits[model]["platt"] is None:
                row["losses"] = {"status": "unavailable_nonfinite_fit"}
                continue
            a, b, mu, sd = fits[model]["platt"]
            logit = a*((raw-mu)/sd)+b
            err = expit(logit)-m.y
            fields = dict(brier=err**2, mae=abs(err),
                          log_loss=np.logaddexp(0, np.where(m.y, -logit, logit)))
            losses[arm] = {k: m.total(v, True)/np.bincount(m.cg) for k, v in fields.items()}
            row["losses"] = stats.summary("loss/"+model+"/"+arm, losses[arm])
        if losses:
            for ref, targets in TARGETS.items():
                for target in targets:
                    name = target+"-"+ref
                    rec[name] = stats.summary("loss/"+model+"/"+name,
                                              {k: v-losses[ref][k] for k, v in losses[target].items()})
        else:
            rec["differences"] = {"status": "unavailable_nonfinite_fit"}
    return out


def outcomes(op, r, decision, margins=None):
    m = op.m
    pick, fallback, v, accept = decision
    base = op.p[r]
    before = op.M[r] if margins is None else margins[r]
    harmed = m.y[base] & ~m.y[pick]
    rescued = ~m.y[base] & m.y[pick]
    signed = m.total(~m.y[pick])-m.total(~m.y[base])
    require(np.array_equal(signed, m.total(harmed)-m.total(rescued)), "rescue accounting")
    switched = base != pick
    row = dict(failures=signed, harm=m.total(harmed), rescue=m.total(rescued),
               switched=m.total(switched), equal_outcome=m.total(switched & ~harmed & ~rescued),
               regret=m.total(m.regret[pick]-m.regret[base]))
    if not op.argmax:
        new = accept & (before <= 0)
        lost = ~accept & (before > 0)
        row.update(fallback=m.total(fallback), new_fallback=m.total(fallback & ~op.f[r]),
                   new_failure=m.total(new & ~m.y, True), lost_working=m.total(lost & m.y, True),
                   new_working=m.total(new & m.y, True), lost_failure=m.total(lost & ~m.y, True))
    b = before[m.good]-before[m.bad]
    a = v[m.good]-v[m.bad]
    for k, event in dict(reversed_good_to_bad=(b > TOL) & (a < -TOL),
                         reversed_bad_to_good=(b < -TOL) & (a > TOL),
                         tied_before=abs(b) <= TOL, tied_after=abs(a) <= TOL).items():
        row[k] = m.total(np.bincount(m.pair_state, weights=event, minlength=len(m.ids)))
    return row


def matrix(op, stats, key, shifts=None, margins=None, primary=False):
    rows, values = {}, {}
    for cell, (r, d) in zip(CELLS, np.ndindex(2, 2)):
        fields = outcomes(op, r, op.decide(r, d, shifts, margins), margins)
        rows[cell] = stats.summary(key+"/"+cell, fields)
        values[cell] = fields["failures"]
    h = effects(values)
    return dict(effects=stats.summary(key, h, primary, True), outcomes=rows), h


def permutations(m, whole, draws=500):
    """One reusable index plan per population and sham, shared by every transplant."""
    rng = np.random.default_rng(2026122303 if whole else 2026122301)
    plan = np.tile(m.c.astype(np.int32), (draws, 1))
    eligible = np.zeros(len(m.ids), bool)
    if whole:
        groups = defaultdict(list)
        for i, key in enumerate(zip(m.g, m.n)):
            groups[key].append(i)
        for (_, n), states in groups.items():
            if len(states) > 1:
                eligible[states] = True
                idx = m.start[states, None]+np.arange(n)
                order = rng.random((draws, len(states))).argsort(axis=1)
                plan[:, idx] = idx[order]
    else:
        for i, n in enumerate(m.n):
            if n > 1:
                eligible[i] = True
                idx = m.start[i]+np.arange(n)
                plan[:, idx] = idx[rng.random((draws, n)).argsort(axis=1)]
    return plan, dict(eligible_states=int(eligible.sum()),
                      eligible_games=int(len(np.unique(m.g[eligible]))),
                      fixed_states=int((~eligible).sum()))


def sham(op, actual, stats, key, plan, coverage):
    if not coverage["eligible_states"]:
        return dict(status="unavailable_no_permutable_states", **coverage)
    m = op.m
    by_draw = {}
    for cell, (r, d) in zip(CELLS, np.ndindex(2, 2)):
        pick, _ = choose(m, op.M[r]+op.U[d, plan])
        delta = m.y[op.p[r]].astype(float)-m.y[pick]
        # Each draw is reduced to whole games before population and Monte Carlo averaging.
        flat = m.g + len(m.games)*np.arange(len(plan))[:, None]
        by_draw[cell] = np.bincount(flat.ravel(), weights=delta.ravel(),
                                    minlength=len(plan)*len(m.games)).reshape(len(plan), -1)
    simulated = effects(by_draw)
    mean = {k: v.mean(axis=0) for k, v in simulated.items()}
    mcse = {k: v.mean(axis=1).std(ddof=1)/np.sqrt(len(plan)) for k, v in simulated.items()}
    return dict(**coverage, draws=len(plan), mcse=mcse,
                mean=stats.summary(key, mean, material=True),
                actual_minus_sham=stats.summary(key+"/difference",
                                                {k: actual[k]-v for k, v in mean.items()},
                                                material=True))


def rms(v):
    return np.sqrt(np.mean(v*v, axis=1))


def analyze_pair(dev, m, fits, target, ref, primary, pred, stats, plans):
    name = target+"-"+ref
    a = Transfer(dev, fits, target, ref)
    b = Transfer(m, fits, target, ref)
    result, values = {}, {}
    def add(label, op=b, **kwargs):
        result[label], values[label] = matrix(op, stats, name+"/"+label, **kwargs)
    add("full", primary=primary)
    add("score", shifts=b.S)
    add("threshold", shifts=b.T)
    for scale, policy, label in (("raw", "pv10", "raw"), ("logistic", "pv10", "logistic"),
                                 ("standardized", "pv20", "pv20"),
                                 ("standardized", "argmax", "argmax")):
        if scale == "logistic" and not all(v["logistic_available"] for v in fits.values()):
            result[label] = dict(status="unavailable_unstable_blind_slope")
            continue
        add(label, Transfer(m, fits, target, ref, scale, policy))
    distance = abs(b.M).mean(axis=0)
    equal = np.where(b.M > 0, distance, -distance)
    require(np.array_equal(choose(m, equal, native=True)[0], b.p), "equal-margin pick changed")
    add("equal_margin", margins=equal)
    h = values["full"]
    contrasts = dict(recipient_attenuation=h["R"]-values["equal_margin"]["R"],
                     threshold_above_half=values["threshold"]["gap"]-.5*h["gap"],
                     score_below_half=.5*h["gap"]-values["score"]["gap"])
    for attr, source in (("U", "full"), ("S", "score")):
        label = "matched_"+source
        amp, held = rms(getattr(a, attr)), rms(getattr(b, attr))
        detail = dict(fit=amp, evaluation=held)
        if np.any(amp == 0):
            result[label] = dict(status="unavailable_zero_rms", amplitude=detail)
            continue
        factor = np.sqrt(amp.prod())/amp
        add(label, shifts=getattr(b, attr)*factor[:, None])
        detail.update(factor=factor, matched_fit=amp*factor, matched_evaluation=held*factor)
        result[label]["amplitude"] = detail
        contrasts["donor_attenuation_"+source] = values[source]["D"]-values[label]["D"]
    result["comparisons"] = stats.summary(name+"/comparisons", contrasts, material=True)
    result["remainder"] = stats.summary(name+"/remainder",
                                        {k: h[k]-values["score"][k]-values["threshold"][k]
                                         for k in h}, material=True)
    threshold = (result["full"]["effects"]["gap"]["ci95"][0] > 0 and
                 all(result["comparisons"][k]["ci95"][0] > 0 for k in
                     ("threshold_above_half", "score_below_half")))
    result["threshold_account"] = "supported" if threshold else "unresolved"
    if primary:
        conclusion = "uncertain_or_scale_dependent"
        if "logistic" in values:
            lo, hi = result["full"]["effects"]["R_minus_D"]["simultaneous95"]
            l, u = result["logistic"]["effects"]["R_minus_D"]["ci95"]
            if min(lo, l) > 0:
                conclusion = "recipient_larger"
            elif max(hi, u) < 0:
                conclusion = "donor_larger"
        result["ordering"] = conclusion
    for label, (plan, coverage) in plans.items():
        result[label] = sham(b, h, stats, name+"/"+label, plan, coverage)
    result["forecast"] = score_forecast(m, b, pred, stats, name+"/forecast")
    return result


def analyze(env, dev, m, fits, predictions, draws=500, bootstrap=2000):
    pairs(m)
    stats = Paired(m.games, bootstrap)
    plans = {label: permutations(m, whole, draws)
             for label, whole in (("within_menu", False), ("within_game_size", True))}
    results = dict(models=MODELS, fit_counts=dev.counts, eval_counts=m.counts,
                   utility="archived_oracle_proxy" if env == "alfworld" else "one_step_ctg",
                   fits=fits, native=native(m, fits, stats), contrasts={})
    for ref, targets in TARGETS.items():
        for target in targets:
            name = target+"-"+ref
            pred = predictions[name]
            require(pred["reference"] == ref and pred["target"] == target and
                    pred["permitted_eval"] == [ref] and
                    np.array_equal(pred["supported"], np.isin(m.n, dev.n)), "forecast scope")
            results["contrasts"][name] = analyze_pair(
                dev, m, fits, target, ref, env == "alfworld" and name == "aware-blind",
                pred, stats, plans)
    return results, dict(games=m.games, summaries=stats.per_game)


def report(metrics):
    lines = ["# Retrospective transfers on fixed menus", "",
             "Each cell gives the mean change in failing selections per logged game. "
             "Positive values indicate harm. Rows receive the reference margins and columns "
             "supply the contextual changes. Q denotes Qwen3.5-9B and G denotes Gemma-4-31B-it.",
             "", "Intervals use paired resampling of games conditional on development fits. "
             "They omit calibration uncertainty. The ALFWorld aware versus blind primary family "
             "uses simultaneous intervals for the recipient and donor averages, interaction "
             "and difference of averages. Other comparisons are descriptive on reused episodes.",
             "", "No new trajectories are observed. ALFWorld utility is an oracle proxy. "
             "DepDAG utility uses recorded one-step cost to go. Signed-cost forecasts condition "
             "on supplied evaluation labels. Native probability losses use a single blind fit "
             "per model. The transformed hybrid scores have no probability interpretation.", ""]
    for env, summary in metrics.items():
        lines += ["## "+env, ""]
        for name, result in summary["contrasts"].items():
            lines += ["### "+name.replace("-", " versus "), "",
                      "| Transfer | QQ | QG | GQ | GG | Recipient | Donor | Interaction | Recipient minus donor |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for label in ("full", "score", "threshold", "equal_margin", "matched_full",
                          "matched_score", "logistic", "raw", "pv20", "argmax"):
                data = result[label]
                if "status" in data:
                    lines.append("| "+label+" | "+data["status"]+" |"+" |"*7)
                    continue
                cells = []
                for k in (*CELLS, "R", "D", "I", "R_minus_D"):
                    row = data["effects"][k]
                    lo, hi = row.get("simultaneous95", row["ci95"])
                    cells.append(f"{row['mean']:.4f} [{lo:.4f}, {hi:.4f}]")
                lines.append("| "+label+" | "+" | ".join(cells)+" |")
            lines += ["", "The threshold account is "+result["threshold_account"]+"."]
            if "ordering" in result:
                lines.append("The ordering across scales is "+result["ordering"].replace("_", " ")+".")
            lines += ["", "For the primary native forecasts, negative loss differences favor transfer. "
                      "The columns compare switch Brier loss to menu size and the other donor, "
                      "then signed failure absolute error to a zero-change forecast.", "",
                      "| Cell | Against size | Against other donor | Against zero |",
                      "|---|---|---|---|"]
            for cell in ("QQ", "GG"):
                rec = result["forecast"]["cells"][cell]["all"]["estimates"]
                lines.append("| "+cell+" | "+" | ".join(
                    f"{rec[k]['mean']:.4f} [{rec[k]['ci95'][0]:.4f}, {rec[k]['ci95'][1]:.4f}]"
                    for k in ("minus_size", "minus_other", "absolute_error_minus_zero"))+" |")
            lines.append("")
    lines.append("See metrics.json for all paired intervals, controls, harms, rescues, "
                 "switch and signed-cost forecasts, native losses and eligibility counts.")
    return "\n".join(lines)+"\n"


def seal(directory, name, files):
    dump(directory/name, {k: sha(directory/k) for k in sorted(files)})


def verify(directory, name, files):
    require(read(directory/name) == {k: sha(directory/k) for k in sorted(files)},
            "seal mismatch "+name)


def forecast_files(ref):
    return [f"{env}_{target}-{ref}.json" for env in SPECS for target in TARGETS[ref]]


def forecast_stage(args, directory, inputs):
    dump(directory/"inputs.json", inputs)
    fits = {}
    for ref in TARGETS:
        for env in SPECS:
            dev, view = load(args, env, ref)
            current = fit(dev, read(published(env)), fits.get(env))
            require(fits.setdefault(env, current) == current, "fit changed between forecasts")
            for target in TARGETS[ref]:
                dump(directory/f"{env}_{target}-{ref}.json", forecast(dev, view, current, target, ref))
        if ref == "blind":
            dump(directory/"fits.json", fits)
        seal(directory, ref+".seal", [*forecast_files(ref), "inputs.json", "fits.json"])
    require(provenance(args) == inputs, "inputs changed during forecast")


def forecast_inventory():
    return ["inputs.json", "fits.json", "blind.seal", "neutral.seal",
            *forecast_files("blind"), *forecast_files("neutral")]


def evaluation_stage(args, directory, inputs):
    source = args.out/"forecast"
    verify(source, "COMPLETE", ["SHA256SUMS"])
    verify_checksums(source, forecast_inventory())
    require(inputs == read(source/"inputs.json"), "input or implementation changed")
    fits = read(source/"fits.json")
    for ref in TARGETS:
        verify(source, ref+".seal", [*forecast_files(ref), "inputs.json", "fits.json"])
    predictions = {env: {} for env in SPECS}
    # Reproduce forecasts from isolated views and verify all keys before opening outcomes.
    for ref, targets in TARGETS.items():
        for env in SPECS:
            dev, view = load(args, env, ref)
            require(fit(dev, read(published(env)), fits[env]) == fits[env], "fit hash discrepancy")
            for target in targets:
                name = target+"-"+ref
                saved = read(source/f"{env}_{name}.json")
                fresh = forecast(dev, view, fits[env], target, ref)
                require(saved == json.loads(json.dumps(fresh, default=lambda x: x.tolist())),
                        "forecast reproduction "+name)
                predictions[env][name] = saved
    metrics, per_game = {}, {}
    for env in SPECS:
        dev, test = load(args, env, None)
        require(fit(dev, read(published(env)), fits[env]) == fits[env], "fit changed")
        metrics[env], per_game[env] = analyze(env, dev, test, fits[env], predictions[env])
    require(provenance(args) == inputs, "inputs changed during evaluation")
    verify_checksums(source, forecast_inventory())
    dump(directory/"inputs.json", dict(**inputs, forecast_sha256=sha(source/"SHA256SUMS")))
    dump(directory/"metrics.json", metrics)
    dump(directory/"per_game.json", per_game)
    (directory/"report.md").write_text(report(metrics))


def checksums(directory, files):
    return "".join(f"{sha(directory/name)}  {name}\n" for name in sorted(files))


def verify_checksums(directory, files):
    require((directory/"SHA256SUMS").read_text() == checksums(directory, files), "bad checksums")


def run(args):
    directory = args.out/args.stage
    if args.stage == "forecast":
        args.out.mkdir(parents=True, exist_ok=False)
    directory.mkdir(exist_ok=False)
    try:
        private = args.out/(args.stage+".private.json")
        with private.open("x") as stream:
            private.chmod(0o600)
            json.dump({k: str(v.resolve()) if isinstance(v, Path) else v
                       for k, v in vars(args).items()}, stream)
        inputs = provenance(args)
        if args.stage == "forecast":
            forecast_stage(args, directory, inputs)
            inventory = forecast_inventory()
        else:
            evaluation_stage(args, directory, inputs)
            inventory = ["inputs.json", "metrics.json", "per_game.json", "report.md"]
        (directory/"SHA256SUMS").write_text(checksums(directory, inventory))
        seal(directory, "COMPLETE", ["SHA256SUMS"])
    except Exception as exc:
        dump(directory/"FAILED", {"error": type(exc).__name__, "stage": args.stage})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("forecast", "evaluate"))
    for name in ("items-root", "archive-root", "sealed-root", "out", "protocol",
                 "design-review", "code-review"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--tag", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
