"""Descriptive follow-up to EPROC. See PROTOCOL.md for estimands and release requirements."""
from __future__ import annotations

import argparse
from fractions import Fraction
from hashlib import sha256
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
import json

import numpy as np
from scipy.optimize import linprog
from scipy.stats import t

from wf.evidence_processing.analysis import MARGIN, PAIRS, QUESTIONS, REPORTS, TASKS, tensor
from wf.evidence_processing.extensions import fit_mapping, support
from wf.evidence_processing.stimuli import LEVELS, PRIORS, families, oracle

CELLS = tuple(product(PRIORS, LEVELS))
POST = {c: oracle(c[0], [c[1]]) for c in CELLS}
PATHS = [(a, b) for a, b in combinations(CELLS, 2)
         if all(POST[a][k] == POST[b][k] for k in ('numerator', 'denominator'))]


@lru_cache(None)
def critical(n):
    return float(t.ppf(.975, n-1))


def summarize(values, mask=None):
    z = np.asarray(values, dtype=float)
    if mask is None:
        v = z.reshape(len(z), -1).mean(axis=1)
    else:
        keep = mask.sum(1) >= 3
        v = np.where(mask, z, 0)[keep].sum(1) / mask[keep].sum(1)
    n = len(v)
    if not n or not np.isfinite(v).all():
        raise ValueError("no finite panel")
    m = float(v.mean())
    ci = None
    if n > 1 and np.ptp(v) > 0:
        d = critical(n)*float(v.std(ddof=1))/np.sqrt(n)
        ci = [m-d, m+d]
    return dict(mean=m, n=n, ci95=ci)


def matching(fs):
    used, pairs = set(), []
    for i, j in combinations(range(len(fs)), 2):
        a, b = fs[i], fs[j]
        if (i not in used and j not in used and a['target'] == b['other']
                and b['target'] == a['other'] and a['wording'] == b['wording']):
            pairs.append((i, j))
            used.update((i, j))
    return pairs


def validate(panel, fs):
    if (set(panel) not in ({50}, set(PRIORS)) or not fs
            or len({f['family_id'] for f in fs}) != len(fs)
            or [f['index'] for f in fs] != list(range(len(fs)))):
        raise ValueError("invalid panel or family keys")
    for z in panel.values():
        if (z.shape != (len(fs), 5, 3, 6, 3) or not np.isfinite(z).all()
                or not np.array_equal(z[..., 2], z[..., :2].mean(-1))):
            raise ValueError("invalid oriented EPROC tensor")


BLOCKS = {'dev': ('ab',), 'c': ('c', 'ab'), 'explicit': ('explicit',)}


class Panel(dict):
    """Carries presentation through ingestion. Upstream release authority remains external."""
    def __init__(self, arrays, stage):
        super().__init__(arrays)
        self.stage = stage


def from_rows(rows, fs, stage):
    """Verify the complete design inventory of already released native runner records."""
    from wf.evidence_processing.stimuli import prompts
    if (stage not in BLOCKS or not fs or fs[0]['split'] not in ('dev', 'confirm')
            or fs != families(fs[0]['split'], len(fs))):
        raise ValueError("invalid presentation or family binding")
    keyed = {r['key']: r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError("duplicate key")
    for family in fs:
        for block in BLOCKS[stage]:
            for expected in prompts(family, block):
                item = keyed.pop(expected['key'], None)
                if item is None or any(item.get(k) != v for k, v in expected.items()
                                       if k != 'messages'):
                    raise ValueError("missing prompt or presentation drift")
    if keyed:
        raise ValueError("unexpected prompt")
    priors = (50,) if stage == 'dev' else PRIORS
    out = Panel({p: tensor(rows, p) for p in priors}, stage)
    validate(out, fs)
    return out


# 15 observed cells, each row selects one arbitrary task bias and one report value.
DESIGN = np.array([np.r_[np.eye(3)[g], np.eye(5)[k]] for g, k in product(range(3), range(5))])


@lru_cache(maxsize=4096)
def _possible(bits):
    i, j = np.where(np.frombuffer(bits, dtype=bool).reshape((15, 15)))
    if not len(i):
        return True
    mat = (DESIGN[j]-DESIGN[i]).astype(int)
    ans = linprog(np.zeros(8), A_ub=mat, b_ub=-np.ones(len(i)),
                  bounds=(None, None), method="highs")
    if ans.status == 0 and np.isfinite(ans.x).all():
        cert = np.array([round(float(a)*16) for a in ans.x], dtype=object)
        if np.all(mat @ cert < 0):
            return True
    elif ans.status == 2:
        # A nonnegative combination with total weight one that cancels every column
        # contradicts simultaneous strict inequalities. Check it with rational arithmetic.
        dual = linprog(np.zeros(len(i)), A_eq=np.vstack((mat.T, np.ones(len(i)))),
                       b_eq=np.r_[np.zeros(8), 1.], method="highs")
        if dual.status == 0 and np.isfinite(dual.x).all():
            cert = np.array([Fraction(float(a)).limit_denominator(1000000) for a in dual.x])
            if min(cert) >= 0 and sum(cert) == 1 and np.all(mat.T @ cert == 0):
                return False
    raise RuntimeError("uncertified ordering problem: "+ans.message)


def possible(item, tol=0.):
    v = np.asarray(item).reshape(15)
    if not np.isfinite(v).all() or not np.isfinite(tol) or tol < 0:
        raise ValueError("invalid ordering")
    return _possible((v[:, None]-v[None, :] > tol).tobytes())


def constraints(panel):
    x = panel[50]
    out = {}
    for tol in (0., MARGIN):
        rows = {}
        for q, form in enumerate(QUESTIONS):
            bad = np.array([[not possible(item[:, 1:, q], tol) for item in fam] for fam in x])
            rows[form] = dict(infeasible=summarize(bad), violation_mask=bad.tolist())
        for pair, (g, h) in PAIRS.items():
            for k in REPORTS:
                d = x[:, :, :, k+3]-x[:, :, :, 3]
                pos = (d[:, :, g] > tol) & (d[:, :, h] < -tol)
                neg = (d[:, :, g] < -tol) & (d[:, :, h] > tol)
                same = pos[..., :2].all(2) | neg[..., :2].all(2)
                all_maps = pos[..., :2].all((1, 2)) | neg[..., :2].all((1, 2))
                rows[f"{pair}/{k}"] = {
                    "same_direction_both_questions": summarize(same),
                    "same_direction_all_maps_both_questions": summarize(all_maps),
                    **{name: {"positive_negative": summarize(pos[..., q]),
                              "negative_positive": summarize(neg[..., q]),
                              "opposite": summarize(pos[..., q] | neg[..., q]),
                              "mean_first": summarize(d[:, :, g, q]),
                              "mean_second": summarize(d[:, :, h, q])}
                       for q, name in enumerate(QUESTIONS)}}
        out[str(tol)] = rows
    return out


def level(panel, c, g, q):
    p, k = c
    return panel[p][:, :, g, k+3, q]


def features(z):
    return np.stack([np.ones_like(z), z, np.abs(z)], axis=-1)


class Forecast:
    """Fit on development. predict() accepts only neutral scores and design fields."""
    def __init__(self, train, q):
        self.map = fit_mapping(train, q) if len(train) == 5 else None
        self.bias, self.coef, self.grid, self.offset, self.coverage = {}, {}, {}, {}, {}
        base = train[50][..., 1:, q]
        n = base[:, :, 2]
        if self.map and self.map['pass']:
            a, b = self.map["supported_indices"]
            self.x = np.arange(a, b+1, dtype=float)-4
            self.y = np.asarray(self.map["ordinates"][a:b+1])
            if not (np.diff(self.y) > 0).all():
                raise ValueError("noninvertible readout")
        for g in (0, 1):
            shifts = base[:, :, g]-n
            self.bias[g] = shifts[..., 2].mean()
            self.coef[g] = np.linalg.lstsq(features(n).reshape(-1, 3), shifts.ravel(), rcond=None)[0]
            self.grid[g] = {(p, k): (level(train, (p, k), g, q)-level(train, (p, k), 2, q)).mean()
                            for p, k in product(train, LEVELS)}
            if self.map and self.map['pass']:
                z = self.inverse(base[:, :, g, 2])-self.inverse(n[..., 2])
                mask = np.isfinite(z)
                self.coverage[g] = support(mask)
                if self.coverage[g]['pass']:
                    self.offset[g] = summarize(z, mask)['mean']

    def inverse(self, s):
        return np.interp(s, self.y, self.x, left=np.nan, right=np.nan)

    def predict(self, neutral, g, c):
        out = {"bias": np.full_like(neutral, self.bias[g]),
               "confidence": features(neutral) @ self.coef[g],
               "response": np.full_like(neutral, self.grid[g][c])}
        if g in self.offset:
            v = self.inverse(neutral)+self.offset[g]
            out["nonlinear"] = np.interp(v, self.x, self.y, left=np.nan, right=np.nan)-neutral
        return out


def predict_pair(fit, train, q, specs, indices=None):
    preds, masks = [], []
    for g, c, neutral in specs:
        preds.append(fit.predict(neutral, g, c))
        check = fit.predict(level(train, c, 2, q), g, c)
        if 'nonlinear' in check:
            masks.append(np.isfinite(check['nonlinear']))
    names = sorted(preds[0].keys() & preds[1].keys())
    i, j = (slice(None), slice(None)) if indices is None else indices
    delta = {k: preds[0][k][i]-preds[1][k][j] for k in names}
    info, mask = {"status": "no supported fit or offset"}, None
    if 'nonlinear' in delta:
        dev = support(masks[0] & masks[1])
        mask = np.isfinite(delta['nonlinear'])
        family_mask = np.isfinite(preds[0]['nonlinear']) & np.isfinite(preds[1]['nonlinear'])
        test = support(family_mask)
        dyads = support(mask) if indices is not None else None
        if dyads is not None:
            dyads['n_dyads'] = dyads.pop('n_families')
        ok = dev['pass'] and test['pass'] and (dyads is None or dyads['pass'])
        info = dict(status='supported' if ok else 'insufficient coverage', development_families=dev,
                    evaluation_families=test, evaluation_dyads=dyads, joint_mask=mask.tolist())
        if not ok:
            mask = None
    return delta, info, mask


def losses(all_losses, mask=None, *, include_map=False):
    out = {}
    for name, loss in all_losses.items():
        if name == 'nonlinear' and mask is None and not include_map:
            continue
        out[name] = {k: summarize(x, mask) for k, x in loss.items()}
        if name != 'response':
            out["response_minus_"+name] = {k: summarize(all_losses["response"][k].astype(float)-x, mask)
                                           for k, x in loss.items()}
    return out


def comparison(data, info, mask):
    return dict(full=losses(data), nonlinear_support=info,
                matched=None if mask is None else losses(data, mask))


def equivalent(panel, q, fit=None, train=None):
    if set(panel) != set(PRIORS):
        return None
    rows = {}
    for a, b in PATHS:
        na, nb = (level(panel, c, 2, q) for c in (a, b))
        ref = na-nb
        for g in (0, 1):
            named = level(panel, a, g, q)-level(panel, b, g, q)
            diff = named-ref
            row = dict(paths=[a, b], posterior=POST[a]['posterior'], task=TASKS[g],
                       named=summarize(named), neutral=summarize(ref),
                       difference=summarize(diff), absolute=summarize(abs(diff)),
                       order_reversal=summarize(named*ref < 0), item_delta=diff.tolist())
            if fit:
                pred, info, mask = predict_pair(fit, train, q, [(g, a, na), (g, b, nb)])
                data = {name: dict(mae=abs(v-diff), mse=(v-diff)**2) for name, v in pred.items()}
                row['forecast'] = comparison(data, info, mask)
            rows[f"{TASKS[g]}/{a}/{b}"] = row
    return rows


def regret(margin, left, right):
    q = (1+np.sign(margin))/2
    return np.maximum(left, right)-(q*left+(1-q)*right)


def ranking(panel, fs, q, fit=None, train=None):
    if any(getattr(z, 'stage', None) == 'explicit' for z in (panel, train)):
        raise ValueError("ranking needs a frequency base")
    pairs = matching(fs)
    out = dict(dyads=pairs, n_dyads=len(pairs), unused=len(fs)-2*len(pairs), cells={})
    if not pairs:
        return out
    i, j = np.array(pairs).T
    raw, full, unrestricted_map = [], [], True
    for k, l, g in product(LEVELS, LEVELS, (0, 1)):
        a, b, h = (50, k), (50, l), 1-g
        all_u, all_v = level(panel, a, 2, q), level(panel, b, 2, q)
        u, v = all_u[i], all_v[j]
        base = u-v
        pred = predict_pair(fit, train, q, [(g, a, all_u), (h, b, all_v)], (i, j)) if fit else None
        x, y = level(panel, a, g, q)[i], level(panel, b, h, q)[j]
        named = x-y
        pl, pr = POST[a]['posterior'], POST[b]['posterior']
        r0, r1 = regret(base, pl, pr), regret(named, pl, pr)
        change = r1-r0
        switch = base*named < 0
        measures = dict(neutral_margin=base, named_margin=named, left_shift=x-u, right_shift=y-v,
                        neutral_tie=base == 0, named_tie=named == 0, switch=switch, neutral_regret=r0,
                        named_regret=r1, regret_change=change, harmful=change > 0, helpful=change < 0)
        raw.append(measures)
        row = {key: summarize(val) for key, val in measures.items()}
        if fit:
            shifts, info, mask = pred
            shifts['neutral_only'] = np.zeros_like(base)
            unrestricted_map &= mask is not None and bool(mask.all())
            data = {}
            for name, z in shifts.items():
                margin = base+z
                flip = base*margin < 0
                err = regret(margin, pl, pr)-r1
                data[name] = dict(switch_error=flip != switch, false_positive=flip & ~switch,
                                  false_negative=~flip & switch, regret_mae=abs(err),
                                  regret_mse=err**2, margin_mae=abs(margin-named))
            row["forecast"] = comparison(data, info, mask)
            full.append(data)
        side = "left" if g == 0 else "right"
        out["cells"][f"{k}/{l}/{side}"] = row
    out["overall"] = {key: summarize(np.stack([d[key] for d in raw], axis=2)) for key in raw[0]}
    if fit:
        names = ['bias', 'confidence', 'response', 'neutral_only'] + (['nonlinear'] if unrestricted_map else [])
        totals = {name: {key: np.stack([z[name][key] for z in full], axis=2)
                         for key in full[0][name]} for name in names}
        out["full_forecast"] = losses(totals, include_map=unrestricted_map)
    return out


def fit_lock(train, train_fs, identity):
    """Generate development-only fit bytes for upstream sealing before confirmation scoring."""
    from wf.evidence_processing.report import MODEL_TAGS
    validate(train, train_fs)
    keys = ('development_release_sha256', 'plan_sha256', 'manifest_sha256',
            'numerical_path_sha256', 'native_source_sha256')
    def digest_ok(v):
        return isinstance(v, str) and len(v) == 64 and set(v) <= set("0123456789abcdef")
    if (not isinstance(identity, dict) or identity.get('model') not in MODEL_TAGS
            or any(not digest_ok(identity.get(k)) for k in keys)
            or identity.get('stage') not in BLOCKS
            or getattr(train, 'stage', None) != identity['stage']
            or set(train) != ({50} if identity['stage'] == 'dev' else set(PRIORS))
            or type(identity.get('n_confirm')) is not int or identity['n_confirm'] < 120
            or identity['n_confirm'] % 12 or train_fs != families('dev')):
        raise ValueError("missing or invalid release identity")
    result = dict(identity={k: v for k, v in identity.items() if k != 'fit_sha256'},
                  code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  protocol_sha256=sha256(Path(__file__).with_name('PROTOCOL.md').read_bytes()).hexdigest(),
                  training_sha256={p: sha256(np.asarray(x, dtype='<f8').tobytes()).hexdigest()
                                   for p, x in train.items()}, fits={})
    for q, form in enumerate(QUESTIONS):
        fit = Forecast(train, q)
        result['fits'][form] = dict(mapping=fit.map, offset_support=fit.coverage, offsets=fit.offset,
                                  bias=fit.bias, confidence=fit.coef,
                                  grid={str(g): {str(c): a for c, a in b.items()} for g, b in fit.grid.items()})
    return json.dumps(result, sort_keys=True, default=encode, allow_nan=False, separators=(',', ':')).encode()


def forecast_lock(train, train_fs, neutral, fs, identity):
    """Serialize all neutral-conditioned single-opportunity shifts before named scores open."""
    digest = sha256(fit_lock(train, train_fs, identity)).hexdigest()
    if (identity.get('fit_sha256') != digest or identity['n_confirm'] != len(fs)
            or set(train) != set(neutral) or train_fs != families('dev')
            or fs != families('confirm', len(fs))
            or {f['box'] for f in fs} & {f['box'] for f in train_fs}):
        raise ValueError("invalid forecast split or identity")
    result = {'identity': identity, 'family_ids': [f['family_id'] for f in fs],
              'pairs': [] if train.stage == 'explicit' else matching(fs), 'shifts': {}, 'inputs': {}}
    for p in sorted(train):
        n = neutral[p]
        if (n.shape != (len(fs), 5, 6, 3) or not np.isfinite(n).all()
                or not np.array_equal(n[..., 2], n[..., :2].mean(-1))):
            raise ValueError("expected only complete neutral scores")
        result['inputs'][p] = [sha256(np.asarray(a, dtype='<f8').tobytes()).hexdigest()
                               for a in (train[p], n)]
    for q, form in enumerate(QUESTIONS):
        fit = Forecast(train, q)
        for g, p, k in product((0, 1), sorted(train), LEVELS):
            pred = fit.predict(neutral[p][:, :, k+3, q], g, (p, k))
            result['shifts'][f'{form}/{g}/{p}/{k}'] = {
                key: np.where(np.isfinite(v), v, None).tolist() for key, v in pred.items()}
    return json.dumps(result, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def analyze(panel, fs, train=None, train_fs=None, *, base=True, identity=None, lock_sha256=None):
    validate(panel, fs)
    if train is not None:
        validate(train, train_fs)
        if (set(train) != set(panel) or any(f['split'] != 'dev' for f in train_fs)
                or any(f['split'] != 'confirm' for f in fs)
                or {f['box'] for f in fs} & {f['box'] for f in train_fs}):
            raise ValueError("incompatible or overlapping data")
        if getattr(panel, 'stage', None) not in BLOCKS or panel.stage != getattr(train, 'stage', None):
            raise ValueError("unbound or mixed presentation")
        lock = forecast_lock(train, train_fs, {p: x[:, :, 2] for p, x in panel.items()}, fs, identity)
        if sha256(lock).hexdigest() != lock_sha256:
            raise ValueError("missing or changed prospective forecast lock")
    if getattr(panel, 'stage', None) == 'explicit' and base:
        raise ValueError("ranking needs a frequency base")
    if train is None and fs != families('dev'):
        raise ValueError("descriptive mode requires development families")
    out = {"family_ids": [f["family_id"] for f in fs],
           "mode": "held-out conditional on external release" if train is not None else "descriptive",
           "identity": identity, "lock_sha256": lock_sha256}
    if base:
        out["constraints"] = constraints(panel)
    for q, form in enumerate(QUESTIONS):
        fit = Forecast(train, q) if train is not None else None
        row = {"equivalent": equivalent(panel, q, fit, train)}
        if base:
            row["ranking"] = ranking(panel, fs, q, fit, train)
        if fit:
            row['fit'] = dict(mapping=fit.map, offset_support=fit.coverage, offsets=fit.offset,
                              bias=fit.bias, confidence=fit.coef,
                              grid={str(g): {str(c): a for c, a in b.items()} for g, b in fit.grid.items()})
        out[form] = row
    return out


def admitted_development(root, model, stage, released):
    """Read only released sealed development analyses. Gate preflight precedes any score access."""
    import gzip
    from wf.evidence_processing import report
    from wf.evidence_processing.stimuli import prompts
    chain = ('smoke', 'dev', 'c', 'explicit')
    if stage not in chain[1:] or model not in report.MODEL_TAGS:
        raise ValueError("unknown model or stage")
    chain = chain[:chain.index(stage)+1]
    gates = {}
    for part in chain:
        folder = Path(root)/model/part
        seal = folder/'SHA256SUMS'
        if (part not in released or seal.is_symlink()
                or sha256(seal.read_bytes()).hexdigest() != released[part]):
            raise ValueError("missing or changed release binding")
        gatefile = folder/'gates.json'
        if gatefile.is_symlink():
            raise ValueError("linked gate")
        gate = json.loads(gatefile.read_text(), object_pairs_hook=report._no_duplicates)
        if (gate['stage'] != part or gate['model'] != model or gate['pass'] is not True
                or gate['reasons'] or gate['repeat_status'] != 'pass'
                or gate['precision_status'] not in ('pass', 'infeasible')
                or gate['scope'] not in ('sampled_precision_checked', 'computation_specific')
                or (gate['precision_status'] == 'infeasible' and
                    (not gate['precision_reason'].strip() or gate['scope'] != 'computation_specific'))):
            raise ValueError(f"{part} not assessable")
        if part == 'dev' and 'c' in chain and gate['triggers']['c'] is not True:
            raise ValueError("prior trigger absent")
        if f"{sha256(gatefile.read_bytes()).hexdigest()}  gates.json" not in seal.read_text().splitlines():
            raise ValueError("gate not sealed")
        gates[part] = gate
    for part in chain:
        if report._verified_seal(Path(root)/model/part, part) != released[part]:
            raise ValueError("seal changed")
        folder = Path(root)/model/part
        metrics = json.loads((folder/'metrics.json').read_text(), object_pairs_hook=report._no_duplicates)
        earlier = {s: gates[s] for s in report.PREREQS.get(part, ())}
        if (metrics['gate'] != gates[part] or metrics['earlier_gates'] != earlier
                or (any(g['scope'] == 'computation_specific' for g in earlier.values())
                    and gates[part]['scope'] != 'computation_specific')):
            raise ValueError("predecessor gate or scope mismatch")
    if 'c' in chain:
        def base_records(part):
            with gzip.open(Path(root)/model/part/'families.jsonl.gz', 'rt') as f:
                grouped = {}
                for line in f:
                    unit = json.loads(line, object_pairs_hook=report._no_duplicates)
                    for record in unit['records']:
                        if record['panel'] == 'ab':
                            key = (unit['family_id'], record['key'])
                            if key in grouped:
                                raise ValueError("duplicate base record")
                            grouped[key] = record
                return grouped
        baseline = base_records('dev')
        if not baseline or base_records('c') != baseline:
            raise ValueError("reused development scores changed")
    fs = families('dev')
    blocks = BLOCKS[stage]
    rows = []
    lookup = {f['family_id']: f for f in fs}
    with gzip.open(Path(root)/model/stage/'families.jsonl.gz', 'rt') as f:
        for line in f:
            unit = json.loads(line, object_pairs_hook=report._no_duplicates)
            fam = lookup.pop(unit['family_id'])
            expected = {r['key']: r for block in blocks for r in prompts(fam, block)}
            for record in unit['records']:
                native = expected.pop(record['key'])
                if any(record[k] != native[k] for k in ('panel', 'prior', 'mapping', 'task', 'history',
                                                         'question', 'polarity', 'kind', 'truth')):
                    raise ValueError("record binding")
                native.pop("messages")
                rows.append(dict(native, score={"L_raw": record["L_raw"], "mass": record["mass"]}))
            if expected:
                raise ValueError("missing prompt")
    if lookup:
        raise ValueError("missing family")
    return from_rows(rows, fs, stage), fs, gates


def encode(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def main():
    p = argparse.ArgumentParser(description="Only for externally released sealed EPROC development panels")
    p.add_argument('analysis_root', type=Path)
    p.add_argument('model')
    p.add_argument('stage', choices=('dev', 'c', 'explicit'))
    p.add_argument('release_json', type=Path, help='trusted model -> stage -> SHA256 of SHA256SUMS')
    p.add_argument('output', type=Path)
    args = p.parse_args()
    release = json.loads(args.release_json.read_text())[args.model]
    panel, fs, gates = admitted_development(args.analysis_root, args.model, args.stage, release)
    result = analyze(panel, fs, base=args.stage == 'dev')
    result.update(gates=gates, source_seals={s: release[s] for s in gates}, model=args.model, stage=args.stage)
    with args.output.open('x') as stream:
        json.dump(result, stream, allow_nan=False, default=encode)


if __name__ == "__main__":
    main()
