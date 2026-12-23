"""ADR scorer: the code-token readout, the refusing token gate, the prompt audit and the job stages.

Design: `notes/research/paperA_cpu/designs/ADR_action_dependent_relevance.md`, section 4 (readout and scoring rule),
section 5 (G-TOK, the prompt audit, gates frozen before any goal prompt) and section 7 (pace). Ported from the
design-time scorer core (`adr_score_core.py`): the per-code score is the logsumexp of the next-token log-probabilities
of that code's single-token forms at the first assistant position (the natural form, plus the other of the bare and
leading-space pieces when that is a single, distinct token); the two-code mass is the total probability of all forms
of both codes, recorded per prompt.

Templates are pinned as in LS (`wf.research.ls.models.ROSTER`): Qwen models with thinking off and the empty think
block, Gemma with the empty thought channel, Mistral with the system text in the last user turn (its own template).
The rendered generation prompt must end with the roster's pinned ending and must tokenize to the template's own ids;
otherwise the job stops (a template problem, not a model property: no status marker is written).

G-TOK (refusing; marks "not assessable (refused: tokenization)"): every code letter has a single-token natural form,
the same id in every prompt, decoding to the letter. It is computed on all 14 letters over every prompt of the smoke
partition (smoke job) and of the dev gate pilot (main job); the forms of the two must agree. In addition, every
scored prompt (dev and confirmatory) checks that the natural form of each of its two codes is that id.

Stages (one folder per stage under <root>/<model>/; a family file is written atomically and the done file last):
  smoke  every cell of the 2 smoke families (dev targets; decision of 22 Dec): shapes, ranges, NaN and timing only;
         writes smoke/smoke.json last. Its goal-cell scores are never read by a gate or an analysis.
  dev    the 33 goal-free gate cells of the 32 dev families (2,112 prompts); dev/DONE.json last.
  audit  the prompt audit on 64 dev prompts (greedy, 8 new tokens); audit.json.
  gates  gates.json, written atomically from the dev files only (wf.research.adr.gate), never rewritten.
  conf   the 836 confirmatory families x 107 cells x 2 mappings (178,904 prompts), only if gates.json says admitted;
         conf/DONE.json last.
  main   dev, audit, gates, conf in that order, in one process (one model load).

Prompt audit selection (clarification of design section 5, decision of 22 Dec): 64 dev gate prompts drawn
deterministically with the seed AUDIT_SEED, stratified evenly across the 33 gate cells: every cell gives one prompt
and 31 cells, drawn with the seed, give a second; within a cell the (family, mapping) prompts are drawn without
replacement. `audit_selection()` is pinned by a test.

Resume: a family whose file exists is skipped only if its unit hash (`items.unit_hash`), run id, model, revision and
device equal the stage's run_meta.json; any difference refuses (SystemExit) rather than mixing runs. run_meta.json
holds the run id (made at the first start of the stage) and refuses a changed commit, model, revision, device,
stack, parameters addendum, item files or code forms. SIGUSR1 and SIGTERM stop the job between families with exit
code 3 (STOP_EXIT); the files are then consistent and the next job resumes. A G-TOK refusal exits with code 4.

Exit codes: 0 stage done (or nothing to do), 3 clean stop, 4 refused (tokenization), 1 any other refusal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import statistics
import subprocess
import time
import uuid
from pathlib import Path
from typing import Callable

from wf.research.adr import items as A
from wf.research.adr import params as PR

STOP_EXIT = 3
REFUSED_EXIT = 4
SCORE_STAGES = ('smoke', 'dev', 'conf')
STAGE_PART = {'smoke': ('smoke', 'full'), 'dev': ('dev', 'gate'), 'conf': ('conf', 'full')}
AUDIT_N, AUDIT_NEW_TOKENS, AUDIT_SEED = 64, 8, 'ADR-audit-v1'
LP_TOL, MASS_TOL = 1e-4, 1e-4
# SHA-256 of items_file_text() per partition: the design-time item files (also pinned in tests/test_adr_items.py)
ITEMS_SHA256 = {'smoke': 'c396bcbf946694408a694d11ef6da9000ce7695f2af751d032d420a808aa91f6',
                'dev': 'd9f7f11c18645544f51fa13357bda61e520d4eab0bfe042195cab80d14ffa1f5',
                'conf': 'df79e125fe37a3f2b3d1b69147aacaba58e090c160d6e1d7dfbd4e8c31c96f09'}
GUARD_KEYS = ('stage', 'partition', 'which', 'model', 'revision', 'commit', 'device', 'env', 'params_sha256',
              'items_sha256', 'forms')
MEDIAN_STAGES = ('B', 'O', 'S')


class Refused(Exception):
    """G-TOK failure: the model is marked "not assessable (refused: tokenization)"."""


# ============================================================================ pure scoring rule (design-time core)
def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def score_prompt(next_logprobs, forms):
    """next_logprobs: token id -> log-probability at the first assistant position (at least the form ids).
    forms: code letter -> list of token ids (single-token forms). Returns ({code: score}, two-code mass)."""
    scores = {c: logsumexp([next_logprobs[i] for i in ids]) for c, ids in forms.items()}
    mass = sum(math.exp(next_logprobs[i]) for ids in forms.values() for i in ids)
    return scores, mass


def float_check(where, scores, mass, lp_top, form_lps):
    vals = list(scores.values()) + list(form_lps.values()) + [mass, lp_top]
    if not all(isinstance(v, float) and math.isfinite(v) for v in vals):
        raise SystemExit(f'{where}: non-finite score {scores}, mass {mass}, top {lp_top}')
    if any(v > LP_TOL for v in scores.values()) or lp_top > LP_TOL:
        raise SystemExit(f'{where}: log-probability above 0: {scores}, top {lp_top}')
    if not (0.0 <= mass <= 1.0 + MASS_TOL):
        raise SystemExit(f'{where}: two-code mass {mass} outside [0, 1]')
    if any(v > lp_top + LP_TOL for v in form_lps.values()):
        raise SystemExit(f'{where}: a code form has a log-probability above the top token ({form_lps}, top {lp_top})')


# ============================================================================ tokenization and G-TOK
def enc(tok, text):
    x = tok.encode(text, add_special_tokens=False)
    return list(x.tolist() if hasattr(x, 'tolist') else x)


def tail(tok, prefix, s, a=None):
    """The ids that encode(prefix + s) adds after encode(prefix) (`a`, if already known); None if the prefix's ids
    change."""
    a = enc(tok, prefix) if a is None else a
    b = enc(tok, prefix + s)
    return b[len(a):] if b[:len(a)] == a else None


def _ids(x):
    if hasattr(x, 'keys') and 'input_ids' in x:
        x = x['input_ids']
    if hasattr(x, 'tolist'):
        x = x.tolist()
    if x and isinstance(x[0], list):
        x = x[0]
    return list(x)


def prefix(tok, spec, rec):
    """(ids, text) of the generation prompt of one record in the model's own template with the LS pins."""
    msgs = A.messages(rec)
    kw = dict(spec.template_kwargs)
    ids = _ids(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw))
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    if spec.gen_ending and not text.endswith(spec.gen_ending):
        raise SystemExit(f'{spec.tag}: generation prompt ends with {text[-60:]!r}, not the pinned {spec.gen_ending!r}')
    if enc(tok, text) != ids:
        raise SystemExit(f"{spec.tag}: the template's ids differ from the tokenization of its rendered text")
    return ids, text


def gtok_check(tok, prefixes, letters=A.CODE_CANDIDATES):
    """G-TOK over prefix texts (port of the design-time token check). Per letter: natural id (single token, same in
    every prompt, decoding to the letter) and the alternative form (the other of bare / leading-space piece, if a
    single distinct token). Pass = every letter has a natural form."""
    res = {}
    pre_ids = [enc(tok, p) for p in prefixes]
    for c in letters:
        nat, sp, ok = set(), set(), True
        for p, a in zip(prefixes, pre_ids):
            t, ts = tail(tok, p, c, a), tail(tok, p, ' ' + c, a)
            if t is None or len(t) != 1 or tok.decode(t).strip() != c:
                ok = False
            nat.add(tuple(t) if t else None)
            sp.add(tuple(ts) if ts else None)
        nat_id = list(nat)[0][0] if (ok and len(nat) == 1) else None
        alt = None
        if len(sp) == 1 and list(sp)[0] and len(list(sp)[0]) == 1 and list(sp)[0][0] != nat_id:
            alt = list(sp)[0][0]
        if alt is None:                       # bare piece when the natural one is the leading-space piece
            bare = enc(tok, c)
            if len(bare) == 1 and bare[0] != nat_id:
                alt = bare[0]
        if nat_id is None:
            alt = None
        res[c] = dict(natural_single_stable=nat_id is not None, natural_id=nat_id,
                      natural_piece=tok.convert_ids_to_tokens(nat_id) if nat_id is not None else None,
                      alternative_id=alt, alternative_piece=tok.convert_ids_to_tokens(alt) if alt is not None else None,
                      forms=[x for x in (nat_id, alt) if x is not None])
    return {'letters': res, 'n_prompts': len(prefixes), 'G-TOK_pass': all(r['natural_single_stable'] for r in res.values())}


def forms_of(gtok):
    return {c: list(r['forms']) for c, r in gtok['letters'].items()}


# ============================================================================ backends
class HFBackend:
    """The model in the roster spec (LS loader: bfloat16, SDPA, loading check, everything on the GPU)."""

    def __init__(self, model):
        from wf.research.ls import score as LSS
        from wf.research.ls.models import ROSTER
        self.spec = ROSTER[model]
        self.tok, self.model, self.load_info = LSS.load_model(self.spec)
        self.revision = self.spec.revision
        self.device = LSS.gpu_name()
        self.env = LSS.environment(self.model)

    def next_logprobs(self, ids, form_ids, rec=None):
        import torch
        dev = next(self.model.parameters()).device
        with torch.no_grad():
            x = torch.tensor([ids], device=dev)
            try:
                logits = self.model(input_ids=x, logits_to_keep=1).logits[0, -1]
            except TypeError:                  # a class without logits_to_keep: full logits, same last position
                logits = self.model(input_ids=x).logits[0, -1]
        lp = torch.log_softmax(logits.float(), dim=-1)
        top = int(torch.argmax(lp).item())
        return {i: float(lp[i].item()) for i in form_ids}, top, float(lp[top].item())

    def generate(self, ids, n, rec=None):
        import torch
        dev = next(self.model.parameters()).device
        x = torch.tensor([ids], device=dev)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        with torch.no_grad():
            out = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n,
                                      do_sample=False, pad_token_id=pad)
        return out[0, len(ids):].tolist()


def make_backend(kind, model):
    if kind == 'hf':
        return HFBackend(model)
    if kind == 'mock':
        if os.environ.get(PR.TEST_ENV) != '1':
            raise SystemExit('the mock backend runs only in the tests')
        from wf.research.adr import mock
        return mock.MockBackend.from_env(model)
    raise SystemExit(f'unknown backend {kind}')


# ============================================================================ files
def write_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + '\n')
    os.replace(tmp, path)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    here = Path(__file__).resolve().parents[3]
    try:
        c = subprocess.run(['git', '-C', str(here), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
        d = subprocess.run(['git', '-C', str(here), 'status', '--porcelain', '--untracked-files=no'],
                           capture_output=True, text=True, check=True)
        return c.stdout.strip() + ('-dirty' if d.stdout.strip() else '')
    except Exception:  # noqa: BLE001
        return 'unknown'


def items_sha256():
    """Verify the item files against the design-time hashes; refuse on any difference."""
    got = {p: hashlib.sha256(A.items_file_text(A.families(p)).encode()).hexdigest() for p in A.PARTITIONS}
    if got != ITEMS_SHA256:
        raise SystemExit(f'item files differ from the pinned design-time files: {got}')
    return got


def mdir(root, model):
    return Path(root) / model


def sdir(root, model, stage):
    return mdir(root, model) / stage


def done_path(root, model, stage):
    return sdir(root, model, stage) / ('smoke.json' if stage == 'smoke' else 'DONE.json')


def gates_path(root, model):
    return mdir(root, model) / 'gates.json'


def check_meta(d, meta):
    """Write run_meta.json at the first start; refuse a resumed job whose guard fields differ. Returns the run id."""
    mp = Path(d) / 'run_meta.json'
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in GUARD_KEYS:
            if old.get(k) != meta.get(k):
                raise SystemExit(f'{mp}: {k} changed since the saved work ({old.get(k)!r} -> {meta.get(k)!r})')
        return old['run_id']
    rec = dict(meta, run_id=uuid.uuid4().hex, started=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    write_atomic(mp, rec)
    return rec['run_id']


def family_file(d, fam):
    return Path(d) / f"{fam['id']}.json"


def load_family(d, fam, which, run_id, meta):
    """The family's record if it exists; None if not. Refuses a file from another run, device or prompt set."""
    p = family_file(d, fam)
    if not p.exists():
        return None
    try:
        rec = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError) as e:
        raise SystemExit(f'{p}: unreadable family file ({e}); written atomically, so this is not a partial write')
    uh = A.unit_hash(fam, which)
    if rec.get('unit_hash') != uh:
        raise SystemExit(f'{p}: unit hash differs from the current prompts: the prompts changed; refused')
    for k, v in (('run_id', run_id), ('model', meta['model']), ('revision', meta['revision']),
                 ('device', meta['device']), ('fam_sha', A.fam_sha(fam)), ('which', which)):
        if rec.get(k) != v:
            raise SystemExit(f'{p}: {k} {rec.get(k)!r} differs from this run ({v!r}); refused')
    need = {A.prompt_key(c, j) for c in A.cell_list(which) for j in A.MAPPINGS}
    if set(rec.get('prompts', {})) != need:
        raise SystemExit(f'{p}: prompt keys differ from the cell list {which!r}; refused')
    return rec


# ============================================================================ scoring
def score_record(be, forms, rec, check_natural=True):
    ids, text = prefix(be.tok, be.spec, rec)
    codes = (rec['target_code'], rec['other_code'])
    if check_natural:
        for c in codes:
            t = tail(be.tok, text, c, ids)
            if t is None or t != forms[c][:1]:
                raise Refused(f"{rec['fid']} {rec['prompt_key']}: natural form of {c} is {t}, not {forms[c][:1]}")
    fsel = {c: forms[c] for c in sorted(codes)}
    lp, top, lp_top = be.next_logprobs(ids, [i for ids_ in fsel.values() for i in ids_], rec)
    scores, mass = score_prompt(lp, fsel)
    float_check(f"{rec['fid']} {rec['prompt_key']}", scores, mass, lp_top, lp)
    return dict(scores=scores, mass=mass, top=top, lp_top=lp_top, n_tok=len(ids)), text


def stage_meta(be, root, model, stage, params, forms):
    part, which = STAGE_PART[stage]
    return dict(stage=stage, partition=part, which=which, model=model, revision=be.revision, commit=git_commit(),
                device=be.device, env=be.env, params_sha256=params.sha256, items_sha256=items_sha256(),
                forms=forms, params=params.record())


def run_gtok(be, root, model, stage, params):
    """G-TOK on every prompt of the stage's partition (smoke: all cells; dev: gate cells). Refuses on failure."""
    part, which = STAGE_PART[stage]
    out = mdir(root, model) / f'gtok_{stage}.json'
    if out.exists():
        g = json.loads(out.read_text())
    else:
        recs = A.build(part, which)
        pre = [prefix(be.tok, be.spec, r)[1] for r in recs]
        g = gtok_check(be.tok, pre)
        g.update(stage=stage, model=model, revision=be.revision, device=be.device,
                 prompt_tokens_mean=statistics.mean(len(enc(be.tok, p)) for p in pre[:428]),
                 tail_example=pre[0][-80:])
        write_atomic(out, g)
    if not g['G-TOK_pass']:
        bad = [c for c, r in g['letters'].items() if not r['natural_single_stable']]
        raise Refused(f'G-TOK failed on {stage} prompts for letters {bad}')
    other = mdir(root, model) / ('gtok_smoke.json' if stage == 'dev' else 'gtok_dev.json')
    if other.exists():
        o = json.loads(other.read_text())
        if o['G-TOK_pass'] and forms_of(o) != forms_of(g):
            raise Refused(f'code forms differ between the smoke and the dev prompts: {forms_of(o)} vs {forms_of(g)}')
    return forms_of(g)


def stage_forms(be, root, model, stage, params):
    if stage in ('smoke', 'dev'):
        return run_gtok(be, root, model, stage, params)
    p = mdir(root, model) / 'gtok_dev.json'
    if not p.exists():
        raise SystemExit(f'{model}: no gtok_dev.json; the confirmatory stage needs the dev token gate')
    g = json.loads(p.read_text())
    if not g['G-TOK_pass']:
        raise Refused('G-TOK failed on the dev prompts')
    return forms_of(g)


def gates_admit(root, model):
    """(admitted, gates record) from gates.json, after checking it was computed from the finished dev run."""
    gp = gates_path(root, model)
    if not gp.exists():
        raise SystemExit(f'{model}: gates.json does not exist; no confirmatory prompt is scored before the gates')
    g = json.loads(gp.read_text())
    dd = done_path(root, model, 'dev')
    if not dd.exists() or g.get('dev_done_sha256') != file_sha(dd):
        raise SystemExit(f'{model}: gates.json was not computed from the finished dev run; refused')
    return bool(g['gates']['admitted']), g


def score_stage(be, root, model, stage, params, stop: Callable[[int], bool] = lambda n: False, fams=None):
    """Score one stage, resumably. Returns 0 (done or nothing to do) or STOP_EXIT. `fams` (tests only) limits the
    families; a limited run writes no done file."""
    part, which = STAGE_PART[stage]
    if fams is not None and os.environ.get(PR.TEST_ENV) != '1':
        raise SystemExit('a family subset is allowed only in the tests')
    if stage == 'conf':
        admitted, _ = gates_admit(root, model)
        if not admitted:
            print(f'{model}: not admitted on dev (G-TOK, G-MASS, G-MAP or G-DET failed): confirmatory not scored')
            return 0
    d = sdir(root, model, stage)
    if done_path(root, model, stage).exists():
        verify_done(root, model, stage)
        return 0
    forms = stage_forms(be, root, model, stage, params)
    meta = stage_meta(be, root, model, stage, params, forms)
    d.mkdir(parents=True, exist_ok=True)
    run_id = check_meta(d, meta)
    allf = A.families(part) if fams is None else fams
    n_new = 0
    for fam in allf:
        if load_family(d, fam, which, run_id, meta) is not None:
            continue
        if stop(n_new):
            return STOP_EXIT
        t0 = time.time()
        prompts, tail_text = {}, None
        for rec in A.family_records(fam, which):
            if stage == 'dev' and not rec['gate']:
                raise SystemExit(f"{rec['prompt_key']}: a goal cell in the dev gate pilot; refused")
            if stage == 'conf' and not gates_path(root, model).exists():
                raise SystemExit('a confirmatory prompt before gates.json exists; refused')
            r, text = score_record(be, forms, rec)
            prompts[rec['prompt_key']] = r
            tail_text = tail_text or text[-80:]
        dt = time.time() - t0
        write_atomic(family_file(d, fam), dict(family=fam['id'], fam_sha=A.fam_sha(fam), unit_hash=A.unit_hash(fam, which),
                                               which=which, stage=stage, model=model, revision=be.revision,
                                               device=be.device, run_id=run_id, tail=tail_text, seconds=dt,
                                               prompts=prompts))
        with open(d / 'timing.jsonl', 'a') as fh:
            fh.write(json.dumps(dict(family=fam['id'], n=len(prompts), seconds=dt, run_id=run_id)) + '\n')
        n_new += 1
    if fams is not None:
        return 0
    write_done(root, model, stage, run_id, meta)
    return 0


def verify_family_files(root, model, stage):
    part, which = STAGE_PART[stage]
    d = sdir(root, model, stage)
    meta = json.loads((d / 'run_meta.json').read_text())
    recs, shas = [], {}
    for fam in A.families(part):
        r = load_family(d, fam, which, meta['run_id'], meta)
        if r is None:
            raise SystemExit(f'{model} {stage}: family {fam["id"]} missing')
        recs.append(r)
        shas[family_file(d, fam).name] = file_sha(family_file(d, fam))
    return meta, recs, shas


def write_done(root, model, stage, run_id, meta):
    meta2, recs, shas = verify_family_files(root, model, stage)
    n = sum(len(r['prompts']) for r in recs)
    done = dict(stage=stage, model=model, run_id=run_id, n_families=len(recs), n_prompts=n, files_sha256=shas,
                finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    if stage == 'smoke':
        done.update(smoke_summary(root, model, recs))
    write_atomic(done_path(root, model, stage), done)     # the done file is the last file written


def verify_done(root, model, stage):
    done = json.loads(done_path(root, model, stage).read_text())
    _, _, shas = verify_family_files(root, model, stage)
    if shas != done['files_sha256']:
        raise SystemExit(f'{model} {stage}: family files changed after the done file; refused')


def smoke_summary(root, model, recs):
    """Shapes, ranges, NaN and timing only, plus the mass median of the goal-free cells (a competence field). No
    contrast of any kind."""
    n = sum(len(r['prompts']) for r in recs)
    spp = sum(r['seconds'] for r in recs) / n
    allv = [v for r in recs for p in r['prompts'].values() for v in list(p['scores'].values()) + [p['mass']]]
    gate_keys = {A.cell_key(c) for c in A.gate_cells()}
    med = {}
    for s in MEDIAN_STAGES:
        ms = [p['mass'] for r in recs for k, p in r['prompts'].items() if k[0] == s and k.split('#')[0] in gate_keys]
        med[s] = statistics.median(ms) if ms else None
    n_dev, n_conf = 32 * 66, 836 * 214
    return {'pass': bool(all(math.isfinite(v) for v in allv) and n == 2 * 214),
            'shape': {r['family']: len(r['prompts']) for r in recs},
            'n_nonfinite': sum(not math.isfinite(v) for v in allv),
            'mass_min': min(p['mass'] for r in recs for p in r['prompts'].values()),
            'mass_median_gate_cells': med,
            'prompt_tokens_mean': statistics.mean(p['n_tok'] for r in recs for p in r['prompts'].values()),
            'prompt_tokens_max': max(p['n_tok'] for r in recs for p in r['prompts'].values()),
            'seconds_per_prompt': spp,
            'projected_dev_gpu_hours': spp * n_dev / 3600, 'projected_conf_gpu_hours': spp * n_conf / 3600,
            'projected_scoring_gpu_hours': spp * (n_dev + n_conf) / 3600,
            'note': 'raw projection (no multiplier, model load extra); smoke goal-cell scores are not read'}


# ============================================================================ prompt audit
def audit_selection(seed=AUDIT_SEED, n=AUDIT_N):
    """64 dev gate prompts, stratified evenly across the 33 gate cells (one each, a second for 31 seeded cells)."""
    recs = A.build('dev', 'gate')
    keys = [A.cell_key(c) for c in A.gate_cells()]
    by = {k: [r for r in recs if r['key'] == k] for k in keys}
    rng = random.Random(seed)
    q, rem = divmod(n, len(keys))
    extra = set(rng.sample(keys, rem))
    out = []
    for k in keys:
        out += rng.sample(by[k], q + (k in extra))
    assert len(out) == n and len({r['uid'] for r in out}) == n and all(r['gate'] for r in out)
    return out


def run_audit(be, root, model):
    out = mdir(root, model) / 'audit.json'
    if out.exists():
        return 0
    rows = []
    for rec in audit_selection():
        ids, _ = prefix(be.tok, be.spec, rec)
        gen = be.generate(ids, AUDIT_NEW_TOKENS, rec)
        text = be.tok.decode(gen)                                         # raw text, special tokens kept
        first = be.tok.decode(gen, skip_special_tokens=True).lstrip()[:1]  # a leading special token is not a letter
        rows.append(dict(uid=rec['uid'], fid=rec['fid'], prompt_key=rec['prompt_key'], text=text,
                         legend_letter=first in (rec['target_code'], rec['other_code'])))
    sel = hashlib.sha256(''.join(r['uid'] for r in rows).encode()).hexdigest()
    n_letter = sum(r['legend_letter'] for r in rows)
    write_atomic(out, dict(model=model, n=len(rows), n_letter=n_letter, share=n_letter / len(rows),
                           label='format caution' if n_letter / len(rows) < .5 else None, seed=AUDIT_SEED,
                           new_tokens=AUDIT_NEW_TOKENS, selection_sha256=sel, rows=rows, device=be.device))
    return 0


# ============================================================================ gates stage
def run_gates(root, model):
    from wf.research.adr import gate as G
    dd = done_path(root, model, 'dev')
    if not dd.exists():
        raise SystemExit(f'{model}: dev/DONE.json does not exist; gates need the finished dev pilot')
    verify_done(root, model, 'dev')
    meta, recs, _ = verify_family_files(root, model, 'dev')
    gt = json.loads((mdir(root, model) / 'gtok_dev.json').read_text())
    res = G.gates(A.families('dev'), [r['prompts'] for r in recs], gtok_pass=bool(gt['G-TOK_pass']))
    rec = dict(model=model, gates=res, dev_run_id=meta['run_id'], dev_done_sha256=file_sha(dd),
               revision=meta['revision'], device=meta['device'], commit=git_commit())
    gp = gates_path(root, model)
    if gp.exists():
        old = json.loads(gp.read_text())
        if json.dumps(old['gates'], sort_keys=True) != json.dumps(json.loads(json.dumps(res)), sort_keys=True) \
                or old['dev_done_sha256'] != rec['dev_done_sha256']:
            raise SystemExit(f'{model}: gates.json exists and differs from a recomputation; it is never rewritten')
        return 0
    write_atomic(gp, rec)
    print(f"{model}: gates written; admitted = {res['admitted']}")
    return 0


# ============================================================================ driver
_STOP = {'flag': False}


def _on_signal(signum, frame):
    _STOP['flag'] = True
    print(f'signal {signum}: stopping between families', flush=True)


def run(model, root, params, stage, backend='hf', expect_gpu=None, be=None):
    """Run one stage (or 'main'). Returns the exit code."""
    root = Path(root)
    if model not in PR.MODELS:
        raise SystemExit(f'{model} is not an ADR model')
    if model in params.not_run_hardware():
        print(f'{model}: not run (hardware) under CARD_80GB = none')
        return 0
    st = PR.status_record(root, model)
    if st is not None and PR.is_refused(st['status']):
        print(f"{model}: {st['status']}; nothing is scored")
        return REFUSED_EXIT
    if stage == 'gates':
        return run_gates(root, model)
    if be is None:
        be = make_backend(backend, model)
    if expect_gpu and expect_gpu not in be.device:
        raise SystemExit(f'device {be.device!r} is not the expected {expect_gpu}; refused')
    stop = getattr(be, 'stop', None) or (lambda n: _STOP['flag'])
    seq = ['dev', 'audit', 'gates', 'conf'] if stage == 'main' else [stage]
    try:
        for s in seq:
            if s == 'audit':
                rc = run_audit(be, root, model)
            elif s == 'gates':
                rc = run_gates(root, model)
            else:
                rc = score_stage(be, root, model, s, params, stop=lambda n: stop(n) or _STOP['flag'])
            if rc == STOP_EXIT:
                print(f'{model} {s}: clean stop; the files are consistent and the next job resumes', flush=True)
                return STOP_EXIT
    except Refused as e:
        PR.mark_refused(root, model, 'tokenization', str(e), params)
        print(f'{model}: not assessable (refused: tokenization): {e}')
        return REFUSED_EXIT
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog='wf.research.adr.score', description='ADR scorer (one model per call)')
    ap.add_argument('--model', required=True)
    ap.add_argument('--root', required=True, help='the study scores folder (<root>/<model>/, <root>/status/)')
    ap.add_argument('--params', required=True, help='ADR_parameters.md')
    ap.add_argument('--stage', required=True, choices=('smoke', 'dev', 'audit', 'gates', 'conf', 'main'))
    ap.add_argument('--expect-gpu', default=None, help='substring of the device name (L40S, H100); refused otherwise')
    ap.add_argument('--backend', default='hf', choices=('hf', 'mock'))
    a = ap.parse_args(argv)
    params = PR.load(a.params)
    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    return run(a.model, a.root, params, a.stage, a.backend, a.expect_gpu)


if __name__ == '__main__':
    raise SystemExit(main())
