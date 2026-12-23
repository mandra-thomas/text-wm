"""ADR scorer, gate wrapper, mock tokenizer, token check and job-launch script (CPU; mock backend, stub scheduler).

The pipeline fixture runs every stage on the mock backend once per module: smoke (first as a subprocess stopped
after one family, exit 3, then resumed), dev (all 32 families), audit, gates, and two confirmatory families. Exit
codes are checked on the real command line (`python -m wf.research.adr.score`): 0 done, 3 clean stop, 4 refused
(tokenization; the status marker then blocks every later call), 1 any other refusal (no marker).
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wf.research.adr import analysis as AN
from wf.research.adr import gate as G
from wf.research.adr import items as A
from wf.research.adr import mock as M
from wf.research.adr import params as P
from wf.research.adr import score as S
from wf.research.adr import tokcheck as T

REPO = Path(__file__).resolve().parents[1]
MODEL = 'qwen3-8b'
GOOD = "- `CARD_80GB`: `H100`\n- `QUEUE_ORDER`: `gemma4-31b-it, qwen3-8b, qwen3.5-9b, qwen3.8-27b, mistral-7b-v0.3`\n"
EXCL = 'atl1-1-03-004-21-0,atl1-1-03-004-23-0'


@pytest.fixture(autouse=True)
def _test_env(monkeypatch):
    monkeypatch.setenv(P.TEST_ENV, '1')


def cli(root, params_path, stage, model=MODEL, extra=(), env_extra=None, test_env=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith('WF_ADR_')}
    env.update(PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE='1')
    if test_env:
        env[P.TEST_ENV] = '1'
    env.update(env_extra or {})
    r = subprocess.run([sys.executable, '-m', 'wf.research.adr.score', '--model', model, '--root', str(root),
                        '--params', str(params_path), '--stage', stage, '--backend', 'mock', *extra],
                       cwd=REPO, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


@pytest.fixture(scope='module')
def pipe(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(P.TEST_ENV, '1')
        base = tmp_path_factory.mktemp('adr')
        pp = base / 'ADR_parameters.md'; pp.write_text(GOOD)  # noqa: E702
        params = P.load(pp)
        root = base / 'scores'
        rc_stop, out_stop = cli(root, pp, 'smoke', env_extra={'WF_ADR_MOCK_STOP_AFTER': '1'})
        n_after_stop = len(list((root / MODEL / 'smoke').glob('adr2-*.json')))
        rc_resume, out_resume = cli(root, pp, 'smoke')
        be = M.MockBackend()
        rcs = {s: S.run(MODEL, root, params, s, be=be) for s in ('dev', 'audit', 'gates')}
        n_dev_log = len(be.log)
        rcs['conf2'] = S.score_stage(be, root, MODEL, 'conf', params, fams=A.families('conf')[:2])
        yield dict(root=root, pp=pp, params=params, be=be, rc_stop=rc_stop, out_stop=out_stop,
                   n_after_stop=n_after_stop, rc_resume=rc_resume, out_resume=out_resume, rcs=rcs,
                   n_dev_log=n_dev_log)


def copy_root(pipe, tmp_path, parts):
    """A copy of the pipeline's model folder with only the named entries (files or stage folders)."""
    src, dst = pipe['root'] / MODEL, tmp_path / 'scores' / MODEL
    dst.mkdir(parents=True)
    for p in parts:
        s = src / p
        (shutil.copytree if s.is_dir() else shutil.copy2)(s, dst / p)
    return tmp_path / 'scores'


# ============================================================================ pure scoring rule (known values)
def test_score_prompt_known_values():
    lp = {1: math.log(0.4), 2: math.log(0.1), 3: math.log(0.3), 9: math.log(0.2)}
    sc, mass = S.score_prompt(lp, {'A': [1, 2], 'B': [3]})
    assert sc['A'] == pytest.approx(math.log(0.5), abs=1e-12) and sc['B'] == pytest.approx(math.log(0.3), abs=1e-12)
    assert mass == pytest.approx(0.8, abs=1e-12)
    assert S.logsumexp([-1000.0, -1000.0]) == pytest.approx(-1000 + math.log(2))


def test_float_check_refusals():
    ok = dict(scores={'A': -1.0, 'B': -2.0}, mass=0.5, lp_top=-0.5, form_lps={1: -1.0, 2: -2.0})
    S.float_check('x', **ok)
    for bad in (dict(scores={'A': float('nan'), 'B': -2.0}), dict(scores={'A': 0.1, 'B': -2.0}), dict(mass=1.1),
                dict(mass=-0.1), dict(lp_top=float('inf')), dict(form_lps={1: -0.1, 2: -2.0}),
                dict(scores={'A': -1, 'B': -2.0})):
        with pytest.raises(SystemExit):
            S.float_check('x', **dict(ok, **bad))


# ============================================================================ the pipeline on the mock
def test_exit_3_clean_stop_and_resume(pipe):
    assert pipe['rc_stop'] == S.STOP_EXIT, pipe['out_stop']
    assert 'clean stop' in pipe['out_stop'] and pipe['n_after_stop'] == 1
    assert pipe['rc_resume'] == 0, pipe['out_resume']
    d = pipe['root'] / MODEL / 'smoke'
    meta = json.loads((d / 'run_meta.json').read_text())
    recs = [json.loads((d / f"{f['id']}.json").read_text()) for f in A.families('smoke')]
    assert {r['run_id'] for r in recs} == {meta['run_id']}          # the resumed job continued the same run
    # the family scored before the stop holds exactly what a fresh scoring gives (deterministic mock)
    be = M.MockBackend()
    forms = S.forms_of(json.loads((pipe['root'] / MODEL / 'gtok_smoke.json').read_text()))
    fam = A.families('smoke')[0]
    for rec in A.family_records(fam, 'full'):
        r, _ = S.score_record(be, forms, rec)
        assert recs[0]['prompts'][rec['prompt_key']]['scores'] == r['scores']
        assert recs[0]['prompts'][rec['prompt_key']]['mass'] == r['mass']


def test_smoke_record(pipe):
    sm = json.loads((pipe['root'] / MODEL / 'smoke' / 'smoke.json').read_text())
    assert sm['pass'] is True and sm['n_prompts'] == 428 and sm['n_families'] == 2 and sm['n_nonfinite'] == 0
    assert set(sm['shape'].values()) == {214}
    assert sm['mass_min'] == pytest.approx(0.9) and sm['mass_median_gate_cells'] == {s: pytest.approx(0.9) for s in 'BOS'}
    assert sm['projected_scoring_gpu_hours'] == pytest.approx(sm['seconds_per_prompt'] * (32 * 66 + 836 * 214) / 3600)
    g = json.loads((pipe['root'] / MODEL / 'gtok_smoke.json').read_text())
    assert g['G-TOK_pass'] and g['n_prompts'] == 428 and set(g['letters']) == set(A.CODE_CANDIDATES)
    k = g['letters']['K']
    assert k['natural_piece'] == 'K' and k['alternative_piece'] == ' K'   # bare natural form, leading-space alternative


def test_stage_codes_and_files(pipe):
    assert pipe['rcs'] == {'dev': 0, 'audit': 0, 'gates': 0, 'conf2': 0}
    m = pipe['root'] / MODEL
    dd = json.loads((m / 'dev' / 'DONE.json').read_text())
    assert dd['n_families'] == 32 and dd['n_prompts'] == 32 * 66 and len(dd['files_sha256']) == 32
    gd = json.loads((m / 'gtok_dev.json').read_text())
    gs = json.loads((m / 'gtok_smoke.json').read_text())
    assert gd['n_prompts'] == 32 * 66 and S.forms_of(gd) == S.forms_of(gs)
    conf = sorted((m / 'conf').glob('adr2-*.json'))
    assert len(conf) == 2 and not (m / 'conf' / 'DONE.json').exists()           # a family subset writes no done file
    assert all(len(json.loads(p.read_text())['prompts']) == 214 for p in conf)


def test_no_goal_prompt_before_gates(pipe):
    log, n = pipe['be'].log, pipe['n_dev_log']
    assert n == 32 * 66 and all(g for _, _, g in log[:n])                     # dev scores the gate cells only
    assert all(f.startswith('adr2-dev-') for f, _, _ in log[:n])
    assert len(log) == n + 2 * 214 and all(f.startswith('adr2-conf-') for f, _, _ in log[n:])
    assert any(not g for _, _, g in log[n:])                                  # goal prompts come only after gates.json


def test_gates_known_values_and_equal_to_analysis(pipe):
    m = pipe['root'] / MODEL
    rec = json.loads((m / 'gates.json').read_text())
    g = rec['gates']
    assert g['admitted'] is True
    assert all(g[k]['passed'] for k in ('G-TOK', 'G-MASS', 'G-MAP', 'G-DET', 'KG-SIGN', 'KG-MAG', 'KG-NULL', 'KB'))
    exact_map = 2 * math.log(0.97 / 0.03)                                     # the mock reads logit(0.97) - logit(0.03)
    for j in (0, 1):
        assert abs(g['G-MAP'][f'mapping{j}']['mean'] - exact_map) < 0.5
    assert abs(g['KB']['mean'] - 1.0) < 0.05 and g['G-MASS']['median_mass'] == {s: pytest.approx(0.9) for s in 'BOS'}
    # the frozen analysis, reading the scorer's own dev files, gives the identical gates record
    fams, recs = AN.load_scores(str(m / 'dev'), 'dev', 'gate', MODEL)
    assert json.loads(json.dumps(AN.gates(fams, recs, True))) == g
    assert rec['dev_done_sha256'] == S.file_sha(m / 'dev' / 'DONE.json')


def test_audit_record(pipe):
    a = json.loads((pipe['root'] / MODEL / 'audit.json').read_text())
    sel = S.audit_selection()
    assert a['n'] == 64 and a['n_letter'] == 64 and a['label'] is None and a['seed'] == 'ADR-audit-v1'
    assert a['selection_sha256'] == hashlib.sha256(''.join(r['uid'] for r in sel).encode()).hexdigest()


def test_audit_selection_pinned():
    sel = S.audit_selection()
    assert len(sel) == 64 and len({r['uid'] for r in sel}) == 64 and all(r['gate'] for r in sel)
    per = {}
    for r in sel:
        per[r['key']] = per.get(r['key'], 0) + 1
    assert len(per) == 33 and sorted(per.values()) == [1, 1] + [2] * 31
    assert all(r['fid'].startswith('adr2-dev-') for r in sel)
    assert [r['uid'] for r in S.audit_selection()] == [r['uid'] for r in sel]        # deterministic
    assert [r['uid'] for r in S.audit_selection('other-seed')] != [r['uid'] for r in sel]


def test_audit_leading_special_token_is_not_counted_against_the_letter(tmp_path):
    class SpecialFirst(M.MockBackend):
        def generate(self, ids, n, rec):
            return self.tok.encode('<|im_end|>' + rec['target_code'] + ' more')[:n]
    S.run_audit(SpecialFirst(), tmp_path, MODEL)
    a = json.loads((tmp_path / MODEL / 'audit.json').read_text())
    assert a['n_letter'] == 64 and a['label'] is None                  # the special token is skipped for the test
    assert all(r['text'].startswith('<|im_end|>') for r in a['rows'])  # and kept in the raw text


def test_analysis_binds_to_the_scorer_run_records(pipe, tmp_path):
    """The analysis command line reads the scorer's own files: dev, G-TOK, audit and gates pass the binding on the
    pipeline's output; the confirmatory stage (2 families, no done file) is refused for an admitted model."""
    kw = None
    with pytest.raises(AN.MalformedInput, match='conf/DONE.json'):
        kw = AN.load_run(str(pipe['root']), MODEL)
    fams, recs, prov = AN.load_stage(str(pipe['root'] / MODEL), 'dev', MODEL)
    assert prov['done_sha256'] == S.file_sha(pipe['root'] / MODEL / 'dev' / 'DONE.json') and len(recs) == 32
    root = copy_root(pipe, tmp_path, ['dev', 'gtok_dev.json', 'gates.json', 'audit.json'])
    rec = json.loads((root / MODEL / 'gates.json').read_text()); rec['gates']['admitted'] = False  # noqa: E702
    (root / MODEL / 'gates.json').write_text(json.dumps(rec))
    with pytest.raises(AN.MalformedInput, match='gates recomputed'):    # a gates file that is not the recomputation
        AN.load_run(str(root), MODEL)
    assert kw is None


def test_gates_never_rewritten_and_rerun_ok(pipe, tmp_path):
    assert S.run_gates(pipe['root'], MODEL) == 0                              # identical recomputation is accepted
    root = copy_root(pipe, tmp_path, ['dev', 'gtok_dev.json', 'gates.json'])
    gp = root / MODEL / 'gates.json'
    rec = json.loads(gp.read_text()); rec['gates']['G-MAP']['mapping0']['mean'] += 1  # noqa: E702
    gp.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match='never rewritten'):
        S.run_gates(root, MODEL)


def test_conf_needs_gates_and_admission(pipe, tmp_path):
    params, be = pipe['params'], M.MockBackend()
    two = A.families('conf')[:1]
    r1 = copy_root(pipe, tmp_path / 'a', ['dev', 'gtok_dev.json'])
    with pytest.raises(SystemExit, match='gates.json does not exist'):
        S.score_stage(be, r1, MODEL, 'conf', params, fams=two)
    r2 = copy_root(pipe, tmp_path / 'b', ['dev', 'gtok_dev.json', 'gates.json'])
    gp = r2 / MODEL / 'gates.json'
    rec = json.loads(gp.read_text()); rec['gates']['admitted'] = False; gp.write_text(json.dumps(rec))  # noqa: E702
    assert S.score_stage(be, r2, MODEL, 'conf', params, fams=two) == 0
    assert not (r2 / MODEL / 'conf').exists() and be.n_scored == 0              # not admitted: nothing scored
    r3 = copy_root(pipe, tmp_path / 'c', ['dev', 'gtok_dev.json', 'gates.json'])
    (r3 / MODEL / 'dev' / 'DONE.json').write_text('{}')
    with pytest.raises(SystemExit, match='not computed from the finished dev run'):
        S.score_stage(be, r3, MODEL, 'conf', params, fams=two)


def test_resume_refuses_changed_prompts_and_runs(pipe, tmp_path):
    params = pipe['params']
    root = copy_root(pipe, tmp_path, ['smoke', 'gtok_smoke.json'])
    d = root / MODEL / 'smoke'
    (d / 'smoke.json').unlink()                                                # as if the job had stopped
    fp = d / f"{A.families('smoke')[1]['id']}.json"
    orig = fp.read_text()
    for key, val, msg in (('unit_hash', 'x' * 64, 'prompts changed'), ('run_id', 'other', 'run_id'),
                          ('device', 'cuda:L40S', 'device')):
        rec = json.loads(orig); rec[key] = val; fp.write_text(json.dumps(rec))  # noqa: E702
        with pytest.raises(SystemExit, match=msg):
            S.run(MODEL, root, params, 'smoke', be=M.MockBackend())
    fp.write_text(orig)
    mp = d / 'run_meta.json'
    meta = json.loads(mp.read_text()); meta['device'] = 'cuda:H100'; mp.write_text(json.dumps(meta))  # noqa: E702
    with pytest.raises(SystemExit, match='device changed'):
        S.run(MODEL, root, params, 'smoke', be=M.MockBackend())


def test_done_file_detects_later_changes(pipe, tmp_path):
    root = copy_root(pipe, tmp_path, ['smoke', 'gtok_smoke.json'])
    fp = root / MODEL / 'smoke' / f"{A.families('smoke')[0]['id']}.json"
    rec = json.loads(fp.read_text()); rec['seconds'] += 1; fp.write_text(json.dumps(rec))  # noqa: E702
    with pytest.raises(SystemExit, match='changed after the done file'):
        S.verify_done(root, MODEL, 'smoke')


def test_family_subset_only_in_tests(monkeypatch, tmp_path):
    monkeypatch.delenv(P.TEST_ENV)
    with pytest.raises(SystemExit, match='only in the tests'):
        S.score_stage(None, tmp_path, MODEL, 'smoke', None, fams=[])
    with pytest.raises(SystemExit, match='only in the tests'):
        S.make_backend('mock', MODEL)


# ============================================================================ exit codes on the command line
def test_exit_0_and_1(pipe, tmp_path):
    rc, out = cli(pipe['root'], pipe['pp'], 'gates')
    assert rc == 0, out
    rc, out = cli(tmp_path / 'r', pipe['pp'], 'smoke', extra=('--expect-gpu', 'H100'))
    assert rc == 1 and 'not the expected H100' in out
    rc, out = cli(tmp_path / 'r', pipe['pp'], 'smoke', test_env=False)
    assert rc == 1 and 'only in the tests' in out
    rc, out = cli(tmp_path / 'r', pipe['pp'], 'smoke', model='llama3.1-8b')
    assert rc == 1 and 'not an ADR model' in out
    assert not (tmp_path / 'r' / 'status').exists()                            # exit 1 writes no status marker


def test_exit_4_refused_marker_blocks_later_calls(pipe, tmp_path):
    root = tmp_path / 'scores'
    rc, out = cli(root, pipe['pp'], 'smoke', env_extra={'WF_ADR_MOCK_MERGE_NEWLINE': '1'})
    assert rc == S.REFUSED_EXIT, out
    st = P.status_record(root, MODEL)
    assert st['status'] == 'not assessable (refused: tokenization)' and st['check'] == 'tokenization'
    assert not (root / MODEL / 'smoke').exists()                               # nothing was scored
    g = json.loads((root / MODEL / 'gtok_smoke.json').read_text())
    assert g['G-TOK_pass'] is False
    for stage in ('smoke', 'main', 'conf'):                                    # the marker stays; nothing is scored
        rc, out = cli(root, pipe['pp'], stage)
        assert rc == S.REFUSED_EXIT and 'nothing is scored' in out
    assert not (root / MODEL / 'smoke').exists() and not (root / MODEL / 'dev').exists()
    assert P.status_record(root, MODEL) == st


def test_natural_form_refusal_on_a_scored_prompt(tmp_path, pipe):
    """A prompt whose letter tokenizes differently from the G-TOK forms is refused (marker, exit 4)."""
    be = M.MockBackend()
    rec = A.family_records(A.families('smoke')[0], 'full')[0]
    forms = {c: [12345, 678] for c in A.CODE_CANDIDATES}
    with pytest.raises(S.Refused):
        S.score_record(be, forms, rec)


# ============================================================================ gate wrapper == analysis gates
def _fixture_prompts(seed, reader):
    rng = random.Random(seed)
    fams = A.families('dev')
    out = []
    for f in fams:
        a, b = f['codes']; pr = {}  # noqa: E702
        for rec in A.family_records(f, 'gate'):
            p = 0.5 if reader == 'flat' else min(max(rec['exact'] + rng.gauss(0, reader), 0.02), 0.98)
            mass = rng.uniform(0.3, 0.99)
            t, o = rec['target_code'], rec['other_code']
            pr[rec['prompt_key']] = {'scores': {t: math.log(mass * p), o: math.log(mass * (1 - p))}, 'mass': mass}
        out.append(pr)
    return fams, out


@pytest.mark.parametrize('seed,reader', [(1, 0.02), (2, 0.15), (3, 0.4), (4, 'flat')])
def test_gate_wrapper_equals_analysis(seed, reader):
    fams, prompts = _fixture_prompts(seed, reader)
    for gtok in (True, False):
        got = G.gates(fams, prompts, gtok)
        assert got == AN.gates(fams, [{'prompts': p} for p in prompts], gtok)
        if not gtok or reader == 'flat':
            assert got['admitted'] is False
    if reader == 'flat':
        assert not G.gates(fams, prompts)['G-MAP']['passed']


def test_gate_wrapper_refusals():
    fams, prompts = _fixture_prompts(5, 0.05)
    goal = next(r for r in A.family_records(fams[0], 'full') if not r['gate'])
    bad = copy.deepcopy(prompts); bad[0][goal['prompt_key']] = {'scores': {}, 'mass': 0.5}  # noqa: E702
    with pytest.raises(SystemExit, match='goal-free'):
        G.gates(fams, bad)
    short = copy.deepcopy(prompts); short[0].pop(next(iter(short[0])))  # noqa: E702
    with pytest.raises(SystemExit, match='lacks gate prompts'):
        G.gates(fams, short)
    with pytest.raises(SystemExit, match='dev families only'):
        G.gates(A.families('smoke') + fams[2:], prompts)
    with pytest.raises(SystemExit, match='one prompt set'):
        G.gates(fams, prompts[:-1])


def test_gate_wrapper_has_no_threshold_logic():
    tree = ast.parse((REPO / 'wf/research/adr/gate.py').read_text())
    nums = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float))
            and not isinstance(n.value, bool)}
    assert nums <= {3}, nums                                                 # only sorted(bad)[:3] in a message
    funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert funcs == {'assert_goal_free', 'gates'}
    assert not any(isinstance(n, ast.Compare) and any(isinstance(o, (ast.Lt, ast.Gt, ast.LtE, ast.GtE)) for o in n.ops)
                   for n in ast.walk(tree))
    assert 'AN.gates(' in (REPO / 'wf/research/adr/gate.py').read_text()


# ============================================================================ mock tokenizer == the 286606a tokenizer
class OldFakeTok:
    """FakeTok as in commit 286606a (uncached, with the join assert): the reference for the faster tokenizer."""
    def __init__(self, merge_newline=False):
        sp = '|'.join(re.escape(s) for s in M.SPECIALS)
        word = r'\s?[A-Za-z0-9]+' if merge_newline else r' ?[A-Za-z0-9]+'
        self.rx = re.compile(f'{sp}|{word}| ?[^\\sA-Za-z0-9]|\\s')
        self.pieces = {}
        self.all_special_ids = [self._id(s) for s in M.SPECIALS]
        self.pad_token_id = self.eos_token_id = self._id('<|im_end|>')

    def _id(self, piece):
        i = int(hashlib.sha256(piece.encode()).hexdigest()[:8], 16)
        self.pieces[i] = piece
        return i

    def encode(self, text, add_special_tokens=False):
        out = [self._id(m.group(0)) for m in self.rx.finditer(text)]
        assert ''.join(self.pieces[i] for i in out) == text
        return out

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(self.pieces[i] for i in ids)

    def convert_ids_to_tokens(self, i):
        return self.pieces[i]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True, **kw):
        text = ''.join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            text += M.QWEN_OFF if not enable_thinking else '<|im_start|>assistant\n<think>\n'
        return self.encode(text) if tokenize else text


@pytest.mark.parametrize('merge', [False, True])
def test_mock_tokenizer_equals_reference(merge):
    new, old = M.FakeTok(merge), OldFakeTok(merge)
    assert new.all_special_ids == old.all_special_ids and new.pad_token_id == old.pad_token_id
    recs = A.build('smoke', 'full')
    texts = []
    for r in recs:
        msgs = A.messages(r)
        t = new.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert t == old.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = new.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        assert ids == old.encode(t) and new.decode(ids) == t
        texts.append(t)
    assert len(texts) == 428
    assert S.gtok_check(new, texts[::3]) == S.gtok_check(old, texts[::3])      # every letter, both forms
    for t in texts[:40]:
        for c in A.CODE_CANDIDATES:
            for s in (c, ' ' + c, '\n' + c, c + 'x'):
                assert new.encode(t + s) == old.encode(t + s)
    rng = random.Random(7)
    alph = list('ab Z9\n\t.<|>_') + list(M.SPECIALS) + ['<|im_', 'start|>', '</thi', 'nk>', '<th']
    for _ in range(4000):
        base = ''.join(rng.choice(alph) for _ in range(rng.randint(0, 40)))
        for x in (base, base + ''.join(rng.choice(alph) for _ in range(rng.randint(1, 12)))):
            assert new.encode(x) == old.encode(x), repr(x)
    for x in ('', '<|im_start|>', 'K', ' K', '\n\n', '<|im_end|>\n<|im_start|>assistant\n'):
        assert new.encode(x) == old.encode(x)
        assert new.decode(new.encode(x)) == x


# ============================================================================ token check
def test_tokcheck_on_mock_tokenizer():
    out = T.check(M.FakeTok(), M.MOCK_SPEC, 'qwen3', A.families('dev')[:3], name='mock')
    assert out['G-TOK_pass'] is True and out['equals_design_pinned'] is True
    assert out['n_prompts'] == 3 * len(T.SAMPLE_CELLS) * 2 and set(out['letters']) == set(A.CODE_CANDIDATES)
    bad = T.check(M.FakeTok(merge_newline=True), M.MOCK_SPEC, 'qwen3', A.families('dev')[:1])
    assert bad['G-TOK_pass'] is False


def test_system_placement():
    sysx, user = 'SYSTEM TEXT', 'user text'
    assert T.system_placement(f'<s>[INST] {sysx}\n\n{user}[/INST]', sysx)['in_last_user_turn'] is True
    assert T.system_placement(f'<s>[INST] a[/INST]b</s>[INST] {sysx}\n\n{user}[/INST]', sysx)['in_last_user_turn']
    for p in (f'<s>[INST] {sysx}[/INST]x</s>[INST] {user}[/INST]', f'{sysx}<s>[INST] {user}[/INST]',
              f'<s>[INST] {user}[/INST] {sysx}', f'<s>[INST] {user}'):
        assert T.system_placement(p, sysx)['in_last_user_turn'] is False, p


def _passing(model):
    d = dict(model=model, revision=P.TOKCHECK_REQUIRED[model], revision_ok=True, **{'G-TOK_pass': True},
             letters={c: dict(natural_single_stable=True) for c in A.CODE_CANDIDATES})
    if model == 'mistral-7b-v0.3':
        d['system_placement'] = dict(found=True, after_last_INST=True, in_last_user_turn=True)
    return d


def write_tokchecks(dirpath, models=('mistral-7b-v0.3', 'qwen3-8b')):
    Path(dirpath).mkdir(parents=True, exist_ok=True)
    for m in models:
        (Path(dirpath) / T.FILES[m]).write_text(json.dumps(_passing(m)))


def test_tokcheck_verify(tmp_path):
    assert T.verify(tmp_path, 'gemma4-31b-it') == '' and T.verify(tmp_path, 'qwen3.5-9b') == ''
    for m in T.FILES:
        assert 'does not exist' in T.verify(tmp_path, m)
    write_tokchecks(tmp_path)
    assert T.verify(tmp_path, 'mistral-7b-v0.3') == '' and T.verify(tmp_path, 'qwen3-8b') == ''
    muts = [('model', 'qwen3-8b'), ('revision', 'c170c708'), ('revision_ok', False), ('G-TOK_pass', False),
            ('letters', {c: dict(natural_single_stable=True) for c in A.CODE_CANDIDATES[:-1]}),
            ('letters', dict({c: dict(natural_single_stable=True) for c in A.CODE_CANDIDATES},
                             K=dict(natural_single_stable=False))),
            ('system_placement', dict(found=True, after_last_INST=True, in_last_user_turn=False)),
            ('system_placement', None)]
    p = tmp_path / T.FILES['mistral-7b-v0.3']
    for k, v in muts:
        p.write_text(json.dumps(dict(_passing('mistral-7b-v0.3'), **{k: v})))
        assert T.verify(tmp_path, 'mistral-7b-v0.3') != '', k
    p.write_text('{not json')
    assert 'unreadable' in T.verify(tmp_path, 'mistral-7b-v0.3')


# ============================================================================ job launch script (stub Slurm)
STUB_SBATCH = '''#!/usr/bin/env bash
if [[ -n "${STUB_FAIL:-}" && "$*" == *"${STUB_FAIL}"* ]]; then echo "stub: sbatch error" >&2; exit 1; fi
n=$(( $(wc -l < "$STUB_DIR/sbatch.log" 2>/dev/null || echo 0) + 1 ))
printf '%s\\n' "$*" >> "$STUB_DIR/sbatch.log"
printf '%s\\n' "${ADR_PREV_JOB:-}" >> "$STUB_DIR/prev.log"
echo $((9000 + n))
'''
STUB_SQUEUE = '''#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$STUB_DIR/squeue.log"
cat "$STUB_DIR/queue" 2>/dev/null || true
'''
STUB_SCONTROL = '''#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$STUB_DIR/scontrol.log"
'''


@pytest.fixture(scope='module')
def submit_repo(tmp_path_factory):
    """A clean git checkout holding wf/, pace/ and a parameters addendum, tagged as an ADR params tag."""
    code = tmp_path_factory.mktemp('code')
    shutil.copytree(REPO / 'wf', code / 'wf', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (code / 'pace').mkdir()
    for f in ('ADR_submit.sh', 'ADR_gpu.sbatch', 'ADR_tokcheck.sbatch', '_common.sh'):
        shutil.copy2(REPO / 'pace' / f, code / 'pace' / f)
    pdir = code / 'notes/research/paperA_cpu/designs'
    pdir.mkdir(parents=True)
    (pdir / 'ADR_parameters.md').write_text(GOOD)
    git = lambda *a: subprocess.run(['git', '-C', str(code), *a], check=True, capture_output=True)  # noqa: E731
    git('init', '-q')
    git('add', '-A')
    git('-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'fixture')
    git('tag', 'research-ADR-action-dependent-relevance-params-test')
    return code


def run_submit(code, tmp_path, *args, queue='', env_extra=None):
    stub = tmp_path / 'stub'; stub.mkdir(exist_ok=True)  # noqa: E702
    for name, txt in (('sbatch', STUB_SBATCH), ('squeue', STUB_SQUEUE), ('scontrol', STUB_SCONTROL)):
        (stub / name).write_text(txt); (stub / name).chmod(0o755)  # noqa: E702
    (stub / 'queue').write_text(queue)
    root = tmp_path / 'root'
    env = {k: v for k, v in os.environ.items() if not k.startswith(('WF_', 'ADR_', 'EXCLUDE_NODES'))}
    env.update(PATH=f"{stub}:{env['PATH']}", STUB_DIR=str(stub), ADR_ROOT=str(root), ADR_CODE=str(code),
               ADR_SERVE_ENV=str(Path(sys.executable).parents[1]), ADR_HF_CACHE=str(tmp_path / 'hf'),
               PYTHONDONTWRITEBYTECODE='1')
    env.update(env_extra or {})
    r = subprocess.run(['bash', str(code / 'pace/ADR_submit.sh'), *args], env=env, capture_output=True, text=True)
    log = (stub / 'sbatch.log').read_text().splitlines() if (stub / 'sbatch.log').exists() else []
    return r.returncode, r.stdout + r.stderr, log, root


def _arg(line, flag):
    m = re.search(rf'(?:^| ){re.escape(flag)}[= ](\S+)', line)
    return m.group(1) if m else None


def test_submit_sbatch_files_exclude_both_nodes():
    for f in ('ADR_gpu.sbatch', 'ADR_tokcheck.sbatch'):
        assert f'#SBATCH --exclude={EXCL}\n' in (REPO / 'pace' / f).read_text()
    assert f'EXCLUDE_NODES:-{EXCL}' in (REPO / 'pace/ADR_submit.sh').read_text()


def test_submit_tokcheck_mode(submit_repo, tmp_path):
    rc, out, log, root = run_submit(submit_repo, tmp_path, 'tokcheck')
    assert rc == 0, out
    assert len(log) == 1 and _arg(log[0], '--exclude') == EXCL and _arg(log[0], '-p') == 'ice-cpu'
    assert log[0].endswith('pace/ADR_tokcheck.sbatch')
    jl = (root / 'jobs.txt').read_text().split()
    assert len(jl) >= 7 and jl[4] == '9001' and jl[5] == 'stage=tokcheck' and jl[6] == 'model=tokcheck'  # fixed fields


def test_submit_tokcheck_without_parameters_addendum(submit_repo, tmp_path):
    """The token checks run before the freeze, when no parameters addendum exists yet."""
    code = tmp_path / 'code_noparams'
    shutil.copytree(submit_repo, code)
    git = lambda *a: subprocess.run(['git', '-C', str(code), *a], check=True, capture_output=True)  # noqa: E731
    git('rm', '-q', 'notes/research/paperA_cpu/designs/ADR_parameters.md')
    git('-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'no addendum')
    rc, out, log, _ = run_submit(code, tmp_path, 'tokcheck')
    assert rc == 0 and len(log) == 1 and log[0].endswith('pace/ADR_tokcheck.sbatch'), out
    rc, out, log, _ = run_submit(code, tmp_path, 'smoke')
    assert rc != 0 and len(log) == 1                                   # smoke still needs the addendum (and a tag)


def test_submit_smoke_skips_only_models_without_token_check(submit_repo, tmp_path):
    rc, out, log, _ = run_submit(submit_repo, tmp_path, 'smoke')
    assert rc == 2, out
    for m in ('mistral-7b-v0.3', 'qwen3-8b'):
        assert f'REFUSED {m}: token check not passed' in out
    assert len(log) == 3 and all(_arg(x, '--exclude') == EXCL for x in log)
    got = [(_arg(x, '--constraint'), _arg(x, '-t'), _arg(x, '--mem'), _arg(x, '-p')) for x in log]
    assert sorted(got) == sorted([('gpu-h100', '02:00:00', '128G', 'ice-gpu'),
                                           ('gpu-l40s', '01:00:00', '96G', 'coc-gpu,ice-gpu'),
                                           ('gpu-h100', '02:00:00', '128G', 'ice-gpu')])
    jobs = (tmp_path / 'root' / 'jobs.txt').read_text()
    assert {ln.split()[6] for ln in jobs.splitlines()} == {'model=gemma4-31b-it', 'model=qwen3.5-9b',
                                                           'model=qwen3.8-27b'}


def test_submit_smoke_all_with_token_checks(submit_repo, tmp_path):
    write_tokchecks(tmp_path / 'root' / 'tokcheck')
    rc, out, log, root = run_submit(submit_repo, tmp_path, 'smoke')
    assert rc == 0 and 'REFUSED' not in out, out
    assert len(log) == 5 and all(_arg(x, '--exclude') == EXCL for x in log)
    # a model with a queued job, or with a smoke record, is not submitted again
    q = '\n'.join(ln.split()[4] for ln in (root / 'jobs.txt').read_text().splitlines())
    rc, out, log2, _ = run_submit(submit_repo, tmp_path, 'smoke', 'qwen3-8b', queue=q + '\n')
    assert rc == 0 and len(log2) == 5 and 'queued or running; skipped' in out


def test_submit_main_needs_passed_smoke_per_model(submit_repo, tmp_path):
    write_tokchecks(tmp_path / 'root' / 'tokcheck', models=('qwen3-8b',))
    sm = tmp_path / 'root' / 'scores' / 'qwen3.5-9b' / 'smoke'
    sm.mkdir(parents=True)
    (sm / 'smoke.json').write_text(json.dumps(dict(projected_scoring_gpu_hours=5.0, seconds_per_prompt=0.1,
                                                   **{'pass': True})))
    rc, out, log, _ = run_submit(submit_repo, tmp_path, 'main', 'qwen3.5-9b', 'gemma4-31b-it', 'mistral-7b-v0.3')
    assert rc == 2, out
    assert 'REFUSED gemma4-31b-it: smoke no-smoke' in out and 'REFUSED mistral-7b-v0.3: token check' in out
    # one main job and one continuation chained on it (5.0 h raw x 1.3 fits in one 480-min job; one spare)
    assert len(log) == 2 and all(_arg(x, '-t') == '08:00:00' and _arg(x, '--exclude') == EXCL for x in log)
    assert all(_arg(x, '--constraint') == 'gpu-l40s' for x in log)
    assert _arg(log[0], '--dependency') is None and _arg(log[1], '--dependency') == 'afterany:9001'
    assert (tmp_path / 'stub' / 'prev.log').read_text().splitlines() == ['', '9001']
    rc, out, _, _ = run_submit(submit_repo, tmp_path, 'project', 'qwen3.5-9b')
    assert rc == 0 and 'qwen3.5-9b passed 0.1000 5.000 1' in out              # ceil((5 + 0.25) * 60 / 478) = 1


def _smoke(root, m, h):
    sm = root / 'scores' / m / 'smoke'
    sm.mkdir(parents=True)
    (sm / 'smoke.json').write_text(json.dumps(dict(projected_scoring_gpu_hours=h, seconds_per_prompt=0.1,
                                                   **{'pass': True})))


def test_submit_main_chain_length(submit_repo, tmp_path):
    _smoke(tmp_path / 'root', 'qwen3.8-27b', 10.0)    # ceil(1.3 * 10 / (478 / 60 - 0.25)) = 2 continuations
    _smoke(tmp_path / 'root', 'qwen3.5-9b', 200.0)    # capped at 6
    rc, out, log, root = run_submit(submit_repo, tmp_path, 'main', 'qwen3.8-27b', 'qwen3.5-9b')
    assert rc == 0, out
    assert len(log) == 3 + 7
    deps = [_arg(x, '--dependency') for x in log]
    assert deps == [None, 'afterany:9001', 'afterany:9002', None] + [f'afterany:{9004 + i}' for i in range(6)]
    jl = (root / 'jobs.txt').read_text().splitlines()
    assert [ln.split()[6] for ln in jl] == ['model=qwen3.8-27b'] * 3 + ['model=qwen3.5-9b'] * 7
    assert [ln.split()[7] for ln in jl][:3] == ['prev=-', 'prev=9001', 'prev=9002']
    # a queued chain blocks a second main launch for that model
    q = '\n'.join(ln.split()[4] for ln in jl)
    rc, out, log2, _ = run_submit(submit_repo, tmp_path, 'main', 'qwen3.8-27b', queue=q + '\n')
    assert len(log2) == len(log) and 'queued or running; skipped' in out
    t = tmp_path / 't2'; t.mkdir()
    _smoke(t / 'root', 'qwen3.5-9b', 1.0)
    rc, out, log, _ = run_submit(submit_repo, t, 'main', 'qwen3.5-9b', env_extra={'ADR_CHAIN': '0'})
    assert rc == 0 and len(log) == 1


def test_submit_launch_failure_does_not_stop_other_models(submit_repo, tmp_path):
    write_tokchecks(tmp_path / 'root' / 'tokcheck')
    rc, out, log, _ = run_submit(submit_repo, tmp_path, 'smoke', env_extra={'STUB_FAIL': 'gpu-h100'})
    assert rc == 1, out
    assert 'LAUNCH FAILED gemma4-31b-it' in out and 'LAUNCH FAILED qwen3.8-27b' in out
    assert len(log) == 3 and all(_arg(x, '--constraint') == 'gpu-l40s' for x in log)   # the L40S models proceed
    t = tmp_path / 'm'; t.mkdir()
    _smoke(t / 'root', 'qwen3.5-9b', 1.0)
    rc, out, log, _ = run_submit(submit_repo, t, 'main', 'qwen3.5-9b', env_extra={'STUB_FAIL': 'afterany'})
    assert rc == 1 and len(log) == 1 and 'continuation 1 of 1' in out       # main job in, failed continuation named


def _gpu_block(start, end_re):
    txt = (REPO / 'pace' / 'ADR_gpu.sbatch').read_text()
    i = txt.index(start)
    m = re.compile(end_re, re.M).search(txt, i)
    return txt[i:m.end()]


def _run_block(tmp_path, body, prev='9001', job='9002'):
    root = tmp_path / 'root'
    env = {k: v for k, v in os.environ.items() if not k.startswith(('ADR_', 'SLURM_'))}
    env.update(ROOT=str(root), MODEL='qwen3.5-9b', STAGE='main', ADR_PREV_JOB=prev, SLURM_JOB_ID=job,
               PATH=f"{Path(sys.executable).parent}:{env['PATH']}")
    scr = 'set -euo pipefail\n' + 'mkdir -p "${ROOT}/logs/chain"\n' + body + '\necho PROCEED\n'
    r = subprocess.run(['bash', '-c', scr], env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def test_gpu_continuation_guard(tmp_path):
    block = _gpu_block('# continuation job (main only)', r'^fi$')
    m = tmp_path / 'root' / 'scores' / 'qwen3.5-9b'
    rc, out = _run_block(tmp_path, block)                       # no clean-stop marker of the predecessor: stop, exit 2
    assert rc == 2 and 'did not end in a clean stop' in out and 'PROCEED' not in out
    (tmp_path / 'root' / 'logs' / 'chain').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'root' / 'logs' / 'chain' / '9001.clean_stop').write_text('x')
    rc, out = _run_block(tmp_path, block)
    assert rc == 0 and 'PROCEED' in out                            # predecessor stopped cleanly: resume
    m.mkdir(parents=True)
    (m / 'gates.json').write_text(json.dumps({'gates': {'admitted': False}}))
    rc, out = _run_block(tmp_path, block)
    assert rc == 0 and 'not admitted' in out and 'PROCEED' not in out
    (m / 'gates.json').write_text(json.dumps({'gates': {'admitted': True}}))
    (m / 'conf').mkdir(); (m / 'conf' / 'DONE.json').write_text('{}')  # noqa: E702
    rc, out = _run_block(tmp_path, block)
    assert rc == 0 and 'confirmatory done' in out and 'PROCEED' not in out
    os.remove(m / 'conf' / 'DONE.json')
    (tmp_path / 'root' / 'scores' / 'status').mkdir(); (tmp_path / 'root' / 'scores' / 'status' / 'qwen3.5-9b.json').write_text('{}')  # noqa: E702
    rc, out = _run_block(tmp_path, block)
    assert rc == 0 and 'status marker' in out and 'PROCEED' not in out
    rc, out = _run_block(tmp_path, block, prev='')                  # not a continuation: the block does nothing
    assert rc == 0 and 'PROCEED' in out


def test_gpu_clean_stop_writes_the_chain_marker(tmp_path):
    fn = _gpu_block('score() {', r'^}$')
    fwd = _gpu_block('forward() {', r'^}$')
    # (scorer exit code, signals the batch shell received while the scorer ran, job rc, chain marker written)
    cases = ((3, 'USR1', 0, True),          # time-limit warning only: clean stop, the chain continues
             (3, 'TERM', 0, False),         # a cancel (scancel sends SIGTERM): the chain stops
             (3, 'USR1 TERM', 0, False),    # warning, then a cancel or the limit itself: the chain stops
             (3, '', 0, False),             # exit 3 without any signal seen by the shell: no marker
             (4, 'USR1', 4, False), (0, '', 0, False))
    for i, (code, sigs, want_rc, marker) in enumerate(cases):
        t = tmp_path / str(i); t.mkdir()
        calls = ''.join(f'forward {s}; ' for s in sigs.split())
        body = (f'CHILD=""; GOT_USR1=0; GOT_TERM=0\n{fwd}\n'
                f'run_bg() {{ {calls}return {code}; }}\nPARAMS=p; EXPECT=L40S\n{fn}\nscore main\necho AFTER')
        rc, out = _run_block(t, body)
        assert rc == want_rc, (code, sigs, out)
        assert (t / 'root' / 'logs' / 'chain' / '9002.clean_stop').exists() is marker, (code, sigs, out)
        if code == 3 and not marker:
            assert 'the chain stops here' in out, out


def test_submit_refuses_untagged_or_dirty(submit_repo, tmp_path):
    code = tmp_path / 'code2'
    shutil.copytree(submit_repo, code)
    subprocess.run(['git', '-C', str(code), 'tag', '-d', 'research-ADR-action-dependent-relevance-params-test'],
                   check=True, capture_output=True)
    rc, out, log, _ = run_submit(code, tmp_path, 'smoke')
    assert rc == 1 and 'not at an ADR params or deviation tag' in out and log == []
    (code / 'stray.txt').write_text('x')
    rc, out, log, _ = run_submit(code, tmp_path, 'tokcheck')
    assert rc == 1 and 'dirty checkout' in out and log == []


def test_submit_exclude_pending(submit_repo, tmp_path):
    write_tokchecks(tmp_path / 'root' / 'tokcheck')
    run_submit(submit_repo, tmp_path, 'smoke', 'qwen3-8b', 'qwen3.5-9b')
    rc, out, _, _ = run_submit(submit_repo, tmp_path, 'exclude-pending', queue='9002\n123\n')
    assert rc == 0, out
    sc = (tmp_path / 'stub' / 'scontrol.log').read_text().splitlines()
    assert sc == [f'update JobId=9002 ExcNodeList={EXCL}']
    assert '-t PD' in (tmp_path / 'stub' / 'squeue.log').read_text()


# ============================================================================ public text
PUBLIC = [REPO / 'wf/research/adr' / f for f in ('score.py', 'gate.py', 'mock.py', 'tokcheck.py')]
PUBLIC += [REPO / 'pace' / f for f in ('ADR_submit.sh', 'ADR_gpu.sbatch', 'ADR_tokcheck.sbatch')]
PUBLIC += [REPO / 'notes/research/paperA_cpu/designs/ADR_action_dependent_relevance.md', Path(__file__)]
BANNED = re.compile(r"/Users/|\bACL\b|\bEMNLP\b|\bNeurIPS\b|\bFindings\b|\bsubmission\b|\bvenue\b|GPU-hour cap|"
                    r"owner removed|budget is no longer|\bmanuscript\b|annotation key|/storage/|gmat3", re.I)


def test_public_text_scan():
    for p in PUBLIC:
        txt = p.read_text()
        if p == Path(__file__):
            txt = txt.split('# ' + '=' * 76 + ' public text')[0]
        hits = BANNED.findall(txt)
        assert not hits, (p.name, hits)
