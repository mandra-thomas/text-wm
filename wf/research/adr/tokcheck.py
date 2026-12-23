"""ADR token and template check for one tokenizer at an exact revision (design section 11; pre-freeze, no GPU).

Port of the design-time `tokcheck_cluster.py`. It renders ADR prompts exactly as the scorer does (`score.prefix`: the
model's own template with the LS pins, the pinned generation ending and the ids check) and runs the scorer's G-TOK
(`score.gtok_check`) for all 14 candidate letters over the sample cells of the first six dev families, both
mappings. For each letter: the natural form (one token, the same id in every prompt, decoding to the letter) and the
alternative form (the other of the bare and leading-space pieces, if a single distinct token). It also reports where
the system text lands (Mistral: in the last user turn), whether the rendered prompt equals the design-time pinned
string (Qwen, Gemma), whether the revision is the required full revision, and the mean prompt length in tokens over
every cell of three dev families.

Cluster commands (CPU, the shared Hugging Face cache, offline; `pace/ADR_tokcheck.sbatch` runs exactly these):
  python -m wf.research.adr.tokcheck --model mistralai/Mistral-7B-Instruct-v0.3 --revision c170c708c41dac9275d15a8fff4eca08d52bab71 --kind mistral --out tokcheck_mistral.json
  python -m wf.research.adr.tokcheck --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --kind qwen3 --out tokcheck_qwen3-8b.json
A third command, non-gating (a record, not read by `verify`), covers the exact Gemma prompt the scorer sends (its own
template under the LS roster pins; `equals_design_pinned` records whether it equals the design-time pinned string):
  python -m wf.research.adr.tokcheck --model google/gemma-4-31B-it --revision 842da3794eaa0b77d5f08bae87a17459d91ff475 --kind gemma4 --out tokcheck_gemma4-31b-it.json
Check in the outputs: G-TOK passes for all 14 letters, the alternative forms are as expected, the Mistral system
text lands in the last user turn, and the mean prompt length.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

from wf.research.adr import items as A
from wf.research.adr import params as PR
from wf.research.adr import score as S

PINNED = {   # the design-time strings (reported for comparison; the scorer renders with the roster pins)
    'qwen3': '<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
    'gemma4': '<bos><|turn>system\n{s}<turn|>\n<|turn>user\n{u}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>',
    'mistral': None,
}
SAMPLE_CELLS = [dict(stage='O', arm='goal', line='own', r=5, mode='p8'), dict(stage='B', arm='goal', line='other', r=5),
                dict(stage='S', arm='goal', line='neutral', r=5, mode='m8', z=0), dict(stage='O', arm='ind', line='own', r=5, mode='z0'),
                dict(stage='O', arm='rand', line='other', r=5, mode='m4')]


def system_placement(prefix, system):
    """Where the system text lands. Design: for Mistral (no system turn) it is in the last user turn, i.e. after the
    last [INST] and before the [/INST] that closes that turn (`in_last_user_turn`, machine-checked by `verify`)."""
    i = prefix.find(system); last_inst = prefix.rfind('[INST]')  # noqa: E702
    close = prefix.find('[/INST]', last_inst) if last_inst >= 0 else -1
    in_last = (i >= 0 and last_inst >= 0 and i > last_inst and close >= 0 and i + len(system) <= close)
    return dict(found=i >= 0, offset=i, after_last_INST=(last_inst >= 0 and i > last_inst) if i >= 0 else None,
                in_last_user_turn=bool(in_last))


def check(tok, spec, kind, fams, letters=A.CODE_CANDIDATES, name=''):
    prefixes, pinned_eq, placement = [], [], None
    for f in fams:
        for c in SAMPLE_CELLS:
            for j in (0, 1):
                r = A.render(f, c, j)
                _, p = S.prefix(tok, spec, r)
                prefixes.append(p)
                placement = placement or system_placement(p, r['system'])
                if PINNED.get(kind):
                    pinned_eq.append(p == PINNED[kind].format(s=r['system'], u=r['user']))
    lens = []
    for f in fams[:3]:
        for c in A.cells():
            ids, _ = S.prefix(tok, spec, A.render(f, c, 0))
            lens.append(len(ids))
    g = S.gtok_check(tok, prefixes, letters)
    return dict(name=name, kind=kind, spec=spec.tag, template_kwargs=spec.template_kwargs, gen_ending=spec.gen_ending,
                equals_design_pinned=(all(pinned_eq) if pinned_eq else None), system_placement=placement,
                letters=g['letters'], n_prompts=g['n_prompts'], mean_prompt_tokens=statistics.mean(lens),
                max_prompt_tokens=max(lens), tail_example=prefixes[0][-120:], **{'G-TOK_pass': g['G-TOK_pass']})


# The output file of each required check, as named in the cluster commands above (pace/ADR_tokcheck.sbatch).
FILES = {'mistral-7b-v0.3': 'tokcheck_mistral.json', 'qwen3-8b': 'tokcheck_qwen3-8b.json'}


def verify(dirpath, model):
    """'' if `model` needs no pre-freeze token check or its check file in `dirpath` passes; otherwise the reason.
    Pass: the file is this model's, at the required full revision (revision_ok), G-TOK passes with a single stable
    natural form for all 14 letters, and for Mistral the system text lands in the last user turn. The design's
    "alternative forms as expected" is not machine-checked (the design names no expected form; read it in the file).
    pace/ADR_submit.sh skips (does not submit) that model's smoke or main job until this passes."""
    req = PR.TOKCHECK_REQUIRED.get(model)
    if req is None:
        return ''
    p = Path(dirpath) / FILES[model]
    if not p.exists():
        return f'{p.name} does not exist'
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError) as e:
        return f'{p.name} unreadable ({type(e).__name__})'
    if d.get('model') != model:
        return f"{p.name} is for {d.get('model')!r}"
    if d.get('revision') != req or d.get('revision_ok') is not True:
        return f"{p.name}: revision {d.get('revision')!r} is not the required {req}"
    letters = d.get('letters') or {}
    if d.get('G-TOK_pass') is not True or set(letters) != set(A.CODE_CANDIDATES) \
            or not all(r.get('natural_single_stable') is True for r in letters.values()):
        return f'{p.name}: G-TOK did not pass for all {len(A.CODE_CANDIDATES)} letters'
    if model == 'mistral-7b-v0.3' and (d.get('system_placement') or {}).get('in_last_user_turn') is not True:
        return f'{p.name}: the system text does not land in the last user turn (after the last [INST], before [/INST])'
    return ''


def spec_for(hf_id):
    from wf.research.ls.models import ROSTER
    hit = [s for s in ROSTER.values() if s.hf_id == hf_id and s.tag in PR.MODELS]
    if len(hit) != 1:
        raise SystemExit(f'{hf_id} is not an ADR model of the roster')
    return hit[0]


def main(argv=None):
    ap = argparse.ArgumentParser(prog='wf.research.adr.tokcheck')
    ap.add_argument('--model', required=True, help='Hugging Face id')
    ap.add_argument('--revision', required=True, help='the FULL commit hash')
    ap.add_argument('--kind', required=True, choices=list(PINNED))
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    spec = spec_for(a.model)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision, trust_remote_code=True)
    out = check(tok, spec, a.kind, A.families('dev')[:6], name=f'{a.model}@{a.revision}')
    req = PR.TOKCHECK_REQUIRED.get(spec.tag)
    out.update(model=spec.tag, revision=a.revision, revision_required=req,
               revision_ok=(req is None or a.revision == req) and a.revision == spec.revision,
               commit=S.git_commit())
    tmp = a.out + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, a.out)
    print(a.model, 'G-TOK', out['G-TOK_pass'], 'revision_ok', out['revision_ok'], 'mean tokens',
          round(out['mean_prompt_tokens']), 'system in last user turn', out['system_placement'].get('in_last_user_turn'))
    return 0 if out['G-TOK_pass'] and out['revision_ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
