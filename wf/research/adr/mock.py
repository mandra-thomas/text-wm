"""Mock backend for the ADR scorer tests (CPU, no model). Refused outside the tests (score.make_backend).

`FakeTok` is a deterministic regex tokenizer with a Qwen-like chat template (thinking off writes the empty think
block): special strings are single tokens, a word or punctuation mark may carry one leading space, other whitespace is
one token per character. A code letter after the template's final newline is therefore one token, and the
leading-space piece is a second, distinct single token (the alternative form). Ids are hashes of the pieces, so they
are the same in every process. `FakeTok(merge_newline=True)` lets a newline merge into the following word, so the
letter's natural form changes the prefix's last token: G-TOK fails.

`MockBackend` returns next-token log-probabilities keyed by `items.prompt_hash(rec)`: reader 'exact' reads the
exact probability of the target event (clipped to [0.03, 0.97]) with a small deterministic per-prompt perturbation,
reader 'flat' gives 0.5 everywhere (G-MAP and G-DET fail: not admitted). Two-code mass 0.9, split 0.8 / 0.2 between
the natural and the alternative form. Environment: WF_ADR_MOCK_READER, WF_ADR_MOCK_STOP_AFTER (stop after that many
families in this process, as a signal would), WF_ADR_MOCK_MERGE_NEWLINE.
"""
from __future__ import annotations

import hashlib
import math
import os
import re

from wf.research.adr import items as A
from wf.research.ls.models import QWEN_OFF, Spec

SPECIALS = ('<|im_start|>', '<|im_end|>', '<think>', '</think>')
MOCK_SPEC = Spec('mock', 'mock/mock', '0' * 40, 'anchor', 'shared', 'cpu', 0, 0,
                 template_kwargs={'enable_thinking': False}, gen_ending=QWEN_OFF)


class FakeTok:
    SAFE = 2 + max(len(x) for x in SPECIALS)   # characters a match may read ahead of its start, with margin
    EXT, CACHE_MAX = 8, 8192                   # longest extension looked up; cache size before it is cleared

    def __init__(self, merge_newline=False):
        sp = '|'.join(re.escape(s) for s in SPECIALS)
        word = r'\s?[A-Za-z0-9]+' if merge_newline else r' ?[A-Za-z0-9]+'
        self.rx = re.compile(f'{sp}|{word}| ?[^\\sA-Za-z0-9]|\\s')
        self.pieces = {}                 # id -> piece
        self._ids = {}                   # piece -> id (cache: the hash of a piece is computed once)
        self._cache = {}                 # text -> (ids, end offsets) of recently encoded texts
        self.all_special_ids = [self._id(s) for s in SPECIALS]
        self.pad_token_id = self.eos_token_id = self._id('<|im_end|>')

    def _id(self, piece):
        i = self._ids.get(piece)
        if i is None:
            i = int(hashlib.sha256(piece.encode()).hexdigest()[:8], 16)
            self._ids[piece] = i
            self.pieces[i] = piece
        return i

    def encode(self, text, add_special_tokens=False):
        # The pattern's alternatives cover every character (a special string, a word, a non-space non-word character,
        # or one whitespace character), so the pieces always join to the text. Speed (G-TOK encodes each prefix, then
        # prefix + letter): the match at position i depends only on text[i:] and reads at most one character past its
        # end or SAFE characters ahead of i, so when text extends a cached text by at most EXT characters, the tokens
        # that end at or before a boundary SAFE characters short of the cached text's end are unchanged and only the
        # rest is re-tokenized. tests/test_adr_score.py checks the ids against the uncached reference tokenizer.
        get, new = self._ids.get, self._id
        hit = None
        for n in range(1, min(self.EXT, len(text)) + 1):
            hit = self._cache.get(text[:-n])
            if hit is not None:
                break
        if hit is not None:
            cut = len(text) - n - self.SAFE
            lids, lends = hit
            k = len(lends) - 1
            while k >= 0 and lends[k] > cut:
                k -= 1
            b = lends[k] if k >= 0 else 0
            ids, ends = lids[:k + 1], lends[:k + 1]
            pieces = self.rx.findall(text, b)
        else:
            ids, ends, b = [], [], 0
            pieces = self.rx.findall(text)
        e = b
        for q in pieces:
            ids.append(get(q) or new(q))
            e += len(q)
            ends.append(e)
        if len(self._cache) >= self.CACHE_MAX:
            self._cache.clear()
        self._cache[text] = (ids, ends)
        return list(ids)

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': self.encode(text)}

    def decode(self, ids, skip_special_tokens=False):
        drop = set(self.all_special_ids) if skip_special_tokens else set()
        return ''.join(self.pieces[i] for i in ids if i not in drop)

    def convert_ids_to_tokens(self, i):
        return self.pieces[i]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True, **kw):
        text = ''.join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            text += QWEN_OFF if not enable_thinking else '<|im_start|>assistant\n<think>\n'
        return self.encode(text) if tokenize else text


def _u(rec, salt):
    h = hashlib.sha256((A.prompt_hash(rec) + salt).encode()).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)


class MockBackend:
    def __init__(self, reader='exact', stop_after=None, merge_newline=False):
        self.tok = FakeTok(merge_newline)
        self.spec = MOCK_SPEC
        self.revision = MOCK_SPEC.revision
        self.device = 'mock-cpu'
        self.env = {'backend': 'mock', 'reader': reader}
        self.reader = reader
        self.stop_after = stop_after
        self.n_scored = 0
        self.log = []                    # (prompt_key, gate) of every scored prompt, in order

    @classmethod
    def from_env(cls, model):
        sa = os.environ.get('WF_ADR_MOCK_STOP_AFTER')
        return cls(os.environ.get('WF_ADR_MOCK_READER', 'exact'), int(sa) if sa else None,
                   os.environ.get('WF_ADR_MOCK_MERGE_NEWLINE') == '1')

    def stop(self, n_new):
        return self.stop_after is not None and n_new >= self.stop_after

    def prob(self, rec):
        if self.reader == 'flat':
            return 0.5
        p = min(max(rec['exact'], 0.03), 0.97)
        return min(max(p + 0.02 * (2 * _u(rec, 'p') - 1), 0.01), 0.99)

    def next_logprobs(self, ids, form_ids, rec):
        self.n_scored += 1
        self.log.append((rec['fid'], rec['prompt_key'], rec['gate']))
        p = self.prob(rec)
        pc = {rec['target_code']: 0.9 * p, rec['other_code']: 0.9 * (1 - p)}
        out = {}
        for c, q in pc.items():
            f = [self.tok._id(c), self.tok._id(' ' + c)]
            out[f[0]], out[f[1]] = math.log(0.8 * q), math.log(0.2 * q)
        missing = set(form_ids) - set(out)
        if missing:
            raise AssertionError(f'mock: unexpected form ids {missing}')
        top = max(out, key=out.get)
        return {i: out[i] for i in form_ids}, top, out[top]

    def generate(self, ids, n, rec):
        return self.tok.encode(rec['target_code'] + ' and more text here')[:n]
