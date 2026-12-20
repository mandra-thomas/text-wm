"""NGC4666 builder-equality test (design EXP2, section 6 G0 and section 11 "Builder equality").

Conditions 1 to 3 (real, swapped, neutral task line; both readouts) of every sampled failure, and the competence
set's neutral prompts, built by the NGC4666 builder (wf.research.ngc.builder), must equal the wave B builder's
(`wf.sizes.arm_messages`, which uses `wf.rq1v.arm_messages` for the yes/no arms) checked out at the wave B rescoring
commit (de8312f). Levels:

  messages  (CPU, local): message lists compared by SHA-256; the wave B side runs in a subprocess whose import path is
            the de8312f checkout only, so its own code builds its prompts.
  tokens    (cluster: needs the model's pinned tokenizer): the wave B side encodes with its own scorer at de8312f
            (`LogoddsScorer.for_tokenizer` + `families.family_messages`, as `wf.tools.envcheck_tokens.dump`), this side
            with `NGCScorer.encode`; prompt, candidate and Yes/No token-id lists compared by (length, SHA-256 of the
            JSON list). For Qwen3-8B and Llama-3.1-8B the token-id digests stored by the wave B rescoring check
            (`rescore_tokens/serve2_<tag>.json`) are compared as well. For Ministral-3-8B, every NGC4666 prompt
            (all 14 conditions, both readouts) is also rendered with the template's date function fixed to two
            dates (identical token ids required) and no rendered prompt may contain "The current date" or "Le Chat".

Also checks that the builder's sample equals the frozen list and prints the sample record (size, assertion orders,
strata, control-object coverage, lexsem overlap). Exit 0 only if every comparison is identical.

  RUNS_DIR=<archive>/text-wm-fix12/runs python scripts/ngc_builder_equality.py --waveb-root <de8312f checkout> \
      --level messages --out builder_equality_messages.json
  ... --level tokens --model qwen3-8b --hf-cache <cache> [--stored-tokens <archive>/.../rescore_tokens] --out ...

Make the checkout with `git worktree add <scratch>/waveb de8312fdaf63f74bef290cefc8d7586f03545494` (remove it after).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wf.research.ngc import builder as Bd  # noqa: E402
from wf.research.ngc.params import ALL_CONDITIONS, MODELS, READOUTS, WAVEB_COMMIT  # noqa: E402

ARM = {("real", "cand"): "aligned", ("swapped", "cand"): "swapped", ("neutral", "cand"): "absent",
       ("real", "yn"): "yn_aligned", ("swapped", "yn"): "yn_swapped", ("neutral", "yn"): "yn_absent"}
SUCCESS_ARM = {"cand": "absent", "yn": "yn_absent"}
TWO_DATES = ((2024, 1, 15), (2031, 7, 3))


def msha(m) -> str:
    return hashlib.sha256(json.dumps(m, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def digest(ids: list[int]) -> list:
    return [len(ids), hashlib.sha256(json.dumps(ids).encode()).hexdigest()]


# The wave B side: runs inside the de8312f checkout, reads the item ids from a file, prints JSON.
WAVEB_MESSAGES = r"""
import hashlib, json, sys
from wf import rq1x, sizes
from wf.rq2 import load_items
ids = json.load(open(sys.argv[1]))
items = load_items()
sets = rq1x.rq1x_sets(items)
primary, succ = sets["primary"], sets["successes"]
by = {t["id"]: t for t in primary + succ}
def msha(m): return hashlib.sha256(json.dumps(m, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
out = {}
for i in ids["failures"]:
    for arm in ("aligned", "swapped", "absent", "yn_aligned", "yn_swapped", "yn_absent"):
        out[f"{i}|{arm}"] = msha(sizes.arm_messages(by[i], arm))
for i in ids["successes"]:
    for arm in ("absent", "yn_absent"):
        out[f"{i}|{arm}"] = msha(sizes.arm_messages(by[i], arm))
print(json.dumps(out))
"""

WAVEB_TOKENS = r"""
import hashlib, json, sys
import transformers
from wf import families, rq1x
from wf.constants import REVISIONS
from wf.rq2 import load_items
from wf.scoring.logodds import LogoddsScorer, transformers_major
ids, tag, cache = json.load(open(sys.argv[1])), sys.argv[2], (sys.argv[3] or None)
spec = families.spec_for(tag)
serve2 = (families.rescore_spec(tag) if tag in getattr(families, "RESCORE_MODELS", ()) else
          families.envcheck_spec(tag) if tag in getattr(families, "ENVCHECK_MODELS", ()) else spec)
extra = serve2.tokenizer_kwargs if transformers_major(transformers) >= 5 else {}
tok = transformers.AutoTokenizer.from_pretrained(spec.hf_id, revision=REVISIONS[spec.hf_id], trust_remote_code=True,
                                                 cache_dir=cache, local_files_only=True, **extra)
sc = LogoddsScorer.for_tokenizer(spec.hf_id, tok, model_tag=tag, template_kwargs=spec.template_kwargs)
items = load_items()
sets = rq1x.rq1x_sets(items)
primary, succ = sets["primary"], sets["successes"]
by = {t["id"]: t for t in primary + succ}
def dg(x): return [len(x), hashlib.sha256(json.dumps(x).encode()).hexdigest()]
out = {}
for i in ids["failures"]:
    for arm in ("aligned", "swapped", "absent", "yn_aligned", "yn_swapped", "yn_absent"):
        out[f"{i}|{arm}|prompt"] = dg(families._ids(sc._encode(families.family_messages(spec, by[i], arm))))
for i in ids["successes"]:
    for arm in ("absent", "yn_absent"):
        out[f"{i}|{arm}|prompt"] = dg(families._ids(sc._encode(families.family_messages(spec, by[i], arm))))
for i in ids["failures"] + ids["successes"]:
    for name in ("o_plus", "o_minus"):
        out[f"{i}|{name}"] = dg(families._ids(sc._encode_candidate(by[i]["candidates"][name])))
for w in families.YES_NO:
    out[f"answer|{w}"] = dg(families._ids(sc._encode_candidate(w)))
print(json.dumps({"transformers": transformers.__version__, "records": out}))
"""


def waveb(code: str, root: Path, ids: dict, *args: str) -> dict:
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != WAVEB_COMMIT:
        raise SystemExit(f"{root} is at {head or '?'}, not the wave B rescoring commit {WAVEB_COMMIT}")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(ids, fh)
    env = {**os.environ, "PYTHONPATH": str(root)}
    p = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(root)!r})\n" + code,
                        fh.name, *args], cwd=root, env=env, capture_output=True, text=True)
    os.unlink(fh.name)
    if p.returncode:
        raise SystemExit(f"wave B side failed:\n{p.stderr[-3000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def compare(a: dict, b: dict) -> dict:
    keys = sorted(set(a) | set(b))
    diff = [k for k in keys if a.get(k) != b.get(k)]
    return {"n_compared": len(keys), "n_different": len(diff), "first_different": diff[:10], "identical": not diff}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--waveb-root", required=True, help="a checkout of the wave B rescoring commit")
    ap.add_argument("--level", choices=("messages", "tokens"), required=True)
    ap.add_argument("--model", choices=sorted(MODELS))
    ap.add_argument("--hf-cache", default=os.environ.get("HF_HOME"))
    ap.add_argument("--stored-tokens", help="folder with serve2_<tag>.json (Qwen3-8B, Llama-3.1-8B)")
    ap.add_argument("--limit", type=int, default=None, help="first N sampled items only (a quick look; not the test)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    primary, succ = Bd.load_population()
    frozen = Bd.frozen_ids()
    drawn = sorted(t["id"] for t in Bd.draw_sample(primary))
    by = {t["id"]: t for t in primary}
    fails = [by[i] for i in frozen][: a.limit]
    lex = {t["id"] for t in __import__("wf.lexsem", fromlist=["sample"]).sample(primary)}
    res: dict = {"level": a.level, "waveb_commit": WAVEB_COMMIT,
                 "sample_equals_frozen_list": drawn == sorted(frozen),
                 "frozen_list_sha256_ok": Bd.ids_sha256(frozen) == __import__(
                     "wf.research.ngc.params", fromlist=["ITEMS_TXT_SHA256"]).ITEMS_TXT_SHA256,
                 "sample_record": Bd.describe_sample([by[i] for i in frozen], lex),
                 "n_failures_compared": len(fails), "n_successes_compared": len(succ)}
    ids = {"failures": [t["id"] for t in fails], "successes": [t["id"] for t in succ]}
    ok = res["sample_equals_frozen_list"] and res["frozen_list_sha256_ok"]

    if a.level == "messages":
        theirs = waveb(WAVEB_MESSAGES, Path(a.waveb_root), ids)
        ours = {f"{t['id']}|{ARM[(c, r)]}": msha(Bd.messages(t, c, r)) for t in fails
                for (c, r) in ARM}
        ours.update({f"{t['id']}|{SUCCESS_ARM[r]}": msha(Bd.success_messages(t, r)) for t in succ for r in READOUTS})
        res["messages"] = compare(ours, theirs)
        ok &= res["messages"]["identical"]
    else:
        if not a.model:
            ap.error("--model is required at the tokens level")
        import transformers

        from wf.research.ngc.scorer import NGCScorer, date_patch_effective, fixed_date_render

        spec = MODELS[a.model]
        tok = transformers.AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision, cache_dir=a.hf_cache,
                                                         local_files_only=True, trust_remote_code=True,
                                                         **spec.tokenizer_kwargs)
        sc = NGCScorer(spec, load=False, tokenizer=tok, model=object())
        theirs = waveb(WAVEB_TOKENS, Path(a.waveb_root), ids, a.model, a.hf_cache or "")
        ours = {}
        for t in fails:
            for (c, r), arm in ARM.items():
                ours[f"{t['id']}|{arm}|prompt"] = digest(sc.encode(Bd.messages(t, c, r)))
        for t in succ:
            for r in READOUTS:
                ours[f"{t['id']}|{SUCCESS_ARM[r]}|prompt"] = digest(sc.encode(Bd.success_messages(t, r)))
        for t in fails + succ:
            for name in ("o_plus", "o_minus"):
                ours[f"{t['id']}|{name}"] = digest(sc.encode_candidate(t["candidates"][name]))
        for w in ("Yes", "No"):
            ours[f"answer|{w}"] = digest(sc.encode_candidate(w))
        res["tokens_vs_waveb_builder"] = compare(ours, theirs["records"])
        res["waveb_transformers"] = theirs["transformers"]
        ok &= res["tokens_vs_waveb_builder"]["identical"]
        if a.stored_tokens and a.model in ("qwen3-8b", "llama3.1-8b"):
            st = json.loads((Path(a.stored_tokens) / f"serve2_{a.model}.json").read_text())["records"]
            res["tokens_vs_stored_serve2"] = compare(ours, {k: st.get(k) for k in ours})
            ok &= res["tokens_vs_stored_serve2"]["identical"]
        elif a.model in ("qwen3-8b", "llama3.1-8b"):
            res["tokens_vs_stored_serve2"] = "not run: --stored-tokens not given"
            ok = False
        if spec.forbidden_in_prompt:
            bad_date, bad_str, n = [], [], 0
            for t in fails:
                ctrl = Bd.control_object(t)
                for c in ALL_CONDITIONS:
                    for r in READOUTS:
                        m = Bd.messages(t, c, r, ctrl)
                        if m is None:
                            continue
                        n += 1
                        if fixed_date_render(sc, m, TWO_DATES[0]) != fixed_date_render(sc, m, TWO_DATES[1]):
                            bad_date.append(f"{t['id']}|{c}|{r}")
                        text = sc.render_text(m)
                        bad_str += [f"{t['id']}|{c}|{r}|{s}" for s in spec.forbidden_in_prompt if s in text]
            res["two_date_render"] = {"n_prompts": n, "n_different": len(bad_date), "first": bad_date[:10],
                                      "dates": TWO_DATES}
            res["forbidden_strings"] = {"n_found": len(bad_str), "first": bad_str[:10]}
            probe = date_patch_effective(sc, TWO_DATES)
            res["two_date_patch_positive_control"] = probe
            ok &= not bad_date and not bad_str and probe["effective"]
    res["pass"] = bool(ok) and a.limit is None
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))
    print(json.dumps({k: v for k, v in res.items() if k != "sample_record"}, sort_keys=True)[:2000])
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
