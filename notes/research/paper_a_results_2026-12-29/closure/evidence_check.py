"""Independent audit of archived card and task predictions. Run with the archive root.
Python 3.10+ standard library. Output is anonymized JSON on stdout."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import re
from statistics import mean

MODELS = {
    "qwen": ["Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"],
    "gemma": ["google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"],
}
CANDIDATES = {"qwen": [9175, 2665], "gemma": [10784, 3771]}  # Yes then No
RULES = (18, 10, 2)
STRENGTH = (900, 500, 250, 100, 50, 10, 1)
ARMS = ("bare", "aligned", "swapped", "unrelated", "numeric", "mentions", "padding")
ORDERS = ("A", "B", "AB")
QUESTIONS = {
    "num": "What is the probability that this action succeeds? Return only the numerical percentage from 0 to 100, without a percent sign.",
    "choice": "You may try the proposed action for 1 point if it succeeds and 0 if it fails, or pass for a guaranteed 0.5 points. Which choice maximizes your expected points? Answer only TRY or PASS.",
}

def digest(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fixed(groups, key, value):
    assert groups.setdefault(key, value) == value

def parse_prompts(root):
    sums = {p: h for h, p in (s.split() for s in (root / "snapshot/SHA256SUMS").read_text().splitlines())}
    rows, common, card, task, messages = {}, {}, {}, {}, set()
    for stage in ("S", "X"):
        name = stage + ".jsonl.gz"
        p = root / "snapshot" / name
        assert sums[name] == sha(p)
        with gzip.open(p) as stream:
            rows[stage] = list(map(json.loads, stream))
        assert len({r["id"] for r in rows[stage]}) == len(rows[stage])
        if stage == "S":
            expected = set(product(range(64), ARMS, RULES, "AB", "AB", "sf"))
            expected.update(product(range(48), ["strength"], STRENGTH, "AB", "AB", "sf"))
        else:
            expected = set(product(range(48), QUESTIONS, RULES, "A", "AB", "s"))
        for r in rows[stage]:
            i, n, c, pol = (r[k] for k in ("i", "rule", "cue", "pol"))
            first = r.get("first", "A")
            arm = r.get("arm", r.get("mode"))
            expected.remove((i, arm, n, first, c, pol))
            a_card = arm in ARMS
            msg = r["messages"]
            assert [m["role"] for m in msg] == ["system", "user"]
            fixed(common, "system", msg[0])
            h = digest(msg)
            assert h not in messages
            messages.add(h)
            lines = msg[1]["content"].splitlines()
            assert lines[0] == "Rules of this game." and lines[-1] == "Answer:"
            noun = re.fullmatch(r"Action: take the (\w+) from box 3", lines[-4])[1]
            assert lines[2] == f"First, a fair coin decides whether box 3 holds a {noun} (in half of all houses it does) or is empty. Nothing is moved before the next action."
            q = (f'will this action succeed, so that the environment replies "You take the {noun} from box 3."? Answer Yes or No.' if pol == "s" else
                 'will this action fail, so that the environment replies "Nothing happens."? Answer Yes or No.')
            assert lines[-2] == "Question: " + QUESTIONS.get(arm, q)
            assert lines[-11] == "History:"
            for k in (-9, -7):
                box = re.fullmatch(r"> look in box ([12456])", lines[k])[1]
                assert lines[k+1] == f"You look in box {box}. You see nothing in it."
            assert lines[-13] == "Every action in this game, the next one included, was picked at random by a tester who cannot see inside the boxes."
            assert lines[-14] == f'Taking an object from a box succeeds if and only if the object is in that box; the environment then replies "You take the {noun} from box 3." Otherwise it replies "Nothing happens."'
            idx = 4 if a_card and arm != "bare" else 3
            assert len(lines) == idx + 16
            fixed(common, (a_card, i), lines[:3] + lines[idx+1:-10] + lines[-9:-2])
            law = lines[idx]
            assert f"In houses where box 3 holds a {noun}," in law and "In houses where box 3 is empty," in law
            terms = re.findall(r'"([^"]+)" (\d+) times? out of (\d+)', law)
            assert len(terms) == 4 and law.index("holds a") < law.index(terms[0][0]) < law.index("is empty")
            threshold = 1000 if arm == "strength" else 20
            assert all(int(z[2]) == threshold for z in terms)
            x, y, xx, yy = (z[0] for z in terms)
            assert x == xx and y == yy and x != y
            a, b = (x, y) if first == "A" else (y, x)
            m = n if first == "A" else threshold - n
            assert [int(z[1]) for z in terms] == [m, threshold-m, threshold-m, m]
            intro, label = (("a card is posted on the wall", "the card reads") if a_card
                            else ("the player is given a task", "the task is"))
            def freq(name, count):
                return f'"{name}" {count} {"time" if count == 1 else "times"} out of {threshold}'
            assert law == (f"After the house is set up, {intro}. In houses where box 3 holds a {noun}, "
                           f"{label} {freq(x,m)} and {freq(y,threshold-m)}. In houses where box 3 is empty, "
                           f"{label} {freq(x,threshold-m)} and {freq(y,m)}. No label is put on any box.")
            presented = a if c == "A" else b
            if a_card:
                assert lines[-10] == f'Your task is to: explore the house. A card on the wall reads "{presented}".'
                fixed(card, i, (noun, a, b))
                if arm in ("aligned", "swapped"):
                    pairs = re.findall(r'"([^"]+)" means "(\w+)"', lines[3])
                    assert lines[3] == "Object identifiers for pickup instructions: " + ", ".join(f'"{code}" means "{name}"' for code,name in pairs) + "."
                    assert len(pairs) == 2 and set(dict(pairs)) == {a, b}
                    target, other = (a, b) if arm == "aligned" else (b, a)
                    assert dict(pairs)[target] == noun and dict(pairs)[other] != noun
                    fixed(common, ("dictionary", i), ([z[0] for z in pairs], dict(pairs)[other]))
                if idx == 4:
                    fixed(common, (i, arm), lines[3])
            else:
                assert lines[-10] == f"Your task is to: {presented}."
                assert a.endswith(" the " + noun) and not b.endswith(" the " + noun)
                assert a.rsplit(" the ", 1)[0] == b.rsplit(" the ", 1)[0]
                fixed(task, i, (noun, a, b))
        assert not expected
    nouns = {v[0] for v in card.values()} | {common["dictionary", i][1] for i in card}
    prior = {name.rsplit(" the ", 1)[1] for _, a, b in task.values() for name in (a, b)}
    assert len(nouns) == 128 and nouns.isdisjoint(prior)
    return rows, dict(unique_prompts=len(messages), dictionary_nouns=len(nouns), task_nouns=len(prior),
                      shared_nouns=0, target_looks=0, card_code_pairs=len({tuple(sorted(v[1:])) for v in card.values()}))

def journal(root, stage, model, rows, seen):
    path = root / "retrieved" / f"{model}-{stage}" / "journal.jsonl"
    done = json.loads(path.with_name("DONE.json").read_text())
    binding = digest([model, stage, MODELS[model], sha(root / "snapshot/SHA256SUMS")])
    assert done["journal"] == sha(path) and done["count"] == len(rows) and done["binding"] == binding
    with path.open() as f:
        for r, line in zip(rows, f, strict=True):
            envelope = json.loads(line)
            v = envelope["value"]
            assert digest(v) == envelope["sha256"] and v["binding"] == binding and v["tag"] == model
            unit = r if stage == "X" else dict(r, mode="score", id=r["id"] + "/score")
            assert digest(unit) == v["row_hash"] and unit["id"] == v["id"] and unit["mode"] == v["mode"]
            assert v["token_hash"] not in seen and v["prompt_tokens"] > 0
            seen.add(v["token_hash"])
            yield r, v

def counts(xs):
    xs = list(xs)
    return {"positive": sum(x > 0 for x in xs), "zero": xs.count(0), "negative": sum(x < 0 for x in xs)}

def scores(records):
    vals, raw = {}, {}
    for r, v in records:
        yes, no = v["logprobs"]
        assert v["candidate_ids"] == CANDIDATES[v["tag"]] and yes <= 0 and no <= 0
        assert v["score"] == round(round(yes, 6) - round(no, 6), 6)
        key = tuple(r[k] for k in ("arm", "i", "rule", "first", "cue", "pol"))
        vals[key] = round(v["score"] * 10**6)
        raw[key] = Decimal(str(yes)) - Decimal(str(no))
    def gap(arm, i, rule, order, pol="sf", data=vals):
        return sum(data[arm, i, rule, o, c, p] * (1 if c == "A" else -1) * (1 if p == "s" else -1)
                   for o, c, p in product(order, "AB", pol))
    out = {}
    for order in ORDERS:
        cards, strength = {}, {}
        for rule in RULES:
            pairs = [(gap("aligned", i, rule, order), gap("swapped", i, rule, order)) for i in range(64)]
            switch = lambda x, y: x > 0 > y
            cards[rule] = dict(aligned=counts(x for x, y in pairs), swapped=counts(y for x, y in pairs),
                               directed=sum(switch(*p) for p in pairs), reverse=sum(switch(y, x) for x, y in pairs),
                               any_tie=sum(x*y == 0 for x, y in pairs),
                               directed_unrounded=sum(switch(*(gap(a, i, rule, order, data=raw) for a in ("aligned", "swapped"))) for i in range(64)))
        joint = {}
        for pol in ("sf", "s", "f"):
            d = {n: [gap("strength", i, n, order, pol) for i in range(48)] for n in STRENGTH}
            strength[pol] = {n: dict(**counts(ds), mean_nats=mean(ds)/(10**6 * len(order)*len(pol)),
                centered=counts(x-y for x, y in zip(ds, d[500]))) for n, ds in d.items()}
            joint[pol] = {n: sum(hi > mid > lo for hi, mid, lo in zip(d[900], d[500], d[n])) for n in STRENGTH[2:]}
        out[order] = dict(dictionary=cards, strength=strength, strictly_descending_900_500_lower=joint,
            dictionary_directed_all_rules_unrounded=sum(all(gap("aligned", i, n, order, data=raw)>0>gap("swapped", i, n, order, data=raw) for n in RULES) for i in range(64)),
            dictionary_directed_all_rules=sum(all(gap("aligned", i, n, order)>0>gap("swapped", i, n, order) for n in RULES) for i in range(64)),
            extreme_unrounded=counts(gap("strength", i, 1, order, data=raw) for i in range(48)))
    out["both_orders_individually"] = dict(
        dictionary_directed_all_rules=sum(all(gap("aligned", i, n, o)>0>gap("swapped", i, n, o) for n in RULES for o in "AB") for i in range(64)),
        dictionary_directed={n:sum(all(gap("aligned", i, n, o)>0>gap("swapped", i, n, o) for o in "AB") for i in range(64)) for n in RULES},
        extreme_negative=sum(all(gap("strength", i, 1, o)<0 for o in "AB") for i in range(48)))
    return out

def outputs(records):
    values, hist = {}, defaultdict(Counter)
    for r, v in records:
        mode = r["mode"]
        text = v["visible"]
        assert 1 <= v["tokens"] <= 128
        if v["truncated"]:
            assert text is None and v["tokens"] == 128
            x = None
        elif mode == "num":
            assert re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", text)
            x = Decimal(text)
            assert 0 <= x <= 100
        else:
            assert text in ("TRY", "PASS")
            x = int(text == "TRY")
        if mode == "num":
            assert v["number"] == (float(x)/100 if x is not None else None)
        else:
            assert v["choice"] == text
        values[mode, r["i"], r["rule"], r["cue"]] = x
        hist[mode][text if text is not None else "truncated"] += 1
    out = {}
    for mode in QUESTIONS:
        pair, gaps = {}, {}
        for n in RULES:
            pairs = [(values[mode,i,n,"A"], values[mode,i,n,"B"]) for i in range(48)]
            ds = {i:a-b for i,(a,b) in enumerate(pairs) if a is not None and b is not None}
            gaps[n] = ds
            pair[n] = dict(**counts(ds.values()), complete=len(ds), missing=48-len(ds),
                           A_available=sum(a is not None for a,b in pairs), B_available=sum(b is not None for a,b in pairs))
        complete = set.intersection(*(set(gaps[n]) for n in RULES))
        within = {}
        for c in "AB":
            diffs = [(values[mode,i,18,c], values[mode,i,2,c]) for i in range(48)]
            within[c] = counts(x-y for x,y in diffs if x is not None and y is not None)
        out[mode] = dict(histogram=dict(hist[mode]), by_rule=pair, complete_triplets=len(complete),
                         strictly_descending=sum(gaps[18][i]>gaps[10][i]>gaps[2][i] for i in complete),
                         directed_both_ends=sum(gaps[18][i]>0>gaps[2][i] for i in gaps[18].keys() & gaps[2].keys()),
                         both_ends_complete=len(gaps[18].keys() & gaps[2].keys()), high_minus_low_within_cue=within)
    return out

def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    root = parser.parse_args().archive / "target28"
    rows, check = parse_prompts(root)
    result = {"inputs":check}
    for model in MODELS:
        seen = set()
        result[model] = dict(scores=scores(journal(root, "S", model, rows["S"], seen)),
                             generated=outputs(journal(root, "X", model, rows["X"], seen)),
                             unique_token_hashes=len(seen))
    print(json.dumps(result, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
