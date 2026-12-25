"""Rebuild the historical roster, policy-query extrema and public-tokenizer lengths without model calls."""
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def prompt_id(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).digest()


def house_catalog(root, cache):
    import tokenizers
    sys.path.insert(0, str(root / "house"))
    from wf.research.ls import build
    pins = json.loads((root / "tokenizer/pins.json").read_bytes())
    vocab = {}
    for family in ("flash", "pro"):
        raw = (cache / family / "tokenizer.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == pins[family]["files"]["tokenizer.json"]
        vocab[family] = tokenizers.Tokenizer.from_str(raw.decode())
    known = set()
    frozen = {}
    for name in ["pilot_score", "pilot_remaining", "score_core8", "score_to24", "score_to96",
                 "score_controls", "score_graded"]:
        data = (root / "house/manifests" / (name + ".jsonl")).read_bytes()
        assert hashlib.sha256(data).hexdigest() == json.loads((root / "house/panel_digests.json").read_bytes())[name]["sha256"]
        frozen[name] = {prompt_id(json.loads(row)["messages"]) for row in data.splitlines()}
        known.update(frozen[name])
    panels = {}
    seen = set()
    for part, size in (("practice", 12), ("evaluation", 96)):
        items = build.items_for(part, size)
        if part == "evaluation":
            hashes = json.loads((root / "house/family_sha256.json").read_bytes())
            assert [i["item_hash"] for i in items] == hashes
        types = build.prompt_types(build.PARTITION_ARMS[part])
        by_arm = Counter(pt.arm for pt in types)
        counts = Counter()
        tokens = Counter()
        byte_count = 0
        part_ids = set()
        for item in items:
            messages = [build.messages(item, pt) for pt in types]
            flat = [m["content"] for msg in messages for m in msg]
            byte_count += sum(len(s.encode()) for s in flat)
            for family, tokenizer in vocab.items():
                encoded = tokenizer.encode_batch(flat, add_special_tokens=False)
                overhead = 5 if family == "flash" else 4
                tokens[family] += sum(len(t.ids) for t in encoded) + len(messages)*overhead
            ids = {prompt_id(m) for m in messages}
            assert len(ids) == len(types)
            assert not seen.intersection(ids)
            seen.update(ids)
            part_ids.update(ids)
            for name, subset in frozen.items():
                counts[name] += len(ids & subset)
        panels[part] = dict(families=size, per_family=len(types), arm_counts_per_family=by_arm,
                            unique=len(part_ids), content_bytes=byte_count, direct_token_totals=tokens,
                            overlap=dict(counts), overlap_any=len(known & part_ids))
    assert panels["evaluation"]["unique"] == 34176
    assert panels["practice"]["unique"] == 1104
    return panels


def query_bounds(depth, size):
    """Count simultaneous menu predictions, skipping singletons. Uniform choice is a planning reference."""
    prerequisites = [0]*size
    for i in range(depth):
        if i+1 < depth:
            prerequisites[i] |= 1 << (i+1)
        if depth+i < size:
            prerequisites[i] |= 1 << (depth+i)

    @lru_cache(None)
    def visit(done, failed):
        if done & 1:
            assert done.bit_count() == size
            return (0, 0, 0, 0, 0, 0)
        menu = [i for i in range(size) if not ((done | failed) >> i) & 1]
        child = []
        for i in menu:
            if prerequisites[i] & ~done:
                child.append(visit(done, failed | (1 << i)))
            else:
                child.append(visit(done | (1 << i), 0))
        calls = len(menu) if len(menu) > 1 else 0
        return (calls + min(x[0] for x in child), calls + max(x[1] for x in child),
                calls + sum(x[2] for x in child)/len(child), calls + child[0][3],
                calls + child[-1][4], 1 + max(x[5] for x in child))
    return visit(0, 0)


def closed_loop(archive):
    with (archive / "prior/executed/episodes.csv").open() as f:
        roster = list(csv.DictReader(f))
    with (archive / "crafting/games.csv").open() as f:
        openings = [row for row in csv.DictReader(f) if row["model"] == "qwen3.5-9b"]
    assert len(roster) == len(openings) == 180
    cells = Counter()
    totals = Counter()
    for i, (r, o) in enumerate(zip(roster, openings)):
        depth = int(r["depth"])
        size = int(o["AA_open_feas"]) + int(o["AA_open_infeas"])
        assert i == int(r["game"]) and r["depth"] == o["depth"]
        assert size == int(r["oracle"])
        assert (o["visibility"] == "explicit") == (r["explicit"] == "1")
        lo, hi, avg, first, last, n = query_bounds(depth, size)
        assert n == int(r["none"]) and n <= {2:14, 3:22, 4:32}[depth]
        cells[f'{depth}/{o["visibility"]}/{size}'] += 1
        totals.update(dict(minimum=lo, maximum=hi, uniform=avg, first=first, last=last, opening=size))
    assert len(cells) >= 6
    return dict(games=len(roster), by_depth_visibility_size=cells, per_policy=totals)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("tokenizer_cache", type=Path)
    parser.add_argument("decision_verification", type=Path)
    opts = parser.parse_args()
    data = dict(house=house_catalog(opts.study.resolve(), opts.tokenizer_cache),
                execution=closed_loop(opts.decision_verification))
    print(json.dumps(data, indent=2, sort_keys=True))
