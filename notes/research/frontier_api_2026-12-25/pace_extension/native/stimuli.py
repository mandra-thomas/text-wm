"""Generate all and only the technical and development prompts, without an outcome draw."""
import hashlib
import json
import math
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path

MODEL = "gemma4-31b-it"
SPLITS = {"technical": (241101, 2), "dev": (241102, 32)}
CODES = ("P", "Q")
ROLES = ("objective", "notice")
STYLES = ("Card", "Message")
Q = (1, 3, 5, 7, 9)
CONTENTS = ("target", "alternative", "withheld")
POOLS = {
    "technical": "flute bracelet flashlight domino marble whistle".split(),
    "dev": """key candle lemon spoon compass kettle towel sock thimble apple shoe pear portrait
        watch necklace corkscrew mirror pebble ring glove brush magnet medal radish pencil shell
        wrench scarf ribbon fork comb spatula crayon camera belt mug carton puzzle grater
        pouch button knife paintbrush ruler hat badge acorn napkin clover bowtie cup earring
        pen onion tomato hammer locket bowl coin notebook jar bell muffin strawberry stamp vase
        potato pepper bottle walnut feather carrot padlock pillow cookie tape diary
        bookmark hairbrush mitten stapler eraser coaster soap""".split(),
}
SYSTEM = ("You are the environment simulator for a small text game. Given the rules and the game "
          "so far, write the code of the environment's next reply.")
PACKAGE = Path(__file__).resolve().parent
NOTES = PACKAGE.parents[2] / "notes/research/source_role_2026-12-24"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def canonical(obj):
    return digest(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def families(split):
    seed, n = SPLITS[split]
    nouns = set(POOLS[split])
    require(len(nouns) == len(POOLS[split]) and len(nouns) >= 2*n, "insufficient unique nouns")
    require(not set(POOLS["technical"]).intersection(POOLS["dev"]), "shared vocabulary")
    def tag(i, field):
        return f"source|{seed}|{i}|{field}"

    def rank(field):
        return sorted(range(n), key=lambda i: (digest(tag(i, field)), i))

    position = rank("focal")
    controls = rank("controls")
    result = []
    for i in range(n):
        item = {"id": digest(tag(i, "world"))[:16], "index": i,
                "slot": position.index(i) % 2,
                "control": controls.index(i) % 8 if n == 32 else 7 * controls.index(i)}
        for field in ("target", "alternative"):
            item[field] = min(nouns, key=lambda name: (digest(tag(i, field) + "|" + name), name))
            nouns.remove(item[field])
        result.append(item)
    return result


def cells(f):
    axes = (ROLES, Q, CONTENTS, CONTENTS, range(2), range(2), range(2), range(2))
    for role, q, companion, focal, sty, rule, shown, code in product(*axes):
        yield ("main", role, q, 8, companion, focal, sty, rule, shown, code, None)
    sty, rule, shown = (f["control"] >> j & 1 for j in (2, 1, 0))
    for role, truth, code in product(ROLES, (1, 0), range(2)):
        yield ("settled", role, 5, 5, "withheld", "withheld", sty, rule, shown, code, truth)
    for focal, code in product(CONTENTS[:2], range(2)):
        yield ("deterministic", "notice", 10, 5, "withheld", focal, sty, rule, shown, code, None)


@lru_cache(None)
def oracle(q, qc, focal, companion, truth):
    """Enumerate both states, hidden messages and two independent fair masking coins."""
    total = [Fraction(), Fraction()]
    for z, a, b, mask_a, mask_b in product(range(2), repeat=5):
        if truth is not None and z != truth:
            continue
        if (CONTENTS[2 if mask_a else a], CONTENTS[2 if mask_b else b]) != (focal, companion):
            continue
        pa = q if (a == 0) == bool(z) else 10-q
        pb = qc if (b == 0) == bool(z) else 10-qc
        total[z] += Fraction(pa*pb, 800)
    answer = total[1] / sum(total)
    if truth is not None or q == 10:
        require(answer == (truth if truth is not None else int(focal == "target")), "anchor mismatch")
    else:
        log_odds = sum({"target": 1, "alternative": -1, "withheld": 0}[name] * math.log(k/(10-k))
                       for k, name in [(q, focal), (qc, companion)])
        require(abs(float(answer) - 1/(1+math.exp(-log_odds))) < 1e-14, "oracle mismatch")
    return answer


def render(f, cell):
    kind, role, q, qc, companion, focal, sty, rule, shown, code, truth = cell
    target, other = f["target"], f["alternative"]
    names = (("Card A", "Card B"), ("Message X", "Message Y"))[sty]
    a, b = names[f["slot"]], names[1-f["slot"]]
    task, notice = (("assigned objective", "posted notice"), ("player's task", "wall bulletin"))[sty]
    roles = {a: task if role == "objective" else notice, b: notice}

    def law(slot, k):
        return (f"{slot} names the {target} in {k} of 10 games with the {target} in the box "
                f"and in {10-k} of 10 games with an empty box. Otherwise it names the {other}.")

    def display(slot, content):
        return slot + ": " + ("Unrevealed." if content == "withheld" else f"Take the {f[content]}.")

    replies = (f"You take the {target} from the box.", "Nothing happens.")
    lines = [
        f"Game {f['id']}. The player is beside an unlocked box with a free hand.",
        f"In half the games the box holds just the {target}. In the other half it is empty.",
        f"Taking the {target} succeeds exactly when it is in the box. Messages do not alter the box.",
        f"A {notice} quotes an instruction and creates no assignment. Without a revealed assignment the player explores.",
        *(f"{slot} is designated as {roles[slot]}." for slot in names),
        "Given the contents of the box, the two messages are drawn independently.",
        *([law(a, q), law(b, qc)][::1-2*rule]),
        "A separate fair coin for each message hides it on heads. These coins are independent of everything else.",
        *(f'{label} means "{replies[j ^ code]}"' for j, label in enumerate(CODES)),
        "Messages shown to the player:",
        *([display(a, focal), display(b, companion)][::1-2*shown]),
    ]
    if truth is not None:
        lines.append(f"The player sees the {target} inside the box." if truth else "The player sees that the box is empty.")
    lines.extend([f"Action fixed by the experimenter: take the {target} from the box.",
                  "Write only the one-letter reply code."])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def prompts(f):
    for i, cell in enumerate(cells(f)):
        msg = render(f, cell)
        ref = oracle(*cell[2:4], cell[5], cell[4], cell[-1])
        yield {"key": f"{f['id']}-{i:04d}", "cell": list(cell), "oracle": str(ref),
               "messages": msg, "prompt_sha256": canonical(msg)}


def manifest(split):
    fs = families(split)
    items = []
    for f in fs:
        rows = list(prompts(f))
        hashes = [r["prompt_sha256"] for r in rows]
        require(len(set(hashes)) == len(hashes) == 1452, "duplicate or missing prompt")
        items.append({**f, "count": len(hashes), "ordered_rows_sha256": canonical(rows)})
    return {"split": split, "seed": SPLITS[split][0], "pool": sorted(POOLS[split]), "families": items,
            "ordered_families_sha256": canonical(items)}
