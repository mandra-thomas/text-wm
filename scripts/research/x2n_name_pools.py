"""X2N name pools (notes/research/x2n_name_design.md, section 4): the candidate replacement names of naming conditions
(b) other household nouns, (c) made-up words and (d) coloured-shape names, with every candidate's and every original
object name's token count under each X2 model's tokenizer (" name", as the name follows "the " in every task line and
in most history text). Seeded and reproducible; writes notes/research/x2n_name_pools.json.

    python scripts/research/x2n_name_pools.py --out notes/research/x2n_name_pools.json [--words /usr/share/dict/words]
        [--no-tokenizers]   (counts need the tokenizers: run on ICE with HF_HUB_OFFLINE=1)
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.x2.world import CONTAINERS, OBJECTS, ROOMS, SUPPORTERS  # noqa: E402

SEED = "20261208|x2n|pools"
# (b) small portable household objects, one word, singular, not in any X2 name list, not a colour or a verb TextWorld
# uses, not a word that names a container or surface
HOUSEHOLD = ("button", "cork", "crayon", "eraser", "funnel", "jar", "kettle", "ladle", "marker", "mitten", "napkin",
             "needle", "pillow", "ruler", "saucer", "sponge", "stapler", "teapot", "thimble", "tissue", "vase",
             "wallet", "whisk", "yarn", "doll", "flute", "belt", "glasses", "spatula", "pepper", "radio",
             "thermos", "trowel", "whistle", "rattle", "magnet", "ribbon", "slipper",
             # added so that enough nouns are two tokens under every X2 tokenizer (none contains an X2 name)
             "doorknob", "padlock", "corkscrew", "tweezers", "pincushion", "nutcracker", "flashlight",
             "toothpick", "dustpan", "nailfile", "clothespin", "teabag", "cufflink", "shoehorn", "thumbtack",
             "paperclip", "notepad", "earmuff", "handkerchief", "yoyo", "pinwheel", "trinket", "locket", "domino",
             "marble", "kazoo", "harmonica", "compass", "whetstone", "snowglobe", "potholder", "coaster",
             # review X2N, B4: more nouns, so that more qualify under the shared two-token rule
             "colander", "skewer", "peeler", "zester", "sifter", "trivet", "pestle", "stirrer", "baster",
             "inkwell", "stencil", "protractor", "stopper", "plunger", "scrubber", "duster", "seashell", "figurine",
             "brooch", "anklet", "earring", "bandage", "inhaler", "thermometer", "magnifier", "lantern", "matchstick",
             "lighter", "hanger", "doorstop", "shoelace", "headband", "hairpin", "pushpin", "dishcloth", "washcloth",
             "nightlight")
# (d) colours (no colour that is also a household noun, e.g. "orange") and geometric shapes
COLOURS = ("red", "blue", "green", "yellow", "purple", "pink", "grey", "brown", "white", "black")
SHAPES = ("ball", "cube", "cone", "cylinder", "disc", "prism", "pyramid", "star", "wedge", "torus", "crescent")
# review X2N, S8: "sphere" dropped; star, wedge, torus and crescent added so that an 8-object world can be named
CONS = "bdfgklmnprstvz"
VOWS = "aeiou"
TOKENIZERS = {"qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
              "llama3.1-8b": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
              "mistral-7b-v0.3": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71"),
              "olmo2-7b-instruct": ("allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84")}
TEXTWORLD_WORDS = {"take", "put", "go", "open", "close", "examine", "look", "drop", "inventory", "east", "west", "north",
                   "south", "from", "in", "on", "the", "a", "an", "you", "see", "is", "are", "room"}


TEMPLATE_WORDS = {"leave", "where", "never", "move", "all", "and", "task", "your", "explore", "house"}  # X2N task lines
# review X2N, S7: made-up words are screened against word frequencies in 27 Latin-script languages (wordfreq, which
# includes brand and product names) and against English near-homophones; the reviewer's named examples are excluded
# explicitly as well
LATIN_LANGS = ("ca", "cs", "da", "de", "en", "es", "fi", "fil", "fr", "hu", "id", "is", "it", "lt", "lv", "ms", "nb", "nl",
               "pl", "pt", "ro", "sh", "sk", "sl", "sv", "tr", "vi")
ZIPF_MAX = 1.0          # any language at or above this: a word somewhere (zipf 1 = about once per 100 million words)
HOMOPHONE_ZIPF = 3.0    # English words this common are checked for a same-sounding made-up word
REVIEW_EXCLUDED = {"kurvi", "faku", "vumen", "gelo", "pera", "fogal"}  # fogal: confirming check
EXCLUDED_SHAPES = {"yellow star", "red star", "black star"}  # confirming check: symbols with other meanings


def sound_key(w: str) -> str:
    """A coarse sound skeleton: ph->f, v->w, k/q->c, z->s, x->cs, every vowel (and y) one class."""
    w = w.lower().replace("ph", "f").replace("ck", "c")
    w = w.translate(str.maketrans({"v": "w", "k": "c", "q": "c", "z": "s"})).replace("x", "cs")
    return "".join("V" if ch in "aeiouy" else ch for ch in w)


def screen(cands: list[str]) -> tuple[list[str], dict]:
    from wordfreq import top_n_list, zipf_frequency

    eng = [w for w in top_n_list("en", 60000) if w.isalpha() and zipf_frequency(w, "en") >= HOMOPHONE_ZIPF]
    keys = {}
    for w in eng:
        keys.setdefault((len(w), sound_key(w)), w)
    keep, dropped = [], {}
    for w in cands:
        if w in REVIEW_EXCLUDED:
            dropped[w] = "named by the review"; continue
        hit = max((zipf_frequency(w, l), l) for l in LATIN_LANGS)
        if hit[0] >= ZIPF_MAX:
            dropped[w] = f"word in {hit[1]} (zipf {hit[0]:.1f})"; continue
        sk = (len(w), sound_key(w))
        if sk in keys:
            dropped[w] = f"sounds like {keys[sk]!r}"; continue
        keep.append(w)
    return keep, dropped


def made_up(words: set[str], n: int = 400) -> list[str]:
    """Pronounceable letter strings (CVCV, CVCVC, CVCCV), lowercase, 4 to 5 letters, not an English word (system word
    list), not containing as a substring any X2 name, HOUSEHOLD noun, TextWorld command word or X2N task-line word of
    three or more letters (so no candidate contains "put", "take", "open", ...)."""
    rng = random.Random(SEED + "|madeup")
    banned = (set(OBJECTS) | set(CONTAINERS) | set(SUPPORTERS) | set(ROOMS) | set(HOUSEHOLD) | TEXTWORLD_WORDS
              | TEMPLATE_WORDS)
    out: list[str] = []
    while len(out) < n:
        pat = rng.choice(("CVCV", "CVCVC", "CVCCV"))
        w = "".join(rng.choice(CONS if ch == "C" else VOWS) for ch in pat)
        if w in words or w in TEXTWORLD_WORDS or w in out or any(b in w for b in banned if len(b) >= 3):
            continue
        out.append(w)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--words", default="/usr/share/dict/words")
    ap.add_argument("--no-tokenizers", action="store_true")
    ap.add_argument("--pools-from", help="reuse the pools (and word-list record) of an earlier output; add counts")
    ap.add_argument("--regen-shapes", action="store_true", help="with --pools-from: rebuild only the shape pool")
    ap.add_argument("--apply-exclusions", action="store_true",
                    help="with --pools-from: drop the excluded made-up words and shapes, keep everything else")
    a = ap.parse_args()
    if a.pools_from and a.apply_exclusions:
        prev = json.loads(Path(a.pools_from).read_text())
        pools, wl, wl_sha = dict(prev["pools"]), prev["word_list"], prev["word_list_sha256"]
        pools["c_madeup"] = [w for w in pools["c_madeup"] if w not in REVIEW_EXCLUDED]
        pools["d_shape"] = [n for n in pools["d_shape"] if n not in EXCLUDED_SHAPES]
        screen_rec = prev.get("madeup_screen")
        out = {**prev, "pools": pools, "exclusions_after_screen": {"madeup": sorted(REVIEW_EXCLUDED & set(prev["pools"]["c_madeup"])),
                                                                     "shapes": sorted(EXCLUDED_SHAPES)}}
        Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        print({k: len(v) for k, v in pools.items()})
        return 0
    if a.pools_from and a.regen_shapes:
        prev = json.loads(Path(a.pools_from).read_text())
        pools, wl, wl_sha = dict(prev["pools"]), prev["word_list"], prev["word_list_sha256"]
        pools["d_shape"] = [f"{c} {s}" for c in COLOURS for s in SHAPES if f"{c} {s}" not in EXCLUDED_SHAPES]
        screen_rec = prev.get("madeup_screen")
    elif a.pools_from:
        prev = json.loads(Path(a.pools_from).read_text())
        pools, wl, wl_sha = prev["pools"], prev["word_list"], prev["word_list_sha256"]
        screen_rec = prev.get("madeup_screen")
    else:
        words = {w.strip().lower() for w in open(a.words)} if Path(a.words).exists() else set()
        if not words:
            raise SystemExit("no word list: the made-up pool must be filtered against one")
        assert not set(HOUSEHOLD) & (set(OBJECTS) | set(CONTAINERS) | set(SUPPORTERS) | set(ROOMS))
        names_x2 = set(OBJECTS) | set(CONTAINERS) | set(SUPPORTERS) | set(ROOMS)
        bad = [h for h in HOUSEHOLD if any(n in h for n in names_x2) or any(sh in h for sh in SHAPES)]
        if bad or len(set(HOUSEHOLD)) != len(HOUSEHOLD):
            raise SystemExit(f"household nouns containing an X2 name or a shape word, or duplicated: {bad}")
        mu, dropped = screen(made_up(words, n=900))
        pools = {"b_household": list(HOUSEHOLD), "c_madeup": mu[:400],
                 "d_shape": [f"{c} {s}" for c in COLOURS for s in SHAPES if f"{c} {s}" not in EXCLUDED_SHAPES]}
        screen_rec = {"n_generated": 900, "n_dropped": len(dropped), "dropped": dropped, "kept_first": 400,
                      "zipf_max": ZIPF_MAX, "languages": list(LATIN_LANGS), "homophone_zipf": HOMOPHONE_ZIPF}
        wl, wl_sha = a.words, hashlib.sha256(Path(a.words).read_bytes()).hexdigest()
    names = sorted(set(OBJECTS) | {n for p in pools.values() for n in p})
    counts, tokens = {}, {}
    if not a.no_tokenizers:
        from transformers import AutoTokenizer

        for key, (repo, rev) in TOKENIZERS.items():
            tok = AutoTokenizer.from_pretrained(repo, revision=rev)
            counts[key] = {n: len(tok(" " + n, add_special_tokens=False)["input_ids"]) for n in names}
            # review X2N, M4: the tokens themselves (word-start markers stripped), to keep key names free of shared
            # subword pieces within a world
            tokens[key] = {n: [t.replace("Ġ", "").replace("▁", "") for t in
                               tok.convert_ids_to_tokens(tok(" " + n, add_special_tokens=False)["input_ids"])]
                           for n in names}
    rec = {"seed": SEED, "word_list": wl, "word_list_sha256": wl_sha,
           "originals": list(OBJECTS), "pools": pools, "token_counts": counts, "tokens": tokens,
           "madeup_screen": screen_rec,
           "tokenizers": {k: list(v) for k, v in TOKENIZERS.items()}}
    Path(a.out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print({k: len(v) for k, v in pools.items()}, "tokenizers:", list(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
