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
             "marble", "kazoo", "harmonica", "compass", "whetstone", "snowglobe", "potholder", "coaster")
# (d) colours (no colour that is also a household noun, e.g. "orange") and geometric shapes
COLOURS = ("red", "blue", "green", "yellow", "purple", "pink", "grey", "brown", "white", "black")
SHAPES = ("ball", "cube", "cone", "cylinder", "disc", "prism", "pyramid", "sphere")
CONS = "bdfgklmnprstvz"
VOWS = "aeiou"
TOKENIZERS = {"qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
              "llama3.1-8b": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
              "mistral-7b-v0.3": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71"),
              "olmo2-7b-instruct": ("allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84")}
TEXTWORLD_WORDS = {"take", "put", "go", "open", "close", "examine", "look", "drop", "inventory", "east", "west", "north",
                   "south", "from", "in", "on", "the", "a", "an", "you", "see", "is", "are", "room"}


TEMPLATE_WORDS = {"leave", "where", "never", "move", "all", "and", "task", "your", "explore", "house"}  # X2N task lines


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
    a = ap.parse_args()
    if a.pools_from:
        prev = json.loads(Path(a.pools_from).read_text())
        pools, wl, wl_sha = prev["pools"], prev["word_list"], prev["word_list_sha256"]
    else:
        words = {w.strip().lower() for w in open(a.words)} if Path(a.words).exists() else set()
        if not words:
            raise SystemExit("no word list: the made-up pool must be filtered against one")
        assert not set(HOUSEHOLD) & (set(OBJECTS) | set(CONTAINERS) | set(SUPPORTERS) | set(ROOMS))
        pools = {"b_household": list(HOUSEHOLD), "c_madeup": made_up(words),
                 "d_shape": [f"{c} {s}" for c in COLOURS for s in SHAPES]}
        wl, wl_sha = a.words, hashlib.sha256(Path(a.words).read_bytes()).hexdigest()
    names = sorted(set(OBJECTS) | {n for p in pools.values() for n in p})
    counts = {}
    if not a.no_tokenizers:
        from transformers import AutoTokenizer

        for key, (repo, rev) in TOKENIZERS.items():
            tok = AutoTokenizer.from_pretrained(repo, revision=rev)
            counts[key] = {n: len(tok(" " + n, add_special_tokens=False)["input_ids"]) for n in names}
    rec = {"seed": SEED, "word_list": wl, "word_list_sha256": wl_sha,
           "originals": list(OBJECTS), "pools": pools, "token_counts": counts,
           "tokenizers": {k: list(v) for k, v in TOKENIZERS.items()}}
    Path(a.out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print({k: len(v) for k, v in pools.items()}, "tokenizers:", list(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
