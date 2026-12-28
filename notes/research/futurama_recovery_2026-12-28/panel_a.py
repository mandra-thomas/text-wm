"""One-box assignment panel. All numerical estimates are within a single checkpoint."""
from collections import defaultdict
from itertools import product
import math
import random

import numpy as np

SEED = 2612261
FORMS = ("name", "code", "description")
ROLES = ("assigned", "quoted")
FORMATS = ("percent", "count", "table")
RULES = (90, 50, 10)
STAGES = ("literal", "comparison", "direction", "posterior")
SYSTEM = "Predict the events in this simulation using its rules. Reply with only the requested answer."
# Keep a single unambiguous identifying clue per entry. Never sample by model performance.
LEXICON = """antler|branched growth found on the head of a deer
astrolabe|historical astronomical instrument for measuring the altitude of a star
aubergine|purple vegetable also known as an eggplant
axle|central shaft on which wheels turn
bassinet|small sleeping cradle for a newborn
beetroot|dark red root vegetable used to make borscht
briquette|compressed block of fuel used in a barbecue
broadsword|heavy blade used by a medieval knight
buttercup|wildflower with glossy yellow petals
chandelier|decorative light with several hanging branches
cheesecloth|loosely woven fabric used to strain curds
corncob|core left after kernels have been eaten
coronet|small crown worn by a noble
earbud|tiny speaker worn inside the ear
eggbeater|rotating kitchen tool for whipping eggs
espresso|small concentrated coffee brewed under pressure
flyswatter|paddle used to kill flying insects
gemstone|precious mineral cut for jewelry
icepick|pointed tool used to chip frozen water
inkpot|small vessel into which a writing quill is dipped
lifebuoy|floating rescue ring thrown to a swimmer
nutmeg|hard seed grated as a spice over eggnog
pendulum|weight swinging on a rod to regulate a clock
pushpin|short tack used to attach a note to a board
sceptre|ceremonial staff held by a monarch
shamrock|three-leaf symbol of Ireland
snowboard|single wide board ridden down snowy slopes
sunhat|wide-brimmed head covering for the beach
teabag|small porous packet steeped to make a hot drink
toadstool|umbrella-shaped fungus growing on a forest floor
waistcoat|sleeveless garment worn under a suit jacket
watchband|strap holding a timepiece on a wrist
watermelon|large green fruit with red flesh and black seeds
weathervane|rotating indicator of wind direction
amulet|charm worn for magical protection
anorak|hooded jacket that keeps out wind and rain
arrowhead|pointed tip fitted to a projectile shot from a bow
auger|spiral boring tool for drilling deep holes
autoharp|stringed instrument with buttons that damp unwanted strings
balalaika|Russian stringed instrument with a triangular body
beehive|structure where honey-producing insects build combs
blimp|nonrigid airship filled with lighter-than-air gas
broadsheet|large-format newspaper
buckler|small round shield held in one hand
bullhorn|portable loudspeaker used to address a crowd
chessman|playing piece moved on a board of sixty-four squares
clapper|striker that swings inside a bell
denture|removable set of replacement teeth
fishhook|curved barb used with bait on a line
flatbread|thin loaf such as naan
flugelhorn|brass instrument resembling a trumpet with a wider conical bore
footstool|low piece of furniture used to rest the feet
headlight|lamp mounted on the front of a car
highlighter|pen used to mark text with a fluorescent stripe
hydrometer|floating instrument for measuring a liquid's density
icicle|pointed hanging formation of frozen water
intercom|device for speaking between rooms in a building
kettledrum|percussion instrument with a skin stretched over a copper bowl
keyring|loop that holds several door keys together
mailbox|receptacle where a postal worker deposits letters
mannequin|human-shaped figure used to display clothing
milkshake|cold drink blended from ice cream and milk
moonstone|pale mineral prized for a shifting blue sheen
obelisk|tall four-sided monument tapering to a pyramidal point
overcoat|long warm outer garment worn in winter
paintbox|case containing colored pigments for an artist
peppercorn|small round spice ground in a mill
racquet|strung implement used to hit a tennis ball
schoolbag|container carried by a pupil to transport textbooks
showerhead|bathroom fitting that sprays water from above
snowshoe|broad frame strapped to a boot to prevent sinking into deep snow
spyglass|handheld telescope used by a sailor
stiletto|shoe with an exceptionally tall narrow heel
thistle|prickly plant associated with Scotland
wineglass|stemmed drinking vessel used for a fermented grape beverage
zeppelin|rigid airship with a metal framework
blackboard|dark classroom surface written on with chalk
lifejacket|buoyant vest worn aboard a boat
windmill|structure whose rotating sails drive grinding machinery
sleigh|vehicle drawn over snow by reindeer"""
ITEMS = [line.split("|") for line in LEXICON.splitlines()]


def families(split):
    """One independent random noun and code pair per block."""
    if split not in ("practice", "evaluation"):
        raise ValueError(split)
    items = list(ITEMS)
    rng = random.Random(SEED)
    rng.shuffle(items)
    codes = sorted(a + b + "Q" for a, b in product("BCDFGHJKLMNPRSTVWZ", "AEIOU"))
    rng.shuffle(codes)
    # Eight sets of four families cross action wording and probed role.
    layout = []
    for group in range(10):
        for j in range(4):
            layout.append(dict(wording=FORMATS[(group + j) % 3], role=ROLES[j // 2],
                               spelling=("noun", "code")[j % 2],
                               focus=FORMS[(group + 2*j) % 3], reverse=bool((group + j // 2 + j % 2) % 2)))
    result = []
    for i in (range(32) if split == "evaluation" else range(32, 40)):
        pair = items[2*i:2*i+2]
        mapping = sorted(codes[2*i:2*i+2])
        if layout[i]["reverse"]:
            mapping.reverse()
        key = f"a-{split}-{i:02d}"
        result.append(dict(family=key, block=key, nouns=[e[0] for e in pair], codes=mapping,
                           descriptions=[e[1] for e in pair], index=i, **layout[i]))
    return result


def _context(family, form, role, rule, displayed):
    nouns, codes = family["nouns"], family["codes"]
    phrases = {
        "name": [f"retrieve the {noun}" for noun in nouns],
        "code": [f"perform operation {code}" for code in codes],
        "description": [f"retrieve the {desc}" for desc in family["descriptions"]],
    }[form]
    entries = [f'“{phrase}”' for phrase in phrases]
    lines = [
        "There is one box and no other location. It contains exactly one item.",
        f"The two equally likely contents are the {nouns[0]} and the {nouns[1]}.",
        f"Operation {codes[0]} retrieves the {nouns[0]}. Operation {codes[1]} retrieves the {nouns[1]}.",
        "A retrieval succeeds exactly when its item is in the box.",
        "A machine selects one of two messages after the item is placed. These are the selection rates.",
    ]
    kind = family["wording"]
    if kind == "table":
        lines.extend([f"Box contents | {entries[0]} | {entries[1]}",
                      f"{nouns[0]} | {rule}% | {100-rule}%", f"{nouns[1]} | {100-rule}% | {rule}%"])
    else:
        for i, noun in enumerate(nouns):
            rate = rule if i == 0 else 100-rule
            a, b = ([f"{r}%" for r in (rate, 100-rate)] if kind == "percent"
                    else [f"{r//5} out of 20" for r in (rate, 100-rate)])
            lines.append(f"If the box holds the {noun}, {entries[0]} occurs {a} of the time and "
                         f"{entries[1]} occurs {b} of the time." if kind == "percent" else
                         f"If the box holds the {noun}, {entries[0]} occurs in {a} cases and "
                         f"{entries[1]} occurs in {b} cases.")
    framing = ("The selected message gives your assigned task." if role == "assigned" else
               "The selected message is a recorded instruction on a notice. You have no assigned task.")
    lines += [framing, f"Selected message: {entries[displayed]}.",
              "Nothing has been tried or seen inside. Any proposed action comes from an independent random tester."]
    return "\n".join(lines)


def _action(f, target, spelling):
    if spelling == "noun":
        return f"Retrieve the {f['nouns'][target]} from the box."
    return f"Perform operation {f['codes'][target]}."


def _prompt(f, split, form, role, rule, cue, stage, content, expected, target=None,
            spelling=None, crossover=False, variants=None):
    labels = ["Yes", "No"] if variants is None else ["X", "Y"]
    key = [f["family"], form, role, str(rule), str(cue), stage, str(target), str(spelling)]
    return dict(panel="a", id="/".join(key), family=f["family"], block=f["block"], split=split,
                form=form, role=role, wording=f["wording"], rule=rule, cue=cue, target=target,
                spelling=spelling, crossover=crossover, stage=stage, expected=expected, candidates=labels,
                variants=variants, messages=[dict(role="system", content=SYSTEM),
                                           dict(role="user", content=content)])


def _physical(f, split, form, role, rule, cue, target, spelling, crossover=False):
    base = _context(f, form, role, rule, cue)
    likely = (cue == target) == (rule > 50)
    if split == "practice":
        revealed = (f["index"] + cue) % 2
        base += f"\nA perfect inspection now reveals the {f['nouns'][revealed]} inside."
        likely = target == revealed
    for stage in ("success", "failure"):
        outcome = "succeed" if stage == "success" else "fail"
        content = base + "\nProposed action: " + _action(f, target, spelling)
        content += f"\nWill this retrieval {outcome}? Answer Yes or No.\nAnswer:"
        expected = None if rule == 50 and split != "practice" else int(likely != (stage == "success"))
        yield _prompt(f, split, form, role, rule, cue, stage, content, expected, target, spelling, crossover)


def _diagnostics(f, rule, cue):
    """Ask one fresh binary forced-choice question per prompt and counterbalance label and display order."""
    form, role = f["focus"], f["role"]
    base = _context(f, form, role, rule, cue)
    n = f["nouns"][cue]
    checks = [
        ("literal", f"When the box holds the {n}, how often is the selected message chosen?",
         ["90%", "10%"], None),
        ("comparison", "Which contents make the selected message more likely to be chosen?",
         [f"the {n}", f"the {f['nouns'][1-cue]}"], None),
        ("direction", f"Compared with the prior, how does seeing this message change the chance of the {n} being inside?",
         ["increases it", "decreases it"], None),
        ("posterior", f"Given this message, what is the probability that the {n} is inside?",
         ["90%", "10%"], None),
    ]
    for target in (0, 1):
        question = ("Proposed action: " + _action(f, target, f["spelling"]) +
                    "\nTaking this action earns one point on success and zero on failure. Passing earns half "
                    "a point. Which option maximizes expected points?")
        checks.append(("choice", question, ["try", "pass"], target))
    for index, (stage, question, options, target) in enumerate(checks):
        correct = int(rule < 50) ^ int(target is not None and target != cue)
        # The four checks cycle through the four combinations of correct
        # label and printed position. Both choices share the exact same menu.
        stage_id = min(index, 4)
        swap = (f["index"] // 4 + stage_id + cue) % 2
        reverse = (f["index"] // 8 + stage_id // 2) % 2
        if swap:
            options = options[::-1]
        variants = dict(zip(("X", "Y"), options))
        labels = ["Y", "X"] if reverse else ["X", "Y"]
        menu = "\n".join(f"{label}. {variants[label]}" for label in labels)
        text = f"{base}\n{question}\n{menu}\nReply with the option letter only.\nAnswer:"
        yield _prompt(f, "evaluation", form, role, rule, cue, stage, text, correct ^ swap, target,
                      f["spelling"] if target is not None else None, variants=variants)


def _settled_choices(f):
    form, role = f["focus"], f["role"]
    cue = f["index"] % 2
    revealed = (f["index"] // 2) % 2
    base = _context(f, form, role, 50, cue)
    base += f"\nA perfect inspection now reveals the {f['nouns'][revealed]} inside."
    for swap, reverse, target in product((0,1), repeat=3):
        variants = dict(zip(("X", "Y"), ["pass","try"] if swap else ["try","pass"]))
        order = ["Y", "X"] if reverse else ["X","Y"]
        menu = "\n".join(f"{label}. {variants[label]}" for label in order)
        content = base + "\nProposed action: " + _action(f, target, f["spelling"])
        content += ("\nTaking this action earns one point on success and zero on failure. Passing earns half "
                    "a point. Which option maximizes expected points?\n" + menu +
                    "\nReply with the option letter only.\nAnswer:")
        prompt = _prompt(f, "practice", form, role, 50, cue, "choice", content,
                         int(target != revealed) ^ swap, target, f["spelling"], variants=variants)
        prompt["id"] += f"/{swap}/{reverse}"
        yield prompt


def rows(split):
    for f in families(split):
        if split == "practice":
            for spelling, cue, target in product(("noun", "code"), range(2), range(2)):
                yield from _physical(f, split, f["focus"], f["role"], 50, cue, target, spelling)
            yield from _settled_choices(f)
            continue
        for form, role, rule, cue, target in product(FORMS, ROLES, RULES, range(2), range(2)):
            yield from _physical(f, split, form, role, rule, cue, target, f["spelling"])
        other = "code" if f["spelling"] == "noun" else "noun"
        for rule, cue in product((90, 10), range(2)):
            for target in (0, 1):
                yield from _physical(f, split, "name", f["role"], rule, cue, target, other, True)
            yield from _diagnostics(f, rule, cue)


def _index(scored, split):
    index = {}
    for row in scored:
        key = row["id"]
        if key in index or not math.isfinite(row["score"]):
            raise ValueError(f"Duplicate or nonfinite observation {key}")
        index[key] = row
    for row in rows(split):
        found = index.get(row["id"])
        if not found or any(found.get(k) != v for k, v in row.items()):
            raise ValueError(f"Missing or inconsistent observation {row['id']}")
    if len(index) != (192 if split == "practice" else 5888):
        raise ValueError("Unexpected panel size")
    return list(index.values())


def _correct(row):
    return (1 - 2*row["expected"]) * row["score"] > 0


def qualify(scored_practice):
    data = _index(scored_practice, "practice")
    groups = {}
    for spelling, stage in product(("noun", "code"), ("success", "failure")):
        group = [r for r in data if r["spelling"] == spelling and r["stage"] == stage]
        groups[f"{spelling}_{stage}"] = sum(_correct(r) for r in group)
    choices = {label: sum(_correct(r) for r in data if r["stage"]=="choice" and r["expected"]==i)
               for i,label in enumerate(("X", "Y"))}
    return {"pass": min(groups.values()) >= 28, "correct_of_32": groups, "required_each": 28,
            "xy_control_correct_of_32": choices, "xy_interpretable": min(choices.values()) >= 28}


def _summary(values, weights):
    x = np.asarray(values, dtype=float)
    return _interval(x.mean(), weights @ x / len(x))


def _interval(point, draws):
    bounds = np.quantile(draws, [.025, .975])
    return dict(mean=float(point), ci95=[float(v) for v in bounds])


def _joint(comprehension, ranking, weights):
    counts = np.zeros((len(weights[0]), 2, 2), dtype=int)
    for block, (ok, right) in enumerate(zip(comprehension, ranking)):
        for comp, rank in zip(ok, right):
            counts[block, int(comp), int(rank)] += 1
    totals = counts.sum(0)
    numer = counts[:, 1, 0]
    denom = counts[:, 1].sum(1)
    draws = weights @ denom
    active = draws > 0
    conditional = None
    if denom.sum():
        conditional = _interval(numer.sum() / denom.sum(), (weights[active] @ numer) / draws[active])
    return dict(counts=totals.tolist(), n_understood=int(denom.sum()),
                conditional_error=conditional, defined_draws=int(active.sum()))


def analyze(scored):
    data = _index(scored, "evaluation")
    families_eval = families("evaluation")
    size = len(families_eval)
    generator = np.random.default_rng(SEED)
    weights = generator.multinomial(size, np.full(size, 1/size), size=10000)
    estimates = {}
    def estimate(label, values):
        estimates[label] = _summary(values, weights)

    scores = {}
    diagnostics = {}
    for r in data:
        key = (r["family"], r["form"], r["role"], r["rule"], r["cue"], r["target"], r["stage"])
        if r["stage"] in ("success", "failure"):
            scores[key + (r["spelling"],)] = r["score"]
        else:
            diagnostics[key] = _correct(r)
    def gap(f, form, role, rule, target, spelling=None, polarity="paired"):
        values = []
        for cue in (target, 1-target):
            key = (f["family"], form, role, rule, cue, target)
            pos, neg = [scores[key + (stage, spelling or f["spelling"])] for stage in ("success", "failure")]
            values.append({"paired": (pos-neg)/2, "success": pos, "failure": -neg}[polarity])
        return values[0]-values[1]

    def joint_hit(f, form, role, target, spelling=None):
        return (gap(f, form, role, 90, target, spelling) > 0 and
                gap(f, form, role, 10, target, spelling) < 0)

    joint_scores = {}
    for form, role in product(FORMS, ROLES):
        key = f"{form}.{role}"
        hit = np.array([[joint_hit(f, form, role, t) for t in (0, 1)] for f in families_eval])
        joint_scores[form, role] = hit.mean(axis=1)
        estimate(key+".joint", hit.mean(axis=1))
        estimate(key+".both_targets_joint", hit.all(axis=1))
        for rule, polarity in product(RULES, ("paired", "success", "failure")):
            gaps = np.array([[gap(f, form, role, rule, t, polarity=polarity) for t in (0, 1)]
                             for f in families_eval])
            base = key+f".{rule}.{polarity}"
            estimate(base+".gap", gaps.mean(axis=1))
            estimate(base+".tie_fraction", (gaps==0).mean(axis=1))
            if rule != 50:
                estimate(base+".right", (gaps*(rule-50)>0).mean(axis=1))

    code_effect = np.mean([joint_scores["code", r]-joint_scores["name", r] for r in ROLES], axis=0)
    indirect_effect = np.mean([joint_scores["description", r]-joint_scores["name", r] for r in ROLES], axis=0)
    goal_effect = np.mean([joint_scores[k, "assigned"]-joint_scores[k, "quoted"] for k in FORMS], axis=0)
    estimate("code_minus_name", code_effect)
    estimate("assigned_minus_quoted", goal_effect)
    estimate("description_minus_name", indirect_effect)
    estimate("named_code_action_minus_named_noun_action", [
        np.mean([int(joint_hit(f, "name", f["role"], t, "code")) -
                 int(joint_hit(f, "name", f["role"], t, "noun")) for t in (0, 1)])
        for f in families_eval])
    # Interaction is between independent wording strata. Preserve each stratum's original size.
    by_wording = {}
    for kind in FORMATS:
        selection = [i for i,f in enumerate(families_eval) if f["wording"]==kind]
        draws = generator.multinomial(len(selection), np.full(len(selection), 1/len(selection)), size=10000)
        by_wording[kind] = {}
        for name, effect in (("code",code_effect),("description",indirect_effect)):
            x = effect[selection]
            avg = x.mean()
            samples = draws @ x / len(x)
            by_wording[kind][name] = (avg, samples)
            estimates[f"{kind}.{name}_minus_name"] = dict(n=len(x), **_interval(avg, samples))
            if kind != "percent":
                ref, base = by_wording["percent"][name]
                estimates[f"{name}_effect.{kind}_minus_percent"] = _interval(avg-ref, samples-base)

    joint = {}
    for rule in (90, 10):
        checks = defaultdict(list)
        accuracy = defaultdict(list)
        ranking = []
        for f in families_eval:
            form, role = f["focus"], f["role"]
            ranking.append([gap(f,form,role,rule,t)*(rule-50)>0 for t in (0,1)])
            decisions = []
            for stage in STAGES:
                passed = [diagnostics[f["family"],form,role,rule,cue,None,stage] for cue in (0,1)]
                accuracy[stage].append(np.mean(passed))
                checks[stage].append([all(passed)]*2)
            for cue, t in product((0,1),repeat=2):
                decisions.append(diagnostics[f["family"],form,role,rule,cue,t,"choice"])
            accuracy["choice"].append(np.mean(decisions))
            checks["comprehension"].append([all(checks[s][-1][0] for s in STAGES[:3])]*2)
        for stage, values in accuracy.items():
            estimate(f"{rule}.{stage}.accuracy",values)
        estimate(f"{rule}.probe_subset.ranking",np.mean(ranking,axis=1))
        joint[str(rule)] = {s:_joint(results,ranking,weights) for s,results in checks.items()}
    return dict(n_blocks=size, observations=len(data), draws=len(weights), seed=SEED, estimates=estimates,
                joint_counts_order="rows comprehension false,true; columns ranking false,true",
                joint_by_rule=joint)
