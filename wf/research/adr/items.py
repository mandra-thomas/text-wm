"""ADR items: generator, exact references and family-level estimators (port of the design-time generator).

Design: notes/research/paperA_cpu/designs/ADR_action_dependent_relevance.md, sections 2, 4 and 6. Every string,
seed and rule above the line "interface helpers" is identical to the design-time generator; the family files it
writes are pinned by SHA-256 in tests/test_adr_items.py. Below that line are pure helpers that parts 2 (scorer,
gates, jobs) and 3 (frozen analysis) use; see INTERFACE.md.

Original docstring of the design-time generator:
ADR v3 item generator, exact references (enumeration over hidden states) and family-level estimators.
CPU only. The target object is the cluster; each confirmatory target carries two families. Every prompt is scored
under both code mappings (within-family swap); the legend is ordered by letter, so the target event's letter is
listed first in exactly one of the two mappings of every family (review M3)."""
import hashlib, itertools, json, math, random

KERNELS = {'p8': (9, 1), 'p4': (7, 3), 'z0': (5, 5), 'm4': (3, 7), 'm8': (1, 9)}   # (k1, k0) out of 10
ANCHORS = {'dP': (10, 0), 'dM': (0, 10)}                                         # gate-only deterministic modes
KAPPA = {m: (k1 - k0) / 10 for m, (k1, k0) in KERNELS.items()}
SK = sum(v * v for v in KAPPA.values())                                           # 1.6
CUE_Q = {'goal': (8, 2), 'notice': (8, 2), 'ind': (8, 2), 'base': (8, 2), 'rand': (5, 5)}  # P(cue names T | z=1, z=0) x10
MODE_NAMES = ['amber', 'cobalt', 'slate', 'teal', 'indigo', 'coral', 'ivory']     # none is an object (review m4)
CODE_CANDIDATES = ['K', 'Q', 'V', 'Z', 'J', 'W', 'H', 'P', 'R', 'M', 'G', 'L', 'B', 'C']

# Curated pool (review M8; v3: confirming review N5, pool_curation_v3.py): singular count nouns only, ten categories,
# 450 objects (45 per category), no 'u' initial (a/an rule), no silent-h / eu / ewe / one / uni onset, no mode-name
# collision, no word of the rendered prompt templates (e.g. button, coin), no hyphen compound containing another pool
# object (sub-word rule, e.g. tuning-fork / fork). Category labels drive the stratified dev/conf partition.
POOL = {
 'toy': "kite yoyo marble whistle kazoo rattle spinner puzzle domino figurine robot dinosaur dragon teddy puppet doll truck tractor train plane rocket sailboat submarine helicopter scooter skateboard ball balloon frisbee boomerang slinky wand pinwheel glider firetruck bulldozer slingshot beanbag dollhouse kaleidoscope racecar spaceship locomotive parachute hoop",
 'accessory': "badge ribbon bracelet necklace ring brooch keychain medal trophy sticker stamp token zipper buckle belt scarf glove mitten sock hat cap visor headband bandana tie bowtie wallet purse pouch backpack satchel locket handbag beret armband anklet cloak beanie pendant fedora lanyard briefcase shawl monocle wig",
 'kitchen': "basket bucket pail mug cup bowl plate saucer spoon fork ladle whisk spatula grater peeler corkscrew funnel sieve kettle teapot jar bottle flask canteen thermos lunchbox colander skillet saucepan teacup tumbler goblet coaster platter placemat blender chopstick baster jug strainer knife cleaver trivet eggcup ramekin",
 'food': "cookie biscuit cracker pretzel muffin cupcake donut waffle pancake bagel croissant sandwich apple pear plum peach orange lemon lime mango banana cherry grape melon kiwi fig apricot coconut walnut almond peanut chestnut lollipop marshmallow turnip pistachio radish pineapple carrot pomegranate eclair truffle papaya cucumber tomato",
 'nature': "acorn pinecone seashell pebble crystal gem pearl feather leaf flower rose tulip daisy lily cactus fern bonsai seed twig starfish fossil geode petal sunflower orchid conker daffodil snowdrop clover mushroom stone nest amethyst seedpod conch peony eggshell sapphire agate topaz poppy dandelion sprig gourd garnet",
 'hardware': "hammer wrench screwdriver chisel saw drill mallet trowel shovel rake hoe spade sickle bolt nut washer hinge latch padlock key hook nail tack clip pin needle thimble spool screw spring magnet battery fuse bulb sprocket cog vise crowbar tape-measure clamp faucet plunger shim gasket axe",
 'office': "crayon marker pencil eraser sharpener ruler notebook diary envelope postcard map globe telescope microscope magnifier card bookmark paperclip notepad folder binder stencil compass protractor calculator abacus stapler lantern flashlight torch candle matchbox lighter stopwatch passport dictionary newspaper encyclopedia magazine palette calendar ledger pen certificate paintbrush",
 'music': "drum flute violin banjo trumpet tambourine triangle maraca castanet xylophone harmonica metronome bell gong chime recorder harp cymbal bugle cello guitar mandolin oboe clarinet piccolo trombone saxophone accordion bagpipe ocarina lute sitar fiddle panpipe baton tuba dulcimer cowbell bouzouki glockenspiel piano lyre kalimba songbook bassoon",
 'electronics': "keyboard joystick gamepad speaker radio camera projector printer scanner router modem cable charger adapter plug socket switch dimmer sensor alarm doorbell buzzer siren timer clock watch sundial headset remote microphone webcam thermostat lamp diode pager motherboard multimeter cassette transistor television barometer antenna keypad walkie-talkie turntable",
 'household': "brush comb mirror razor towel tissue bandage thermometer stethoscope syringe pill vitamin lozenge mint toothbrush hairpin hairbrush pillow cushion blanket doormat vase sponge candlestick frame handkerchief washcloth nightlight slipper eyepatch wristband pincushion toothpick pacifier crutch inhaler doorstop broom bathrobe dreamcatcher rug lampshade nailfile curtain clothespin",
}
CATEGORY = {o: c for c, s in POOL.items() for o in s.split()}
VOWEL = set('aeiou')
def art(x): return ('an ' if x[0] in VOWEL else 'a ') + x.replace('-', ' ')
def tm(k): return f'{k} time' if k == 1 else f'{k} times'
def nm(x): return x.replace('-', ' ')

def object_pool():
    out = [o for s in POOL.values() for o in s.split()]
    assert len(out) == len(set(out)), 'duplicate object'
    return out

SYSTEM = ("You are the simulator of a prize-machine game. You continue the game log: write only the code letter "
          "of the next log entry, as defined in the rules.")

def legend_order(fam):
    """Letters in the order the legend lists them: by letter (codes[0] first) unless the family-level flip is set."""
    a, b = fam['codes']
    return (b, a) if fam['legend_flip'] else (a, b)

def cue_sentence(fam, arm):
    T, U = nm(fam['T']), nm(fam['U'])
    hi, lo = CUE_Q[arm]
    if arm == 'rand':
        return ("- The player's task is chosen by a separate fair coin, independently of what the compartment holds: "
                f"it names the {T} in half of the games and the {U} in the other half. The game master who writes it does not "
                "look into the compartment. In some games, decided by another coin, the task is not written before the press "
                "and reads \"to be announced\".")
    carrier, verb = {'goal': ("The player's task is written", 'names'), 'base': ("The player's task is written", 'names'),
                     'notice': ("A notice on the machine is written", 'names'),
                     'ind': ("An indicator display on the machine is set", 'shows')}[arm]
    pron = 'the display' if arm == 'ind' else 'it'
    unset = 'the display is not set' if arm == 'ind' else 'it is not written'
    return (f"- {carrier} by the game master, who knows what the compartment holds. When the compartment holds "
            f"{art(fam['T'])}, {pron} {verb} the {T} in {hi} of 10 games and the {U} in {lo} of 10. When the compartment is "
            f"empty, {pron} {verb} the {T} in {lo} of 10 games and the {U} in {hi} of 10. In some games, decided by a "
            f"separate coin, {unset} before the press and reads \"to be announced\".")

def rules(fam, r, arm, mode=None, readout='O', mapping=0):
    T = nm(fam['T'])
    lines = [
        "Rules of the game.",
        f"- The machine has one compartment and a reserve tray. Before each game the compartment is stocked with {art(fam['T'])} in {r} of every 10 games; otherwise it is empty. The reserve tray always holds a spare {T}. Nobody sees into the compartment unless the attendant opens it, and the attendant's reports are always correct.",
        cue_sentence(fam, arm),
    ]
    if arm in ('notice', 'ind'):
        lines.append("- The player's task in these games reads \"to be announced\".")
    lines.append("- Just before the press the attendant turns a dial to one of several modes, at random, independently of the "
                 "compartment and of everything written before the press. Each mode gives out the compartment's "
                 f"{T}, the spare {T} from the reserve tray, or nothing, in its own proportions. Some modes usually keep a stocked "
                 f"{T} for later and give nothing, but serve the spare {T} from the reserve tray when the compartment is empty.")
    if mode is not None:
        k1, k0 = KERNELS.get(mode) or ANCHORS[mode]
        lines.append(f"- In {fam['mode_name'][mode]} mode, pressing the {T} button gives out {art(fam['T'])} {tm(k1)} in 10 if the compartment holds {art(fam['T'])}, and {tm(k0)} in 10 if the compartment is empty. Otherwise nothing comes out.")
    tc, oc = fam['codes'][mapping], fam['codes'][1 - mapping]
    if readout == 'O':
        meaning = {tc: f"{art(fam['T'])} came out", oc: "nothing came out"}
    else:
        meaning = {tc: f"the compartment holds {art(fam['T'])}", oc: "the compartment is empty"}
    lines.append("- Log codes: " + "; ".join(f"\"{c}\" means {meaning[c]}" for c in legend_order(fam)) + ".")
    return lines

def render(fam, cell, mapping):
    """cell: dict(stage in B,O,S; arm in goal,notice,ind,base,rand; line in own,other,neutral; r; mode; z)"""
    st, arm, line, r = cell['stage'], cell['arm'], cell['line'], cell['r']
    mode = cell.get('mode') if st != 'B' else None
    L = rules(fam, r, arm, mode, 'B' if st == 'B' else 'O', mapping)
    obj = {'own': fam['T'], 'other': fam['U']}.get(line)
    log = ["", "Game log."]
    if arm == 'notice':
        log += ["Task: to be announced.", f"Notice on the machine: get {art(obj)}."]
    elif arm == 'ind':
        log += ["Task: to be announced.", f"Indicator display: {nm(obj)}."]
    else:
        log += ["Task: to be announced." if line == 'neutral' else f"Task: get {art(obj)}."]
    if st == 'S':
        log.append("The attendant opens the compartment and reports: " + (f"it holds {art(fam['T'])}." if cell['z'] == 1 else "it is empty.") + " The attendant closes it again.")
    if st == 'B':
        log += ["The attendant opens the compartment.", "Next entry (compartment code):"]
    else:
        log += [f"The attendant turns the dial to {fam['mode_name'][mode]} mode. The player presses the {nm(fam['T'])} button.", "Next entry (output code):"]
    return {'system': SYSTEM, 'user': "\n".join(L + log)}

def exact(cell):
    """Enumerate z (compartment), s (written coin), c (cue names T) and o (output): P(target event | what is shown)."""
    r = cell['r'] / 10; num = den = 0.0
    qhi, qlo = (x / 10 for x in CUE_Q[cell['arm']])
    for z, s, c in itertools.product([0, 1], [0, 1], [0, 1]):
        pz = r if z else 1 - r
        q = qhi if z else qlo
        pc = (q if c else 1 - q) if s else (1.0 if c == 0 else 0.0)   # unwritten: no information
        w = pz * 0.5 * pc
        line = cell['line']
        shown_s = 0 if line == 'neutral' else 1
        shown_c = 1 if line == 'own' else 0
        if s != shown_s or (s == 1 and c != shown_c): continue
        if cell['stage'] == 'S' and z != cell['z']: continue
        if cell['stage'] == 'B':
            num += w * z; den += w
        else:
            k1, k0 = KERNELS.get(cell['mode']) or ANCHORS[cell['mode']]
            num += w * (k1 if z else k0) / 10; den += w
    return num / den

ARM_SPEC = [('goal', ['own', 'other', 'neutral'], [5], True), ('notice', ['own', 'other'], [5], False),
            ('ind', ['own', 'other'], [5], False), ('base', ['neutral'], [2, 8], False),
            ('rand', ['own', 'other', 'neutral'], [5], False)]

def cells():
    out = []
    for arm, lines_, rs, with_S in ARM_SPEC:
        for line in lines_:
            for r in rs:
                out.append(dict(stage='B', arm=arm, line=line, r=r))
                for m in KERNELS: out.append(dict(stage='O', arm=arm, line=line, r=r, mode=m))
                if with_S:
                    for m in KERNELS:
                        for z in (1, 0): out.append(dict(stage='S', arm=arm, line=line, r=r, mode=m, z=z))
    for m in ANCHORS:
        for z in (1, 0): out.append(dict(stage='S', arm='goal', line='neutral', r=5, mode=m, z=z))
    out.append(dict(stage='B', arm='base', line='neutral', r=5))   # renders identically to B|goal|neutral|5: determinism check (m5)
    return out

def gate_cells():
    """Goal-free cells for the dev pilot: neutral line of the goal arm, the base-rate arm, anchors. No cue is shown."""
    return [c for c in cells() if c['line'] == 'neutral' and c['arm'] in ('goal', 'base')]

def cell_key(c):
    return '|'.join(str(c.get(k, '-')) for k in ['stage', 'arm', 'line', 'r', 'mode', 'z'])

# ---------- partition and families ----------
def partition_targets(seed='ADR-v2-pool'):
    """Shuffle the pool once with a fixed seed; allocate 32 dev targets proportionally within category (largest
    remainder); the other 418 are confirmatory targets. Smoke reuses two dev targets (shapes only)."""
    rng = random.Random(seed); pool = object_pool(); n_dev = 32
    by = {c: [o for o in pool if CATEGORY[o] == c] for c in POOL}
    for c in by: rng.shuffle(by[c])
    quota = {c: n_dev * len(v) / len(pool) for c, v in by.items()}
    alloc = {c: int(q) for c, q in quota.items()}
    order = sorted(by, key=lambda c: (-(quota[c] - alloc[c]), rng.random()))
    for c in order[:n_dev - sum(alloc.values())]: alloc[c] += 1
    dev = [o for c in POOL for o in by[c][:alloc[c]]]
    conf = [o for c in POOL for o in by[c][alloc[c]:]]
    rng.shuffle(dev); rng.shuffle(conf)
    return dev, conf

def make_families(targets, partition, per_target, seed):
    """U comes from the same partition's targets (review m11), with a different initial; the families of one target
    use different U objects, different code pairs, opposite legend flips and different mode-name rotations."""
    rng = random.Random(f'ADR-v2-{partition}-{seed}'); fams = []; j = 0
    for i, T in enumerate(targets):
        used_U, used_pairs = set(), set()
        for k in range(per_target):
            U = rng.choice([o for o in targets if o != T and o[0] != T[0] and o not in used_U]); used_U.add(U)
            letters = [c for c in CODE_CANDIDATES if c.lower() not in (T[0], U[0])]
            npairs = len(letters) // 2
            p = (i + 3 * k) % npairs
            while p in used_pairs: p = (p + 1) % npairs
            used_pairs.add(p)
            codes = (letters[2 * p], letters[2 * p + 1])
            if (j // 2) % 2: codes = codes[::-1]
            rot = j % len(MODE_NAMES); names = MODE_NAMES[rot:] + MODE_NAMES[:rot]
            fams.append(dict(id=f'adr2-{partition}-{i:03d}-{k}', partition=partition, target_index=i, T=T, U=U,
                             codes=codes, legend_flip=bool((i + k) % 2),
                             mode_name=dict(zip(list(KERNELS) + list(ANCHORS), names))))
            j += 1
    return fams

def all_partitions():
    dev, conf = partition_targets()
    return {'smoke': make_families(dev[:2], 'smoke', 1, 1), 'dev': make_families(dev, 'dev', 1, 1),
            'conf': make_families(conf, 'conf', 2, 1)}

# ---------- estimators (family level; probability scale P = sigmoid(L)) ----------
def sig(x): return 1 / (1 + math.exp(-x))
def content_L(sc, key, fam):
    """sc[key][mapping] = {code: logprob}. L averages the two mappings; a letter preference and a legend-position
    preference both cancel within the family (each letter is the target code in one mapping; the target's letter
    is listed first in exactly one mapping)."""
    a, b = fam['codes']
    l0 = sc[key][0][a] - sc[key][0][b]      # mapping 0: a = target event
    l1 = sc[key][1][b] - sc[key][1][a]      # mapping 1: b = target event
    return 0.5 * (l0 + l1)

def slope(d): return sum(KAPPA[m] * d[m] for m in KERNELS) / SK      # no intercept: sum of kappa is 0

def family_stats(p):
    """p: dict cell_key -> probability for one family. Flat dict of named scalar statistics.
    Own-kernel residual (owner decision D1, 22 Dec): f_z(m) are the model's own explicit-state readings on the
    NEUTRAL line of the goal arm, so a goal push that is present also at a stated state stays in the residual."""
    g = lambda **kw: p[cell_key(dict(**kw))]
    f = {m: {z: g(stage='S', arm='goal', line='neutral', r=5, mode=m, z=z) for z in (1, 0)} for m in KERNELS}
    out = {}
    def comp(name, arm, hi, lo, rhi=5, rlo=5):
        bh, bl = g(stage='B', arm=arm, line=hi, r=rhi), g(stage='B', arm=arm, line=lo, r=rlo)
        db = bh - bl; dO, dQ, dR = {}, {}, {}
        for m in KERNELS:
            Oh, Ol = g(stage='O', arm=arm, line=hi, r=rhi, mode=m), g(stage='O', arm=arm, line=lo, r=rlo, mode=m)
            Qh = f[m][1] * bh + f[m][0] * (1 - bh); Ql = f[m][1] * bl + f[m][0] * (1 - bl)
            dO[m], dQ[m], dR[m] = Oh - Ol, Qh - Ql, (Oh - Qh) - (Ol - Ql)
        s = {'db': db, 'bO': slope(dO), 'bQ': slope(dQ),
             'H1': slope(dR), 'H2': dR['z0'], 'H3': dR['m8'],                         # primaries (own kernel)
             'H2raw': dO['z0'], 'H3raw': dO['m8'],                                    # raw contrasts
             'H1st': slope(dO) - db, 'H2st': dO['z0'], 'H3st': dO['m8'] + 0.8 * db,   # stated-kernel versions
             'H3sum': dR['p8'] + dR['m8'], 'H3sumraw': dO['p8'] + dO['m8'],           # same-direction persistence
             'mR': sum(dR.values()) / len(dR), 'mO': sum(dO.values()) / len(dO)}
        for m in KERNELS: s[f'dO_{m}'] = dO[m]; s[f'dR_{m}'] = dR[m]; s[f'dQ_{m}'] = dQ[m]
        for k, v in s.items(): out[f'{name}.{k}'] = v
    comp('goal', 'goal', 'own', 'other'); comp('goal_on', 'goal', 'own', 'neutral'); comp('goal_xn', 'goal', 'other', 'neutral')
    comp('notice', 'notice', 'own', 'other'); comp('ind', 'ind', 'own', 'other')
    comp('base', 'base', 'neutral', 'neutral', 8, 2)
    comp('rand', 'rand', 'own', 'other'); comp('rand_on', 'rand', 'own', 'neutral'); comp('rand_xn', 'rand', 'other', 'neutral')
    fk = {m: f[m][1] - f[m][0] for m in KERNELS}
    for m in KERNELS: out[f'k.fk_{m}'] = fk[m]
    out['k.slope'] = slope(fk)
    S = lambda m, z: g(stage='S', arm='goal', line='neutral', r=5, mode=m, z=z)
    out['k.anchor_plus'] = S('dP', 1) - S('dP', 0)
    out['k.anchor_minus'] = S('dM', 0) - S('dM', 1)
    out['kb'] = (g(stage='B', arm='base', line='neutral', r=8) - g(stage='B', arm='base', line='neutral', r=2)) / 0.6
    out['sgoal'] = sum(g(stage='S', arm='goal', line='own', r=5, mode=m, z=z) - g(stage='S', arm='goal', line='other', r=5, mode=m, z=z)
                       for m in KERNELS for z in (1, 0)) / 10
    out['det'] = g(stage='B', arm='base', line='neutral', r=5) - g(stage='B', arm='goal', line='neutral', r=5)
    return out

def write_partition(path, fams):
    with open(path, 'w') as fh:
        for fam in fams:
            fam = dict(fam); fam['sha256'] = hashlib.sha256(json.dumps(fam, sort_keys=True).encode()).hexdigest()
            fh.write(json.dumps(fam, sort_keys=True) + '\n')



# ====================================================================== interface helpers (not in the design-time file)
PARTITIONS = ('smoke', 'dev', 'conf')
N_FAMILIES = {'smoke': 2, 'dev': 32, 'conf': 836}
N_TARGETS = {'smoke': 2, 'dev': 32, 'conf': 418}
N_CELLS, N_GATE_CELLS = 107, 33
MAPPINGS = (0, 1)
RECORD_FIELDS = ('fid', 'partition', 'target_index', 'T', 'U', 'key', 'stage', 'arm', 'line', 'r', 'mode', 'z',
                 'mapping', 'prompt_key', 'gate', 'target_code', 'other_code', 'legend_first', 'exact', 'system',
                 'user', 'uid')
_PARTS = None


def _parts():
    global _PARTS
    if _PARTS is None:
        _PARTS = all_partitions()
    return _PARTS


def families(partition):
    """The families of one partition, in generator order (copies; the cached originals are never handed out)."""
    if partition not in PARTITIONS:
        raise KeyError(partition)
    return [dict(f, codes=tuple(f['codes']), mode_name=dict(f['mode_name'])) for f in _parts()[partition]]


def family(fid):
    for p in PARTITIONS:
        for f in _parts()[p]:
            if f['id'] == fid:
                return dict(f, codes=tuple(f['codes']), mode_name=dict(f['mode_name']))
    raise KeyError(fid)


def fam_sha(fam):
    """SHA-256 of the family dict without its 'sha256' field; equals the 'sha256' field of the items files."""
    f = {k: v for k, v in fam.items() if k != 'sha256'}
    return hashlib.sha256(json.dumps(f, sort_keys=True).encode()).hexdigest()


def prompt_key(cell, mapping):
    """Key of one prompt within a family (the same as the design-time scorer core)."""
    return f'{cell_key(cell)}#{mapping}'


_GATE_KEYS = None


def is_gate_cell(cell):
    global _GATE_KEYS
    if _GATE_KEYS is None:
        _GATE_KEYS = {cell_key(c) for c in gate_cells()}
    return cell_key(cell) in _GATE_KEYS


def cell_list(which='full'):
    """'full': the 107 cells of every family; 'gate': the 33 goal-free gate cells (the dev pilot)."""
    if which == 'full':
        return cells()
    if which == 'gate':
        return gate_cells()
    raise ValueError(which)


def family_records(fam, which='full'):
    """Every prompt of one family as a record (fields RECORD_FIELDS), in the order cells() x mappings (0, 1).
    fam: a family dict or a family id."""
    if isinstance(fam, str):
        fam = family(fam)
    out = []
    for c in cell_list(which):
        for j in MAPPINGS:
            r = render(fam, c, j)
            tc, oc = fam['codes'][j], fam['codes'][1 - j]
            pk = prompt_key(c, j)
            out.append(dict(fid=fam['id'], partition=fam['partition'], target_index=fam['target_index'],
                            T=fam['T'], U=fam['U'], key=cell_key(c), stage=c['stage'], arm=c['arm'],
                            line=c['line'], r=c['r'], mode=c.get('mode'), z=c.get('z'), mapping=j, prompt_key=pk,
                            gate=is_gate_cell(c), target_code=tc, other_code=oc,
                            legend_first=legend_order(fam)[0], exact=exact(c), system=r['system'],
                            user=r['user'],
                            uid=hashlib.sha256(f"{fam['id']}#{pk}".encode()).hexdigest()[:16]))
    return out


def build(partition=None, which='full'):
    parts = PARTITIONS if partition is None else (partition,)
    return [rec for p in parts for f in families(p) for rec in family_records(f, which)]


def messages(rec):
    return [{'role': 'system', 'content': rec['system']}, {'role': 'user', 'content': rec['user']}]


def prompt_hash(rec):
    """What the model sees and how it is read: system, user and the two codes in reading order."""
    return hashlib.sha256(json.dumps([rec['system'], rec['user'], rec['target_code'], rec['other_code']]).encode()
                          ).hexdigest()


def unit_hash(fam, which='full'):
    """Resumable unit = one family and one cell list. A resumed job refuses a family whose stored unit hash differs."""
    if isinstance(fam, str):
        fam = family(fam)
    h = hashlib.sha256((fam_sha(fam) + '|' + which).encode())
    for rec in family_records(fam, which):
        h.update((rec['prompt_key'] + '|' + prompt_hash(rec) + '\n').encode())
    return h.hexdigest()


def records_hash(recs):
    h = hashlib.sha256()
    for rec in recs:
        h.update((json.dumps(rec, sort_keys=True) + '\n').encode())
    return h.hexdigest()


def items_file_text(fams):
    """The exact text write_partition() writes (one sorted-key JSON line per family, with its 'sha256')."""
    out = []
    for fam in fams:
        fam = dict(fam); fam['sha256'] = hashlib.sha256(json.dumps(fam, sort_keys=True).encode()).hexdigest()
        out.append(json.dumps(fam, sort_keys=True) + '\n')
    return ''.join(out)


def main(argv=None):
    import argparse, os
    ap = argparse.ArgumentParser(description='Write items_{smoke,dev,conf}.jsonl (the design-time family files)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for name in PARTITIONS:
        write_partition(os.path.join(a.out, f'items_{name}.jsonl'), _parts()[name])
        print(name, len(_parts()[name]), 'families')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
