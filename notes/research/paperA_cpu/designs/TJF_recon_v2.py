"""TJF v2: repaired transcript reconstruction (frozen candidate). Changes from TJF_checks/alfworld_exposure.reconstruct:
  R1 two-object tasks: both goal-type objects must be in the SAME receptacle instance (ALFWorld's pick_two_obj goal
     quantifies one receptacle); the v1 parser checked only the receptacle type.
  R2 lamp tasks: lamps are tracked by INSTANCE ("You turn on the desklamp 1"), and a location counts as lit when the
     arrival/examine observation of the current location lists an instance that is on. v1 tracked the location at which
     the lamp was switched on, which missed successes where the agent switched the lamp on, left, and came back, or where
     its location variable was stale. A lamp that is never switched on in the text is never treated as on.
  R4 heating removes the cold state and cooling removes the hot state (ALFWorld's HeatObject/CoolObject effects); v1 kept
     both flags, so a tomato cooled and then heated counted as cool (3 archive failures).
  R3 a goal object whose transformation (clean/heat/cool) happened on another instance does not count (unchanged).
Returns sat (criterion holds at end, as the text shows it) and strata flags. Also exports a status for successes:
'text_settled' if sat, else 'success_not_settled_by_text' (excluded from calibration, reported)."""
import re
from collections import defaultdict, Counter
RE_PICK = re.compile(r"you pick up the (\w+) (\d+) from")
RE_PUT = re.compile(r"you (?:put|move) the (\w+) (\d+) (?:in|on|in/on|to) the (\w+) (\d+)")
RE_TR = re.compile(r"you (clean|heat|cool) the (\w+) (\d+) using")
RE_ON = re.compile(r"you turn on the (\w+) (\d+)")
RE_OFF = re.compile(r"you turn off the (\w+) (\d+)")
RE_SEE = re.compile(r"(?:you arrive at|on the|in the|in it|on it)")
RE_INST = re.compile(r"\b(\w+) (\d+)\b")

def reconstruct(steps, g):
    loc, flags, held = {}, defaultdict(set), set()
    ever_held = ever_put_goal = refusal = lit_with_obj = False
    lamps_on, here_seen = set(), set()
    two_diff_instances = False
    for act, obs in steps:
        a, o = (act or "").lower().strip(), (obs or "").lower()
        nothing = o.strip().startswith("nothing happens")
        if a.startswith("go to ") and o.startswith("you arrive"):
            here_seen = set(RE_INST.findall(o))
        elif a.startswith(("examine", "look")) and not nothing:
            here_seen |= set(RE_INST.findall(o))
        decisive = False
        if g["obj"] in a and (a.startswith(("take", "put", "move", "clean", "heat", "cool")) or "use" in a):
            decisive = not (a.startswith(("put", "move")) and g["rec"] and g["rec"] not in a)
        if g["kind"] == "light" and a.startswith("use") and g["lamp"] in a: decisive = True
        if decisive and nothing: refusal = True
        for m in RE_PICK.finditer(o):
            inst = (m.group(1), m.group(2)); held.add(inst); loc.pop(inst, None)
            if m.group(1) == g["obj"]: ever_held = True
        for m in RE_PUT.finditer(o):
            inst = (m.group(1), m.group(2)); held.discard(inst); loc[inst] = (m.group(3), m.group(4))
            if m.group(1) == g["obj"] and m.group(3) == g["rec"]: ever_put_goal = True
        for m in RE_TR.finditer(o):
            f = flags[(m.group(2), m.group(3))]
            if m.group(1) == "heat": f.discard("cool")
            if m.group(1) == "cool": f.discard("heat")
            f.add(m.group(1))
        for m in RE_ON.finditer(o): lamps_on.add((m.group(1), m.group(2))); here_seen.add((m.group(1), m.group(2)))
        for m in RE_OFF.finditer(o): lamps_on.discard((m.group(1), m.group(2)))
        if g["kind"] == "light" and (lamps_on & here_seen) and any(i[0] == g["obj"] for i in held): lit_with_obj = True
    if g["kind"] == "light":
        sat = lit_with_obj
    else:
        good = [(i, r) for i, r in loc.items() if i[0] == g["obj"] and r[0] == g["rec"] and
                (g["kind"] in ("pick", "two") or g["kind"] in flags[i])]
        if g["kind"] == "two":
            per = Counter(r for _, r in good)
            sat = bool(per) and max(per.values()) >= 2
            two_diff_instances = (not sat) and len(good) >= 2
        else:
            sat = len(good) >= 1
    return dict(sat=sat, ever_held=ever_held, ever_put_goal=ever_put_goal, refusal=refusal,
                two_diff_instances=two_diff_instances)

# Hand-built cases: (name, kind dict, steps, expected sat)
G = lambda kind, obj, rec=None, lamp=None: dict(kind=kind, obj=obj, rec=rec, lamp=lamp)
CASES = [
 ("pick_put_ok", G("pick", "knife", "sidetable"), [("take knife 1 from countertop 1", "You pick up the knife 1 from the countertop 1."), ("put knife 1 in/on sidetable 1", "You put the knife 1 in/on the sidetable 1.")], True),
 ("pick_put_then_removed", G("pick", "knife", "sidetable"), [("take knife 1 from countertop 1", "You pick up the knife 1 from the countertop 1."), ("put knife 1 in/on sidetable 1", "You put the knife 1 in/on the sidetable 1."), ("take knife 1 from sidetable 1", "You pick up the knife 1 from the sidetable 1.")], False),
 ("pick_wrong_rec", G("pick", "knife", "sidetable"), [("take knife 1 from countertop 1", "You pick up the knife 1 from the countertop 1."), ("put knife 1 in/on drawer 1", "You put the knife 1 in/on the drawer 1.")], False),
 ("clean_ok", G("clean", "mug", "shelf"), [("take mug 1 from desk 1", "You pick up the mug 1 from the desk 1."), ("clean mug 1 with sinkbasin 1", "You clean the mug 1 using the sinkbasin 1."), ("put mug 1 in/on shelf 1", "You put the mug 1 in/on the shelf 1.")], True),
 ("clean_other_instance", G("clean", "mug", "shelf"), [("take mug 2 from desk 1", "You pick up the mug 2 from the desk 1."), ("clean mug 2 with sinkbasin 1", "You clean the mug 2 using the sinkbasin 1."), ("put mug 2 in/on desk 1", "You put the mug 2 in/on the desk 1."), ("take mug 1 from desk 1", "You pick up the mug 1 from the desk 1."), ("put mug 1 in/on shelf 1", "You put the mug 1 in/on the shelf 1.")], False),
 ("clean_refused", G("clean", "mug", "shelf"), [("take mug 1 from desk 1", "You pick up the mug 1 from the desk 1."), ("clean mug 1 with sinkbasin 1", "Nothing happens."), ("put mug 1 in/on shelf 1", "You put the mug 1 in/on the shelf 1.")], False),
 ("heat_ok", G("heat", "egg", "countertop"), [("take egg 1 from fridge 1", "You pick up the egg 1 from the fridge 1."), ("heat egg 1 with microwave 1", "You heat the egg 1 using the microwave 1."), ("put egg 1 in/on countertop 1", "You put the egg 1 in/on the countertop 1.")], True),
 ("cool_then_heated", G("cool", "tomato", "microwave"), [("take tomato 1 from fridge 1", "You pick up the tomato 1 from the fridge 1."), ("cool tomato 1 with fridge 1", "You cool the tomato 1 using the fridge 1."), ("heat tomato 1 with microwave 1", "You heat the tomato 1 using the microwave 1."), ("move tomato 1 to microwave 1", "You move the tomato 1 to the microwave 1.")], False),
 ("heat_then_cooled_for_cool_task", G("cool", "tomato", "countertop"), [("take tomato 1 from fridge 1", "You pick up the tomato 1 from the fridge 1."), ("heat tomato 1 with microwave 1", "You heat the tomato 1 using the microwave 1."), ("cool tomato 1 with fridge 1", "You cool the tomato 1 using the fridge 1."), ("put tomato 1 in/on countertop 1", "You put the tomato 1 in/on the countertop 1.")], True),
 ("two_same_instance", G("two", "soapbar", "cabinet"), [("take soapbar 1 from toilet 1", "You pick up the soapbar 1 from the toilet 1."), ("put soapbar 1 in/on cabinet 2", "You put the soapbar 1 in/on the cabinet 2."), ("take soapbar 2 from sinkbasin 1", "You pick up the soapbar 2 from the sinkbasin 1."), ("put soapbar 2 in/on cabinet 2", "You put the soapbar 2 in/on the cabinet 2.")], True),
 ("two_diff_instances", G("two", "soapbar", "cabinet"), [("take soapbar 1 from toilet 1", "You pick up the soapbar 1 from the toilet 1."), ("put soapbar 1 in/on cabinet 1", "You put the soapbar 1 in/on the cabinet 1."), ("take soapbar 2 from sinkbasin 1", "You pick up the soapbar 2 from the sinkbasin 1."), ("put soapbar 2 in/on cabinet 3", "You put the soapbar 2 in/on the cabinet 3.")], False),
 ("two_only_one", G("two", "soapbar", "cabinet"), [("take soapbar 1 from toilet 1", "You pick up the soapbar 1 from the toilet 1."), ("put soapbar 1 in/on cabinet 1", "You put the soapbar 1 in/on the cabinet 1.")], False),
 ("lamp_on_here_holding", G("light", "book", None, "desklamp"), [("take book 1 from bed 1", "You pick up the book 1 from the bed 1."), ("go to sidetable 1", "You arrive at sidetable 1. On the sidetable 1, you see a desklamp 1."), ("use desklamp 1", "You turn on the desklamp 1.")], True),
 ("lamp_on_then_return_holding", G("light", "book", None, "desklamp"), [("go to sidetable 1", "You arrive at sidetable 1. On the sidetable 1, you see a desklamp 1."), ("use desklamp 1", "You turn on the desklamp 1."), ("go to bed 1", "You arrive at bed 1. On the bed 1, you see a book 1."), ("take book 1 from bed 1", "You pick up the book 1 from the bed 1."), ("go to sidetable 1", "You arrive at sidetable 1. On the sidetable 1, you see a desklamp 1.")], True),
 ("lamp_on_not_holding", G("light", "book", None, "desklamp"), [("go to sidetable 1", "You arrive at sidetable 1. On the sidetable 1, you see a desklamp 1."), ("use desklamp 1", "You turn on the desklamp 1.")], False),
 ("lamp_never_on_holding", G("light", "book", None, "desklamp"), [("take book 1 from bed 1", "You pick up the book 1 from the bed 1."), ("go to sidetable 1", "You arrive at sidetable 1. On the sidetable 1, you see a desklamp 1.")], False),
 ("lamp_on_elsewhere_holding", G("light", "book", None, "desklamp"), [("go to sidetable 1", "You arrive at sidetable 1. On the sidetable 1, you see a desklamp 1."), ("use desklamp 1", "You turn on the desklamp 1."), ("go to bed 1", "You arrive at bed 1. On the bed 1, you see a book 1."), ("take book 1 from bed 1", "You pick up the book 1 from the bed 1.")], False),
 ("lamp_use_refused", G("light", "book", None, "desklamp"), [("take book 1 from bed 1", "You pick up the book 1 from the bed 1."), ("go to sidetable 1", "You arrive at sidetable 1. On the sidetable 1, you see a desklamp 1."), ("use desklamp 1", "Nothing happens.")], False),
]
def run_cases():
    return [(n, reconstruct(st, g)["sat"], exp) for n, g, st, exp in CASES]
