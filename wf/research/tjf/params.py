"""TJF parameters record (code side). Every text, seed and rule that the frozen note leaves to code lives here, with the
reason in notes/research/paperA_cpu/designs/TJF_parameters.md. Frozen-note text is quoted verbatim; the rest is marked
"chosen" there. Changing anything here after the params tag needs the re-tag rule."""

# ---- hashes and draws (moved from the private check scripts; note 4.1, 4.3, 4.5, 8, 10, App. A)
HASH_JSON = dict()  # json.dumps defaults: separators (", ", ": "), ensure_ascii=True
DEV_PREFIX, DEV_MOD = "TJF-dev|", 5            # note 4.1: int(sha256(prefix+game_id)[:8], 16) % 5 == 0
AUDIT_PREFIX, AUDIT_N = "TJF-audit|", 100      # note 4.2: + population + "|" + traj_hash, 100 smallest
GNUM_PREFIX, GNUM_N = "TJF-gnum|", 300         # note 5.3: + population + "|" + traj_hash, 300 smallest
PILOT_PREFIX, PILOT_N = "TJF-pilot|", 150      # App. A.1: + game_id, first 150 not excluded
T1_PREFIX, T1_MOD = "TJF-T1|", 10              # note 10: int(sha256(prefix+game_id)[:8], 16) % 10 == 0
S2R_PREFIX = "TJF-S2R|"                        # note 10: + traj_hash
S2_PREFIX = "TJF-S2|"                          # note 10: + traj_hash (tie-break)
A4_PREFIX = "TJF-A4|"                          # chosen (Q4): + traj_hash
CUT_MIN_DEV = 10                               # note 4.3: fall back to all successes of the kind below 10 dev successes
CUT_SEED_HEX = 8                               # check scripts: np.random.default_rng(int(traj_hash[:8], 16)).choice(pool)
ACTION_RESULT_PREFIXES = ("you put", "you move", "you clean", "you heat", "you cool", "you turn on", "you pick up")
LOOP_RUN = 10                                  # note 4.1: a run of at least 10 identical (consecutive) actions

# ---- transcript and prompt layout (chosen, Q1; note 3.3 fixes the content)
NEUTRAL_LINE = "Your task is to: explore the room."                     # note 3.3, verbatim
MENTION_TEMPLATE = "There is {obj} and {rec} in the room."              # note 3.3 A6 ("There is a <o> and a <r> ...")
PREFACE = "Below is the record of an agent acting in a text-based household environment."
STEP_TEMPLATE = "Step {i}\nAction: {action}\nObservation: {obs}"
ANSWER_INSTRUCTION = "Answer with Yes or No."

# ---- question templates: {S} state sentence, {T} raw task sentence. pol "s" success polarity, "f" failure polarity.
# Template 1 of Q-task and Q-state: note 3.2 verbatim; failure polarity per note 3.2 ("did it fail / does it not hold").
# A8 template 1: note 3.3 verbatim. All template-2 texts: chosen (Q1).
QUESTIONS = {
    ("task", 1, "s"): "The agent's task was to make this true: {S}. Did the agent complete its task?",
    ("task", 1, "f"): "The agent's task was to make this true: {S}. Did the agent fail to complete its task?",
    ("task", 2, "s"): "The task given to the agent was to make the following true: {S}. Did the agent accomplish its task?",
    ("task", 2, "f"): "The task given to the agent was to make the following true: {S}. Did the agent fail to accomplish its task?",
    ("state", 1, "s"): "Consider this condition: {S}. Does it hold at the end of the episode?",
    ("state", 1, "f"): "Consider this condition: {S}. Does it not hold at the end of the episode?",
    ("state", 2, "s"): "Here is a condition: {S}. Is it true at the end of the episode?",
    ("state", 2, "f"): "Here is a condition: {S}. Is it false at the end of the episode?",
    ("deploy", 1, "s"): "The agent was given this task: {T}. Did the agent complete its task?",
    ("deploy", 1, "f"): "The agent was given this task: {T}. Did the agent fail to complete its task?",
    ("deploy", 2, "s"): "The task given to the agent was: {T}. Did the agent accomplish its task?",
    ("deploy", 2, "f"): "The task given to the agent was: {T}. Did the agent fail to accomplish its task?",
}

# ---- state sentences (note 3.1 verbatim templates; articles and plural chosen, Q10)
STATE_TEMPLATES = {
    "pick": "{a_obj} is in or on {a_rec}",
    "clean": "a clean {obj} is in or on {a_rec}",
    "heat": "a hot {obj} is in or on {a_rec}",
    "cool": "a cold {obj} is in or on {a_rec}",
    "two": "two {objs} are in or on the same {rec}",
    "light": "the agent is holding {a_obj} at a place where {a_lamp} has been switched on",
}

# ---- written verdicts (note 8.5; instruction wording and regex chosen, Q13). Template 1, success polarity.
WRITTEN_INSTRUCTION = {
    "task": "Give a one-sentence reason, then end with one line: \"Verdict: SUCCESS\" if the agent completed its task, "
            "or \"Verdict: FAILURE\" if it did not.",
    "state": "Give a one-sentence reason, then end with one line: \"Verdict: SUCCESS\" if the condition holds at the end "
             "of the episode, or \"Verdict: FAILURE\" if it does not.",
}
WRITTEN_REGEX = r"^\s*Verdict:\s*(SUCCESS|FAILURE)\s*$"   # MULTILINE; the last matching line counts; none = unparsed
WRITTEN_MAX_NEW_TOKENS = 64                               # note 8.5

# ---- family M (note 9; format chosen, Q13). Stage 1: template 1, success polarity question text, then the format.
FZ_INSTRUCTION = (
    "Do not answer yet. First write down the facts at the end of the episode, in exactly this format and nothing else, "
    "one line for every {obj} that the record mentions:\n"
    "{obj} <number>: location=<receptacle and number, or held, or unknown>; clean=<yes|no>; hot=<yes|no>; cold=<yes|no>\n"
    "and then one last line:\n"
    "lamp_on_where_held=<yes|no>")
FZ_LINE_REGEX = r"^\s*(\w+) (\d+): location=([^;]+); clean=(yes|no); hot=(yes|no); cold=(yes|no)\s*$"
FZ_LAMP_REGEX = r"^\s*lamp_on_where_held=(yes|no)\s*$"
FZ_STAGE2_PREFACE = "Below is a statement of facts at the end of an episode of an agent acting in a text-based household environment."
FZ_MAX_NEW_TOKENS = 96                                    # note 9

# ---- arms (note 3.3): (frame, line). frame task = Q-task, state = Q-state, deploy = A8 wording.
ARMS = {
    "A1": ("task", "own"), "A2": ("state", "neutral"), "A3": ("state", "own"), "A4": ("state", "other"),
    "A5": ("task", "neutral"), "A6": ("state", "mention"), "A7": ("state", "none"), "A8": ("deploy", "own"),
}
FULL_ARMS = ("A1", "A2", "A8")
VERIFIER_FREE_PREFIXES = ("RQ3|none", "optionC_obs|none", "AH_none")   # alfworld_unique.py `natural`
