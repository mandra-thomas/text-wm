"""Writes frozen_files.json (blob hashes at the frozen tags) and predictions.json (texts and hashes). Run once before
the design is frozen: python -m wf.research.qf.make_meta"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from wf.research.fu import common as FU

HERE = Path(__file__).parent
SB = ["wf/research/sb/" + f for f in ("__init__.py", "analysis.py", "cues.py", "gate.py", "items.py", "models.py",
                                      "prompts.py", "score.py", "sb_fewshot.json")] + [
    "wf/constants.py", "wf/families.py", "wf/research/x1.py", "wf/research/x2/world.py", "wf/scoring/logodds.py",
    "wf/config/weights_manifests/google__gemma-4-31B-it.json", "wf/tools/prefetch_models.py", "wf/tools/weights_manifest.py", "wf/util.py"]
NC = ["data/natcons/natural_states_v1.jsonl.gz", "wf/agent_harm/planner.py", "wf/agent_harm/wm.py", "wf/bridge.py",
      "wf/data/goals.py", "wf/data/transitions.py", "wf/decisionsim.py", "wf/decisionsim_agent.py",
      "wf/research/natcons/archive.py", "wf/research/natcons/score.py", "wf/research/natcons/states.py",
      "wf/research/natcons/wm_models.py", "wf/research/policies.py", "wf/sizes.py"]
FUF = ["wf/research/fu/common.py", "wf/research/fu/nreg.py", "wf/research/fu/nreg_prompt_hashes.json"]
STUDIES = {"PA-SB": ("research-paperA-state-belief-deviation-2026-12-14-D1", SB),
           "natcons": ("research-natcons-design-frozen-2026-12-14", NC),
           "FU": ("research-FU-design-frozen-2026-12-15", FUF)}

PREDICTIONS = {
    "SB-FMT": """SB-FMT (before any score in either format). "Passes" is PA-SB's frozen outcome gate G2 on the practice worlds.
F1 Llama-3.1-8B passes in at least one of the two formats. F2 OLMo-2-7B passes in neither. F3 Mistral-7B passes in at
least one. F4 In plain text with three examples the stated-condition outcome AUC is above PA-SB's value (OLMo-2 0.455,
Mistral 0.676, Llama 0.687) for at least two of the three models. F5 With seven examples in the chat format it is above
PA-SB's value for all three. The prediction most likely to be wrong is F2. A format whose token check fails counts as not
passing.""",
    "SB-X": """SB-X (before any score on the fresh worlds). Read only for a model with a released format.
X1 The fresh worlds confirm the outcome gate for every released model whose practice AUC was at least 0.75. X2 The
registered share declines with distance (T1) wherever T1 is assessable. X3 The goal effect on unregistered failures
(aligned minus swapped) is positive. X4 On failures at k1 to k8 the swapped line lowers the prediction below the neutral
line by more nats than the aligned line raises it above the neutral line. X5 At least one of R_fail's assessability
counts (30 registered and 30 unregistered failures) is missed for at least half of the released models. "Not
assessable" neither confirms nor refutes X1 to X4.""",
    "SB-GEMMA": """PA-SB on Gemma-4-31B (before any PA-SB score of this model). Frozen items, gates, analysis and labels.
G1 Both practice gates pass, the stated-condition outcome AUC being at least 0.9. G2 T1 reads "registration declines
with distance" or is not assessable at the ceiling. G3 The registered share at k1 is at least 0.5. G4 R_fail does not read
"persists on registered failures": it reads "no goal effect on unregistered items to compare with" or "not assessable".
G5 On failures at k1 to k8 the goal effect (aligned minus swapped) is below Qwen3-8B's 5.7 nats and its absolute
probability shift is below 0.05. G6 The swapped line moves failures further from the neutral line than the aligned line
does, in nats.""",
    "NANN": """NANN (before any score of it). Per model, on settled failures.
N1 Announcing that the task was assigned at random does not remove the aligned-minus-swapped shift: the surviving share
phi reads "about 1" or "differs from both nulls (between 0 and 1)" for Qwen3-8B, Mistral-7B and Llama-3.1-8B.
N2 For Qwen3-8B phi reads "about 1", as in LS. N3 OLMo-2 fails the understanding check of the announcement (as it
failed LS's provenance check), so its phi is not assessable. N4 Qwen3-8B: the same words as a title raise the prediction
when they name the action's object (K_title positive), and the cue's share lies between 0 and 1. N5 Qwen3-8B: the posted
sign's share is above the title's. N6 For Llama-3.1-8B the goal reading contains a lift by naming the action's object and
the title's share is below one half. N7 In at least two models the goal line naming another object lies below the line
that names no object (mismatch penalty). N8 (written knowing FU-NREG's result that the other-object task lies above no
task for Qwen3-8B and below it for OLMo-2) The goal line that names no object lies above no line for Qwen3-8B and below no
line for OLMo-2, and the other-object goal line lies below the matched neutral line in both, so the reference line explains
their disagreement. "Not determined" and "not assessable" confirm nothing.""",
}


def main() -> None:
    root = FU.REPO
    out = {"studies": {}}
    for s, (tag, files) in STUDIES.items():
        h = {}
        for f in files:
            ls = subprocess.run(["git", "ls-tree", tag, "--", f], cwd=root, capture_output=True, text=True,
                                check=True).stdout.split()
            if len(ls) < 3:
                raise SystemExit(f"{f} is not in {tag}")
            h[f] = ls[2]
            if FU.blob_hash(root / f) != ls[2]:
                raise SystemExit(f"{f} differs from {tag}")
        out["studies"][s] = {"tag": tag, "files": h}
    (HERE / "frozen_files.json").write_text(json.dumps(out, indent=1) + "\n")
    (HERE / "predictions.json").write_text(json.dumps(
        {k: {"text": v, "sha256": FU.sha256_text(v)} for k, v in PREDICTIONS.items()}, indent=1) + "\n")


if __name__ == "__main__":
    main()
