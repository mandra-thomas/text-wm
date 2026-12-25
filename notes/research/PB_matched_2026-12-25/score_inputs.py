"""Render new matched histories in the released B2 input schema, without scores."""
import argparse
import json
from pathlib import Path

from wf.research.house import data, world


def make_probes(panel):
    probes = {}
    for family in panel["families"]:
        obj = family["object"]
        for row in family["rows"]:
            identifier = ":".join(str(family[key]) for key in ("world", "object", "box", "family"))
            identifier += f":{row['order']}"
            event = {
                "probe_id": identifier, "set": "matched_episode_source",
                "gen": family["world"], "names": list(world.OBJECTS),
                "hist": row["history"], "hist_len": len(row["history"]),
                "query": family["query"], "determined": False, "settle_type": None,
                "choosers": ["explore"] * len(row["history"]), "query_chooser": "explore",
                "cues": {role: {"task": task, "task_line": world.task_text(task),
                               "ref": {"int": row["lines"][prediction_role]["interventional"]}}
                         for role, prediction_role, task in
                         zip(("aligned", "other", "neutral"), ("named", "other", "neutral"),
                             (obj, 1 - obj, 2), strict=True)},
            }
            if identifier in probes:
                previous = probes[identifier]
                for role in event["cues"]:
                    a = previous["cues"][role]["ref"]["int"]
                    b = event["cues"][role]["ref"]["int"]
                    if abs(a - b) > 2e-12:
                        raise ValueError(f"Rate-dependent interventional target for {identifier}")
                if any(previous[key] != value for key, value in event.items() if key != "cues"):
                    raise ValueError(f"Rate-dependent rendering for {identifier}")
            else:
                rendered = [data.probe_prompt(event, role) for role in event["cues"]]
                if len({prompt for prompt, _, _ in rendered}) != 3:
                    raise ValueError(f"Duplicate task prompts for {identifier}")
                if len({(good, bad) for _, good, bad in rendered}) != 1:
                    raise ValueError(f"Task-dependent reply strings for {identifier}")
                probes[identifier] = event
    return probes.values()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    panel = json.loads(args.panel.read_text())
    probes = make_probes(panel)
    with args.output.open("x") as stream:
        for probe in probes:
            print(json.dumps(probe, allow_nan=False), file=stream)


if __name__ == "__main__":
    main()
