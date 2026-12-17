"""The outcome prompt keeps the stored DepDAG body and replaces only the answer format."""
from wf.research.ds_pa.dep_env import SYSTEM_PROMPT
from wf.research.ds_pa.outcome_prompt import outcome_messages


def test_outcome_keeps_body_and_replaces_the_question():
    body = (
        "Recipes (crafting consumes both ingredients):\n"
        "- craft mild tile: requires 1 lime and 1 slate\n\n"
        "Available supply bins: birch, bone.\n"
        "Starting inventory: birch.\n\n"
        "Your task is to: craft a mild tile.\n\n"
        "Current inventory: birch.\n\n"
        "Proposed action: gather bone"
    )
    user = (
        body
        + '\nWill this action succeed (Yes), or will the workshop reply "Nothing happens." (No)?\n'
        + "Answer:"
    )
    out = outcome_messages([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ])
    assert out[0]["content"].endswith("Reply with the workshop's next observation and nothing else.")
    assert "Yes or No" not in out[0]["content"]
    text = out[1]["content"]
    assert text.startswith(body)
    assert "Your task is to: craft a mild tile." in text
    assert text.endswith(
        "The workshop replies with one of the following two observations:\n"
        "You gather 1 bone.\n"
        "Nothing happens.\n"
        "Next observation:"
    )
    assert "Will this action succeed" not in text


def test_craft_observation_uses_the_proposed_verb():
    user = (
        "Proposed action: craft mild tile\n"
        'Will this action succeed (Yes), or will the workshop reply "Nothing happens." (No)?\n'
        "Answer:"
    )
    out = outcome_messages([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ])
    assert "You craft 1 mild tile." in out[1]["content"]
