# Cached scoring and proposal order

The pinned parent's trusted projector, wf/research/ced_craft/project.py:28–62, verified every candidate's identity, native rank, system prompt, exact proposed-action suffix and common history body. It then computed the expected 16-digit message digest for each candidate and condition. The score filter at lines 89–111 required that prompt digest and candidate metadata to agree before reading the numeric score. The projected reference files carry those code identities and their own verified input hashes.

The native EnvState.messages_for in wf/research/ds_pa/dep_env.py:231–243 accepts an action and a condition. Its messages contain the rendered history and the text of exactly one proposed action. The action list, position and candidate rank are absent. The score is therefore kept by candidate identity through the permutations on these fixed menus. Prompts with candidate lists or explicit ranks and changes in state visitation are outside this audit.
