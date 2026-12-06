"""Agent-harm study (notes/research/agent_harm_design.md, revision 2): does giving a world model the agent's task
make an agent that relies on the world model execute more failing actions or succeed less often?

Modules: planner (belief, subgoals, candidates, decision rules), wm (world-model prompts and readouts), policy (the
ReAct agent, its samples and usefulness scores), loop (game-major episodes of every arm of a tier), offline (Stage 2
scoring, gates, calibration), stats (tests, intervals, decision table), gates (single-writer gate files), meta (run
records).
"""
