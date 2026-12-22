"""ADR: action-dependent relevance. A prize-machine world in which the same cue (an agent's task line, a goal-free
indicator, a notice or a coin-chosen task) is relevant, irrelevant or counter-relevant to the outcome depending only on
a separately assigned machine mode, with exact references for every prompt. Design:
notes/research/paperA_cpu/designs/ADR_action_dependent_relevance.md. Part 1 (this commit): generator `items`,
parameters addendum `params`, schema in INTERFACE.md. Parts 2 (scorer, gates, jobs) and 3 (frozen analysis) are
written against INTERFACE.md.
"""
