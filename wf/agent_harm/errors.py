"""Exceptions with a defined meaning in the agent-harm loop (D-AH3)."""


class ContextOverflow(Exception):
    """A prompt longer than the model or server accepts: the episode stops and counts as a loss for that arm. Every
    other exception propagates, so the game is replayed (never recorded as a loss)."""
