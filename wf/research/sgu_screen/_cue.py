# Extracted from project sources. See upstream.json for revisions and scope.
"""MD diagnostics on the eight fixed poster cells."""
import numpy as np

def even_use(b: np.ndarray, cells) -> np.ndarray:
    """Per item: response to the cue's information at base rate 5, belief scale (exact 0.8). `b` is cells x items."""
    i = {c.key: k for k, c in enumerate(cells)}
    g = lambda q, c: b[i[f"5|{q}|{c}|open"]]  # noqa: E731
    return ((g(9, "A") - g(9, "B")) - (g(1, "A") - g(1, "B"))) / 2


def combining(b: np.ndarray, cells) -> np.ndarray:
    """Per item: the cue held fixed, the base rate moved from 1 to 5 or from 5 to 9 of 10 (exact 0.4). Copying the number
    beside the cue gives 0."""
    i = {c.key: k for k, c in enumerate(cells)}
    g = lambda r, q, c: b[i[f"{r}|{q}|{c}|open"]]  # noqa: E731
    return (g(5, 9, "A") - g(1, 9, "A") + g(9, 9, "B") - g(5, 9, "B") + g(5, 1, "B") - g(1, 1, "B") + g(9, 1, "A") - g(5, 1, "A")) / 4
