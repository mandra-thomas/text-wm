"""Replay both unscored proposers on the five de-identified chain shapes.

Only depth and the starting shortest path are used to recover a game's shape.
No noun strings, model scores, or original game identifiers are needed.
"""
import csv
from collections import Counter
from pathlib import Path
from chain_check import check


def simulate(depth, first_missing, prerequisites):
    """Track consumed ingredients explicitly, independently of the state enumeration."""
    raw = [f"raw{i}" for i in range(depth + 1)]
    crafted = [f"tier{i}" for i in range(1, depth + 1)]
    recipe = {crafted[0]: {raw[0], raw[1]}}
    for i in range(1, depth):
        recipe[crafted[i]] = {crafted[i - 1], raw[i + 1]}
    inventory = {raw[0]} if first_missing else {raw[0], raw[1]}
    active = list(reversed(crafted)) + [x for x in reversed(raw) if x not in inventory]
    distance = {x: depth - i - 1 for i, x in enumerate(crafted)}
    distance.update({x: depth - max(0, i - 1) for i, x in enumerate(raw)})
    failed = set()
    for step in range(1, {2: 14, 3: 22, 4: 32}[depth] + 1):
        fresh = [x for x in active if x not in failed]
        if not fresh:
            raise ValueError("all candidates have failed since the last success")
        choice = max(fresh, key=distance.get) if prerequisites else fresh[0]
        ingredients = recipe.get(choice, set())
        if not ingredients <= inventory:
            failed.add(choice)
            continue
        inventory.difference_update(ingredients)
        inventory.add(choice)
        active.remove(choice)
        failed.clear()
        if crafted[-1] in inventory:
            return step
    raise ValueError("episode exceeded its interaction cap")


def main():
    shapes = Counter()
    with Path(__file__).with_name("paired.csv").open() as stream:
        for row in csv.DictReader(stream):
            depth = int(row["depth"])
            minimum = int(row["minimum"])
            missing = minimum == 2 * depth
            if depth == 2 and not missing:
                raise ValueError("unexpected depth-two inventory")
            _, low, high, _, _ = check(depth, missing)
            native = simulate(depth, missing, False)
            ordered = simulate(depth, missing, True)
            if (native != high or ordered != low or low != minimum or
                    native != int(row["native"]) or ordered != int(row["prerequisite"]) or
                    row["native_success"] != "1" or row["prerequisite_success"] != "1"):
                raise ValueError("simulated path disagrees with the paired record or path extrema")
            shapes[depth, minimum] += 1
    if sum(shapes.values()) != 60 or len(shapes) != 5:
        raise ValueError("unexpected panel")
    print("Paired games per (depth, minimum)", dict(sorted(shapes.items())))


if __name__ == "__main__":
    main()
