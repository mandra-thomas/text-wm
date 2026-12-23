"""Dummy subprocess for contract tests only. Does no inference."""
import json
import sys

if __name__ == "__main__":
    request = json.load(sys.stdin)
    if set(request) != {"prompt"} or not isinstance(request["prompt"], str):
        raise ValueError("expected only a prompt")
    print(json.dumps({"probability": 0.5}))
