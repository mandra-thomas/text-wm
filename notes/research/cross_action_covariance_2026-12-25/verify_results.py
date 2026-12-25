"""Check archived sufficient statistics and frozen forecasts without target inputs."""
import json
from pathlib import Path
import sys

import numpy as np

root = Path(sys.argv[1])
metrics = json.loads((root/"analysis/metrics.json").read_text())
per_game = json.loads((root/"analysis/per_game.json").read_text())
lock = json.loads((root/"forecast.json").read_text())
assert len(lock["ids"]) == len(set(lock["ids"])) == 552
assert len(lock["roster"]["calibration"]) == 18
assert len(lock["roster"]["learner"]) == 42
assert len(per_game["games"]) == 81
assert set(lock["learner_components"]) == set(lock["roster"]["learner"])
assert set(per_game["games"]).isdisjoint(lock["learner_components"])
for model, pairs in metrics["models"].items():
    for pair, record in pairs.items():
        for arm, g in lock["models"][model][pair]["geometry"].items():
            arr = np.asarray(g)
            assert arr.shape == (552, 10) and np.isfinite(arr).all()
            assert (arr >= 0).all() and (arr <= 1).all()
            np.testing.assert_allclose(arr[:, :5].sum(1), 1.)
        matrices = np.asarray(lock["models"][model][pair]["covariance"])
        np.testing.assert_allclose(matrices[0].diagonal(), matrices[1].diagonal(), atol=1e-12)
        np.testing.assert_allclose(matrices[0].diagonal(), matrices[2].diagonal(), atol=1e-12)
        assert np.linalg.eigvalsh(matrices).min() >= -1e-10
        stats = per_game["models"][model][pair]
        for game, n in zip(per_game["games"], stats["switch/observed"]["n"], strict=True):
            assert isinstance(game, str) and n > 0
        for name in ("worse", "better", "switch", "equal_cost_switch"):
            raw_count = sum(stats[name+"/observed"]["sum"])
            assert raw_count == record["counts"][name]["menus"]
            assert sum(np.array(stats[name+"/observed"]["sum"]) > 0) == record["counts"][name]["games"]
        assert record["counts"]["switch"]["menus"] == sum(record["counts"][v]["menus"]
                                                          for v in ("worse", "better", "equal_cost_switch"))
        for endpoint in ("worse", "better", "cost"):
            for method, loss in record["losses"][endpoint].items():
                data = stats[f"{endpoint}/{method}/loss"]
                point = np.mean(np.array(data["sum"])/data["n"])
                np.testing.assert_allclose(point, loss["mse" if endpoint == "cost" else "brier"]["estimate"])
            if "matched" in record["gains"][endpoint]:
                losses = record["losses"][endpoint]
                field = "mse" if endpoint == "cost" else "brier"
                diff = losses["independent"][field]["estimate"]-losses["covariance"][field]["estimate"]
                np.testing.assert_allclose(diff, record["gains"][endpoint]["matched"]["estimate"], atol=1e-14)
print("Counts, identity, probability normalization, marginal variances and per-game loss arithmetic verified.")
print(f"Parent reported history counts: {lock['evaluation_history_counts']}")
