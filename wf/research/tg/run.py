"""Train one TG run on the Qwen platform: DR3's runner (wf.research.dr3.run, unchanged) with TG's data module.

    python -m wf.research.tg.run --stage D --arm xp1 --seed 1401 --out DIR --base SNAP --probes P.jsonl --lr 3e-4 \
        [--roles neutral] [--n-train 2000] [--ckpt-fracs] [--no-keep-adapter]

Every argument is DR3's. The only change is the module DR3's runner reads its data from (wf.research.tg.data), which
adds the arms xp1, rp1_LR9 and rp1w_LR9 and leaves every DR3 arm as it was; for rp1w_LR9 the observation lines carry
inverse-propensity loss weights, which B's encoder (wf.research.house.run.encode) already supports."""
from __future__ import annotations

from wf.research.tg import data as TD


def install():
    """Point DR3's runner at TG's data module (DR3's runner looks up DD.<name> at call time). Returns the runner."""
    from wf.research.dr3 import run as R3
    R3.DD = TD
    return R3


def main(argv=None):
    return install().main(argv)


if __name__ == "__main__":
    main()
