"""Most tests call one run in isolation, so the dependency gate is switched on only where tested."""
import pytest


@pytest.fixture(autouse=True)
def _runs_may_be_called_alone(monkeypatch):
    monkeypatch.setenv("WF_MOCK_CONTINUE", "1")


@pytest.fixture(autouse=True)
def _ngc_budget_hermetic(request, monkeypatch):
    """NGC4666 tests never query a real scheduler (e.g. when run on the ICE login node): no sacct, no job id. Tests of
    the sacct path set NGC_SACCT to a fake script themselves."""
    if request.module.__name__.rsplit(".", 1)[-1].startswith("test_ngc_"):
        monkeypatch.setenv("NGC_SACCT", "/nonexistent/sacct")
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
        from wf.research.ngc import budget

        monkeypatch.setattr(budget, "SACCT_RETRY_DELAYS_S", (0.0, 0.0))  # retries without waiting (Major 1)


# TextCraft's recipe database (wf/textcraft/data/recipes_frozen.json) is Mojang game data and is not committed.
# In a clone without it, a TextCraft test that errors is skipped with the rebuild instruction instead of failing.
# With the file present nothing is skipped, and tests outside tests/test_textcraft_*.py are never affected.
import subprocess
from pathlib import Path

_RECIPES = Path(__file__).resolve().parents[1] / "wf" / "textcraft" / "data" / "recipes_frozen.json"


def _skip_if_recipes_missing(item, exc):
    if (not _RECIPES.exists() and Path(str(item.fspath)).name.startswith("test_textcraft_")
            and isinstance(exc, (FileNotFoundError, subprocess.CalledProcessError))):
        pytest.skip("TextCraft recipes not present: rebuild with `python -m wf.textcraft.freeze --fetch`")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    try:
        return (yield)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        _skip_if_recipes_missing(item, exc)
        raise


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        _skip_if_recipes_missing(item, exc)
        raise
