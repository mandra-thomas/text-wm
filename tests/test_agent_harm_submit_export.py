"""D-AH7: sbatch splits --export at every comma, so an argument string passed inside --export=ALL,...,AH_ARGS="..."
is cut at its first comma (job 7633870 received only `--arms none` of an 18-arm list and none of the later flags).
Agent-harm submit scripts must set AH_* in the sbatch command's environment and pass a bare --export=ALL."""
import pathlib
import re
import subprocess

PACE = pathlib.Path(__file__).resolve().parents[1] / "pace"
SCRIPTS = sorted(PACE.glob("AH_*.sh"))


def test_scripts_found():
    assert {p.name for p in SCRIPTS} >= {"AH_submit_smoke.sh", "AH_submit_main.sh", "AH_stage2_auto.sh"}


def test_no_values_inside_export():
    bad = []
    for p in SCRIPTS:
        for n, line in enumerate(p.read_text().splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            if re.search(r"--export=ALL,", line):
                bad.append(f"{p.name}:{n}")
    assert not bad, bad


def test_env_prefix_survives_commas(tmp_path):
    # The replacement idiom: VAR="a,b" cmd sees the whole value.
    out = subprocess.run(["bash", "-c", 'AH_ARGS="--arms a,b,c --smoke" bash -c \'echo "$AH_ARGS"\''],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == "--arms a,b,c --smoke"
