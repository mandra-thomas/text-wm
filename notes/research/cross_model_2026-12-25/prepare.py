"""Recover the exact public inputs used by the house and simulator analyses."""
from pathlib import Path
import io
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent
SIMULATOR = '053dfafcfa64937a86d2fa7d487545a8331ac057'
ARCHIVES = {
    'exp1': 'c8f6a0411ac8cea8fa233c3fc8818bb2651e8bca:notes/research/paperA_cpu/EXP1_raw/EXP1_inputs.tar.gz',
    'exp1b': '4a8510ef1f0be1a996f969eacdf0d889b70d838b:notes/research/paperA_cpu/EXP1b_raw_2026-12-23/EXP1b_Qwen.tar.gz',
}


def git_file(spec):
    return subprocess.check_output(['git', 'show', spec])


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def main():
    for path in ['wf/research/ds/models.py', 'wf/research/ds_pa/dep_env.py',
                 'wf/research/ds_pa/closed_loop_depdag.py', 'wf/research/natcons/weights.py',
                 'wf/research/natcons/weights_manifests/Qwen__Qwen3.5-9B.json',
                 'data/ds_pa/dscl_calib_v1.json']:
        save(ROOT / 'replay/d3' / path, git_file(f'{SIMULATOR}:{path}'))
    for study, spec in ARCHIVES.items():
        names = {'reply.jsonl', 'samples.jsonl'} if study == 'exp1' else {'scores.jsonl'}
        with tarfile.open(fileobj=io.BytesIO(git_file(spec)), mode='r:gz') as archive:
            for member in archive:
                p = Path(member.name)
                if (member.isfile() and len(p.parts) == 4 and p.parts[0] == 'scores'
                        and '..' not in p.parts and p.parts[2] == 'evaluation' and p.name in names):
                    save(ROOT / 'house/support' / study / p, archive.extractfile(member).read())


if __name__ == '__main__':
    main()
