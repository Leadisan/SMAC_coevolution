"""Serial orchestration; execution semantics remain frozen in study.py."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--stage', choices=['smoke', 'development', 'confirmation'], required=True)
    a = p.parse_args()
    study = a.study.resolve()
    logs = study / 'logs'
    logs.mkdir(exist_ok=True)
    arms = {'smoke': ['plain', 'A', 'B'], 'development': ['A', 'B'],
            'confirmation': ['A', 'B', 'C']}[a.stage]
    for arm in arms:
        output = study / a.stage / arm
        if output.exists():
            summary = json.loads((output / 'summary.json').read_text())
            if summary['status'] != 'complete':
                raise RuntimeError('Cannot silently retry partial run: ' + str(output))
            print('EXISTING_COMPLETE ' + a.stage + '/' + arm, flush=True)
            continue
        start = time.monotonic()
        print('START ' + a.stage + '/' + arm, flush=True)
        with (logs / (a.stage + '_' + arm + '.log')).open('x') as log:
            result = subprocess.run([sys.executable, '-u', '-m', 'hierarchical_coevolution.study',
                'run', '--study', str(study), '--split', a.stage, '--arm', arm],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f'END {a.stage}/{arm} exit={result.returncode} seconds={time.monotonic()-start:.1f}', flush=True)
        if result.returncode:
            raise RuntimeError('Run failed; inspect ' + str(logs))
    def audit(labels, filename, identity=False):
        cmd = [sys.executable, '-m', 'hierarchical_coevolution.audit']
        for label in labels:
            cmd += ['--runs', label + '=' + str(study / a.stage / label)]
        cmd += ['--output', str(study / filename)]
        if identity:
            cmd += ['--identity']
        subprocess.run(cmd, cwd=ROOT, check=True)
    if a.stage == 'smoke':
        audit(['plain', 'A'], 'smoke_identity.json', True)
        audit(['A', 'B'], 'smoke_audit.json')
    else:
        audit(arms, a.stage + '_audit.json')


if __name__ == '__main__':
    main()
