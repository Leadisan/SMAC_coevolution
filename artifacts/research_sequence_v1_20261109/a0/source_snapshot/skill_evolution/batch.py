"""Serial real-game pilot stages, with separate complete logs and no fallback."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

PILOT = Path(__file__).with_name('pilot.py')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', required=True, type=Path)
    p.add_argument('--stage', required=True, choices=('smoke','development','holdout'))
    a = p.parse_args()
    study = a.study.resolve()
    stage = a.stage
    logs = study / 'logs'
    logs.mkdir(exist_ok=True)
    def call(name, arguments, game=False):
        if game:
            check = subprocess.run(['pgrep', '-x', 'SC2_x64'], capture_output=True, text=True)
            if check.returncode == 0:
                raise RuntimeError('An SC2 instance already exists; do not mix concurrent experiments')
            if check.returncode != 1:
                raise RuntimeError(check.stderr)
        print(f'START {name}', flush=True)
        started = time.monotonic()
        with (logs / (name + '.log')).open('x') as log:
            result = subprocess.run([sys.executable, '-u', str(PILOT), *arguments],
                                    stdout=log, stderr=subprocess.STDOUT)
        print(f'END {name} exit={result.returncode} seconds={time.monotonic()-started:.1f}', flush=True)
        if result.returncode:
            raise RuntimeError(f'{name} failed; inspect {logs / (name + ".log")}')
    modes = {'smoke': ['plain','base','candidate'], 'development': ['base','candidate'],
             'holdout': ['base','model']}[stage]
    if stage == 'development':
        audit = json.loads((study/'smoke_identity.json').read_text())
        assert audit['identity'] and audit['status'] == 'complete'
    if stage == 'holdout':
        assert (study/'model/model.json').exists()
    for mode in modes:
        extra = ['--model', str(study/'model/model.json')] if mode == 'model' else []
        call(stage+'_'+mode, ['run','--study',str(study),'--split',stage,'--mode',mode,
                              '--output',str(study/stage/mode), *extra], game=True)
    if stage == 'smoke':
        call('smoke_identity', ['compare','--base',str(study/'smoke/plain'),'--other',str(study/'smoke/base'),
                               '--identity','--output',str(study/'smoke_identity.json')])
    other = 'model' if stage == 'holdout' else 'candidate'
    call(stage+'_comparison', ['compare','--base',str(study/stage/'base'),
                              '--other',str(study/stage/other),'--output',str(study/(stage+'_comparison.json'))])
    if stage == 'development':
        call('fit', ['fit','--study',str(study),'--comparison',str(study/'development_comparison.json')])
    print(f'STAGE COMPLETE {stage}', flush=True)


if __name__ == '__main__':
    main()
