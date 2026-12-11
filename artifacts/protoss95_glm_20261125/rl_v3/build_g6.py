"""Compile only G-6 sources; no game launch, evaluation or training."""
import os
from pathlib import Path
import subprocess
from .paths import configure_runtime
configure_runtime()
ROOT=Path('/home/ubuntu/yunpan/RSI-STAR')
SOURCES=(ROOT/'artifacts/protoss95_glm_20261125/rl_v3/combat_v4.cpp',
         ROOT/'artifacts/tz90_20261129/terran/terran_fm_v2.cpp',ROOT/'artifacts/tz90_20261129/zerg/zerg_fm_v2.cpp')
def build():
    for source in SOURCES:
        cmd=['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-fPIC','-shared',str(source),'-o',str(source.with_suffix('.so'))]
        run=subprocess.run(cmd,text=True,capture_output=True,env=os.environ)
        print(' '.join(cmd));print(run.stdout+run.stderr,end='')
        if run.returncode:raise RuntimeError(f'compile failed: {source.name}')
        print('PASS: zero compiler warnings')
if __name__=='__main__':build()
