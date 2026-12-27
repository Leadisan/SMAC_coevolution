from pathlib import Path
import json
from paper_coev.config import ROOT
from paper_coev.coev_v9.stage1 import (sha, read, require, save_json, digest, MODEL, BASE_NEURAL_SKILLS_V9,
    default_neural_kbase_program_v9)
DIR=ROOT/'paper_coev/runs/bicoskill_v13_1m_s6100'
V11=DIR.parent/'bicoskill_v11_1m_s4100'
STARTS=tuple(range(6100,6900,100))
SLOTS={name:i for i,name in enumerate(BASE_NEURAL_SKILLS_V9)}
BASE=default_neural_kbase_program_v9()
def run_dir(s):
    require(s in STARTS,'unknown replicate')
    return DIR/'seeds'/f's{s}'
def exact(path,value):
    if path.exists():
        require(digest(read(path))==digest(value),'locked content changed '+str(path))
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix('.pending')
        with tmp.open('w') as fh:
            json.dump(value,fh,sort_keys=True,separators=(',',':'),allow_nan=False)
        tmp.replace(path)
