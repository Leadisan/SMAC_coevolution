from pathlib import Path
from paper_coev.config import ROOT
from paper_coev.coev_v9.stage1 import (sha, read, require, save_json, digest, MODEL, BASE_NEURAL_SKILLS_V9,
    default_neural_kbase_program_v9)
DIR=ROOT/'paper_coev/runs/bicoskill_v11_1m_s4100'
V8=DIR.parent/'bicoskill_v8_1m_s2000'
STARTS=tuple(range(4100,4900,100))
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
        save_json(tmp,value)
        tmp.replace(path)
