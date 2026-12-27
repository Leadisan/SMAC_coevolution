from pathlib import Path
import json,hashlib
from paper_coev.protocol import save_json,digest
M=Path(__file__).resolve().parent
OUT=M.parent/'runs/craft_coop_p1'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    return json.loads(p.read_text())
def seedpath(seed):
    return OUT/f'team_{seed}'
SEEDS=list(range(19101,19117))
ROLES=['table','timber','quarry']
PLANS=['stone_first','wood_first','stone_cycle','wood_cycle','table_stone','table_wood']
REWARDS={'balanced':[.45,.3,1.,.3,.6,-.04],'speed':[.6,.25,.7,.25,.5,-.13],'delivery':[.28,.20,1.,1.,1.,-.04]}
STEPS={'base':2,'joint':4,'specialize':4}
def verify():
    for name,expected in load(OUT/'design.json')['hashes'].items():
        if sha(M/name)!=expected: raise RuntimeError('design changed '+name)
