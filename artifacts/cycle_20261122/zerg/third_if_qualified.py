from data import *
import datetime,time,subprocess
from pathlib import Path
settings=read(D/'third_candidate_qualification.json');arms=settings['selection']
while True:
    if all(st(s,'forecast',a,0,48)['n']==48 for s in ('qualify3','qualify4') for a in arms):break
    time.sleep(10)
subprocess.run(['python3','third_gate_audit.py'],cwd=D,check=True)
g=read(D/'third_candidate_gate_audit.json')
if not g['passes']:
    print('gate not met, no third test launched',flush=True);raise SystemExit()
while not (D/'third_pack_parity.json').is_file():time.sleep(5)
def score(n):
    gs=g['candidate_results'][n];ds=[x['win']-x['old'] for x in gs];return (sum(ds),min(ds),-arms.index(n))
a=max(g['passes'],key=score);src=[*list((D/'frozen/r3').glob('*.py')),*list((D/'frozen/r3').glob('*.json')),D/'third_candidate_qualification.json',D/'third_candidate_gate_audit.json',D/'third_pack_parity.json',D/'lock_training.json',D/'confirm3.json',D/'warmpool.py',D/'cycle.py',*[O/n for n in ('forecast.py','lookahead.so','policy.py','tree1.json','coord.py','dispatch.py','candidate.py','run.py')]]
f=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selected=a,criterion=g['required'],tie_order='Combined net wins, lower of two panel net wins, then predeclared candidate order.',scenarios=[271120000,271121000,271122000],files={str(p.relative_to(D.parents[2])):hashlib.sha256(p.read_bytes()).hexdigest() for p in src})
(D/'freeze_third.json').write_text(json.dumps(f,indent=2));print(a,flush=True);cfg=dict(workers=10,batches=[['confirm3',['forecast','formal_r3'],list(range(300))]]);(D/'warm_confirm3.json').write_text(json.dumps(cfg))
game=D.parents[2]/'SMAC_skills/sc2_skill_adapter/.venv/bin/python';subprocess.run([str(game),'warmpool.py','warm_confirm3.json'],cwd=D,check=True)
