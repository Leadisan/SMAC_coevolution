"""Train once on pre-specified minimum numbers of independently reset native development openings, then test new openings."""
from data import *
import subprocess,time,sys
from collections import Counter
which=sys.argv[1];rootdir='lockbranches' if which=='lock' else 'macrobranches'
threshold=int(sys.argv[2]);minimum_cases=int(sys.argv[3]);loops=0
while True:
 pp=sorted((D/rootdir/'train').glob('*/*.json'));n=len(set(p.parent for p in pp))
 if n>=threshold and len(pp)>=minimum_cases:break
 time.sleep(10);loops+=1
 if loops>650:raise RuntimeError((n,len(pp),'native order windows incomplete'))
ml=str(D.parents[2]/'.venv-coevolution/bin/python');game=str(D.parents[2]/'SMAC_skills/sc2_skill_adapter/.venv/bin/python')
script='fit_lock.py' if which=='lock' else 'train_gate.py';subprocess.run([ml,script],check=True,cwd=D)
if which=='lock':arms=['lock_end_17','lock_end_43','lock_end_81','lock_sure_17','lock_one_17','lock_four_17','lock_fired_17']
else:arms=['gate_small_17','gate_small_43','gate_small_81','gate_safe_17']
cfg=dict(workers=4,batches=[['dev',['forecast',*arms],list(range(24,56))],['blinddev',[arms[0],arms[-1]],list(range(32))]])
(D/f'warm_{which}_validation.json').write_text(json.dumps(cfg));subprocess.run([game,'warmpool.py',f'warm_{which}_validation.json'],check=True,cwd=D)
