"""Use every evaluated head's actual runtime on exactly the frozen reference walker's inputs."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parents[1]
sys.path[:0]=[str(STUDY/'evaluation'),str(STUDY/'learning')]
from evaluate import CONTRACT, NATIVE, memory_key, prior
from route_runtime import RouteMatch,RoutePolicy
from joint_outcomes import fetch,read,sha,SEEDS

class Capture(RoutePolicy):
    def act(self,obs,mask,rng,deterministic):
        action,lp,h=super().act(obs,mask,rng,deterministic)
        self.capture=dict(obs=obs.tolist(),pre_h=h.tolist(),mask=mask.astype(int).tolist(),
             target=self.target,cd=self.cd,move_prior=self.prior_accepted_move,route=self.route_inputs) if self.last['route_eligible'] else None
        return action,lp,h

def collect(split,scene):
    if split=='fresh':assert read(STUDY/'model/deploy/frozen.json')['status']=='frozen'
    table=read(STUDY/'evaluation'/f'{split}_manifest.json')
    base,win=fetch(split,'injured_parent_172',scene)
    cap=Capture()
    dst=HERE/'common_states'/split
    dst.mkdir(exist_ok=True,parents=True)
    out=[]
    seen=set()
    key_fields=('before_sha256','actions','masks','phase_eligible','route_eligible','owner','invocation','target','option_end','reward_env','parent_hidden_before_sha256','parent_hidden_after_sha256','route')
    with tempfile.TemporaryDirectory(dir=dst) as tmp:
        spec=table['episodes'][scene-1]
        match=RouteMatch(spec,table['env_args'],tmp,read(CONTRACT),cap,plan='injured',rng_seed=spec['sc2_seed'])
        try:
            for compared in base:
                assert compared['manager_sha256']==memory_key(match.manager)
                row,_=match.step()
                for k in key_fields:
                    # projected count dictionary is native int -> serialized string
                    assert json.loads(json.dumps(row.get(k)))==compared.get(k),(scene,row['step'],k)
                if row['route_eligible'] and row['invocation'] not in seen:
                    seen.add(row['invocation'])
                    out.append(dict(step=row['step'],id=row['invocation'],parent_action=row['owner_action'],hidden=row['parent_hidden_after_sha256'],**cap.capture))
            assert match.done and len(base)==match.steps
        finally:match.close()
    file=dst/f'{scene:03d}.json.gz'
    with gzip.open(file,'wt') as f:
        json.dump(dict(scene=scene,win=win,verified_game_steps=len(base),anchors=out),f,separators=(',',':'))

def pool(split):
    n=len(read(STUDY/'evaluation'/f'{split}_manifest.json')['episodes'])
    env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    logs=HERE/'common_states'/split
    logs.mkdir(exist_ok=True,parents=True)
    def worker(scene):
        with (logs/f'{scene:03}.log').open('w') as log:
            subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'collect',split,str(scene)],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=8) as executor:list(executor.map(worker,range(1,n+1)))

def score(split):
    files=sorted((HERE/'common_states'/split).glob('*.json.gz'))
    assert len(files)==len(read(STUDY/'evaluation'/f'{split}_manifest.json')['episodes'])
    models={'parent':RoutePolicy.parent(),'human':RoutePolicy.heuristic()}
    for kind in ('control','revised'):
        for seed in SEEDS:
            models[f'{kind}_{seed}']=RoutePolicy.load(STUDY/'learning'/kind/f'seed-{seed}'/'policy.json')
    actions=Counter();selection=Counter();old_right=Counter();old_miss=Counter();identical_human=Counter()
    items=[]; steps=0
    rng=np.random.default_rng(0)
    for file in files:
        with gzip.open(file,'rt') as f:game=json.load(f)
        steps+=game['verified_game_steps']
        for a in game['anchors']:
            pred={int(k):v for k,v in a['route']['projected_exposure'].items()}
            lower=a['route']['lower_moves']
            assert not a['move_prior'] and a['cd']>8 and lower
            chosen={}
            for name,policy in models.items():
                policy.base.hidden=np.array(a['pre_h'],dtype=np.float32)
                policy.route_inputs=dict(lower_moves=lower,projected_exposure=pred)
                policy.target=a['target'];policy.cd=a['cd'];policy.prior_accepted_move=a['move_prior']
                action,_,_=policy.act(np.array(a['obs'],np.float32),np.array(a['mask'],bool),rng,True)
                assert policy.last['route_eligible'] and policy.last['hidden_after_sha256']==a['hidden']
                if name=='parent':assert action==a['parent_action']
                chosen[name]=action
            for name,ac in chosen.items():
                actions[name]+=1
                selection[name]+=int(ac in lower)
                (old_right if chosen['parent'] in lower else old_miss)[name]+=int(ac in lower)
                identical_human[name]+=int(ac==chosen['human'])
            items.append(dict(scene=game['scene'],step=a['step'],invocation=a['id'],lower=lower,choices=chosen))
    result=dict(split=split,scope='P1 first strict route opportunity per invocation on identical observed parent trajectories. Shadow choices make no claim about their unexecuted local/terminal outcomes.',
       native_decisions_verified=steps,opportunities=len(items),selected_lower=selection,correct_on_parent_correct=old_right,
       correct_on_parent_miss=old_miss,identical_to_hand_rule=identical_human,opportunity_choices=items)
    (HERE/f'{split}_common_state_choices.json').write_text(json.dumps(result,indent=2)+'\n')
    print(split,'first_state_choices',len(items),dict(selection))
if __name__=='__main__':
    op,split=sys.argv[1:3]
    if op=='pool':pool(split)
    elif op=='score':score(split)
    else:collect(split,int(sys.argv[3]))
