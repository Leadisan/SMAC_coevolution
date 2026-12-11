"""Reproduce only old development prefixes, then examine legal route projections and outcomes."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CHOICES = ROOT/'artifacts/return_choices_20261118'
ROUTES = ROOT/'artifacts/phase_return_20261118/routes'
sys.path[:0] = [str(CHOICES/'native'), str(ROUTES)]
from run import BranchMatch, Intervention, CONTRACT, CORE, NATIVE, read, read_rows, verify, file_hash, verify_replay
from route_metric import route_decision, prior

SPLITS = ('discovery','validation')

class Probe(Intervention):
    def __init__(self, fork=None):
        super().__init__()
        self.probe_fork=fork
    def act(self,obs,mask,rng,deterministic):
        action,logp,h=super().act(obs,mask,rng,deterministic)
        if self.probe_fork is None or self.match.steps+1!=self.probe_fork['step']:
            return action,logp,h
        owner=self.match.option[0]
        assert owner==self.probe_fork['owner']
        legal,stand,projections,lower,possible=prior.opportunities(self.match.payload,f'u{owner}')
        assert possible and lower and action not in lower and action==self.probe_fork['original']
        best=min(lower,key=lambda a:(projections[a],a))
        assert best==self.probe_fork['action'] and mask[best]
        return best,0.,h

def compact(row):
    keys=('step','invocation','owner','target','owner_cd','owner_hp_before','owner_hp_after','owner_alive_after','owner_action',
          'phase_prior_accepted_move','phase_eligible','option_end','bound_attack_reset','route')
    return {k:row[k] for k in keys if k in row}

def select_fork(rows):
    seen=set()
    for r in rows:
        if not r.get('route') or r['phase_prior_accepted_move'] or not r['route']['has_lower_route'] or r['invocation'] in seen:continue
        seen.add(r['invocation'])
        route=r['route']
        if not route['lower_move_accepted']:
            # Native development baseline had a legal stop or a legal move in another direction.
            ranked=sorted(route['lower_moves'],key=lambda a:(route['projected_exposure'][str(a)],a))
            return dict(step=r['step'],action=ranked[0],owner=r['owner'],original=r['owner_action'])
    return None

def run(split,scene,mode):
    assert split in SPLITS
    folder=CHOICES/'native'/split/f'scene-{scene:03}'/'reference'
    source=read(folder/'result.json')
    assert file_hash(folder/'trajectory.jsonl.gz')==source['trajectory_sha256']
    assert file_hash(folder/'episode.SC2Replay')==source['archive']['replay_sha256']
    ref=read_rows(folder)
    manifest=read(CHOICES/'scenes'/f'{split}_manifest.json')
    spec=manifest['episodes'][scene-1]
    base=HERE/'games'/split/f'scene-{scene:03}'
    base.mkdir(parents=True,exist_ok=True)
    dest=base/mode
    dest.mkdir(exist_ok=True)
    if (dest/'audit.json').exists():return
    first=None
    if mode=='counterfactual':
        first=read(base/'replay'/'audit.json')['first_missed_probe']
        if first is None:
            (dest/'audit.json').write_text(json.dumps(dict(skip='no qualifying missed first route')))
            return
    match=BranchMatch(spec,manifest['env_args'],dest,read(CONTRACT),Probe(first),plan='injured',rng_seed=spec['sc2_seed'])
    rows=[]
    checks=0
    try:
        assert match.initial_state_sha256==source['episode']['initial_state_sha256']
        while not match.done:
            before=match.payload
            row,_=match.step()
            r=ref[row['step']-1] if row['step']<=len(ref) else None
            if first is None or row['step']<first['step']:
                verify(row,r,(*CORE,'manager_before_sha256','execution','anchor'))
                checks+=1
            elif row['step']==first['step']:
                verify(row,r,('before_sha256','base_actions','masks','owner','target','elapsed','invocation','phase_prior_accepted_move','phase_eligible','parent_hidden_before_sha256','parent_hidden_after_sha256','manager_before_sha256'))
                owner=row['owner']
                assert [a for i,a in enumerate(row['actions']) if i!=owner]==[a for i,a in enumerate(r['actions']) if i!=owner]
                assert row['owner_action']==first['action']
            row['route']=route_decision(before,match.payload,row)
            rows.append(compact(row))
        archive=dest/'native.SC2Replay'
        episode=match.finish(archive)
        audit=verify_replay(archive,len(rows))
        if first is None:
            assert episode['outcome']==source['episode']['outcome'] and len(rows)==len(ref)
        path=dest/'routes.jsonl.gz'
        with gzip.open(path,'wt') as stream:
            for row in rows:stream.write(json.dumps(row,separators=(',',':'))+'\n')
        # Keys of projected directions land as strings in the persisted actor-evidence format.
        frozen=json.loads(json.dumps(rows))
        info=dict(scene=scene,split=split,mode=mode,verified_original_steps=checks,steps=len(rows),outcome=episode['outcome'],
                  verified_fork=first,initial_state_sha256=match.initial_state_sha256,source_trajectory_sha256=source['trajectory_sha256'],
                  archive=audit,route_sha256=file_hash(path),first_missed_probe=select_fork(frozen) if mode=='replay' else None)
        (dest/'audit.json').write_text(json.dumps(info,indent=2)+'\n')
    finally:match.close()

def pool(mode):
    jobs=[(split,scene) for split in SPLITS for scene in range(1,9 if split=='discovery' else 17)]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
             SC2PATH=str(ROOT/'StarCraftII'))
    def launch(arg):
        split,scene=arg
        dest=HERE/'games'/split/f'scene-{scene:03}'/mode
        dest.mkdir(exist_ok=True,parents=True)
        with (dest/'process.log').open('w') as stream:
            subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'one',split,str(scene),mode],check=True,
                           cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(max_workers=10) as pool:list(pool.map(launch,jobs))

if __name__=='__main__':
    if sys.argv[1]=='pool':pool(sys.argv[2])
    else:run(sys.argv[2],int(sys.argv[3]),sys.argv[4])
