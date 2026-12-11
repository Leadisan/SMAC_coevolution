"""P1 mechanical upper-bound comparison: submit bound attack at every post-move eligible step."""
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parents[1]
sys.path[:0]=[str(STUDY/'evaluation'),str(STUDY/'learning'),str(STUDY/'routes'),str(STUDY/'model')]
from phase_runtime import PhaseMatch, PhasePolicy
from route_metric import route_decision
from evaluate import NATIVE, CONTRACT, verify_replay
from development_feedback import read_game, SEEDS, local_counts
from freeze_improve import digest
class ReturnRule(PhasePolicy):
    def act(self,obs,mask,rng,deterministic):
        assert deterministic
        original,logp,hidden=super().act(obs,mask,rng,deterministic=True)
        if self.last['eligible']:
            self.last.update(used=True,final_bound_probability=1.)
            return self.last['bound'],0.,hidden
        return original,logp,hidden

def generate(split,scene):
    if split=='fresh':
        assert json.loads((STUDY/'model/deploy/frozen.json').read_text())['status']=='frozen'
    manifest=json.loads((STUDY/'evaluation'/f'{split}_manifest.json').read_text())
    scenario=manifest['episodes'][scene-1]
    folder=HERE/'return_rule'/split/f'{scene:03d}'
    folder.mkdir(parents=True,exist_ok=True)
    source=digest(Path(__file__))
    if (folder/'result.json').exists():
        assert json.loads((folder/'result.json').read_text())['source_sha256']==source
        return
    rows=[]
    match=PhaseMatch(scenario,manifest['env_args'],folder,json.loads(CONTRACT.read_text()),ReturnRule(),plan='injured',rng_seed=scenario['sc2_seed'])
    try:
        while not match.done:
            before=match.payload
            row,_=match.step(deterministic=True)
            row['route']=route_decision(before,match.payload,row)
            if row['phase_eligible']:
                assert row['phase_used'] and row['owner_action']==row['bound_target_action']
            elif row['owner'] is not None:
                assert row['owner_action']==row['parent_owner_action']
            rows.append(row)
        archive=folder/'episode.SC2Replay'
        episode=match.finish(archive)
        archivecheck=verify_replay(archive,len(rows))
        counts=dict(local_counts(rows))
        traj=folder/'trajectory.jsonl.gz'
        with gzip.open(traj,'wt') as out:
            for r in rows:
                out.write(json.dumps(r,separators=(',',':'))+'\n')
        (folder/'result.json').write_text(json.dumps(dict(episode=episode,archive=archivecheck,scene=scene,counts=counts,
                                                          source_sha256=source,trajectory_sha256=digest(traj)),indent=2)+'\n')
    finally: match.close()

def pool(split):
    env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def one(scene):
        with (HERE/f'rule_{split}_{scene:03}.log').open('w') as log:
            subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'one',split,str(scene)],cwd=ROOT,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(one,range(1,9 if split=='development' else 17)))

def audit(split):
    import collections
    sequences={}
    group_counts=collections.Counter()
    pairs=collections.defaultdict(collections.Counter)
    for scene in range(1,9 if split=='development' else 17):
        p=HERE/'return_rule'/split/f'{scene:03}'
        result=json.loads((p/'result.json').read_text())
        assert result['trajectory_sha256']==digest(p/'trajectory.jsonl.gz') and result['archive']['replay_sha256']==digest(p/'episode.SC2Replay')
        with gzip.open(p/'trajectory.jsonl.gz','rt') as f:
            rule=[json.loads(l) for l in f]
        group_counts.update(result['counts'])
        win=result['episode']['outcome']=='win'
        sequences[scene]=int(win)
        for kind,seed in [('parent',172),*[(a,s) for a in ('control','revised') for s in SEEDS]]:
            name=f'injured_{kind}_{seed}'
            rows,outcome=read_game(split,name,scene)
            matched=True
            for fixed,other in zip(rule,rows):
                assert fixed['before_sha256']==other['before_sha256'] and fixed['masks']==other['masks']
                if fixed['actions']==other['actions']:continue
                assert fixed['phase_eligible'] and other['phase_eligible']
                assert fixed['parent_hidden_after_sha256']==other['parent_hidden_after_sha256']
                matched=False
                break
            if matched: assert len(rule)==len(rows) and win==(outcome=='win')
            paired=pairs[name]
            paired['identical_full_games']+=matched
            paired['rules_only_win']+=win and outcome!='win'
            paired['candidate_only_win']+=not win and outcome=='win'
    (HERE/f'{split}_return_rule.json').write_text(json.dumps(dict(split=split,rule_wins=sum(sequences.values()),outcomes=sequences,counts=group_counts,pairs=pairs),indent=2)+'\n')
if __name__=='__main__':
    action,split=sys.argv[1:3]
    if action=='one':generate(split,int(sys.argv[3]))
    elif action=='pool':pool(split)
    elif action=='audit':audit(split)
    else:raise ValueError(action)
