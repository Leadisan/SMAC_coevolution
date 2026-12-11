"""Single-decision prospective test of one condition selected on the new development batch."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run import (BEFORE,CORE,STUDY,ROOT,HERE,BranchMatch,Intervention,NATIVE,CONTRACT,
                 dump,file_hash,read,read_rows,verify,verify_replay,measured)

OUTPUT=HERE/'confirmation'
FOLLOW=STUDY/'followup'
FREEZE=STUDY/'model/followup_frozen.json'
MANIFEST=FOLLOW/'confirmation_manifest.json'
sys.path.insert(0,str(FOLLOW))
from followup_choice import applies


def selection():
    model=read(FREEZE)
    assert model['status']=='frozen'
    if model['decision']=='retain':
        return 'switch','rule_alternate_attack','human_diagnostic'
    assert model['decision']=='test'
    pair=(model['action'],model['predicate'])
    assert pair in (('switch','rule_alternate_attack'),('wait','only_bound'))
    return pair[0],pair[1],'glm_frozen'


def refdir(scene):
    return FOLLOW/'games'/f'scene-{scene:03d}'/'reference'


def subdir(scene,step,action):
    return OUTPUT/f'scene-{scene:03d}'/f'step-{step:03d}'/action


def game(scene,step):
    action,condition,mode=selection()
    manifest=read(MANIFEST)
    sc=manifest['episodes'][scene-1]
    refp=refdir(scene)
    ref_result=read(refp/'result.json')
    reference=read_rows(refp)
    anchor=reference[step-1]['anchor']
    assert anchor and applies(condition,anchor)
    prefix=tuple(set(CORE+BEFORE))+('native_outcome_after',)
    p=subdir(scene,step,action)
    p.mkdir(exist_ok=True,parents=True)
    if (p/'result.json').is_file():
        assert read(p/'result.json')['source_sha256']==file_hash(Path(__file__))
        return
    m=BranchMatch(sc,manifest['env_args'],p,read(CONTRACT),Intervention(action,step),plan='injured',rng_seed=sc['sc2_seed'])
    assert m.initial_state_sha256==ref_result['episode']['initial_state_sha256']
    rows=[]
    try:
        while not m.done:
            row,_=m.step()
            rows.append(row)
            t=row['step']
            if t<step:
                verify(row,reference[t-1],prefix)
            elif t==step:
                verify(row,reference[t-1],BEFORE)
                owner=anchor['owner']
                others=[i for i in range(5) if i!=owner]
                assert all(row['actions'][i]==reference[t-1]['actions'][i] for i in others)
                expected=anchor['rule_action'] if action=='switch' else 1
                assert row['execution']==action and row['actions'][owner]==expected!=6+anchor['target']
                assert row['native_submissions'][owner]=='accepted' and row['masks'][owner][expected]
            elif row['owner'] is not None:
                expected=row['bound_target_action'] if row['phase_eligible'] else row['parent_owner_action']
                assert row['owner_action']==expected
            assert all(i==row['owner'] or act==row['base_actions'][i] for i,act in enumerate(row['actions']))
        path=p/'episode.SC2Replay'
        if path.exists():
            path.rename(p/f'incomplete-{time.time_ns()}.SC2Replay')
        episode=m.finish(path)
        assert episode['complete']
        archive=verify_replay(path,len(rows))
        with gzip.open(p/'trajectory.jsonl.gz','wt') as f:
            for r in rows:
                f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
        dump(p/'result.json',dict(scope=mode,source_sha256=file_hash(Path(__file__)),native_source_sha256=file_hash(HERE/'run.py'),
             recorded_freeze_sha256=file_hash(FREEZE),caps=m.caps,episode=episode,archive=archive,action=action,fork=step,
             trajectory_sha256=file_hash(p/'trajectory.jsonl.gz'),verified_prefix_steps=step-1,verified_fork_state=True))
    finally:
        m.close()


def check_files(p):
    data=read(p/'result.json')
    assert data['trajectory_sha256']==file_hash(p/'trajectory.jsonl.gz')
    assert data['archive']['replay_sha256']==file_hash(p/'episode.SC2Replay')
    return data


def run():
    action,condition,mode=selection()
    OUTPUT.mkdir(exist_ok=True)
    manifest=read(MANIFEST)
    assert len(manifest['episodes'])==24
    manifest_hash=file_hash(MANIFEST)
    anchors=[]
    games=[]; references=[]
    for scene,sc in enumerate(manifest['episodes'],1):
        p=refdir(scene)
        while not (p/'result.json').exists():time.sleep(1)
        result=check_files(p)
        assert result['episode']['scenario_sha256']==sc['sha256']
        rows=read_rows(p)
        all_anchors=[r['anchor'] for r in rows if r['anchor']]
        selected=[a for a in all_anchors if applies(condition,a)]
        anchors.extend([dict(scene=scene,**a) for a in selected])
        games.extend([(scene,a['step']) for a in selected])
        references.append(dict(scene=scene,sc2_seed=sc['sc2_seed'],outcome=result['episode']['outcome'],steps=len(rows),
                               opportunities=len(all_anchors),qualifying=len(selected),replay_sha256=result['archive']['replay_sha256']))
    record=dict(selection_scope=mode,action=action,predicate=condition,manifest_sha256=manifest_hash,
                frozen_sha256=file_hash(FREEZE),source_sha256=file_hash(Path(__file__)),native_source_sha256=file_hash(HERE/'run.py'),
                anchors=anchors,references=references)
    dump(OUTPUT/'anchors.json',record)
    print(mode,action,condition,len(anchors),len([r for r in references if r['qualifying']]),flush=True)
    env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def one(task):
        scene,step=task
        p=subdir(scene,step,action);p.mkdir(exist_ok=True,parents=True)
        for attempt in range(2):
            log=p/f'process-{time.time_ns()}.log'
            with log.open('w') as stream:
                proc=subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'one',str(scene),str(step)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if not proc.returncode:return
            if attempt or not any(w in log.read_text(errors='replace')[-4000:].lower() for w in ('websocket','connectionreset','timed out','port already')):
                raise RuntimeError(str(log))
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(one,games))
    pairs=[]; by_scene={}
    matched=0
    for a in anchors:
        scene=a['scene'];step=a['step']
        ref=refdir(scene);alternative=subdir(scene,step,action)
        native=check_files(alternative);baseline=check_files(ref)
        x=measured(read_rows(ref),baseline,a); y=measured(read_rows(alternative),native,a)
        assert x['action_at_fork']!=y['action_at_fork']
        assert x['owner_hp_ratio_t0']==y['owner_hp_ratio_t0'] and x['team_hp_ratio_t0']==y['team_hp_ratio_t0']
        assert x['enemy_team_hp_ratio_t0']==y['enemy_team_hp_ratio_t0']
        pairs.append(dict(scene=scene,step=step,action=action,available=True,reference=x,candidate=y))
        ve=int(y['outcome']=='win')-int(x['outcome']=='win')
        perf=by_scene.setdefault(scene,Counter())
        perf['anchors']+=1;perf['gain']+=ve>0;perf['loss']+=ve<0
        perf['same_win_score']+=ve==0;perf['net_win_forks']+=ve
        perf['sum_owner_hp_difference']+=y['owner_hp_ratio_t4']-x['owner_hp_ratio_t4']
        matched+=native['verified_prefix_steps']
    for counts in by_scene.values():
        counts['mean_owner_hp_difference']=counts['sum_owner_hp_difference']/counts['anchors']
    target=OUTPUT/'pairs.jsonl';tmp=target.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(o,separators=(',',':'))+'\n' for o in pairs));tmp.replace(target)
    dump(OUTPUT/'summary.json',dict(status='complete',selection_scope=mode,action=action,predicate=condition,
            scenes=len(references),scenes_with_any_opportunity=sum(r['opportunities']>0 for r in references),
            scenes_with_condition=len(by_scene),anchor_count_all=sum(r['opportunities'] for r in references),
            tested_branches=len(pairs),paired_prefix_steps=matched,by_scene=by_scene,
            source_sha256=file_hash(Path(__file__)),pairs_sha256=file_hash(target),
            freeze_sha256=file_hash(FREEZE),manifest_sha256=file_hash(MANIFEST),anchors_sha256=file_hash(OUTPUT/'anchors.json')))
    print('complete',mode,len(pairs),by_scene,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='pool':run()
    else:game(int(sys.argv[2]),int(sys.argv[3]))
