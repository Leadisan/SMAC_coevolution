"""Paired native confirmation games under one frozen repeated exception."""
import gzip
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY/'native'))
from run import (BEFORE,CORE,CONTRACT,NATIVE,ROOT,BranchMatch,Intervention,dump,file_hash,
                 read,read_rows,verify,verify_replay,validate_manifest)
from followup_choice import choose as choose_exception

def arm_path(scene,arm):
    return HERE/'games'/f'scene-{scene:03d}'/arm

def selected(arm):
    if arm=='reference': return None,None
    d=read(STUDY/'model/followup_frozen.json')
    assert d['status']=='frozen'
    if arm=='candidate':
        assert d['decision']=='test'
        return d['action'],d['predicate']
    assert d['decision']=='retain' and arm in ('challenge_switch','challenge_wait')
    return ('switch','rule_alternate_attack') if arm=='challenge_switch' else ('wait','only_bound')

def sources(arm):
    required=[STUDY/'native/run.py',HERE/'followup_choice.py',HERE/'games.py',HERE/'confirmation_manifest.json',HERE/'split_freeze.json']
    if arm!='reference': required.append(STUDY/'model/followup_frozen.json')
    return {str(p.relative_to(STUDY)):file_hash(p) for p in required}

def game(scene,arm):
    action,predicate=selected(arm)
    manifest=read(HERE/'confirmation_manifest.json')
    validate_manifest(manifest)
    assert file_hash(HERE/'confirmation_manifest.json')==read(HERE/'split_freeze.json')['confirmation_file_sha256']
    record=manifest['episodes'][scene-1]
    out=arm_path(scene,arm)
    if (out/'result.json').exists():
        assert read(out/'result.json')['sources']==sources(arm)
        return
    triggers=[]
    def select(facts):
        if not action:return 'immediate'
        command=choose_exception(action,predicate,facts)
        if command!='immediate':
            triggers.append(dict(step=facts['step'],invocation=facts['invocation'],owner=facts['owner'],target=facts['target'],
                                rule_action=facts['rule_action'],alternate_action=facts['alternate_action']))
        return command
    rows=[]
    model=Intervention(selector=select)
    match=BranchMatch(record,manifest['env_args'],out,read(CONTRACT),model,plan='injured',rng_seed=record['sc2_seed'])
    first=None
    ref=None
    ref_episode=None
    if arm!='reference':
        refpath=arm_path(scene,'reference')
        prior=read(refpath/'result.json')
        assert file_hash(refpath/'trajectory.jsonl.gz')==prior['trajectory_sha256']
        ref_episode=prior['episode']
        ref=read_rows(refpath)
        assert ref_episode['initial_state_sha256']==match.initial_state_sha256
    try:
        while not match.done:
            row,_=match.step()
            rows.append(row)
            if row['execution'] in ('wait','switch','handoff'):
                assert row['execution']==action and triggers[-1]['step']==row['step'] and row['native_submissions'][row['owner']]=='accepted'
            if ref is not None and first is None:
                old=ref[row['step']-1]
                verify(row,old,BEFORE)
                if row['actions']==old['actions']:
                    verify(row,old,CORE+('native_outcome_after',))
                else:
                    assert row['anchor'] and row['execution']==action and row['owner_action']!=old['owner_action']
                    assert all(row['actions'][j]==old['actions'][j] for j in range(5) if j!=row['owner'])
                    first=dict(step=row['step'],invocation=row['invocation'],owner=row['owner'],target=row['target'],
                               reference_action=old['owner_action'],candidate_action=row['owner_action'],
                               state_sha256=row['before_sha256'],hidden_sha256=row['parent_hidden_after_sha256'],
                               manager_sha256=row['manager_before_sha256'],mask=row['masks'][row['owner']])
        replay=out/'episode.SC2Replay'
        if replay.exists():replay.rename(out/f'incomplete-{time.time_ns()}.SC2Replay')
        episode=match.finish(replay)
        archive=verify_replay(replay,len(rows))
        assert episode['complete'] and episode['scenario_sha256']==record['sha256']
        if ref is not None and first is None:
            assert len(rows)==len(ref) and episode['outcome']==ref_episode['outcome']
        assert len(triggers)==len({x['invocation'] for x in triggers})
        trajectory=out/'trajectory.jsonl.gz'
        with gzip.open(trajectory,'wt') as stream:
            for row in rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        dump(out/'result.json',dict(episode=episode,archive=archive,caps=match.caps,scene=scene,action=arm,
            fork=None,replay_verified=True,sources=sources(arm),source_sha256=file_hash(HERE/'games.py'),
            trajectory_sha256=file_hash(trajectory),anchored_calls=sum(bool(r['anchor']) for r in rows),
            first_joint_difference=first,executions=triggers,candidate_action=action,candidate_predicate=predicate))
    finally: match.close()

def pool(arm):
    selected(arm)
    env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def one(s):
        out=arm_path(s,arm)
        out.mkdir(parents=True,exist_ok=True)
        for attempt in range(2):
            log=out/f'process-{time.time_ns()}.log'
            with log.open('x') as stream:
                r=subprocess.run([str(NATIVE),str(HERE/'games.py'),'one',arm,str(s)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if not r.returncode: return
            tail=log.read_text(errors='replace')[-4200:].lower()
            if attempt or not any(x in tail for x in ('websocket','connectionreset','port already','timed out')):
                raise RuntimeError(str(log))
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(one,range(1,25)))
if __name__=='__main__':
    mode,arm=sys.argv[1:3]
    if mode=='one':game(int(sys.argv[3]),arm)
    elif mode=='pool':pool(arm)
    else:raise ValueError(mode)
