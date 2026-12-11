"""Apply a frozen GLM alternative at most once per invocation on 16 prospectively fixed games."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import os
import random
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path[:0] = [str(STUDY/'native'), str(STUDY/'analysis')]
from run import BEFORE, CORE, CONTRACT, NATIVE, ROOT, BranchMatch, Intervention, dump, file_hash, folder, read, read_rows, verify, verify_replay
from menu import ACTIONS, PREDICATES, matches
from bridge.scenarios import validate_manifest

GLM = STUDY/'model/frozen.json'
N = 16
def source_inputs():
    files = (STUDY/'native/run.py',STUDY/'analysis/menu.py',Path(__file__),HERE/'validation_manifest.json',GLM)
    return {str(p.relative_to(STUDY)):file_hash(p) for p in files}

def decision():
    record = read(GLM)
    assert record['status']=='frozen' and record['decision'] in ('retain','test')
    if record['decision']=='test':
        assert record['action'] in ACTIONS and record['predicate'] in PREDICATES
    return record

def check_reference(scene):
    path=folder('validation',scene)
    result=read(path/'result.json')
    assert result['replay_verified'] and result['episode']['complete']
    assert file_hash(path/'episode.SC2Replay')==result['episode']['replay_sha256']==result['archive']['replay_sha256']
    assert file_hash(path/'trajectory.jsonl.gz')==result['trajectory_sha256']
    return result

def one(scene):
    record=decision()
    assert record['decision']=='test'
    manifest=read(HERE/'validation_manifest.json')
    assert file_hash(HERE/'validation_manifest.json')==read(HERE/'freeze.json')['validation_file_sha256']
    validate_manifest(manifest)
    scenario=manifest['episodes'][scene-1]
    out=HERE/'deployed'/f'scene-{scene:03d}'
    result_path=out/'result.json'
    if result_path.exists():
        assert source_inputs()==read(result_path)['sources']
        return
    reference=check_reference(scene)
    ref_rows=read_rows(folder('validation',scene))
    counts=Counter()
    interventions=[]
    def choose(anchor):
        counts['opportunities']+=1
        if not matches(record['predicate'],anchor):
            return 'immediate'
        counts['trigger_matched']+=1
        if record['action']=='switch' and anchor['alternate_action'] is None:
            counts['unavailable']+=1
            return 'immediate'
        counts['applied']+=1
        interventions.append(dict(step=anchor['step'],invocation=anchor['invocation'],owner=anchor['owner'],
                                  target=anchor['target'],rule_action=anchor['rule_action'],alternate_action=anchor['alternate_action']))
        return record['action']
    policy=Intervention(selector=choose)
    match=BranchMatch(scenario,manifest['env_args'],out,read(CONTRACT),policy,plan='injured',rng_seed=scenario['sc2_seed'])
    rows=[]
    first=None
    try:
        assert match.initial_state_sha256==reference['episode']['initial_state_sha256']
        while not match.done:
            row,_=match.step()
            rows.append(row)
            owner=row['owner']
            if owner is not None and row['execution'] in ACTIONS:
                counts['alternative_control_steps']+=1
                assert row['native_submissions'][owner]=='accepted'
                if row['execution']=='handoff':
                    assert row['owner_action']==row['owner_rule_action']
                elif row['execution']=='wait':
                    assert row['owner_action']==1
                else:
                    assert row['owner_action']==row['anchor']['alternate_action']
            if first is None:
                assert row['step']<=len(ref_rows)
                old=ref_rows[row['step']-1]
                verify(row,old,BEFORE)
                if row['actions']==old['actions']:
                    verify(row,old,CORE+('native_outcome_after',))
                else:
                    assert owner is not None and row['execution']==record['action']
                    assert any(x['invocation']==row['invocation'] for x in interventions)
                    assert all(row['actions'][j]==old['actions'][j] for j in range(len(row['actions'])) if j!=owner)
                    first=dict(step=row['step'],invocation=row['invocation'],owner=owner,target=row['target'],
                               source=record['action'],reference_action=old['owner_action'],actual_action=row['owner_action'],
                               state=row['before_sha256'],hidden=row['parent_hidden_after_sha256'],manager=row['manager_before_sha256'])
        archive=out/'episode.SC2Replay'
        if archive.exists():
            archive.rename(out/f'incomplete-{time.time_ns()}.SC2Replay')
        episode=match.finish(archive)
        checked=verify_replay(archive,len(rows))
        assert episode['complete'] and episode['scenario_sha256']==reference['episode']['scenario_sha256']
        if first is None:
            assert len(rows)==len(ref_rows) and episode['outcome']==reference['episode']['outcome']
        assert counts['applied']==len({x['invocation'] for x in interventions})
        trajectory=out/'trajectory.jsonl.gz'
        with gzip.open(trajectory,'wt') as stream:
            for row in rows:
                stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        dump(result_path,dict(scene=scene,episode=episode,reference_outcome=reference['episode']['outcome'],
                              reference_result_sha256=file_hash(folder('validation',scene)/'result.json'),archive=checked,
                              trajectory_sha256=file_hash(trajectory),counts=dict(counts),interventions=interventions,
                              first_joint_action_difference=first,sources=source_inputs()))
    finally:
        match.close()

def pool():
    assert decision()['decision']=='test'
    env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def run_scene(scene):
        path=HERE/'deployed'/f'scene-{scene:03d}'
        path.mkdir(parents=True,exist_ok=True)
        for attempt in range(2):
            log=path/f'process-{time.time_ns()}.log'
            with log.open('x') as stream:
                result=subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'one',str(scene)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode==0:
                return
            if attempt or not any(x in log.read_text(errors='replace')[-4000:].lower() for x in ('websocket','connectionreset','timed out','port already')):
                raise RuntimeError(str(log))
    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(run_scene,range(1,N+1)))

def audit():
    record=decision()
    baseline={}
    all_stats=Counter()
    results=[]
    for i in range(1,N+1):
        episode=check_reference(i)['episode']
        baseline[i]=episode['outcome']
        if record['decision']=='retain':
            continue
        p=HERE/'deployed'/f'scene-{i:03d}'
        data=read(p/'result.json')
        assert data['sources']==source_inputs() and file_hash(p/'trajectory.jsonl.gz')==data['trajectory_sha256']
        assert file_hash(p/'episode.SC2Replay')==data['archive']['replay_sha256']
        assert data['reference_outcome']==baseline[i]
        results.append(dict(scene=i,baseline=baseline[i],candidate=data['episode']['outcome'],opportunities=data['counts'].get('opportunities',0),
                            applied=data['counts'].get('applied',0),first_joint_difference=data['first_joint_action_difference']))
        all_stats.update(data['counts'])
    summary=dict(status='complete',frozen_decision=record['decision'],action=record['action'],predicate=record['predicate'],
                 baseline_outcomes=baseline,baseline_wins=sum(x=='win' for x in baseline.values()),independent_development_scenes=N,
                 extra_candidate_games=len(results),counts=all_stats,results=results,source_sha256=source_inputs(),
                 deployment='Always immediate if decision=retain. Otherwise the selected exception may be applied once at the first eligible decision of every invocation.')
    if results:
        changes=[int(r['candidate']=='win')-int(r['baseline']=='win') for r in results]
        rng=random.Random(51201)
        replicates=sorted(sum(rng.choices(changes,k=N))/N for _ in range(20000))
        summary.update(candidate_wins=sum(r['candidate']=='win' for r in results),
                       candidate_gains=changes.count(1),candidate_losses=changes.count(-1),ties=changes.count(0),
                       no_opportunity_scenes=sum(r['opportunities']==0 for r in results),
                       no_application_scenes=sum(r['applied']==0 for r in results),
                       changed_joint_action_scenes=sum(r['first_joint_difference'] is not None for r in results),
                       win_rate_difference=sum(changes)/N,scene_bootstrap_95=[replicates[500],replicates[19499]])
    dump(HERE/'deployment_results.json',summary)
    print({k:v for k,v in summary.items() if k not in ('source_sha256','results','baseline_outcomes')},flush=True)

if __name__=='__main__':
    if sys.argv[1]=='one':
        one(int(sys.argv[2]))
    elif sys.argv[1]=='evaluate':
        if decision()['decision']=='test':
            pool()
        audit()
    else:
        raise ValueError(sys.argv[1])
