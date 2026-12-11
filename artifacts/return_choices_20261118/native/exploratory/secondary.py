"""Post-primary descriptive single-fork comparison on the same 24 scenes."""
import sys
import json
import gzip
import os
import time
import subprocess
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from confirm import refdir,check_files,applies,MANIFEST
from run import BranchMatch,Intervention,CONTRACT,CORE,BEFORE,NATIVE,ROOT,read,read_rows,dump,verify,verify_replay,file_hash,measured

RULES={'wait':'only_bound','handoff':'rule_alternate_attack'}

def path(a,s,t):
    return HERE/a/f'scene-{s:03d}'/f'step-{t:03d}'

def one(a,s,t):
    p=path(a,s,t); q=refdir(s)
    reference=read_rows(q)
    original=reference[t-1]
    anchor=original['anchor']
    assert anchor and applies(RULES[a],anchor)
    conf=read(MANIFEST); sc=conf['episodes'][s-1]
    if (p/'result.json').is_file():
        assert check_files(p)['source_sha256']==file_hash(Path(__file__))
        return
    match=BranchMatch(sc,conf['env_args'],p,read(CONTRACT),Intervention(a,t),plan='injured',rng_seed=sc['sc2_seed'])
    assert match.initial_state_sha256==check_files(q)['episode']['initial_state_sha256']
    rows=[]
    try:
        while not match.done:
            r,_=match.step()
            rows.append(r)
            if r['step']<t:
                verify(r,reference[r['step']-1],tuple(set(CORE+BEFORE))+('native_outcome_after',))
            elif r['step']==t:
                verify(r,original,BEFORE)
                oi=anchor['owner']
                assert all(r['actions'][j]==original['actions'][j] for j in range(5) if j!=oi)
                expected=1 if a=='wait' else anchor['rule_action']
                assert r['execution']==a and r['owner_action']==expected!=original['owner_action']
                assert r['masks'][oi][expected] and r['native_submissions'][oi]=='accepted'
            elif r['owner'] is not None:
                if a=='handoff' and r['invocation']==anchor['invocation']:
                    assert r['execution']=='handoff' and r['owner_action']==r['owner_rule_action']
                else:
                    wanted=r['bound_target_action'] if r['phase_eligible'] else r['parent_owner_action']
                    assert r['owner_action']==wanted and r['execution'] in ('walker','immediate')
            assert all(i==r['owner'] or x==r['base_actions'][i] for i,x in enumerate(r['actions']))
        replay=p/'episode.SC2Replay'
        if replay.exists(): replay.rename(p/f'incomplete-{time.time_ns()}.SC2Replay')
        episode=match.finish(replay)
        assert episode['complete']
        archive=verify_replay(replay,len(rows))
        with gzip.open(p/'trajectory.jsonl.gz','wt') as f:
            for r in rows:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
        dump(p/'result.json',dict(source_sha256=file_hash(Path(__file__)),scope='post-primary exploratory',caps=match.caps,episode=episode,
                                  archive=archive,trajectory_sha256=file_hash(p/'trajectory.jsonl.gz'),fork=t,action=a,verified_prefix_steps=t-1))
    finally:match.close()

def pool():
    primary=HERE.parent/'confirmation'
    before={p.name:file_hash(p) for p in (primary/'summary.json',primary/'anchors.json',primary/'pairs.jsonl')}
    groups={a:[] for a in RULES}
    for s in range(1,25):
        for r in read_rows(refdir(s)):
            if r['anchor']:
                for a,c in RULES.items():
                    if applies(c,r['anchor']):groups[a].append(dict(scene=s,**r['anchor']))
    jobs=[(a,x['scene'],x['step']) for a,lst in groups.items() for x in lst]
    env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    print('post-primary', {a:len(l) for a,l in groups.items()},flush=True)
    def worker(job):
        a,s,t=job
        p=path(a,s,t);p.mkdir(exist_ok=True,parents=True)
        for n in range(2):
            log=p/f'process-{time.time_ns()}.log'
            with log.open('w') as stream:
                proc=subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'one',a,str(s),str(t)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if not proc.returncode:return
            if n or not any(x in log.read_text(errors='replace')[-4000:].lower() for x in ('websocket','connectionreset','timed out','port already')):raise RuntimeError(str(log))
    with ThreadPoolExecutor(max_workers=18) as ex:list(ex.map(worker,jobs))
    summary={}
    for a,anchors in groups.items():
        pairs=[];scenes={};counts=Counter()
        for anchor in anchors:
            s,t=anchor['scene'],anchor['step']
            ref=refdir(s);candidate=path(a,s,t)
            rows=read_rows(candidate)
            x=measured(read_rows(ref),check_files(ref),anchor); y=measured(rows,check_files(candidate),anchor)
            d=int(y['outcome']=='win')-int(x['outcome']=='win')
            c=scenes.setdefault(s,Counter())
            c['tested']+=1;c['gain']+=int(d==1);c['loss']+=int(d==-1)
            c['owner_hp_difference_sum']+=y['owner_hp_ratio_t4']-x['owner_hp_ratio_t4']
            pair=dict(scene=s,step=t,action=a,available=True,reference=x,candidate=y)
            if a=='handoff':
                sw=primary/f'scene-{s:03d}'/f'step-{t:03d}'/'switch'
                sw_result=check_files(sw)
                sw_rows=read_rows(sw)
                assert sw_rows[t-1]['actions']==rows[t-1]['actions']
                identical=len(rows)==len(sw_rows) and all(r['actions']==q['actions'] and r['before_sha256']==q['before_sha256'] for r,q in zip(rows,sw_rows))
                pair['same_full_trajectory_as_switch']=identical
                pair['switch_outcome']=sw_result['episode']['outcome']
                if identical:assert sw_result['episode']['outcome']==y['outcome']
                counts['same_full_trajectory_as_switch']+=identical
            pairs.append(pair);counts[x['outcome']+'->'+y['outcome']]+=1
        for c in scenes.values():c['mean_owner_hp_difference']=c['owner_hp_difference_sum']/c['tested']
        file=HERE/a/'pairs.jsonl'
        file.write_text(''.join(json.dumps(p,separators=(',',':'))+'\n' for p in pairs))
        summary[a]=dict(condition=RULES[a],tested=len(anchors),supported_scenes=len(scenes),by_scene=scenes,counts=counts,pairs_sha256=file_hash(file))
    assert before=={p.name:file_hash(p) for p in (primary/'summary.json',primary/'anchors.json',primary/'pairs.jsonl')}
    dump(HERE/'summary.json',dict(status='complete',scope='post-primary descriptive gates on same 24 confirmation reference histories',scenes=24,
                                  original_primary_hashes_unchanged=before,source_sha256=file_hash(Path(__file__)),arms=summary))
    print('done', {a:g['counts'] for a,g in summary.items()},flush=True)
if __name__=='__main__':
    if sys.argv[1]=='pool':pool()
    else:one(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
