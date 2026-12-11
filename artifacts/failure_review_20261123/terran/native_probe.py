"""Replay archived scenarios from their opening, with one single-step action replacement."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

from census import ART, CYCLE, HERE, NIGHT, dump, frames, read
sys.path.insert(0, str(CYCLE))
import run as native
import action_branch
sys.path.insert(0, str(NIGHT))
from attribution import reusable_engine
PROBE = HERE/'probe'
native.HERE = PROBE
os.environ['TMPDIR'] = str(PROBE/'tmp')
ROOT=ART.parent


def prepare():
    for folder in ['locks','panels','tmp']:
        (PROBE/folder).mkdir(exist_ok=True, parents=True)
    current=[r for r in read(HERE/'episodes.json') if r['group']=='current']
    losses=[r for r in current if r['outcome']=='loss']
    picks=[]
    def add(h,why):
        if all(v is not h for v,w in picks): picks.append((h,why))
    for label in ['no_legal_ground','no_ready_pair','ready_pair']:
        loss=next(h for h in losses if h['cover']['category']==label)
        add(loss,f'first loss with {label}')
        win=min((h for h in current if h['outcome']=='win' and h['pre_loss_step'] and h['cover']['category']==label),key=lambda h:(h['dead_kind']!=loss['dead_kind'],(54 in h['roster'])!=(54 in loss['roster']), abs(h['pre_loss_step']-loss['pre_loss_step']), h['seed']))
        add(win,f'win matched on {label}, preferring victim class, healer presence and casualty time')
    add(next(h for h in losses if h['target_tree']['first_change']), 'target tree actually altered a command')
    add(next(h for h in losses if h['relay_guard']['first_change'] and h['both_tracks']['phase']=='later'), 'combined relay acts after first casualty')
    add(next(h for h in losses if h['dead_enemies_final']==0), 'extreme: no enemy kill')
    case_rows=[]
    for h,why in picks:
        base=ART/h['file']
        trace=frames(base/'trace.json.gz')
        step=max(1,h['pre_loss_step']-2)
        f=trace[step-1]
        actor=int(h['dead'][0][1:])
        m=read(NIGHT/'panels'/f"{h['split']}.json")
        scene=m['episodes'][int(base.name)-1]
        for a,legal in enumerate(f['masks'][actor]):
            if legal:
                case_rows.append(dict(seed=h['seed'],actor=actor,step=step,action=a,original_actions=f['actions'],episode=scene,original=h['file'],original_result=h['outcome'],reason=why))
    print(len(picks),'openings',len(case_rows),'native runs', flush=True)
    jobs=PROBE/'cases.json'
    if jobs.exists():assert read(jobs)==case_rows
    else: native.write(jobs,case_rows)
    m['episodes']=[r['episode'] for r in case_rows]
    native.write(PROBE/'panels/Cases.json',m)
    lock=read(CYCLE/'locks/join_line.json')
    for files in [HERE/'action_branch.py',HERE/'native_probe.py',NIGHT/'attribution.py']:
        lock[str(files.relative_to(ROOT))]=native.sha(files)
    dest=PROBE/'locks/action_branch.json'
    if dest.exists():assert read(dest)==lock
    else:native.write(dest,lock)
    return case_rows


def batch(inds):
    cases=read(PROBE/'cases.json')
    with reusable_engine():
        for i in inds:
            action_branch.branch=cases[i]
            native.run(('Cases','action_branch',i+1))
    return inds


def check():
    cases=read(PROBE/'cases.json'); out=defaultdict(list)
    for i,c in enumerate(cases):
        base=ART/c['original']; orig=frames(base/'trace.json.gz')
        alt=PROBE/'games/Cases/action_branch'/f'{i+1:03}'
        tr=frames(alt/'trace.json.gz'); rr=read(alt/'result.json'); rb=read(base/'result.json')
        assert rr['initial']==rb['initial'] and rr['scenario']==rb['scenario'] and rr['errors']==0
        j=c['step']-1
        assert tr[:j]==orig[:j] and all(tr[j][k]==orig[j][k] for k in ['step','allies','enemies','masks'])
        exp=orig[j]['actions'].copy();exp[c['actor']]=c['action'];assert tr[j]['actions']==exp
        if exp==orig[j]['actions']:assert tr==orig and rr['outcome']==rb['outcome']
        out[c['seed']].append(dict(action=c['action'],baseline=c['original_actions'][c['actor']],outcome=rr['outcome'],steps=len(tr),kills=rr['info']['dead_enemies'],allies_dead=rr['info']['dead_allies'],prefix_equality=True,actor=c['actor'],step=c['step'],original=c['original'],original_result=rb['outcome'],file=str(alt.relative_to(HERE))))
    dump('single_step_results.json',out)
    for seed,m in out.items():print(seed,m[0]['original_result'],[(r['action'],r['outcome']) for r in m],flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('mode',choices=['prepare','smoke','run','check']);opt=args.parse_args()
    if opt.mode=='prepare':prepare()
    if opt.mode=='smoke':batch([0])
    if opt.mode=='run':
        allrows=read(PROBE/'cases.json')
        inds=[i for i,_ in enumerate(allrows) if not (PROBE/'games/Cases/action_branch'/f'{i+1:03}'/'result.json').exists()]
        with concurrent.futures.ProcessPoolExecutor(4) as pool:
            for v in pool.map(batch,[inds[i::4] for i in range(4)]):print('completed',len(v),flush=True)
        check()
    if opt.mode=='check':check()
