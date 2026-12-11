"""Sensitivity test for valid original pairs displaced by default role/target ranking."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from collect import HERE as DATA, RUNTIME, NATIVE, ROOT, read, sha, write, label, visible_summary


def cases():
    rows=[json.loads(line) for line in (DATA/'pairs.jsonl').read_text().splitlines()]
    assert len(rows)==478
    return [p for p in rows if p['delay']['recheck']['status']=='new_pair_started'
            and p['delay']['recheck']['original_still_eligible'] is True]


def one(pair):
    folder=HERE/'games'/str(pair['seed'])/f"step-{pair['step']:03d}"
    receipt=folder/'receipt.json'
    replay=folder/'episode.SC2Replay'
    trace_path=folder/'trace.json.gz'
    if receipt.is_file():
        r=read(receipt)
        assert sha(trace_path)==r['trace_sha256'] and sha(replay)==r['episode']['replay_sha256']
        return
    folder.mkdir(parents=True,exist_ok=True)
    if replay.exists():
        replay.rename(folder/f'incomplete-{time.time_ns()}.SC2Replay')
    sys.path.insert(0,str(RUNTIME))
    from timing_locked import TimingLockedMatch
    from timing_runtime import CONTRACT, make_policy
    sys.path.insert(0,str(ROOT/'artifacts/route_return_v2_20261119/evaluation'))
    from evaluate import previous_helpers
    helpers=previous_helpers()
    manifest=read(DATA/'manifest.json'); record=manifest['episodes'][pair['scene']-1]
    seed=pair['seed']; t=pair['step']; o,v=pair['owner'],pair['target']
    default_path=DATA/pair['delay']['replay']; basepath=DATA/pair['immediate']['replay']
    default=read(default_path.with_name('trace.json.gz')); immediate=read(basepath.with_name('trace.json.gz'))
    assert sha(default_path.with_name('trace.json.gz'))==pair['delay']['trace_sha256']
    assert sha(basepath.with_name('trace.json.gz'))==pair['immediate']['trace_sha256']
    match=TimingLockedMatch(record,manifest['env_args'],folder,read(CONTRACT),make_policy('K1',seed=172),
                       plan='injured',rng_seed=seed,force_at=t)
    rows=[]
    try:
        assert match.initial_state_sha256==read(default_path.with_name('receipt.json'))['episode']['initial_state_sha256']
        while not match.done:
            n=match.steps+1; before=visible_summary(match.payload)
            row,_=match.step(); row['public_before']=before; row['public_after']=visible_summary(match.payload)
            assert not row['observation_errors'] and all(m[a] for m,a in zip(row['masks'],row['actions']))
            if n<=t+1:
                default_row=default[n-1]
                assert row['timing_state_before']==default_row['timing_state_before']
                for k in ('before_sha256','masks','public_before','base_actions'):
                    assert row[k]==default_row[k],(pair['id'],n,k)
                if n<=t:
                    for k in ('public_after','actions','timing_state_after','option_end','started','owner','target'):
                        assert row[k]==default_row[k],(pair['id'],n,k)
                if n<=t and n<t:
                    assert row['timing_state_before']==immediate[n-1]['timing_state_before']
                    assert row['actions']==immediate[n-1]['actions']
                if n==t:
                    assert row['timing_state_before']==immediate[t-1]['timing_state_before']
                    assert row['timing_offer']==[o,v] and row['timing_deferred'] and row['actions']==row['base_actions']
                if n==t+1:
                    default_pair=[default_row['owner'],default_row['target']]
                    assert default_pair!=[o,v] and row['started'] and [row['owner'],row['target']]==[o,v]
                    assert row['public_before']['units'][o]['tag']==pair['owner_tag']
                    assert row['public_before']['visible'][f'e{v}']==pair['target_tag']
                    assert row['masks'][o][6+v] and row['public_before']['units'][o]['cd']>8
                    assert row['public_before']['units'][o]['hp']<=.8
                    assert all(row['actions'][j]==default_row['actions'][j] for j in range(5) if j not in (o,default_pair[0]))
            rows.append(row)
        assert t<len(rows) and sum(bool(r['timing_deferred']) for r in rows)==1
        episode=match.finish(replay)
        archive=helpers.prior.verify_replay(replay,episode['steps'])
        assert episode['complete'] and episode['steps']==len(rows) and archive['replay_sha256']==sha(replay)
    finally:
        match.close()
    write(trace_path,rows)
    result=dict(id=pair['id'],episode=episode,archive=archive,trace_sha256=sha(trace_path),
                before_recheck_sha256=rows[t]['before_sha256'],verified_native_decisions_before_recheck=t)
    fixed=label(rows,result,folder,t,o,v)
    changed=next((r['step'] for r,b in zip(rows,default) if r['actions']!=b['actions']),None)
    if changed is None:
        assert len(rows)==len(default) and fixed['outcome']==pair['delay']['outcome']
    result['comparison']=dict(id=pair['id'],scene=pair['scene'],seed=seed,step=t,original=[o,v],
            ordinary_next_pair=[default[t]['owner'],default[t]['target']],fixed_next_pair=[rows[t]['owner'],rows[t]['target']],
            immediate_outcome=pair['immediate']['outcome'],ordinary_delay_outcome=pair['delay']['outcome'],fixed_outcome=fixed['outcome'],
            ordinary_delta=pair['delta'],fixed_delta=fixed['win']-pair['immediate']['win'],
            first_different_joint_step_vs_ordinary=changed,ordinary_action_on_recheck=default[t]['actions'],
            fixed_action_on_recheck=rows[t]['actions'],ordinary_hp4=pair['delay']['hp4'],fixed_detail=fixed)
    write(receipt,result)


def launch(i):
    log=HERE/'logs'/f'{i:02d}.log';log.parent.mkdir(exist_ok=True)
    env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    for k in range(3):
        with log.open('a') as stream:
            p=subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'one',str(i)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if not p.returncode:return
        tail=log.read_text(errors='replace')[-2800:]
        if not any(err in tail.lower() for err in ('connection','free port','websocket','portfinder','timeout')):
            raise RuntimeError(tail)
        time.sleep(1+k)
    raise RuntimeError(tail)


def summarize():
    data=[]
    for p in cases():
        folder=HERE/'games'/str(p['seed'])/f"step-{p['step']:03d}"
        r=read(folder/'receipt.json')
        assert sha(folder/'episode.SC2Replay')==r['episode']['replay_sha256'] and sha(folder/'trace.json.gz')==r['trace_sha256']
        data.append(r['comparison'])
    changed=[p['id'] for p in data if p['ordinary_delta']!=p['fixed_delta']]
    summary=dict(development_anchors=478,valid_but_displaced_pairs=len(data),scenes=len(set(p['seed'] for p in data)),
        comparison='Single decision delay, same original rule orders at t, hold original still-eligible actor and target for its native invocation at t+1, then normal exits/binding. Compared to original immediately-started and reranked-delay games.',
        changed_labels=len(changed),changed_ids=changed,
        ordinary_delta=dict(Counter(p['ordinary_delta'] for p in data)),fixed_delta=dict(Counter(p['fixed_delta'] for p in data)),
        paired_label_matrix={f'{a} to {b}':v for (a,b),v in Counter((p['ordinary_delta'],p['fixed_delta']) for p in data).items()},
        anchors_with_different_orders_vs_ordinary=sum(p['first_different_joint_step_vs_ordinary'] is not None for p in data),
        unchanged_timing_source_sha256=sha(RUNTIME/'timing_runtime.py'),locked_mode_source_sha256=sha(RUNTIME/'timing_locked.py'),
        pairs_sha256=sha(DATA/'pairs.jsonl'))
    write(HERE/'pairs.jsonl',data,lines=True)
    write(HERE/'summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='one':one(cases()[int(sys.argv[2])])
    if mode=='batch':
        with ThreadPoolExecutor(max_workers=int(sys.argv[2])) as pool:
            list(pool.map(launch,range(len(cases()))))
        summarize()
    if mode=='summarize':summarize()
