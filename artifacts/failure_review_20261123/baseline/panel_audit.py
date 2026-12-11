"""Read all same-policy terminal records and decompose the old–new difference by opening features."""
import gzip
import hashlib
import json
import math
import sys
from collections import Counter,defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ART=HERE.parents[1]
ROOT=ART.parent
OLD=ART/"races_20261121/protoss"
MID=ART/"cycle_20261122/protoss"
LATEST=ART/"dual_track_20261122/protoss"
BASE="giant_cover_switch"
PRE="four_unit"
PANEL={"P3":(OLD,["H3"]), "A":(MID,list("ABC")),
       "B":(MID,["hold"+g for g in "ABC"]), "latest":(LATEST,["confirm"+g for g in "ABC"])}
def read(p):return json.loads(p.read_bytes())
def hash_file(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,data):(HERE/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def receipt(root, split, arm, i):
    home=root/'games'/split/arm/f'{i:03}'
    c=home/'complete.json'
    if not c.exists():c=home/'completion.json'
    info=read(c);folder=home/str(info["attempt"])
    file=folder/'result.json';res=read(file)
    assert hash_file(file)==(info.get("sha") or info["result"])
    assert res["arm_sha"]==hash_file(root/'arms'/f'{arm}.json') and res['arm']==arm
    assert res['trace_sha']==hash_file(folder/'trace.jsonl.gz')
    ep=res['episode']
    assert ep['replay_sha256']==hash_file(folder/'episode.SC2Replay')
    assert ep['complete'] and ep['balance_audit']['passed']
    assert res['archive']['game_version']=='4.10.0.75689'
    return res,folder
def rate(xs):
    co=Counter(x['outcome'] for x in xs)
    return dict(n=len(xs),win=co['win'],loss=co['loss'],draw=co['draw'])
def group(xs,keys):
    d=defaultdict(list)
    for r in xs:d['/'.join(str(r[k]) for k in keys)].append(r)
    return {k:rate(v) for k,v in sorted(d.items())}
def wilson(w,n):
    z=1.95996398454;p=w/n;d=1+z*z/n
    return [(p+z*z/(2*n)+sign*z*((p*(1-p)/n)+(z*z/(4*n*n)))**.5)/d for sign in [-1,1]]
def decompose(groups0,groups1):
    # Symmetric Kitagawa standardization; group prevalence and group-specific success each averaged across both panels.
    n0=sum(t['n'] for t in groups0.values()); n1=sum(t['n'] for t in groups1.values())
    comp,within=0.,0.; details={}
    for k in sorted(set(groups0)|set(groups1)):
        t0=groups0[k];t1=groups1[k];r0=t0['win']/t0['n'];r1=t1['win']/t1['n']
        w0=t0['n']/n0;w1=t1['n']/n1
        dw=(w1-w0)*(r0+r1)/2;dr=(r1-r0)*(w0+w1)/2
        comp+=dw; within+=dr; details[k]={'mix_pp':dw*100,'within_pp':dr*100}
    return dict(mix_pp=comp*100,within_pp=within*100,total_pp=(comp+within)*100,details=details)
def collect():
    result={};rows_out={};anchor=None;seeds=set();layouts=set();states=set();cfg_hash=None
    for key,(root,splits) in PANEL.items():
        records=[];rows_out[key]=records
        lock=root/'arms'/f'{BASE}.json'
        if anchor is None:anchor=hash_file(lock)
        assert anchor==hash_file(lock)
        frozen=read(lock)
        for local,h in frozen['sources'].items(): assert hash_file(ROOT/local)==h,(local,key)
        intervals=[]
        for split in splits:
            m=root/'manifests'/f'{split}.json';manifest=read(m);cfg=manifest['env_args']
            fingerprint=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
            cfg_hash=cfg_hash or fingerprint;assert cfg_hash==fingerprint
            batch=[]
            for i,scene in enumerate(manifest['episodes'],1):
                out,folder=receipt(root,split,BASE,i)
                ep=out['episode'];assert out['manifest_sha']==hash_file(m)
                assert ep['sc2_seed']==scene['sc2_seed'] and ep['scenario_sha256']==scene['sha256']
                seed=ep['sc2_seed'];assert seed not in seeds;seeds.add(seed)
                raw=scene["episode_config"];ro=raw['team_gen']['ally_team'];p=raw['ally_start_positions']['item'];q=raw['enemy_start_positions']['item']
                layout=json.dumps([ro,raw['team_gen']['enemy_team'],p,q],sort_keys=True)
                assert layout not in layouts and ep['initial_state_sha256'] not in states
                layouts.add(layout);states.add(ep['initial_state_sha256'])
                shape='center' if len(set(map(tuple,p)))==1 else 'reflect'
                if shape=='reflect':assert all(abs(x[0]+y[0]-32)<1e-7 and abs(x[1]-y[1])<1e-7 for x,y in zip(p,q))
                r=dict(seed=seed,split=split,index=i,shape=shape,giant=bool(ro.count('colossus')),
                       zealot=ro.count('zealot'),stalker=ro.count('stalker'),colossus=ro.count('colossus'),
                       stalker_band=('0-1' if ro.count('stalker')<=1 else '2' if ro.count('stalker')==2 else '3+'),
                       scenario=ep['scenario_sha256'],initial=ep['initial_state_sha256'],outcome=ep['outcome'],
                       steps=ep['steps'],result=str((folder/'result.json').relative_to(ROOT)))
                records.append(r);batch.append(r)
            assert [x['seed'] for x in batch]==list(range(batch[0]['seed'],batch[0]['seed']+len(batch)))
            intervals.append({'split':split,'first':batch[0]['seed'],'last':batch[-1]['seed'],**rate(batch)})
        score=rate(records)
        result[key]={**score,'wilson95':wilson(score['win'],score['n']),'seed_blocks':intervals,
                     'by_giant_and_shape':group(records,['shape','giant']),
                     'by_giant':group(records,['giant']), 'by_shape':group(records,['shape']),
                     'by_exact_roster_and_spawn':group(records,['shape','colossus','stalker','zealot'])}
    assert len(seeds)==len(layouts)==len(states)==1200
    m=result['latest']['win']/300-result['P3']['win']/300
    lo0,hi0=result['P3']['wilson95'];lo1,hi1=result['latest']['wilson95']
    r0=result['P3']['win']/300;r1=result['latest']['win']/300
    delta_ci=[m-math.hypot(r1-lo1,hi0-r0),m+math.hypot(hi1-r1,r0-lo0)]
    all_rows=[x for records in rows_out.values() for x in records]
    summary=dict(panels=result,common_env_args=cfg,common_env_fingerprint=cfg_hash,controller_lock_sha=anchor,
                 frozen_dependencies=len(frozen['sources']),controller_module=frozen['module'],
                 module_sha=frozen['sources'][frozen['module']],distinct_openings=len(seeds),distinct_physical_layouts=len(layouts),
                 distinct_initial_states=len(states),pooled=rate(all_rows),subsequent_after_H3=rate(all_rows[300:]),
                 latest_minus_H3_difference_newcombe95=delta_ci,
                 four_stratum_kitagawa=decompose(result['P3']['by_giant_and_shape'],result['latest']['by_giant_and_shape']),
                 twelve_stratum_kitagawa=decompose(group(rows_out['P3'],['shape','giant','stalker_band']),group(rows_out['latest'],['shape','giant','stalker_band'])))
    write('panels.json',summary);write('baseline_rows.json',rows_out)
    print('scores',[(k,v['win'],v['draw']) for k,v in result.items()]);print(summary['four_stratum_kitagawa'])
    print(summary['twelve_stratum_kitagawa']['mix_pp'], summary['twelve_stratum_kitagawa']['within_pp'])
if __name__=='__main__':collect()
