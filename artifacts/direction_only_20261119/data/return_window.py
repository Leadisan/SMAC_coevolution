"""Same-prefix return opportunities after both options physically reduced exposure and survived four decisions."""
from collections import Counter,defaultdict
from itertools import combinations
import math
from pathlib import Path
import sys
import json
import numpy as np

from short_steps import HERE,read,held,sub,alignment
sys.path.insert(0,str(HERE.parent/'learning'))
from features import engagement_reach,predicted_move,forward,shift


def values(w,act,elapsed):
    s=w['payload']['state']; own=f"u{w['owner']}"; e=f"e{w['target']}";u=s['allies'][own];target=s['visible_enemies'][e]; q=target['position']; origin=u['position']; dest=predicted_move(s,own,act)['destination']; reach=engagement_reach(s,own,e);assert reach is not None
    loops=s['step_mul'];cd=u['weapon_cooldown_loops'];t=max(1,math.ceil((cd-loops)/loops));remaining=3-elapsed
    h=max(1,min(remaining,t)); prev=w['prev_public'] or {};prev_enemy=prev.get('visible_enemies',{}).get(e);same=prev_enemy is not None and prev_enemy['tag']==target['tag'] and s['game_loop']-prev['game_loop']==loops
    v=sub(q,prev_enemy['position']) if same else (0.,0.); speed=math.hypot(*v)
    qs=shift(q,v,h);mates=[x['position'] for k,x in s['allies'].items() if k!=own and x['alive']]; nearest=min([origin,*mates],key=lambda p:math.dist(p,q)); ally_dist=min([math.dist(q,p) for p in mates],default=25.)
    speed_limit=s['unit_type_profiles'][str(target['unit_type_id'])]['movement_speed_native']*loops/16;chase=forward(q,nearest,h*speed_limit)
    return dict(static=reach-math.dist(dest,q),velocity=reach-math.dist(dest,qs),toward_nearest_ally=reach-math.dist(dest,chase),
        direct_to_actor=reach-math.dist(dest,forward(q,origin,h*speed_limit)),
        velocity_known=same,target_speed=speed,target_ally_distance=ally_dist,cd=cd,target_kind=target['type'],remaining=remaining,estimated_ready=t,has_time=t<=remaining)


def endpoint(w,a,cache):
    z=w['branches'][str(a)]; folder=z['evidence'];
    if folder not in cache:cache[folder]=read(HERE/folder/'trajectory.json.gz')
    rows=cache[folder];t=w['step'];r=rows[t-1]; window=[r]
    for later in rows[t:t+3]:
        if later['invocation']!=r['invocation']:break
        window.append(later)
    assert window[-1]['option_end']
    suffix=window[1:]; future=[x for x in suffix if x['return_eligible']]; tag=w['target'];idx=w['owner'];
    r0=bool(future); assert r0==bool(z['ready_steps'])
    cd_ready=any(x['owner_cd']<=8 for x in suffix); visible=all(x['bound_target_visible_after'] for x in window)
    return dict(ready=r0, reset=z['returned'], end=window[-1]['option_end'], visible_all=visible,
                no_time=not cd_ready,elapsed=r['elapsed'], physically_known=z['known'],safe4=z['alive4'], hp4=z['hp4'], hp0=z['hp0'])

def scores(pairs,key):
    by_scene=defaultdict(list);stat=Counter()
    for p in pairs:
        d=p['good'][key]-p['bad'][key];which='right' if d>1e-5 else 'wrong' if d< -1e-5 else 'tie';stat[which]+=1
        by_scene[p['seed']].append((1. if which=='right' else .5 if which=='tie' else 0.,p['owner_w']))
    if not by_scene:return {}
    m=np.asarray([[sum(v*w for v,w in x),sum(w for v,w in x)] for x in by_scene.values()]); r=np.random.default_rng(15433).integers(0,len(m),(10000,len(m)));z=m[r].sum(1); sums=m.sum(0)
    return dict(stat,n=len(pairs),scenes=len(by_scene),state_weighted=float(sums[0]/sums[1]),ci95=np.quantile(z[:,0]/z[:,1],[.025,.975]).tolist())

def collect(complete=True):
    sizes=Counter();pairs=[]; opportunities=[];examples={};
    files=list((HERE/'shards').glob('*.gz'))+list((HERE/'expansion/shards').glob('*.gz'));assert (not complete or len(files)==472)
    for f in sorted(files):
        ss=read(f)
        if ss.get('whole_scene') is False:continue
        sizes['uniform_scenes']+=1; cache={}
        for w in ss['opportunities']:
            filtered=[int(a) for a,z in w['branches'].items() if z['actual'] and z['alive4']]
            if len(filtered)<2:continue
            end={a:endpoint(w,a,cache) for a in filtered};elapsed=next(iter(end.values()))['elapsed']; feature={a:values(w,a,elapsed) for a in filtered}
            loc=[];sizes['windows']+=1
            for x,y in combinations(filtered,2):
                xa,ya=end[x],end[y];sizes['pairs']+=1
                if xa['ready']==ya['ready']:
                    sizes['both_ready' if xa['ready'] else 'neither_ready']+=1
                    continue
                good,bad=(x,y) if xa['ready'] else (y,x); bad_state=end[bad]
                # Classify a non-ready branch conservatively as persistent-visible/timeout only if an actual
                # later cooldown-ready step was observed. Death/roster loss/early end are not range failures.
                status='visible_ready_illegal' if bad_state['end']=='max_steps' and bad_state['visible_all'] and not bad_state['no_time'] else 'target_disappeared' if not bad_state['visible_all'] else 'no_later_ready_cooldown' if bad_state['no_time'] else 'other_end'
                sizes['different']+=1;sizes[status]+=1
                entry=dict(seed=w['seed'],step=w['step'],good_action=good,bad_action=bad,strong=w['strong'],good=feature[good],bad=feature[bad],
                           good_end=end[good],bad_end=bad_state,status=status,elapsed=elapsed)
                loc.append(entry)
                key=status+('_rescued' if w['strong']==bad else '_preserved' if w['strong']==good else '_other')
                if key not in examples or len(examples[key])<2: examples.setdefault(key,[]).append(entry)
            for r in loc:r['owner_w']=1/len(loc);pairs.append(r)
            proto=feature[filtered[0]]; opportunities.append(dict(seed=w['seed'],step=w['step'],diff=bool(loc),**{k:proto[k] for k in ('velocity_known','target_speed','target_ally_distance','target_kind','remaining','estimated_ready','has_time')}))
    return sizes,pairs,opportunities,examples

def summarize(complete=True):
    sizes,pairs,occs,eg=collect(complete);subgroups={}
    for space,source in [('all',pairs),('visible_ready_illegal',[p for p in pairs if p['status']=='visible_ready_illegal']),('training',[p for p in pairs if not held(p['seed'])]),('validation',[p for p in pairs if held(p['seed'])]),('target_previous_motion',[p for p in pairs if p['good']['target_speed']>.05]),('original_right',[p for p in pairs if p['good_action']==p['strong']]),('original_wrong',[p for p in pairs if p['bad_action']==p['strong']])]:
        subgroups[space]={key:scores(source,key) for key in ('static','velocity','toward_nearest_ally','direct_to_actor')}
    cnt={}
    for g,predicate in [('all',lambda r:True),('previous_motion',lambda r:r['target_speed']>.05),('previous_static_or_unknown',lambda r:r['target_speed']<=.05),('nearest_ally_within3',lambda r:r['target_ally_distance']<=3),('nearest_ally_beyond3',lambda r:r['target_ally_distance']>3),('enough_future_decisions',lambda r:r['has_time']),('estimated_cooldown_outlasts_option',lambda r:not r['has_time']),*[(f'remaining_{i}',lambda r,i=i:r['remaining']==i) for i in (0,1,2,3)]]:
        v=[r for r in occs if predicate(r)];cnt[g]=dict(windows=len(v),differ=sum(r['diff'] for r in v),scenes=len({r['seed'] for r in v}))
    return dict(scope='Development only, primary+fully sampled expansion scenes; both executed actions must have strictly reduced observed exposure on the identical next-frame roster and the bound owner must survive the entire four-step window. Event is a later native legal and cooldown-ready original target opportunity within this same option. Cases losing sight/ending early are separate. Each differing anchor gets total score weight one. Distinct native directions from one game share a cluster.', counts=sizes,ordered_results=subgroups,opportunity_context=cnt,examples=eg)

if __name__=='__main__':
    apply=len(sys.argv)==1
    s=summarize(apply)
    if apply:
        with (HERE/'return_window.json').open('x') as f:json.dump(s,f,allow_nan=False,indent=2);f.write('\n')
    print(s['counts']);print(s['ordered_results']['all']); print(s['opportunity_context'])
